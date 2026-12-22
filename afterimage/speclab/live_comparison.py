"""Matched end-to-end requests and identical-input verifier probes for X1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .metrics import _bootstrap
from .tree import DraftTree


def read_requests(path: Path, method: str) -> dict:
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    requests = {}
    for row in rows:
        if row["method"] == method:
            case = row["case_id"]
            if case in requests:
                raise ValueError("duplicate live request for %s and %s" % (method, case))
            requests[case] = row
    if not requests:
        raise ValueError("no captured requests for %s in %s" % (method, path))
    return requests


def rank_calibration(arms: dict[tuple[str, str], dict]) -> list[dict]:
    """Rank all arms on the same complete, unflagged calibration prompts."""
    eligible = [{key for key, row in requests.items()
                 if row["complete"] and not row["flags"] and not row["other_mismatches"]}
                for requests in arms.values()]
    shared = sorted(set.intersection(*eligible)) if eligible else []
    shared = [key for key in shared if len({arm[key]["committed_tokens"] for arm in arms.values()}) == 1]
    if not shared:
        raise ValueError("calibration arms have no common complete, unflagged, equal-length requests")
    rows = []
    for (path, method), requests in arms.items():
        total = sum(requests[key]["request_seconds"] for key in shared)
        tokens = sum(requests[key]["committed_tokens"] for key in shared)
        if not (tokens > 0 and total > 0 and np.isfinite(total)):
            raise ValueError("invalid calibration token count or duration")
        rows.append({"run": path, "method": method, "s_per_token": total / tokens, "cases": shared})
    return sorted(rows, key=lambda r: (r["s_per_token"], r["run"], r["method"]))


def compare_requests(control: dict, candidate: dict, seed: int = 0) -> dict:
    """Report equal-length pairs and an output-length sensitivity comparison."""
    excluded = {}
    paired = []
    comparable = []
    for case in sorted(control.keys() | candidate.keys()):
        a, b = control.get(case), candidate.get(case)
        if a is None or b is None:
            excluded[case] = "missing arm"
        elif a["flags"] or b["flags"]:
            excluded[case] = "timing flag in a paired request"
        elif min(a["committed_tokens"], b["committed_tokens"]) <= 0:
            excluded[case] = "unequal or incomplete token count"
        elif a["other_mismatches"] or b["other_mismatches"]:
            excluded[case] = "reference mismatch outside the tie threshold"
        else:
            # Legacy rows mark a request complete only if it matched the reference
            # length. Keep shorter outputs following a near tie in the sensitivity.
            if all(r["complete"] or r.get("reference_divergences") for r in (a, b)):
                comparable.append(case)
            if a["complete"] and b["complete"] and a["committed_tokens"] == b["committed_tokens"]:
                paired.append(case)
            else:
                excluded[case] = "unequal or incomplete token count"
    # exactness of the verifier, over every request of both arms (paired or not): a
    # mismatch beyond the tie threshold anywhere is a verifier error. A near-tie stop
    # (logit gap <= 0.5 between two computation orders) is not; its later tokens follow
    # the target's own live text unchecked, and are counted here
    arms = {"control": control, "candidate": candidate}
    rows = [r for arm in arms.values() for r in arm.values()]
    coverage = {name: _reference_coverage(list(arm.values())) for name, arm in arms.items()}
    checking = {"verifier_errors": sum(1 for r in rows if r.get("other_mismatches")),
                "tie_stops": {name: sum(1 for r in arm.values() if r.get("reference_divergences"))
                              for name, arm in arms.items()},
                "tokens_checked_fraction": {
                    name: counts["checked_tokens"] / max(1, counts["committed_tokens"])
                    for name, counts in coverage.items()},
                "reference_coverage": coverage}
    result = {"paired_cases": paired, "excluded_cases": excluded, **checking,
              "control_s_per_token": None, "candidate_s_per_token": None,
              "latency_reduction": None, "latency_reduction_ci95": None,
              "passes_latency_gate": False, "exact_on_paired_requests": False,
              "output_length_sensitivity": _output_length_sensitivity(arms, comparable, seed)}
    if not paired:
        return result
    tokens = sum(control[key]["committed_tokens"] for key in paired)
    a = np.array([control[key]["request_seconds"] for key in paired])
    b = np.array([candidate[key]["request_seconds"] for key in paired])
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all() and (b > 0).all()):
        raise ValueError("paired request times must be positive and finite")
    reduction = float(1.0 - b.sum() / a.sum())
    lo = hi = None
    if len(paired) >= 2:
        lo, hi = _bootstrap(lambda i: 1.0 - b[i].sum() / a[i].sum(), len(paired),
                            2000, np.random.default_rng(seed))
    exact = all(row["reference_divergences"] == 0
                and row["reference_tokens_checked"] == row["committed_tokens"]
                for arm in (control, candidate) for row in (arm[key] for key in paired))
    result.update(control_s_per_token=float(a.sum()) / tokens,
                  candidate_s_per_token=float(b.sum()) / tokens,
                  latency_reduction=reduction,
                  latency_reduction_ci95=[float(lo), float(hi)] if lo is not None else None,
                  passes_latency_gate=reduction >= 0.05 and lo is not None and lo > 0,
                  exact_on_paired_requests=exact)
    result["timing_details"] = {name: _request_timing([arm[key] for key in paired])
                                for name, arm in (("control", control), ("candidate", candidate))}
    return result


def _reference_coverage(requests: list[dict]) -> dict:
    return {"requests": len(requests),
            "checked_tokens": sum(r.get("reference_tokens_checked", 0) for r in requests),
            "committed_tokens": sum(r["committed_tokens"] for r in requests),
            "exact_complete_requests": sum(
                r["complete"] and r["committed_tokens"] > 0
                and r.get("reference_divergences") == 0 and not r.get("other_mismatches")
                and r.get("reference_tokens_checked") == r["committed_tokens"] for r in requests)}


def _output_length_sensitivity(arms: dict, cases: list[str], seed: int) -> dict:
    # Resample prompt pairs so lengths and times move together.
    cases = [case for case in cases if all(
        np.isfinite(arm[case]["request_seconds"]) and arm[case]["request_seconds"] > 0
        for arm in arms.values())]
    short_after_tie = [case for case in cases if any(not arm[case]["complete"] for arm in arms.values())]
    result = {"cases": cases, "short_after_tie_cases": short_after_tie,
              "tokens_per_second": None, "speedup": None, "speedup_ci95": None}
    if not cases:
        return result
    counts = {name: np.array([arm[case]["committed_tokens"] for case in cases])
              for name, arm in arms.items()}
    times = {name: np.array([arm[case]["request_seconds"] for case in cases])
             for name, arm in arms.items()}
    rates = {name: float(counts[name].sum() / times[name].sum()) for name in arms}
    result.update(tokens_per_second=rates, speedup=rates["candidate"] / rates["control"])
    if len(cases) >= 2:
        def speedup(idx):
            a = counts["control"][idx].sum() / times["control"][idx].sum()
            b = counts["candidate"][idx].sum() / times["candidate"][idx].sum()
            return b / a

        result["speedup_ci95"] = list(_bootstrap(speedup, len(cases), 2000,
                                                 np.random.default_rng(seed)))
    return result


def _request_timing(requests: list[dict]) -> dict:
    first = [r["time_to_first_token_seconds"] for r in requests
             if r.get("time_to_first_token_seconds") is not None]
    emission_gaps = []
    simultaneous_tokens = 0
    for r in requests:
        emissions = r.get("emissions", [])
        for i, (stamp, count) in enumerate(emissions):
            if i:
                emission_gaps.append(stamp - emissions[i - 1][0])
            simultaneous_tokens += count - 1
    gaps = emission_gaps + [0.0] * simultaneous_tokens
    return {"median_first_token_seconds": float(np.median(first)) if first else None,
            "inter_emission_p95_seconds": float(np.percentile(emission_gaps, 95))
            if len(emission_gaps) >= 20 else None,
            "inter_token_p95_seconds": float(np.percentile(gaps, 95)) if len(gaps) >= 20 else None,
            "peak_allocated_bytes": max((r.get("peak_allocated_bytes") or 0 for r in requests)),
            "peak_driver_used_mib_sampled": max(
                (r.get("peak_driver_used_mib_sampled") or 0 for r in requests))}


def pin_refinement(engine) -> int:
    """Fully preload the same non-GPU W12 bytes, outside verifier timing."""
    layout = engine.representation_summary()
    if layout.get("policy") != "w12_split" or layout["streamed_refinement_bytes"]:
        raise ValueError("host control needs enough RAM for every nonresident W12 byte")
    pinned = 0
    for key in engine._w12_base:
        if key in engine._w12_gpu_low:
            continue
        arrays = engine._ram_cache[key]
        b = torch.as_tensor(arrays["b"])
        if b.device.type != "cpu" or b.dtype != torch.uint8:
            raise ValueError(f"unexpected host refinement for {key}")
        arrays["b"] = b if b.is_pinned() else b.pin_memory()
        if not arrays["b"].is_pinned():
            raise RuntimeError("pageable fallback invalidates pinned RAM control")
        pinned += b.numel()
    if not pinned or pinned != layout["host_refinement_bytes"]:
        raise ValueError("incorrect pinned W12 byte count")
    return pinned


def tier_comparison(repeats: list[dict]) -> dict:
    """Compare complete verification paths at fixed prefix, tree and W12 placement."""
    cold = host = 0.0
    total = flagged = mismatches = 0
    for repeat in repeats:
        a, b = repeat["w12"], repeat["pinned"]
        p, q = a["placement"], b["placement"]
        if (any(p[k] != q[k] for k in ("resident_base_bytes", "gpu_refinement_bytes", "workspace_bytes"))
                or p["host_refinement_bytes"] or q["streamed_refinement_bytes"]
                or p["streamed_refinement_bytes"] != b["pinned_bytes"]
                or a["gpu_low"] != b["gpu_low"] or a["passes"].keys() != b["passes"].keys()):
            raise ValueError("W12 comparison changed the placement or workload")
        for key, rows in a["passes"].items():
            for x, y in zip(rows, b["passes"][key], strict=True):
                if (any(x[k] != y[k] for k in ("nodes", "prefix_tokens", "h2d_bytes"))
                        or not x["bytes_read"] or y["bytes_read"] != 0
                        or not min(x["target_seconds"], y["target_seconds"]) > 0):
                    raise ValueError("W12 storage control has unequal work or incorrect reads")
                flagged += bool(x["flags"] or y["flags"])
                mismatches += x["logit_sha256"] != y["logit_sha256"]
                total += 1
                cold += x["target_seconds"]
                host += y["target_seconds"]
    if not total:
        raise ValueError("no paired W12 passes")
    return {"pairs": total, "flagged_pairs": flagged, "logit_mismatches": mismatches,
            "ssd_seconds": cold, "pinned_seconds": host,
            "additional_seconds_per_pass": (cold - host) / total,
            "ssd_over_pinned": cold / host if not (flagged or mismatches) else None}


def replay_verifier(target, requests: dict, max_passes: int) -> dict:
    """Return digests of identical-prefix logits and timed passes for one verifier."""
    result = {}
    for case_id, request in sorted(requests.items()):
        if not request.get("trees"):
            raise ValueError("%s has no saved trees. Capture the live run with --capture-trees." % case_id)
        rows = []
        for artifact in request["trees"][:max_passes]:
            tree = DraftTree()
            for i, (parent, token) in enumerate(zip(artifact["parents"], artifact["tokens"], strict=True)):
                if tree.add(parent, token) != i:
                    raise ValueError("duplicate node in captured tree")
            start = time.perf_counter()
            root, nodes, seconds, stats = target.tree_pass(artifact["prefix"], tree)
            digest = hashlib.sha256()
            for tensor in (root, nodes):
                bits = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
                digest.update(memoryview(bits).cast("B") if bits.size else b"")
            rows.append({"nodes": len(tree), "prefix_tokens": len(artifact["prefix"]),
                         "logit_sha256": digest.hexdigest(), "target_seconds": seconds,
                         "bytes_read": stats.get("bytes_read"),
                         "storage_extent_bytes": stats.get("storage_extent_bytes"),
                         "io_seconds": stats.get("io_seconds"),
                         "decode_seconds": stats.get("decode_seconds"),
                         "h2d_bytes": stats.get("h2d_bytes"),
                         "gpu": stats.get("gpu"), "flags": stats.get("flags", []),
                         "probe_wall_seconds": time.perf_counter() - start})
        result[case_id] = rows
    return result
