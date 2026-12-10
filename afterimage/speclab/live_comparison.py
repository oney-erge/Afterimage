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
    excluded = {}
    paired = []
    for case in sorted(control.keys() | candidate.keys()):
        a, b = control.get(case), candidate.get(case)
        if a is None or b is None:
            excluded[case] = "missing arm"
        elif a["flags"] or b["flags"]:
            excluded[case] = "timing flag in a paired request"
        elif (not a["complete"] or not b["complete"]
              or not 0 < a["committed_tokens"] == b["committed_tokens"]):
            excluded[case] = "unequal or incomplete token count"
        elif a["other_mismatches"] or b["other_mismatches"]:
            excluded[case] = "reference mismatch outside the tie threshold"
        else:
            paired.append(case)
    # exactness of the verifier, over every request of both arms (paired or not): a
    # mismatch beyond the tie threshold anywhere is a verifier error. A near-tie stop
    # (logit gap <= 0.5 between two computation orders) is not; its later tokens follow
    # the target's own live text unchecked, and are counted here
    rows = [r for arm in (control, candidate) for r in arm.values()]
    checking = {"verifier_errors": sum(1 for r in rows if r.get("other_mismatches")),
                "tie_stops": {name: sum(1 for r in arm.values() if r.get("reference_divergences"))
                              for name, arm in (("control", control), ("candidate", candidate))},
                "tokens_checked_fraction": {
                    name: (sum(r.get("reference_tokens_checked", 0) for r in arm.values())
                           / max(1, sum(r["committed_tokens"] for r in arm.values())))
                    for name, arm in (("control", control), ("candidate", candidate))}}
    result = {"paired_cases": paired, "excluded_cases": excluded, **checking,
              "control_s_per_token": None, "candidate_s_per_token": None,
              "latency_reduction": None, "latency_reduction_ci95": None,
              "passes_latency_gate": False, "exact_on_paired_requests": False}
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


def _request_timing(requests: list[dict]) -> dict:
    first = [r["time_to_first_token_seconds"] for r in requests
             if r.get("time_to_first_token_seconds") is not None]
    gaps = []
    for r in requests:
        emissions = r.get("emissions", [])
        for i, (stamp, count) in enumerate(emissions):
            if i:
                gaps.append(stamp - emissions[i - 1][0])
            gaps.extend([0.0] * (count - 1))
    return {"median_first_token_seconds": float(np.median(first)) if first else None,
            "inter_token_p95_seconds": float(np.percentile(gaps, 95)) if len(gaps) >= 20 else None,
            "peak_allocated_bytes": max((r.get("peak_allocated_bytes") or 0 for r in requests)),
            "peak_driver_used_mib_sampled": max(
                (r.get("peak_driver_used_mib_sampled") or 0 for r in requests))}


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
                         "h2d_bytes": stats.get("h2d_bytes"),
                         "gpu": stats.get("gpu"), "flags": stats.get("flags", []),
                         "probe_wall_seconds": time.perf_counter() - start})
        result[case_id] = rows
    return result
