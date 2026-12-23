"""Aggregate pass records into the metrics of TEST_FRAMEWORK.md section 4.

Headline numbers are pooled over passes (sum of tokens / sum of passes or
seconds), the convention of Spec-Bench and Sequoia. Confidence intervals
come from a cluster bootstrap over prompts, because passes within one prompt
are correlated. Comparisons against a baseline are paired on the prompts
both methods ran.
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .cost import CostProfile


def pass_seconds(rec: dict, profile: CostProfile) -> tuple[float, float, float]:
    """(target, draft, planner) seconds one pass costs under ``profile``. A funnel pass
    (M28) is charged for the node-layers it actually computes (``effective_nodes``)."""
    nodes = (rec.get("notes") or {}).get("effective_nodes", rec["nodes"])
    target = profile.target_pass(nodes + 1)
    sources = rec.get("draft_sources") or [None] * len(rec["draft_calls"])
    draft = sum(profile.draft_call(m, src) for m, src in zip(rec["draft_calls"], sources))
    if (rec.get("notes") or {}).get("draft_hidden"):
        draft = 0.0  # pre-drafted during the previous pass (contingency planning)
    planner = rec["planner_seconds"] * profile.planner_scale
    return target, draft, planner


def _per_case(records: list[dict], profiles: list[CostProfile]) -> dict:
    out: dict = {}
    for rec in records:
        c = out.setdefault(rec["case_id"], {
            "task": rec["task"], "tokens": 0, "passes": 0, "nodes": 0,
            "draft_calls": 0, "draft_positions": 0, "planner_s": 0.0,
            "time": {p.name: [0.0, 0.0, 0.0] for p in profiles}})
        c["tokens"] += rec["committed"]
        c["passes"] += 1
        c["nodes"] += rec["nodes"]
        c["draft_calls"] += len(rec["draft_calls"])
        c["draft_positions"] += sum(rec["draft_calls"])
        c["planner_s"] += rec["planner_seconds"]
        for p in profiles:
            t = pass_seconds(rec, p)
            acc = c["time"][p.name]
            for i in range(3):
                acc[i] += t[i]
    return out


def _bootstrap(stat, n_cases: int, n_boot: int, rng) -> tuple[float, float]:
    if n_cases < 2:
        return (float("nan"), float("nan"))
    vals = [stat(rng.integers(0, n_cases, n_cases)) for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def acceptance_by_depth(records: list[dict], max_depth: int = 16) -> list[dict]:
    """AR_d = P(accepted >= d | accepted >= d - 1 and the tree reaches depth d)."""
    out = []
    for d in range(1, max_depth + 1):
        den = sum(1 for r in records if r["accepted"] >= d - 1 and r["depth"] >= d)
        num = sum(1 for r in records if r["accepted"] >= d)
        if den == 0:
            break
        out.append({"depth": d, "rate": num / den, "n": den})
    return out


def summarize(records: list[dict], profiles: list[CostProfile],
              baselines: tuple[str, ...] = ("ar", "chain:k=8"),
              n_boot: int = 1000, seed: int = 0) -> dict:
    """Per-method metrics, per profile timings and paired speedups."""
    rng = np.random.default_rng(seed)
    by_method: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_method[r["method"]].append(r)
    cases = {m: _per_case(rs, profiles) for m, rs in by_method.items()}
    summary: dict = {"methods": {}, "profiles": [p.to_json() for p in profiles]}
    for method, recs in by_method.items():
        pc = cases[method]
        ids = sorted(pc)
        tok = np.array([pc[i]["tokens"] for i in ids], dtype=float)
        pas = np.array([pc[i]["passes"] for i in ids], dtype=float)
        nodes = np.array([pc[i]["nodes"] for i in ids], dtype=float)
        tau = tok.sum() / pas.sum()
        m = {
            "cases": len(ids), "passes": int(pas.sum()), "tokens": int(tok.sum()),
            "tau": tau, "tau_ci": _bootstrap(lambda ix: tok[ix].sum() / pas[ix].sum(),
                                             len(ids), n_boot, rng),
            "nodes_per_pass": nodes.sum() / pas.sum(),
            "node_efficiency": (tau / (nodes.sum() / pas.sum())) if nodes.sum() else None,
            "draft_calls_per_pass": sum(pc[i]["draft_calls"] for i in ids) / pas.sum(),
            "draft_positions_per_pass": sum(pc[i]["draft_positions"] for i in ids) / pas.sum(),
            "planner_ms_per_pass": 1000 * sum(pc[i]["planner_s"] for i in ids) / pas.sum(),
            "acceptance_by_depth": acceptance_by_depth(recs),
            # tails, not just means: what a single user feels on bad prompts / passes
            "tau_p10_over_prompts": float(np.percentile(tok / pas, 10)),
            "share_passes_one_token": sum(r["committed"] == 1 for r in recs) / len(recs),
            "share_passes_accept_ge2": sum(r["accepted"] >= 2 for r in recs) / len(recs),
            # planners that predict their tokens per pass: actual / predicted (1 = calibrated)
            "calibration_actual_over_predicted": _calibration(recs),
            "per_case_tau": {i: pc[i]["tokens"] / pc[i]["passes"] for i in ids},
            "by_task": {}, "profiles": {},
        }
        tasks = collections.defaultdict(list)
        for i in ids:
            tasks[pc[i]["task"]].append(i)
        for task, tids in sorted(tasks.items()):
            m["by_task"][task] = {
                "cases": len(tids),
                "tau": sum(pc[i]["tokens"] for i in tids) / sum(pc[i]["passes"] for i in tids)}
        for p in profiles:
            times = np.array([sum(pc[i]["time"][p.name]) for i in ids])
            parts = np.array([pc[i]["time"][p.name] for i in ids]).sum(axis=0)
            ar_time = tok * p.target_pass(1)
            spt = times / tok
            worst = np.sort(spt)[-max(1, int(math.ceil(0.1 * len(spt)))):]
            prof = {
                "seconds_per_token": times.sum() / tok.sum(),
                "worst10_seconds_per_token": float(worst.mean()),
                "p90_seconds_per_token": float(np.percentile(spt, 90)),
                "breakdown_share": {k: float(v / parts.sum()) for k, v in
                                    zip(("target", "draft", "planner"), parts)},
                "speedup_vs_ar": ar_time.sum() / times.sum(),
                "speedup_vs_ar_ci": _bootstrap(
                    lambda ix: ar_time[ix].sum() / times[ix].sum(), len(ids), n_boot, rng),
                "by_task_speedup_vs_ar": {
                    task: float(sum(ar_time[ids.index(i)] for i in tids)
                                / sum(times[ids.index(i)] for i in tids))
                    for task, tids in tasks.items()},
            }
            if p.target_bytes_per_pass:
                prof["streamed_gb_per_token"] = p.target_bytes_per_pass * pas.sum() / tok.sum() / 1e9
            for base in baselines:
                if base == method or base not in cases:
                    continue
                bc = cases[base]
                shared = [i for i in ids if i in bc]
                if not shared:
                    continue
                bt = np.array([sum(bc[i]["time"][p.name]) for i in shared])
                mt = np.array([sum(pc[i]["time"][p.name]) for i in shared])
                prof["speedup_vs_%s" % base] = bt.sum() / mt.sum()
                prof["speedup_vs_%s_ci" % base] = _bootstrap(
                    lambda ix, bt=bt, mt=mt: bt[ix].sum() / mt[ix].sum(),
                    len(shared), n_boot, rng)
            m["profiles"][p.name] = prof
        summary["methods"][method] = m
    return summary


def _calibration(recs: list[dict]) -> float | None:
    pred = [((r.get("notes") or {}).get("belief") or {}).get("predicted_tokens") for r in recs]
    if not pred or any(p is None for p in pred):
        return None
    return sum(r["committed"] for r in recs) / sum(pred)


def _gap(rec: dict) -> float:
    """Logit gap of a mismatch; unknown (token outside the stored top-k) = infinite.
    A gap of exactly 0.0 is a perfect tie, not a missing value."""
    gap = rec["notes"].get("mismatch_logit_gap")
    return float("inf") if gap is None else gap


def emulation_checks(records: list[dict], tie_gap: float = 0.5, profiles=()) -> dict:
    """Mode E: replay agreement and exactness, per method; with ``profiles`` also the
    emulated time per token (funnel verification exists only here), tokens per pass,
    and the share of full-tree acceptance a funnel kept."""
    out = _emulation_checks(records, tie_gap)
    by_method = collections.defaultdict(list)
    for r in records:
        if r.get("mode") == "E":
            by_method[r["method"]].append(r)
    for method, recs in by_method.items():
        if not all("committed" in r and "nodes" in r for r in recs):
            continue  # partial records (tests): exactness only
        tok = sum(r["committed"] for r in recs)
        full = sum(r.get("replay_accepted") or 0 for r in recs)
        row = out[method]
        row["tokens_per_pass"] = tok / len(recs)
        row["accepted_share_of_full_tree"] = (sum(r["accepted"] for r in recs) / full
                                              if full else None)
        eff = [(r.get("notes") or {}).get("effective_nodes") for r in recs]
        if any(e is not None for e in eff):
            row["effective_nodes_per_pass"] = float(np.mean([e for e in eff if e is not None]))
            row["nodes_per_pass"] = float(np.mean([r["nodes"] for r in recs]))
        if profiles:
            row["s_per_token"] = {p.name: sum(sum(pass_seconds(r, p)) for r in recs)
                                  / max(tok, 1) for p in profiles}
    return out


def _emulation_checks(records: list[dict], tie_gap: float = 0.5) -> dict:
    out = {}
    by_method = collections.defaultdict(list)
    for r in records:
        if r.get("mode") == "E":
            by_method[r["method"]].append(r)
    for method, recs in by_method.items():
        cases = collections.defaultdict(list)
        for r in recs:
            cases[r["case_id"]].append(r)
        out[method] = {
            "passes": len(recs),
            "replay_agreement": sum(r["accepted"] == r["replay_accepted"] for r in recs)
            / len(recs),
            "exact_cases": sum(all(r["exact"] for r in rs) for rs in cases.values()),
            "cases": len(cases),
            "first_mismatch": next(({"case_id": r["case_id"], "pos": r["pos"]}
                                    for r in recs if not r["exact"]), None),
            # mismatches where the reference token was within tie_gap logits of the
            # target's choice: numerical ties between computation orders
            "tie_mismatches": sum(1 for r in recs if not r["exact"] and _gap(r) <= tie_gap),
            "other_mismatches": sum(1 for r in recs if not r["exact"] and _gap(r) > tie_gap),
        }
    return out
