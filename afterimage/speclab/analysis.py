"""Gate analyses on a finished speclab run (pre-registered gates of
docs/SPECULATION_TREE_RESEARCH.md). Run automatically after every campaign cell;
``scripts/speclab_analyze.py`` runs them by hand.

* knee (M01, gate G1): largest node count whose measured pass time is within 10 %
  of a 1-token pass (G1: >= 32). Needs a measured cost profile; noisy for small
  resident targets, so the decisive measurement is H19 on the streamed engine.
* regimes (M04, gates G4a, G4b): do accepted-length outcomes persist across
  passes? B1 memoryless (current bucket), B4 cheap pre-pass features + current
  bucket, and a hidden Markov model (state count chosen on calibration prompts),
  on the same grouped folds, paired per-prompt NLL differences, cluster bootstrap.
  G4a: HMM beats B1 by >= 5 % with CI excluding 0. G4b: B4 beats B1 by >= 3 %.
* rescue (M03, gate G3): does a second source cover the target's token when the
  primary misses, and does trading primary slots for it pay at equal budget?
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

from afterimage.runtime.speculation_oracle import (
    DiscreteHMM, bootstrap_nll_difference_ci, evaluate_predictive_nll, grouped_k_fold,
    logistic_regression_baseline_nll, memoryless_baseline_nll,
    select_n_states_by_held_out_nll)

BUCKETS = (0, 2, 5)  # accepted 0 | 1-2 | 3-5 | 6+


def bucket(accepted: int) -> int:
    return sum(accepted > b for b in BUCKETS)


def runs_in(path: pathlib.Path) -> list[pathlib.Path]:
    if (path / "summary.json").exists():
        return [path]
    return sorted(p.parent for p in path.glob("cells/*/T*/run/summary.json"))


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------ knee

def knee(run: pathlib.Path) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for prof in summary["eval"]["profiles"]:
        if prof["kind"] != "measured":
            continue
        n, t = prof["target_n"], prof["target_s"]
        t1 = t[0]
        free = max((ni for ni, ti in zip(n, t) if ti <= 1.10 * t1), default=None)
        out[prof["name"]] = {"n_free": free, "t1_seconds": t1,
                             "curve": [[ni, round(ti / t1, 3)] for ni, ti in zip(n, t)],
                             "G1_passes": free is not None and free >= 32}
    return out


# ------------------------------------------------------------------ regimes

def _sequences(run: pathlib.Path, method: str):
    traces = [r for r in load_jsonl(run / "traces.jsonl")
              if r["method"] == method and r["mode"] == "R"]
    pos_file = run / "positions.jsonl"  # absent in runs made before it existed
    pos_rows = ({(r["case_id"], r["pos"]): r for r in load_jsonl(pos_file)}
                if pos_file.exists() else {})
    by_case = collections.defaultdict(list)
    for r in traces:
        by_case[(r["split"], r["case_id"])].append(r)
    seqs = {"calib": [], "eval": []}
    for (split, cid), recs in by_case.items():
        recs.sort(key=lambda r: r["pos"])
        if len(recs) < 3:
            continue
        b = np.array([bucket(r["accepted"]) for r in recs], dtype=np.int64)
        feats = []
        for r in recs:
            row = pos_rows.get((cid, r["pos"]))
            prim = next(iter(row["src"].values())) if row else [None, 0.0, 0.0]
            feats.append([prim[1], prim[2]])
        seqs[split].append((cid, b, np.array(feats, dtype=float)))
    return seqs


def regimes(run: pathlib.Path, method: str = "chain:k=8", folds: int = 5) -> dict:
    seqs = _sequences(run, method)
    ev, cal = seqs["eval"], seqs["calib"]
    n_sym = len(BUCKETS) + 1
    res = {"method": method, "eval_prompts": len(ev), "calib_prompts": len(cal),
           "passes": int(sum(len(b) for _, b, _ in ev))}
    if len(ev) < 10 or len(cal) < 3:
        res["verdict"] = "underpowered: need >= 10 evaluation and >= 3 calibration prompts"
        return res
    sel = select_n_states_by_held_out_nll([b for _, b, _ in cal[: len(cal) // 2] or cal],
                                          [b for _, b, _ in cal[len(cal) // 2:] or cal],
                                          n_sym, candidate_n_states=(2, 3, 4), restarts=3)
    n_states = sel["selected_n_states"] or 2
    res["hmm_states"] = n_states

    def xy(entry, history: bool):
        _, b, f = entry
        X = f[1:] if not history else np.hstack([f[1:], np.eye(n_sym)[b[:-1]]])
        return X, b[1:]

    diffs = {"G4a": [], "G4b": []}
    base_nll = []
    for train_idx, test_idx in grouped_k_fold(len(ev), folds, seed=0):
        train = [ev[i] for i in train_idx]
        tr_seqs = [b for _, b, _ in train]
        hmm, best = None, -np.inf
        for r in range(3):
            h = DiscreteHMM.random_init(n_states, n_sym, seed=r)
            ll = h.fit(tr_seqs, max_iterations=100)
            if ll and ll[-1] > best:
                hmm, best = h, ll[-1]
        Xtr4, ytr4 = map(np.concatenate, zip(*[xy(e, True) for e in train]))
        for i in test_idx:
            e = ev[i]
            b1 = memoryless_baseline_nll(tr_seqs, [e[1]], n_sym)
            b5 = evaluate_predictive_nll(hmm, [e[1]])
            Xte4, yte4 = xy(e, True)
            b4 = logistic_regression_baseline_nll(Xtr4, ytr4, Xte4, yte4, n_sym)
            diffs["G4a"].append(b1 - b5)
            diffs["G4b"].append(b1 - b4)
            base_nll.append(b1)
    ref = float(np.mean(base_nll))
    for gate, thr in (("G4a", 0.05), ("G4b", 0.03)):
        ci = bootstrap_nll_difference_ci(diffs[gate], seed=0)
        rel = float(np.mean(diffs[gate]) / ref) if ref else 0.0
        res[gate] = {"relative_improvement": rel, "threshold": thr, **ci,
                     "passes": bool(rel >= thr and ci.get("excludes_zero"))}
    a, b = res["G4a"]["passes"], res["G4b"]["passes"]
    res["verdict"] = {
        (True, True): "persistent hidden state, and predictable before the pass",
        (True, False): "persistent hidden state, but not visible before the pass",
        (False, True): "no hidden persistence; the next outcome is predictable from the "
                       "drafter's current confidence and the last outcome",
        (False, False): "nothing beyond the memoryless baseline",
    }[(a, b)]
    return res


# ------------------------------------------------------------------ rescue

def rescue(run: pathlib.Path, budget: int = 8) -> dict:
    if not (run / "positions.jsonl").exists():
        return {"verdict": "run has no positions.jsonl (made before it existed)"}
    rows = [r for r in load_jsonl(run / "positions.jsonl") if r["split"] == "eval"]
    if not rows:
        return {"verdict": "no positions.jsonl rows"}
    srcs = list(rows[0]["src"])
    prim = srcs[0]
    out = {"primary": prim, "positions": len(rows), "pairs": {}}

    def hit(r, s, k):
        rank = r["src"][s][0]
        return rank is not None and rank <= k

    for other in srcs[1:]:
        pair = {}
        for k in (1, 2, 4, 8):
            miss = [r for r in rows if not hit(r, prim, k)]
            pair["rescue_recall@%d" % k] = (sum(hit(r, other, k) for r in miss) / len(miss)
                                            if miss else None)
        base = sum(hit(r, prim, budget) for r in rows) / len(rows)
        best = max(((a, sum(hit(r, prim, a) or hit(r, other, budget - a) for r in rows)
                     / len(rows)) for a in range(1, budget + 1)), key=lambda t: t[1])
        pair.update({"coverage_primary@%d" % budget: base,
                     "best_split": {"primary_slots": best[0], "other_slots": budget - best[0],
                                    "coverage": best[1]},
                     "equal_budget_gain": best[1] - base,
                     "G3_gain_ge_3pp": best[1] - base >= 0.03,
                     "G3_rescue_recall8_ge_0.20": (pair["rescue_recall@8"] or 0) >= 0.20})
        out["pairs"][other] = pair
    return out




ANALYSES = {"knee": knee, "regimes": regimes, "rescue": rescue}


def run_all(run: pathlib.Path, method: str = "chain:k=8") -> dict:
    """Run every analysis on one run directory, write analysis_<name>.json, return all."""
    out = {}
    for name, fn in ANALYSES.items():
        try:
            res = fn(run, method) if name == "regimes" else fn(run)
        except Exception as exc:  # an analysis must never break a campaign
            res = {"verdict": "analysis failed: %s: %s" % (type(exc).__name__, exc)}
        (run / ("analysis_%s.json" % name)).write_text(json.dumps(res, indent=1),
                                                       encoding="utf-8")
        out[name] = res
    return out
