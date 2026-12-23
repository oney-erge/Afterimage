"""Stage R of the decisive test (DECISION_RULES.md section 12): every way to speculate on
the streamed 14B under one GPU budget, from measured acceptance and measured pass times.

Arms:
- ``bitsplit`` (ours): the target's own truncated high bits stay resident as the drafter
  (W12 planes, (5 + m) bits per split weight) and only the low (7 - m) bits are read per
  verification pass. Pass time = the H19 curve at the same streamed bytes (same SSD and
  reader; no Huffman decode is needed, so this is conservative).
- ``copy``: a separate low-precision copy of the target as the drafter (published
  self-speculation), next to Afterimage's own compressed lossless engine, which gets the
  budget minus the copy. Pass time = H19 measured at that engine budget (interpolated).
  The copy shares the target's exact embedding table (generous to the copy).
- ``model``: a separate small model (Qwen3-1.7B, 4B) as the drafter, same engine rule.

Draft step time is modelled the same way for every arm (a deployment kernel, not the
bench's dequantize-per-call): 0.7 ms per layer plus resident drafter bytes at 1.5 TB/s.
Planner time is the bench's measured time per pass (the same planner code for all arms).
Each arm's planner and tree size are chosen on calibration prompts; speed-ups are scored
on evaluation prompts with a paired cluster bootstrap over prompts.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

GB = 1e9
LAUNCH_S_PER_LAYER = 0.7e-3
DRAFT_BW = 1.5e12
PUBLISHED = ("specexec:", "cost-aware", "chain:", "sequoia")


# ------------------------------------------------------------------ measured pass time


class PassTimes:
    """H19 medians: T(budget, n) for the standard engine, and T as a function of the
    bytes a pass streams (for the bit-split engine)."""

    def __init__(self, h19_paths: list[str]):
        import re
        rows = collections.defaultdict(lambda: collections.defaultdict(list))
        read = collections.defaultdict(list)
        for path in h19_paths:
            log = pathlib.Path(path).with_name("h19.log")
            data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
            budget = float(data.get("vram_budget_gb") or 0)
            got = False
            for rec in _h19_records(data):
                rows[budget][int(rec["n"])].append(float(rec["sweep_s"]))
                if rec.get("bytes_read"):
                    read[budget].append(float(rec["bytes_read"]))
                got = True
            if not got and log.exists():        # fall back to the log's lines
                cur = None
                for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                    mm = re.search(r"vram_budget_gb=([\d.]+)", line)
                    if mm:
                        cur = float(mm.group(1))
                        continue
                    mm = re.search(r"positions=\s*(\d+)\s+sweep=([\d.]+)s.*bytes_read=([\d.e+]+)",
                                   line)
                    if mm and cur == budget:
                        rows[budget][int(mm.group(1))].append(float(mm.group(2)))
                        read[budget].append(float(mm.group(3)))
        self.budgets = sorted(rows)
        self._streamed_raw = read
        self.ns = sorted({n for b in rows.values() for n in b})
        self.T = {b: {n: float(np.median(v)) for n, v in rows[b].items()} for b in self.budgets}
        self.median = {b: float(np.median([x for v in rows[b].values() for x in v]))
                       for b in self.budgets}
        self.streamed = {b: float(np.median(read[b])) / GB for b in self.budgets}

    def _shape(self, b: float, n: int) -> float:
        """T(n) / median at budget b (pass time grows a little with n past the knee)."""
        nn = min(self.ns, key=lambda x: abs(np.log2(max(x, 1)) - np.log2(max(n, 1))))
        t = self.T[b].get(nn)
        return t / self.median[b] if t else 1.0

    def standard(self, budget_gb: float, n: int) -> float | None:
        """The standard engine's pass time at this budget (linear between measured
        budgets, linear extrapolation beyond with the end segment's slope)."""
        bs = self.budgets
        if budget_gb <= 0:
            return None
        lo, hi = (bs[0], bs[1]) if budget_gb <= bs[0] else (bs[-2], bs[-1]) \
            if budget_gb >= bs[-1] else next((a, b) for a, b in zip(bs, bs[1:]) if a <= budget_gb <= b)
        f = (budget_gb - lo) / (hi - lo)
        med = self.median[lo] + f * (self.median[hi] - self.median[lo])
        near = min(bs, key=lambda b: abs(b - budget_gb))
        return max(0.5, med) * self._shape(near, n)

    def streamed_at(self, budget_gb: float) -> float:
        """GB the standard engine streams per pass at this budget (interpolated)."""
        xs = self.budgets
        ys = [self.streamed[b] for b in xs]
        if budget_gb < xs[0]:
            i = 0
        elif budget_gb > xs[-1]:
            i = len(xs) - 2
        else:
            i = max(0, min(len(xs) - 2, int(np.searchsorted(xs, budget_gb)) - 1))
        f = (budget_gb - xs[i]) / (xs[i + 1] - xs[i])
        return max(0.0, ys[i] + f * (ys[i + 1] - ys[i]))

    def by_streamed(self, streamed_gb: float, n: int) -> float:
        """Pass time of a pass that reads ``streamed_gb`` from the SSD, from the measured
        (streamed bytes, pass time) pairs; below the smallest measured read, the last
        segment's slope (the fixed per-pass cost stays)."""
        pts = sorted((self.streamed[b], self.median[b], b) for b in self.budgets)
        xs = [p[0] for p in pts]
        if streamed_gb <= xs[0]:
            (x0, y0, b0), (x1, y1, _) = pts[0], pts[1]
        elif streamed_gb >= xs[-1]:
            (x0, y0, b0), (x1, y1, _) = pts[-2], pts[-1]
        else:
            i = next(i for i in range(len(xs) - 1) if xs[i] <= streamed_gb <= xs[i + 1])
            (x0, y0, b0), (x1, y1, _) = pts[i], pts[i + 1]
        slope = (y1 - y0) / (x1 - x0)
        t = y0 + slope * (streamed_gb - x0)
        floor = min(self.median.values()) * 0.5
        return max(floor, t) * self._shape(b0, n)


def _h19_records(data: dict):
    """(n, sweep seconds, bytes read) of every timed point in an H19 result file (its
    ``rows`` are stored column-wise: one list per field)."""
    rows = data.get("rows")
    if isinstance(rows, dict) and "verification_sweep_seconds" in rows:
        for n, t, b in zip(rows["candidate_positions"], rows["verification_sweep_seconds"],
                           rows.get("bytes_read") or [None] * len(rows["candidate_positions"])):
            yield {"n": n, "sweep_s": t, "bytes_read": b}
    elif isinstance(rows, list):
        for r in rows:
            yield {"n": r["candidate_positions"], "sweep_s": r["verification_sweep_seconds"],
                   "bytes_read": r.get("bytes_read")}


# ------------------------------------------------------------------ geometry and arms


def geometry(manifest_path: str) -> dict:
    """Split weights (decoder matrices and the output head), their rows, the exact
    tensors (embeddings, norms) and the standard store's size, from the 14B's manifest."""
    m = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
    n_split = rows = exact = embed = lm_head = 0
    for key, t in m["tensors"].items():
        numel = int(np.prod(t["shape"]))
        if ((key.startswith("model.layers.") or key == "lm_head.weight")
                and key.endswith(".weight") and len(t["shape"]) == 2):
            n_split += numel
            rows += t["shape"][0]
            if key == "lm_head.weight":
                lm_head = numel
        else:
            exact += 2 * numel
            if "embed" in key:
                embed += 2 * numel
    total = m.get("total_comp_bytes") or sum(t["comp_bytes"] for t in m["tensors"].values())
    return {"n_split": n_split, "rows": rows, "exact_bytes": exact, "embed_bytes": embed,
            "lm_head": lm_head, "store_bytes": total, "n_layers": 40,
            "largest_group_bf16": 2 * 151936 * 5120}


def w12_workspace(geom: dict, safety_gb: float = 0.5) -> float:
    """The engine's W12 workspace rule (streaming_engine._compute_tier_assignment): the
    largest BF16 group, 40 reconstruction blocks, activation slack, safety margin."""
    return (geom["largest_group_bf16"] + 40 * (1 << 20) + 128 * 1024 * 1024) / GB + safety_gb


def arm_for(spec: str, name: str, geom: dict, awq_bytes: float | None = None) -> dict:
    if spec.startswith("compact:"):
        from .compact import nominal_bits, parse_spec, spec_options
        _, kind, m = parse_spec(spec)
        opts = spec_options(spec)
        if kind == "split" and "budget_gb" in opts:     # N1: filled to its budget's base
            base = (float(opts["budget_gb"]) - w12_workspace(geom)) * GB - geom["exact_bytes"]
            return {"arm": "bitsplit", "name": name, "m": None, "base_gb": base / GB,
                    "refine_gb": geom["n_split"] * 12 / 8 / GB - base / GB,
                    "draft_bytes": base, "layers": geom["n_layers"]}
        if kind == "subspec":   # exact resident layers shared, AWQ substitutes for the rest
            K, L = int(opts["exact_layers"]), geom["n_layers"]
            dec = geom["n_split"] - geom["lm_head"]
            awq_dec = (awq_bytes - 2 * geom["lm_head"]) if awq_bytes else dec * 4.156 / 8
            sub = awq_dec * (L - K) / L
            return {"arm": "subspec", "name": name, "K": K, "sub_gb": sub / GB,
                    "draft_bytes": 2 * dec * K / L + sub + 2 * geom["lm_head"], "layers": L}
        if kind == "split":
            base = (geom["n_split"] * (5 + m) / 8 + 2 * geom["rows"]
                    + 10 * geom["n_split"] * geom.get("escape_rate", 1e-4))
            return {"arm": "bitsplit", "name": name, "m": m, "base_gb": base / GB,
                    "refine_gb": geom["n_split"] * (7 - m) / 8 / GB,
                    "draft_bytes": base, "layers": geom["n_layers"]}
        lin = awq_bytes if (kind == "awq" and awq_bytes) else geom["n_split"] * nominal_bits(spec) / 8
        return {"arm": "copy", "name": name, "extra_gb": lin / GB, "draft_bytes": lin,
                "layers": geom["n_layers"]}
    sizes = {"qwen3-0.6b": (1.19, 28), "qwen3-1.7b": (3.44, 28), "qwen3-4b": (8.05, 36)}
    gb, layers = sizes.get(name, (None, 28))
    if gb is None:
        raise ValueError("unknown separate drafter %s" % name)
    return {"arm": "model", "name": name, "extra_gb": gb, "draft_bytes": gb * GB, "layers": layers}


def pass_time(arm: dict, V: float, n: int, times: PassTimes, geom: dict) -> float | None:
    """Verification pass seconds for this arm at a VRAM budget, None if it does not fit."""
    if arm["arm"] == "bitsplit":
        free = V - w12_workspace(geom) - arm["base_gb"] - geom["exact_bytes"] / GB
        if free < -1e-6:        # an N1 arm fills its budget exactly: free is 0 up to rounding
            return None
        free = max(free, 0.0)
        streamed = max(0.0, arm["refine_gb"] - free)
        return times.by_streamed(streamed, n)
    if arm["arm"] == "subspec":
        # the engine gets what the substitutes leave; its drafter's K exact layers must be
        # layers the engine really keeps resident at that budget (within one layer)
        B = V - arm["sub_gb"]
        resident = 1.0 - times.streamed_at(B) / (geom["store_bytes"] / GB)
        if abs(resident * geom["n_layers"] - arm["K"]) > 1.0:
            return None
        return times.standard(B, n)
    return times.standard(V - arm["extra_gb"], n)


def subspec_layers(V: float, times: "PassTimes", geom: dict, awq_bytes: float | None) -> int:
    """SubSpec's exact-layer count at budget V: the fixed point of 'the engine gets V minus
    the substitutes of the layers it does not keep resident'."""
    L = geom["n_layers"]
    dec = geom["n_split"] - geom["lm_head"]
    awq_dec = ((awq_bytes - 2 * geom["lm_head"]) if awq_bytes else dec * 4.156 / 8) / GB
    best = None
    for K in range(L + 1):
        B = V - awq_dec * (L - K) / L
        resident = (1.0 - times.streamed_at(B) / (geom["store_bytes"] / GB)) * L
        if best is None or abs(resident - K) < best[1]:
            best = (K, abs(resident - K))
    return best[0]


# ------------------------------------------------------------------ cells


def load_cell(run: pathlib.Path) -> dict:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    agg = collections.defaultdict(lambda: {"passes": 0, "tokens": 0, "calls": 0,
                                           "planner": 0.0, "nodes": [], "split": None})
    with (run / "traces.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("mode") != "R":
                continue
            a = agg[(r["method"], r["case_id"])]
            a["passes"] += 1
            a["tokens"] += int(r["committed"])
            a["calls"] += len(r.get("draft_calls") or [])
            a["planner"] += float(r.get("planner_seconds") or 0.0)
            a["nodes"].append(int(r.get("nodes") or 0))
            a["split"] = r["split"]
    meta = s["meta"]
    return {"run": str(run), "name": meta["sources"][0], "spec": (meta.get("drafts") or [""])[0],
            "agg": dict(agg), "methods": sorted({m for m, _ in agg}),
            "cases": {sp: sorted({c for (m, c), a in agg.items() if a["split"] == sp})
                      for sp in ("calib", "eval")}}


def per_case_seconds(cell: dict, arm: dict, method: str, V: float, times: PassTimes,
                     geom: dict) -> dict | None:
    """{case: (seconds, tokens)} for one method of one arm at budget V."""
    t_call = LAUNCH_S_PER_LAYER * arm["layers"] + arm["draft_bytes"] / DRAFT_BW
    out = {}
    for (m, case), a in cell["agg"].items():
        if m != method:
            continue
        sec = 0.0
        for n in a["nodes"]:
            T = pass_time(arm, V, n + 1, times, geom)
            if T is None:
                return None
            sec += T
        sec += a["calls"] * t_call + a["planner"]
        out[case] = (sec, a["tokens"])
    return out


def s_per_token(rows: dict, cases) -> float:
    sec = sum(rows[c][0] for c in cases if c in rows)
    tok = sum(rows[c][1] for c in cases if c in rows)
    return sec / tok if tok else float("inf")


def analyze(cells: list[dict], geom: dict, times: PassTimes, budgets=(12.0, 16.0, 20.0, 24.0),
            awq_bytes: float | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    arms = [(c, arm_for(c["spec"], c["name"], geom, awq_bytes)) for c in cells]
    rng = np.random.default_rng(seed)
    out = {"budgets": {}, "arms": [a for _, a in arms]}
    for V in budgets:
        best = {}
        for cell, arm in arms:
            calib, ev = cell["cases"]["calib"], cell["cases"]["eval"]
            cand = []
            for method in cell["methods"]:
                if not method.startswith(PUBLISHED) and not method.startswith("belief"):
                    continue
                rows = per_case_seconds(cell, arm, method, V, times, geom)
                if rows is None:
                    continue
                cand.append((s_per_token(rows, calib), method, rows))
            pub = [c for c in cand if c[1].startswith(PUBLISHED)]
            if not pub:
                best[arm["name"]] = {"arm": arm, "feasible": False}
                continue
            _, method, rows = min(pub, key=lambda x: x[0])
            planner = min((c for c in cand if c[1].startswith("belief")), key=lambda x: x[0],
                          default=None)
            best[arm["name"]] = {"arm": arm, "feasible": True, "method": method, "rows": rows,
                                 "eval": ev, "s_per_token": s_per_token(rows, ev),
                                 "belief": None if planner is None else
                                 {"method": planner[1], "s_per_token": s_per_token(planner[2], ev)}}
        ours = [b for b in best.values() if b["feasible"] and b["arm"]["arm"] == "bitsplit"]
        theirs = [b for b in best.values() if b["feasible"] and b["arm"]["arm"] != "bitsplit"]
        row = {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                        for k, v in best.items()}}
        if ours and theirs:
            # both choices made on calibration prompts, scored on evaluation prompts
            o = min(ours, key=lambda b: s_per_token(b["rows"], cells[0]["cases"]["calib"]))
            t = min(theirs, key=lambda b: s_per_token(b["rows"], cells[0]["cases"]["calib"]))
            ev = sorted(set(o["eval"]) & set(t["eval"]))
            ratio = s_per_token(t["rows"], ev) / s_per_token(o["rows"], ev)
            boots = []
            for _ in range(n_boot):
                pick = rng.choice(ev, size=len(ev), replace=True)
                boots.append(s_per_token(t["rows"], pick) / s_per_token(o["rows"], pick))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            row.update(ours=o["arm"]["name"], ours_method=o["method"],
                       theirs=t["arm"]["name"], theirs_method=t["method"],
                       speedup=float(ratio), ci95=[float(lo), float(hi)],
                       decisive=bool(ratio >= 1.30 and lo >= 1.15))
        out["budgets"][V] = row
    return out


def report(result: dict) -> str:
    L = ["# Decisive test, stage R (DECISION_RULES.md section 12)", "",
         "Bit-split (ours) against every published way to speculate on the streamed "
         "Qwen3-14B under the same GPU memory. Measured acceptance on the 14B's 512-token "
         "answers (replay, 18 evaluation prompts), measured pass times (H19). Win: >= 1.30x "
         "with the 95 % lower bound >= 1.15x at 16 and 20 GB.", ""]
    L += ["| VRAM | ours (best bit-split) | s/token | best published contender | s/token | "
          "speed-up [95 %] | decisive |", "|---:|---|---:|---|---:|---|---|"]
    for V, row in result["budgets"].items():
        if "speedup" not in row:
            L.append("| %g GB | - | - | - | - | not comparable (an arm does not fit) | - |" % V)
            continue
        a = row["arms"]
        L.append("| %g GB | %s (%s) | %.3f | %s (%s) | %.3f | %.2fx [%.2f, %.2f] | %s |" % (
            V, row["ours"], row["ours_method"], a[row["ours"]]["s_per_token"], row["theirs"],
            row["theirs_method"], a[row["theirs"]]["s_per_token"], row["speedup"],
            row["ci95"][0], row["ci95"][1], "**yes**" if row["decisive"] else "no"))
    L += ["", "Every arm at every budget (best published planner chosen on calibration "
          "prompts; s/token on evaluation prompts; - = does not fit):", ""]
    names = [a["name"] for a in result["arms"]]
    L += ["| arm | " + " | ".join("%g GB" % V for V in result["budgets"]) + " |",
          "|---|" + "---:|" * len(result["budgets"])]
    for n in names:
        cells = []
        for V, row in result["budgets"].items():
            a = row["arms"].get(n)
            cells.append("%.3f" % a["s_per_token"] if a and a["feasible"] else "-")
        L.append("| %s | %s |" % (n, " | ".join(cells)))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ stage L (live)


class ScaledTimes:
    """PassTimes with the live/H19 ratio of each engine applied (sustained passes are
    slower than H19's cooled ones): the stage-R model, calibrated by stage L."""

    def __init__(self, base: PassTimes, f_standard: float, f_w12: float):
        self.base, self.f_standard, self.f_w12 = base, f_standard, f_w12

    def standard(self, budget_gb: float, n: int):
        t = self.base.standard(budget_gb, n)
        return None if t is None else t * self.f_standard

    def by_streamed(self, streamed_gb: float, n: int) -> float:
        return self.base.by_streamed(streamed_gb, n) * self.f_w12

    def streamed_at(self, budget_gb: float) -> float:
        return self.base.streamed_at(budget_gb)


def live_arm(run: pathlib.Path) -> dict:
    """One live run (one method): totals, per-case sums for pairing, mean pass time."""
    s = json.loads((run / "live_summary.json").read_text(encoding="utf-8"))
    methods = [m for m in s["methods"] if m != "ar"]
    method = methods[0]
    per_case = collections.defaultdict(lambda: {"target": 0.0, "planner": 0.0, "draft": 0.0,
                                                "calls": 0, "tokens": 0, "passes": 0, "nodes": 0})
    with (run / "live_traces.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["method"] != method:
                continue
            c = per_case[r["case_id"]]
            c["target"] += r.get("target_seconds") or 0.0
            c["planner"] += r.get("planner_seconds") or 0.0
            c["draft"] += r.get("oracle_seconds") or 0.0
            c["calls"] += len(r.get("draft_calls") or [])
            c["tokens"] += int(r["committed"])
            c["passes"] += 1
            c["nodes"] += int(r.get("nodes") or 0)
    m = s["methods"][method]
    passes = sum(c["passes"] for c in per_case.values())
    return {"run": str(run), "method": method, "summary": m, "per_case": dict(per_case),
            "mean_pass_s": sum(c["target"] for c in per_case.values()) / max(passes, 1),
            "mean_nodes": sum(c["nodes"] for c in per_case.values()) / max(passes, 1),
            "requests_path": str(run / "live_requests.jsonl")}


def _paired(a: dict, b: dict, t_call_a: float, t_call_b: float, n_boot: int = 2000,
            seed: int = 0, only=None) -> dict:
    """Speed-up of b over a on shared cases with equal tokens, draft steps at the
    deployment-kernel model (same for both), 95 % paired bootstrap over prompts.
    ``only``: restrict to these cases (the requests the wall-clock pairing kept, i.e.
    every committed token checked equal to plain decoding in both arms)."""
    cases = sorted(c for c in a["per_case"] if c in b["per_case"]
                   and a["per_case"][c]["tokens"] == b["per_case"][c]["tokens"] > 0
                   and (only is None or c in only))

    def sec(arm, t_call, cs):
        return sum(arm["per_case"][c]["target"] + arm["per_case"][c]["planner"]
                   + arm["per_case"][c]["calls"] * t_call for c in cs)
    if not cases:
        return {"cases": 0}
    ratio = sec(a, t_call_a, cases) / sec(b, t_call_b, cases)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = list(rng.choice(cases, size=len(cases), replace=True))
        boots.append(sec(a, t_call_a, pick) / sec(b, t_call_b, pick))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"cases": len(cases), "speedup": float(ratio), "ci95": [float(lo), float(hi)]}


def final(cells: list[dict], geom: dict, times: PassTimes, live: dict, awq_bytes=None,
          V: float = 20.0, budgets=(16.0, 20.0)) -> dict:
    """Stage L: calibrate the pass-time model on the live runs at V, recompute stage R
    with it, and pair our live run with each live contender."""
    from .live_comparison import compare_requests, read_requests
    ours = live["ours"]
    a_ours = arm_for("compact:Qwen/Qwen3-14B,kind=split,m=3", "qwen3-14b-hi3t", geom, awq_bytes)
    pred = pass_time(a_ours, V, int(ours["mean_nodes"]) + 1, times, geom)
    f_w12 = ours["mean_pass_s"] / pred
    fs, rows = [], {}
    t_ours = LAUNCH_S_PER_LAYER * a_ours["layers"] + a_ours["draft_bytes"] / DRAFT_BW
    for name, arm_live in live.items():
        if name == "ours":
            continue
        a = arm_live["arm"]
        p = pass_time(a, V, int(arm_live["mean_nodes"]) + 1, times, geom)
        f = arm_live["mean_pass_s"] / p if p else None     # None: no replay pass model fits
        if f is not None:
            fs.append(f)
        t_call = LAUNCH_S_PER_LAYER * a["layers"] + a["draft_bytes"] / DRAFT_BW
        wall = compare_requests(read_requests(pathlib.Path(arm_live["requests_path"]),
                                              arm_live["method"]),
                                read_requests(pathlib.Path(ours["requests_path"]), ours["method"]))
        paired = _paired(arm_live, ours, t_call, t_ours, only=set(wall.get("paired_cases", [])))
        red = wall.get("latency_reduction")
        ci = wall.get("latency_reduction_ci95")
        rows[name] = {"method": arm_live["method"], "mean_pass_s": arm_live["mean_pass_s"],
                      "model_pass_s": p, "live_over_model": f,
                      "tau": arm_live["summary"]["tokens_per_pass"],
                      "speedup_modelled_draft": paired,
                      "speedup_wall": None if red is None else 1.0 / (1.0 - red),
                      "speedup_wall_ci95": None if not ci else [1 / (1 - ci[0]), 1 / (1 - ci[1])],
                      "output_length_sensitivity": wall["output_length_sensitivity"],
                      "exact": wall.get("exact_on_paired_requests"),
                      "verifier_errors": wall.get("verifier_errors"),
                      "tie_stops": wall.get("tie_stops"),
                      "tokens_checked_fraction": wall.get("tokens_checked_fraction"),
                      "excluded": wall.get("excluded_cases", {}),
                      "paired_wall_cases": len(wall.get("paired_cases", []))}
    f_std = float(np.mean(fs)) if fs else 1.0
    calibrated = analyze(cells, geom, ScaledTimes(times, f_std, f_w12), budgets, awq_bytes)
    return {"V": V, "ours": {"method": ours["method"], "mean_pass_s": ours["mean_pass_s"],
                             "model_pass_s": pred, "live_over_model": f_w12,
                             "tau": ours["summary"]["tokens_per_pass"]},
            "contenders": rows, "f_standard": f_std, "f_w12": f_w12, "calibrated": calibrated}


def final_report(stage_r: dict, fin: dict) -> str:
    def verdict(row):
        return "speedup" in row and row["decisive"]
    r16, r20 = stage_r["budgets"].get(16.0, {}), stage_r["budgets"].get(20.0, {})
    c16, c20 = fin["calibrated"]["budgets"].get(16.0, {}), fin["calibrated"]["budgets"].get(20.0, {})
    live_ok = all(row["speedup_modelled_draft"].get("cases", 0) >= 6
                  and row["speedup_modelled_draft"]["speedup"] >= 1.25
                  and row["speedup_modelled_draft"]["ci95"][0] >= 1.10
                  and row.get("verifier_errors", 1) == 0     # no mismatch beyond a near tie
                  for row in fin["contenders"].values()) and bool(fin["contenders"])
    win = verdict(r16) and verdict(r20) and verdict(c16) and verdict(c20) and live_ok
    L = ["# The decisive test: final result", "",
         "**Verdict: %s.**" % ("DECISIVE WIN: publish" if win else "NO DECISIVE WIN by the "
                               "pre-registered rule (DECISION_RULES.md section 12)"), ""]
    L += ["## Stage R (replay acceptance on the 14B's 512-token answers, H19 pass times)", ""]
    L += report(stage_r).splitlines()[4:]
    L += ["", "## Stage L (live on the real streamed 14B at %g GB, held-out prompts)" % fin["V"], "",
          "| arm | planner | tokens/pass | mean pass (live) | model | live/model | "
          "speed-up of ours (draft kernels modelled) [95 %] | speed-up of ours (wall) [95 %] | "
          "verifier errors; near-tie stops (theirs/ours); tokens checked against plain "
          "decoding (theirs/ours) |", "|---|---|---:|---:|---:|---:|---|---|---|"]
    o = fin["ours"]
    L.append("| ours: own 3 high bits (W12 engine) | %s | %.2f | %.2f s | %.2f s | %.2f | - | - | - |"
             % (o["method"], o["tau"], o["mean_pass_s"], o["model_pass_s"], o["live_over_model"]))
    for name, row in fin["contenders"].items():
        p = row["speedup_modelled_draft"]
        wall_ci = row.get("speedup_wall_ci95")
        speedup_wall = "%.2fx" % row["speedup_wall"] if row["speedup_wall"] else "-"
        if wall_ci:
            speedup_wall += " [%.2f, %.2f] (%d prompts)" % (*wall_ci, row["paired_wall_cases"])
        L.append("| %s | %s | %.2f | %.2f s | %s | %s | %s | %s | %s |" % (
            name, row["method"], row["tau"], row["mean_pass_s"],
            "%.2f s" % row["model_pass_s"] if row["model_pass_s"] else "-",
            "%.2f" % row["live_over_model"] if row["live_over_model"] else "-",
            "%.2fx [%.2f, %.2f] (%d prompts)" % (p["speedup"], p["ci95"][0], p["ci95"][1], p["cases"])
            if p.get("cases") else "-",
            speedup_wall,
            "%s; %s; %s" % (row.get("verifier_errors"),
                            "%d/%d" % (row["tie_stops"]["control"], row["tie_stops"]["candidate"])
                            if row.get("tie_stops") else "-",
                            "%.0f%%/%.0f%%" % (100 * row["tokens_checked_fraction"]["control"],
                                               100 * row["tokens_checked_fraction"]["candidate"])
                            if row.get("tokens_checked_fraction") else "-")))
    sensitivity = [(name, row["output_length_sensitivity"]) for name, row in fin["contenders"].items()
                   if row.get("output_length_sensitivity", {}).get("speedup") is not None]
    if sensitivity:
        L += ["", "Wall-clock sensitivity using actual output lengths on unflagged prompt pairs "
              "without verifier errors, including requests shorter than the reference after a near tie:", ""]
        for name, row in sensitivity:
            interval = row["speedup_ci95"]
            ci_text = " [%.2f, %.2f]" % tuple(interval) if interval else ""
            L.append("- %s: %.2fx%s (%d prompts, %d with a shorter request after a near tie)"
                     % (name, row["speedup"], ci_text, len(row["cases"]), len(row["short_after_tie_cases"])))
    L += ["", "Exactness: a verifier error (a committed token that differs from plain decoding "
          "beyond a near tie) anywhere in either arm fails stage L. A near-tie stop (logit gap "
          "<= 0.5 between two computation orders) is not an error; the run then follows the "
          "target's own text, whose later tokens are counted as unchecked above."]
    L += ["", "## Stage R recomputed with the live pass times (engine factors: standard %.2f, "
          "W12 %.2f)" % (fin["f_standard"], fin["f_w12"]), ""]
    L += report(fin["calibrated"]).splitlines()[4:]
    return "\n".join(L) + "\n"
