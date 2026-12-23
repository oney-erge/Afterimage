"""M26 co-design: drafter, tree budget and weight placement under one GPU-memory budget.

The question the paper's core asks: on a weight-streamed target, should the next GB of
GPU memory keep more target weights resident (fewer bytes streamed per pass), or hold
a bigger drafter (more tokens per pass), or hold the target's own high bits, which do
both at once (M27, hibits.py)? Chosen separately (the usual practice: a fixed small
drafter, all remaining memory to placement, tree sized last) versus jointly.

Inputs, all measured:

* the compressed store's geometry (bytes per layer, coded exponent bits) from its
  manifest;
* H19 sweeps of the streamed pass, time per pass against tokens per pass, at one or
  more VRAM budgets (scripts/run_h19_candidate_sweep.py);
* per drafter, tokens per pass, draft seconds and planner seconds per pass for the
  published best-first planner (SpecExec) at several tree sizes, from quick-check cells
  (summary.json of each cell).

Pass-time model. With ``B`` bytes streamed per pass and ``n`` tokens per pass, two
bounding forms, both calibrated on the H19 measurement:

* ``sum``: T(n, B) = T_meas(n) + b (B - B_meas). Streaming and computation do not
  overlap; every resident byte saves b seconds whatever the tree size.
* ``max``: T(n, B) = F + max(b B, K(n)). They overlap (the engine prefetches the next
  layer while computing this one); once the tree's computation K(n) exceeds the
  streaming time, more residency buys nothing, and the memory is better spent on the
  drafter. This is where the tree size changes the best placement.

With H19 at two or more budgets, ``b`` is fitted from the change in T(1) and the form
that predicts the other budgets better is reported (``auto``); with one budget both
are reported, and the report says whether the decision depends on which holds.

Tree-aware placement at tensor level (H6.5 re-solved on traces recorded during tree
passes) is ``tree_aware_placement``; it needs live traces (live.py, ``trace_engine``).
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re

import numpy as np

GB = 1e9
# BF16 weight sizes when the hub cannot be asked (GB)
KNOWN_GB = {"qwen3-0.6b": 1.19, "qwen3-1.7b": 3.44, "qwen3-4b": 8.05, "qwen3-8b": 16.38,
            "qwen3-14b": 29.54, "llama-3.2-1b-instruct": 2.47,
            "llama-3.2-3b-instruct": 6.43}


# ------------------------------------------------------------------ store geometry

@dataclasses.dataclass
class Geometry:
    total_bytes: float
    n_layers: int
    layer_bytes: float          # mean compressed bytes per decoder layer
    other_bytes: float          # embeddings, output head, norms
    exponent_bits: float        # coded exponent bits per weight
    model: str = ""

    @classmethod
    def from_manifest(cls, path: str | pathlib.Path) -> "Geometry":
        from .hibits import exponent_bits
        manifest = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        layers: dict[int, float] = {}
        other = 0.0
        for key, meta in manifest["tensors"].items():
            size = float(meta.get("comp_bytes") or meta.get("raw_bytes") or 0)
            m = re.search(r"\.layers\.(\d+)\.", key)
            if m:
                layers[int(m.group(1))] = layers.get(int(m.group(1)), 0.0) + size
            else:
                other += size
        total = sum(layers.values()) + other
        return cls(total_bytes=total, n_layers=len(layers),
                   layer_bytes=float(np.mean(list(layers.values()))) if layers else 0.0,
                   other_bytes=other, exponent_bits=exponent_bits(manifest),
                   model=str(manifest.get("model_id", "")))

    def high_bytes(self, m: int) -> float:
        """Bytes of every tensor's high planes (sign, coded exponent, m mantissa bits)."""
        from .hibits import plane_fractions
        return plane_fractions(m, self.exponent_bits)[0] * self.total_bytes


# ------------------------------------------------------------------ pass-time model

@dataclasses.dataclass
class StreamFit:
    budget_gb: float
    streamed_bytes: float            # measured bytes per pass at this budget
    ns: list[int]
    wall: list[float]                # median seconds per pass
    compute: list[float]             # median non-I/O seconds per pass
    b: float                         # seconds per streamed byte
    fixed: float                     # F of the max form

    @classmethod
    def from_h19(cls, path: str | pathlib.Path, b: float | None = None) -> "StreamFit":
        from .cost import monotone
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        rows = data.get("rows") or []
        if not rows:
            raise ValueError("%s has no per-pass rows" % path)
        by_n: dict[int, list[dict]] = {}
        for r in rows:
            by_n.setdefault(int(r["candidate_positions"]), []).append(r)
        ns = sorted(by_n)

        def med(n, f):
            return float(np.median([float(r.get(f) or 0.0) for r in by_n[n]]))
        wall = monotone([med(n, "verification_sweep_seconds") for n in ns])
        compute = monotone([max(0.0, med(n, "compute_seconds")) for n in ns])
        streamed = med(ns[0], "bytes_read")
        if b is None and streamed:
            # reading and decoding are pipelined (prefetch threads decode while the next
            # read runs; on the 5090 read 10.3 s + decode 2.4 s > a 10.7 s pass), so the
            # slower stage sets the streaming rate, never more than the whole pass
            stage = max(med(ns[0], "io_seconds"), med(ns[0], "decode_seconds"))
            b = min(stage, wall[0]) / streamed
        elif b is None:
            b = 0.0
        fixed = max(0.0, wall[0] - b * streamed)
        return cls(budget_gb=float(data.get("vram_budget_gb") or 0.0), streamed_bytes=streamed,
                   ns=ns, wall=wall, compute=compute, b=b, fixed=fixed)

    def _at(self, ys: list[float], n: float) -> float:
        from .cost import _interp
        return _interp(self.ns, ys, max(1.0, n))

    def work(self, n: float) -> float:
        """K(n): seconds of token-dependent work in a pass of n tokens. Where the
        measured pass is clearly longer than its streaming, that excess; otherwise the
        measured non-I/O time (a lower bound while streaming hides it)."""
        excess = self._at(self.wall, n) - self.fixed - self.b * self.streamed_bytes
        return max(excess, self._at(self.compute, n), 0.0)

    def predict(self, n: float, streamed_bytes: float, form: str = "sum") -> float:
        streamed_bytes = max(0.0, streamed_bytes)
        if form == "sum":  # purely additive: no floor from the token work, by design
            return max(self._at(self.wall, n) + self.b * (streamed_bytes - self.streamed_bytes),
                       self.fixed)
        if form == "max":
            return self.fixed + max(self.b * streamed_bytes, self.work(n))
        raise ValueError("form must be sum or max")


def fit_streams(paths: list[str]) -> tuple[list[StreamFit], dict]:
    """One StreamFit per H19 file. With two or more budgets, b is fitted from how T(1)
    changes with the streamed bytes, and each form is scored by how well one budget
    predicts the others (mean absolute relative error over every n)."""
    fits = [StreamFit.from_h19(p) for p in paths]
    info: dict = {"budgets_gb": [f.budget_gb for f in fits], "b_s_per_gb": None,
                  "form_error": None, "form": None}
    if len(fits) >= 2:
        x = np.array([f.streamed_bytes for f in fits])
        y = np.array([f.wall[0] for f in fits])
        if np.ptp(x) > 0:
            b = float(np.polyfit(x, y, 1)[0])
            if b > 0:
                fits = [StreamFit.from_h19(p, b=b) for p in paths]
        errs = {}
        for form in ("sum", "max"):
            e = []
            for i, src in enumerate(fits):
                for j, dst in enumerate(fits):
                    if i == j:
                        continue
                    for n, w in zip(dst.ns, dst.wall):
                        e.append(abs(src.predict(n, dst.streamed_bytes, form) - w) / w)
            errs[form] = float(np.mean(e)) if e else None
        info["form_error"] = errs
        info["form"] = min(errs, key=lambda k: errs[k] if errs[k] is not None else 1e9)
    info["b_s_per_gb"] = fits[0].b * GB
    return fits, info


# ------------------------------------------------------------------ drafters

@dataclasses.dataclass
class Drafter:
    name: str
    vram_gb: float                   # extra GPU memory its weights take
    ns: list[float]                  # tree nodes per pass
    tau: list[float]                 # tokens per pass
    draft_s: list[float]             # draft seconds per pass
    planner_s: list[float]
    resident_bytes_needed: float = 0.0   # high-bit drafter: its planes must be resident
    source: str = ""
    note: str = ""


def _weights_gb(name: str) -> float:
    key = name.split("/")[-1].lower()
    if key in KNOWN_GB:
        return KNOWN_GB[key]
    from .campaign import model_gb
    gb = model_gb(name)
    if gb is None:
        raise ValueError("unknown size of drafter %s" % name)
    return gb


def drafter_from_cell(summary_path: str | pathlib.Path, profile_prefix: str = "stream"
                      ) -> Drafter:
    """The cell's primary drafter: tokens per pass and per-pass draft/planner seconds of
    SpecExec (uncapped) at every tree size the cell ran, under its streamed profile."""
    s = json.loads(pathlib.Path(summary_path).read_text(encoding="utf-8"))
    pts = []
    for m, row in s["eval"]["methods"].items():
        if not m.startswith("specexec:") or "calls=" in m:
            continue
        prof = next((p for p in row["profiles"] if p.startswith(profile_prefix)), None)
        if prof is None:
            continue
        pr = row["profiles"][prof]
        per_pass = pr["seconds_per_token"] * row["tau"]
        share = pr["breakdown_share"]
        pts.append((row["nodes_per_pass"], row["tau"], per_pass * share["draft"],
                    per_pass * share["planner"]))
    if not pts:
        raise ValueError("no SpecExec rows with a %s profile in %s" % (profile_prefix,
                                                                       summary_path))
    pts.sort()
    drafts = s["meta"].get("drafts") or [s["meta"]["sources"][0]]
    primary = drafts[0]
    from .hibits import base_model
    hib = primary.startswith("hibits:")
    return Drafter(name=s["meta"]["sources"][0],
                   vram_gb=0.0 if hib else _weights_gb(base_model(primary)),
                   ns=[p[0] for p in pts], tau=[p[1] for p in pts],
                   draft_s=[p[2] for p in pts], planner_s=[p[3] for p in pts],
                   source="%s (%s)" % (s["meta"].get("cell", "?"),
                                       s["meta"].get("target_model", "?")),
                   note=primary)


def hi_tag(name: str) -> tuple[int, str] | None:
    """(mantissa bits, variant suffix) of a high-bits drafter name: 'qwen3-8b-hi3t' ->
    (3, 't'), the truncated planes the engine stores; 'qwen3-8b-hi3' -> (3, '')."""
    m = re.search(r"-hi(\d)([a-z]*)$", name)
    return (int(m.group(1)), m.group(2)) if m else None


def transfer_hibits(hi_proxy: Drafter, base_proxy: Drafter, base_target: Drafter,
                    geom: Geometry, m: int, proxy_bf16_gb: float, suffix: str = "") -> Drafter:
    """A high-bits drafter for the target, from a measurement on a smaller proxy model:
    tokens per pass scaled by the proxy's ratio to a shared separate drafter (same tree
    sizes), draft time scaled from the proxy's BF16 copy to the target's high-plane
    bytes (draft steps are bandwidth-bound). Labelled as transferred; ``suffix`` keeps
    variants of the same bit count apart (t = truncated, as the engine stores them)."""
    common = [n for n in base_target.ns if n in hi_proxy.ns and n in base_proxy.ns]
    if not common:
        raise ValueError("no common tree sizes between the proxy and target cells")

    def at(d, n, f):
        return getattr(d, f)[d.ns.index(n)]
    hb = geom.high_bytes(m)
    scale = hb / (proxy_bf16_gb * GB)
    return Drafter(
        name="%s-hi%d%s" % ((geom.model or "target").split("/")[-1].lower(), m, suffix),
        vram_gb=0.0,
        ns=common,
        tau=[at(base_target, n, "tau") * at(hi_proxy, n, "tau") / at(base_proxy, n, "tau")
             for n in common],
        draft_s=[at(hi_proxy, n, "draft_s") * scale for n in common],
        planner_s=[at(base_target, n, "planner_s") for n in common],
        resident_bytes_needed=hb, source="transferred from %s" % hi_proxy.source,
        note="tokens/pass x (proxy hi / proxy %s); draft time x %.2f (high planes %.1f GB vs "
             "proxy BF16 %.1f GB)" % (base_proxy.name, scale, hb / GB, proxy_bf16_gb))


# ------------------------------------------------------------------ optimizer

def evaluate(geom: Geometry, fit: StreamFit, d: Drafter, vram_gb: float, reserve_gb: float,
             form: str) -> list[dict]:
    """Every tree size of drafter ``d`` at this budget: residency = what is left after the
    reserve and the drafter's weights (more residency never makes a pass slower)."""
    resident = min(geom.total_bytes, (vram_gb - reserve_gb - d.vram_gb) * GB)
    if resident < 0 or resident < d.resident_bytes_needed:
        return []
    out = []
    for n, tau, ds, ps in zip(d.ns, d.tau, d.draft_s, d.planner_s):
        T = fit.predict(n + 1, geom.total_bytes - resident, form)
        floor = fit.fixed + fit.work(n + 1)
        useful = (geom.total_bytes - fit.work(n + 1) / fit.b) if fit.b > 0 else 0.0
        out.append({"drafter": d.name, "nodes": n, "tau": tau, "pass_s": T,
                    "draft_s": ds, "planner_s": ps, "s_per_token": (T + ds + ps) / tau,
                    "resident_gb": resident / GB, "drafter_gb": d.vram_gb,
                    "streamed_gb": (geom.total_bytes - resident) / GB,
                    "compute_bound": form == "max" and T <= floor + 1e-9,
                    # max form: residency beyond this buys nothing at this tree size
                    "useful_resident_gb": max(0.0, min(geom.total_bytes, useful)) / GB})
    return out


def optimize(geom: Geometry, fits: list[StreamFit], drafters: list[Drafter],
             budgets_gb: list[float], forms=("sum", "max"), sequential: str | None = None
             ) -> dict:
    """For each budget and pass-time form: the joint optimum over (drafter, tree size)
    with the placement taking what is left, against the sequential choice (the smallest
    separate drafter, ``sequential``, all remaining memory to placement, best tree size)
    and against no speculation (one token per pass, all memory to placement). Each budget
    uses the H19 sweep measured nearest to it (hidden computation shows only where
    streaming is short) and that sweep's buffer reserve."""
    if isinstance(fits, StreamFit):
        fits = [fits]
    sep = [d for d in drafters if not d.resident_bytes_needed]
    seq = next((d for d in drafters if d.name == sequential), None) or \
        min(sep, key=lambda d: d.vram_gb)
    result = {"budgets": {}, "sequential_drafter": seq.name}
    for V in budgets_gb:
        fit = min(fits, key=lambda f: abs(f.budget_gb - V))
        reserve_gb = reserve_from_fit(geom, fit)
        per_form = {}
        for form in forms:
            rows = [r for d in drafters for r in evaluate(geom, fit, d, V, reserve_gb, form)]
            if not rows:
                per_form[form] = {"feasible": False}
                continue
            rows.sort(key=lambda r: r["s_per_token"])
            best = rows[0]
            seq_rows = [r for r in rows if r["drafter"] == seq.name]
            seq_best = min(seq_rows, key=lambda r: r["s_per_token"]) if seq_rows else None
            ar_res = min(geom.total_bytes, (V - reserve_gb) * GB)
            ar = fit.predict(1, geom.total_bytes - ar_res, form)
            per_drafter = {}
            for r in rows:
                per_drafter.setdefault(r["drafter"], r)
            per_form[form] = {
                "feasible": True, "best": best, "sequential": seq_best,
                "ar_s_per_token": ar,
                "joint_over_sequential": (seq_best["s_per_token"] / best["s_per_token"]
                                          if seq_best else None),
                "speedup_vs_ar": ar / best["s_per_token"],
                "best_per_drafter": per_drafter}
        bests = {f: v["best"]["drafter"] for f, v in per_form.items() if v.get("feasible")}
        result["budgets"][str(V)] = {"forms": per_form, "h19_budget_gb": fit.budget_gb,
                                     "reserve_gb": reserve_gb,
                                     "decision_depends_on_form": len(set(bests.values())) > 1}
    return result


def reserve_from_fit(geom: Geometry, fit: StreamFit) -> float:
    """GPU memory the engine keeps for buffers at the measured budget: the budget minus
    what it kept resident (total minus streamed bytes)."""
    resident = max(0.0, geom.total_bytes - fit.streamed_bytes)
    return max(0.5, fit.budget_gb - resident / GB)


def report(result: dict, geom: Geometry, fit_info: dict, drafters: list[Drafter]) -> str:
    L = ["# Co-design (M26): drafter, tree size and placement under one memory budget", "",
         "Target store: %s, %.2f GB compressed, %d layers, %.2f coded exponent bits per "
         "weight. Streaming cost %.3f s/GB (%s)." % (
             geom.model or "?", geom.total_bytes / GB, geom.n_layers, geom.exponent_bits,
             fit_info["b_s_per_gb"],
             "fitted across budgets %s" % fit_info["budgets_gb"]
             if len(fit_info["budgets_gb"]) > 1 else "one budget measured"), ""]
    if fit_info.get("form_error"):
        L += ["Pass-time form: **%s** predicts the other budgets better (mean error: %s)."
              % (fit_info["form"], ", ".join("%s %.1f %%" % (k, 100 * v)
                                             for k, v in fit_info["form_error"].items())), ""]
    else:
        L += ["Only one budget measured: both pass-time forms are shown (sum = no overlap, "
              "max = streaming and computation overlap). Where they disagree, an H19 sweep "
              "at a second budget decides.", ""]
    L += ["Drafters:", ""]
    for d in drafters:
        L.append("- **%s**: %.1f GB extra%s; tree sizes %s; tokens/pass %s; from %s%s" % (
            d.name, d.vram_gb, ", needs %.1f GB of its planes resident"
            % (d.resident_bytes_needed / GB) if d.resident_bytes_needed else "",
            [int(n) for n in d.ns], [round(t, 2) for t in d.tau], d.source,
            " (%s)" % d.note if d.note and d.resident_bytes_needed else ""))
    L += ["", "| VRAM GB | form | joint best | nodes | tokens/pass | resident GB | s/token "
          "| sequential (%s) s/token | joint gain | vs no speculation |" % result[
              "sequential_drafter"], "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for V, row in result["budgets"].items():
        for form, v in row["forms"].items():
            if not v.get("feasible"):
                L.append("| %s | %s | infeasible | | | | | | | |" % (V, form))
                continue
            b, s = v["best"], v["sequential"]
            L.append("| %s | %s | %s | %d | %.2f | %.1f | %.3f | %s | %s | %.2fx |" % (
                V, form, b["drafter"], b["nodes"], b["tau"], b["resident_gb"],
                b["s_per_token"], "%.3f" % s["s_per_token"] if s else "-",
                "%.3fx" % v["joint_over_sequential"] if v["joint_over_sequential"] else "-",
                v["speedup_vs_ar"]))
    dep = [V for V, row in result["budgets"].items() if row["decision_depends_on_form"]]
    L += ["", "Decision depends on the pass-time form at budgets: %s." % (dep or "none")]
    gains = [v["joint_over_sequential"] for row in result["budgets"].values()
             for v in row["forms"].values() if v.get("feasible") and v["joint_over_sequential"]]
    if gains:
        L += ["Largest joint gain over the sequential choice: **%.3fx**; the co-design "
              "claim needs >= 1.05x at a budget the streamed regime uses (DECISION_RULES.md "
              "section 8), confirmed live." % max(gains)]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ tensor level (H6.5)

def tree_aware_placement(manifest_path, traces_single: list, traces_tree: list,
                         vram_budget_gb: float, ram_budget_gb: float, h2d_gbps: float,
                         search_iterations: int = 256, seed: int = 0) -> dict:
    """H6.5 solved on single-token traces and on tree-pass traces (both recorded live on
    disjoint prompts), each scored on the tree-pass traces: how much faster a tree pass
    is with the placement re-planned for it (the tree-aware element of M26)."""
    from afterimage.runtime.critical_path import TraceRecorder
    from afterimage.runtime.h65_planner import _option_map, _ReplayScorer, optimize_h65_plan
    manifest = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
    single = [TraceRecorder.load(p) for p in traces_single]
    tree = [TraceRecorder.load(p) for p in traces_tree]
    kw = dict(vram_budget_gb=vram_budget_gb, ram_budget_gb=ram_budget_gb, h2d_gbps=h2d_gbps,
              search_iterations=search_iterations, seed=seed,
              require_live_validation=False, live_validation_eligible=False)
    plan_1 = optimize_h65_plan(manifest, single, **kw).candidate_plan
    # the tree search starts from the single-token plan (same placements, re-expressed in
    # the tree traces' option space), so it can only match or improve on it
    seeded = True
    try:
        opts = _option_map(manifest, tree, h2d_gbps)
        seed_choices = {k: opts[k][c.name] for k, c in plan_1.choices.items()}
        plan_t = optimize_h65_plan(manifest, tree, extra_seed_choices=seed_choices,
                                   **kw).candidate_plan
    except (KeyError, ValueError):
        seeded = False
        plan_t = optimize_h65_plan(manifest, tree, **kw).candidate_plan
    scorer = _ReplayScorer(manifest, tree, h2d_gbps=h2d_gbps, fragmentation_penalty_weight=0.0)
    t1 = scorer.replay(plan_1.choices)
    tt = scorer.replay(plan_t.choices)
    # the search's own objective (risk-adjusted, as H6.5 optimises it) on the same traces
    risk = _ReplayScorer(manifest, tree, h2d_gbps=h2d_gbps, fragmentation_penalty_weight=0.0,
                         risk_penalty_weight=1.0)
    differ = sum(1 for k in plan_t.choices
                 if k in plan_1.choices and plan_1.choices[k].name != plan_t.choices[k].name)
    return {"single_plan_on_tree_s": t1, "tree_plan_on_tree_s": tt,
            "tree_aware_gain": t1 / tt if tt else None,
            "objective_single_plan": risk.objective(plan_1.choices),
            "objective_tree_plan": risk.objective(plan_t.choices),
            "tensors_placed_differently": differ,
            "tree_search_seeded_with_single_plan": seeded,
            "traces": {"single": len(single), "tree": len(tree)},
            "note": "replay of every tree trace; H6.5 itself scores held-out traces and needs "
                    "live validation before a plan counts (docs/h65/README.md)"}


def run(campaign_dir: pathlib.Path, h19_paths: list[str], manifest: str, budgets: list[float],
        out: pathlib.Path, proxy_bf16_gb: float | None = None, log=print) -> dict:
    """Co-design from a quick-check campaign: every cell's primary drafter on the main
    target (the 14B), high-bits drafters transferred from the proxy cells (the 8B)."""
    geom = Geometry.from_manifest(manifest)
    fits, info = fit_streams(h19_paths)
    cells = {}
    for p in sorted(campaign_dir.glob("cells/*/T0/run/summary.json")):
        if json.loads(p.read_text(encoding="utf-8"))["meta"].get("role") == "long":
            continue  # longer answers: a different regime, not mixed into the curves
        try:
            cells[p.parts[-4]] = drafter_from_cell(p)
        except ValueError as exc:
            log("skip %s: %s" % (p.parts[-4], exc))
    # the same drafter on the same target in several cells (e.g. the budget follow-up's
    # larger trees): one curve over every tree size measured
    by_name: dict = {}
    for c, d in list(cells.items()):
        key = (d.name, d.source.split("(")[-1])
        if key in by_name:
            first = cells[by_name[key]]
            pts = {n: (n, t, ds, ps) for n, t, ds, ps in
                   zip(first.ns, first.tau, first.draft_s, first.planner_s)}
            pts.update({n: (n, t, ds, ps) for n, t, ds, ps in
                        zip(d.ns, d.tau, d.draft_s, d.planner_s) if n not in pts})
            merged = sorted(pts.values())
            first.ns, first.tau, first.draft_s, first.planner_s = (
                [x[i] for x in merged] for i in range(4))
            del cells[c]
        else:
            by_name[key] = c
    target_model = geom.model or ""
    s_meta = {c: json.loads(p.read_text(encoding="utf-8"))["meta"]
              for c, p in ((p.parts[-4], p) for p in
                           campaign_dir.glob("cells/*/T0/run/summary.json"))}
    main = [c for c, m in s_meta.items() if m.get("target_model") == target_model] or \
        [c for c in cells if c.startswith("q14b")]
    drafters = [cells[c] for c in main if c in cells]
    for d in drafters:  # high-bits drafters measured on the target itself
        hit = re.search(r"-hi(\d)", d.name)
        if not hit:
            continue
        m = int(hit.group(1))
        d.resident_bytes_needed = geom.high_bytes(m)
        try:
            bf16 = _weights_gb(target_model) * GB
        except ValueError:
            bf16 = 0.0
        if bf16 > 0:  # draft steps timed on a BF16 copy: scale to the high planes' bytes
            scale = d.resident_bytes_needed / bf16
            d.draft_s = [x * scale for x in d.draft_s]
            d.note = "draft time x %.2f (high planes vs BF16 copy)" % scale
    # high-bits drafters measured on a proxy target: transfer through a shared drafter
    proxies = [c for c in cells if c not in main]
    for c in proxies:
        d = cells[c]
        tag = hi_tag(d.name)
        if tag is None:
            continue
        m, suffix = tag
        proxy_target = s_meta[c].get("target_model")
        base_proxy = next((cells[x] for x in proxies if s_meta[x].get("target_model")
                           == proxy_target and "-hi" not in cells[x].name), None)
        base_target = next((x for x in drafters if base_proxy and x.name == base_proxy.name),
                           None)
        if base_proxy is None or base_target is None:
            log("cannot transfer %s: no shared separate drafter on both targets" % d.name)
            continue
        bf16 = proxy_bf16_gb or _weights_gb(proxy_target)
        drafters.append(transfer_hibits(d, base_proxy, base_target, geom, m, bf16, suffix))
    if not drafters:
        raise ValueError("no drafter cells for %s in %s" % (target_model, campaign_dir))
    result = optimize(geom, fits, drafters, budgets)
    result.update({"fit": info, "geometry": dataclasses.asdict(geom),
                   "drafters": [dataclasses.asdict(d) for d in drafters]})
    out.mkdir(parents=True, exist_ok=True)
    (out / "codesign.json").write_text(json.dumps(result, indent=1, default=float),
                                       encoding="utf-8")
    (out / "CODESIGN.md").write_text(report(result, geom, info, drafters), encoding="utf-8")
    log("wrote %s" % (out / "CODESIGN.md"))
    return result
