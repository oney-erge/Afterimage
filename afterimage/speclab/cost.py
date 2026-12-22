"""Cost profiles: what a target pass, a draft call and planning cost on a machine.

``T(n)`` is the time of one target pass that processes ``n`` new positions
(the previous pass's bonus token plus ``n - 1`` tree nodes), ``t_d(m)`` the
time of one draft forward over ``m`` new positions. Profiles are either
*measured* (points from H19 or ``speclab calibrate-cost``), or *assumed*
(a roofline ``T(n) = T1 * max(1, n / n_knee)``), and every report names which
kind produced a number. Prefill is excluded: it is identical across methods.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    """Piecewise-linear interpolation, linear extrapolation past the last point."""
    xs_a = np.asarray(xs, dtype=float)
    ys_a = np.asarray(ys, dtype=float)
    if x <= xs_a[0]:
        return float(ys_a[0])
    if x <= xs_a[-1]:
        return float(np.interp(x, xs_a, ys_a))
    if len(xs_a) == 1:
        return float(ys_a[0])
    slope = (ys_a[-1] - ys_a[-2]) / (xs_a[-1] - xs_a[-2])
    return float(ys_a[-1] + max(0.0, slope) * (x - xs_a[-1]))


@dataclasses.dataclass
class CostProfile:
    name: str
    kind: str  # "measured" | "assumed" | "parametric"
    target_n: list[float]
    target_s: list[float]
    draft_m: list[float]
    draft_s: list[float]
    planner_scale: float = 1.0  # multiply measured planner time (0 = ignore it)
    target_bytes_per_pass: float | None = None
    notes: str = ""
    # cost of one call of a draft source relative to the primary drafter
    # (measured, or estimated from parameter counts); missing sources count 1.0
    draft_scale: dict = dataclasses.field(default_factory=dict)

    def target_pass(self, n_new: int) -> float:
        return _interp(self.target_n, self.target_s, max(1, n_new))

    def draft_call(self, m: int, source: str | None = None) -> float:
        scale = self.draft_scale.get(source, 1.0) if source else 1.0
        return scale * _interp(self.draft_m, self.draft_s, max(1, m))

    @property
    def t1(self) -> float:
        return self.target_pass(1)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "CostProfile":
        return cls(**data)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "CostProfile":
        return cls.from_json(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))


def roofline(name: str, t1: float, n_knee: float, td1: float, m_knee: float = 64,
             kind: str = "parametric", notes: str = "",
             bytes_per_pass: float | None = None) -> CostProfile:
    """T(n) = t1 * max(1, n / n_knee); t_d(m) = td1 * max(1, m / m_knee)."""
    grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    return CostProfile(
        name=name, kind=kind,
        target_n=grid, target_s=[t1 * max(1.0, n / n_knee) for n in grid],
        draft_m=grid, draft_s=[td1 * max(1.0, m / m_knee) for m in grid],
        target_bytes_per_pass=bytes_per_pass, notes=notes)


def from_h19(path: str | pathlib.Path, case_id: str | None, draft_ms: float,
             name: str | None = None) -> CostProfile:
    """Build a measured target curve from a scripts/run_h19_candidate_sweep.py result.

    H19 appends N synthetic candidate positions to a prompt, so N maps to our
    n_new directly. The draft is not part of H19, so its per-call cost is given.
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    curves = data["candidate_amortization_curves_by_case"]
    if case_id is None:
        case_id = sorted(curves)[0]
    points = curves[case_id]
    points = sorted(points, key=lambda p: p["candidate_positions"])
    grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    return CostProfile(
        name=name or "h19-%s" % case_id, kind="measured",
        target_n=[p["candidate_positions"] for p in points],
        target_s=[p["median_seconds"] for p in points],
        draft_m=grid, draft_s=[draft_ms / 1000.0] * len(grid),
        notes="target curve from %s (case %s); draft per call assumed %.1f ms"
              % (pathlib.Path(path).name, case_id, draft_ms))


def builtin_profiles() -> dict[str, CostProfile]:
    """Named profiles. Numbers come from the repo's measurements where they
    exist; every number that is not measured is labelled as assumed."""
    return {
        # 14 s target sweep and ~28 ms draft token: docs/HYPOTHESIS_LINEAGE.md
        # (H11 row). The knee is NOT measured yet (that is H19): 64 is assumed.
        "stream-3080-qwen14b": roofline(
            "stream-3080-qwen14b", t1=14.0, n_knee=64, td1=0.028, kind="assumed",
            bytes_per_pass=20.3e9,
            notes="T1=14 s and draft 28 ms/call from H11 notes; knee 64 assumed "
                  "until H19 measures it; 20.3 GB compressed Qwen3-14B per pass"),
        # A resident 8B-class target on a large GPU, for contrast with the
        # regime most papers measure. Illustrative, not measured here.
        "resident-gpu-illustrative": roofline(
            "resident-gpu-illustrative", t1=0.020, n_knee=64, td1=0.006,
            kind="assumed", notes="illustrative resident target; not measured"),
    }


def regime_sweep(ratios=(1, 3, 10, 30, 100, 300, 1000, 3000, 10000),
                 td1: float = 0.028, n_knee: float = 64) -> list[CostProfile]:
    """Parametric profiles with T1 / t_d spanning resident to streamed regimes."""
    return [roofline("ratio-%g" % r, t1=td1 * r, n_knee=n_knee, td1=td1,
                     notes="T1/t_d = %g" % r) for r in ratios]


def monotone(values: list[float]) -> list[float]:
    """Least-squares non-decreasing fit (pool adjacent violators): a pass with more
    tokens cannot be faster, so measured dips are noise and get pooled."""
    blocks = [[v, 1] for v in values]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1])
            w = blocks[i][1] + blocks[i + 1][1]
            blocks[i:i + 2] = [[v / w, w]]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, w in blocks:
        out += [v] * w
    return out


def measure_resident(target, draft, ctx_target, ctx_draft,
                     ns=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                     name: str = "resident-measured", repeats: int = 7) -> CostProfile:
    """Measure T(n) and t_d(m) for resident CausalLM models on this machine."""
    target_s = monotone([target.time_pass(ctx_target, n, repeats) for n in ns])
    draft_s = monotone([draft.time_pass(ctx_draft, n, repeats) for n in ns])
    return CostProfile(name=name, kind="measured", target_n=list(ns), target_s=target_s,
                       draft_m=list(ns), draft_s=draft_s,
                       notes="measured by speclab calibrate-cost: target %s, draft %s"
                             % (target.name, draft.name))


def stream_from_h19(h19_path: str | pathlib.Path, draft_m: list, draft_s: list,
                    name: str = "stream-measured") -> CostProfile:
    """Streamed-target cost measured on this machine: the target curve from an H19
    sweep (median seconds per candidate count, averaged over its prompts, made
    monotone) and the draft curve measured on the same GPU."""
    data = json.loads(pathlib.Path(h19_path).read_text(encoding="utf-8"))
    curves = data["candidate_amortization_curves_by_case"]
    by_n: dict = {}
    for points in curves.values():
        for p in points:
            by_n.setdefault(p["candidate_positions"], []).append(p["median_seconds"])
    ns = sorted(by_n)
    ts = monotone([float(np.mean(by_n[n])) for n in ns])
    return CostProfile(
        name=name, kind="measured", target_n=ns, target_s=ts,
        draft_m=list(draft_m), draft_s=list(draft_s),
        notes="target %s streamed from %s (vram budget %s GB), H19 %s; draft measured on "
              "this GPU" % (data.get("model", "?"), pathlib.Path(data.get("store", "?")).name,
                            data.get("vram_budget_gb"), pathlib.Path(h19_path).name))
