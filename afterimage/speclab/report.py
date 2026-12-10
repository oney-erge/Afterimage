"""Markdown tables and figures for a speclab run.

Figures follow TEST_FRAMEWORK.md section 9. Colour follows the method family
(fixed slot order from a validated categorical palette), never its rank;
autoregressive decoding is a grey reference line, not a series. Every number
in a figure is also in summary.md, which is the table view. Figures need
matplotlib; without it only the tables are written.
"""
from __future__ import annotations

import collections
import math
import pathlib

# fixed colour slots (validated palette order); families not listed are drawn grey
# or only appear in tables. OPT-Tree builds the same trees as SpecExec here.
FAMILY_ORDER = ["chain", "specexec", "sequoia", "cost-aware", "belief", "beliefspec", "rl",
                "mix"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
           "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def family_of(method: str) -> str:
    fam = method.split(":")[0].split("@")[0]
    return "sequoia" if fam == "sequoia-hw" else fam


def color_of(method: str) -> str:
    fam = family_of(method)
    return PALETTE[FAMILY_ORDER.index(fam)] if fam in FAMILY_ORDER else TEXT2


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return ("%%.%df" % nd) % x


def best_per_family(calib_summary: dict, profile: str) -> dict[str, str]:
    """Each family's method with the highest speedup on the CALIBRATION split."""
    best: dict[str, tuple[float, str]] = {}
    for method, m in calib_summary["methods"].items():
        prof = m["profiles"].get(profile)
        if prof is None or method == "ar":
            continue
        if "@" in method and not method.endswith("@" + profile):
            continue  # tuned for another profile
        fam = family_of(method) + ("-hw" if method.startswith("sequoia-hw") else "")
        if fam not in best or prof["speedup_vs_ar"] > best[fam][0]:
            best[fam] = (prof["speedup_vs_ar"], method)
    return {fam: method for fam, (_, method) in sorted(best.items())}


def markdown(summary: dict, profiles: list[str], checks: dict | None = None,
             picks: dict | None = None, title: str = "speclab run") -> str:
    lines = ["# %s" % title, ""]
    lines += ["Pooled over passes; 95 % CI from a cluster bootstrap over prompts. "
              "Times are **predicted** from the named cost profile unless the "
              "profile kind is `measured`.", ""]
    for p in summary["profiles"]:
        lines.append("- profile `%s` (%s): T(1) = %.4g s; %s"
                     % (p["name"], p["kind"], p["target_s"][0], p["notes"]))
    lines += ["", "## Acceptance (hardware independent)", "",
              "| method | cases | passes | tokens/pass [95% CI] | nodes/pass | tokens per node "
              "| draft calls/pass | planner ms/pass |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    from .registry import classify
    order = sorted(summary["methods"], key=lambda k: (classify(k)[0] or 99, family_of(k), k))

    def label(k):
        rank, mid, tier = classify(k)
        return k if mid == "base" else "%s (%s, %s)" % (k, mid, tier)
    for k in order:
        m = summary["methods"][k]
        lo, hi = m["tau_ci"]
        lines.append("| %s | %d | %d | %s [%s, %s] | %s | %s | %s | %s |" % (
            label(k), m["cases"], m["passes"], _fmt(m["tau"]), _fmt(lo), _fmt(hi),
            _fmt(m["nodes_per_pass"], 1), _fmt(m["node_efficiency"], 3),
            _fmt(m["draft_calls_per_pass"], 1), _fmt(m["planner_ms_per_pass"], 2)))
    for pname in profiles:
        lines += ["", "## Time under `%s`" % pname, "",
                  "| method | s/token | speedup vs AR [95% CI] | vs chain:k=8 [95% CI] "
                  "| target / draft / planner share | GB streamed/token |",
                  "|---|---:|---|---|---|---:|"]
        for k in order:
            prof = summary["methods"][k]["profiles"].get(pname)
            if not prof:
                continue
            ci = prof["speedup_vs_ar_ci"]
            c8 = prof.get("speedup_vs_chain:k=8")
            c8ci = prof.get("speedup_vs_chain:k=8_ci", (None, None))
            share = prof["breakdown_share"]
            lines.append("| %s | %s | %s [%s, %s] | %s | %s / %s / %s | %s |" % (
                label(k), _fmt(prof["seconds_per_token"], 4), _fmt(prof["speedup_vs_ar"]),
                _fmt(ci[0]), _fmt(ci[1]),
                "-" if c8 is None else "%s [%s, %s]" % (_fmt(c8), _fmt(c8ci[0]), _fmt(c8ci[1])),
                _fmt(share["target"]), _fmt(share["draft"]), _fmt(share["planner"]),
                _fmt(prof.get("streamed_gb_per_token"), 2)))
    if report_profiles_tail := [p for p in profiles if not p.startswith("ratio-")][:1]:
        pname = report_profiles_tail[0]
        lines += ["", "## Tails under `%s` (what a single user feels on bad prompts)" % pname,
                  "", "| method | tokens/pass, worst 10 % of prompts | passes committing 1 "
                  "token | passes accepting >= 2 | s/token, worst 10 % of prompts |",
                  "|---|---:|---:|---:|---:|"]
        for k in order:
            m = summary["methods"][k]
            prof = m["profiles"].get(pname)
            if not prof or "tau_p10_over_prompts" not in m:
                continue
            lines.append("| %s | %s | %s | %s | %s |" % (
                label(k), _fmt(m["tau_p10_over_prompts"]), _fmt(m["share_passes_one_token"]),
                _fmt(m["share_passes_accept_ge2"]),
                _fmt(prof.get("worst10_seconds_per_token"), 4)))
    if picks:
        lines += ["", "## Best configuration per family (chosen on calibration prompts)", ""]
        for pname, fams in picks.items():
            lines.append("- `%s`: %s" % (pname, ", ".join("%s = `%s`" % kv
                                                           for kv in fams.items())))
    tasks = sorted({t for m in summary["methods"].values() for t in m["by_task"]})
    if len(tasks) > 1:
        lines += ["", "## Tokens per pass by task", "",
                  "| method | " + " | ".join(tasks) + " |",
                  "|---|" + "---:|" * len(tasks)]
        for k in order:
            bt = summary["methods"][k]["by_task"]
            lines.append("| %s | %s |" % (k, " | ".join(
                _fmt(bt.get(t, {}).get("tau")) for t in tasks)))
    if checks:
        lines += ["", "## Emulation checks (mode E)", "",
                  "Mismatch = the tree verifier committed a token different from the "
                  "incremental-greedy reference. A tie is a mismatch where the reference "
                  "token's logit was within 0.5 of the target's choice (BF16 rounding "
                  "between computation orders).", "",
                  "| method | cases exact | passes | replay agreement | tie / other mismatches "
                  "| first mismatch |",
                  "|---|---:|---:|---:|---|---|"]
        for k, c in sorted(checks.items()):
            lines.append("| %s | %d/%d | %d | %s | %d / %d | %s |" % (
                k, c["exact_cases"], c["cases"], c["passes"],
                _fmt(c["replay_agreement"], 3), c.get("tie_mismatches", 0),
                c.get("other_mismatches", 0), c["first_mismatch"] or "-"))
    return "\n".join(lines) + "\n"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)


def _end_labels(ax, series, min_gap_px: float = 11.0):
    """Direct labels at line ends (text ink, not series colour), pushed apart
    vertically so labels of lines ending close together do not collide."""
    ends = [(label, xs[-1], ys[-1]) for label, xs, ys in series if xs]
    if not ends:
        return
    ax.figure.canvas.draw()
    to_px = ax.transData.transform
    placed = sorted(((to_px((x, y))[1], label, x, y) for label, x, y in ends))
    adjusted, last = [], None
    for py, label, x, y in placed:
        if last is not None and py - last < min_gap_px:
            py = last + min_gap_px
        adjusted.append((py, label, x, y))
        last = py
    for py, label, x, y in adjusted:
        dy = py - to_px((x, y))[1]
        ax.annotate(label, (x, y), xytext=(6, dy * 72.0 / ax.figure.dpi),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)


def _halo():
    """White ring under each line so crossing and overlapping lines stay legible."""
    from matplotlib import patheffects
    return [patheffects.Stroke(linewidth=4, foreground="white"), patheffects.Normal()]


def figures(summary_eval: dict, summary_calib: dict | None, profiles: list[str],
            outdir: pathlib.Path, regime_profiles: list[str] | None = None) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    methods = summary_eval["methods"]

    # F1 tokens per pass vs budget, one line per budgeted family.
    fams = collections.defaultdict(list)
    for k, m in methods.items():
        fam = family_of(k)
        if fam in ("chain", "sequoia", "specexec") and "@" not in k:
            budget = _budget(k)
            if budget:
                fams[fam].append((budget, m["tau"]))
    if fams:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        series = []
        for fam in FAMILY_ORDER:
            if fam not in fams:
                continue
            pts = sorted(fams[fam])
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, color=PALETTE[FAMILY_ORDER.index(fam)], linewidth=2,
                    marker="o", markersize=5, label=fam, path_effects=_halo())
            series.append((fam, xs, ys))
        ax.set_xscale("log", base=2)
        _end_labels(ax, series)
        _style(ax, "Tokens per target pass vs tree budget", "draft nodes per pass (budget)",
               "tokens per pass")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "f1_tau_vs_budget.png")
        plt.close(fig)
        written.append("f1_tau_vs_budget.png")

    # F4 regime map: best-per-family speedup vs T1/t_d, picks from calibration.
    if regime_profiles and summary_calib is not None:
        ratios, curves = [], collections.defaultdict(list)
        for pname in regime_profiles:
            r = float(pname.split("-", 1)[1])
            ratios.append(r)
            picks = best_per_family(summary_calib, pname)
            for fam, method in picks.items():
                if fam.replace("-hw", "") not in FAMILY_ORDER:
                    continue  # at most 8 coloured families; the rest are in the tables
                if method in methods and pname in methods[method]["profiles"]:
                    curves[fam].append((r, methods[method]["profiles"][pname]["speedup_vs_ar"]))
        if curves:
            fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
            series = []
            for fam in sorted(curves, key=lambda f: FAMILY_ORDER.index(f.replace("-hw", ""))
                              if f.replace("-hw", "") in FAMILY_ORDER else 99):
                pts = sorted(curves[fam])
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                base = fam.replace("-hw", "")
                ax.plot(xs, ys, color=PALETTE[FAMILY_ORDER.index(base)] if base in
                        FAMILY_ORDER else TEXT2, linewidth=2,
                        linestyle="--" if fam.endswith("-hw") else "-", label=fam,
                        path_effects=_halo())
                series.append((fam, xs, ys))
            ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle=":")
            ax.set_xscale("log")
            _end_labels(ax, series)
            _style(ax, "Speedup vs verification cost (best budget per family)",
                   "target pass time / draft call time (T1 / t_d)", "speedup vs autoregressive")
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(outdir / "f4_regime_map.png")
            plt.close(fig)
            written.append("f4_regime_map.png")

    for pname in profiles:
        picks = best_per_family(summary_calib, pname) if summary_calib else {}
        chosen = [m for m in picks.values() if m in methods] or [
            k for k in methods if k != "ar"]
        # F8 time breakdown per chosen method.
        fig, ax = plt.subplots(figsize=(6.4, 0.5 + 0.45 * len(chosen)), dpi=150)
        for i, k in enumerate(chosen):
            prof = methods[k]["profiles"][pname]
            spt = prof["seconds_per_token"]
            left = 0.0
            for part, shade in (("target", "#2370cd"), ("draft", "#84b9f3"),
                                ("planner", "#cce3fd")):
                w = spt * prof["breakdown_share"][part]
                ax.barh(i, w, left=left, color=shade, edgecolor="white", linewidth=2,
                        height=0.6, label=part if i == 0 else None)
                left += w
        ax.set_yticks(range(len(chosen)), chosen, fontsize=8)
        ax.invert_yaxis()
        _style(ax, "Where the time goes (%s)" % pname, "seconds per token", "")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
        fig.tight_layout()
        fig.savefig(outdir / ("f8_breakdown_%s.png" % pname))
        plt.close(fig)
        written.append("f8_breakdown_%s.png" % pname)

    # F6 acceptance by depth for chain:k=8 and the best tree methods.
    show = [k for k in ("chain:k=8", "specexec:k=64,b=8", "sequoia:n=64,d=12", "belief",
                        "belief:src=all") if k in methods]
    if show:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        series = []
        for k in show:
            rows = methods[k]["acceptance_by_depth"]
            xs, ys = [r["depth"] for r in rows], [r["rate"] for r in rows]
            ax.plot(xs, ys, color=color_of(k), linewidth=2, marker="o", markersize=5, label=k,
                    path_effects=_halo())
            series.append((k, xs, ys))
        _style(ax, "Acceptance by depth", "depth d", "P(accept depth d | accepted d-1)")
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "f6_acceptance_by_depth.png")
        plt.close(fig)
        written.append("f6_acceptance_by_depth.png")

    # F7 per-prompt tokens per pass (distribution, not just the mean).
    show = [k for k in ("chain:k=8", "kary:w=4-2-2-1-1-1-1-1", "sequoia:n=64,d=12",
                        "specexec:k=64,b=8", "belief", "belief:src=all") if k in methods]
    if show:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        data = [list(methods[k]["per_case_tau"].values()) for k in show]
        bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.5,
                        whis=(5, 95), showfliers=True)
        for patch, k in zip(bp["boxes"], show):
            patch.set_facecolor(color_of(k))
            patch.set_alpha(0.55)
            patch.set_edgecolor(color_of(k))
        for med in bp["medians"]:
            med.set_color(TEXT)
        ax.set_yticks(range(1, len(show) + 1), show, fontsize=8)
        _style(ax, "Tokens per pass per prompt (whiskers 5-95 %)", "tokens per pass", "")
        fig.tight_layout()
        fig.savefig(outdir / "f7_per_prompt.png")
        plt.close(fig)
        written.append("f7_per_prompt.png")
    return written


def _budget(method: str) -> int | None:
    fam = family_of(method)
    kv = dict(x.split("=", 1) for x in method.split(":", 1)[1].split(",")) if ":" in method else {}
    if fam == "chain":
        return int(kv.get("k", 0)) or None
    if fam in ("sequoia", "opt-tree"):
        return int(kv.get("n", 0)) or None
    if fam == "specexec":
        return int(kv.get("k", 0)) or None
    return None
