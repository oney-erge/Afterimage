"""Quick-check (Phase 0) verdicts: which methods are worth building further.

Rule, fixed before the quick check ran (paper/paper2-speculation/PLAN.md, Phase 0):

* Score: time per token of the method relative to the strongest published method in
  the same cell (best of the baselines and M16), under the streamed cost profile
  (measured by H19 when available), on evaluation prompts. 95 % interval by cluster
  bootstrap over prompts, paired.
* promising: score >= 1.00.  drop: upper bound < 0.97 (clearly >= 3 % slower).
  unclear: anything between.
* A method whose value depends on verdicts at off-path nodes (probes M08, full stack
  M18) is never dropped from a run without full target feedback: at worst "unclear".
* A method that could not be trained or did not run is "not run".

``keep`` = promising + unclear; ``speclab.py campaign --keep-from <quick check>``
restricts later stages to those (published baselines always run).

Drafter-size check (co-design premise): best published time per token with each
primary drafter on the same target text; the premise holds if a larger drafter is
at least 5 % faster than Qwen3-0.6B under the streamed profile.
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import re

import numpy as np

from .cost import CostProfile
from .metrics import pass_seconds
from .registry import classify, is_prior_art

NEEDS_FULL = ("M08", "M18")


def _stream_profile(summary: dict) -> CostProfile | None:
    profs = [CostProfile.from_json(p) for p in summary["eval"]["profiles"]]
    for name in ("stream-measured",):
        for p in profs:
            if p.name == name:
                return p
    return next((p for p in profs if p.name.startswith("stream")), None)


def _per_case(run: pathlib.Path, prof: CostProfile) -> dict:
    """method -> case -> [tokens, seconds] on evaluation prompts (replay)."""
    out: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    with (run / "traces.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != "R" or r["split"] != "eval":
                continue
            if "@" in r["method"] and not r["method"].endswith("@" + prof.name):
                continue
            acc = out[r["method"]][r["case_id"]]
            acc[0] += r["committed"]
            acc[1] += sum(pass_seconds(r, prof))
    return out


def _meta(run: pathlib.Path) -> dict:
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))["meta"]


def published_reference(run: pathlib.Path, others: list[pathlib.Path]) -> dict:
    """Published methods from other cells on the same target text whose primary drafter
    this cell's methods can also use (DECISION_RULES.md section 11, addendum): a method
    with several drafters must beat the best published method with ANY one of them.
    label -> {"seconds": {case: s}, "tau": {k: tokens/pass of SpecExec at k}}."""
    me = _meta(run)
    ref: dict = {}
    for o in others:
        if o == run:
            continue
        m = _meta(o)
        same_text = all(m.get(k) == me.get(k) for k in ("target_model", "prompts", "max_new"))
        if not same_text or m.get("role") == "long" or me.get("role") == "long":
            continue
        if not m.get("sources") or m["sources"][0] not in (me.get("sources") or []):
            continue
        summary = json.loads((o / "summary.json").read_text(encoding="utf-8"))
        prof = _stream_profile(summary)
        if prof is None:
            continue
        data = _per_case(o, prof)
        for meth, per in data.items():
            if is_prior_art(meth):
                ref["%s/%s" % (o.parts[-3], meth)] = {
                    "seconds": {c: v[1] for c, v in per.items()},
                    "tau": summary["eval"]["methods"].get(meth, {}).get("tau")}
    return ref


def _with_reference(T: dict, cases: list, published: list, reference: dict | None):
    for label, r in (reference or {}).items():
        if all(c in r["seconds"] for c in cases):
            T[label] = np.array([r["seconds"][c] for c in cases])
            published.append(label)


def cell_verdicts(run: pathlib.Path, n_boot: int = 1000, seed: int = 0,
                  reference: dict | None = None) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    prof = _stream_profile(summary)
    if prof is None:
        return {"error": "no streamed profile in %s" % run}
    data = _per_case(run, prof)
    cases = sorted({c for m in data.values() for c in m})
    T = {m: np.array([data[m][c][1] for c in cases]) for m in data}
    published = [m for m in data if is_prior_art(m)]
    own_best = min(published, key=lambda m: T[m].sum())
    tokens = sum(data[own_best][c][0] for c in cases)
    _with_reference(T, cases, published, reference)
    best = min(published, key=lambda m: T[m].sum())
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(cases), len(cases)) for _ in range(n_boot)]
    feedback = summary["meta"].get("feedback", "path")
    rows = []
    for m in data:
        if is_prior_art(m):
            continue
        rank, mid, tier = classify(m)
        score = T[best].sum() / T[m].sum()
        boots = [T[best][i].sum() / T[m][i].sum() for i in idx]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        verdict = "promising" if score >= 1.0 else "drop" if hi < 0.97 else "unclear"
        note = ""
        if verdict == "drop" and mid in NEEDS_FULL and feedback != "full":
            verdict, note = "unclear", "needs full target feedback to judge"
        rows.append({"priority": rank, "method_id": mid, "tier": tier, "method": m,
                     "vs_best_published": round(float(score), 4), "lo": round(float(lo), 4),
                     "hi": round(float(hi), 4), "verdict": verdict, "note": note})
    for m in summary.get("skipped_untrainable") or []:
        rank, mid, tier = classify(m)
        rows.append({"priority": rank, "method_id": mid, "tier": tier, "method": m,
                     "vs_best_published": None, "lo": None, "hi": None,
                     "verdict": "not run", "note": "could not be trained"})
    rows.sort(key=lambda r: (r["priority"], -(r["vs_best_published"] or 0)))
    tau = summary["eval"]["methods"].get("specexec:k=64,b=8", {}).get("tau")
    return {"target": summary["meta"].get("target_model", "?"),
            "role": summary["meta"].get("role", ""),
            "profile": prof.name, "profile_kind": prof.kind, "feedback": feedback,
            "best_published": best,
            "best_published_s_per_token": float(T[best].sum() / tokens),
            "own_best_published": own_best,
            "own_best_s_per_token": float(T[own_best].sum() / tokens),
            "specexec64_tokens_per_pass": tau, "primary": summary["meta"]["sources"][0],
            "cases": len(cases), "rows": rows}


def _k(method: str) -> int | None:
    m = re.search(r"\bk=(\d+)", method)
    return int(m.group(1)) if m else None


def _variant(method: str) -> str:
    """The method without its node budget: belief:k=512,b=64,src=all -> belief:src=all."""
    s = re.sub(r"\bk=\d+,?", "", method)
    s = re.sub(r"\bb=\d+,?", "", s)
    return s.replace(":,", ":").replace(",@", "@").rstrip(",:").replace(":@", "@")


def budget_verdicts(run: pathlib.Path, n_boot: int = 1000, seed: int = 0,
                    reference: dict | None = None) -> dict:
    """Follow-up 0g, rule amended 2026-12-05 (DECISION_RULES.md section 11).

    Per method variant, the node budget is chosen on calibration prompts (lowest time
    per token under the streamed profile); that choice is scored on evaluation prompts
    against the best published method (95 % cluster bootstrap), with the original
    thresholds. Separately, tokens per pass against SpecExec at the same budget, the
    node-selection quality the budget cannot buy. A variant that would be dropped but
    gets >= 5 % more tokens per pass than SpecExec at some equal budget is kept as
    unclear: it may win where nodes cost time (resident targets, past the knee)."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    prof = _stream_profile(summary)
    data = _per_case(run, prof)
    cases = sorted({c for m in data.values() for c in m})
    T = {m: np.array([data[m][c][1] for c in cases]) for m in data}
    ev = summary["eval"]["methods"]
    ca = (summary.get("calib") or {}).get("methods", {})
    published = [m for m in data if is_prior_art(m)]
    _with_reference(T, cases, published, reference)
    best = min(published, key=lambda m: T[m].sum())
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(cases), len(cases)) for _ in range(n_boot)]
    # per-node control: the best SpecExec tokens/pass at each budget over every drafter
    # this cell's methods can use
    spec_tau: dict = {}
    for name, row in list(ev.items()) + [(lab.split("/", 1)[1], r)
                                         for lab, r in (reference or {}).items()]:
        tau = row.get("tau") if isinstance(row, dict) else None
        if name.startswith("specexec:") and "calls" not in name and tau and _k(name):
            spec_tau[_k(name)] = max(spec_tau.get(_k(name), 0.0), tau)

    def s_tok(table, m):
        return ((table.get(m) or {}).get("profiles", {}).get(prof.name) or {}).get(
            "seconds_per_token")
    groups: dict = collections.defaultdict(list)
    for m in data:
        if not is_prior_art(m) and _k(m):
            groups[_variant(m)].append(m)
    rows = []
    for v, ms in sorted(groups.items()):
        per_k = []
        for m in sorted(ms, key=_k):
            k = _k(m)
            ctrl = spec_tau.get(k)
            per_k.append({"method": m, "k": k, "tau": ev[m]["tau"],
                          "tau_vs_specexec": ev[m]["tau"] / ctrl if ctrl else None})
        calib = [(s_tok(ca, p["method"]), p["method"]) for p in per_k]
        if all(c is not None for c, _ in calib):
            chosen, how = min(calib)[1], "calibration"
        else:
            chosen, how = min(ms, key=lambda m: T[m].sum()), "evaluation (no calibration data)"
        score = T[best].sum() / T[chosen].sum()
        lo, hi = np.percentile([T[best][i].sum() / T[chosen][i].sum() for i in idx],
                               [2.5, 97.5])
        verdict = "promising" if score >= 1.0 else "drop" if hi < 0.97 else "unclear"
        per_node = max((p["tau_vs_specexec"] or 0) for p in per_k)
        note = ""
        if verdict == "drop" and per_node >= 1.05:
            verdict, note = "unclear", "better per node (+%.0f %% tokens/pass)" % (
                100 * (per_node - 1))
        rank, mid, tier = classify(chosen)
        rows.append({"priority": rank, "method_id": mid, "tier": tier, "variant": v,
                     "chosen": chosen, "chosen_on": how, "tau": ev[chosen]["tau"],
                     "per_k": per_k, "vs_best_published": round(float(score), 4),
                     "lo": round(float(lo), 4), "hi": round(float(hi), 4),
                     "best_tau_vs_specexec": round(per_node, 3), "verdict": verdict,
                     "note": note})
    rows.sort(key=lambda r: (r["priority"], -r["vs_best_published"]))
    best_tau = ev[best]["tau"] if best in ev else (reference or {}).get(best, {}).get("tau")
    return {"best_published": best, "profile": prof.name, "cases": len(cases), "rows": rows,
            "best_published_tau": best_tau or 0.0}


def position_table(run: pathlib.Path, buckets=(0, 96, 256, 512)) -> dict:
    """Tokens per pass by where the pass starts in the answer (long-answer check 0h):
    does speculation get better or worse after the first 96 tokens?"""
    acc: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    with (run / "traces.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != "R" or r["split"] != "eval" or "@" in r["method"] and \
                    not r["method"].split("@")[1].startswith("stream"):
                continue
            b = max(i for i, lo in enumerate(buckets) if r["pos"] >= lo)
            acc[r["method"]][b][0] += r["committed"]
            acc[r["method"]][b][1] += 1
    labels = ["%d-%s" % (lo, buckets[i + 1] if i + 1 < len(buckets) else "end")
              for i, lo in enumerate(buckets)]
    return {"buckets": labels, "methods": {
        m: [(v[b][0] / v[b][1] if v[b][1] else None, v[b][1]) for b in range(len(buckets))]
        for m, v in acc.items()}}


def write_verdicts(campaign_dir: pathlib.Path) -> pathlib.Path:
    out = campaign_dir / "consolidated"
    out.mkdir(parents=True, exist_ok=True)
    cells = {}
    runs = [p.parent for p in sorted(campaign_dir.glob("cells/*/T*/run/summary.json"))]
    refs = {run: published_reference(run, runs) for run in runs}
    for run in runs:
        cells["%s/%s" % (run.parts[-3], run.parts[-2])] = (
            run, cell_verdicts(run, reference=refs[run]))
    md = ["# Quick check (Phase 0): what is worth building further", "",
          "Rule fixed in advance (afterimage/speclab/poc.py): time per token vs the best "
          "published method in the cell, streamed profile; promising >= 1.00, drop if the "
          "95 % upper bound < 0.97, otherwise unclear.", ""]
    # knee
    for name, (run, _) in cells.items():
        knee = run / "analysis_knee.json"
        if knee.exists():
            k = json.loads(knee.read_text(encoding="utf-8"))
            for prof, res in k.items():
                if isinstance(res, dict) and prof.startswith("stream"):
                    md += ["**Gate G1 (spare nodes per streamed pass, %s):** n_free = %s "
                           "(gate >= 32: %s); pass time relative to 1 token: %s" % (
                               prof, res.get("n_free"),
                               "passes" if res.get("G1_passes") else "fails",
                               ", ".join("%s:%s" % (n, r) for n, r in res.get("curve", []))),
                           ""]
            break
    # drafter checks, one table per target text (0c on the 14B, 0e on the 8B)
    by_target: dict = collections.defaultdict(list)
    for name, (_, v) in cells.items():
        if "rows" in v:
            by_target[v["target"]].append((name, v))
    for target, drafter_rows in sorted(by_target.items()):
        if len({v["primary"] for _, v in drafter_rows}) < 2:
            continue
        base = next((v for _, v in drafter_rows if "0.6b" in v["primary"]), drafter_rows[0][1])
        hib = [v for _, v in drafter_rows if "-hi" in v["primary"]]
        sep = [v for _, v in drafter_rows if "-hi" not in v["primary"]]
        md += ["## Drafters on %s's text (%s)" % (
                   target, "bit-split check 0e" if hib else "co-design premise 0c"), "",
               "| cell | primary drafter | best published | s/token | vs 0.6B | "
               "SpecExec-64 tokens/pass |", "|---|---|---|---:|---:|---:|"]
        for name, v in drafter_rows:
            rel = base["own_best_s_per_token"] / v["own_best_s_per_token"]
            md.append("| %s | %s | %s | %.4f | %.3f | %s |" % (
                name, v["primary"], v["own_best_published"], v["own_best_s_per_token"], rel,
                "%.2f" % v["specexec64_tokens_per_pass"]
                if v["specexec64_tokens_per_pass"] else "-"))
        best_rel = max(base["own_best_s_per_token"] / v["own_best_s_per_token"]
                       for v in sep)
        md += ["", "Premise (a larger separate drafter >= 5 %% faster than 0.6B): **%s** "
               "(best %.3f)." % ("holds" if best_rel >= 1.05 else "does not hold", best_rel)]
        if hib:
            best_sep = min(v["own_best_s_per_token"] for v in sep)
            best_hi = min(hib, key=lambda v: v["own_best_s_per_token"])
            gain = best_sep / best_hi["own_best_s_per_token"]
            md += ["Bit-split premise (the target's own high bits >= 5 %% faster than the "
                   "best separate drafter, before counting the GPU memory a separate drafter "
                   "takes): **%s** (%s, %.3f). Its draft steps are timed on a BF16 copy, an "
                   "upper bound for a kernel that reads only the high bits."
                   % ("holds" if gain >= 1.05 else "does not hold", best_hi["primary"], gain)]
        md.append("")
    keep, table = set(), []
    for name, (_, v) in cells.items():
        if "rows" not in v or not any(r["method_id"] != "M16" for r in v["rows"]):
            continue
        if v.get("role") in ("budget", "long"):
            continue
        md += ["## Methods: %s (profile %s, %s feedback, %d evaluation prompts; best "
               "published: %s)" % (name, v["profile"], v["feedback"], v["cases"],
                                   v["best_published"]), "",
               "| # | id | tier | method | vs best published [95 %] | verdict |",
               "|---:|---|---|---|---|---|"]
        for r in v["rows"]:
            ci = ("%.3f [%.3f, %.3f]" % (r["vs_best_published"], r["lo"], r["hi"])
                  if r["vs_best_published"] is not None else "-")
            md.append("| %s | %s | %s | %s | %s | %s%s |" % (
                r["priority"], r["method_id"], r["tier"], r["method"], ci, r["verdict"],
                " (%s)" % r["note"] if r["note"] else ""))
            if r["verdict"] in ("promising", "unclear"):
                keep.add(r["method"])
            table.append({"cell": name, **r})
        md.append("")
    for name, (run, v) in cells.items():
        # 0h runs the 0g survivors at their chosen budgets (2026-12-06): same rule, own text
        if v.get("role") in ("budget", "long"):
            b = budget_verdicts(run, reference=refs.get(run))
            md += [("## Budget-matched (follow-up 0g, rule of DECISION_RULES.md section 11): "
                    "%s" % name) if v.get("role") == "budget" else
                   ("## Long answers, verdicts (follow-up 0h, same rule as 0g, answers up to "
                    "512 tokens): %s" % name), "",
                   "Node budget per method chosen on calibration prompts; scored on %d "
                   "evaluation prompts against %s (%.2f tokens/pass). *Per node*: tokens per "
                   "pass relative to SpecExec at the same budget, at each budget." % (
                       b["cases"], b["best_published"], b["best_published_tau"]), "",
                   "| # | id | method | chosen | tokens/pass | per node vs SpecExec "
                   "(256 / 512 / 1024) | vs best published [95 %] | verdict |",
                   "|---:|---|---|---|---:|---|---|---|"]
            for r in b["rows"]:
                pn = " / ".join("%.2f" % p["tau_vs_specexec"] if p["tau_vs_specexec"]
                                else "-" for p in r["per_k"])
                md.append("| %s | %s | %s | k=%s | %.2f | %s | %.3f [%.3f, %.3f] | %s%s |" % (
                    r["priority"], r["method_id"], r["variant"], _k(r["chosen"]), r["tau"],
                    pn, r["vs_best_published"], r["lo"], r["hi"], r["verdict"],
                    " (%s)" % r["note"] if r["note"] else ""))
                if r["verdict"] in ("promising", "unclear"):
                    keep.add(r["chosen"])
                table.append({"cell": name, "priority": r["priority"],
                              "method_id": r["method_id"], "tier": r["tier"],
                              "method": r["chosen"], "vs_best_published": r["vs_best_published"],
                              "lo": r["lo"], "hi": r["hi"], "verdict": r["verdict"],
                              "note": r["note"]})
            md.append("")
        if v.get("role") == "long":
            pt = position_table(run)
            md += ["## Long answers (follow-up 0h): %s" % name, "",
                   "Tokens per pass by where the pass starts in the answer (passes in "
                   "brackets). Does speculation hold up after the first 96 tokens?", "",
                   "| method | " + " | ".join(pt["buckets"]) + " |",
                   "|---|" + "---:|" * len(pt["buckets"])]
            for m, vals in sorted(pt["methods"].items()):
                md.append("| %s | %s |" % (m, " | ".join(
                    "%.2f (%d)" % (t, n) if t is not None else "-" for t, n in vals)))
            md.append("")
    counts = collections.Counter(r["verdict"] for r in table)
    md.insert(4, "**Summary:** %s. Kept for the next stage: %d methods "
                 "(`campaign --keep-from %s`)." % (
                     ", ".join("%d %s" % (n, k) for k, n in counts.most_common()),
                     len(keep), campaign_dir))
    md.insert(5, "")
    (out / "POC_VERDICTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if table:
        with (out / "poc_verdicts.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    (out / "poc_keep.json").write_text(json.dumps(sorted(keep), indent=1), encoding="utf-8")
    return out / "POC_VERDICTS.md"
