"""Run one speclab experiment end to end: calibrate, train, replay, emulate, report.

Sources: one or more draft models (the first is the primary drafter used by
single-source planners) plus, optionally, the model-free n-gram source.
Everything fitted (positional acceptance, learned rankers) uses calibration
prompts only; evaluation prompts are touched once, for scoring.
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np

from . import report
from .corpus import Case
from .cost import CostProfile
from .metrics import emulation_checks, summarize
from .oracle import ModelOracle, NgramOracle
from .planners import Calibration, PlanContext, make_planner
from .replay import TargetFeedback, calibration_from_oracles, emulate_case, replay_case


def source_name(lm) -> str:
    return lm.name.split("/")[-1].lower()


def build_oracles(draft_lms, case: Case, max_tokens, ngram: bool) -> dict:
    ref = case.ref_ids[:max_tokens]
    oracles = {source_name(lm): ModelOracle(lm, case.prompt_ids, ref) for lm in draft_lms}
    if ngram:
        oracles["ngram"] = NgramOracle(case.prompt_ids, ref)
    return oracles


def release(oracles: dict) -> None:
    for o in oracles.values():
        o.release()


def calibrate(draft_lm, cases: list[Case], max_tokens: int | None) -> Calibration:
    ranks, top1 = [], []
    for c in cases:
        oracle = ModelOracle(draft_lm, c.prompt_ids, c.ref_ids[:max_tokens])
        cal = calibration_from_oracles([oracle], draft_lm.topk)
        ranks += cal.ranks
        top1 += cal.top1_probs
        oracle.release()
    return Calibration(ranks=ranks, top1_probs=top1, topk=draft_lm.topk)


def train_planners(planners, draft_lms, cases: list[Case], max_tokens, ngram, log) -> dict:
    """Fit everything learned, on calibration prompts only.

    Parts shared between planners (e.g. the offline acceptance model behind every
    ``belief`` variant with the same features) are trained once and attached to
    each owner. RL policies are then trained in the replay simulator."""
    parts: dict = {}
    owners = []
    for p in planners:
        if hasattr(p, "training_parts"):
            for key, factory in p.training_parts():
                if key not in parts:
                    parts[key] = factory()
                owners.append((p, key))
        elif getattr(p, "needs_training", False):
            key = ("self", id(p))
            parts[key] = p
            owners.append((p, key))
    info = {}
    if parts:
        for c in cases:
            oracles = build_oracles(draft_lms, c, max_tokens, ngram)
            ref = c.ref_ids[:max_tokens]
            for pos in range(len(ref)):
                ctx = PlanContext(oracles, pos, [], 1, case_id=c.case_id)
                for part in parts.values():
                    part.collect(ctx, ref[pos:])
            release(oracles)
        failed_keys = set()
        for key, part in parts.items():
            label = part.name if key[0] == "self" else ":".join(str(x) for x in key)
            try:
                info[label] = part.train()
                log("trained %s: %s" % (label, info[label]))
            except RuntimeError as exc:  # too little calibration data: skip, don't abort
                info[label] = {"error": str(exc)}
                failed_keys.add(key)
                log("could not train %s: %s" % (label, exc))
        for p, key in owners:
            if key in failed_keys:
                p.training_failed = True
            elif key[0] != "self":
                p.attach(key, parts[key])
    for p in planners:
        if getattr(p, "needs_rl", False):
            info[p.name] = p.train_rl(
                lambda c: build_oracles(draft_lms, c, max_tokens, ngram), cases, log=log)
    return info


def position_rows(oracles: dict, case: Case, split: str) -> list[dict]:
    """Per position: each source's rank of the target's token, top-1 probability and
    entropy (for the rescue-recall and regime analyses)."""
    ref = next(iter(oracles.values())).ref
    out = []
    for pos in range(len(ref)):
        src = {}
        for name, o in oracles.items():
            row = o.root(pos)
            if len(row.tokens):
                p = row.probs / max(row.probs.sum(), 1e-12)
                ent = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
                src[name] = [row.rank_of(ref[pos]), round(float(row.probs[0]), 5),
                             round(ent, 5)]
            else:
                src[name] = [None, 0.0, 0.0]
        out.append({"case_id": case.case_id, "task": case.task, "split": split, "pos": pos,
                    "src": src})
    return out


def draft_scales(draft_lms, ngram: bool, measured: dict | None = None) -> dict:
    """Cost of one call of each source relative to the primary drafter.
    Measured when available, else estimated from parameter counts."""
    names = [source_name(lm) for lm in draft_lms]
    if measured:
        scales = dict(measured)
    else:
        n0 = sum(p.numel() for p in draft_lms[0].model.parameters())
        scales = {name: sum(p.numel() for p in lm.model.parameters()) / n0
                  for name, lm in zip(names, draft_lms)}
    if ngram:
        scales["ngram"] = 0.0
    return scales


def run(out_dir: pathlib.Path, draft_lms, calib_cases: list[Case], eval_cases: list[Case],
        method_specs: list[str], profiles: list[CostProfile], report_profiles: list[str],
        max_tokens: int | None = None, target_lm=None, emulate_methods: list[str] = (),
        emulate_cases: int = 0, regime_profiles: list[str] | None = None,
        meta: dict | None = None, ngram: bool = False, temperature: float = 0.0,
        seeds: dict | None = None, measured_scales: dict | None = None,
        train_cases: list[Case] = (), log=print, checkpoint=None) -> dict:
    """``train_cases``: extra prompts (with the target's text) used only to fit and
    train learned methods, never replayed or scored: more data for the bigger
    networks without slowing the replay of every method. ``checkpoint``: called
    between prompts (pause / resume, guard.py)."""
    if not isinstance(draft_lms, (list, tuple)):
        draft_lms = [draft_lms]
    out_dir.mkdir(parents=True, exist_ok=True)
    scales_est = draft_scales(draft_lms, ngram)
    scales_meas = draft_scales(draft_lms, ngram, measured_scales) if measured_scales else None
    for p in profiles:
        p.draft_scale = dict(scales_meas if (scales_meas and p.kind == "measured")
                             else scales_est)
    by_name = {p.name: p for p in profiles}
    planners = [make_planner(s, by_name) for s in method_specs]
    target_only = [p.name for p in planners if getattr(p, "needs_target", False)]
    if target_only:
        log("emulation only (needs the target inside the pass), not replayed: %s"
            % ", ".join(target_only))
        planners = [p for p in planners if not getattr(p, "needs_target", False)]
    t0 = time.perf_counter()
    fit_cases = list(calib_cases or eval_cases) + list(train_cases)
    if train_cases:
        log("training set: %d calibration + %d training-only prompts"
            % (len(calib_cases), len(train_cases)))
    calib = calibrate(draft_lms[0], fit_cases, max_tokens)
    p = calib.positional_acceptance()
    log("calibration: %d positions, P(target = draft top-1) = %.3f, top-%d coverage %.3f"
        % (len(calib.ranks), p[0], calib.topk, p.sum()))
    em_planners = [make_planner(s, by_name) for s in emulate_methods]
    for planner in planners + em_planners:
        planner.fit(calib)
    training = train_planners(planners + em_planners, draft_lms, fit_cases,
                              max_tokens, ngram, log)
    skipped = [p.name for p in planners + em_planners if getattr(p, "training_failed", False)]
    if skipped:
        log("skipping methods that could not be trained: %s" % ", ".join(sorted(set(skipped))))
        planners = [p for p in planners if not getattr(p, "training_failed", False)]
        em_planners = [p for p in em_planners if not getattr(p, "training_failed", False)]
    traces = (out_dir / "traces.jsonl").open("w", encoding="utf-8")
    positions = (out_dir / "positions.jsonl").open("w", encoding="utf-8")
    records = {"calib": [], "eval": [], "E": []}
    work = [("calib", c) for c in calib_cases] + [("eval", c) for c in eval_cases]
    em_ids = {c.case_id for c in eval_cases[:emulate_cases]} if target_lm else set()
    seeds = seeds or {}
    try:
        for i, (split, case) in enumerate(work):
            if checkpoint is not None:
                checkpoint()
            oracles = build_oracles(draft_lms, case, max_tokens, ngram)
            for row in position_rows(oracles, case, split):
                positions.write(json.dumps(row) + "\n")
            seed = seeds.get(case.case_id, 0)
            tgt = fb = None
            if target_lm is not None:
                # the resident target gives belief planners the verdicts a real tree
                # pass computes at off-path nodes, and runs the emulation checks
                tgt = ModelOracle(target_lm, case.prompt_ids, case.ref_ids[:max_tokens],
                                  choice=(temperature, seed) if temperature > 0 else None)
                fb = TargetFeedback(tgt, temperature, seed)
            n_before = len(records[split])
            for planner in planners:
                for rec in replay_case(planner, oracles, case.case_id, case.task, split=split,
                                       feedback=fb):
                    records[split].append(rec.to_json())
                    traces.write(json.dumps(rec.to_json()) + "\n")
            if case.case_id in em_ids:
                for planner in em_planners:
                    for rec in emulate_case(planner, oracles, tgt, case.case_id, case.task,
                                            temperature=temperature, seed=seed):
                        records["E"].append(rec.to_json())
                        traces.write(json.dumps(rec.to_json()) + "\n")
            if tgt is not None:
                tgt.release()
            release(oracles)
            log("[%d/%d] %s %s (%s): %d passes, %d tokens, %.0f s elapsed"
                % (i + 1, len(work), split, case.case_id, case.task,
                   len(records[split]) - n_before, len(case.ref_ids[:max_tokens]),
                   time.perf_counter() - t0))
    finally:
        traces.close()
        positions.close()
    summary_eval = summarize(records["eval"], profiles)
    summary_calib = summarize(records["calib"], profiles) if records["calib"] else None
    checks = emulation_checks(records["E"], profiles=profiles) if records["E"] else None
    picks = ({pn: report.best_per_family(summary_calib, pn) for pn in report_profiles}
             if summary_calib else None)
    result = {"meta": {**(meta or {}), "temperature": temperature,
                       "feedback": "full" if target_lm is not None else "path",
                       "sources": [source_name(lm) for lm in draft_lms]
                       + (["ngram"] if ngram else [])},
              "calibration": {"positions": len(calib.ranks),
                              "positional_acceptance": p.tolist()},
              "training": training, "skipped_untrainable": sorted(set(skipped)),
              "train_only_prompts": len(train_cases),
              "draft_scale_estimated": scales_est,
              "draft_scale_measured": scales_meas,
              "eval": summary_eval, "calib": summary_calib, "emulation": checks,
              "picks": picks, "methods": method_specs,
              "emulate_methods": list(emulate_methods),
              "seconds": time.perf_counter() - t0}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    md = report.markdown(summary_eval, report_profiles, checks, picks,
                         title="speclab run: %s" % out_dir.name)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    figs = report.figures(summary_eval, summary_calib, report_profiles, out_dir / "figures",
                          regime_profiles)
    log("wrote %s/summary.md, summary.json, traces.jsonl and %d figures"
        % (out_dir, len(figs)))
    return result
