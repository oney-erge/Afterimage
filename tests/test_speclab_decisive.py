"""The decisive test's analysis (DECISION_RULES.md section 12): measured pass times, the
arms' memory accounting, the calibration-chosen comparison, and the live stage."""
from __future__ import annotations

import json

from afterimage.speclab import decisive

GEOM = {"n_split": 14.0e9, "rows": 1e6, "exact_bytes": 1.56e9, "embed_bytes": 1.56e9,
        "lm_head": 0.778e9, "store_bytes": 20.33e9, "n_layers": 40,
        "largest_group_bf16": 1.556e9}
H19 = {8.0: (11.4, 14.67), 12.0: (9.6, 12.05), 16.0: (6.85, 9.36), 20.0: (6.24, 6.75)}


def h19_files(tmp_path):
    paths = []
    for b, (t, read) in H19.items():
        ns = [1, 64, 256, 1024] * 3
        p = tmp_path / ("h19-%dgb.json" % b)
        p.write_text(json.dumps({"vram_budget_gb": b, "rows": {
            "candidate_positions": ns, "verification_sweep_seconds": [t] * len(ns),
            "bytes_read": [read * 1e9] * len(ns)}}))
        paths.append(str(p))
    return paths


def cell(name, spec, tau, calls=30):
    agg = {}
    for i, split in enumerate(["calib"] * 2 + ["eval"] * 6):
        case = "c%d" % i
        for method, t in (("specexec:k=512,b=64", tau), ("chain:k=8", 4.0)):
            passes = 10
            agg[(method, case)] = {"passes": passes, "tokens": int(t * passes), "calls": calls * passes,
                                   "planner": 0.05 * passes, "nodes": [512] * passes, "split": split}
    return {"name": name, "spec": spec, "agg": agg, "methods": ["specexec:k=512,b=64", "chain:k=8"],
            "cases": {"calib": ["c0", "c1"], "eval": ["c%d" % i for i in range(2, 8)]}}


def test_pass_times_follow_the_measured_budgets(tmp_path):
    t = decisive.PassTimes(h19_files(tmp_path))
    assert abs(t.standard(16.0, 256) - 6.85) < 1e-6 and abs(t.standard(14.0, 256) - 8.225) < 1e-6
    assert abs(t.by_streamed(9.36, 256) - 6.85) < 1e-6
    assert abs(t.streamed_at(18.0) - (9.36 + 6.75) / 2) < 1e-6


def test_bitsplit_streams_the_same_bytes_whatever_m_and_fits_by_its_base(tmp_path):
    t = decisive.PassTimes(h19_files(tmp_path))
    hi3 = decisive.arm_for("compact:Qwen/Qwen3-14B,kind=split,m=3", "hi3t", GEOM)
    hi1 = decisive.arm_for("compact:Qwen/Qwen3-14B,kind=split,m=1", "hi1t", GEOM)
    assert decisive.pass_time(hi3, 16.0, 256, t, GEOM) is None        # 8-bit base does not fit
    assert abs(decisive.pass_time(hi3, 20.0, 256, t, GEOM)
               - decisive.pass_time(hi1, 20.0, 256, t, GEOM)) < 1e-9
    awq = decisive.arm_for("compact:Qwen/Qwen3-14B-AWQ,kind=awq", "awq", GEOM, awq_bytes=8.42e9)
    assert abs(decisive.pass_time(awq, 20.0, 256, t, GEOM) - t.standard(20 - 8.42, 256)) < 1e-9
    k = decisive.subspec_layers(20.0, t, GEOM, 8.42e9)
    sub = decisive.arm_for("compact:Qwen/Qwen3-14B,kind=subspec,exact_layers=%d" % k, "s", GEOM, 8.42e9)
    assert decisive.pass_time(sub, 20.0, 256, t, GEOM) is not None
    assert decisive.pass_time(sub, 12.0, 256, t, GEOM) is None        # other budget: not its K


def test_analysis_scores_on_evaluation_prompts_and_applies_the_rule(tmp_path):
    t = decisive.PassTimes(h19_files(tmp_path))
    cells = [cell("hi3t", "compact:Qwen/Qwen3-14B,kind=split,m=3", 24.0),
             cell("hi1t", "compact:Qwen/Qwen3-14B,kind=split,m=1", 20.0),
             cell("awq", "compact:Qwen/Qwen3-14B-AWQ,kind=awq", 22.0)]
    res = decisive.analyze(cells, GEOM, t, (16.0, 20.0), awq_bytes=8.42e9, n_boot=200)
    r20 = res["budgets"][20.0]
    assert r20["ours"] == "hi3t" and r20["theirs"] == "awq" and r20["speedup"] > 1.3
    assert r20["decisive"] and r20["ci95"][0] <= r20["speedup"] <= r20["ci95"][1]
    assert res["budgets"][16.0]["ours"] == "hi1t"
    assert "| 20 GB | hi3t" in decisive.report(res)


def live_dir(path, method, per_case):
    path.mkdir(parents=True)
    tokens = sum(c["tokens"] for c in per_case.values())
    passes = sum(c["passes"] for c in per_case.values())
    (path / "live_summary.json").write_text(json.dumps({"methods": {method: {
        "tokens_per_pass": tokens / passes}}}))
    with (path / "live_traces.jsonl").open("w") as f, (path / "live_requests.jsonl").open("w") as g:
        for case, c in per_case.items():
            for _ in range(c["passes"]):
                f.write(json.dumps({"method": method, "case_id": case, "target_seconds": c["pass_s"],
                                    "planner_seconds": 0.05, "oracle_seconds": 1.0,
                                    "draft_calls": [0] * 30, "committed": c["tokens"] // c["passes"],
                                    "nodes": 512}) + "\n")
            g.write(json.dumps({"method": method, "case_id": case, "complete": True, "flags": [],
                                "committed_tokens": c["tokens"], "other_mismatches": 0,
                                "request_seconds": c["passes"] * (c["pass_s"] + 1.05),
                                "reference_divergences": 0, "reference_tokens_checked": c["tokens"],
                                "emissions": [], "time_to_first_token_seconds": 1.0}) + "\n")
    return decisive.live_arm(path)


def test_live_stage_calibrates_the_model_and_pairs_requests(tmp_path):
    t = decisive.PassTimes(h19_files(tmp_path))
    cells = [cell("hi3t", "compact:Qwen/Qwen3-14B,kind=split,m=3", 24.0),
             cell("awq", "compact:Qwen/Qwen3-14B-AWQ,kind=awq", 22.0)]
    cases = {"h%d" % i: {"passes": 10, "tokens": 240, "pass_s": 0.0} for i in range(8)}
    ours = live_dir(tmp_path / "ours", "specexec:k=512,b=64",
                    {k: dict(v, pass_s=7.0) for k, v in cases.items()})
    theirs = live_dir(tmp_path / "awq", "specexec:k=512,b=64",
                      {k: dict(v, pass_s=11.0, passes=12) for k, v in cases.items()})
    theirs["arm"] = decisive.arm_for("compact:Qwen/Qwen3-14B-AWQ,kind=awq", "awq", GEOM, 8.42e9)
    fin = decisive.final(cells, GEOM, t, {"ours": ours, "awq": theirs}, 8.42e9, V=20.0,
                         budgets=(16.0, 20.0))
    assert fin["f_w12"] > 1.0 and fin["f_standard"] > 1.0          # live slower than H19
    row = fin["contenders"]["awq"]
    assert row["speedup_modelled_draft"]["cases"] == 8 and row["exact"]
    assert row["speedup_modelled_draft"]["speedup"] > 1.5 and row["speedup_wall"] > 1.5
    stage_r = decisive.analyze(cells, GEOM, t, (16.0, 20.0), awq_bytes=8.42e9, n_boot=100)
    text = decisive.final_report(stage_r, fin)
    assert "Verdict" in text and "Stage L" in text and "recomputed with the live pass times" in text
    assert "speed-up of ours (wall) [95 %]" in text
    assert "Wall-clock sensitivity using actual output lengths" in text
