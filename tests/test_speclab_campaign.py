"""The one-command campaign runs every stage end to end on tiny models."""
from __future__ import annotations

import copy
import csv
import json

import pytest

pytest.importorskip("transformers")

from afterimage.speclab.campaign import PLANS, Campaign  # noqa: E402


def test_smoke_campaign_end_to_end(tmp_path):
    plan = copy.deepcopy(PLANS["smoke"])
    plan["prompts"] = "synthetic:4"
    plan["max_new"] = 20
    plan["emulate_cases"] = 2
    assert Campaign(tmp_path, plan).run() == 0
    for temp in ("T0", "T1"):
        assert (tmp_path / "cells" / "tiny" / temp / "done.json").exists()
    rows = list(csv.DictReader((tmp_path / "consolidated" / "methods.csv").open()))
    methods = {r["method"] for r in rows}
    assert {"ar", "chain:k=8", "mix:k=64", "ranker:k=64", "union:k=64"} <= methods
    families = {r["family"] for r in rows}
    for fam in ("belief", "beliefspec", "rl", "bpred", "critic", "contingency", "recycle",
                "phrase", "meta"):
        assert fam in families, fam
    assert {r["feedback"] for r in rows} == {"full"}  # the tiny target is resident
    assert all(r["priority"] for r in rows if r["family"] in ("belief", "beliefspec"))
    assert {r["temperature"] for r in rows} == {"0.0", "1.0"}
    emul = list(csv.DictReader((tmp_path / "consolidated" / "emulation.csv").open()))
    assert emul and all(int(e["other_mismatches"]) == 0 for e in emul)
    assert (tmp_path / "consolidated" / "REPORT.md").exists()
    run_dir = tmp_path / "cells" / "tiny" / "T0" / "run"
    assert (run_dir / "positions.jsonl").exists()
    # gates ran automatically and reached the consolidated output
    gates = list(csv.DictReader((tmp_path / "consolidated" / "gates.csv").open()))
    assert {g["gate"] for g in gates} == {"knee", "regimes", "rescue"}
    assert "Gates" in (tmp_path / "consolidated" / "REPORT.md").read_text()
    assert (run_dir / "analysis_regimes.json").exists()
    # the screen -> confirm selection works on a real consolidated output
    from afterimage.speclab.campaign import select_methods
    chosen, table = select_methods(tmp_path, top=3)
    tiers = {t["method"]: t["tier"] for t in table}
    assert 1 <= len(chosen) <= 4
    assert sum(tiers[m] in ("A", "B") for m in chosen) <= 3
    assert all(not m.startswith(("specexec", "sequoia:", "chain", "ar")) for m in chosen)
    # a second run resumes: nothing is redone
    assert Campaign(tmp_path, plan).run() == 0
    assert "already done" in (tmp_path / "campaign.log").read_text()
    assert json.loads((tmp_path / "status.json").read_text())["stage"] == "finished"


def test_screen_and_confirm_prompts_never_overlap():
    pytest.importorskip("transformers")
    from afterimage.speclab.corpus import load_prompts
    try:
        screen = load_prompts("specbench:0-10")
        confirm = load_prompts("specbench:10-30")
    except OSError:
        pytest.skip("Spec-Bench questions not downloadable here")
    assert len(screen) == 60 and len(confirm) == 120
    assert not {p.case_id for p in screen} & {p.case_id for p in confirm}
    assert screen == load_prompts("specbench:0-10")  # stable


def test_confirm_methods_and_estimate():
    from afterimage.speclab.campaign import PLANS, estimate_hours
    from afterimage.speclab.registry import LADDER, confirm_methods
    ms = confirm_methods(["stream-x"], 3, ["belief:probe=2", "rl@stream-x"])
    assert "specexec:k=64,b=8" in ms and "cost-aware:b=16@stream-x" in ms
    assert all(m in ms for m in LADDER) and "rl@stream-x" in ms
    assert len(ms) == len(set(ms))
    assert "h (rough" in estimate_hours(PLANS["confirm"], 30)


def test_quick_check_reuses_corpus_and_writes_verdicts(tmp_path):
    """Phase 0 machinery on tiny models: a drafter-check cell reuses the first cell's
    corpus, the verdict file and keep-list are written, and --keep-from filtering
    keeps every published baseline."""
    import json as _json
    plan = {"prompts": "synthetic:4", "max_new": 14, "temperatures": [0.0],
            "emulate_cases": 0, "calib_frac": 0.5, "methods": "smoke", "verdicts": True,
            "cells": [{"id": "main", "target": "tiny:seed=0",
                       "drafts": ["tiny:seed=0,noise=0.3", "tiny:seed=0,noise=0.6"],
                       "ngram": True},
                      {"id": "big", "target": "tiny:seed=0",
                       "drafts": ["tiny:seed=0,noise=0.6"], "methods": "core",
                       "role": "drafter-check"},
                      {"id": "hi", "target": "tiny:seed=0",
                       "drafts": ["hibits:tiny:seed=0,m=2"], "methods": "core",
                       "role": "bitsplit-check"}]}
    # fake H19 curve so the measured streamed profile path is exercised (rows: codesign)
    h19 = tmp_path / "h19.json"
    pts = ((1, 2.0), (8, 2.0), (16, 2.0), (32, 2.05), (64, 2.1), (128, 2.4), (256, 3.0))
    h19.write_text(_json.dumps({"model": "tiny", "store": "x", "vram_budget_gb": 8,
                                "candidate_amortization_curves_by_case": {"c": [
                                    {"candidate_positions": n, "median_seconds": s}
                                    for n, s in pts]},
                                "rows": [{"candidate_positions": n,
                                          "verification_sweep_seconds": s, "io_seconds": 1.9,
                                          "decode_seconds": 0.0, "compute_seconds": s - 1.9,
                                          "bytes_read": 12e9} for n, s in pts]}))
    plan["h19_result"] = str(h19)
    assert Campaign(tmp_path, plan).run() == 0
    log = (tmp_path / "campaign.log").read_text()
    assert "reused (same target" in log and "stream-measured" in log
    rows = list(csv.DictReader((tmp_path / "consolidated" / "methods.csv").open()))
    big = {r["method"] for r in rows if r["cell"] == "big"}
    assert big and all(not r.startswith(("belief", "rl", "mix")) for r in big)
    assert "stream-measured" in {r["profile"] for r in rows}
    md = (tmp_path / "consolidated" / "POC_VERDICTS.md").read_text()
    assert "Drafters on tiny:seed=0's text (bit-split check 0e)" in md and "Summary" in md
    # a multi-drafter cell is judged against published methods with any drafter it can use
    from afterimage.speclab.poc import cell_verdicts, published_reference
    runs = [p.parent for p in sorted(tmp_path.glob("cells/*/T0/run/summary.json"))]
    main = next(r for r in runs if r.parts[-3] == "main")
    ref = published_reference(main, runs)
    assert ref and all(label.startswith("big/") for label in ref)
    v = cell_verdicts(main, reference=ref)
    assert v["own_best_published"] in v["best_published"] or "/" in v["best_published"]
    assert "Bit-split premise" in md and "tiny-hi2" in md
    # co-design from the same quick check (synthetic 20 GB store of the same target)
    from afterimage.speclab import codesign
    manifest = tmp_path / "manifest.json"
    manifest.write_text(_json.dumps({"model_id": "tiny:seed=0", "tensors": {
        "model.layers.%d.mlp.weight" % i: {"shape": [10000, 10000], "comp_bytes": 0.5e9}
        for i in range(40)}}))
    res = codesign.run(tmp_path, [str(h19)], str(manifest), [8.0, 20.0],
                       tmp_path / "consolidated" / "codesign")
    names = {d["name"] for d in res["drafters"]}
    assert {"tiny-draft-0.3", "tiny-draft-0.6", "tiny-hi2"} <= names
    hi = next(d for d in res["drafters"] if d["name"] == "tiny-hi2")
    assert hi["resident_bytes_needed"] > 0 and hi["vram_gb"] == 0
    assert (tmp_path / "consolidated" / "codesign" / "CODESIGN.md").exists()
    keep = _json.loads((tmp_path / "consolidated" / "poc_keep.json").read_text())
    assert isinstance(keep, list)
    # keep-from restricts later stages to survivors + published baselines
    plan2 = dict(plan, keep=keep[:1], verdicts=False,
                 cells=[dict(plan["cells"][0], id="again")])
    assert Campaign(tmp_path / "again", plan2).run() == 0
    rows2 = list(csv.DictReader((tmp_path / "again" / "consolidated" / "methods.csv").open()))
    from afterimage.speclab.registry import is_prior_art
    new = {r["method"] for r in rows2 if not is_prior_art(r["method"])}
    assert new <= set(keep[:1])


def test_bigger_learned_variants_only_with_a_training_set():
    from afterimage.speclab.registry import campaign_methods, classify
    P = ["stream-x"]
    small, big = campaign_methods(P, 2), campaign_methods(P, 2, big=True)
    extra = set(big) - set(small)
    assert extra == {"belief:tree=astar,calls=4,value=mlp,hidden=128",
                     "belief:model=mlp,hidden=128",
                     "rl:hidden=128,history=8,epochs=8,episodes=6@stream-x",
                     "ranker:k=64,model=mlp,hidden=128,src=primary",
                     "ranker:k=64,model=mlp,hidden=128"}
    assert classify("funnel:k=256,keep=64,layer=0.5")[1:] == ("M28", "B")
    assert PLANS["screen"]["train_prompts"] == "specbench:34-80"


def test_training_only_prompts_feed_the_learned_methods_and_are_never_scored(tmp_path):
    """A campaign with train_prompts records a separate corpus, trains on it (more rows)
    and scores only the evaluation prompts."""
    plan = {"prompts": "synthetic:4", "train_prompts": "synthetic:4-8", "max_new": 14,
            "temperatures": [0.0], "emulate_cases": 0, "calib_frac": 0.5, "methods": "smoke",
            "cells": [{"id": "c", "target": "tiny:seed=0",
                       "drafts": ["tiny:seed=0,noise=0.3"], "ngram": False}]}
    assert Campaign(tmp_path, plan).run() == 0
    run_dir = tmp_path / "cells" / "c" / "T0" / "run"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["train_only_prompts"] == 4
    assert (tmp_path / "cells" / "c" / "T0" / "train_corpus.json").exists()
    traces = [json.loads(x) for x in (run_dir / "traces.jsonl").read_text().splitlines()]
    scored = {t["case_id"] for t in traces}
    assert scored <= {"synthetic-%d" % i for i in range(4)}
    methods = {t["method"] for t in traces}
    assert "ranker:k=64,model=mlp,hidden=128,src=primary" in methods
    info = summary["training"]
    ranker = next(v for k, v in info.items() if "hidden=128" in k and "ranker" in k)
    assert ranker["rows"] > 0


def test_budget_and_long_specs_build_planners_named_exactly_as_specified():
    from afterimage.speclab.cost import builtin_profiles
    from afterimage.speclab.planners import make_planner
    from afterimage.speclab.poc import _variant
    from afterimage.speclab.registry import budget_methods, decisive_methods, long_methods
    profs = builtin_profiles()
    P = ["stream-3080-qwen14b"]
    specs = budget_methods(P, 3) + long_methods(P, 3) + decisive_methods(P, 1)
    for k in (256, 512, 1024):
        assert "specexec:k=%d,b=%d" % (k, k // 8) in specs
    for s in specs:
        assert make_planner(s, profs).name == s, s
    assert _variant("belief:k=512,b=64,src=all") == "belief:src=all"
    assert _variant("belief:k=256,b=32") == "belief"
    assert _variant("ranker:k=512,b=64,model=mlp,src=primary") == "ranker:model=mlp,src=primary"
    assert _variant("beliefspec:k=512@stream-x") == "beliefspec@stream-x"
    assert _variant("belief:k=256,b=32,size=avg@stream-x") == "belief:size=avg@stream-x"


def test_budget_and_long_follow_ups_write_their_verdict_sections(tmp_path):
    base = {"prompts": "synthetic:4", "temperatures": [0.0], "emulate_cases": 0,
            "calib_frac": 0.5, "verdicts": True}
    cell = {"target": "tiny:seed=0", "drafts": ["tiny:seed=0,noise=0.3",
                                                "tiny:seed=0,noise=0.6"], "ngram": True}
    budget = dict(base, max_new=14, methods="budget", budgets=[8, 16],
                  cells=[dict(cell, id="b", role="budget")])
    assert Campaign(tmp_path, budget).run() == 0
    long = dict(base, max_new=30, methods="long", cells=[dict(cell, id="l", role="long")])
    assert Campaign(tmp_path, long).run() == 0
    md = (tmp_path / "consolidated" / "POC_VERDICTS.md").read_text()
    assert "## Budget-matched" in md and "## Long answers" in md
    assert "chosen" in md and "k=8" in md or "k=16" in md
    keep = json.loads((tmp_path / "consolidated" / "poc_keep.json").read_text())
    assert all("k=" in m for m in keep)
    from afterimage.speclab import progress
    text, _ = progress.report(tmp_path)
    assert "Cell b" in text and "Cell l" in text     # earlier plan's cell still listed


def test_decisive_cell_runs_a_compact_drafter_from_a_checkpoint(tmp_path):
    """The decisive plan's drafters are compact specs loaded from a checkpoint: the
    campaign loads one, names its source after the drafter and runs the decisive set."""
    pytest.importorskip("accelerate")  # loads a compact checkpoint into an empty model
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config
    cfg = Qwen3Config(vocab_size=128, hidden_size=128, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=32, tie_word_embeddings=False)
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).save_pretrained(tmp_path / "ck")
    spec = "compact:%s,kind=split,m=1" % (tmp_path / "ck")
    plan = {"prompts": "synthetic:3", "temperatures": [0.0], "emulate_cases": 0,
            "calib_frac": 0.34, "max_new": 12, "methods": "decisive", "verdicts": False,
            "cells": [{"id": "d", "target": "tiny:seed=0", "drafts": [spec],
                       "ngram": False, "role": "decisive"}]}
    assert Campaign(tmp_path / "run", plan).run() == 0
    s = json.loads((tmp_path / "run/cells/d/T0/run/summary.json").read_text())
    assert s["meta"]["sources"] == ["ck-hi1t"]
    assert "specexec:k=1024,b=128" in s["eval"]["methods"]
    assert any(m.startswith("cost-aware") for m in s["eval"]["methods"])


def test_reordered_decisive_plans_cover_every_cell_once_with_the_choosable_planners():
    """Addendum 2: the reordered plans run every pre-registered cell once (d-split3t ran
    under the original plan) and only the planners that can be chosen."""
    from afterimage.speclab.registry import decisive_methods
    original = {c["id"] for p in ("decisive", "decisive-extra") for c in PLANS[p]["cells"]}
    parts = [c["id"] for p in ("decisive-a", "decisive-b", "decisive-rest")
             for c in PLANS[p]["cells"]]
    assert len(parts) == len(set(parts)) and set(parts) | {"d-split3t"} == original
    assert PLANS["decisive-a"]["cells"][0]["id"] == "d-awq"
    core = decisive_methods(["stream-measured"], 1, core=True)
    full = decisive_methods(["stream-measured"], 1)
    assert set(core) < set(full) and "chain:k=8" not in core and "specexec:k=64,b=8" not in core
    assert {"ar", "specexec:k=512,b=64", "specexec:k=1024,b=128"} <= set(core)
    assert any(m.startswith("cost-aware") for m in core)


def test_a_plan_can_list_its_methods():
    from afterimage.speclab.campaign import explicit_methods

    assert explicit_methods({"methods": "decisive-core"}) is None
    assert explicit_methods({}) is None
    assert explicit_methods({"methods": ["ar", "specexec:k=512,b=64", "ar"]}) == [
        "ar", "specexec:k=512,b=64"]
