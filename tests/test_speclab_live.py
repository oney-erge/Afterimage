"""Mode L (live tree verification) and funnel verification (M28).

CPU: the live loop on a resident tiny model commits exactly the target's own text at
T = 0 and T = 1 and agrees with replay; a masked prefix+tree pass gives every node the
logits of a plain forward of its path. GPU (skipped without CUDA + triton): the
streaming engine's masked pass is bit-exact against an in-memory forward with the same
mask, and a live run on the engine reproduces its greedy text.
"""
from __future__ import annotations

import copy
import random

import pytest
import torch

from afterimage.speclab.live import LiveTarget, full_tree_mask, live_case, summarize_live
from afterimage.speclab.models import CausalLM
from afterimage.speclab.oracle import ModelOracle
from afterimage.speclab.planners import make_planner
from afterimage.speclab.replay import (calibration_from_oracles, emulate_case, funnel_keep,
                                       replay_case)
from afterimage.speclab.tree import ROOT, DraftTree

transformers = pytest.importorskip("transformers")


def pair(noise: float = 0.3, layers: int = 2):
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, tie_word_embeddings=False)
    target = transformers.Qwen3ForCausalLM(cfg).float()
    target.config._attn_implementation = "sdpa"
    draft = copy.deepcopy(target)
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn_like(p) * noise * p.std())
    return CausalLM(target, "t", topk=4), CausalLM(draft, "d", topk=12)


def test_full_tree_mask_is_causal_on_the_prefix_and_ancestral_on_the_tree():
    m = full_tree_mask(3, [ROOT, 0, ROOT], "cpu", torch.float32)[0, 0]
    allow = m == 0
    assert allow[:3, :3].tolist() == [[True, False, False], [True, True, False],
                                      [True, True, True]]
    assert not allow[:3, 3:].any()                       # the prefix never sees the tree
    assert allow[3].tolist() == [True, True, True, True, False, False]
    assert allow[4].tolist() == [True, True, True, True, True, False]   # child of node 0
    assert allow[5].tolist() == [True, True, True, False, False, True]  # sibling root


@pytest.mark.parametrize("parents", [[], [ROOT, 0, ROOT, 2, 1]])
def test_full_tree_mask_preserves_bfloat16_additive_values(parents, monkeypatch):
    monkeypatch.setenv("AFTERIMAGE_FAST_VERIFY_MASK", "0")
    expected = full_tree_mask(23, parents, "cpu", torch.bfloat16)
    monkeypatch.delenv("AFTERIMAGE_FAST_VERIFY_MASK")
    assert torch.equal(full_tree_mask(23, parents, "cpu", torch.bfloat16), expected)


def test_masked_tree_pass_matches_sequential_forward_of_each_path():
    target, _ = pair()
    live = LiveTarget.from_hf(target.model)
    rng = random.Random(0)
    prefix = [rng.randrange(96) for _ in range(7)]
    tree = DraftTree()
    for path in [(5, 6, 7), (5, 9), (11,), (11, 12, 13, 14)]:
        tree.add_path(path)
    root, nodes, _, _ = live.tree_pass(prefix, tree)
    ref_root = target.sequential_logits(prefix)[-1]
    assert torch.allclose(root, ref_root, atol=1e-5)
    for i in range(len(tree)):
        seq = target.sequential_logits(prefix + list(tree.path(i)))[-1]
        assert torch.allclose(nodes[i], seq, atol=1e-5), "node %d" % i


@pytest.mark.parametrize("temperature,seed", [(0.0, 0), (1.0, 11)])
@pytest.mark.parametrize("spec", ["ar", "chain:k=6", "specexec:k=32,b=8"])
def test_live_loop_commits_the_targets_own_text(spec, temperature, seed):
    target, draft = pair()
    rng = random.Random(5)
    prompt = [rng.randrange(96) for _ in range(9)]
    ref = target.greedy(prompt, 30, temperature=temperature, seed=seed)
    d_or = ModelOracle(draft, prompt, ref)
    planner = make_planner(spec)
    planner.fit(calibration_from_oracles([d_or], draft.topk))
    live = LiveTarget.from_hf(target.model)
    calls = []
    live.before_pass = lambda: calls.append(1)
    recs = live_case(planner, d_or, live, prompt, "c", temperature=temperature, seed=seed)
    assert len(calls) == len(recs) == live.passes   # the hook runs once before each pass
    assert all(r.exact for r in recs)
    assert sum(r.committed for r in recs) == len(ref)
    rp = replay_case(planner, ModelOracle(draft, prompt, ref), "c")
    assert [r.accepted for r in recs] == [r.accepted for r in rp]
    s = summarize_live([r.to_json() for r in recs])
    assert s[planner.name]["exact"] and s[planner.name]["tokens"] == len(ref)


def test_live_run_follows_the_targets_own_text_after_a_tie():
    """Regression (2026-12-06, live 14B): BF16 logit ties stopped live runs after 11-44
    tokens. With ``follow``, a tie-sized mismatch continues on the target's live text; the
    whole answer is then the target's own greedy text. A mismatch beyond the tie threshold
    still ends the run."""
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.run import build_oracles
    target, draft = pair()
    rng = random.Random(11)
    prompt = [rng.randrange(96) for _ in range(9)]
    truth = target.greedy(prompt, 30)
    ref = list(truth)
    # a reference that leaves the target at 12 on its runner-up token, as a BF16 tie does
    logits = target.sequential_logits(prompt + truth[:12])[-1]
    ref[12] = int(logits.topk(2).indices[1])
    live = LiveTarget.from_hf(target.model)

    def follow(gen):
        return build_oracles([draft], Case("c", "", prompt, gen), None, False)
    planner = make_planner("specexec:k=16,b=4")
    oracles = build_oracles([draft], Case("c", "", prompt, ref), None, False)
    recs = live_case(planner, oracles, live, prompt, "c", follow=follow, tie_gap=1e9)
    assert sum(r.committed for r in recs) == len(truth)
    assert [r.exact for r in recs].count(False) == 1
    assert any(r.exact is None and r.notes.get("after_tie") for r in recs)
    # the drafters were rebuilt over the live text: the run still accepts draft tokens
    assert sum(r.accepted for r in recs if r.exact is None) > 0
    stopped = live_case(make_planner("specexec:k=16,b=4"),
                        build_oracles([draft], Case("c", "", prompt, ref), None, False),
                        live, prompt, "c", follow=follow, tie_gap=0.0)
    assert stopped[-1].exact is False and sum(r.committed for r in stopped) < len(truth)


def test_live_oracle_sees_only_the_committed_prefix(monkeypatch):
    from afterimage.speclab.oracle import LiveModelOracle

    target, draft = pair()
    prompt = [2, 4, 8]
    reference = target.greedy(prompt, 20)
    original = draft.prefill
    prefilled = []

    def prefill(tokens, count):
        prefilled.append(list(tokens))
        return original(tokens, count)

    monkeypatch.setattr(draft, "prefill", prefill)
    oracle = LiveModelOracle(draft, prompt)
    planner = make_planner("specexec:k=16,b=4")
    records = live_case(planner, {"draft": oracle}, LiveTarget.from_hf(target.model),
                        prompt, "online", reference=reference)
    assert prefilled == [prompt]
    assert oracle.ref == reference
    assert sum(r.notes["reference_tokens_checked"] for r in records) == len(reference)
    assert all(r.exact for r in records)
    assert oracle.root(len(reference)).argmax == draft.sequential_logits(prompt + reference)[-1].argmax()


def test_paired_live_requests_exclude_incomplete_and_flagged_prompts():
    from afterimage.speclab.live_comparison import compare_requests, rank_calibration

    def request(seconds, **kwargs):
        return {"request_seconds": seconds, "flags": [], "complete": True, "committed_tokens": 16,
                "reference_tokens_checked": 16, "reference_divergences": 0,
                "other_mismatches": 0, **kwargs}

    control = {case: request(16) for case in ("a", "b", "c", "d")}
    candidate = {"a": request(12), "b": request(12), "c": request(1, complete=False),
                 "d": request(1, flags=["busy"])}
    result = compare_requests(control, candidate)
    assert result["paired_cases"] == ["a", "b"]
    assert set(result["excluded_cases"]) == {"c", "d"}
    assert result["latency_reduction_ci95"] == [0.25, 0.25]
    assert result["passes_latency_gate"] and result["exact_on_paired_requests"]
    ranked = rank_calibration({("standard", "ar"): control, ("w12", "chain:k=4"): candidate})
    assert ranked[0]["run"] == "w12" and ranked[0]["cases"] == ["a", "b"]


def test_wall_sensitivity_uses_common_prompts_at_their_actual_output_lengths():
    from afterimage.speclab.live_comparison import compare_requests

    def request(seconds, tokens, **kwargs):
        return {"request_seconds": seconds, "flags": [], "complete": True,
                "committed_tokens": tokens, "reference_tokens_checked": tokens,
                "reference_divergences": 0, "other_mismatches": 0, **kwargs}

    control = {"a": request(10, 10), "b": request(20, 20), "c": request(20, 20),
               "d": request(1, 10), "e": request(1, 10)}
    candidate = {"a": request(5, 10),
                 "b": request(10, 10, reference_tokens_checked=4, reference_divergences=1, complete=False),
                 "c": request(1, 1, other_mismatches=1),
                 "d": request(1, 1, complete=False)}
    result = compare_requests(control, candidate)
    assert result["paired_cases"] == ["a"]
    assert result["latency_reduction"] == 0.5
    assert result["output_length_sensitivity"] == {
        "cases": ["a", "b"], "short_after_tie_cases": ["b"],
        "tokens_per_second": {"control": 1.0, "candidate": 4 / 3},
        "speedup": 4 / 3, "speedup_ci95": [1, 2]}
    assert result["reference_coverage"]["candidate"] == {
        "requests": 4, "checked_tokens": 16, "committed_tokens": 22,
        "exact_complete_requests": 1}


def test_inter_emission_latency_exposes_pauses_between_token_bursts():
    from afterimage.speclab.live_comparison import _request_timing

    requests = [{"time_to_first_token_seconds": 1.0, "emissions": [(1.0, 40), (3.0, 40)]}
                for _ in range(20)]
    result = _request_timing(requests)
    assert result["median_first_token_seconds"] == 1.0
    assert result["inter_token_p95_seconds"] == 0.0
    assert result["inter_emission_p95_seconds"] == 2.0


def test_live_runner_records_complete_timed_requests_and_capture(tmp_path, monkeypatch):
    import json

    from afterimage.speclab import guard
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.live import run_live

    target, draft = pair()
    prompt = [2, 4, 8]
    reference = target.greedy(prompt, 8)
    monkeypatch.setattr(guard, "conditions", lambda: {})
    result = run_live(tmp_path, LiveTarget.from_hf(target.model), [draft],
                      [Case("sample", "test", prompt, reference)], ["ar", "chain:k=4"], {},
                      max_tokens=8, fixed_tokens=True, order_seed=6, capture_trees=True)
    requests = [json.loads(line) for line in (tmp_path / "live_requests.jsonl").read_text().splitlines()]
    assert len(requests) == 2
    for request in requests:
        assert request["committed_tokens"] == request["reference_tokens_checked"] == 8
        assert request["complete"] and not request["flags"] and request["trees"]
        assert 0 < request["time_to_first_token_seconds"] <= request["request_seconds"]
        assert request["request_seconds"] <= request["request_wall_seconds"]
        assert result["methods"][request["method"]]["request_s_per_token"] > 0


def test_natural_eos_and_offline_audit_survive_a_different_reference_length(tmp_path, monkeypatch):
    import hashlib
    import json

    from afterimage.speclab import guard
    from afterimage.speclab.corpus import load_corpus
    from afterimage.speclab.live import run_live
    from afterimage.speclab.output_audit import audit_run, check_tokens

    monkeypatch.setattr(guard, "conditions", lambda: {})
    target, _ = pair()
    prompt = [2, 4, 8]
    greedy = target.greedy(prompt, 6)
    # Simulate a saved reference ending at a competing first choice.
    scores = target.sequential_logits(prompt)[-1]
    eos = next(int(i) for i in scores.argsort(descending=True) if int(i) not in greedy)
    assert scores.max() - scores[eos] <= 0.5
    corpus = tmp_path / "ref.json"
    corpus.write_text(json.dumps({"target_model": target.name, "temperature": 0,
                                  "corpus": [{"case_id": "x", "prompt_token_ids": prompt,
                                              "generated_token_ids": [eos]}]}))
    _, cases = load_corpus(corpus)
    meta = {"corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest()}
    run_live(tmp_path, LiveTarget.from_hf(target.model), [], cases, ["ar"], {},
             max_tokens=6, natural_eos=True, eos_ids=(eos,), metadata=meta)
    req = json.loads((tmp_path / "live_requests.jsonl").read_text())
    assert req["generated_token_ids"] == greedy
    assert req["end_reason"] == "cap" and req["complete"]
    assert req["reference_tokens_checked"] == 1 and not req["reference_sequence_match"]
    row, = audit_run(target, corpus, tmp_path)
    assert row["checked"] == 6 and row["mismatches"] == 0
    # Force a wrong first token, then generate the suffix from the actual prefix.
    changed = [eos] + target.greedy(prompt + [eos], 4)
    changed[-1] = (changed[-1] + 1) % scores.numel()
    result = check_tokens(target, prompt, changed)
    assert [d["position"] for d in result["differences"]] == [0, 4]
    with pytest.raises(ValueError, match="cannot resume"):
        run_live(tmp_path, LiveTarget.from_hf(target.model), [], cases, ["ar"], {},
                 max_tokens=5, natural_eos=True, eos_ids=(eos,), resume=True)
    corpus.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        audit_run(target, corpus, tmp_path)


def test_natural_eos_stops_early_and_rejects_truncated_references(tmp_path, monkeypatch):
    import json

    from afterimage.speclab import guard
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.live import run_live

    monkeypatch.setattr(guard, "conditions", lambda: {})
    target, draft = pair()
    prompt = [2, 4, 8]
    token, = target.greedy(prompt, 1)
    case = Case("eos", "task", prompt, [token])
    run_live(tmp_path, LiveTarget.from_hf(target.model), [draft], [case], ["chain:k=4"], {},
             max_tokens=6, natural_eos=True, eos_ids=(token,))
    req = json.loads((tmp_path / "live_requests.jsonl").read_text())
    assert req["generated_token_ids"] == [token] and req["reference_sequence_match"]
    assert req["end_reason"] == "eos" and req["complete"]
    with pytest.raises(ValueError, match="end at EOS"):
        run_live(tmp_path, LiveTarget.from_hf(target.model), [], [case], ["ar"], {},
                 max_tokens=6, natural_eos=True, eos_ids=(token + 1,))


def test_feedback_screen_trains_and_times_every_arm_on_cpu(tmp_path, monkeypatch):
    import json

    from afterimage.speclab import guard
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.cost import roofline
    from afterimage.speclab.feedback_screen import ARMS
    from afterimage.speclab.live import run_live

    target, draft = pair(layers=1)
    cases = []
    for i in range(4):
        prompt = [2, 4 + i, 8]
        cases.append(Case(str(i), "test", prompt, target.greedy(prompt, 12)))
    monkeypatch.setattr(guard, "conditions", lambda: {})
    profile = roofline("stream-measured", t1=1.0, n_knee=64, td1=0.01)
    result = run_live(tmp_path, LiveTarget.from_hf(target.model), [draft], cases[-1:],
                      list(ARMS.values()), {profile.name: profile}, calib_cases=cases[:-1],
                      order_seed=29, max_tokens=12)
    assert set(result["methods"]) == set(ARMS.values())
    for line in (tmp_path / "live_requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["case_id"] == "3" and row["complete"] and row["request_seconds"] > 0
        assert row["reference_tokens_checked"] == row["committed_tokens"] == 12
        assert not row["reference_divergences"]
    for line in (tmp_path / "live_traces.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["method"] != ARMS["cost"]:
            assert row["nodes"] <= 512 and row["depth"] <= 24 and len(row["draft_calls"]) <= 32


def test_first_mismatch_is_rechecked_after_timing_on_the_same_prefix(tmp_path, monkeypatch):
    from afterimage.speclab import guard
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.live import run_live

    target, _ = pair(layers=1)
    prompt = [2, 4, 8]
    reference = target.greedy(prompt, 5)
    expected = reference[2]
    reference[2] = (expected + 1) % 96
    monkeypatch.setattr(guard, "conditions", lambda: {})
    result = run_live(tmp_path, LiveTarget.from_hf(target.model), [],
                      [Case("mismatch", "test", prompt, reference)], ["ar"], {},
                      audit_mismatches=True)
    row, = result["same_prefix_audit"]
    assert row["prefix_tokens"] == len(prompt) + 2
    assert row["tree_token"] == row["plain_token"] == expected
    assert row["plain_gap_to_tree_token"] == 0


def test_warm_cost_grid_counts_the_root_and_uses_fit_prompts():
    from types import SimpleNamespace
    from afterimage.speclab.live import warm_cost_profile

    def tree_pass(prefix, tree):
        assert prefix == [1, 2]
        assert len(set(tree.path(i) for i in range(len(tree)))) == len(tree)
        return None, None, (1 + len(tree)) / 100, {}

    target = SimpleNamespace(tree_pass=tree_pass)
    draft = SimpleNamespace(prefill=lambda ids, n: ids, time_pass=lambda ctx, n: n / 1000)
    curve = warm_cost_profile(target, draft, [SimpleNamespace(prompt_ids=[1, 2])])
    assert curve.target_pass(1025) == 10.25
    assert curve.draft_call(32) == pytest.approx(.032)


def test_screen_retimes_both_arms_for_a_flagged_case_only(tmp_path, monkeypatch):
    import json
    from afterimage.speclab import feedback_screen

    ref = tmp_path / "reference.json"
    ref.write_text(json.dumps({"corpus": [{"case_id": k} for k in ["a", "b"]]}))
    seen = []

    def run_arms(out, store, stage, reference, arms, count, manifest, cost_file):
        ids = [r["case_id"] for r in json.loads(reference.read_text())["corpus"]]
        seen.append(ids)
        path = out / stage
        path.mkdir()
        with (path / "live_requests.jsonl").open("w") as f:
            for key in ids:
                for m in arms:
                    flags = ["timing"] if len(seen) == 1 and key == "b" and m == "one" else []
                    f.write(json.dumps({"case_id": key, "method": m, "flags": flags,
                                        "other_mismatches": 0, "attempt": len(seen)}) + "\n")
        return path

    monkeypatch.setattr(feedback_screen, "time_arms", run_arms)
    _, rows = feedback_screen.paired_stage(tmp_path, None, "test", ref, ["one", "two"], 2, {})
    assert seen == [["a", "b"], ["b"]]
    assert all(arm["a"]["attempt"] == 1 and arm["b"]["attempt"] == 2 for arm in rows.values())


@pytest.mark.parametrize(("candidate", "tie_on_evaluation", "bad_prompt"), [
    ("M05", False, False), ("M05", True, False), ("M20", False, False),
    (None, False, False), ("M20", False, True),
])
def test_screen_selects_before_evaluation_and_uses_the_paired_gate(
        tmp_path, monkeypatch, candidate, tie_on_evaluation, bad_prompt):
    import json
    from types import SimpleNamespace
    from afterimage.speclab import feedback_screen as screen

    manifest = {"screen": [f"screen-{i}" for i in range(60)],
                "confirm": [f"confirm-{i}" for i in range(120)], "max_new": 128}
    monkeypatch.setattr(screen, "prepare", lambda out, store: manifest)
    for stage in ("screen", "confirm"):
        reference = {"target_model": screen.TARGET, "temperature": 0, "corpus": [
            {"case_id": key, "prompt_token_ids": [1], "generated_token_ids": [2]}
            for key in manifest[stage]]}
        (tmp_path / f"{stage}-reference.json").write_text(json.dumps(reference))
    baseline = screen.BASELINES["SpecExec-512"]
    stages = []

    def paired(out, store, stage, reference, arms, count, manifest, cost_file=None):
        stages.append(stage)
        path = out / stage
        path.mkdir()
        (path / "live_summary.json").write_text(json.dumps({"same_prefix_audit": []}))
        if stage == "tune":
            assert screen.ARMS["M05"] not in arms
            cases = [f"tune-{i}" for i in range(count)]
        else:
            tuned = screen.ARMS["M20"] if candidate == "M20" else baseline
            assert json.loads((out / "selected.json").read_text())[0]["method"] == tuned
            cases = manifest[stage]
            assert count == len(cases)
            if stage == "confirm":
                assert set(arms) == {baseline, *(screen.ARMS[k] for k in ("M05", "rolling", "M20"))}
                assert cost_file == tmp_path / "tune" / "warm-cost.json"
        rows = {}
        for method in arms:
            seconds = 1.0 if method == baseline else 1.1
            if candidate and method == screen.ARMS[candidate]:
                seconds = 0.8
            if tie_on_evaluation and stage != "tune" and method == screen.ARMS["M20"]:
                seconds = 0.8
            rows[method] = {case: {"complete": True, "request_seconds": seconds, "flags": [],
                                  "committed_tokens": 1, "requested_tokens": 1,
                                  "reference_tokens_checked": 1, "reference_divergences": 0,
                                  "other_mismatches": 0} for case in cases}
            if bad_prompt and stage == "screen" and method == screen.ARMS["M05"]:
                rows[method][cases[0]]["other_mismatches"] = 1
        return [path], rows

    monkeypatch.setattr(screen, "paired_stage", paired)
    args = SimpleNamespace(out=tmp_path, store=None, execute=True, confirm=True)
    with pytest.raises(SystemExit, match="eligible candidate"):
        screen.run(args)
    args.confirm = False
    assert screen.run(args) == 0
    assert stages == ["tune", "screen"]
    result = json.loads((tmp_path / "screen-result.json").read_text())
    assert result["advance"] == (candidate == "M05")
    assert result["m20_control"] == "SpecExec-512"
    assert result["all_m20_pairs"] == (not bad_prompt)
    beats_m20 = candidate == "M05" and not tie_on_evaluation
    assert result["m05_beats_m20"] == beats_m20
    assert result["confirmation_candidate"] == (None if bad_prompt else candidate)
    args.confirm = True
    if candidate is None or bad_prompt:
        with pytest.raises(SystemExit, match="eligible candidate"):
            screen.run(args)
        assert stages == ["tune", "screen"]
        return
    assert screen.run(args) == 0
    assert stages == ["tune", "screen", "confirm"]
    confirmed = json.loads((tmp_path / "confirm-result.json").read_text())
    assert confirmed["qwen_greedy_confirmed"] and confirmed["confirmation_candidate"] == candidate
    assert confirmed["m05_beats_m20"] == beats_m20
    assert set(confirmed["comparisons"]["M20"]["paired_cases"]) == set(manifest["confirm"])


def test_funnel_keep_is_ancestor_closed_and_bounded():
    tree = DraftTree()
    for path in [(1, 2, 3), (1, 4), (5, 6), (7,)]:
        tree.add_path(path)
    early = [-0.1, -0.2, -0.3, -1.0, -0.5, -0.1, -3.0]
    for keep in range(1, len(tree) + 1):
        kept = funnel_keep(tree, early[: len(tree)], keep)
        assert len(kept) == keep
        assert all(tree.parents[i] == ROOT or tree.parents[i] in kept for i in kept)


def test_funnel_is_exact_and_keeping_everything_equals_the_full_tree():
    target, draft = pair(layers=4)
    rng = random.Random(9)
    prompt = [rng.randrange(96) for _ in range(9)]
    ref = target.greedy(prompt, 30)
    calib = calibration_from_oracles([ModelOracle(draft, prompt, ref)], draft.topk)
    full = make_planner("funnel:k=32,keep=32,layer=0.5")
    full.fit(calib)
    base = make_planner("specexec:k=32,b=4")
    base.fit(calib)
    t_or = ModelOracle(target, prompt, ref)
    a = emulate_case(full, ModelOracle(draft, prompt, ref), t_or, "c")
    b = emulate_case(base, ModelOracle(draft, prompt, ref), t_or, "c")
    assert all(r.exact for r in a)
    assert [r.accepted for r in a] == [r.accepted for r in b]
    narrow = make_planner("funnel:k=32,keep=4,layer=0.25")
    narrow.fit(calib)
    c = emulate_case(narrow, ModelOracle(draft, prompt, ref), t_or, "c")
    assert all(r.exact for r in c)
    assert sum(r.committed for r in c) == len(ref)
    assert all(r.accepted <= r.replay_accepted for r in c)
    r0 = c[0].notes
    assert r0["kept"] <= 4 and r0["funnel_layer"] == 1
    assert r0["effective_nodes"] == pytest.approx((c[0].nodes * 1 + r0["kept"] * 3) / 4)


def test_funnel_pass_is_charged_its_effective_nodes():
    from afterimage.speclab.cost import roofline
    from afterimage.speclab.metrics import pass_seconds
    prof = roofline("p", t1=1.0, n_knee=8, td1=0.0)
    rec = {"nodes": 63, "draft_calls": [], "planner_seconds": 0.0,
           "notes": {"effective_nodes": 15}}
    assert pass_seconds(rec, prof)[0] == pytest.approx(prof.target_pass(16))
    assert pass_seconds({**rec, "notes": {}}, prof)[0] == pytest.approx(prof.target_pass(64))


# ------------------------------------------------------------------ GPU: streaming engine

try:
    import triton  # noqa: F401
    _GPU = torch.cuda.is_available()
except ImportError:
    _GPU = False


@pytest.mark.skipif(not _GPU, reason="needs CUDA + triton")
def test_engine_tree_pass_is_bit_exact_and_live_run_matches_greedy(tmp_path, monkeypatch):
    import importlib.util
    import pathlib

    from afterimage.runtime.config import EngineConfig
    from afterimage.runtime.streaming_engine import StreamingLosslessModel
    spec = importlib.util.spec_from_file_location(
        "_engine_gpu_helpers", pathlib.Path(__file__).with_name("test_streaming_engine_gpu.py"))
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    cfg, ref_model = helpers._build_tiny_model(tie=False, seed=3)
    store = helpers._make_store(tmp_path, monkeypatch, ref_model, cfg, "fake/live-tree", "live")
    ref_gpu = ref_model.to("cuda")
    rng = random.Random(1)
    prefix = [rng.randrange(cfg.vocab_size) for _ in range(6)]
    tree = DraftTree()
    for path in [(3, 4), (3, 5, 6), (7,)]:
        tree.add_path(path)
    engine = StreamingLosslessModel("fake/live-tree", store, device="cuda",
                                    config=EngineConfig(io_prefetch_depth=1))
    try:
        live = LiveTarget.from_engine(engine)
        root, nodes, _, counters = live.tree_pass(prefix, tree)
        from afterimage.speclab.live import tree_inputs
        ids, mask, pos = tree_inputs(prefix, tree, "cuda", torch.bfloat16)
        with torch.no_grad():
            want = ref_gpu(input_ids=ids, attention_mask=mask, position_ids=pos,
                           use_cache=False).logits[0]
        assert torch.equal(root, want[len(prefix) - 1])
        assert torch.equal(nodes, want[len(prefix):])
        assert counters["bytes_read"] > 0
        # a live run with chain drafts commits the engine's own greedy text
        greedy = engine.generate_greedy(torch.tensor([prefix], device="cuda"), 12)
        greedy = greedy[0, len(prefix):].tolist()
        drafter = CausalLM(ref_gpu, "same-weights", topk=4)
        d_or = ModelOracle(drafter, prefix, greedy)
        planner = make_planner("chain:k=4")
        recs = live_case(planner, d_or, live, prefix, "c")
        if all(r.exact for r in recs):
            assert sum(r.committed for r in recs) == len(greedy)
        else:  # BF16, random weights: only a numerical tie between the two orders may differ
            assert recs[-1].notes["mismatch_logit_gap"] is not None
            assert recs[-1].notes["mismatch_logit_gap"] < 0.5
    finally:
        engine.close()


def test_near_tie_requests_stay_paired_and_verifier_errors_are_counted():
    from afterimage.speclab.live_comparison import compare_requests

    def request(seconds, **kwargs):
        return {"request_seconds": seconds, "flags": [], "complete": True, "committed_tokens": 16,
                "reference_tokens_checked": 16, "reference_divergences": 0,
                "other_mismatches": 0, **kwargs}

    control = {"a": request(16), "b": request(16, reference_divergences=1,
                                                reference_tokens_checked=8), "c": request(16)}
    candidate = {"a": request(12), "b": request(12), "c": request(12, other_mismatches=1,
                                                                  reference_divergences=1)}
    result = compare_requests(control, candidate)
    assert result["paired_cases"] == ["a", "b"]          # the tie stays, the error leaves
    assert result["excluded_cases"] == {"c": "reference mismatch outside the tie threshold"}
    assert result["verifier_errors"] == 1
    assert result["tie_stops"] == {"control": 1, "candidate": 1}
    assert result["tokens_checked_fraction"]["control"] == 40 / 48
    assert not result["exact_on_paired_requests"]        # the strict count, still reported


def test_a_resumed_live_run_keeps_finished_requests_and_redoes_a_cut_one(tmp_path, monkeypatch):
    import json

    from afterimage.speclab import guard
    from afterimage.speclab.corpus import Case
    from afterimage.speclab.live import run_live

    target, draft = pair()
    cases = [Case("p%d" % i, "test", [2, 4, 8 + i], target.greedy([2, 4, 8 + i], 6))
             for i in range(3)]
    monkeypatch.setattr(guard, "conditions", lambda: {})

    def go(resume=False):
        return run_live(tmp_path, LiveTarget.from_hf(target.model), [draft], cases,
                        ["chain:k=4"], {}, max_tokens=6, fixed_tokens=True, resume=resume)
    go()
    req = tmp_path / "live_requests.jsonl"
    tr = tmp_path / "live_traces.jsonl"
    full = [json.loads(line) for line in req.read_text().splitlines()]
    passes = [json.loads(line) for line in tr.read_text().splitlines()]
    # cut the run during the third request: its passes are written, its request is not
    req.write_text("".join(json.dumps(r) + "\n" for r in full[:2]))
    tr.write_text("".join(json.dumps(r) + "\n" for r in passes))
    result = go(resume=True)
    again = [json.loads(line) for line in req.read_text().splitlines()]
    assert [r["case_id"] for r in again] == ["p0", "p1", "p2"]
    assert again[:2] == full[:2]                                # kept, not rerun
    redone = [json.loads(line) for line in tr.read_text().splitlines()]
    assert sum(r["case_id"] == "p2" for r in redone) == sum(r["case_id"] == "p2" for r in passes)
    assert result["methods"]["chain:k=4"]["tokens"] == sum(r["committed_tokens"] for r in again)
