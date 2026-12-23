"""Planner, replay and metric invariants on synthetic distributions (no models)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from afterimage.speclab.cost import builtin_profiles, roofline
from afterimage.speclab.metrics import acceptance_by_depth, summarize
from afterimage.speclab.oracle import SyntheticOracle
from afterimage.speclab.planners import (Calibration, PlanContext, default_methods,
                                         make_planner, sequoia_shape)
from afterimage.speclab.replay import calibration_from_oracles, replay_case
from afterimage.speclab.tree import ROOT, DraftTree  # noqa: F401

PROFILES = {**builtin_profiles(), "flat": roofline("flat", t1=1.0, n_knee=1e9, td1=0.01)}


def oracle(seed=0, n=60, p_top1=0.7):
    rng = random.Random(seed)
    return SyntheticOracle([rng.randrange(64) for _ in range(n)], vocab=64, k=8,
                           p_top1=p_top1, seed=seed)


@pytest.mark.parametrize("recorded", [0, 1, 3, 8, 9])
def test_ranker_trains_only_where_a_reference_token_was_recorded(recorded):
    src = oracle(n=12, p_top1=1.0)
    ranker = make_planner("ranker:k=64,src=primary", PROFILES)
    ranker.collect(PlanContext(src, 0, []), src.ref[:recorded])
    depths = min(recorded, 8)
    assert len(ranker.y) == 8 * depths
    assert sum(ranker.y) == depths


def fitted(spec, sources=None):
    planner = make_planner(spec, PROFILES)
    planner.fit(calibration_from_oracles([oracle(s) for s in range(3)], 8))
    if getattr(planner, "needs_training", False):
        for s in range(4):
            orcs = multi(s) if sources == "multi" else oracle(s)
            ref = (orcs["a"] if isinstance(orcs, dict) else orcs).ref
            for pos in range(len(ref)):
                planner.collect(PlanContext(orcs, pos, [], case_id="c%d" % s), ref[pos:])
        planner.train()
    return planner


def multi(seed=0, n=60):
    """Two synthetic drafters that see the same reference with different skill."""
    rng = random.Random(seed)
    ref = [rng.randrange(64) for _ in range(n)]
    return {"a": SyntheticOracle(ref, vocab=64, k=8, p_top1=0.7, seed=seed),
            "b": SyntheticOracle(ref, vocab=64, k=8, p_top1=0.4, seed=seed + 100)}


@pytest.mark.parametrize("mode", ["confidence", "pooled", "threshold", "single"])
def test_quota_replays_the_same_path_as_full_tree(mode):
    planner = fitted(f"quota:width=5,depth=9,mode={mode}")
    assert make_planner(planner.name).name == planner.name
    for seed in range(12):
        src = oracle(seed, n=9, p_top1=0.85)
        ctx = PlanContext(src, 0, [])
        tree = planner.plan(ctx)
        positions = []
        for i, token in enumerate(src.ref):
            row = src.expand(0, [tuple(src.ref[:i])])[0]
            positions.append((row.rank_of(token), float(row.probs[0])))
        assert planner.accepted_from_ranks(positions, 0) == tree.accepted_length(src.ref)
        assert tree.max_depth == 9
        assert max(tree.width_at(d) for d in range(1, 10)) <= 5
        assert len(tree) <= planner.budget == 45
        assert len(ctx.draft_calls) == 9
        assert planner.accepted_from_ranks([(None, 0.8)], 0) == 0


def test_single_path_control_keeps_the_likeliest_branch_alive():
    planner = make_planner("quota:depth=6,width=8,mode=single")
    assert list(planner.split(6, 8, 0.70)) == [7, 1]
    assert list(planner.split(6, 8, 0.71)) == [8, 0]
    assert list(planner.split(5, 1, 0.1)) == [1, 0]
    assert planner.accepted_from_ranks([(2, 0.6), (1, 0.5), (2, 0.6)], 0) == 2


def test_quota_uses_calibration_and_divides_only_the_parent_budget():
    planner = make_planner("quota:depth=4,width=4")
    with pytest.raises(RuntimeError, match="calibration"):
        planner.split(4, 4, 0.9)
    planner.fit(Calibration([1, 2] * 50 + [1] * 100, [0.5] * 100 + [0.99] * 100, 2))
    assert list(planner.split(1, 2, 0.5)) == [1, 1]
    assert list(planner.split(4, 2, 0.99)) == [2, 0]
    for q in range(1, 5):
        assert planner.split(4, q, 0.5).sum() == q
    with pytest.raises(ValueError):
        make_planner("quota:width=0")


def test_quota_matches_exhaustive_two_rank_recurrence():
    planner = make_planner("quota:depth=12,width=7,mode=pooled")
    planner.fit(Calibration([1] * 7 + [2] * 2 + [None], [0.65] * 10, 2))
    values = np.zeros(8)
    for depth in range(1, 13):
        updated = np.zeros_like(values)
        child = values + 1
        child[0] = 0
        for width in range(1, 8):
            best = max(0.7 * child[k] + 0.2 * child[width - k] for k in range(width + 1))
            first, second = planner.split(depth, width, 0.65)
            assert 0.7 * child[first] + 0.2 * child[second] == pytest.approx(best)
            updated[width] = best
        values = updated


def test_specexec_depth_control_preserves_default_identity():
    assert make_planner("specexec:k=512,b=64").name == "specexec:k=512,b=64"
    spec = "specexec:k=64,b=8,dmax=3"
    planner = make_planner(spec)
    assert planner.name == spec
    assert planner.plan(PlanContext(oracle(), 0, [])).max_depth == 3


def test_tree_basics_and_spec_tree_validation():
    t = DraftTree()
    a = t.add(ROOT, 5, 0.5)
    b = t.add(a, 6, 0.5)
    t.add(ROOT, 7, 0.25)
    assert t.add(ROOT, 5, 0.9) == a  # no duplicate siblings
    assert t.path(b) == (5, 6) and t.max_depth == 2
    assert t.accepted_length([5, 6, 9]) == 2 and t.accepted_length([7]) == 1
    assert t.accepted_length([1]) == 0
    assert t.expected_tokens() == pytest.approx(1 + 0.5 + 0.25 + 0.25)
    t.to_spec_tree().validate()


def test_sequoia_shape_is_ancestor_closed_and_optimal_order():
    p = np.array([0.6, 0.2, 0.1, 0.05])
    shape, g = sequoia_shape(p, 20, 6)
    s = set(shape)
    assert len(shape) == 20
    for rp in shape:
        assert len(rp) <= 6
        assert len(rp) == 1 or rp[:-1] in s
    assert g == pytest.approx(1 + sum(np.prod([p[r - 1] for r in rp]) for rp in shape))


@pytest.mark.parametrize("spec", default_methods(["stream-3080-qwen14b", "flat"]))
def test_every_default_planner_builds_valid_trees_within_budget(spec):
    planner = fitted(spec)
    orc = oracle(7)
    for pos in (0, 5, 30):
        ctx = PlanContext(orc, pos, [], catchup=3)
        tree = planner.plan(ctx)
        tree.to_spec_tree().validate()
        if planner.budget is not None and planner.family not in ("cost-aware",):
            assert len(tree) <= max(planner.budget, 0) or planner.family == "kary"
        assert all(m >= 1 for m in ctx.draft_calls)
        if len(tree):
            assert ctx.draft_calls, "a non-empty tree must cost at least one draft call"


def test_chain_costs_k_calls_and_follows_top1():
    orc = oracle(1)
    ctx = PlanContext(orc, 0, [], catchup=2)
    tree = make_planner("chain:k=5").plan(ctx)
    assert len(tree) == 5 and tree.max_depth == 5
    assert ctx.draft_calls == [2, 1, 1, 1, 1]
    assert tree.tokens[0] == orc.root(0).argmax


def test_replay_commits_reference_and_counts_passes():
    orc = oracle(2, n=50)
    for spec in ("ar", "chain:k=8", "specexec:k=32,b=8", "opt-tree:n=32"):
        recs = replay_case(fitted(spec), orc, "c", "t")
        assert sum(r.committed for r in recs) == 50
        assert all(r.committed == min(r.accepted + 1, 50 - r.pos) for r in recs)
        assert all(r.accepted <= r.depth for r in recs)
    ar = replay_case(fitted("ar"), orc, "c", "t")
    assert len(ar) == 50 and all(r.nodes == 0 for r in ar)


def test_bigger_trees_accept_at_least_as_much_on_average():
    orcs = [oracle(s, n=80, p_top1=0.6) for s in range(4)]

    def tau(spec):
        recs = [r for o in orcs for r in replay_case(fitted(spec), o, "c", "t")]
        return sum(r.committed for r in recs) / len(recs)

    assert tau("specexec:k=128,b=16") >= tau("specexec:k=8,b=4") >= tau("ar") == 1.0
    assert tau("chain:k=8") > 1.0


def test_summary_speedups_and_flat_profile_identity():
    orc = oracle(3, n=40)
    recs = []
    for spec in ("ar", "chain:k=8", "specexec:k=64,b=8"):
        recs += [r.to_json() for r in replay_case(fitted(spec), orc, "c%d" % 0, "t")]
        recs += [r.to_json() for r in replay_case(fitted(spec), oracle(4, n=40), "c1", "t")]
    for r in recs:
        r["planner_seconds"] = 0.0
    flat = roofline("flat0", t1=1.0, n_knee=1e9, td1=0.0)
    s = summarize(recs, [flat], n_boot=50)
    for method, m in s["methods"].items():
        prof = m["profiles"]["flat0"]
        # with free drafts and a flat pass cost, speedup == tokens per pass
        assert prof["speedup_vs_ar"] == pytest.approx(m["tau"])
    assert s["methods"]["ar"]["tau"] == 1.0
    assert acceptance_by_depth([r for r in recs if r["method"] == "ar"]) == []


def test_calibration_positional_acceptance_sums_to_coverage():
    cal = calibration_from_oracles([oracle(s, p_top1=0.8) for s in range(5)], 8)
    p = cal.positional_acceptance()
    assert 0.6 < p[0] < 0.95 and p.sum() <= 1.0 + 1e-12
    assert isinstance(cal, Calibration)


@pytest.mark.parametrize("spec", ["union:k=32", "mix:k=32", "ranker:k=32",
                                  "ranker:k=32,model=mlp"])
def test_multi_source_planners(spec):
    planner = fitted(spec, sources="multi")
    orcs = multi(9)
    recs = replay_case(planner, orcs, "m", "t")
    assert sum(r.committed for r in recs) == len(orcs["a"].ref)
    used = {src for r in recs for src in r.draft_sources}
    assert used == {"a", "b"}, "both sources must be consulted and charged"
    for r in recs:
        assert len(r.draft_calls) == len(r.draft_sources)
        assert r.nodes <= 32


def test_mix_weights_move_toward_the_better_source():
    planner = fitted("mix:k=16")
    orcs = multi(4, n=120)
    recs = replay_case(planner, orcs, "w", "t")
    w = recs[-1].notes["weights"]
    assert w["a"] > w["b"], w


def test_ngram_oracle_matches_brute_force():
    from afterimage.speclab.oracle import NgramOracle
    import collections

    def brute(ctx):
        for n in range(min(4, len(ctx) - 1), 0, -1):
            suf = tuple(ctx[-n:])
            f = collections.Counter(ctx[i + n] for i in range(len(ctx) - n)
                                    if tuple(ctx[i:i + n]) == suf)
            if f:
                return set(f)
        return set()

    rng = random.Random(1)
    for _ in range(200):
        prompt = [rng.randrange(5) for _ in range(rng.randrange(2, 25))]
        ref = [rng.randrange(5) for _ in range(rng.randrange(1, 25))]
        o = NgramOracle(prompt, ref, n_max=4, k=50)
        pos = rng.randrange(len(ref) + 1)
        path = tuple(rng.randrange(5) for _ in range(rng.randrange(0, 4)))
        row = o.expand(pos, [path])[0] if path else o.root(pos)
        assert set(row.tokens.tolist()) == brute(prompt + ref[:pos] + list(path))


def test_bandit_budget_tries_every_arm_then_exploits():
    planner = fitted("bandit-budget@flat")
    recs = replay_case(planner, oracle(5, n=200), "b", "t")
    arms = [r.notes["arm"] for r in recs]
    assert set(arms[:5]) == {8, 16, 32, 64, 128}


def test_rl_environment_steps_through_a_case():
    from afterimage.speclab.env import SpecEnv

    class C:
        def __init__(self, i):
            self.case_id = "c%d" % i

    actions = [fitted("specexec:k=8,b=4"), fitted("specexec:k=64,b=8")]
    env = SpecEnv(lambda c: oracle(int(c.case_id[1:]), n=50), [C(0), C(1)], actions,
                  PROFILES["flat"], history=3)
    obs = env.reset(0)
    assert obs.shape == (env.observation_size,)
    total, rewards, done = 0, [], False
    rng = random.Random(0)
    while not done:
        obs, r, done, info = env.step(rng.randrange(2))
        total += info["committed"]
        rewards.append(r)
    assert total == 50 and all(r > 0 for r in rewards)


def test_a_zero_logit_gap_is_a_tie_not_a_missing_value():
    from afterimage.speclab.metrics import emulation_checks
    base = {"method": "m", "case_id": "c", "pos": 0, "mode": "E", "accepted": 1,
            "replay_accepted": 1}
    recs = [dict(base, exact=False, notes={"mismatch_logit_gap": 0.0}),
            dict(base, exact=False, notes={"mismatch_logit_gap": None}),
            dict(base, exact=True, notes={})]
    c = emulation_checks(recs)["m"]
    assert c["tie_mismatches"] == 1 and c["other_mismatches"] == 1


def _ref_specexec(p, ctx):
    """SpecExec.plan before candidate pruning (the reference)."""
    import heapq

    from afterimage.speclab.planners import _children, _materialise
    cands = _children((), 1.0, ctx.root(), p.k)
    expanded = set()
    while not (p.calls and len(ctx.draft_calls) >= p.calls):
        top = heapq.nsmallest(p.k, cands)
        todo = [c for c in top if c.path not in expanded and len(c.path) < p.dmax][: p.b]
        if not todo:
            break
        rows = ctx.expand([c.path for c in todo])
        for c, row in zip(todo, rows):
            expanded.add(c.path)
            cands.extend(_children(c.path, -c.neg_path_prob, row, p.k))
    return _materialise(heapq.nsmallest(p.k, cands))


def _ref_cost_aware(p, ctx):
    """CostAware.plan before candidate pruning (the reference)."""
    import heapq

    from afterimage.speclab.planners import _children, _materialise
    cands = _children((), 1.0, ctx.root(), p.kmax)
    draft_s = sum(p.profile.draft_call(m) for m in ctx.draft_calls)
    best, n_star = p._best(cands, draft_s)
    expanded = set()
    while True:
        top = heapq.nsmallest(max(n_star, p.b), cands)
        todo = [c for c in top if c.path not in expanded and len(c.path) < p.dmax][: p.b]
        if not todo:
            break
        rows = ctx.expand([c.path for c in todo])
        for c, row in zip(todo, rows):
            expanded.add(c.path)
            cands.extend(_children(c.path, -c.neg_path_prob, row, p.kmax))
        draft_s = sum(p.profile.draft_call(m) for m in ctx.draft_calls)
        ratio, n = p._best(cands, draft_s)
        if ratio <= best * (1 + 1e-9):
            break
        best, n_star = ratio, n
    return _materialise(heapq.nsmallest(n_star, cands)) if n_star else DraftTree()


@pytest.mark.parametrize("spec,ref", [("specexec:k=512,b=64", _ref_specexec),
                                      ("specexec:k=64,b=8", _ref_specexec),
                                      ("cost-aware:b=16@flat", _ref_cost_aware),
                                      ("cost-aware:b=4@flat", _ref_cost_aware)])
def test_pruned_best_first_planners_build_the_same_trees(spec, ref):
    """Keeping only the current top-k candidates changes nothing: same trees, same calls."""
    for seed in range(3):
        src = SyntheticOracle([random.Random(seed).randrange(64) for _ in range(40)], vocab=64,
                              k=32, p_top1=0.6, seed=seed)
        planner = make_planner(spec, PROFILES)
        for pos in (0, 7):
            a, b = PlanContext(src, pos, []), PlanContext(src, pos, [])
            got, want = planner.plan(a), ref(planner, b)
            assert (got.tokens, got.parents) == (want.tokens, want.parents)
            assert a.draft_calls == b.draft_calls
