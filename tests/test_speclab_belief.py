"""Belief-space planners and the other new methods: correctness properties."""
from __future__ import annotations

import collections
import random

import numpy as np
import pytest

from afterimage.speclab.belief import Calibrator, sigmoid
from afterimage.speclab.cost import roofline
from afterimage.speclab.oracle import NgramOracle, SyntheticOracle
from afterimage.speclab.planners import PlanContext, make_planner
from afterimage.speclab.planners_belief import depth_weights
from afterimage.speclab.registry import METHODS, campaign_methods, classify
from afterimage.speclab.replay import Feedback, node_labels, replay_case
from afterimage.speclab.tree import ROOT, DraftTree

FLAT = roofline("flat", t1=1.0, n_knee=64, td1=0.01)
LINEAR = roofline("linear", t1=1.0, n_knee=4, td1=0.01)
PROFILES = {"flat": FLAT, "linear": LINEAR}


def sources(seed=0, n=60, with_ngram=False):
    rng = random.Random(seed)
    ref = [rng.randrange(48) for _ in range(n)]
    # repeat a chunk so the n-gram source has something to find
    ref = ref[:20] + ref[5:20] + ref[35:]
    out = {"a": SyntheticOracle(ref, vocab=48, k=8, p_top1=0.7, seed=seed),
           "b": SyntheticOracle(ref, vocab=48, k=8, p_top1=0.4, seed=seed + 100)}
    if with_ngram:
        out["ngram"] = NgramOracle([1, 2, 3], ref)
    return out


def trained(spec, with_ngram=False):
    planner = make_planner(spec, PROFILES)
    if getattr(planner, "needs_training", False):
        for s in range(4):
            orcs = sources(s, with_ngram=with_ngram)
            ref = orcs["a"].ref
            for pos in range(len(ref)):
                planner.collect(PlanContext(orcs, pos, [], case_id="t%d" % s), ref[pos:])
        planner.train()
    if getattr(planner, "needs_rl", False):
        class C:
            def __init__(self, i):
                self.case_id = "c%d" % i
        planner.train_rl(lambda c: sources(int(c.case_id[1:]) + 10, with_ngram=with_ngram),
                         [C(0), C(1)], log=lambda m: None)
    return planner


# ------------------------------------------------------------------ belief


def test_kalman_belief_recovers_a_shifted_calibration():
    """Data generated with logit = 1.0 + 0.6 z0: the EKF moves from the prior
    [0, 1, 0] toward it, and the belief's uncertainty shrinks."""
    rng = np.random.default_rng(0)
    cal = Calibrator(prior_var=(1.0, 0.5, 0.1), q=0.0)
    var0 = np.trace(cal.P)
    z0 = rng.normal(0, 2, 3000)
    depth = rng.integers(1, 9, 3000)  # varied, so the depth slope is identifiable
    phi = Calibrator.phi(z0, depth)
    y = rng.random(3000) < sigmoid(1.0 + 0.6 * z0)
    cal.update(phi, y.astype(float))
    assert abs(cal.m[0] - 1.0) < 0.2 and abs(cal.m[1] - 0.6) < 0.15
    assert np.trace(cal.P) < 0.05 * var0
    assert cal.info_gain(phi[:5]).max() < 0.01


def test_kalman_process_noise_tracks_a_regime_change():
    rng = np.random.default_rng(1)
    slow, fast = Calibrator(q=0.0), Calibrator(q=0.02)
    for bias in (2.0, -2.0):
        for _ in range(60):
            z0 = rng.normal(0, 1, 8)
            phi = Calibrator.phi(z0, np.ones(8))
            y = (rng.random(8) < sigmoid(bias + z0)).astype(float)
            for cal in (slow, fast):
                cal.predict_step()
                cal.update(phi, y)
    assert fast.m[0] < slow.m[0], "the filter with process noise follows the new regime"


def test_information_bonus_respects_fisher_updates():
    cal = Calibrator()
    phi = Calibrator.phi(np.array([0.0]), np.array([1.0]))[0]
    g0 = cal.info_gain(phi[None])[0]
    P1 = cal.fisher(cal.P, phi)
    assert cal.info_gain(phi[None], P1)[0] < g0  # a second identical probe is worth less


def test_risk_weights_are_non_increasing():
    for risk in ("none", "log", "chance2", "chance4"):
        w = depth_weights(risk, 16)
        assert np.all(np.diff(w) <= 1e-12), risk


BELIEF_SPECS = ["belief:k=32", "belief:k=32,online=0", "belief:k=32,src=all",
                "belief:size=avg@linear", "belief:size=ratio@linear", "belief:k=32,probe=2",
                "belief:k=32,tree=scenario,sims=16", "belief:k=32,tree=mcts,sims=16",
                "belief:k=32,tree=astar,calls=3", "belief:k=32,risk=log",
                "belief:k=32,risk=chance2", "beliefspec:k=48,sims=16@linear"]


@pytest.mark.parametrize("spec", BELIEF_SPECS)
def test_belief_planners_build_valid_trees_and_commit_everything(spec):
    planner = trained(spec)
    orcs = sources(9)
    recs = replay_case(planner, orcs, "eval", "t")
    assert sum(r.committed for r in recs) == len(orcs["a"].ref)
    for r in recs:
        assert r.nodes <= planner.budget
        assert len(r.draft_calls) == len(r.draft_sources)
        if "calls=" in spec:
            assert len(r.draft_calls) <= 3 * (3 if "src=all" in spec else 1)
    assert recs[-1].notes["belief"]["theta"]


def test_online_belief_learns_from_verification():
    planner = trained("belief:k=32")
    m0 = planner.cal.m0.copy()
    replay_case(planner, sources(11), "x", "t")
    assert not np.allclose(planner.cal.m, m0)
    frozen = trained("belief:k=32,online=0")
    replay_case(frozen, sources(11), "x", "t")
    assert np.allclose(frozen.cal.m, frozen.cal.m0)


def test_risk_averse_trees_spend_more_budget_near_the_root():
    """Same context, same belief: the chance-constrained tree holds at least as many
    depth <= 2 nodes (it protects P(accepted >= 2)), and the expected-value tree has
    at least as much belief-expected length."""
    deep = trained("belief:k=24")
    safe = trained("belief:k=24,risk=chance2")
    orcs = sources(12)
    for pos in (0, 7, 19, 33):
        t1 = deep.plan(PlanContext(orcs, pos, [], case_id="r"))
        t2 = safe.plan(PlanContext(orcs, pos, [], case_id="r"))
        shallow = lambda t: sum(d <= 2 for d in t.depths)  # noqa: E731
        assert shallow(t2) >= shallow(t1)
        assert t1.expected_tokens() >= t2.expected_tokens() - 1e-9


def test_probes_change_the_tree():
    plain = trained("belief:k=24")
    probing = trained("belief:k=24,probe=50")
    orcs = sources(13)
    t1 = plain.plan(PlanContext(orcs, 0, [], case_id="p"))
    t2 = probing.plan(PlanContext(orcs, 0, [], case_id="p"))
    paths = lambda t: {t.path(i) for i in range(len(t))}  # noqa: E731
    assert paths(t1) != paths(t2)
    t2.to_spec_tree().validate()


def test_average_reward_sizing_uses_the_long_run_rate():
    planner = trained("belief:size=avg@linear")
    replay_case(planner, sources(14), "a", "t")
    planner.reset("b")  # folds prompt a's rate into the prior
    assert planner._rho_g is not None and planner._rho_g > 0


def test_path_mode_labels_match_the_reference():
    tree = DraftTree()
    a = tree.add(ROOT, 5)
    tree.add(a, 6)
    b = tree.add(a, 7)
    tree.add(b, 8)
    tree.add(ROOT, 9)
    labels, mode = node_labels(tree, [5, 7, 1, 2], accepted=2)
    assert mode == "path"
    # 5 ok, 6 no (ref 7), 7 ok, 8 no (ref 1), 9 no (ref 5)
    assert labels == [True, False, True, False, False]

    class Target:  # full mode: off-path parent 6 would have produced 3
        def choices(self, pos, paths):
            return [3 for _ in paths]
    tree.add(1, 3)
    labels, mode = node_labels(tree, [5, 7, 1, 2], accepted=2, provider=Target())
    assert mode == "full" and labels[-1] is True


def test_feedback_reaches_the_planner():
    seen = []

    class Spy:
        uses_feedback = False
        name = "spy"
        family = "spy"
        budget = 4

        def reset(self, case_id):
            seen.append(("reset", case_id))

        def plan(self, ctx):
            return make_planner("chain:k=4").plan(ctx)

        def observe(self, ctx, fb):
            assert isinstance(fb, Feedback) and len(fb.labels) == len(fb.tree)
            seen.append(("obs", fb.pos))

    replay_case(Spy(), sources(1), "s", "t")
    assert seen[0] == ("reset", "s") and len(seen) > 2


# ------------------------------------------------------------------ the others


@pytest.mark.parametrize("spec", ["rl:epochs=1,episodes=2@flat", "bpred@flat", "critic:k=32",
                                  "contingency:k=32", "recycle:k=32", "phrase:k=32",
                                  "meta@flat"])
def test_extra_planners_commit_everything(spec):
    planner = trained(spec, with_ngram=True)
    orcs = sources(21, with_ngram=True)
    recs = replay_case(planner, orcs, "e", "t")
    assert sum(r.committed for r in recs) == len(orcs["a"].ref)
    assert all(r.nodes <= max(planner.budget, 1) for r in recs)


def test_rl_observation_does_not_see_the_answer_length():
    from afterimage.speclab.env import observation
    o1 = observation([], None, 10)
    o2 = observation([], None, 10)
    assert np.array_equal(o1, o2) and o1[-1] == 10 / 512


def test_contingency_hides_drafting_when_it_predicted_the_outcome():
    planner = trained("contingency:k=32", with_ngram=True)
    recs = replay_case(planner, sources(22, with_ngram=True), "c", "t")
    assert any(r.notes.get("draft_hidden") for r in recs[1:])
    from afterimage.speclab.metrics import pass_seconds
    hidden = next(r for r in recs if r.notes.get("draft_hidden")).to_json()
    assert pass_seconds(hidden, FLAT)[1] == 0.0


def test_phrase_extends_leaves_with_ngram_tokens():
    planner = trained("phrase:k=32", with_ngram=True)
    tree = planner.plan(PlanContext(sources(23, with_ngram=True), 30, [], case_id="p"))
    assert "ngram" in tree.sources


def test_bpred_learns_across_prompts():
    planner = trained("bpred@flat")
    for s in range(3):
        replay_case(planner, sources(30 + s), "b%d" % s, "t")
    assert sum(len(t) for t in planner.tables.values()) > 0


# ------------------------------------------------------------------ registry


def test_registry_is_in_priority_order_and_every_spec_builds():
    ranks = [e.rank for e in METHODS]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks)
    specs = campaign_methods(["flat", "linear"], 3)
    assert len(specs) == len(set(specs))
    for spec in specs:
        make_planner(spec, PROFILES)
    for e in METHODS:
        for spec in e.specs(["flat"], 3, False):
            if not spec.startswith("specexec"):
                assert classify(spec)[1] == e.mid, (spec, e.mid)


def test_every_family_appears_in_the_smoke_set():
    fams = collections.Counter(s.split(":")[0].split("@")[0]
                               for s in campaign_methods(["flat"], 3, smoke=True))
    for fam in ("belief", "beliefspec", "rl", "bpred", "critic", "contingency", "recycle",
                "phrase", "meta", "mix", "union", "ranker"):
        assert fams[fam] >= 1, fam


def test_draft_prior_without_online_updates_reproduces_specexec():
    """The sanity rung of the ablation ladder: belief with the draft probability as its
    prior and no online belief makes SpecExec's decisions, so any difference of the
    other rungs comes from the belief, not from tree-building details."""
    for seed in (40, 41, 42):
        orcs = sources(seed)
        a = replay_case(make_planner("belief:online=0,k=48,b=8"), orcs, "s", "t")
        b = replay_case(make_planner("specexec:k=48,b=8"), sources(seed), "s", "t")
        assert [r.committed for r in a] == [r.committed for r in b]
        assert [r.nodes for r in a] == [r.nodes for r in b]


def test_learn_path_ignores_off_path_verdicts():
    """With learn=path the belief only learns from nodes whose parent the target
    reached, so full-feedback labels at off-path contexts must not move it."""
    planner = make_planner("belief:k=24,learn=path")
    orcs = sources(50)
    ctx = PlanContext(orcs, 0, [], case_id="l")
    tree = planner.plan(ctx)
    ref = orcs["a"].ref
    acc = tree.accepted_length(ref)
    labels, _ = node_labels(tree, ref, acc)
    on_path_count = sum(lb is not None for lb in labels)
    # pretend full feedback labelled every other node too
    full = [lb if lb is not None else False for lb in labels]
    m_before = planner.cal.m.copy()
    planner.observe(ctx, Feedback(0, tree, acc, list(ref[:acc + 1]), full, "full"))
    assert planner.cal.n_obs == on_path_count
    assert not np.allclose(planner.cal.m, m_before) or on_path_count == 0
