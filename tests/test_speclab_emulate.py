"""Mode E (real tree verification) must agree with mode R (replay) exactly."""
from __future__ import annotations

import copy
import random

import numpy as np

import pytest
import torch

from afterimage.speclab.models import CausalLM
from afterimage.speclab.oracle import ModelOracle
from afterimage.speclab.planners import make_planner
from afterimage.speclab.replay import calibration_from_oracles, emulate_case, replay_case

transformers = pytest.importorskip("transformers")


def pair(noise: float = 0.3):
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, tie_word_embeddings=False)
    target = transformers.Qwen3ForCausalLM(cfg).float()
    target.config._attn_implementation = "sdpa"
    draft = copy.deepcopy(target)
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn_like(p) * noise * p.std())
    return CausalLM(target, "t", topk=4), CausalLM(draft, "d", topk=12)


@pytest.mark.parametrize("spec", ["chain:k=6", "kary:w=3-2-1-1", "sequoia:n=24,d=8",
                                  "opt-tree:n=24", "specexec:k=32,b=8"])
def test_emulation_is_exact_and_matches_replay(spec):
    target, draft = pair()
    rng = random.Random(3)
    prompt = [rng.randrange(96) for _ in range(9)]
    ref = target.greedy(prompt, 30)
    d_or = ModelOracle(draft, prompt, ref)
    t_or = ModelOracle(target, prompt, ref)
    planner = make_planner(spec)
    planner.fit(calibration_from_oracles([d_or], draft.topk))
    em = emulate_case(planner, d_or, t_or, "c")
    rp = replay_case(planner, d_or, "c")
    assert all(r.exact for r in em)
    assert [r.accepted for r in em] == [r.accepted for r in rp]
    assert [r.committed for r in em] == [r.committed for r in rp]
    assert sum(r.committed for r in em) == len(ref)


@pytest.mark.parametrize("spec", ["chain:k=6", "specexec:k=32,b=8"])
def test_emulation_exact_at_temperature_one(spec):
    """Noise-coupled sampling: the verifier reproduces the sampled reference exactly."""
    target, draft = pair()
    rng = random.Random(7)
    prompt = [rng.randrange(96) for _ in range(9)]
    ref = target.greedy(prompt, 30, temperature=1.0, seed=11)
    assert ref != target.greedy(prompt, 30), "sampling should differ from greedy here"
    d_or = ModelOracle(draft, prompt, ref)
    t_or = ModelOracle(target, prompt, ref, choice=(1.0, 11))
    planner = make_planner(spec)
    planner.fit(calibration_from_oracles([d_or], draft.topk))
    em = emulate_case(planner, d_or, t_or, "c", temperature=1.0, seed=11)
    rp = replay_case(planner, d_or, "c")
    assert all(r.exact for r in em)
    assert [r.accepted for r in em] == [r.accepted for r in rp]


def test_noise_coupled_sampler_follows_the_softmax():
    """argmax(logits/T + Gumbel) over many seeds reproduces softmax(logits/T)."""
    from afterimage.speclab.models import choose
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
    T = 0.8
    n = 6000
    counts = torch.zeros(5)
    for seed in range(n):
        counts[choose(logits, T, seed, 0)] += 1
    expected = torch.softmax(logits / T, 0) * n
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < 18.5, chi2  # chi-square 4 dof, p ~ 0.001


def _train_on(planner, d_or, ref):
    from afterimage.speclab.planners import PlanContext
    for pos in range(len(ref)):
        planner.collect(PlanContext(d_or, pos, [], case_id="cal"), ref[pos:])
    planner.train()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("spec", ["belief:k=24", "belief:k=24,probe=2",
                                  "belief:k=24,tree=scenario,sims=16"])
def test_belief_planners_are_exact_under_real_verification(spec, temperature):
    """Planners that learn from verification still only choose trees: real tree
    verification reproduces the reference exactly, and replay with full target
    feedback makes the same decisions as emulation (same verdicts, same belief)."""
    from afterimage.speclab.replay import TargetFeedback
    target, draft = pair()
    rng = random.Random(5)
    cal_prompt = [rng.randrange(96) for _ in range(9)]
    prompt = [rng.randrange(96) for _ in range(9)]
    cal_ref = target.greedy(cal_prompt, 30)
    ref = target.greedy(prompt, 30, temperature=temperature, seed=3)
    choice = (temperature, 3) if temperature > 0 else None
    d_or = ModelOracle(draft, prompt, ref)
    planner_e, planner_r = make_planner(spec), make_planner(spec)
    for p in (planner_e, planner_r):
        _train_on(p, ModelOracle(draft, cal_prompt, cal_ref), cal_ref)
    t_or = ModelOracle(target, prompt, ref, choice=choice)
    em = emulate_case(planner_e, d_or, t_or, "c", temperature=temperature, seed=3)
    rp = replay_case(planner_r, d_or, "c",
                     feedback=TargetFeedback(ModelOracle(target, prompt, ref, choice=choice),
                                             temperature, 3))
    assert all(r.exact for r in em)
    assert [r.accepted for r in em] == [r.accepted for r in rp]
    assert [r.nodes for r in em] == [r.nodes for r in rp]
    assert np.allclose(planner_e.cal.m, planner_r.cal.m)
