"""Batched greedy references equal one-prompt references, and the teacher-forced output
audit finds the same disagreements as the incremental one (tiny Qwen3, FP32, CPU)."""
from __future__ import annotations

import random

import pytest
import torch

from afterimage.speclab import output_audit
from afterimage.speclab.models import CausalLM

transformers = pytest.importorskip("transformers")


def tiny(seed=0, vocab=97):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, tie_word_embeddings=False)
    model = transformers.Qwen3ForCausalLM(config).to(torch.float32).eval()
    model.config._attn_implementation = "sdpa"
    return CausalLM(model, name="tiny", topk=8)


@pytest.mark.parametrize("eos", [set(), {5, 17}])
def test_batched_greedy_equals_one_prompt_at_a_time(eos):
    lm = tiny(seed=3)
    rng = random.Random(4)
    prompts = [[rng.randrange(97) for _ in range(n)] for n in (3, 11, 7, 1, 20)]
    single = [lm.greedy(p, 24, eos) for p in prompts]
    assert lm.greedy_batch(prompts, 24, eos) == single
    assert lm.greedy_batch(prompts[1:2], 24, eos) == single[1:2]


def test_teacher_forced_audit_matches_the_incremental_audit():
    lm = tiny(seed=7)
    rng = random.Random(8)
    for n in (6, 15):
        prompt = [rng.randrange(97) for _ in range(n)]
        output = lm.greedy(prompt, 20)
        for k in (0, 5, 12):                 # inject disagreements, keep the rest greedy
            output[k] = (output[k] + 1) % 97
        inc = output_audit.check_tokens(lm, prompt, output)
        tea = output_audit.check_tokens_teacher(lm, prompt, output)
        assert tea["checked"] == inc["checked"] == len(output)
        assert [d["position"] for d in tea["differences"]] == [d["position"] for d in inc["differences"]]
        for a, b in zip(tea["differences"], inc["differences"]):
            assert a["plain_token"] == b["plain_token"] and a["tree_token"] == b["tree_token"]
            assert a["plain_gap_to_tree_token"] == pytest.approx(b["plain_gap_to_tree_token"], abs=1e-4)
