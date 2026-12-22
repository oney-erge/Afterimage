"""Tree attention must reproduce plain sequential logits for every node."""
from __future__ import annotations

import random

import pytest
import torch

from afterimage.speclab.models import CausalLM, tree_attention_mask
from afterimage.speclab.tree import ROOT, DraftTree

transformers = pytest.importorskip("transformers")


def tiny_qwen3(seed: int = 0, vocab: int = 97) -> CausalLM:
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, tie_word_embeddings=False)
    model = transformers.Qwen3ForCausalLM(config).to(torch.float32)
    model.config._attn_implementation = "sdpa"
    return CausalLM(model, name="tiny", topk=8)


def random_tree(rng: random.Random, n: int, vocab: int) -> DraftTree:
    tree = DraftTree()
    while len(tree) < n:
        parent = rng.choice([ROOT] + list(range(len(tree))))
        tree.add(parent, rng.randrange(vocab))
    return tree


def test_mask_shape_and_visibility():
    mask = tree_attention_mask([ROOT, 0, ROOT], prefix_len=2, cache_len=4,
                               device="cpu", dtype=torch.float32)
    assert mask.shape == (1, 1, 3, 7)
    visible = mask[0, 0] == 0
    # prefix positions 0,1 visible, cached reference positions 2,3 hidden
    assert visible[:, :2].all() and not visible[:, 2:4].any()
    assert visible[1, 4] and visible[1, 5] and not visible[1, 6]
    assert visible[2, 6] and not visible[2, 4]


@pytest.mark.parametrize("prefix_len", [1, 5, 12])
def test_tree_logits_match_sequential(prefix_len):
    lm = tiny_qwen3()
    rng = random.Random(prefix_len)
    ids = [rng.randrange(97) for _ in range(12)]
    ctx = lm.prefill(ids, prompt_len=3)
    tree = random_tree(rng, 24, 97)
    got = lm.tree_logits(ctx, prefix_len, tree.tokens, tree.parents, tree.depths)
    assert ctx.cache.get_seq_length() == len(ids)  # cropped back
    for node in range(len(tree)):
        ref = lm.sequential_logits(ids[:prefix_len] + list(tree.path(node)))[-1]
        torch.testing.assert_close(got[node], ref, rtol=1e-4, atol=1e-4)


def test_prefill_topk_matches_sequential_argmax():
    lm = tiny_qwen3(seed=3)
    ids = list(range(5, 25))
    ctx = lm.prefill(ids, prompt_len=4)
    seq = lm.sequential_logits(ids)
    for j, row in enumerate(ctx.position_topk):
        assert row.argmax == int(seq[j].argmax())


def test_greedy_matches_sequential_argmax():
    lm = tiny_qwen3(seed=5)
    prompt = [3, 14, 15, 92, 65]
    out = lm.greedy(prompt, 10)
    seq = prompt[:]
    for token in out:
        assert token == int(lm.sequential_logits(seq)[-1].argmax())
        seq.append(token)


def test_cached_tree_steps_match_full_tree_recomputation():
    """Feeding only each draft step's new nodes (the tree's KV kept between steps) gives
    the same distributions as feeding every path with all its ancestors, and end_tree
    leaves the cache holding the committed text only."""
    lm = tiny_qwen3(seed=7)
    rng = random.Random(7)
    prompt = [rng.randrange(97) for _ in range(9)]
    ctx = lm.prefill(prompt, len(prompt))
    ref_ctx = lm.prefill(prompt, len(prompt))
    frontier = [()]
    seen = {}
    for depth in range(4):                       # four draft steps, a few children each
        paths = []
        for p in frontier:
            for t in rng.sample(range(97), 3 if depth < 2 else 1):
                paths.append(p + (t,))
        got = lm.tree_topk_cached(ctx, len(prompt), paths)
        assert set(paths) <= set(got) and not set(got) & set(seen)
        for p in paths:
            tree = DraftTree()
            tree.add_path(p)
            want = lm.tree_topk(ref_ctx, len(prompt), tree.tokens, tree.parents,
                                tree.depths)[-1]
            assert list(got[p].tokens) == list(want.tokens)
            assert got[p].probs == pytest.approx(want.probs, rel=1e-4, abs=1e-6)
        seen.update(got)
        frontier = paths
    assert lm.tree_topk_cached(ctx, len(prompt), list(seen)) == {}   # nothing fed twice
    assert ctx.cache.get_seq_length() == len(prompt) + len(seen)
    lm.end_tree(ctx)
    assert ctx.cache.get_seq_length() == len(prompt) and not ctx.tree_slots
    lm.extend_prefill(ctx, [5, 6])
    assert ctx.position_topk[-1].argmax == lm.sequential_logits(prompt + [5, 6])[-1].argmax()
