"""The CUDA-graph drafter (speclab/graph_draft.py) gives the Hugging Face drafter's
distributions: prefill, committed-text extension and cached tree steps, eagerly on the CPU
and as graph replays on the GPU."""
from __future__ import annotations

import random

import pytest
import torch

from afterimage.speclab.graph_draft import GraphCausalLM, from_hf
from afterimage.speclab.models import CausalLM
from afterimage.speclab.tree import DraftTree

transformers = pytest.importorskip("transformers")


def tiny(seed=0, device="cpu", dtype=torch.float32, vocab=97):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=1024, tie_word_embeddings=False)
    model = transformers.Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
    model.config._attn_implementation = "sdpa"
    return CausalLM(model.eval(), name="tiny", topk=8)


def tiny_llama(seed=0, device="cpu", dtype=torch.float32, vocab=97):
    """Llama 3.1's layout: no query and key norms, and its RoPE frequency scaling."""
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5,
        max_position_embeddings=1024, rope_theta=500000.0, tie_word_embeddings=False,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                      "high_freq_factor": 4.0, "original_max_position_embeddings": 64})
    model = transformers.LlamaForCausalLM(config).to(device=device, dtype=dtype)
    model.config._attn_implementation = "sdpa"
    return CausalLM(model.eval(), name="tiny-llama", topk=8)


def _paths(rng, frontier, width, vocab=97):
    return [p + (t,) for p in frontier for t in rng.sample(range(vocab), width)]


def _compare(ref: CausalLM, lm: GraphCausalLM, rel: float, top_exact: bool):
    rng = random.Random(3)
    prompt = [rng.randrange(97) for _ in range(11)]
    rc, gc = ref.prefill(prompt, len(prompt)), lm.prefill(prompt, len(prompt))
    for a, b in zip(rc.position_topk, gc.position_topk):
        assert a.argmax == b.argmax
        assert b.probs == pytest.approx(a.probs, rel=rel, abs=1e-5)
    for step in range(2):                       # two passes: tree, then commit text
        frontier, seen = [()], {}
        for depth in range(3):
            paths = _paths(rng, frontier, 2 if depth < 2 else 1)
            got = lm.tree_topk_cached(gc, gc.length, paths)
            for p in paths:
                tree = DraftTree()
                tree.add_path(p)
                want = ref.tree_topk(rc, rc.length, tree.tokens, tree.parents, tree.depths)[-1]
                assert got[p].argmax == want.argmax or not top_exact
                assert got[p].probs == pytest.approx(want.probs, rel=rel, abs=1e-4)
            seen.update(got)
            frontier = paths
        lm.end_tree(gc)
        commit = [rng.randrange(97) for _ in range(3 + step)]
        ref.extend_prefill(rc, commit)
        lm.extend_prefill(gc, commit)
        assert gc.length == rc.length
        assert gc.position_topk[-1].argmax == rc.position_topk[-1].argmax


def test_lean_drafter_matches_hugging_face_on_cpu():
    ref = tiny()
    lm = GraphCausalLM(ref, from_hf(ref.model), capacity=256, use_graphs=False)
    _compare(ref, lm, rel=1e-4, top_exact=True)


def test_lean_llama_drafter_matches_hugging_face_on_cpu():
    ref = tiny_llama()
    lean = from_hf(ref.model)
    assert all(ly.qn_w is None for ly in lean.layers)
    _compare(ref, GraphCausalLM(ref, lean, capacity=256, use_graphs=False), rel=1e-4, top_exact=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_llama_drafter_matches_hugging_face_on_gpu():
    ref = tiny_llama(device="cuda", dtype=torch.bfloat16)
    lm = GraphCausalLM(ref, from_hf(ref.model), capacity=256)
    _compare(ref, lm, rel=5e-2, top_exact=False)
    assert lm._graphs, "graph replays were not used"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_drafter_matches_hugging_face_on_gpu():
    ref = tiny(device="cuda", dtype=torch.bfloat16)
    lm = GraphCausalLM(ref, from_hf(ref.model), capacity=256)
    _compare(ref, lm, rel=5e-2, top_exact=False)
    assert lm._graphs, "graph replays were not used"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_replay_equals_eager_lean_forward():
    ref = tiny(device="cuda", dtype=torch.bfloat16, seed=5)
    eager = GraphCausalLM(ref, from_hf(ref.model), capacity=256, use_graphs=False)
    graph = GraphCausalLM(ref, from_hf(ref.model), capacity=256)
    prompt = list(range(5, 18))
    ce, cg = eager.prefill(prompt, len(prompt)), graph.prefill(prompt, len(prompt))
    paths = [(3,), (4,), (3, 9), (3, 10), (4, 11)]
    a = eager.tree_topk_cached(ce, ce.length, paths)
    b = graph.tree_topk_cached(cg, cg.length, paths)
    for p in paths:
        assert list(a[p].tokens) == list(b[p].tokens)
        assert a[p].probs == pytest.approx(b[p].probs, rel=1e-6, abs=1e-7)


def test_cache_grows_and_keeps_the_committed_text():
    ref = tiny(seed=9)
    lm = GraphCausalLM(ref, from_hf(ref.model), capacity=16, use_graphs=False)
    prompt = list(range(1, 15))
    ctx = lm.prefill(prompt, len(prompt))
    before = lm.lean.capacity
    more = [20 + (i % 50) for i in range(before)]         # past the first capacity
    lm.extend_prefill(ctx, more)
    assert lm.lean.capacity > before
    rc = ref.prefill(prompt, len(prompt))
    ref.extend_prefill(rc, more)
    assert ctx.position_topk[-1].argmax == rc.position_topk[-1].argmax


def test_a_tree_larger_than_the_cache_restarts_it_with_the_same_distributions():
    ref = tiny(seed=11)
    lm = GraphCausalLM(ref, from_hf(ref.model), capacity=16, use_graphs=False)
    prompt = list(range(3, 12))
    ctx, rc = lm.prefill(prompt, len(prompt)), ref.prefill(prompt, len(prompt))
    room = lm.lean.capacity - ctx.length
    size = lm.lean.L
    rng = random.Random(1)
    frontier, fed = [()], 0
    while fed <= room + 10:                    # feed past the cache's free slots
        paths = _paths(rng, frontier, 3)[:8]
        got = lm.tree_topk_cached(ctx, ctx.length, paths)
        fed += len(got)
        for p in paths:
            tree = DraftTree()
            tree.add_path(p)
            want = ref.tree_topk(rc, rc.length, tree.tokens, tree.parents, tree.depths)[-1]
            assert got[p].argmax == want.argmax
        frontier = paths
    assert getattr(lm, "tree_resets", 0) >= 1
    assert lm.lean.L == size                            # restarted, not grown
