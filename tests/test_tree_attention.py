"""Split prefix + gathered-ancestor attention equals one dense masked softmax."""
import pytest
import torch

ta = pytest.importorskip("afterimage.runtime.tree_attention")
gpu = pytest.mark.skipif(ta.triton is None or not torch.cuda.is_available(), reason="needs CUDA")


@gpu
@pytest.mark.parametrize("B,G,P,A", [(1, 4, 1, 1), (16, 4, 900, 8), (64, 4, 1931, 33),
                                     (48, 5, 37, 64), (128, 4, 4000, 3)])
def test_tree_attention_matches_dense(B, G, P, A):
    torch.manual_seed(B + P)
    KV, D, L = 8, 128, 6000
    q = torch.randn(KV, G * B, D, device="cuda").to(torch.bfloat16)
    k = torch.randn(KV, L, D, device="cuda").to(torch.bfloat16)
    v = torch.randn(KV, L, D, device="cuda").to(torch.bfloat16)
    # distinct ancestor slots per node, all after the prefix (as in a tree)
    anc = torch.stack([P + torch.randperm(L - P, device="cuda")[:A] for _ in range(B)])
    bias = torch.zeros(B, A, device="cuda")
    counts = torch.randint(1, A + 1, (B,), device="cuda")
    bias[torch.arange(A, device="cuda")[None, :] >= counts[:, None]] = float("-inf")
    scale = D ** -0.5
    got = ta.tree_attention(q, k, v, torch.tensor([P], dtype=torch.int32, device="cuda"),
                            anc, bias, scale).float()
    want = ta.tree_attention_reference(q, k, v, P, anc, bias, scale).float()
    assert (got - want).abs().max() < 2e-2
