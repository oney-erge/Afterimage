"""Attention for tree draft steps: a dense committed prefix plus each node's ancestors.

A draft step feeds a few dozen tree nodes. Each sees the committed text [0, P) and its own
ancestors among the tree nodes fed earlier (at most the tree depth). A dense masked
attention over the whole cache reads every earlier tree node only to mask it out, and the
library kernel runs few blocks for so few query rows (on Qwen3-8B: ~0.35 ms per layer over a
4.5k-slot cache). Here the prefix part is split over the key axis (flash-decoding: many
blocks, P read on the device so a CUDA graph serves every prefix length), the ancestor part
gathers at most A keys per row, and the partial softmaxes merge exactly through their
running maxima and sums. Grouped-query layout: q [KV, G * B, D], row g * B + t is query head
kv * G + g of node t; caches [KV, L, D].
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - depends on the install
    triton = None

SPLITS = 16
NEG = float("-inf")


if triton is not None:
    @triton.jit
    def _prefix_split_kernel(q_ptr, k_ptr, v_ptr, p_ptr, m_ptr, l_ptr, acc_ptr, R, scale,
                             stride_qh, stride_qr, stride_kh, stride_kl,
                             SPLITS: tl.constexpr, BLOCK_R: tl.constexpr,
                             BLOCK_N: tl.constexpr, D: tl.constexpr):
        h = tl.program_id(0)
        rb = tl.program_id(1)
        sp = tl.program_id(2)
        P = tl.load(p_ptr)
        chunk = tl.cdiv(tl.cdiv(P, SPLITS), BLOCK_N) * BLOCK_N
        lo = sp * chunk
        hi = tl.minimum(lo + chunk, P)
        offs_r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_d = tl.arange(0, D)
        mask_r = offs_r < R
        q = tl.load(q_ptr + h * stride_qh + offs_r[:, None] * stride_qr + offs_d[None, :],
                    mask=mask_r[:, None], other=0.0)
        m_i = tl.full([BLOCK_R], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_R], dtype=tl.float32)
        acc = tl.zeros([BLOCK_R, D], dtype=tl.float32)
        for start in range(lo, hi, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < hi
            kv_off = h * stride_kh + offs_n[:, None] * stride_kl + offs_d[None, :]
            k = tl.load(k_ptr + kv_off, mask=mask_n[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where(mask_n[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_ptr + kv_off, mask=mask_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        base = (h * R + offs_r) * (SPLITS + 1) + sp
        tl.store(m_ptr + base, m_i, mask=mask_r)
        tl.store(l_ptr + base, l_i, mask=mask_r)
        tl.store(acc_ptr + base[:, None] * D + offs_d[None, :], acc, mask=mask_r[:, None])


def tree_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, prefix: torch.Tensor,
                   anc: torch.Tensor, anc_bias: torch.Tensor, scale: float) -> torch.Tensor:
    """Attention output [KV, G * B, D] (q's dtype).

    q [KV, G * B, D]; k, v [KV, L, D] (this layer's cache, the step's own keys written);
    prefix: int32 [1] on the device, keys [0, prefix) seen by every row; anc [B, A] cache
    slots of each node's ancestors and itself, anc_bias [B, A] 0 where valid and -inf on
    padding (every row needs at least one valid entry)."""
    if triton is None or not q.is_cuda:
        return tree_attention_reference(q, k, v, int(prefix.reshape(-1)[0]), anc, anc_bias,
                                        scale)
    KV, R, D = q.shape
    B, A = anc.shape
    G = R // B
    m = torch.empty(KV, R, SPLITS + 1, dtype=torch.float32, device=q.device)
    l_ = torch.empty_like(m)
    acc = torch.empty(KV, R, SPLITS + 1, D, dtype=torch.float32, device=q.device)
    block_r = 16 if R <= 16 else 32 if R <= 32 else 64
    grid = (KV, triton.cdiv(R, block_r), SPLITS)
    _prefix_split_kernel[grid](q, k, v, prefix, m, l_, acc, R, scale,
                               q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                               SPLITS=SPLITS, BLOCK_R=block_r, BLOCK_N=64, D=D,
                               num_warps=4, num_stages=2)
    # the ancestors: at most A keys per node, gathered
    ka = k[:, anc.reshape(-1)].view(KV, B, A, D).float()
    va = v[:, anc.reshape(-1)].view(KV, B, A, D).float()
    qf = q.view(KV, G, B, D).float()
    s = torch.einsum("kgbd,kbad->kgba", qf, ka) * scale + anc_bias
    ma = s.amax(-1)
    p = torch.exp(s - ma[..., None])
    m[..., SPLITS] = ma.reshape(KV, R)
    l_[..., SPLITS] = p.sum(-1).reshape(KV, R)
    acc[..., SPLITS, :] = torch.einsum("kgba,kbad->kgbd", p, va).reshape(KV, R, D)
    # merge the partial softmaxes
    mx = m.amax(-1, keepdim=True)
    w = torch.exp(m - mx)
    den = (w * l_).sum(-1)
    out = (w[..., None] * acc).sum(-2) / den[..., None]
    return out.to(q.dtype)


def tree_attention_reference(q, k, v, prefix: int, anc, anc_bias, scale):
    """The same attention as one dense masked softmax (for tests)."""
    KV, R, D = q.shape
    B, A = anc.shape
    G = R // B
    L = k.shape[1]
    mask = torch.full((B, L), NEG, dtype=torch.float32, device=q.device)
    mask[:, :prefix] = 0
    valid = anc_bias == 0
    rows = torch.arange(B, device=q.device)[:, None].expand(B, A)
    mask[rows[valid], anc[valid]] = 0
    s = torch.einsum("krd,kld->krl", q.float(), k.float()) * scale
    s = s + mask.repeat(G, 1)[None]
    return torch.einsum("krl,kld->krd", torch.softmax(s, -1), v.float()).to(q.dtype)
