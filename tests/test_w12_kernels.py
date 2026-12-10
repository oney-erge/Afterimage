"""Fused draft kernels (runtime/w12_kernels.py) against the reference draft paths, and the
vectorised tree mask against the per-node builder it replaced."""
import dataclasses

import pytest
import torch

from afterimage.runtime import w12
from afterimage.speclab.models import tree_attention_mask
from afterimage.speclab.tree import ROOT

wk = pytest.importorskip("afterimage.runtime.w12_kernels")
gpu = pytest.mark.skipif(not wk.fast_draft_available("cuda"),
                         reason="needs Triton and a CUDA GPU with FP8 support")


def _old_tree_mask(parents, prefix_len, cache_len, dtype):
    n = len(parents)
    allow = torch.zeros((n, cache_len + n), dtype=torch.bool)
    allow[:, :prefix_len] = True
    for i, p in enumerate(parents):
        allow[i, cache_len + i] = True
        if p != ROOT:
            allow[i, cache_len:] |= allow[p, cache_len:]
    mask = torch.zeros((n, cache_len + n), dtype=dtype)
    mask.masked_fill_(~allow, torch.finfo(dtype).min)
    return mask[None, None]


@pytest.mark.parametrize("n,prefix,cache", [(1, 5, 5), (7, 3, 9), (64, 40, 52)])
def test_tree_mask_matches_per_node_builder(n, prefix, cache):
    g = torch.Generator().manual_seed(n)
    parents = [ROOT] + [int(torch.randint(-1, i, (1,), generator=g)) for i in range(1, n)]
    new = tree_attention_mask(parents, prefix, cache, "cpu", torch.bfloat16)
    assert torch.equal(new, _old_tree_mask(parents, prefix, cache, torch.bfloat16))


def _planes(rows, cols, device):
    g = torch.Generator().manual_seed(rows + cols)
    w = (torch.randn(rows, cols, generator=g) * 0.02).to(torch.bfloat16)
    flat = w.view(-1)
    pick = torch.randint(0, flat.numel(), (max(3, flat.numel() // 2000),), generator=g)
    third = len(pick) // 3
    flat[pick[:third]] = 0
    flat[pick[third:2 * third]] *= 4000          # above each row's window: escapes
    flat[pick[2 * third:]] *= 1e-7               # below it
    pl = w12.encode(w)
    return dataclasses.replace(pl, ae=pl.ae.to(device), base=pl.base.to(device),
                               esc_idx=pl.esc_idx.to(device), esc_val=pl.esc_val.to(device),
                               b=None)


@gpu
@pytest.mark.parametrize("rows,cols", [(256, 512), (1000, 384), (20000, 256)])
@pytest.mark.parametrize("m", [1, 5, 16, 33, 64, 300])
def test_draft_linear_matches_draft_view(rows, cols, m):
    pl = _planes(rows, cols, "cuda")
    op = wk.prepare(pl)
    assert op.esc_vals.numel() > 0
    x = torch.randn(m, cols, device="cuda").to(torch.bfloat16)
    exact = x.double() @ w12.draft_view(pl).double().T
    got = wk.draft_linear(x, op).double()
    ref = torch.nn.functional.linear(x, w12.draft_view(pl)).double()
    scale = exact.abs().max()
    # FP32 accumulation, one BF16 rounding: no further from the exact sum than the library
    assert (got - exact).abs().max() <= max(2 * (ref - exact).abs().max(), 1e-2 * scale)


@gpu
def test_draft_linear_escape_values_count():
    """An outlier escape dominates its output: dropping it would be visible."""
    w = torch.zeros(64, 128, dtype=torch.bfloat16)
    w[:, :] = 0.01
    w[3, 7] = 300.0                               # far above row 3's window
    pl = w12.encode(w)
    pl = dataclasses.replace(pl, ae=pl.ae.cuda(), base=pl.base.cuda(), esc_idx=pl.esc_idx.cuda(),
                             esc_val=pl.esc_val.cuda(), b=None)
    x = torch.zeros(16, 128, dtype=torch.bfloat16, device="cuda")
    x[:, 7] = 1
    y = wk.draft_linear(x, wk.prepare(pl))
    assert float(y[0, 3]) == pytest.approx(float(w12.draft_view(pl)[3, 7]), rel=1e-2)


@gpu
@pytest.mark.parametrize("m", [1, 16, 40, 300])
def test_awq_linear_matches_dequantized(m):
    from afterimage.speclab.compact import PackedLinear

    out_f, in_f, group = 384, 512, 128
    g = torch.Generator().manual_seed(m)
    lin = PackedLinear(in_f, out_f, "awq")
    lin.register_buffer("q", torch.randint(0, 256, (out_f, in_f // 2), generator=g,
                                           dtype=torch.uint8).cuda())
    lin.register_buffer("int4_zero", torch.randint(0, 16, (out_f, in_f // group), generator=g,
                                                   dtype=torch.uint8).cuda())
    lin.register_buffer("int4_scale", (torch.rand(out_f, in_f // group, generator=g) * 0.01)
                        .to(torch.float16).cuda())
    lin.int4_group, lin.loaded = group, True
    assert wk.awq_fusable(lin)
    x = torch.randn(m, in_f, device="cuda").to(torch.bfloat16)
    wref = lin.weight_bf16()
    exact = x.double() @ wref.double().T
    got = wk.awq_linear(x, lin).double()
    ref = torch.nn.functional.linear(x, wref).double()
    assert (got - exact).abs().max() <= max(2 * (ref - exact).abs().max(),
                                            1e-2 * exact.abs().max())


@gpu
@pytest.mark.parametrize("shape", [(3, 4096), (2, 7, 8, 128), (1, 1, 1024)])
def test_rms_norm_matches_qwen3(shape):
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    del transformers
    norm = Qwen3RMSNorm(shape[-1], eps=1e-6).cuda().to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(shape[-1]) + 0.5)
    x = (torch.randn(*shape) * 3).to(torch.bfloat16).cuda()
    ref = norm(x).float()
    got = wk.rms_norm(x, norm.weight, norm.variance_epsilon).float()
    assert got.shape == ref.shape
    # one BF16 ulp at most (FP32 reduction order may move a rounding boundary)
    assert ((got - ref).abs() <= ref.abs() * 2 ** -7 + 1e-6).all()


@gpu
def test_install_fused_norms_only_while_active():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    model = torch.nn.Sequential(Qwen3RMSNorm(256)).cuda().to(torch.bfloat16)
    state = {"on": False}
    assert wk.install_fused_norms(model, lambda: state["on"]) == 1
    x = torch.randn(4, 256, device="cuda").to(torch.bfloat16)
    off = model(x)
    state["on"] = True
    on = model(x)
    assert torch.allclose(off.float(), on.float(), rtol=2 ** -7, atol=1e-6)
    assert wk.install_fused_norms(model, lambda: True) == 0   # idempotent


@gpu
@pytest.mark.parametrize("rows,cols", [(256, 256), (300, 1027), (5000, 64)])
def test_decode_exact_matches_the_reference_bit_for_bit(rows, cols, monkeypatch):
    """Every BF16 bit pattern (and random weights) decode to the same bits as the
    reference reconstruction, with the B plane on the host or on the GPU."""
    monkeypatch.setattr(wk, "DECODE_BLOCK_BYTES", 4096)       # several row blocks
    allbits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    n = rows * cols
    w = allbits.repeat(-(-n // allbits.numel()))[torch.randperm(n)].view(torch.bfloat16)
    pl = w12.encode(w.view(rows, cols))
    want = w12._reconstruct_reference(pl, pl.b)
    gpu_pl = dataclasses.replace(pl, ae=pl.ae.cuda(), base=pl.base.cuda(),
                                 esc_idx=pl.esc_idx.cuda(), esc_val=pl.esc_val.cuda())
    for b in (pl.b, pl.b.cuda()):
        got = wk.decode_exact(gpu_pl, b).cpu()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert torch.equal(w12.decode(dataclasses.replace(gpu_pl, b=pl.b)).cpu().view(torch.int16),
                       w.view(rows, cols).view(torch.int16))
