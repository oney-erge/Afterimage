"""Bit-split residency (M27): the high/low split of BF16 weights is exact."""
from __future__ import annotations

import pytest
import torch

from afterimage.speclab.hibits import (apply_high_view_, display_name, exponent_bits, join,
                                       parse_spec, plane_fractions, split)


def every_bf16() -> torch.Tensor:
    """All 65536 BF16 bit patterns: every finite value, zeros, subnormals, inf, NaN."""
    p = torch.arange(65536, dtype=torch.int32)
    p = torch.where(p >= 0x8000, p - 0x10000, p).to(torch.int16)
    return p.view(torch.bfloat16)


@pytest.mark.parametrize("mode", ["round", "trunc"])
@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 5, 6])
def test_split_then_join_restores_every_bit_pattern(m, mode):
    x = every_bf16()
    high, low = split(x, m, mode)
    back = join(high, low, m, mode)
    assert torch.equal(back.view(torch.int16), x.view(torch.int16))
    assert int(low.max()) < (1 << (7 - m))          # the low part fits in 7 - m bits


@pytest.mark.parametrize("m", [1, 3, 5])
def test_high_part_keeps_m_mantissa_bits_and_rounds_to_nearest(m):
    x = torch.randn(4096, dtype=torch.float32).to(torch.bfloat16)
    high, _ = split(x, m, "round")
    bits = high.view(torch.int16).to(torch.int32) & ((1 << (7 - m)) - 1)
    assert int(bits.abs().sum()) == 0              # low mantissa bits are zero
    err = (high.float() - x.float()).abs() / x.float().abs().clamp_min(1e-30)
    assert float(err.max()) <= 2.0 ** -(m + 1) + 1e-6
    trunc, _ = split(x, m, "trunc")
    assert float((trunc.float() - x.float()).abs().mean()) \
        >= float((high.float() - x.float()).abs().mean())


def test_apply_high_view_touches_only_matrices():
    lin = torch.nn.Linear(16, 8).to(torch.bfloat16)
    norm = torch.nn.LayerNorm(8).to(torch.bfloat16)
    model = torch.nn.Sequential(lin, norm)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(8))
    w0, b0, n0 = lin.weight.clone(), lin.bias.clone(), norm.weight.clone()
    info = apply_high_view_(model, 2)
    assert info["tensors"] == 1 and info["params"] == 16 * 8
    assert not torch.equal(lin.weight, w0)
    assert torch.equal(lin.bias, b0) and torch.equal(norm.weight, n0)
    assert torch.equal(lin.weight, split(w0, 2)[0])


def test_spec_parsing_and_names():
    assert parse_spec("hibits:Qwen/Qwen3-8B,m=3") == ("Qwen/Qwen3-8B", 3, "round")
    assert parse_spec("hibits:Qwen/Qwen3-8B,m=2,mode=trunc") == ("Qwen/Qwen3-8B", 2, "trunc")
    assert display_name("hibits:Qwen/Qwen3-8B,m=3") == "Qwen/Qwen3-8B-hi3"


def test_plane_sizes_from_a_store_manifest():
    # 1000 x 1000 weights at 10.6 bits each: 2.6 coded exponent bits
    manifest = {"tensors": {"model.layers.0.mlp.up_proj.weight":
                            {"shape": [1000, 1000], "comp_bytes": 1000 * 1000 * 10.6 / 8},
                            "model.norm.weight": {"shape": [1000], "comp_bytes": 2000}}}
    e = exponent_bits(manifest)
    assert e == pytest.approx(2.6)
    hi, lo = plane_fractions(3, e)
    assert hi == pytest.approx(6.6 / 10.6) and lo == pytest.approx(4 / 10.6)
    assert hi + lo == pytest.approx(1.0)


def test_campaign_loads_a_high_bits_drafter_of_a_tiny_model():
    from afterimage.speclab.campaign import load_lm, model_gb
    base = load_lm("tiny:seed=0", topk=8)
    hi = load_lm("hibits:tiny:seed=0,m=2", topk=8)
    assert hi.name == "tiny-hi2" and hi.hibits["mantissa_bits"] == 2
    assert model_gb("hibits:tiny:seed=0,m=2") == 0.0
    w0 = dict(base.model.named_parameters())["model.layers.0.mlp.up_proj.weight"]
    w1 = dict(hi.model.named_parameters())["model.layers.0.mlp.up_proj.weight"]
    assert not torch.equal(w0, w1)
    assert torch.allclose(w0, w1, rtol=0.2, atol=1e-6)


def test_chunked_conversion_equals_whole_tensor_conversion():
    """Regression (2026-12-06): the whole-tensor version needed ~20 GB of temporaries for
    the 8B's embedding; chunks must give bit-identical weights."""
    torch.manual_seed(0)
    w = torch.randn(37, 129).to(torch.bfloat16)           # odd sizes: a ragged last chunk
    small = torch.nn.Linear(129, 37, bias=True).to(torch.bfloat16)
    with torch.no_grad():
        small.weight.copy_(w)
    ref = split(w, 3)[0]
    for chunk in (1, 7, 200, 10 ** 6):
        lin = torch.nn.Linear(129, 37, bias=True).to(torch.bfloat16)
        with torch.no_grad():
            lin.weight.copy_(w)
        apply_high_view_(lin, 3, chunk=chunk)
        assert torch.equal(lin.weight.view(torch.int16), ref.view(torch.int16)), chunk
