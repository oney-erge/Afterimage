"""Nested drafters of lower-precision targets (speclab/compact.py): FP8 E4M3 and 4-bit AWQ
codes with their low bits dropped or set to the midpoint, read by fused kernels that agree
with the dequantize-then-matmul reference."""
import pytest
import torch

from afterimage.speclab import compact
from afterimage.speclab.compact import PackedLinear, _mid16, _nest_fp8, nesting

wk = pytest.importorskip("afterimage.runtime.w12_kernels")
gpu = pytest.mark.skipif(not wk.fast_draft_available("cuda"), reason="needs Triton and CUDA")


def test_nesting_masks():
    assert nesting("compact:Q/X,kind=fp8") is None
    assert nesting("compact:Q/X,kind=fp8,m=1") == {"keep": 0xFC, "mid": 0}
    assert nesting("compact:Q/X,kind=fp8,m=1,mid=1") == {"keep": 0xFC, "mid": 0x02}
    assert nesting("compact:Q/X,kind=fp8,m=0,mid=1") == {"keep": 0xF8, "mid": 0x04}
    assert nesting("compact:Q/X-AWQ,kind=awq,bits=3,mid=1") == {"keep": 0xE, "mid": 0, "off": 0.5}
    assert nesting("compact:Q/X-AWQ,kind=awq,bits=2,mid=1") == {"keep": 0xC, "mid": 0, "off": 1.5}
    assert nesting("compact:Q/X-AWQ,kind=awq,bits=2") == {"keep": 0xC, "mid": 0, "off": 0.0}
    assert nesting("compact:Q/X,kind=split,m=3,mid=1") == {"mid16": 0x8}
    assert compact.display_name("compact:Qwen/Qwen3-8B,kind=fp8,m=1,mid=1") == "Qwen/Qwen3-8B-fp8m1mid"
    assert compact.display_name("compact:Qwen/Qwen3-8B-AWQ,kind=awq,bits=3,mid=1") == "Qwen/Qwen3-8B-awq3mid"
    assert compact.nominal_bits("compact:Q/X,kind=fp8,m=1") == pytest.approx(6.0, abs=0.01)
    with pytest.raises(ValueError):
        compact.parse_spec("compact:Q/X,kind=fp8,m=4")


@pytest.mark.parametrize("bits", [3, 2])
def test_nested_awq_midpoint_is_unbiased(bits):
    """An AWQ code is unsigned: setting a dropped bit would move every weight of a group
    up by half a dropped step (a shared offset, not noise); the added midpoint does not."""
    out_f, in_f, group = 4, 256, 128
    lin = PackedLinear(in_f, out_f, "awq")
    codes = torch.arange(16, dtype=torch.uint8).repeat(out_f * in_f // 16).view(out_f, in_f)
    lin.register_buffer("q", codes[:, 0::2] | (codes[:, 1::2] << 4))
    lin.register_buffer("int4_zero", torch.full((out_f, in_f // group), 8, dtype=torch.uint8))
    lin.register_buffer("int4_scale", torch.ones(out_f, in_f // group, dtype=torch.float16))
    lin.int4_group, lin.loaded = group, True
    full = lin.weight_bf16().float()
    lin.nest = nesting("compact:Q/X-AWQ,kind=awq,bits=%d,mid=1" % bits)
    err = lin.weight_bf16().float() - full
    assert err.mean().abs().item() == 0.0
    assert err.abs().max().item() <= ((1 << (4 - bits)) - 1) / 2


def test_nested_fp8_codes_never_nan_and_keep_the_top_bits():
    codes = torch.arange(256, dtype=torch.uint8)
    finite = codes[(codes & 0x7F) != 0x7F]                     # E4M3FN codes in use
    for m in range(3):
        for mid in (0, 1):
            nest = nesting("compact:Q/X,kind=fp8,m=%d%s" % (m, ",mid=1" if mid else ""))
            out = _nest_fp8(finite, nest)
            assert not ((out & 0x7F) == 0x7F).any()
            assert torch.equal(out & 0xF8, finite & 0xF8)        # sign and exponent kept
            v, ref = out.view(torch.float8_e4m3fn).float(), finite.view(torch.float8_e4m3fn).float()
            normal = (finite & 0x78) != 0           # subnormals may round to zero at m = 0
            assert torch.isfinite(v).all()
            assert ((v - ref).abs() <= ref.abs() * 0.5)[normal].all()


def test_split_midpoint_sets_the_highest_dropped_bit():
    w = torch.tensor([1.0, -0.375, 0.0], dtype=torch.bfloat16)
    out = _mid16(w.clone(), {"mid16": 0x8}).view(torch.int16)
    assert torch.equal(out, w.view(torch.int16) | 0x8)


def _fp8_layer(out_f=256, in_f=384, nest=None):
    lin = PackedLinear(in_f, out_f, "fp8")
    lin.pack((torch.randn(out_f, in_f) * 0.02).to(torch.bfloat16), "cuda")
    if nest:
        lin.nest = nest
    return lin


@gpu
@pytest.mark.parametrize("spec", ["compact:Q/X,kind=fp8", "compact:Q/X,kind=fp8,m=1,mid=1",
                                  "compact:Q/X,kind=fp8,m=0,mid=1"])
@pytest.mark.parametrize("m", [1, 17, 64, 200])
def test_fused_block_fp8_matches_the_dequantized_reference(spec, m):
    torch.manual_seed(m)
    lin = _fp8_layer(nest=nesting(spec))
    x = torch.randn(m, lin.in_features, device="cuda").to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, lin.weight_bf16()).float()
    got = wk.fp8_block_linear(x, lin).float()
    assert (got - ref).abs().max() <= 2e-2 * ref.abs().max() + 1e-3


@gpu
@pytest.mark.parametrize("bits", [4, 3, 2])
def test_fused_nested_awq_matches_the_dequantized_reference(bits):
    torch.manual_seed(bits)
    out_f, in_f, group = 256, 512, 128
    lin = PackedLinear(in_f, out_f, "awq")
    lin.register_buffer("q", torch.randint(0, 256, (out_f, in_f // 2), dtype=torch.uint8).cuda())
    lin.register_buffer("int4_zero", torch.randint(0, 16, (out_f, in_f // group), dtype=torch.uint8).cuda())
    lin.register_buffer("int4_scale", (torch.rand(out_f, in_f // group) * 0.01).half().cuda())
    lin.int4_group, lin.loaded = group, True
    nest = nesting("compact:Q/X-AWQ,kind=awq,bits=%d,mid=1" % bits)
    if nest:
        lin.nest = nest
    x = torch.randn(33, in_f, device="cuda").to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, lin.weight_bf16()).float()
    got = wk.awq_linear(x, lin).float()
    assert (got - ref).abs().max() <= 2e-2 * ref.abs().max() + 1e-3
