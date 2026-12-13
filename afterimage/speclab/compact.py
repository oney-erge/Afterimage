"""Compact drafters built from a large target's own checkpoint (the decisive test).

The decisive comparison (PLAN.md, 2026-12-07) needs, on the real target rather than a
proxy, every way of drafting with the target's own weights at low precision:

- ``split``: bit-split residency (M27): the target's own high bits, the W12 A+E byte per
  weight (sign, 4-bit windowed exponent, top 3 mantissa bits) with ``m <= 3`` of the
  mantissa bits kept, i.e. exactly ``hibits.split(w, m, "trunc")[0]``. Shares its bytes
  with the target's lossless store.
- separate low-precision copies, as published self-speculation keeps them (SpecPilot,
  SPEQ, QuantSpec):
  ``fp8``  E4M3, one scale per 128x128 block (the scheme of Qwen3-*-FP8 / DeepSeek-V3);
  ``int4`` asymmetric round-to-nearest, group 128, fp16 scale and 4-bit zero;
  ``nf4``  QLoRA NormalFloat-4, blocks of 64, absmax scale (bitsandbytes semantics);
  ``awq``  the official AWQ checkpoint (e.g. Qwen/Qwen3-14B-AWQ), dequantized.

Weights stay packed on the GPU and each linear layer dequantizes to BF16 just before its
matmul, so a 14B drafter fits next to nothing else. What these drafters are measured for
is agreement with the target (tokens per pass); their draft-step time is modelled from
bytes (analysis), because on-the-fly dequantization is not the kernel a deployment runs.

Spec: ``compact:Qwen/Qwen3-14B,kind=split,m=3`` / ``kind=int4`` /
``compact:Qwen/Qwen3-14B-AWQ,kind=awq``.

Nested drafters (the precision study): a lower-precision target's own high bits, the way
``split`` is for BF16. ``kind=fp8,m=M`` keeps sign, exponent and the top M of the three
E4M3 mantissa bits of the FP8 target ``kind=fp8``; ``kind=awq,bits=B`` keeps the top B of
each 4-bit AWQ code. ``mid=1`` sets the dropped bits to their midpoint instead of zero
(for ``split`` too). An AWQ code is an unsigned offset from its group's zero point, so a
nested AWQ drafter adds the exact midpoint of the dropped codes (0.5 for B=3, 1.5 for B=2):
setting a dropped bit instead would shift every weight of a group the same way.
"""
from __future__ import annotations

import json
import pathlib

import os
import torch
import torch.nn.functional as F

from afterimage.runtime.w12 import RECONSTRUCTION_BLOCK_ELEMS, SCALE_SHIFT, encode

KINDS = ("split", "fp8", "int4", "nf4", "awq", "subspec")
# QLoRA NormalFloat-4 code values (Dettmers et al. 2023; bitsandbytes ``nf4``)
NF4 = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
       -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)
AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
FP8_BLOCK, INT4_GROUP, NF4_BLOCK = 128, 128, 64
# nominal bits per weight of each deployment format, for the memory accounting
NOMINAL_BITS = {"fp8": 8.0 + 32.0 / (FP8_BLOCK * FP8_BLOCK),
                "int4": 4.0 + (16.0 + 4.0) / INT4_GROUP,     # fp16 scale + 4-bit zero
                "nf4": 4.0 + 0.127,                           # double-quantized absmax
                "awq": 4.0 + (16.0 + 4.0) / 128}


def parse_spec(spec: str) -> tuple[str, str, int]:
    """``compact:REPO,kind=K[,m=M]`` -> (repo, kind, m)."""
    if not spec.startswith("compact:"):
        raise ValueError("not a compact spec: %r" % spec)
    parts = spec[len("compact:"):].split(",")
    kv = dict(x.split("=", 1) for x in parts[1:])
    kind = kv.get("kind", "split")
    if kind not in KINDS:
        raise ValueError("unknown compact kind %r (one of %s)" % (kind, ", ".join(KINDS)))
    m = int(kv.get("m", 3))
    if kind == "split" and not 0 <= m <= 7:
        raise ValueError("split keeps 0..7 mantissa bits")
    if kind == "fp8" and not 0 <= m <= 3:
        raise ValueError("fp8 keeps 0..3 mantissa bits")
    if kind in ("awq", "int4") and not 1 <= int(kv.get("bits", 4)) <= 4:
        raise ValueError("a nested 4-bit drafter keeps 1..4 bits of each code")
    return parts[0], kind, m


def nesting(spec: str) -> dict | None:
    """How a nested drafter reads its target's codes: {"keep": AND mask, "mid": OR bits}
    on the E4M3 byte (fp8), {"keep": AND mask, "mid": 0, "off": added code value} on the
    4-bit code (awq/int4), {"mid16": OR bits} on the BF16 pattern (split with mid=1).
    None for the full-precision format."""
    _, kind, m = parse_spec(spec)
    opts = spec_options(spec)
    mid = opts.get("mid") == "1"
    if kind == "fp8" and m < 3:
        return {"keep": 0xF8 | (((1 << m) - 1) << (3 - m)), "mid": (1 << (2 - m)) if mid else 0}
    if kind in ("awq", "int4") and int(opts.get("bits", 4)) < 4:
        b = int(opts["bits"])
        # sign-magnitude codes (fp8, split) take the midpoint bit symmetrically; an AWQ code
        # is unsigned, so its midpoint is added as a value, which leaves the weights unbiased
        return {"keep": (0xF << (4 - b)) & 0xF, "mid": 0,
                "off": ((1 << (4 - b)) - 1) / 2 if mid else 0.0}
    if kind == "split" and mid and m < 7:
        return {"mid16": 1 << (6 - m)}
    return None


def spec_options(spec: str) -> dict:
    """Extra options: ``budget_gb=V`` (N1, rate-distortion residency for a V GB GPU),
    ``act=0`` (weight-only error instead of activation-weighted)."""
    return dict(x.split("=", 1) for x in spec[len("compact:"):].split(",")[1:])


def display_name(spec: str) -> str:
    repo, kind, m = parse_spec(spec)
    base = repo[:-4] if repo.endswith("-AWQ") else repo
    opts = spec_options(spec)
    if kind == "split" and "budget_gb" in opts:
        return "%s-rd%g%s" % (base, float(opts["budget_gb"]), "w" if opts.get("act") == "0" else "")
    if kind == "subspec":
        return "%s-subspec%d" % (base, int(opts["exact_layers"]))
    mid = "mid" if opts.get("mid") == "1" else ""
    if kind == "split":
        return "%s-hi%d%s" % (base, m, mid or "t")
    if kind == "fp8" and m < 3:
        return "%s-fp8m%d%s" % (base, m, mid)
    if kind in ("awq", "int4") and int(opts.get("bits", 4)) < 4:
        return "%s-%s%d%s" % (base, kind, int(opts["bits"]), mid)
    return "%s-%scopy" % (base, kind)


def nominal_bits(spec: str) -> float:
    """Bits per weight of the quantized matrices in the deployment format (split: sign +
    4-bit windowed exponent + m mantissa bits; the per-row window base is extra)."""
    _, kind, m = parse_spec(spec)
    if kind == "subspec":     # mixed: exact BF16 layers and 4-bit substitutes
        k = int(spec_options(spec)["exact_layers"]) / 40.0
        return 16.0 * k + NOMINAL_BITS["awq"] * (1 - k)
    if kind == "split":
        return 5.0 + m
    if kind == "fp8" and m < 3:
        return NOMINAL_BITS["fp8"] - (3 - m)
    bits = int(spec_options(spec).get("bits", 4))
    if kind in ("awq", "int4") and bits < 4:
        return NOMINAL_BITS[kind] - (4 - bits)
    return NOMINAL_BITS[kind]


# N1 (rate-distortion residency): what is left of the GPU after the W12 workspace and the
# exact tensors holds drafter bits; every bit there is a bit the pass does not stream, so
# fill it, and give each extra mantissa bit to the layer where it cuts the drafter's
# activation-weighted output error the most (a codec's bit-allocation loop).
W12_WORKSPACE_GB = 2.23   # the engine's W12 workspace for Qwen3-14B (decisive.w12_workspace)


# ------------------------------------------------------------------ packing


def _row_blocks(rows: int, cols: int):
    step = max(1, RECONSTRUCTION_BLOCK_ELEMS * 16 // max(cols, 1))
    for a in range(0, rows, step):
        yield a, min(rows, a + step)


def _mid16(w: torch.Tensor, nest: dict | None) -> torch.Tensor:
    """Set a BF16 view's dropped mantissa bits to their midpoint (split drafters, mid=1)."""
    if nest and nest.get("mid16"):
        bits = w.view(torch.int16)
        finite = (bits & 0x7F80) != 0x7F80
        w = torch.where(finite, bits | nest["mid16"], bits).view(torch.bfloat16)
    return w


def _nest_fp8(q: torch.Tensor, nest: dict | None) -> torch.Tensor:
    """An E4M3 byte with the dropped mantissa bits cleared or set to their midpoint; never
    the E4M3FN NaN pattern (S.1111.111): that would round to the largest finite value."""
    if not nest or "keep" not in nest:
        return q
    out = (q & nest["keep"]) | nest["mid"]
    nan = (out & 0x7F) == 0x7F
    return torch.where(nan, out & 0xFE, out)


class PackedLinear(torch.nn.Module):
    """A linear layer whose weight is stored packed and dequantized per call."""

    def __init__(self, in_features: int, out_features: int, kind: str, m: int = 3):
        super().__init__()
        self.in_features, self.out_features, self.kind, self.m = in_features, out_features, kind, m
        self.bias = None
        self.loaded = False

    # -- construction --------------------------------------------------------------
    def pack(self, w: torch.Tensor, device) -> None:
        """Quantize a BF16 [out, in] weight (on any device) into this layer's format. An
        AWQ checkpoint's unquantized layers (its output head) are kept exact."""
        if tuple(w.shape) != (self.out_features, self.in_features):
            raise ValueError("weight shape %s, layer %s" % (tuple(w.shape),
                                                           (self.out_features, self.in_features)))
        if self.kind == "awq":
            self.register_buffer("dense", w.to(device, torch.bfloat16).contiguous())
        elif self.kind == "split":
            self._pack_split(w.to(torch.bfloat16), device,
                             keep_low=getattr(self, "keep_low_on_load", False))
        else:
            getattr(self, "_pack_" + self.kind)(w.to(torch.bfloat16), device)
        self.loaded = True

    def _pack_split(self, w, device, keep_low: bool = False):
        ae, base, esc_idx, esc_val, low = [], [], [], [], []
        cpu = w.to("cpu")
        for a, b in _row_blocks(*cpu.shape):
            pl = encode(cpu[a:b].contiguous())
            ae.append(pl.ae)
            base.append(pl.base)
            esc_idx.append(pl.esc_idx + a * cpu.shape[1])
            esc_val.append(pl.esc_val)
            low.append(pl.b)
        self.register_buffer("ae", torch.cat(ae).to(device))
        base = torch.cat(base)
        self.register_buffer("base", base.to(device))
        self.register_buffer("scale", torch.exp2(base.to(torch.float32) - SCALE_SHIFT)
                             .to(torch.bfloat16).unsqueeze(1).to(device))
        self.register_buffer("esc_idx", torch.cat(esc_idx).to(device))
        self.register_buffer("esc_exact", torch.cat(esc_val).to(device))
        if keep_low or self.m > 3:
            self.register_buffer("low", torch.cat(low).to(device))
        self.set_m(self.m)

    def set_m(self, m: int) -> None:
        """Keep m mantissa bits (0..7) in the draft view; m > 3 needs the low plane."""
        if m > 3 and not hasattr(self, "low"):
            raise ValueError("m > 3 needs the low mantissa plane")
        self.m = m
        self.keep = 0xF8 | (((1 << min(m, 3)) - 1) << (3 - min(m, 3)))  # sign, offset, top bits
        self.keep_low = (0xF0 >> max(0, m - 3)) & 0xF if m > 3 else 0     # top m-3 low bits
        val = self.esc_exact.to(torch.int32) & 0xFFFF
        finite = (val & 0x7F80) != 0x7F80
        val = torch.where(finite, val & ~((1 << (7 - m)) - 1), val)
        val = torch.where(val >= 0x8000, val - 0x10000, val).to(torch.int16)
        self.esc_val = val.view(torch.bfloat16)
        # every row's scale is a power of two <= 1 for LLM weights: then the row scale can
        # be applied to the matmul's output instead of the weight, bit for bit the same
        # (scaling by 2^k commutes with rounding), saving a full pass over the weights
        self.out_scale = bool((self.scale <= 1).all())
        if self.out_scale and self.esc_idx.numel():
            rows = (self.esc_idx // self.in_features)
            self.esc_val_unscaled = (self.esc_val.float()
                                     / self.scale[rows, 0].float()).to(torch.bfloat16)
        self.__dict__.pop("_cached", None)

    def drop_low(self) -> None:
        """Free the low plane once no more than 3 mantissa bits are drafted."""
        if self.m <= 3 and hasattr(self, "low"):
            del self._buffers["low"]

    def _pack_fp8(self, w, device):
        out, inn = w.shape
        B = FP8_BLOCK
        ob, ib = -(-out // B), -(-inn // B)
        q = torch.empty(out, inn, dtype=torch.uint8, device=device)
        scale = torch.empty(ob, ib, dtype=torch.float32, device=device)
        for a in range(0, out, B * 64):
            blk = w[a:a + B * 64].to(device, torch.float32)
            r = blk.shape[0]
            pad = torch.zeros(-(-r // B) * B, ib * B, device=device)
            pad[:r, :inn] = blk
            v = pad.view(-1, B, ib, B)
            s = (v.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)        # [rb, ib]
            qv = (v / s[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            q[a:a + r] = qv.view(-1, ib * B)[:r, :inn].view(torch.uint8)
            scale[a // B:a // B + s.shape[0]] = s
        self.register_buffer("q", q)
        self.register_buffer("fp8_scale", scale)

    def _pack_int4(self, w, device):
        out, inn = w.shape
        G = INT4_GROUP
        if inn % G:
            raise ValueError("int4 group %d does not divide %d" % (G, inn))
        q = torch.empty(out, inn // 2, dtype=torch.uint8, device=device)
        scale = torch.empty(out, inn // G, dtype=torch.float16, device=device)
        zero = torch.empty(out, inn // G, dtype=torch.uint8, device=device)
        for a, b in _row_blocks(out, inn):
            v = w[a:b].to(device, torch.float32).view(b - a, inn // G, G)
            mn, mx = v.amin(-1), v.amax(-1)
            s = ((mx - mn) / 15.0).clamp_min(1e-8).to(torch.float16)
            z = torch.round(-mn / s.float()).clamp(0, 15)
            qq = (torch.round(v / s.float()[..., None]) + z[..., None]).clamp(0, 15).to(torch.uint8)
            qq = qq.view(b - a, inn)
            q[a:b] = qq[:, 0::2] | (qq[:, 1::2] << 4)
            scale[a:b], zero[a:b] = s, z.to(torch.uint8)
        self.register_buffer("q", q)
        self.register_buffer("int4_scale", scale)
        self.register_buffer("int4_zero", zero)

    def _pack_nf4(self, w, device):
        out, inn = w.shape
        Bk = NF4_BLOCK
        if inn % Bk:
            raise ValueError("nf4 block %d does not divide %d" % (Bk, inn))
        code = torch.tensor(NF4, device=device)
        mid = (code[1:] + code[:-1]) / 2
        q = torch.empty(out, inn // 2, dtype=torch.uint8, device=device)
        absmax = torch.empty(out, inn // Bk, dtype=torch.float32, device=device)
        for a, b in _row_blocks(out, inn):
            v = w[a:b].to(device, torch.float32).view(b - a, inn // Bk, Bk)
            s = v.abs().amax(-1).clamp_min(1e-12)
            idx = torch.bucketize((v / s[..., None]).contiguous(), mid).to(torch.uint8).view(b - a, inn)
            q[a:b] = idx[:, 0::2] | (idx[:, 1::2] << 4)
            absmax[a:b] = s
        self.register_buffer("q", q)
        self.register_buffer("nf4_absmax", absmax)
        self.register_buffer("nf4_code", code.to(torch.bfloat16))

    def pack_awq(self, qweight, qzeros, scales, group: int, device) -> None:
        """Unpack AWQ's GEMM layout once, into the int4 layout this layer dequantizes
        fast (the same (q - zero) * scale in fp16, so bit-identical weights)."""
        iw, iz = awq_unpack(qweight.to(device), qzeros.to(device))       # [in, out], [g, out]
        q = iw.t().contiguous().to(torch.uint8)
        self.register_buffer("q", q[:, 0::2] | (q[:, 1::2] << 4))
        self.register_buffer("int4_zero", iz.t().contiguous().to(torch.uint8))
        self.register_buffer("int4_scale", scales.to(device).t().contiguous())
        self.int4_group = group
        self.loaded = True

    # -- use ------------------------------------------------------------------------
    CHUNK_ROWS = 16384          # a multiple of the fp8 block and of AWQ's 8-column packing

    def weight_bf16(self, a: int = 0, b: int | None = None) -> torch.Tensor:
        """Dequantized BF16 rows a..b of the [out, in] weight."""
        b = self.out_features if b is None else b
        if hasattr(self, "dense"):
            return self.dense[a:b]
        if self.kind == "split":
            if self.m > 3:   # exact BF16 bits with the low plane's top m-3 bits
                from afterimage.runtime.w12 import _high_bits, _unpack_b
                bits = _high_bits(self.ae[a:b], self.base[a:b])
                bits |= _unpack_b(self.low[a:b], self.in_features) & self.keep_low
                w = bits.to(torch.int16).view(torch.bfloat16)
            else:
                ae = self.ae[a:b] if self.m == 3 else (self.ae[a:b] & self.keep)
                w = ae.view(torch.float8_e4m3fn).to(torch.bfloat16) * self.scale[a:b]
            if self.esc_idx.numel():
                lo, hi = self._esc_bounds(a, b)
                if hi > lo:
                    w.view(-1).index_copy_(0, self.esc_idx[lo:hi] - a * self.in_features,
                                           self.esc_val[lo:hi])
            return _mid16(w, getattr(self, "nest", None))
        if self.kind == "fp8":
            B, inn, r = FP8_BLOCK, self.in_features, b - a
            q = _nest_fp8(self.q[a:b], getattr(self, "nest", None))
            q = q.view(torch.float8_e4m3fn).to(torch.float32)
            sc = self.fp8_scale[a // B:-(-b // B)]
            if r % B == 0 and inn % B == 0 and a % B == 0:     # broadcast, no full-size copy
                return (q.view(r // B, B, inn // B, B) * sc[:, None, :, None]).view(r, inn)                     .to(torch.bfloat16)
            s_full = sc.repeat_interleave(B, 0)[:r].repeat_interleave(B, 1)[:, :inn]
            return (q * s_full).to(torch.bfloat16)
        if self.kind in ("int4", "awq"):
            G, r = getattr(self, "int4_group", INT4_GROUP), b - a
            q = torch.stack([self.q[a:b] & 0xF, self.q[a:b] >> 4], dim=2).view(r, -1, G)
            nest = getattr(self, "nest", None)
            z = self.int4_zero[a:b].to(torch.float16)[..., None]
            if nest:
                q = (q & nest["keep"]) | nest["mid"]
                z = z - nest.get("off", 0.0)     # (code + off) - zero, exact in fp16
            return ((q.to(torch.float16) - z) * self.int4_scale[a:b][..., None])                 .view(r, -1).to(torch.bfloat16)
        if self.kind == "nf4":
            r = b - a
            idx = torch.stack([self.q[a:b] & 0xF, self.q[a:b] >> 4], dim=2).view(r, -1, NF4_BLOCK)
            vals = self.nf4_code.float()[idx.long()]
            return (vals * self.nf4_absmax[a:b][..., None]).view(r, -1).to(torch.bfloat16)
        raise ValueError(self.kind)

    def _esc_bounds(self, a: int, b: int) -> tuple[int, int]:
        """Escapes inside rows a..b: computed once per row range (a GPU sync), then cached,
        so a draft step does not stall the GPU once per layer."""
        cache = self.__dict__.setdefault("_esc_cache", {})
        if (a, b) not in cache:
            if a == 0 and b == self.out_features:
                cache[(a, b)] = (0, int(self.esc_idx.numel()))
            else:
                cache[(a, b)] = tuple(torch.searchsorted(self.esc_idx, torch.tensor(
                    [a * self.in_features, b * self.in_features],
                    device=self.esc_idx.device)).tolist())
        return cache[(a, b)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "collect", False):     # N1 calibration: E[x_j^2] per input channel
            xf = x.reshape(-1, x.shape[-1]).float()
            self.act_sq = getattr(self, "act_sq", 0) + xf.pow(2).sum(0)
            self.act_n = getattr(self, "act_n", 0) + xf.shape[0]
        cached = self.__dict__.get("_cached")
        if self.kind == "awq" and cached is None and x.is_cuda:
            from afterimage.runtime.w12_kernels import awq_fusable, awq_linear, fast_draft_available
            if fast_draft_available(x.device) and awq_fusable(self):
                return awq_linear(x, self)   # the 4-bit matmul without a BF16 weight copy
        if (self.kind == "fp8" and cached is None and x.is_cuda and getattr(self, "nest", None)
                and not getattr(self, "collect", False)):
            # a nested FP8 drafter: masked E4M3 bytes read in the matmul (the full-precision
            # FP8 target keeps the reference dequantize-then-matmul arithmetic below)
            from afterimage.runtime.w12_kernels import fast_draft_available, fp8_block_linear
            if fast_draft_available(x.device):
                return fp8_block_linear(x, self)
        unscaled = self.kind == "split" and self.m <= 3 and getattr(self, "out_scale", False)
        weight = self.weight_unscaled if unscaled else self.weight_bf16
        if cached is not None:
            out = F.linear(x, cached)
        elif self.out_features <= self.CHUNK_ROWS:
            out = F.linear(x, weight())
        else:
            out = torch.cat([F.linear(x, weight(a, min(a + self.CHUNK_ROWS, self.out_features)))
                             for a in range(0, self.out_features, self.CHUNK_ROWS)], dim=-1)
        if unscaled:
            out = out * self.scale.view(-1)
        return out if self.bias is None else out + self.bias

    def weight_unscaled(self, a: int = 0, b: int | None = None) -> torch.Tensor:
        """Split rows a..b divided by their power-of-two row scale (output-side scaling)."""
        b = self.out_features if b is None else b
        ae = self.ae[a:b] if self.m == 3 else (self.ae[a:b] & self.keep)
        w = ae.view(torch.float8_e4m3fn).to(torch.bfloat16)
        if self.esc_idx.numel():
            lo, hi = self._esc_bounds(a, b)
            if hi > lo:
                w.view(-1).index_copy_(0, self.esc_idx[lo:hi] - a * self.in_features,
                                       self.esc_val_unscaled[lo:hi])
        return _mid16(w, getattr(self, "nest", None))

    def cache(self) -> int:
        """Keep this layer's dequantized weight (what forward would rebuild every call),
        built in CHUNK_ROWS row blocks as forward does, so the scratch stays one block
        (a whole 0.8 G-weight head at m > 3 needed 2.9 GiB of int32 scratch at once)."""
        unscaled = self.kind == "split" and self.m <= 3 and getattr(self, "out_scale", False)
        build = self.weight_unscaled if unscaled else self.weight_bf16
        if self.out_features <= self.CHUNK_ROWS:
            w = build().contiguous()
        else:
            device = next(self.buffers()).device
            w = torch.empty(self.out_features, self.in_features, dtype=torch.bfloat16,
                            device=device)
            for a in range(0, self.out_features, self.CHUNK_ROWS):
                b = min(a + self.CHUNK_ROWS, self.out_features)
                w[a:b] = build(a, b)
        self.__dict__["_cached"] = w
        return w.numel() * w.element_size()

    def packed_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers())


def cache_dequantized(model, cache_gb=None, log=print, headroom_gb: float = 7.0) -> int:
    """Speed only (identical results): keep dequantized weights of as many packed layers
    as spare GPU memory allows (``cache_gb``, default: free memory minus ``headroom_gb``
    for other programs and the bench's own transients)."""
    layers = [m for m in model.modules() if isinstance(m, PackedLinear)
              and not hasattr(m, "dense")]
    if not layers or next(model.parameters()).device.type != "cuda":
        return 0
    if cache_gb is None and os.environ.get("SPECLAB_CACHE_GB"):   # a run-wide override
        cache_gb = os.environ["SPECLAB_CACHE_GB"]
    if cache_gb is None:
        free, total = torch.cuda.mem_get_info()
        budget = max(0.0, free / 1e9 - headroom_gb)
        # a per-process cap (a total budget, or a machine guard) bounds the cache too
        frac = getattr(torch.cuda, "get_per_process_memory_fraction", lambda *_: 1.0)(0)
        if frac < 1.0:
            room = frac * total - torch.cuda.memory_reserved()
            budget = min(budget, max(0.0, room / 1e9 - min(headroom_gb, 4.0)))
    else:
        budget = float(cache_gb)
    used = 0
    for lin in sorted(layers, key=lambda m: -m.in_features * m.out_features):
        need = 2 * lin.in_features * lin.out_features
        if used + need > budget * 1e9:
            continue
        try:
            used += lin.cache()
        except torch.OutOfMemoryError:   # speed only: never let the cache fail a cell
            lin.__dict__.pop("_cached", None)
            torch.cuda.empty_cache()
            log("dequantized-weight cache: out of memory, stopping at %.2f GB" % (used / 1e9))
            break
    log("dequantized-weight cache: %.2f GB (%d of %d packed layers)"
        % (used / 1e9, sum("_cached" in m.__dict__ for m in layers), len(layers)))
    return used


def awq_unpack(qweight, qzeros, bits: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """AutoAWQ GEMM layout -> (q [in, out], zeros [groups, out]) as int32 in 0..15."""
    shifts = torch.arange(0, 32, bits, device=qweight.device, dtype=torch.int32)
    iw = torch.bitwise_right_shift(qweight[:, :, None], shifts[None, None, :]).view(qweight.shape[0], -1)
    iz = torch.bitwise_right_shift(qzeros[:, :, None], shifts[None, None, :]).view(qzeros.shape[0], -1)
    order = torch.arange(iw.shape[-1], device=qweight.device).view(-1, 32 // bits)
    order = order[:, list(AWQ_REVERSE_ORDER)].reshape(-1)
    return iw[:, order] & 0xF, iz[:, order] & 0xF


def awq_dequantize(qweight, qzeros, scales, group: int, bits: int = 4) -> torch.Tensor:
    """AutoAWQ GEMM layout -> [in, out] weights: (q - zero) * scale per group of inputs."""
    shifts = torch.arange(0, 32, bits, device=qweight.device, dtype=torch.int32)
    iw = torch.bitwise_right_shift(qweight[:, :, None], shifts[None, None, :]).view(qweight.shape[0], -1)
    iz = torch.bitwise_right_shift(qzeros[:, :, None], shifts[None, None, :]).view(qzeros.shape[0], -1)
    order = torch.arange(iw.shape[-1], device=qweight.device).view(-1, 32 // bits)
    order = order[:, list(AWQ_REVERSE_ORDER)].reshape(-1)
    iw, iz = iw[:, order] & 0xF, iz[:, order] & 0xF
    s = scales.repeat_interleave(group, dim=0)
    iz = iz.repeat_interleave(group, dim=0)
    return (iw - iz).to(scales.dtype) * s


# ------------------------------------------------------------------ model


def distortion(lin: PackedLinear, act_sq: torch.Tensor | None) -> list[float]:
    """D(m) for m = 0..7: the drafter's output error energy sum_j E[x_j^2] sum_i
    (W_ij - trunc_m(W_ij))^2 of one split layer (weight-only when ``act_sq`` is None)."""
    m0 = lin.m
    lin.set_m(7)
    d = [0.0] * 8
    for a in range(0, lin.out_features, lin.CHUNK_ROWS):
        b = min(a + lin.CHUNK_ROWS, lin.out_features)
        w = lin.weight_bf16(a, b)
        bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
        finite = (bits & 0x7F80) != 0x7F80
        wf = w.float()
        for m in range(8):
            t = torch.where(finite, bits & ~((1 << (7 - m)) - 1), bits)
            t = torch.where(t >= 0x8000, t - 0x10000, t).to(torch.int16).view(torch.bfloat16)
            e = (wf - t.float()).pow(2).sum(0)
            d[m] += float(e @ act_sq if act_sq is not None else e.sum())
    lin.set_m(m0)
    return d


def allocate(layers: dict[str, PackedLinear], budget_bits: float,
             dist: dict[str, list[float]]) -> dict[str, int]:
    """Greedy rate-distortion allocation: every layer starts at 0 mantissa bits; the next
    bit goes to the layer with the largest error cut per bit while the budget lasts."""
    import heapq
    m = dict.fromkeys(layers, 0)
    used = sum(lin.in_features * lin.out_features * 5 + 16 * lin.out_features
               for lin in layers.values())
    heap = []

    def push(name):
        k = m[name]
        if k < 7:
            n = layers[name].in_features * layers[name].out_features
            heapq.heappush(heap, (-(dist[name][k] - dist[name][k + 1]) / n, name))
    for name in layers:
        push(name)
    while heap:
        _, name = heapq.heappop(heap)
        n = layers[name].in_features * layers[name].out_features
        if used + n > budget_bits:
            continue
        used += n
        m[name] += 1
        push(name)
    return m


def rd_residency(model, layers: dict[str, PackedLinear], budget_gb: float, calib_ids,
                 act_aware: bool = True, exact_gb: float = 0.0,
                 workspace_gb: float = W12_WORKSPACE_GB, log=print) -> dict:
    """N1: fill (budget - workspace - exact tensors) with drafter bits chosen by
    activation-weighted rate-distortion; returns the allocation summary."""
    if act_aware:
        for lin in layers.values():
            lin.set_m(7)
            lin.collect = True
        with torch.no_grad():
            for ids in calib_ids:
                model(input_ids=torch.tensor([ids], device=next(model.parameters()).device),
                      use_cache=False)
        for lin in layers.values():
            lin.collect = False
    dist = {name: distortion(lin, (lin.act_sq / lin.act_n) if act_aware else None)
            for name, lin in layers.items()}
    budget_bits = (budget_gb - workspace_gb - exact_gb) * 8e9
    alloc = allocate(layers, budget_bits, dist)
    for name, lin in layers.items():
        lin.set_m(alloc[name])
        lin.drop_low()
        for attr in ("act_sq", "act_n"):
            if hasattr(lin, attr):
                delattr(lin, attr)
    n = {k: v.in_features * v.out_features for k, v in layers.items()}
    total = sum(n.values())
    mean_m = sum(alloc[k] * n[k] for k in n) / total
    hist = {b: round(sum(n[k] for k in n if alloc[k] == b) / total, 3) for b in range(8)}
    log("N1 rate-distortion residency for %.1f GB: mean %.2f mantissa bits, share by bits %s"
        % (budget_gb, mean_m, {b: s for b, s in hist.items() if s}))
    return {"budget_gb": budget_gb, "mean_m": mean_m, "hist": hist,
            "resident_gb": sum(n[k] * (5 + alloc[k]) / 8 for k in n) / 1e9, "alloc": alloc}


def _calibration_ids(path: pathlib.Path, spec: str = "specbench:34-36", max_len: int = 1024):
    """Training-split prompts (disjoint from every evaluation prompt), tokenized."""
    from transformers import AutoTokenizer

    from .corpus import load_prompts, render
    tok = AutoTokenizer.from_pretrained(path)
    return [render(tok, p)[:max_len] for p in load_prompts(spec)]


def _layer_of(key: str) -> int | None:
    parts = key.split(".")
    return int(parts[2]) if len(parts) > 3 and parts[:2] == ["model", "layers"] else None


def _load_subspec(spec: str, device: str, log=print) -> torch.nn.Module:
    """SubSpec (arXiv:2509.18344) as a drafter: the decoder layers the offloading engine
    keeps on the GPU are shared exactly (BF16, the first ``exact_layers``); every
    offloaded layer is replaced by a low-bit substitute (the official AWQ layer, which is
    self-consistent: AWQ folds its scales inside each layer). Embeddings, final norm and
    output head stay exact (the engine keeps them resident; generous to SubSpec)."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    repo, _, _ = parse_spec(spec)
    opts = spec_options(spec)
    K = int(opts["exact_layers"])
    sub = _local_dir(opts.get("sub", repo + "-AWQ"))
    path = _local_dir(repo)
    cfg = AutoConfig.from_pretrained(path)
    q = AutoConfig.from_pretrained(sub).quantization_config
    q = q if isinstance(q, dict) else q.to_dict()
    group = int(q.get("group_size", 128))
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    linears = {n: mod for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    for name, mod in linears.items():   # "awq" kind: exact layers are kept dense
        model.set_submodule(name, PackedLinear(mod.in_features, mod.out_features, "awq"))

    def files(p):
        index = p / "model.safetensors.index.json"
        return (sorted(set(json.loads(index.read_text())["weight_map"].values()))
                if index.exists() else ["model.safetensors"])
    for fname in files(path):          # exact: shared resident layers and the rest
        with safe_open(str(path / fname), framework="pt", device="cpu") as f:
            for key in f.keys():
                layer = _layer_of(key)
                if layer is not None and layer >= K:
                    continue
                mod_name, _, attr = key.rpartition(".")
                if mod_name in linears and attr == "weight":
                    model.get_submodule(mod_name).pack(f.get_tensor(key), device)
                else:
                    _set_tensor(model, key, f.get_tensor(key).to(device, torch.bfloat16))
    parts: dict[str, dict] = {}
    for fname in files(sub):           # substitutes for the offloaded layers
        with safe_open(str(sub / fname), framework="pt", device="cpu") as f:
            for key in f.keys():
                layer = _layer_of(key)
                if layer is None or layer < K:
                    continue
                mod_name, _, attr = key.rpartition(".")
                if mod_name in linears and attr in ("qweight", "qzeros", "scales"):
                    parts.setdefault(mod_name, {})[attr] = f.get_tensor(key)
                    if len(parts[mod_name]) == 3:
                        p = parts.pop(mod_name)
                        model.get_submodule(mod_name).pack_awq(p["qweight"], p["qzeros"],
                                                               p["scales"], group, device)
                else:
                    _set_tensor(model, key, f.get_tensor(key).to(device, torch.bfloat16))
    missing = [n for n in linears if not model.get_submodule(n).loaded]
    meta = [n for n, prm in model.named_parameters() if prm.device.type == "meta"]
    if missing or meta or parts:
        raise RuntimeError("subspec load incomplete: %s %s %s" % (missing[:3], meta[:3],
                                                                  list(parts)[:3]))
    for mod in model.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != torch.device(device).type:
                mod._buffers[name] = buf.to(device)
    model.config._attn_implementation = "sdpa"
    cache_dequantized(model, opts.get("cache_gb"), log)
    packed = sum(mod.packed_bytes() for mod in model.modules() if isinstance(mod, PackedLinear))
    other = sum(p.numel() * p.element_size() for p in model.parameters())
    model.compact_info = {"spec": spec, "kind": "subspec", "m": None, "exact_layers": K,
                          "packed_gb": packed / 1e9, "exact_gb": other / 1e9,
                          "nominal_bits": None, "escapes": 0, "rd": None,
                          "linear_params": sum(mod.in_features * mod.out_features
                                               for mod in model.modules()
                                               if isinstance(mod, PackedLinear))}
    log("compact %s: %d exact layers + %d AWQ substitutes, %.2f GB linears + %.2f GB exact "
        "tensors on %s" % (display_name(spec), K, cfg.num_hidden_layers - K, packed / 1e9,
                           other / 1e9, device))
    return model.eval()


def _local_dir(repo: str) -> pathlib.Path:
    p = pathlib.Path(repo)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(repo, local_files_only=True,
                                          allow_patterns=["*.json", "*.safetensors"]))


def _set_tensor(model, key: str, value: torch.Tensor) -> None:
    mod_name, _, attr = key.rpartition(".")
    mod = model.get_submodule(mod_name)
    setattr(mod, attr, torch.nn.Parameter(value, requires_grad=False))


def load_compact(spec: str, device: str = "cuda", log=print) -> torch.nn.Module:
    """A Hugging Face causal LM whose linear layers are PackedLinear in ``spec``'s format;
    embeddings and norms stay exact (BF16), as they would stay resident anyway."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    repo, kind, m = parse_spec(spec)
    if kind == "subspec":
        return _load_subspec(spec, device, log)
    path = _local_dir(repo)
    cfg = AutoConfig.from_pretrained(path)
    group = 128
    if kind == "awq":
        q = getattr(cfg, "quantization_config", None) or {}
        q = q if isinstance(q, dict) else q.to_dict()
        if q.get("bits", 4) != 4 or not q.get("zero_point", True):
            raise ValueError("only 4-bit AWQ with zero points is supported: %s" % q)
        group = int(q.get("group_size", 128))
        cfg.quantization_config = None
        if hasattr(cfg, "quantization_config"):
            del cfg.quantization_config
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    opts = spec_options(spec)
    rd_budget = float(opts["budget_gb"]) if kind == "split" and "budget_gb" in opts else None
    linears = {n: mod for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    for name, mod in linears.items():
        lin = PackedLinear(mod.in_features, mod.out_features, kind, m)
        lin.keep_low_on_load = rd_budget is not None
        model.set_submodule(name, lin)
    index = path / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
             if index.exists() else ["model.safetensors"])
    awq_parts: dict[str, dict] = {}
    for fname in files:
        with safe_open(str(path / fname), framework="pt", device="cpu") as f:
            for key in f.keys():
                mod_name, _, attr = key.rpartition(".")
                t = f.get_tensor(key)
                if mod_name in linears and kind == "awq" and attr in ("qweight", "qzeros", "scales"):
                    awq_parts.setdefault(mod_name, {})[attr] = t
                    if len(awq_parts[mod_name]) == 3:
                        p = awq_parts.pop(mod_name)
                        model.get_submodule(mod_name).pack_awq(p["qweight"], p["qzeros"],
                                                               p["scales"], group, device)
                elif mod_name in linears and attr == "weight":
                    model.get_submodule(mod_name).pack(t, device)
                elif mod_name in linears and attr == "bias":
                    model.get_submodule(mod_name).bias = t.to(device, torch.bfloat16)
                else:
                    _set_tensor(model, key, t.to(device, torch.bfloat16))
    lm_head = model.get_submodule("lm_head")
    if not lm_head.loaded and getattr(cfg, "tie_word_embeddings", False):
        lm_head.pack(model.get_input_embeddings().weight.detach(), device)
    missing = [n for n in linears if not model.get_submodule(n).loaded]
    meta = [n for n, prm in model.named_parameters() if prm.device.type == "meta"]
    if missing or meta or awq_parts:
        raise RuntimeError("compact load incomplete: linears %s, params %s, awq %s"
                           % (missing[:3], meta[:3], list(awq_parts)[:3]))
    for mod in model.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != torch.device(device).type:
                mod._buffers[name] = buf.to(device)
    model.config._attn_implementation = "sdpa"
    rd = None
    if rd_budget is not None:
        other = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
        layers = {n: model.get_submodule(n) for n in linears}
        calib = _calibration_ids(path) if opts.get("act", "1") != "0" else []
        rd = rd_residency(model, layers, rd_budget, calib, act_aware=bool(calib),
                          exact_gb=other, workspace_gb=float(opts.get("workspace_gb",
                                                                      W12_WORKSPACE_GB)), log=log)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    nest = nesting(spec)
    if nest:
        for mod in model.modules():
            if isinstance(mod, PackedLinear) and not hasattr(mod, "dense"):
                mod.nest = nest
    cache_dequantized(model, opts.get("cache_gb"), log)
    escapes = sum(int(mod.esc_idx.numel()) for mod in model.modules()
                  if isinstance(mod, PackedLinear) and hasattr(mod, "esc_idx"))
    packed = sum(mod.packed_bytes() for mod in model.modules() if isinstance(mod, PackedLinear))
    other = sum(p.numel() * p.element_size() for p in model.parameters())
    model.compact_info = {"spec": spec, "kind": kind, "m": m, "packed_gb": packed / 1e9,
                          "exact_gb": other / 1e9, "nominal_bits": nominal_bits(spec),
                          "escapes": escapes, "rd": None if rd is None else
                          {k: v for k, v in rd.items() if k != "alloc"},
                          "linear_params": sum(mod.in_features * mod.out_features
                                               for mod in model.modules()
                                               if isinstance(mod, PackedLinear))}
    lp = model.compact_info["linear_params"]
    log("compact %s: %.2f GB packed linears + %.2f GB exact tensors on %s; %d escapes (%.5f%%)"
        % (display_name(spec), packed / 1e9, other / 1e9, device, escapes,
           100.0 * escapes / max(lp, 1)))
    return model.eval()
