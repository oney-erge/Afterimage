"""W12 planes: a lossless 12-bit layout of BF16 weights split for bit-split residency.

Format from SpecPilot (arXiv:2611.02501): per output row a window of exponents; each
in-window weight is stored as plane A (sign + top 3 mantissa bits), plane E (4-bit exponent
offset in the window) and plane B (low 4 mantissa bits); out-of-window weights (zeros,
denormals, outliers, inf/nan) are escapes kept exactly. Used here for bit-split residency
(paper/paper2-speculation/ENGINE_BITSPLIT_DESIGN.md): A+E stay on the GPU and are the
drafter; B is streamed for each exact verification pass.

Layout chosen so the A+E byte is an FP8 E4M3 code: ``[sign][4-bit offset][3 mantissa]``.
The window for row n is exponents [base_n - 14, base_n] with offsets 1..15, so E4M3's
subnormal code (offset 0) is never used, and the E4M3fn NaN pattern (offset 15, mantissa
111) is sent to the escapes. Then, for in-window weights,

    weight = float8_e4m3fn(ae) * 2 ** (base_n - 135)        (exactly, the 3-bit view)

and the exact weight adds the B nibble back into the low mantissa bits.

Everything here is exact integer bit manipulation (tested on every BF16 bit pattern).
"""
from __future__ import annotations

import dataclasses

import torch

WINDOW = 15          # binades per row window (offsets 1..15)
SCALE_SHIFT = 135    # 2 ** (base - 135): exponent = offset + base - 15; E4M3 bias 7, BF16 bias 127
RECONSTRUCTION_BLOCK_ELEMS = 1 << 20


@dataclasses.dataclass
class W12Planes:
    ae: torch.Tensor        # uint8 [rows, cols]: sign | offset<<3 | top-3 mantissa (0 at escapes)
    b: torch.Tensor | None  # uint8 [rows, ceil(cols / 2)], absent for the resident draft
    base: torch.Tensor      # int16 [rows]: top exponent (biased) of each row's window
    esc_idx: torch.Tensor   # int64 [k]: flat indices of escaped weights
    esc_val: torch.Tensor   # int16 [k]: their exact BF16 bit patterns
    shape: tuple[int, int]

    def nbytes(self) -> dict:
        return {"ae": self.ae.numel(), "b": self.b.numel() if self.b is not None else 0,
                "base": 2 * self.base.numel(),
                "escapes": 10 * self.esc_idx.numel()}

    def bits_per_weight(self) -> float:
        n = self.shape[0] * self.shape[1]
        return 8.0 * sum(self.nbytes().values()) / max(n, 1)

    @property
    def escape_rate(self) -> float:
        return self.esc_idx.numel() / max(self.shape[0] * self.shape[1], 1)


def _bits(w: torch.Tensor) -> torch.Tensor:
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def choose_windows(exp: torch.Tensor) -> torch.Tensor:
    """Per row, the window top ``base`` maximising how many of the row's exponents fall in
    [base - 14, base]. Exponent 0 (zero/denormal) and 255 (inf/nan) never count."""
    rows = exp.shape[0]
    ok = (exp > 0) & (exp < 255)
    hist = torch.zeros(rows, 256, dtype=torch.int32)
    hist.scatter_add_(1, exp.long(), ok.to(torch.int32))
    csum = torch.cat([torch.zeros(rows, 1, dtype=torch.int32), hist.cumsum(1)], dim=1)
    # window ending at exponent t covers [t - 14, t]: csum[t + 1] - csum[t - 14]
    tops = torch.arange(WINDOW, 255)                       # windows inside 1..254
    cover = csum[:, tops + 1] - csum[:, tops - WINDOW + 1]
    best = cover.argmax(dim=1)
    return tops[best].to(torch.int16)


def encode(w: torch.Tensor) -> W12Planes:
    """Split a 2-D BF16 tensor into W12 planes, exactly."""
    if w.dtype != torch.bfloat16 or w.dim() != 2:
        raise TypeError("encode takes a 2-D bfloat16 tensor, got %s %s" % (w.dtype, tuple(w.shape)))
    rows, cols = w.shape
    p = _bits(w)
    sign = (p >> 15) & 1
    exp = (p >> 7) & 0xFF
    man = p & 0x7F
    base = choose_windows(exp)
    off = exp - (base.to(torch.int32)[:, None] - WINDOW)        # 1..15 when in the window
    top3, low4 = man >> 4, man & 0xF
    inwin = (exp > 0) & (exp < 255) & (off >= 1) & (off <= WINDOW)
    nan_code = (off == WINDOW) & (top3 == 7)                      # E4M3fn NaN: S.1111.111
    keep = inwin & ~nan_code
    ae = torch.where(keep, (sign << 7) | (off << 3) | top3, torch.zeros_like(p)).to(torch.uint8)
    low = torch.where(keep, low4, torch.zeros_like(p))
    if cols % 2:
        low = torch.cat([low, torch.zeros(rows, 1, dtype=low.dtype)], dim=1)
    b = (low[:, 0::2] | (low[:, 1::2] << 4)).to(torch.uint8)
    esc = (~keep).reshape(-1).nonzero().squeeze(1)
    esc_val = torch.where(p.reshape(-1)[esc] >= 0x8000, p.reshape(-1)[esc] - 0x10000,
                          p.reshape(-1)[esc]).to(torch.int16)
    return W12Planes(ae=ae, b=b, base=base, esc_idx=esc, esc_val=esc_val, shape=(rows, cols))


def _high_bits(ae: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """BF16 bit patterns of in-window weights with the low 4 mantissa bits zero (int32)."""
    ae = ae.to(torch.int32)
    sign, off, top3 = (ae >> 7) & 1, (ae >> 3) & 0xF, ae & 7
    exp = off + (base.to(torch.int32)[:, None] - WINDOW)
    return (sign << 15) | (exp << 7) | (top3 << 4)


def _unpack_b(b: torch.Tensor, cols: int) -> torch.Tensor:
    b = b.to(torch.int32)
    low = torch.stack([b & 0xF, b >> 4], dim=2).reshape(b.shape[0], -1)
    return low[:, :cols]


FAST_BLOCK_ELEMS = 4 * RECONSTRUCTION_BLOCK_ELEMS  # exact path: <= ~4 B/elem of temporaries,
#                                                    inside the engine's 40-block workspace


def _row_scales_bf16(base: torch.Tensor) -> torch.Tensor:
    """2 ** (base - SCALE_SHIFT) per row as BF16, built from the exponent bits (exact)."""
    return ((base.to(torch.int32) - SCALE_SHIFT + 127) << 7).to(torch.int16).view(torch.bfloat16)


def _reconstruct(pl: W12Planes, refinement: torch.Tensor | None) -> torch.Tensor:
    """BF16 weights from the planes in a few large kernels. The A+E byte is an FP8 E4M3
    code, so the 3-bit view is that code cast to BF16 times the row's power-of-two scale
    (both exact: E4M3 values are BF16 values, and scaling a normal BF16 by 2^k only moves
    its exponent). After the cast the four low mantissa bits are zero, so the exact
    weight ORs the B nibble into them. Escapes are written last. Same bits as
    _reconstruct_reference (tested on every BF16 pattern)."""
    rows, cols = pl.shape
    dev = pl.ae.device
    fp8 = pl.ae.view(torch.float8_e4m3fn)
    scale = _row_scales_bf16(pl.base)[:, None]
    output = torch.empty(pl.shape, dtype=torch.bfloat16, device=dev)
    if refinement is None:                       # drafter: no temporaries, two kernels
        output.copy_(fp8)
        output.mul_(scale)
    else:
        block_rows = max(1, FAST_BLOCK_ELEMS // cols)
        for start in range(0, rows, block_rows):
            stop = min(rows, start + block_rows)
            out = output[start:stop]
            out.copy_(fp8[start:stop])
            out.mul_(scale[start:stop])
            lo = refinement[start:stop].to(dev)
            bits = out.view(torch.int16)
            bits[:, 0::2] |= (lo & 0xF).to(torch.int16)
            bits[:, 1::2] |= (lo[:, : cols // 2] >> 4).to(torch.int16)
    escapes = pl.esc_val
    if refinement is None:
        finite = (escapes & 0x7F80) != 0x7F80
        escapes = torch.where(finite, escapes & ~0xF, escapes)
    output.view(torch.int16).view(-1)[pl.esc_idx] = escapes
    return output


def _reconstruct_reference(pl: W12Planes, refinement: torch.Tensor | None) -> torch.Tensor:
    """The original block-wise integer reconstruction, kept as the reference the fast path
    is tested against."""
    rows, cols = pl.shape
    block_rows = max(1, RECONSTRUCTION_BLOCK_ELEMS // cols)
    output = torch.empty(pl.shape, dtype=torch.int16, device=pl.ae.device)
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        bits = _high_bits(pl.ae[start:stop], pl.base[start:stop])
        if refinement is not None:
            bits |= _unpack_b(refinement[start:stop].to(pl.ae.device), cols)
        output[start:stop].copy_(bits)
    escapes = pl.esc_val
    if refinement is None:
        finite = (escapes & 0x7F80) != 0x7F80
        escapes = torch.where(finite, escapes & ~0xF, escapes)
    output.view(-1)[pl.esc_idx] = escapes
    return output.view(torch.bfloat16)


def decode(pl: W12Planes) -> torch.Tensor:
    """The exact original BF16 tensor (verification path: A+E resident, B streamed).
    On a CUDA GPU with Triton, one fused kernel per row block (w12_kernels.decode_exact,
    the same bits); AFTERIMAGE_DRAFT_KERNELS=0 keeps the reference kernels."""
    if pl.b is None:
        raise ValueError("exact W12 reconstruction requires the refinement plane")
    if pl.ae.is_cuda and pl.ae.dim() == 2:
        from . import w12_kernels

        if w12_kernels.fast_draft_available(pl.ae.device):
            return w12_kernels.decode_exact(pl, pl.b)
    return _reconstruct(pl, pl.b)


def draft_view(pl: W12Planes) -> torch.Tensor:
    """The drafter's weights: every weight truncated to 3 mantissa bits, i.e. exactly
    ``hibits.split(w, 3, "trunc")[0]``. Escapes use their exact value's truncation."""
    return _reconstruct(pl, None)


def fp8_view(pl: W12Planes) -> tuple[torch.Tensor, torch.Tensor]:
    """(A+E reinterpreted as float8_e4m3fn [rows, cols], row scales float32 [rows]) with
    ``fp8.float() * scale[:, None]`` equal to the draft view at every in-window weight
    (escapes read as 0 here and are added separately by the caller)."""
    fp8 = pl.ae.view(torch.float8_e4m3fn)
    scale = torch.exp2(pl.base.to(torch.float32) - SCALE_SHIFT)
    return fp8, scale
