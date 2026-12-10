"""Bit-split residency: the high bits of the target's own weights as the drafter.

Every BF16 weight (sign, 8 exponent bits, 7 mantissa bits) is split exactly into
a *high* part, the weight rounded to ``m`` mantissa bits, and a *low* part, the
``7 - m``-bit signed difference between the two bit patterns. ``join`` rebuilds the
original bits exactly, for every finite value, zero, subnormal, infinity and NaN
(tested).

Why this matters for a streamed target (PLAN.md, M27 inside the co-design M26):

* Keeping the high parts of every tensor on the GPU saves exactly as many streamed
  bytes per pass as keeping the same number of bytes of whole tensors resident
  (bytes are bytes), so the target pass costs the same.
* But the high parts are a complete reduced-precision copy of the target, which can
  draft for it with no separate drafter weights in GPU memory. The verification pass
  streams only the low parts and verifies with the exact original weights, so the
  output is unchanged.

Rounding is done on the bit pattern (``(magnitude + half) & ~low_mask``), so the
difference always fits in ``7 - m`` bits: the low part costs no extra bit over plain
truncation. Infinities and NaNs keep their high part equal to the original
(difference 0).

A source spec ``hibits:MODEL,m=M[,mode=trunc]`` (campaign.load_lm) builds such a
drafter for the bench: the target model with every weight matrix replaced by its
high part. Its acceptance is real; its draft-step cost in the bench is that of a
BF16 copy (a fused kernel reading only the high planes would read fewer bytes),
and reports say so.
"""
from __future__ import annotations

import torch

EXP_MASK = 0x7F80
SIGN = 0x8000


def _check_m(m: int) -> int:
    m = int(m)
    if not 0 <= m <= 6:
        raise ValueError("keep 0..6 mantissa bits (7 would leave nothing to stream), got %d" % m)
    return 7 - m


def split(t: torch.Tensor, m: int, mode: str = "round") -> tuple[torch.Tensor, torch.Tensor]:
    """(high, low): ``high`` is a BF16 tensor (the draft view), ``low`` a uint8 tensor
    holding the ``7 - m`` low bits that ``join`` needs to restore ``t`` exactly."""
    if t.dtype != torch.bfloat16:
        raise TypeError("split works on bfloat16 tensors, got %s" % t.dtype)
    lb = _check_m(m)
    mask = (1 << lb) - 1
    p = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sign = p & SIGN
    mag = p & 0x7FFF
    special = (mag & EXP_MASK) == EXP_MASK  # inf / nan: never touched
    if mode == "trunc" or lb == 0:
        hmag = mag & ~mask
    elif mode == "round":
        # (rounding the largest finite values up reaches the inf pattern; join still
        # restores them exactly, and no model weight is anywhere near 3e38)
        hmag = (mag + (1 << (lb - 1))) & ~mask
    else:
        raise ValueError("mode must be round or trunc")
    hmag = torch.where(special, mag, hmag)
    delta = mag - hmag                       # in [-2^(lb-1), 2^(lb-1)) or [0, 2^lb)
    low = (delta & mask).to(torch.uint8)     # two's complement in lb bits
    high = (sign | hmag).to(torch.int32)
    high = torch.where(high >= 0x8000, high - 0x10000, high).to(torch.int16)
    return high.view(torch.bfloat16).reshape(t.shape), low.reshape(t.shape)


def join(high: torch.Tensor, low: torch.Tensor, m: int, mode: str = "round") -> torch.Tensor:
    """Exact inverse of ``split``."""
    lb = _check_m(m)
    mask = (1 << lb) - 1
    h = high.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sign = h & SIGN
    hmag = h & 0x7FFF
    d = low.to(torch.int32) & mask
    if mode == "round" and lb > 0:
        d = torch.where(d >= (1 << (lb - 1)), d - (1 << lb), d)  # sign-extend
    special = (hmag & EXP_MASK) == EXP_MASK
    mag = torch.where(special & (d == 0), hmag, hmag + d)
    p = sign | mag
    p = torch.where(p >= 0x8000, p - 0x10000, p).to(torch.int16)
    return p.view(torch.bfloat16).reshape(high.shape)


def high_view(t: torch.Tensor, m: int, mode: str = "round") -> torch.Tensor:
    return split(t, m, mode)[0]


CHUNK = 1 << 25  # 33.5 M weights: the bit tricks make ~8 int32 temporaries per element


@torch.no_grad()
def apply_high_view_(model: torch.nn.Module, m: int, mode: str = "round",
                     chunk: int = CHUNK) -> dict:
    """Replace every weight matrix (2+ dims: linear layers, embeddings, output head)
    by its high part, in place, ``chunk`` weights at a time (the 8B's 622 M-weight
    embedding needs ~20 GB of int32 temporaries in one piece). Norm scales and biases
    stay exact (they are tiny and would stay resident anyway). Returns counts."""
    n_tensors = n_params = 0
    for _, prm in model.named_parameters():
        if prm.dim() < 2:
            continue
        flat = prm.data.view(-1)
        for a in range(0, flat.numel(), chunk):
            piece = flat[a:a + chunk]
            if prm.dtype != torch.bfloat16:
                piece.copy_(high_view(piece.to(torch.bfloat16), m, mode).to(prm.dtype))
            else:
                piece.copy_(high_view(piece, m, mode))
        n_tensors += 1
        n_params += prm.numel()
    return {"tensors": n_tensors, "params": n_params, "mantissa_bits": m, "mode": mode}


def parse_spec(spec: str) -> tuple[str, int, str]:
    """``hibits:Qwen/Qwen3-8B,m=3[,mode=trunc]`` -> (model, m, mode)."""
    if not spec.startswith("hibits:"):
        raise ValueError("not a hibits spec: %r" % spec)
    parts = spec[len("hibits:"):].split(",")
    kv = dict(x.split("=", 1) for x in parts[1:])
    return parts[0], int(kv.get("m", 3)), kv.get("mode", "round")


def base_model(name: str) -> str:
    """The checkpoint a (possibly hibits or compact) source spec loads."""
    if name.startswith("compact:"):
        from .compact import parse_spec as compact_spec
        return compact_spec(name)[0]
    return parse_spec(name)[0] if name.startswith("hibits:") else name


def display_name(spec: str) -> str:
    model, m, mode = parse_spec(spec)
    return "%s-hi%d%s" % (model, m, "t" if mode == "trunc" else "")


# ------------------------------------------------------------------ plane sizes

def plane_fractions(m: int, exponent_bits: float) -> tuple[float, float]:
    """Share of a tensor's compressed bytes in the high and low planes, for a store
    that entropy-codes the exponent (``exponent_bits`` per weight on average) and keeps
    sign and mantissa raw: per weight, high = 1 + E + m bits, low = 7 - m bits."""
    lb = _check_m(m)
    total = 8.0 + exponent_bits
    return (1.0 + exponent_bits + m) / total, lb / total


def exponent_bits(manifest: dict) -> float:
    """Average coded exponent bits per weight over a compressed store's weight
    tensors (comp_bytes * 8 / numel - 8 sign-and-mantissa bits)."""
    bits = weights = 0.0
    for meta in manifest.get("tensors", {}).values():
        shape = meta.get("shape") or []
        comp = meta.get("comp_bytes")
        if len(shape) < 2 or not comp:
            continue
        n = 1
        for s in shape:
            n *= int(s)
        bits += 8.0 * float(comp)
        weights += n
    if not weights:
        raise ValueError("manifest has no compressed weight tensors")
    return max(0.0, bits / weights - 8.0)
