"""Fused draft kernels: the W12 draft matmul ``x @ draft_view(planes).T`` straight from the
resident bytes, the same for AWQ's 4-bit layers, and a one-kernel RMSNorm.

The drafter's weight is the A+E byte read as FP8 E4M3 times the row's power-of-two scale
(w12.py). The reference path materialises that BF16 weight before every draft matmul:
it reads 1 byte, writes 2, reads 2 and writes 2 per weight, then the matmul reads 2 more.
This kernel reads the FP8 byte once, widens it in registers (exact: every E4M3 value is a
BF16 value), multiplies with BF16 activations into an FP32 accumulator and applies the
row scale after the reduction (exact: a power of two). Escaped weights read as 0 in the
A+E plane; their truncated values are added back as a sparse FP32 correction. The result
equals the reference up to FP32 summation order.

The 4-bit kernel does the same for AWQ layers (speclab/compact.PackedLinear, used by the
AWQ and SubSpec drafters): ``(q - zero) * scale`` rounded to FP16 then BF16, as the
reference dequantization does, inside the matmul. ``rms_norm`` is Qwen3RMSNorm's forward
in one kernel. Draft-time speed-ups are applied to every drafter alike.

Only drafters use this. The exact verification path (w12.decode) is unchanged.
"""
from __future__ import annotations

import dataclasses

import torch

from .w12 import SCALE_SHIFT, W12Planes

try:  # Triton is optional: without it the engine keeps the reference draft path
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - depends on the install
    triton = None



def fast_draft_available(device) -> bool:
    """Fused draft kernels can run here; AFTERIMAGE_DRAFT_KERNELS=0 turns them off."""
    import os

    return (os.environ.get("AFTERIMAGE_DRAFT_KERNELS", "1") != "0"
            and triton is not None and torch.cuda.is_available()
            and str(device).startswith("cuda")
            and torch.cuda.get_device_capability(torch.device(device)) >= (8, 9))


@dataclasses.dataclass
class DraftOperand:
    """What the fused draft matmul needs, prepared once per tensor and kept resident."""
    fp8: torch.Tensor        # float8_e4m3fn [rows, cols], a view of the A+E plane
    scale: torch.Tensor      # float32 [rows]: 2 ** (base - SCALE_SHIFT)
    row_ptr: torch.Tensor    # int32 [rows + 1]: escapes of row r are entries row_ptr[r]..[r+1]
    esc_rows: torch.Tensor   # int32 [e]: output row of each escape with a non-zero draft value
    esc_cols: torch.Tensor   # int32 [e]: its input column
    esc_vals: torch.Tensor   # bfloat16 [e]: its draft (truncated) value, exact in BF16
    shape: tuple[int, int]

    @property
    def nbytes(self) -> int:
        return 4 * (self.scale.numel() + self.row_ptr.numel()) + 10 * self.esc_vals.numel()


def prepare(pl: W12Planes) -> DraftOperand:
    """The draft operand for one tensor (extra memory: 8 bytes a row, 10 an escape)."""
    rows, cols = pl.shape
    if pl.ae.dim() != 2:
        raise ValueError("fused W12 drafting needs a 2-D weight")
    scale = torch.exp2(pl.base.to(torch.float32) - SCALE_SHIFT).contiguous()
    esc = pl.esc_val.to(torch.int32) & 0xFFFF
    finite = (esc & 0x7F80) != 0x7F80
    esc = torch.where(finite, esc & ~0xF, esc)          # the drafter's truncation (w12.py)
    vals = esc.to(torch.int16).view(torch.bfloat16)
    keep = vals.float() != 0
    idx, vals = pl.esc_idx[keep], vals[keep]
    order = torch.argsort(idx)
    idx, vals = idx[order], vals[order]
    erows = idx // cols
    counts = torch.bincount(erows, minlength=rows)
    row_ptr = torch.zeros(rows + 1, dtype=torch.int32, device=pl.ae.device)
    row_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return DraftOperand(fp8=pl.ae.view(torch.float8_e4m3fn), scale=scale, row_ptr=row_ptr,
                        esc_rows=erows.to(torch.int32).contiguous(),
                        esc_cols=(idx % cols).to(torch.int32).contiguous(),
                        esc_vals=vals.contiguous(), shape=(rows, cols))


if triton is not None:
    @triton.jit(do_not_specialize=["M"])
    def _w8a16_kernel(x_ptr, w_ptr, s_ptr, rp_ptr, er_ptr, ec_ptr, ev_ptr, b_ptr, y_ptr,
                      M, N, K, stride_xm, stride_wn, stride_ym,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                      BLOCK_E: tl.constexpr, HAS_ESC: tl.constexpr, HAS_BIAS: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + offs_k
            mask_k = kk < K
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + kk[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + kk[None, :],
                        mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
        s = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc * s[None, :]
        if HAS_ESC:
            # escapes are sorted by row, so this block's rows own one contiguous range;
            # x[:, col] times a one-hot of (row, value) adds them with exact BF16 products
            e_lo = tl.load(rp_ptr + pid_n * BLOCK_N)
            e_hi = tl.load(rp_ptr + tl.minimum(pid_n * BLOCK_N + BLOCK_N, N))
            offs_e = tl.arange(0, BLOCK_E)
            for e0 in range(e_lo, e_hi, BLOCK_E):
                ee = e0 + offs_e
                me = ee < e_hi
                r = tl.load(er_ptr + ee, mask=me, other=-1)
                c = tl.load(ec_ptr + ee, mask=me, other=0)
                v = tl.load(ev_ptr + ee, mask=me, other=0.0)
                xg = tl.load(x_ptr + offs_m[:, None] * stride_xm + c[None, :],
                             mask=mask_m[:, None] & me[None, :], other=0.0)
                hot = tl.where(r[:, None] == offs_n[None, :], v[:, None], 0.0)
                acc = tl.dot(xg, hot.to(tl.bfloat16), acc)
        if HAS_BIAS:
            acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(tl.bfloat16),
                 mask=mask_m[:, None] & mask_n[None, :])


def _config(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for a draft batch of m rows.
    Draft batches are small, so the kernel is bound by reading the FP8 weight: narrow
    column blocks keep every SM busy on the narrow projections."""
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    if n <= 16384:                              # projections (swept on an RTX 5090)
        if m <= 64:
            return block_m, 32, 256, 4, 3
        return (64, 64, 64, 4, 3) if m <= 128 else (64, 128, 64, 8, 3)
    if m <= 16:                                 # the output head
        return block_m, 32, 256, 8, 3
    return (block_m, 128, 128, 4, 2) if m <= 64 else (128, 64, 64, 8, 3)


def draft_linear(x: torch.Tensor, op: DraftOperand, bias: torch.Tensor | None = None,
                 config: tuple[int, ...] | None = None) -> torch.Tensor:
    """``F.linear(x, draft_view(planes), bias)`` without materialising the weight."""
    rows, cols = op.shape
    lead = x.shape[:-1]
    x2 = x.reshape(-1, cols)
    if x2.dtype != torch.bfloat16 or x2.stride(-1) != 1:
        x2 = x2.to(torch.bfloat16).contiguous()
    m = x2.shape[0]
    if m == 0:
        return x2.new_zeros((*lead, rows))
    bm, bn, bk, warps, stages = config or _config(m, rows, cols)
    y = torch.empty((m, rows), dtype=torch.bfloat16, device=x2.device)
    grid = (triton.cdiv(rows, bn), triton.cdiv(m, bm))
    _w8a16_kernel[grid](x2, op.fp8, op.scale, op.row_ptr, op.esc_rows, op.esc_cols, op.esc_vals,
                        bias if bias is not None else op.scale, y, m, rows, cols,
                        x2.stride(0), op.fp8.stride(0), y.stride(0),
                        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, BLOCK_E=16,
                        HAS_ESC=op.esc_vals.numel() > 0, HAS_BIAS=bias is not None,
                        num_warps=warps, num_stages=stages)
    return y.reshape(*lead, rows)


# -- AWQ 4-bit layers (speclab/compact.PackedLinear, kind "awq") ---------------------------
if triton is not None:
    @triton.jit(do_not_specialize=["M"])
    def _w4a16_kernel(x_ptr, q_ptr, z_ptr, s_ptr, y_ptr, M, N, K,
                      stride_xm, stride_qn, stride_zn, stride_sn, stride_ym,
                      KEEP: tl.constexpr, MID: tl.constexpr, G: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, OFF: tl.constexpr = 0.0):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, BLOCK_K // 2)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            g = k0 // G
            pk = tl.load(q_ptr + offs_n[:, None] * stride_qn + (k0 // 2 + offs_h)[None, :],
                         mask=mask_n[:, None], other=0)
            z = tl.load(z_ptr + offs_n * stride_zn + g, mask=mask_n, other=0).to(tl.float32)
            if OFF != 0.0:      # a nested drafter's midpoint code value (compile-time branch)
                z = z - OFF
            sc = tl.load(s_ptr + offs_n * stride_sn + g, mask=mask_n, other=0.0).to(tl.float32)
            lo = ((((pk & 0xF) & KEEP) | MID).to(tl.float32) - z[:, None]) * sc[:, None]
            hi = ((((pk >> 4) & KEEP) | MID).to(tl.float32) - z[:, None]) * sc[:, None]
            xe = tl.load(x_ptr + offs_m[:, None] * stride_xm + (k0 + 2 * offs_h)[None, :],
                         mask=mask_m[:, None], other=0.0)
            xo = tl.load(x_ptr + offs_m[:, None] * stride_xm + (k0 + 2 * offs_h + 1)[None, :],
                         mask=mask_m[:, None], other=0.0)
            acc = tl.dot(xe, tl.trans(lo.to(tl.float16).to(tl.bfloat16)), acc)
            acc = tl.dot(xo, tl.trans(hi.to(tl.float16).to(tl.bfloat16)), acc)
        tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(tl.bfloat16),
                 mask=mask_m[:, None] & mask_n[None, :])


def awq_fusable(lin) -> bool:
    """A PackedLinear holding AWQ 4-bit weights the fused kernel can read."""
    g = getattr(lin, "int4_group", 0)
    return (triton is not None and getattr(lin, "kind", None) == "awq" and hasattr(lin, "q")
            and not hasattr(lin, "dense") and g >= 128 and g % 128 == 0
            and lin.in_features % g == 0 and lin.q.is_cuda)


def awq_linear(x: torch.Tensor, lin) -> torch.Tensor:
    """``F.linear(x, lin.weight_bf16(), lin.bias)`` without materialising the weight."""
    rows, cols = lin.out_features, lin.in_features
    lead = x.shape[:-1]
    x2 = x.reshape(-1, cols)
    if x2.dtype != torch.bfloat16 or x2.stride(-1) != 1:
        x2 = x2.to(torch.bfloat16).contiguous()
    m = x2.shape[0]
    if m == 0:
        out = x2.new_zeros((0, rows))
    else:
        bm = 16 if m <= 16 else 32 if m <= 32 else 64
        out = torch.empty((m, rows), dtype=torch.bfloat16, device=x2.device)
        nest = getattr(lin, "nest", None)          # a nested drafter: the top bits of a code
        # compile-time masks: the default (every bit, no midpoint) compiles to the same
        # kernel as before nesting existed; each nested drafter is its own specialisation
        keep, mid = (int(nest["keep"]), int(nest["mid"])) if nest else (0xF, 0)
        off = float(nest.get("off", 0.0)) if nest else 0.0
        grid = (triton.cdiv(rows, 32), triton.cdiv(m, bm))
        _w4a16_kernel[grid](x2, lin.q, lin.int4_zero, lin.int4_scale, out, m, rows, cols,
                            x2.stride(0), lin.q.stride(0), lin.int4_zero.stride(0),
                            lin.int4_scale.stride(0), out.stride(0), KEEP=keep, MID=mid,
                            OFF=off, G=lin.int4_group, BLOCK_M=bm, BLOCK_N=32, BLOCK_K=128,
                            num_warps=4, num_stages=3)
    if lin.bias is not None:
        out = out + lin.bias
    return out.reshape(*lead, rows)


# -- RMSNorm -------------------------------------------------------------------------------
if triton is not None:
    @triton.jit
    def _rms_norm_kernel(x_ptr, w_ptr, y_ptr, stride_x, stride_y, D, eps,
                         BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        h = (x * (1.0 / tl.sqrt(var + eps))).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * stride_y + offs, (w * h).to(tl.bfloat16), mask=m)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Qwen3RMSNorm.forward for BF16 input and weight in one kernel (FP32 statistics, the
    normalised value rounded to BF16 before the weight multiply, as the reference does).
    None when the inputs are not BF16 CUDA tensors (the caller keeps the reference)."""
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_cuda
            or weight.dim() != 1 or weight.shape[0] != x.shape[-1]):
        return None
    d = x.shape[-1]
    x2 = x.reshape(-1, d)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty((x2.shape[0], d), dtype=torch.bfloat16, device=x.device)
    if x2.shape[0]:
        block = triton.next_power_of_2(d)
        _rms_norm_kernel[(x2.shape[0],)](x2, weight, y, x2.stride(0), y.stride(0), d, eps,
                                         BLOCK_D=block, num_warps=4 if block <= 1024 else 8)
    return y.view(x.shape)


def install_fused_norms(model: torch.nn.Module, active) -> int:
    """Route every RMSNorm module's forward through ``rms_norm`` while ``active()`` is true
    (drafting); otherwise, or for other inputs, the module's own forward runs. Returns the
    number of modules routed."""
    if triton is None or not torch.cuda.is_available():
        return 0
    count = 0
    for module in model.modules():
        if not type(module).__name__.endswith("RMSNorm") or not hasattr(module, "variance_epsilon"):
            continue
        if getattr(module, "_fused_draft_norm", False):
            continue

        def forward(x, _m=module, _ref=module.forward):
            if active():
                y = rms_norm(x, _m.weight, _m.variance_epsilon)
                if y is not None:
                    return y
            return _ref(x)
        module.forward = forward
        module._fused_draft_norm = True
        count += 1
    return count


def warm_up(ops, device, ms=(1, 16, 32, 64, 128, 256)) -> None:
    """Compile every kernel variant a draft step can use before anything is timed."""
    if triton is None:
        return
    kinds = {}
    for op in ops:
        kinds.setdefault((op.shape, op.esc_vals.numel() > 0), op)
    for (shape, _), op in kinds.items():
        for m in ms:
            draft_linear(torch.zeros(m, shape[1], dtype=torch.bfloat16, device=device), op)
    torch.cuda.synchronize(device)


# -- exact decode (verification path) ------------------------------------------------------
if triton is not None:
    @triton.jit
    def _w12_decode_kernel(ae_ptr, base_ptr, b_ptr, out_ptr, rows, cols, row0,
                           stride_ae, stride_b, stride_out,
                           BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        """Exact BF16 bits from the A+E byte, the row's window top and the B nibble:
        sign | (offset + base - 15) << 7 | top3 << 4 | nibble. Escapes are written after."""
        pr = tl.program_id(0)
        pc = tl.program_id(1)
        r = pr * BLOCK_R + tl.arange(0, BLOCK_R)
        c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
        mr = r < rows
        m = mr[:, None] & (c[None, :] < cols)
        ae = tl.load(ae_ptr + (row0 + r)[:, None] * stride_ae + c[None, :], mask=m,
                     other=0).to(tl.int32)
        base = tl.load(base_ptr + row0 + r, mask=mr, other=0).to(tl.int32)
        bb = tl.load(b_ptr + r[:, None] * stride_b + (c // 2)[None, :], mask=m,
                     other=0).to(tl.int32)
        nib = (bb >> ((c % 2) * 4)[None, :]) & 0xF
        bits = (((ae >> 7) & 1) << 15) | ((((ae >> 3) & 0xF) + base[:, None] - 15) << 7) \
            | ((ae & 7) << 4) | nib
        tl.store(out_ptr + (row0 + r)[:, None] * stride_out + c[None, :],
                 (bits & 0xFFFF).to(tl.int16), mask=m)


DECODE_BLOCK_BYTES = 1 << 23   # B-plane bytes moved to the GPU per launch (bounds scratch)


def decode_exact(pl: W12Planes, refinement: torch.Tensor) -> torch.Tensor:
    """w12._reconstruct(pl, refinement) in one kernel per row block: the same bits.
    ``refinement`` (the B plane, uint8 [rows, ceil(cols / 2)]) may be on the host (it is
    copied to the GPU a block at a time) or already on the GPU."""
    rows, cols = pl.shape
    dev = pl.ae.device
    out = torch.empty(pl.shape, dtype=torch.int16, device=dev)
    half = refinement.shape[1]
    block_rows = max(1, DECODE_BLOCK_BYTES // max(half, 1))
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        b = refinement[start:stop]
        if b.device != dev:
            b = b.to(dev)                 # blocking: the host buffer may be reused after
        n = stop - start
        grid = (triton.cdiv(n, 16), triton.cdiv(cols, 256))
        _w12_decode_kernel[grid](pl.ae, pl.base, b, out, n, cols, start,
                                 pl.ae.stride(0), b.stride(0), out.stride(0),
                                 BLOCK_R=16, BLOCK_C=256, num_warps=4)
    out.view(-1)[pl.esc_idx] = pl.esc_val
    return out.view(torch.bfloat16)


# -- block-scaled FP8 (E4M3, one scale per 128x128 block), optionally nested ---------------
if triton is not None:
    @triton.jit(do_not_specialize=["M"])
    def _fp8blk_kernel(x_ptr, q_ptr, s_ptr, y_ptr, M, N, K, stride_xm, stride_qn, stride_sn,
                       stride_ym, KEEP: tl.constexpr, MID: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr, SB: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + offs_k
            mask_k = kk < K
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + kk[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            q = tl.load(q_ptr + offs_n[:, None] * stride_qn + kk[None, :],
                        mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.int32)
            q = (q & KEEP) | MID
            q = tl.where((q & 0x7F) == 0x7F, q & 0xFE, q)          # never the E4M3FN NaN
            w = q.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
            part = tl.dot(x, tl.trans(w))
            sc = tl.load(s_ptr + (offs_n // SB) * stride_sn + k0 // SB, mask=mask_n, other=0.0)
            acc += part * sc[None, :]
        tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(tl.bfloat16),
                 mask=mask_m[:, None] & mask_n[None, :])


def fp8_block_linear(x: torch.Tensor, lin) -> torch.Tensor:
    """``F.linear(x, W)`` for a block-scaled E4M3 PackedLinear (speclab/compact.py, kind
    fp8), reading the bytes directly; a nested drafter's dropped mantissa bits are masked
    (or set to their midpoint) in registers. FP32 sums per 128-column block, scaled."""
    rows, cols = lin.out_features, lin.in_features
    lead = x.shape[:-1]
    x2 = x.reshape(-1, cols)
    if x2.dtype != torch.bfloat16 or x2.stride(-1) != 1:
        x2 = x2.to(torch.bfloat16).contiguous()
    m = x2.shape[0]
    out = torch.empty((m, rows), dtype=torch.bfloat16, device=x2.device)
    if m:
        nest = getattr(lin, "nest", None) or {"keep": 0xFF, "mid": 0}
        bm = 16 if m <= 16 else 32 if m <= 32 else 64
        grid = (triton.cdiv(rows, 64), triton.cdiv(m, bm))
        _fp8blk_kernel[grid](x2, lin.q, lin.fp8_scale, out, m, rows, cols, x2.stride(0),
                             lin.q.stride(0), lin.fp8_scale.stride(0), out.stride(0),
                             KEEP=nest["keep"], MID=nest["mid"], BLOCK_M=bm, BLOCK_N=64, BLOCK_K=128,
                             SB=128, num_warps=4, num_stages=3)
    if lin.bias is not None:
        out = out + lin.bias
    return out.reshape(*lead, rows)
