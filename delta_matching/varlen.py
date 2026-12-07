"""Route A (Sequence-level Block-Aligned Packing) varlen metadata, packing helpers,
and Triton quantizers / K-centering for Hopper SM90.

Data contract:
  - Each sequence b is padded at its tail to a multiple of ALIGN:
      D == 128 -> ALIGN = 128  (scale blocks: Q/dO = 128, K/V = 64)
      D == 256 -> ALIGN = 128  (scale blocks: Q/dO =  64, K/V = 32)
  - Packed 3-D tensors:
      Q, O, dO: (TotalPaddedTokens, H, D)
      K, V:     (TotalPaddedTokens, Hk, D)
  - Metadata tensors:
      cu_seqlens_padded: int32 [B + 1], cumulative padded token offsets
      seqlens_actual:    int32 [B],     valid token counts (0 <= actual <= padded)
      cu_padded_sq:      int64 [B + 1], cumulative squared padded lengths
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from . import producers as _producers
from .constants import _TL_TINY, _TL_INV_E4M3_MAX, _TL_E4M3_MAX
from .core import blocks as _blocks
from .twins import twin_pi

E4M3_MAX = tl.constexpr(448.0)
VARLEN_FUSED_TWIN = os.environ.get("DM_VARLEN_FUSED_TWIN", "1") == "1"
_varlen_twin_checked: set = set()


def _selfcheck_varlen_twin(key, x8: torch.Tensor, x8t: torch.Tensor) -> None:
    """Verify fused SIGMA-row twin matches twin_pi once per (kernel, D, blk) toolchain signature."""
    if not _producers.SELFCHECK or key in _varlen_twin_checked or torch.cuda.is_current_stream_capturing():
        return
    ref = twin_pi(x8)
    if not torch.equal(ref.view(torch.uint8), x8t.view(torch.uint8)):
        raise RuntimeError(
            f"[varlen] SELF-CHECK FAILED for {key}: fused SIGMA twin mismatch on this toolchain; "
            "set DM_VARLEN_FUSED_TWIN=0"
        )
    _varlen_twin_checked.add(key)


def varlen_align(head_dim: int) -> int:
    """Return Route-A sequence tail alignment for a given head dimension."""
    if head_dim == 128:
        return 128
    if head_dim == 256:
        return 128
    raise ValueError(f"delta_matching: head_dim must be 128 or 256 (got {head_dim})")


def make_varlen_metadata(
    seqlens_actual: torch.Tensor, align: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Route-A metadata: (cu_seqlens_padded [int32], seqlens_actual [int32], cu_padded_sq [int64])."""
    if not isinstance(seqlens_actual, torch.Tensor) or seqlens_actual.dtype != torch.int32 or seqlens_actual.dim() != 1:
        raise TypeError("delta_matching: seqlens_actual must be a 1-D int32 tensor")
    if align <= 0:
        raise ValueError(f"delta_matching: align must be positive (got {align})")
    seqlens_actual = seqlens_actual.contiguous()
    if seqlens_actual.numel() > 0 and bool(torch.any(seqlens_actual < 0)):
        raise ValueError("delta_matching: seqlens_actual must be non-negative")
    padded = ((seqlens_actual.to(torch.int64) + (align - 1)) // align) * align
    B = padded.numel()
    dev = seqlens_actual.device
    cu = torch.zeros((B + 1,), device=dev, dtype=torch.int32)
    sq = torch.zeros((B + 1,), device=dev, dtype=torch.int64)
    if B > 0:
        cu_i64 = torch.cumsum(padded, dim=0)
        if int(cu_i64[-1]) > 0x7FFFFFFF:
            raise OverflowError("delta_matching: total padded tokens exceed int32 range")
        cu[1:] = cu_i64.to(torch.int32)
        sq[1:] = torch.cumsum(padded * padded, dim=0)
    return cu, seqlens_actual, sq


def pack_varlen_sequences(q, k, v, seqlens_actual=None, align: int | None = None, layout: str = "bhnd"):
    """Pack per-sequence tensors into Route-A block-aligned 3-D tensors (TotalPaddedTokens, H, D).

    Accepts either:
      - 4-D tensors q, k, v in (B, H, N, D) when layout="bhnd" (default) or (B, N, H, D) when layout="bnhd",
        together with 1-D int32 `seqlens_actual`; OR
      - sequences (list/tuple) of 3-D tensors [(S_b, H, D), ...] (with optional `seqlens_actual`).

    All tail pad regions [actual_len[b], padded_len[b]) are strictly zeroed.
    Returns (qp, kp, vp, cu_seqlens_padded, seqlens_actual, cu_padded_sq).
    """
    if isinstance(q, (list, tuple)):
        if not (isinstance(k, (list, tuple)) and isinstance(v, (list, tuple))):
            raise TypeError("delta_matching: q, k, v must all be tensors or all be lists of 3-D tensors")
        B = len(q)
        if len(k) != B or len(v) != B or B == 0:
            raise ValueError("delta_matching: q, k, v lists must be non-empty and have the same length")
        dev, dtype = q[0].device, q[0].dtype
        H, D = q[0].shape[1], q[0].shape[2]
        Hk = k[0].shape[1]
        lens = [int(t.shape[0]) for t in q]
        for b in range(B):
            if q[b].dim() != 3 or k[b].dim() != 3 or v[b].dim() != 3:
                raise ValueError("delta_matching: each sequence tensor must be 3-D (S_b, H, D)")
            if q[b].shape[1:] != (H, D) or k[b].shape != (lens[b], Hk, D) or v[b].shape != (lens[b], Hk, D):
                raise ValueError("delta_matching: mismatched sequence shapes in list input")
        if seqlens_actual is None:
            actual_t = torch.tensor(lens, device=dev, dtype=torch.int32)
        else:
            actual_t = seqlens_actual.to(device=dev, dtype=torch.int32).contiguous()
            if actual_t.tolist() != lens:
                raise ValueError("delta_matching: seqlens_actual does not match list tensor lengths")
        align_val = varlen_align(D) if align is None else int(align)
        cu, actual, sq = make_varlen_metadata(actual_t, align_val)
        total = int(cu[-1])
        qp = torch.zeros((total, H, D), device=dev, dtype=dtype)
        kp = torch.zeros((total, Hk, D), device=dev, dtype=k[0].dtype)
        vp = torch.zeros((total, Hk, D), device=dev, dtype=v[0].dtype)
        for b, (start, n) in enumerate(zip(cu[:-1].tolist(), lens)):
            if n > 0:
                qp[start:start + n] = q[b]
                kp[start:start + n] = k[b]
                vp[start:start + n] = v[b]
        return qp, kp, vp, cu, actual, sq

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("delta_matching: q, k, and v must be 4-D tensors")
    if seqlens_actual is None:
        raise ValueError("delta_matching: seqlens_actual is required for 4-D inputs")
    if layout == "bhnd":
        B, H, N, D = q.shape
        Hk = k.shape[1]
        if k.shape != (B, Hk, N, D) or v.shape != (B, Hk, N, D):
            raise ValueError("delta_matching: q, k, and v must have matching (B, *, N, D) shapes")
    elif layout == "bnhd":
        B, N, H, D = q.shape
        Hk = k.shape[2]
        if k.shape != (B, N, Hk, D) or v.shape != (B, N, Hk, D):
            raise ValueError("delta_matching: q, k, and v must have matching (B, N, *, D) shapes")
    else:
        raise ValueError(f"delta_matching: layout must be 'bhnd' or 'bnhd' (got {layout!r})")

    align_val = varlen_align(D) if align is None else int(align)
    actual_t = seqlens_actual.to(device=q.device, dtype=torch.int32).contiguous()
    if actual_t.numel() != B:
        raise ValueError(f"delta_matching: seqlens_actual length ({actual_t.numel()}) must match batch size ({B})")
    if B > 0 and int(actual_t.max()) > N:
        raise ValueError(f"delta_matching: seqlens_actual max ({int(actual_t.max())}) exceeds N ({N})")
    cu, actual, sq = make_varlen_metadata(actual_t, align_val)
    total = int(cu[-1])
    qp = torch.zeros((total, H, D), device=q.device, dtype=q.dtype)
    kp = torch.zeros((total, Hk, D), device=k.device, dtype=k.dtype)
    vp = torch.zeros((total, Hk, D), device=v.device, dtype=v.dtype)
    for b, (start, n) in enumerate(zip(cu[:-1].tolist(), actual.tolist())):
        if n > 0:
            if layout == "bhnd":
                qp[start:start + n] = q[b, :, :n].transpose(0, 1)
                kp[start:start + n] = k[b, :, :n].transpose(0, 1)
                vp[start:start + n] = v[b, :, :n].transpose(0, 1)
            else:
                qp[start:start + n] = q[b, :n]
                kp[start:start + n] = k[b, :n]
                vp[start:start + n] = v[b, :n]
    return qp, kp, vp, cu, actual, sq


def unpack_varlen_tensor(
    x: torch.Tensor, cu_seqlens_padded: torch.Tensor, seqlens_actual: torch.Tensor
) -> list[torch.Tensor]:
    """Slice a packed (TotalPaddedTokens, H, D) tensor into per-sequence valid views [(actual_b, H, D), ...]."""
    if x.dim() != 3:
        raise ValueError(f"delta_matching: expected 3-D packed tensor (TotalPaddedTokens, H, D), got {x.dim()}-D")
    return [
        x[start:start + n]
        for start, n in zip(cu_seqlens_padded[:-1].tolist(), seqlens_actual.tolist())
    ]


# ----------------------------------------------------------------------------- Triton K-Centering (Varlen)
@triton.jit
def _kmean_varlen_partial_kernel(
    K,        # (T_src, Hk, D) bf16 with strides (skn, skh, skd)
    CU_PAD,   # int32 [B + 1]
    CU_SRC,   # int32 [B] or [B + 1] (source token start offsets; equals CU_PAD in packed mode)
    ACTUAL,   # int32 [B]
    KP,       # fp32 [Hk, total_chunks, D] contiguous
    B, total_chunks,
    skn, skh, skd,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """KP[h, pid_c, d] = sum of K[seq, 64j:64j+64, d] over valid tokens (masked last chunk).
    1-D chunk grid over T_pad // 64 (O(T) memory & launches, bitwise identical to serial)."""
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)
    tok0 = pid_c * 64

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU_PAD + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    pad_start = tl.load(CU_PAD + b)
    actual = tl.load(ACTUAL + b)
    n = tok0 - pad_start
    if n >= actual:
        return
    src_start = tl.load(CU_SRC + b)
    rd = pid_d * BD + tl.arange(0, BD)
    rn = n + tl.arange(0, 64)
    mask_n = rn < actual
    off = (
        (src_start.to(tl.int64) + rn.to(tl.int64))[:, None] * skn
        + pid_h.to(tl.int64) * skh
        + rd.to(tl.int64)[None, :] * skd
    )
    x = tl.load(K + off, mask=mask_n[:, None], other=0.0).to(tl.float32)
    s = tl.sum(x, axis=0)
    tl.store(KP + (pid_h.to(tl.int64) * total_chunks + pid_c) * D + rd, s)


@triton.jit
def _kmean_varlen_fold_kernel(
    KP,       # fp32 [Hk, total_chunks, D] contiguous
    CU_PAD,   # int32 [B + 1]
    ACTUAL,   # int32 [B]
    KM,       # fp32 [B, Hk, D] contiguous
    Hk, total_chunks,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """KM[bh, d] = (((0 + s_0) + s_1) + ...) / actual, same chunk order as the serial kernel."""
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // Hk
    h = pid_bh % Hk
    actual = tl.load(ACTUAL + b)
    rd = pid_d * BD + tl.arange(0, BD)
    acc = tl.zeros([BD], dtype=tl.float32)
    if actual > 0:
        c0 = tl.load(CU_PAD + b) // 64
        n = 0
        j = 0
        while n < actual:
            acc += tl.load(KP + (h.to(tl.int64) * total_chunks + c0 + j) * D + rd)
            j += 1
            n += 64
        acc = acc / actual.to(tl.float32)
    tl.store(KM + pid_bh.to(tl.int64) * D + rd, acc)


@triton.jit
def _kmean_varlen_serial_kernel(
    K,        # (T_src, Hk, D) bf16 with strides (skn, skh, skd)
    CU_SRC,   # int32 [B] or [B + 1]
    ACTUAL,   # int32 [B]
    KM,       # fp32 [B, Hk, D] contiguous
    Hk,
    skn, skh, skd,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """One program per (seq*head, D-chunk): serial 64-row walk, bitwise the split path."""
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // Hk
    h = pid_bh % Hk
    start = tl.load(CU_SRC + b)
    actual = tl.load(ACTUAL + b)
    rd = pid_d * BD + tl.arange(0, BD)
    acc = tl.zeros([BD], dtype=tl.float32)
    if actual > 0:
        n = 0
        while n < actual:
            rn = n + tl.arange(0, 64)
            mask_n = rn < actual
            off = (
                (start.to(tl.int64) + rn.to(tl.int64))[:, None] * skn
                + h.to(tl.int64) * skh
                + rd.to(tl.int64)[None, :] * skd
            )
            x = tl.load(K + off, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(x, axis=0)
            n += 64
        acc = acc / actual.to(tl.float32)
    tl.store(KM + pid_bh.to(tl.int64) * D + rd, acc)


def kmean_varlen(
    k: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    cu_seqlens_src: torch.Tensor | None = None,
    total_padded: int | None = None,
) -> torch.Tensor:
    """Compute per-sequence, per-head FP32 mean of K over valid tokens only.
    k: (T_src, Hk, D) bf16 CUDA -> KM: (B, Hk, D) fp32 contiguous.
    Short sequences (avg padded length <= 512): one serial launch.
    Longer: 1-D parallel per-64-row partials (O(T) workspace) plus a serial fold
    in the original chunk order (bitwise the serial kernel)."""
    if k.dim() != 3:
        raise ValueError(f"delta_matching: packed K must be 3-D (T, Hk, D), got {k.dim()}-D")
    T_src, Hk, D = k.shape
    B = seqlens_actual.shape[0]
    T_pad = T_src if total_padded is None else int(total_padded)
    cu_src = cu_seqlens_padded if cu_seqlens_src is None else cu_seqlens_src
    km = torch.zeros((B, Hk, D), device=k.device, dtype=torch.float32)
    if B == 0 or Hk == 0 or T_src == 0 or T_pad == 0:
        return km
    BD = 64 if D % 64 == 0 else D
    avg = T_pad // max(B, 1)
    if avg <= 512 or (T_pad % 64 != 0):
        _kmean_varlen_serial_kernel[(B * Hk, D // BD)](
            k, cu_src, seqlens_actual, km,
            Hk, k.stride(0), k.stride(1), k.stride(2),
            D=D, BD=BD,
        )
        return km
    total_chunks = T_pad // 64
    kp = torch.empty((Hk, total_chunks, D), device=k.device, dtype=torch.float32)
    _kmean_varlen_partial_kernel[(total_chunks, Hk, D // BD)](
        k, cu_seqlens_padded, cu_src, seqlens_actual, kp,
        B, total_chunks, k.stride(0), k.stride(1), k.stride(2),
        D=D, BD=BD,
    )
    _kmean_varlen_fold_kernel[(B * Hk, D // BD)](
        kp, cu_seqlens_padded, seqlens_actual, km,
        Hk, total_chunks,
        D=D, BD=BD, num_warps=1,
    )
    return km


# ----------------------------------------------------------------------------- Triton Varlen Q / K / V Quantizers
@triton.jit
def _quant_varlen_kernel(
    X,        # (T_src, H, D) bf16 with strides (sxn, sxh, sxd)
    KM,       # (B, H, D) fp32 contiguous (used only when MODE == 1)
    CU,       # int32 [B + 1] (padded offsets)
    CU_SRC,   # int32 [B] or [B + 1] (source token start offsets; equals CU in packed mode)
    ACTUAL,   # int32 [B]
    X8,       # (H, T, D) e4m3 contiguous
    X8S,      # (H, T // BLK) fp32 contiguous
    X8T,      # (H, D, T) e4m3 contiguous (plain transpose, used when WANT_T8)
    T, B, H,
    sxn, sxh, sxd,
    SM: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    MODE: tl.constexpr,
    WANT_T8: tl.constexpr = False,
):
    """Sequence-local block-aligned quantizer matching quant._quant_kernel arithmetic bitwise.
    MODE 0: Q (x * SM), MODE 1: K (x - KM, pad forced back to 0.0), MODE 2: V (plain).
    Pad rows [actual_len[b], padded_len[b]) are strictly forced to 0.0 before absmax/quantization."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BLK

    # Locate unique sequence b with CU[b] <= tok0 < CU[b + 1] (handles empty sequences cleanly).
    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    src_start = tl.load(CU_SRC + b)
    seq_actual = tl.load(ACTUAL + b)

    rm = tok0 + tl.arange(0, BLK)
    rd = tl.arange(0, D)
    local_m = rm - seq_start
    valid = local_m < seq_actual
    rm_src = src_start + local_m
    xin = (
        rm_src.to(tl.int64)[:, None] * sxn
        + pid_h.to(tl.int64) * sxh
        + rd.to(tl.int64)[None, :] * sxd
    )
    x = tl.load(X + xin, mask=valid[:, None], other=0.0).to(tl.float32)

    if MODE == 0:
        x = x * SM
    if MODE == 1:
        km = tl.load(KM + (b.to(tl.int64) * H + pid_h) * D + rd)
        # Explicitly force pad rows back to 0.0 so -km cannot corrupt tail block's fp32 scale.
        x = tl.where(valid[:, None], x - km[None, :], 0.0)

    amax = tl.max(tl.abs(x))
    s = tl.maximum(amax, 1e-30) / E4M3_MAX
    tl.store(X8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, s)
    q = tl.math.div_rn(x, tl.full([1, 1], 1.0, tl.float32) * s)
    q = tl.minimum(tl.maximum(q, -E4M3_MAX), E4M3_MAX)
    q8 = q.to(tl.float8e4nv)
    base = pid_h.to(tl.int64) * T * D + rm.to(tl.int64)[:, None] * D + rd[None, :]
    tl.store(X8 + base, q8)
    if WANT_T8:
        t8_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[:, None] * T + rm[None, :]
        tl.store(X8T + t8_off, tl.trans(q8))


@triton.jit
def _quant_kv_varlen_kernel(
    K,        # (T_src, Hk, D) bf16 with strides (skn, skh, skd)
    V,        # (T_src, Hk, D) bf16 with strides (svn, svh, svd)
    KM,       # (B, Hk, D) fp32 contiguous
    CU,       # int32 [B + 1] (padded offsets)
    CU_SRC,   # int32 [B] or [B + 1] (source token start offsets)
    ACTUAL,   # int32 [B]
    K8,       # (Hk, T, D) e4m3 contiguous
    K8S,      # (Hk, T // BLK) fp32 contiguous
    K8T,      # (Hk, D, T) e4m3 contiguous (plain transpose; used when WANT_KT)
    V8,       # (Hk, T, D) e4m3 contiguous
    V8S,      # (Hk, T // BLK) fp32 contiguous
    T, B, H,
    skn, skh, skd,
    svn, svh, svd,
    BLK: tl.constexpr,
    D: tl.constexpr,
    WANT_KT: tl.constexpr = True,
):
    """Fused K+V quantizer: same locate, K centered with pad forced to 0.0, V plain."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BLK

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    seq_actual = tl.load(ACTUAL + b)

    rm = tok0 + tl.arange(0, BLK)
    rd = tl.arange(0, D)
    base = pid_h.to(tl.int64) * T * D + rm.to(tl.int64)[:, None] * D + rd[None, :]
    if tok0 - seq_start >= seq_actual:
        # Pure pad block: skip K/V/KM loads and quantization math, write strict zeros + floor scale.
        floor_s = tl.full([], 1e-30, tl.float32) / E4M3_MAX
        tl.store(K8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, floor_s)
        tl.store(V8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, floor_s)
        z8 = tl.zeros([BLK, D], dtype=tl.float8e4nv)
        tl.store(K8 + base, z8)
        tl.store(V8 + base, z8)
        if WANT_KT:
            t8_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[:, None] * T + rm[None, :]
            tl.store(K8T + t8_off, tl.zeros([D, BLK], dtype=tl.float8e4nv))
        return

    src_start = tl.load(CU_SRC + b)
    local_m = rm - seq_start
    valid = local_m < seq_actual
    rm_src = src_start + local_m
    km = tl.load(KM + (b.to(tl.int64) * H + pid_h) * D + rd)

    kin = (
        rm_src.to(tl.int64)[:, None] * skn
        + pid_h.to(tl.int64) * skh
        + rd.to(tl.int64)[None, :] * skd
    )
    x = tl.load(K + kin, mask=valid[:, None], other=0.0).to(tl.float32)
    x = tl.where(valid[:, None], x - km[None, :], 0.0)
    amax = tl.max(tl.abs(x))
    s = tl.maximum(amax, 1e-30) / E4M3_MAX
    tl.store(K8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, s)
    q = tl.math.div_rn(x, tl.full([1, 1], 1.0, tl.float32) * s)
    q = tl.minimum(tl.maximum(q, -E4M3_MAX), E4M3_MAX)
    q8 = q.to(tl.float8e4nv)
    tl.store(K8 + base, q8)
    if WANT_KT:
        t8_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[:, None] * T + rm[None, :]
        tl.store(K8T + t8_off, tl.trans(q8))

    vin = (
        rm_src.to(tl.int64)[:, None] * svn
        + pid_h.to(tl.int64) * svh
        + rd.to(tl.int64)[None, :] * svd
    )
    x = tl.load(V + vin, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x))
    s = tl.maximum(amax, 1e-30) / E4M3_MAX
    tl.store(V8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, s)
    q = tl.math.div_rn(x, tl.full([1, 1], 1.0, tl.float32) * s)
    q = tl.minimum(tl.maximum(q, -E4M3_MAX), E4M3_MAX)
    q8 = q.to(tl.float8e4nv)
    tl.store(V8 + base, q8)


@triton.jit
def _quant_q_varlen_sigma64_kernel(
    X,        # (T_src, H, D) bf16 with strides (sxn, sxh, sxd)
    CU,       # int32 [B + 1] (padded offsets)
    CU_SRC,   # int32 [B] or [B + 1] (source token start offsets)
    ACTUAL,   # int32 [B]
    X8,       # (H, T, D) e4m3 contiguous
    X8S,      # (H, T // BLK) fp32 contiguous
    X8T,      # (H, D, T) e4m3 contiguous, pi-ordered
    T, B,
    sxn, sxh, sxd,
    SM: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
):
    """Single-load SIGMA-row-ordered Q quantizer + coalesced pi-ordered twin store.
    Loads rows in SIGMA[c] order inside 64-row chunks so BOTH X8 (row-major along D)
    and X8T (transposed along contiguous c) use 100% coalesced 16-B vector stores while
    avoiding the [128, 128] tl.trans two-store hazard."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BLK

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    seq_actual = tl.load(ACTUAL + b)

    c64 = tl.arange(0, 64)
    m_perm64 = (c64 & 1) | ((c64 & 2) << 2) | ((c64 & 12) >> 1) | (c64 & -16)
    rd = tl.arange(0, D)
    base_h = pid_h.to(tl.int64) * T * D

    if tok0 - seq_start >= seq_actual:
        floor_s = tl.full([], 1e-30, tl.float32) / E4M3_MAX
        tl.store(X8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, floor_s)
        z8 = tl.zeros([64, D], dtype=tl.float8e4nv)
        z8t = tl.zeros([D, 64], dtype=tl.float8e4nv)
        for m_sub in tl.static_range(BLK // 64):
            rc = tok0 + m_sub * 64 + c64
            tl.store(X8 + base_h + rc.to(tl.int64)[:, None] * D + rd[None, :], z8)
            tl.store(X8T + base_h + rd.to(tl.int64)[:, None] * T + rc[None, :], z8t)
        return

    src_start = tl.load(CU_SRC + b)
    h_in = pid_h.to(tl.int64) * sxh

    if BLK == 64:
        rm = tok0 + m_perm64
        rc = tok0 + c64
        local_m = rm - seq_start
        valid = local_m < seq_actual
        xin = (src_start + local_m).to(tl.int64)[:, None] * sxn + h_in + rd.to(tl.int64)[None, :] * sxd
        x = tl.load(X + xin, mask=valid[:, None], other=0.0).to(tl.float32) * SM
        amax = tl.max(tl.abs(x))
        s = tl.maximum(amax, 1e-30) / E4M3_MAX
        tl.store(X8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, s)
        q = tl.math.div_rn(x, tl.full([1, 1], 1.0, tl.float32) * s)
        q8 = tl.minimum(tl.maximum(q, -E4M3_MAX), E4M3_MAX).to(tl.float8e4nv)
        tl.store(X8 + base_h + rm.to(tl.int64)[:, None] * D + rd[None, :], q8)
        tl.store(X8T + base_h + rd.to(tl.int64)[:, None] * T + rc[None, :], tl.trans(q8))
    else:
        rm0 = tok0 + m_perm64
        rc0 = tok0 + c64
        loc0 = rm0 - seq_start
        v0 = loc0 < seq_actual
        xin0 = (src_start + loc0).to(tl.int64)[:, None] * sxn + h_in + rd.to(tl.int64)[None, :] * sxd
        x0 = tl.load(X + xin0, mask=v0[:, None], other=0.0).to(tl.float32) * SM

        rm1 = tok0 + 64 + m_perm64
        rc1 = tok0 + 64 + c64
        loc1 = rm1 - seq_start
        v1 = loc1 < seq_actual
        xin1 = (src_start + loc1).to(tl.int64)[:, None] * sxn + h_in + rd.to(tl.int64)[None, :] * sxd
        x1 = tl.load(X + xin1, mask=v1[:, None], other=0.0).to(tl.float32) * SM

        amax = tl.maximum(tl.max(tl.abs(x0)), tl.max(tl.abs(x1)))
        s = tl.maximum(amax, 1e-30) / E4M3_MAX
        tl.store(X8S + pid_h.to(tl.int64) * (T // BLK) + pid_m, s)
        sv = tl.full([1, 1], 1.0, tl.float32) * s

        q0 = tl.minimum(tl.maximum(tl.math.div_rn(x0, sv), -E4M3_MAX), E4M3_MAX).to(tl.float8e4nv)
        tl.store(X8 + base_h + rm0.to(tl.int64)[:, None] * D + rd[None, :], q0)
        tl.store(X8T + base_h + rd.to(tl.int64)[:, None] * T + rc0[None, :], tl.trans(q0))

        q1 = tl.minimum(tl.maximum(tl.math.div_rn(x1, sv), -E4M3_MAX), E4M3_MAX).to(tl.float8e4nv)
        tl.store(X8 + base_h + rm1.to(tl.int64)[:, None] * D + rd[None, :], q1)
        tl.store(X8T + base_h + rd.to(tl.int64)[:, None] * T + rc1[None, :], tl.trans(q1))


@triton.jit
def _quant_q_varlen_twin_kernel(
    X,        # (T_src, H, D) bf16 with strides (sxn, sxh, sxd)
    CU,       # int32 [B + 1] (padded offsets)
    CU_SRC,   # int32 [B] or [B + 1] (source token start offsets)
    ACTUAL,   # int32 [B]
    X8,       # (H, T, D) e4m3 contiguous
    X8S,      # (H, T // BLK) fp32 contiguous
    X8T,      # (H, D, T) e4m3 contiguous, pi-ordered
    T, B,
    sxn, sxh, sxd,
    SM: tl.constexpr,
    BLK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WANT_T8: tl.constexpr,
    TWIN_MODE: tl.constexpr = 2,
):
    """Fused Q quantizer + pi-ordered twin (used when DM_FUSED_TWIN=1)."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BLK

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    src_start = tl.load(CU_SRC + b)
    seq_actual = tl.load(ACTUAL + b)

    rm_full = tok0 + tl.arange(0, BLK)
    local_full = rm_full - seq_start
    valid_full = local_full < seq_actual
    rm_src_full = src_start + local_full
    xin_row_full = rm_src_full.to(tl.int64)[:, None] * sxn + pid_h.to(tl.int64) * sxh

    amax = tl.zeros([1], dtype=tl.float32)
    for c in tl.static_range(D // BD):
        rd = c * BD + tl.arange(0, BD)
        x = tl.load(X + xin_row_full + rd.to(tl.int64)[None, :] * sxd, mask=valid_full[:, None], other=0.0).to(tl.float32)
        x = x * SM
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    s = tl.maximum(amax, 1e-30) / E4M3_MAX
    tl.store(X8S + pid_h.to(tl.int64) * (T // BLK) + pid_m + tl.arange(0, 1), s)
    sv = tl.reshape(s, (1, 1))
    # Emit [64, BD] chunks so two-store fused twin avoids the ptxas 12.8 [128, 64] hazard.
    for m_sub in tl.static_range(BLK // 64):
        rm = tok0 + m_sub * 64 + tl.arange(0, 64)
        local_m = rm - seq_start
        valid = local_m < seq_actual
        rm_src = src_start + local_m
        xin_row = rm_src.to(tl.int64)[:, None] * sxn + pid_h.to(tl.int64) * sxh
        base = pid_h.to(tl.int64) * T * D + rm.to(tl.int64)[:, None] * D
        pos = (rm & -16) | ((rm & 6) << 1) | ((rm & 8) >> 2) | (rm & 1)
        for c in tl.static_range(D // BD):
            rd = c * BD + tl.arange(0, BD)
            x = tl.load(X + xin_row + rd.to(tl.int64)[None, :] * sxd, mask=valid[:, None], other=0.0).to(tl.float32)
            x = x * SM
            q = tl.math.div_rn(x, tl.broadcast_to(sv, (64, BD)))
            q = tl.minimum(tl.maximum(q, -E4M3_MAX), E4M3_MAX)
            q8 = q.to(tl.float8e4nv)
            tl.store(X8 + base + rd[None, :], q8)
            if WANT_T8:
                if TWIN_MODE == 1:
                    t8_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[:, None] * T + pos[None, :]
                    tl.store(X8T + t8_off, tl.trans(q8))
                else:
                    t8_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[None, :] * T + pos[:, None]
                    tl.store(X8T + t8_off, q8)


def _check_varlen_meta(
    cu_seqlens_padded: torch.Tensor, seqlens_actual: torch.Tensor, T: int, device: torch.device, blk: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if cu_seqlens_padded.dtype != torch.int32 or seqlens_actual.dtype != torch.int32:
        raise TypeError("delta_matching: cu_seqlens_padded and seqlens_actual must be int32")
    if cu_seqlens_padded.dim() != 1 or seqlens_actual.dim() != 1:
        raise ValueError("delta_matching: cu_seqlens_padded and seqlens_actual must be 1-D tensors")
    B = seqlens_actual.shape[0]
    if cu_seqlens_padded.shape[0] != B + 1:
        raise ValueError("delta_matching: cu_seqlens_padded must have shape [B + 1]")
    if cu_seqlens_padded.device != device or seqlens_actual.device != device:
        raise ValueError("delta_matching: metadata tensors must be on the same device as input tensors")
    if T % blk != 0:
        raise ValueError(f"delta_matching: TotalPaddedTokens ({T}) must be a multiple of block size ({blk})")
    return cu_seqlens_padded.contiguous(), seqlens_actual.contiguous(), B


def quant_q_varlen(
    q: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    blk: int | None = None,
    want_twin: bool = True,
    cu_seqlens_src: torch.Tensor | None = None,
    total_padded: int | None = None,
):
    """Quantize packed or unpadded Q (T_src, H, D) bf16 -> (Q8 [H, T_pad, D], Q8s [H, T_pad//blk], Qt [H, D, T_pad] | None)."""
    T_src, H, D = q.shape
    T = T_src if total_padded is None else int(total_padded)
    blk_q = _blocks(D)[0] if blk is None else int(blk)
    cu, actual, B = _check_varlen_meta(cu_seqlens_padded, seqlens_actual, T, q.device, blk_q)
    cu_src = cu if cu_seqlens_src is None else cu_seqlens_src.contiguous()
    dev = q.device
    Q8 = torch.empty((H, T, D), device=dev, dtype=torch.float8_e4m3fn)
    Q8s = torch.empty((H, T // blk_q), device=dev, dtype=torch.float32)
    if T == 0:
        Qt = torch.empty((H, D, 0), device=dev, dtype=torch.float8_e4m3fn) if want_twin else None
        return Q8, Q8s, Qt

    sm = D ** -0.5
    if want_twin and VARLEN_FUSED_TWIN and blk_q in (64, 128):
        Qt = torch.empty((H, D, T), device=dev, dtype=torch.float8_e4m3fn)
        _quant_q_varlen_sigma64_kernel[(T // blk_q, H)](
            q, cu, cu_src, actual, Q8, Q8s, Qt, T, B,
            q.stride(0), q.stride(1), q.stride(2),
            SM=sm, BLK=blk_q, D=D,
            num_warps=16,
        )
        _selfcheck_varlen_twin(("quant_q_varlen_s64", D, blk_q), Q8, Qt)
        return Q8, Q8s, Qt

    fused = want_twin and _producers.FUSED_TWIN
    if fused:
        Qt = torch.empty((H, D, T), device=dev, dtype=torch.float8_e4m3fn)
        _quant_q_varlen_twin_kernel[(T // blk_q, H)](
            q, cu, cu_src, actual, Q8, Q8s, Qt, T, B,
            q.stride(0), q.stride(1), q.stride(2),
            SM=sm, BLK=blk_q, D=D, BD=64, WANT_T8=True, TWIN_MODE=_producers.TWIN_MODE,
            num_warps=8,
        )
        if not torch.cuda.is_current_stream_capturing():
            _producers._selfcheck_twin(("quant_q_varlen", H, T, D, blk_q, _producers.TWIN_MODE), Q8, Qt)
        return Q8, Q8s, Qt

    _quant_varlen_kernel[(T // blk_q, H)](
        q, Q8s, cu, cu_src, actual, Q8, Q8s, Q8, T, B, H,
        q.stride(0), q.stride(1), q.stride(2),
        SM=sm, BLK=blk_q, D=D, MODE=0, WANT_T8=False,
        num_warps=16 if blk_q * D >= 16384 else 8,
    )
    Qt = twin_pi(Q8) if want_twin else None
    return Q8, Q8s, Qt


def quant_kv_varlen(
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    blk_k: int | None = None,
    cu_seqlens_src: torch.Tensor | None = None,
    total_padded: int | None = None,
    want_kt: bool = True,
):
    """Center K per sequence over valid tokens only, force pad to 0.0, and quantize K, V.
    k, v: (T_src, Hk, D) bf16 -> (K8 [Hk, T_pad, D], K8s [Hk, T_pad//blk_k], kTt [Hk, D, T_pad] | None, V8 [Hk, T_pad, D], V8s [Hk, T_pad//blk_k])."""
    T_src, Hk, D = k.shape
    if v.shape != (T_src, Hk, D):
        raise ValueError(f"delta_matching: K and V shapes must match (got {k.shape} vs {v.shape})")
    T = T_src if total_padded is None else int(total_padded)
    bk = _blocks(D)[1] if blk_k is None else int(blk_k)
    cu, actual, B = _check_varlen_meta(cu_seqlens_padded, seqlens_actual, T, k.device, bk)
    cu_src = cu if cu_seqlens_src is None else cu_seqlens_src.contiguous()
    dev = k.device
    K8 = torch.empty((Hk, T, D), device=dev, dtype=torch.float8_e4m3fn)
    K8s = torch.empty((Hk, T // bk), device=dev, dtype=torch.float32)
    kTt = torch.empty((Hk, D, T), device=dev, dtype=torch.float8_e4m3fn) if want_kt else None
    V8 = torch.empty((Hk, T, D), device=dev, dtype=torch.float8_e4m3fn)
    V8s = torch.empty((Hk, T // bk), device=dev, dtype=torch.float32)
    if T == 0:
        return K8, K8s, kTt, V8, V8s

    km = kmean_varlen(k, cu, actual, cu_seqlens_src=cu_src, total_padded=T)
    _quant_kv_varlen_kernel[(T // bk, Hk)](
        k, v, km, cu, cu_src, actual, K8, K8s, kTt if want_kt else K8, V8, V8s, T, B, Hk,
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        BLK=bk, D=D, WANT_KT=want_kt,
        num_warps=8,
    )
    return K8, K8s, kTt, V8, V8s


def quant_qkv_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    want_qt: bool = True,
    blocks: tuple[int, int] | None = None,
    cu_seqlens_src: torch.Tensor | None = None,
    total_padded: int | None = None,
    want_kt: bool = True,
):
    """Quantize packed or unpadded Q, K, V tensors in single-launch Triton kernels.
    q: (T_src, H, D), k/v: (T_src, Hk, D) bf16 CUDA.
    Returns (Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt)."""
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("delta_matching: packed q, k, v must be 3-D tensors (TotalPaddedTokens, H, D)")
    if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or k.shape != v.shape:
        raise ValueError("delta_matching: packed q, k, v must have matching token and head_dim dimensions")
    blk_q, blk_k = blocks if blocks is not None else _blocks(q.shape[-1])
    with torch.cuda.device(q.device):
        Q8, Q8s, Qt = quant_q_varlen(
            q, cu_seqlens_padded, seqlens_actual, blk=blk_q, want_twin=want_qt,
            cu_seqlens_src=cu_seqlens_src, total_padded=total_padded,
        )
        K8, K8s, kTt, V8, V8s = quant_kv_varlen(
            k, v, cu_seqlens_padded, seqlens_actual, blk_k=blk_k,
            cu_seqlens_src=cu_seqlens_src, total_padded=total_padded, want_kt=want_kt,
        )
    return Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt


def quantize_packed_qkv(q, k, v, cu_seqlens_padded, seqlens_actual, D=None):
    """Alias for quant_qkv_varlen preserving compatibility with earlier draft callers."""
    d = q.shape[-1] if D is None else int(D)
    return quant_qkv_varlen(q, k, v, cu_seqlens_padded, seqlens_actual, want_qt=True, blocks=_blocks(d))


# ----------------------------------------------------------------------------- Triton Varlen dO Quantizer (+ stale delta)
@triton.jit
def _doq_varlen_kernel(
    DO,          # bf16 (T_src, H, D) with strides (sdn, sdh, 1)
    O,           # bf16 (T_src, H, D) with strides (son, soh, 1) (WANT_DELTA only)
    CU,          # int32 [B + 1] (padded offsets)
    CU_SRC,      # int32 [B] or [B + 1] (source token start offsets)
    ACTUAL,      # int32 [B]
    DO8,         # [H, T, D] e4m3 out
    DO8S,        # [H, T // BM] fp32 out
    DLT,         # [H, T] fp32 out (WANT_DELTA)
    DOT,         # [H, D, T] e4m3 out (WANT_T8), pi-ordered
    T, B,
    sdn, sdh,
    son, soh,
    BM: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    WANT_DELTA: tl.constexpr,
    WANT_T8: tl.constexpr,
    TWIN_MODE: tl.constexpr = 2,
    DELTA_FROM_CODES: tl.constexpr = 0,
):
    """Varlen dO quantizer bitwise matching producers._doq_m17_kernel.
    Pad rows [actual_len[b], padded_len[b]) are strictly zeroed before absmax, quantization, and delta."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BM

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    src_start = tl.load(CU_SRC + b)
    seq_actual = tl.load(ACTUAL + b)

    rm = tok0 + tl.arange(0, BM)
    local_m = rm - seq_start
    valid = local_m < seq_actual
    rm_src = src_start + local_m
    dbase = rm_src.to(tl.int64)[:, None] * sdn + pid_h.to(tl.int64) * sdh
    obase = rm_src.to(tl.int64)[:, None] * son + pid_h.to(tl.int64) * soh
    cbase = pid_h.to(tl.int64) * T * D + rm.to(tl.int64)[:, None] * D

    # Pass A: block absmax over valid rows only (pad rows treated as 0.0)
    amax = tl.zeros([1], dtype=tl.float32)
    for c in tl.static_range(D // BD):
        rd = c * BD + tl.arange(0, BD)
        x = tl.load(DO + dbase + rd[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    s = (
        tl.maximum(amax, tl.full([1], _TL_TINY, tl.float32))
        * tl.full([1], _TL_INV_E4M3_MAX, tl.float32)
    )
    tl.store(DO8S + pid_h.to(tl.int64) * (T // BM) + pid_m + tl.arange(0, 1), s)
    sv = tl.reshape(s, (1, 1))

    # Pass B: quantize + code stores (+ stale delta) (+ optional fused twin)
    dlt = tl.zeros([BM], dtype=tl.float32)
    pos = (rm & -16) | ((rm & 6) << 1) | ((rm & 8) >> 2) | (rm & 1)
    for c in tl.static_range(D // BD):
        rd = c * BD + tl.arange(0, BD)
        x = tl.load(DO + dbase + rd[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        q = tl.math.div_rn(x, tl.broadcast_to(sv, (BM, BD)))
        q = tl.minimum(
            tl.maximum(q, tl.full([1, 1], -_TL_E4M3_MAX, tl.float32)),
            tl.full([1, 1], _TL_E4M3_MAX, tl.float32),
        )
        q8 = q.to(tl.float8e4nv)
        # Store all BM rows so pad rows are actively written as 0x00.
        tl.store(DO8 + cbase + rd[None, :], q8)
        if WANT_T8:
            if TWIN_MODE == 1:
                t_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[:, None] * T + pos[None, :]
                tl.store(DOT + t_off, tl.trans(q8))
            else:
                t_off = pid_h.to(tl.int64) * T * D + rd.to(tl.int64)[None, :] * T + pos[:, None]
                tl.store(DOT + t_off, q8)
        if WANT_DELTA:
            ov = tl.load(O + obase + rd[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            if DELTA_FROM_CODES:
                dlt += tl.sum(q8.to(tl.float32) * tl.broadcast_to(sv, (BM, BD)) * ov, axis=1)
            else:
                dlt += tl.sum(x * ov, axis=1)
    if WANT_DELTA:
        tl.store(DLT + pid_h.to(tl.int64) * T + rm, dlt)


@triton.jit
def _doq_varlen_sigma64_kernel(
    DO,          # bf16 (T_src, H, D) with strides (sdn, sdh, 1)
    O,           # bf16 (T_src, H, D) with strides (son, soh, 1) (WANT_DELTA only)
    CU,          # int32 [B + 1] (padded offsets)
    CU_SRC,      # int32 [B] or [B + 1] (source token start offsets)
    ACTUAL,      # int32 [B]
    DO8,         # [H, T, D] e4m3 out
    DO8S,        # [H, T // BM] fp32 out
    DLT,         # [H, T] fp32 out (WANT_DELTA)
    DOT,         # [H, D, T] e4m3 out (WANT_T8), pi-ordered
    T, B,
    sdn, sdh,
    son, soh,
    BM: tl.constexpr,
    D: tl.constexpr,
    WANT_DELTA: tl.constexpr,
    WANT_T8: tl.constexpr,
    DELTA_FROM_CODES: tl.constexpr = 0,
):
    """Single-load SIGMA-row-ordered dO quantizer + coalesced pi-twin (+ optional bitwise stale delta)."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok0 = pid_m * BM

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(CU + mid) <= tok0:
            lo = mid
        else:
            hi = mid
    b = lo
    seq_start = tl.load(CU + b)
    seq_actual = tl.load(ACTUAL + b)

    c64 = tl.arange(0, 64)
    m_perm64 = (c64 & 1) | ((c64 & 2) << 2) | ((c64 & 12) >> 1) | (c64 & -16) if WANT_T8 else c64
    rd = tl.arange(0, D)
    base_h = pid_h.to(tl.int64) * T * D

    if tok0 - seq_start >= seq_actual:
        floor_s = tl.full([], _TL_TINY, tl.float32) * tl.full([], _TL_INV_E4M3_MAX, tl.float32)
        tl.store(DO8S + pid_h.to(tl.int64) * (T // BM) + pid_m, floor_s)
        z8 = tl.zeros([64, D], dtype=tl.float8e4nv)
        z8t = tl.zeros([D, 64], dtype=tl.float8e4nv)
        for m_sub in tl.static_range(BM // 64):
            rc = tok0 + m_sub * 64 + c64
            tl.store(DO8 + base_h + rc.to(tl.int64)[:, None] * D + rd[None, :], z8)
            if WANT_T8:
                tl.store(DOT + base_h + rd.to(tl.int64)[:, None] * T + rc[None, :], z8t)
            if WANT_DELTA:
                tl.store(DLT + pid_h.to(tl.int64) * T + rc, tl.zeros([64], dtype=tl.float32))
        return

    src_start = tl.load(CU_SRC + b)
    h_d = pid_h.to(tl.int64) * sdh
    h_o = pid_h.to(tl.int64) * soh

    if BM == 64:
        rm = tok0 + m_perm64
        rc = tok0 + c64
        loc = rm - seq_start
        v = loc < seq_actual
        dbase = (src_start + loc).to(tl.int64)[:, None] * sdn + h_d
        x = tl.load(DO + dbase + rd[None, :], mask=v[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        s = tl.maximum(amax, _TL_TINY) * _TL_INV_E4M3_MAX
        tl.store(DO8S + pid_h.to(tl.int64) * (T // BM) + pid_m, s)
        sv = tl.full([1, 1], 1.0, tl.float32) * s
        q8 = tl.minimum(tl.maximum(tl.math.div_rn(x, sv), -_TL_E4M3_MAX), _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(DO8 + base_h + rm.to(tl.int64)[:, None] * D + rd[None, :], q8)
        if WANT_T8:
            tl.store(DOT + base_h + rd.to(tl.int64)[:, None] * T + rc[None, :], tl.trans(q8))
    else:
        rm0 = tok0 + m_perm64
        rc0 = tok0 + c64
        loc0 = rm0 - seq_start
        v0 = loc0 < seq_actual
        db0 = (src_start + loc0).to(tl.int64)[:, None] * sdn + h_d
        x0 = tl.load(DO + db0 + rd[None, :], mask=v0[:, None], other=0.0).to(tl.float32)

        rm1 = tok0 + 64 + m_perm64
        rc1 = tok0 + 64 + c64
        loc1 = rm1 - seq_start
        v1 = loc1 < seq_actual
        db1 = (src_start + loc1).to(tl.int64)[:, None] * sdn + h_d
        x1 = tl.load(DO + db1 + rd[None, :], mask=v1[:, None], other=0.0).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(x0)), tl.max(tl.abs(x1)))
        s = tl.maximum(amax, _TL_TINY) * _TL_INV_E4M3_MAX
        tl.store(DO8S + pid_h.to(tl.int64) * (T // BM) + pid_m, s)
        sv = tl.full([1, 1], 1.0, tl.float32) * s

        q0 = tl.minimum(tl.maximum(tl.math.div_rn(x0, sv), -_TL_E4M3_MAX), _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(DO8 + base_h + rm0.to(tl.int64)[:, None] * D + rd[None, :], q0)
        if WANT_T8:
            tl.store(DOT + base_h + rd.to(tl.int64)[:, None] * T + rc0[None, :], tl.trans(q0))

        q1 = tl.minimum(tl.maximum(tl.math.div_rn(x1, sv), -_TL_E4M3_MAX), _TL_E4M3_MAX).to(tl.float8e4nv)
        tl.store(DO8 + base_h + rm1.to(tl.int64)[:, None] * D + rd[None, :], q1)
        if WANT_T8:
            tl.store(DOT + base_h + rd.to(tl.int64)[:, None] * T + rc1[None, :], tl.trans(q1))

    if WANT_DELTA:
        # Exact [BM, 64] reduction order matching producers._doq_m17_kernel bitwise (dO hits L1/L2).
        rm_nat = tok0 + tl.arange(0, BM)
        loc_nat = rm_nat - seq_start
        v_nat = loc_nat < seq_actual
        db_nat = (src_start + loc_nat).to(tl.int64)[:, None] * sdn + h_d
        ob_nat = (src_start + loc_nat).to(tl.int64)[:, None] * son + h_o
        dlt = tl.zeros([BM], dtype=tl.float32)
        for ci in tl.static_range(D // 64):
            rdc = ci * 64 + tl.arange(0, 64)
            ov = tl.load(O + ob_nat + rdc[None, :], mask=v_nat[:, None], other=0.0).to(tl.float32)
            xc = tl.load(DO + db_nat + rdc[None, :], mask=v_nat[:, None], other=0.0).to(tl.float32)
            if DELTA_FROM_CODES:
                qc = tl.minimum(tl.maximum(tl.math.div_rn(xc, sv), -_TL_E4M3_MAX), _TL_E4M3_MAX).to(tl.float8e4nv)
                dlt += tl.sum(qc.to(tl.float32) * sv * ov, axis=1)
            else:
                dlt += tl.sum(xc * ov, axis=1)
        tl.store(DLT + pid_h.to(tl.int64) * T + rm_nat, dlt)


def doq_varlen(
    dO: torch.Tensor,
    O: torch.Tensor | None,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    blk: int | None = None,
    want_delta: bool = False,
    want_twin: bool = True,
    delta_from_codes: bool = False,
    cu_seqlens_src: torch.Tensor | None = None,
    total_padded: int | None = None,
):
    """Quantize packed or unpadded dO (T_src, H, D) bf16 -> (dO8 [H, T_pad, D], dO8s [H, T_pad//blk], Dlt [H, T_pad] | None, dOt [H, D, T_pad] | None)."""
    if dO.dim() != 3:
        raise ValueError(f"delta_matching: packed dO must be 3-D (T, H, D), got {dO.dim()}-D")
    if dO.dtype != torch.bfloat16:
        raise TypeError(f"delta_matching: packed dO must be bfloat16 (got {dO.dtype})")
    if dO.stride(-1) != 1:
        dO = dO.contiguous()
    T_src, H, D = dO.shape
    T = T_src if total_padded is None else int(total_padded)
    blk_q = _blocks(D)[0] if blk is None else int(blk)
    cu, actual, B = _check_varlen_meta(cu_seqlens_padded, seqlens_actual, T, dO.device, blk_q)
    cu_src = cu if cu_seqlens_src is None else cu_seqlens_src.contiguous()
    if want_delta:
        if O is None or O.shape != (T_src, H, D) or O.dtype != torch.bfloat16:
            raise ValueError("delta_matching: O must be a matching bf16 (T, H, D) tensor when want_delta=True")
        if O.stride(-1) != 1:
            O = O.contiguous()

    dev = dO.device
    dO8 = torch.empty((H, T, D), device=dev, dtype=torch.float8_e4m3fn)
    dO8s = torch.empty((H, T // blk_q), device=dev, dtype=torch.float32)
    dlt = torch.empty((H, T), device=dev, dtype=torch.float32) if want_delta else dO8s
    if T == 0:
        dOt = torch.empty((H, D, 0), device=dev, dtype=torch.float8_e4m3fn) if want_twin else None
        return dO8, dO8s, (dlt if want_delta else None), dOt

    o_arg = O if want_delta else dO
    if VARLEN_FUSED_TWIN and blk_q in (64, 128) and D % 64 == 0:
        dOt = torch.empty((H, D, T), device=dev, dtype=torch.float8_e4m3fn) if want_twin else dO8
        with torch.cuda.device(dev):
            _doq_varlen_sigma64_kernel[(T // blk_q, H)](
                dO, o_arg, cu, cu_src, actual, dO8, dO8s, dlt, dOt,
                T, B, dO.stride(0), dO.stride(1), o_arg.stride(0), o_arg.stride(1),
                BM=blk_q, D=D, WANT_DELTA=want_delta, WANT_T8=want_twin,
                DELTA_FROM_CODES=1 if (want_delta and delta_from_codes) else 0,
                num_warps=16,
            )
            if want_twin:
                _selfcheck_varlen_twin(("doq_varlen_s64", D, blk_q, want_delta), dO8, dOt)
        return dO8, dO8s, (dlt if want_delta else None), (dOt if want_twin else None)

    BD = 64 if D % 64 == 0 else D
    num_warps = 16 if blk_q * BD >= 4096 else 8
    fused = want_twin and _producers.FUSED_TWIN
    dOt = torch.empty((H, D, T), device=dev, dtype=torch.float8_e4m3fn) if fused else dO8
    with torch.cuda.device(dev):
        _doq_varlen_kernel[(T // blk_q, H)](
            dO, o_arg, cu, cu_src, actual, dO8, dO8s, dlt, dOt,
            T, B, dO.stride(0), dO.stride(1), o_arg.stride(0), o_arg.stride(1),
            BM=blk_q, D=D, BD=BD, WANT_DELTA=want_delta, WANT_T8=fused,
            TWIN_MODE=_producers.TWIN_MODE,
            DELTA_FROM_CODES=1 if (want_delta and delta_from_codes) else 0,
            num_warps=num_warps, num_stages=2,
        )
        if fused:
            if not torch.cuda.is_current_stream_capturing():
                _producers._selfcheck_twin(("doq_varlen", H, T, D, blk_q, want_delta, _producers.TWIN_MODE), dO8, dOt)
        elif want_twin:
            dOt = twin_pi(dO8)
        else:
            dOt = None
    return dO8, dO8s, (dlt if want_delta else None), dOt


# ----------------------------------------------------------------------------- Triton Fused GQA dK/dV Fold
@triton.jit
def _gqa_fold_dkv_varlen_kernel(
    DK, DV, OK, OV,
    T,
    sk_t, sk_h, sv_t, sv_h,
    ok_t, ok_h, ov_t, ov_h,
    N_REP: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    """Fused dK + dV GQA fold in one launch, bitwise matching ATen .reshape(T, Hk, n_rep, D).sum(2)."""
    pid_t = tl.program_id(0)
    pid_hk = tl.program_id(1)
    pid_kv = tl.program_id(2)
    rt = pid_t * BT + tl.arange(0, BT)
    mask_t = rt < T
    rd = tl.arange(0, D)

    if pid_kv == 0:
        X = DK
        O = OK
        st = sk_t
        sh = sk_h
        ot = ok_t
        oh = ok_h
    else:
        X = DV
        O = OV
        st = sv_t
        sh = sv_h
        ot = ov_t
        oh = ov_h

    base_h = pid_hk * N_REP
    row_off = rt.to(tl.int64)[:, None] * st + rd.to(tl.int64)[None, :]
    if N_REP == 2:
        a0 = tl.load(X + row_off + (base_h + 0).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a1 = tl.load(X + row_off + (base_h + 1).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        acc = a0 + a1
    elif N_REP == 4:
        a0 = tl.load(X + row_off + (base_h + 0).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a1 = tl.load(X + row_off + (base_h + 1).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a2 = tl.load(X + row_off + (base_h + 2).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a3 = tl.load(X + row_off + (base_h + 3).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        acc = ((a0 + a1) + a2) + a3
    elif N_REP == 8:
        a0 = tl.load(X + row_off + (base_h + 0).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a1 = tl.load(X + row_off + (base_h + 1).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a2 = tl.load(X + row_off + (base_h + 2).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a3 = tl.load(X + row_off + (base_h + 3).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a0 = a0 + tl.load(X + row_off + (base_h + 4).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a1 = a1 + tl.load(X + row_off + (base_h + 5).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a2 = a2 + tl.load(X + row_off + (base_h + 6).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        a3 = a3 + tl.load(X + row_off + (base_h + 7).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
        acc = ((a0 + a1) + a2) + a3
    else:
        acc = tl.zeros([BT, D], dtype=tl.float32)
        for r in tl.static_range(N_REP):
            acc += tl.load(X + row_off + (base_h + r).to(tl.int64) * sh, mask=mask_t[:, None], other=0.0).to(tl.float32)
    out_off = rt.to(tl.int64)[:, None] * ot + pid_hk.to(tl.int64) * oh + rd.to(tl.int64)[None, :]
    tl.store(O + out_off, acc.to(tl.bfloat16), mask=mask_t[:, None])


def gqa_fold_dkv_varlen(
    dk: torch.Tensor,
    dv: torch.Tensor,
    n_rep: int,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold per-query-head (T, H, D) dK/dV -> (T, Hk, D) in one fused Triton launch (bitwise ATen .sum(2))."""
    T, H, D = dk.shape
    Hk = H // n_rep
    use_triton = (
        T >= 1024
        and n_rep in (2, 4, 8)
        and D in (128, 256)
        and dk.dtype == torch.bfloat16
        and dv.dtype == torch.bfloat16
        and dk.stride(-1) == 1
        and dv.stride(-1) == 1
        and (out_k is None or out_k.stride(-1) == 1)
        and (out_v is None or out_v.stride(-1) == 1)
    )
    if not use_triton:
        fk = dk.reshape(T, Hk, n_rep, D).sum(2)
        fv = dv.reshape(T, Hk, n_rep, D).sum(2)
        if out_k is not None:
            out_k.copy_(fk)
            fk = out_k
        if out_v is not None:
            out_v.copy_(fv)
            fv = out_v
        return fk, fv
    ok = torch.empty((T, Hk, D), device=dk.device, dtype=dk.dtype) if out_k is None else out_k
    ov = torch.empty((T, Hk, D), device=dv.device, dtype=dv.dtype) if out_v is None else out_v
    BT = 16 if D == 128 else 8
    _gqa_fold_dkv_varlen_kernel[(triton.cdiv(T, BT), Hk, 2)](
        dk, dv, ok, ov, T,
        dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1),
        ok.stride(0), ok.stride(1), ov.stride(0), ov.stride(1),
        N_REP=n_rep, D=D, BT=BT, num_warps=4,
    )
    return ok, ov


def fwd_varlen_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    seqlens_actual: torch.Tensor,
    causal: bool = True,
    softmax_scale: float | None = None,
    want_qt: bool = False,
):
    """Run Route-A Triton quantizers + SM90 varlen FP8 forward kernel.

    q: (TotalPaddedTokens, H, D), k/v: (TotalPaddedTokens, Hk, D) bf16 CUDA.
    Returns (O [(T, H, D) bf16], LSE [(H, T) fp32], quant_tuple)."""
    from .core import _ops, _check_hd
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("delta_matching: packed q, k, v must be 3-D tensors (TotalPaddedTokens, H, D)")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("delta_matching: packed q, k, v must be CUDA tensors")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise TypeError("delta_matching: packed q, k, v must be bfloat16")
    T, H, D = q.shape
    Hk = k.shape[1]
    if k.shape != (T, Hk, D) or v.shape != (T, Hk, D):
        raise ValueError("delta_matching: packed q, k, v must have matching token and head_dim dimensions")
    if H % Hk != 0:
        raise ValueError(f"delta_matching: nheads ({H}) must be divisible by nheads_k ({Hk})")
    align = varlen_align(D)
    if T % align != 0:
        raise ValueError(f"delta_matching: TotalPaddedTokens ({T}) must be a multiple of ALIGN ({align}) for D={D}")
    sm = D ** -0.5
    if softmax_scale is not None and abs(float(softmax_scale) - sm) > 1e-6 * sm:
        raise NotImplementedError("delta_matching: custom softmax_scale is not supported (must be D ** -0.5)")
    ops = _ops()
    _check_hd(D, ops)
    cu = cu_seqlens_padded.contiguous()
    actual = seqlens_actual.contiguous()
    with torch.cuda.device(q.device):
        Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt = quant_qkv_varlen(
            q, k, v, cu, actual, want_qt=want_qt, blocks=_blocks(D)
        )
        # View [H, T, D] contiguous as (1, T, H, D) with row_stride=D, head_stride=T*D
        q8_v = Q8.view(1, H, T, D).permute(0, 2, 1, 3)
        k8_v = K8.view(1, Hk, T, D).permute(0, 2, 1, 3)
        v8_v = V8.view(1, Hk, T, D).permute(0, 2, 1, 3)
        O, Lse = ops.fwd_fp8_varlen(
            q8_v, k8_v, v8_v,
            Q8s.view(1, H, -1), K8s.view(1, Hk, -1), V8s.view(1, Hk, -1),
            cu, actual, sm, causal,
        )
    return O.squeeze(0), Lse.squeeze(0), (Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt)


# ----------------------------------------------------------------------------- SM90 Varlen Autograd & Public API
def _check_varlen_attn_inputs(q, k, v, cu_seqlens_padded, seqlens_actual, causal, softmax_scale, mode):
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("delta_matching: q, k, v must be torch tensors")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(f"delta_matching: packed q, k, v must be 3-D (T, H, D) (got {q.dim()}-D, {k.dim()}-D, {v.dim()}-D)")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError(f"delta_matching: packed q, k, v must be CUDA tensors (got {q.device}, {k.device}, {v.device})")
    if not (q.device == k.device == v.device):
        raise ValueError(f"delta_matching: packed q, k, v must be on one device (got {q.device}, {k.device}, {v.device})")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise TypeError(f"delta_matching: packed q, k, v must be torch.bfloat16 (got {q.dtype}, {k.dtype}, {v.dtype})")
    if mode not in ("matched", "stale"):
        raise ValueError(f"delta_matching: mode must be 'matched' or 'stale' (got {mode!r})")
    T, H, D = q.shape
    Hk = k.shape[1]
    if k.shape != (T, Hk, D) or v.shape != (T, Hk, D):
        raise ValueError(f"delta_matching: k/v must be (T, Hk, D) matching q (q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)})")
    if H <= 0 or Hk <= 0 or H % Hk != 0:
        raise ValueError(f"delta_matching: nheads ({H}) must be a positive multiple of nheads_k ({Hk})")
    align = varlen_align(D)
    if T % align != 0:
        raise ValueError(f"delta_matching: TotalPaddedTokens ({T}) must be a multiple of ALIGN ({align}) at head_dim {D}")
    if softmax_scale is not None and abs(float(softmax_scale) - D ** -0.5) > 1e-12:
        raise NotImplementedError(
            f"delta_matching: softmax_scale is fixed at head_dim ** -0.5 = {D ** -0.5!r}; got {softmax_scale!r}"
        )
    major, minor = torch.cuda.get_device_capability(q.device)
    if (major, minor) != (9, 0):
        raise ValueError(f"delta_matching: needs a Hopper GPU (sm90); {q.device} is sm{major}{minor}")
    cu, actual, B = _check_varlen_meta(cu_seqlens_padded, seqlens_actual, T, q.device, align)
    return cu, actual, B


@triton.jit
def _zero_varlen_slack_kernel(
    X,        # (T_src, H, D) bf16
    CU_IN,    # int32 [B + 1]
    SEQUSED,  # int32 [B]
    sxn, sxh,
    D: tl.constexpr,
):
    """Zero unused slack rows [CU_IN[b] + SEQUSED[b], CU_IN[b + 1]) when FA3 seqused_q has slack."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    start = tl.load(CU_IN + b)
    end = tl.load(CU_IN + b + 1)
    used = tl.load(SEQUSED + b)
    t0 = start + used
    nslack = end - t0
    if nslack <= 0:
        return
    rd = tl.arange(0, D)
    zeros = tl.zeros([D], dtype=tl.bfloat16)
    base_h = h.to(tl.int64) * sxh
    i = 0
    while i < nslack:
        tl.store(X + (t0 + i).to(tl.int64) * sxn + base_h + rd, zeros)
        i += 1


def _zero_varlen_slack(x: torch.Tensor, cu_in: torch.Tensor, seqused: torch.Tensor) -> None:
    B = seqused.shape[0]
    if B == 0 or x.shape[0] == 0:
        return
    H, D = x.shape[1], x.shape[2]
    _zero_varlen_slack_kernel[(B, H)](x, cu_in, seqused, x.stride(0), x.stride(1), D=D, num_warps=4)


class _DMAttnVarlen(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, q, k, v, cu, actual, cu_sq, total_padded_sq, causal, mode,
        cu_src=None, total_padded=None, cu_slack=None, seqused_slack=None,
    ):
        with torch.cuda.device(q.device):
            return _DMAttnVarlen._forward(
                ctx, q, k, v, cu, actual, cu_sq, total_padded_sq, causal, mode,
                cu_src, total_padded, cu_slack, seqused_slack,
            )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dO):
        with torch.cuda.device(dO.device):
            return _DMAttnVarlen._backward(ctx, dO)

    @staticmethod
    def _forward(
        ctx, q, k, v, cu, actual, cu_sq, total_padded_sq, causal, mode,
        cu_src, total_padded, cu_slack, seqused_slack,
    ):
        from .attn import _ops_gt, _refuse_bf16dp
        from .core import _check_hd
        T_src, H, D = q.shape
        Hk = k.shape[1]
        B = actual.shape[0]
        T_pad = T_src if total_padded is None else int(total_padded)
        if T_src == 0 or T_pad == 0 or B == 0:
            O = torch.zeros_like(q)
            ctx.empty = True
            ctx.dims = (T_src, T_pad, H, Hk, D, B)
            return O
        ops = _ops_gt()
        _refuse_bf16dp(ops)
        _check_hd(D, ops)
        sm = D ** -0.5
        need_bwd = any(ctx.needs_input_grad[:3])
        Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt = quant_qkv_varlen(
            q, k, v, cu, actual, want_qt=need_bwd, blocks=_blocks(D),
            cu_seqlens_src=cu_src, total_padded=T_pad, want_kt=need_bwd,
        )
        q8_v = Q8.view(1, H, T_pad, D).permute(0, 2, 1, 3)
        k8_v = K8.view(1, Hk, T_pad, D).permute(0, 2, 1, 3)
        v8_v = V8.view(1, Hk, T_pad, D).permute(0, 2, 1, 3)
        if cu_src is not None:
            O, Lse = ops.fwd_fp8_varlen(
                q8_v, k8_v, v8_v,
                Q8s.view(1, H, -1), K8s.view(1, Hk, -1), V8s.view(1, Hk, -1),
                cu, actual, sm, causal, cu_src, T_src,
            )
        else:
            O, Lse = ops.fwd_fp8_varlen(
                q8_v, k8_v, v8_v,
                Q8s.view(1, H, -1), K8s.view(1, Hk, -1), V8s.view(1, Hk, -1),
                cu, actual, sm, causal,
            )
        O = O.squeeze(0)
        Lse = Lse.squeeze(0)
        has_slack = cu_slack is not None and seqused_slack is not None
        if has_slack:
            _zero_varlen_slack(O, cu_slack, seqused_slack)
        if not need_bwd:
            return O
        ctx.empty = False
        ctx.has_cu_src = cu_src is not None
        ctx.has_slack = has_slack
        o_save = O if mode != "matched" else torch.empty(0, device=q.device, dtype=q.dtype)
        cu_src_save = cu_src if cu_src is not None else cu
        cu_slack_save = cu_slack if has_slack else cu
        seq_slack_save = seqused_slack if has_slack else actual
        ctx.save_for_backward(
            Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt, o_save, Lse,
            cu, actual, cu_sq, cu_src_save, cu_slack_save, seq_slack_save,
        )
        ctx.dims = (T_src, T_pad, H, Hk, D, B)
        ctx.total_padded_sq = total_padded_sq
        ctx.causal = causal
        ctx.mode = mode
        return O

    @staticmethod
    def _backward(ctx, dO):
        from .attn import _ops_gt
        from .split import _bwd_heads_per_call, _bwd_varlen_by_head_groups
        T_src, T_pad, H, Hk, D, B = ctx.dims
        if ctx.empty:
            dq = torch.zeros((T_src, H, D), device=dO.device, dtype=dO.dtype)
            dk = torch.zeros((T_src, Hk, D), device=dO.device, dtype=dO.dtype)
            dv = torch.zeros((T_src, Hk, D), device=dO.device, dtype=dO.dtype)
            return (dq, dk, dv, None, None, None, None, None, None, None, None, None, None)

        (Q8, Q8s, K8, K8s, V8, V8s, kTt, Qt, O, Lse,
         cu, actual, cu_sq, cu_src_save, cu_slack_save, seq_slack_save) = ctx.saved_tensors
        cu_src = cu_src_save if ctx.has_cu_src else None
        ops = _ops_gt()
        sm = D ** -0.5
        if dO.stride(-1) != 1:
            dO = dO.contiguous()
        want_delta = ctx.mode != "matched"
        dO8, dO8s, Dlt, dOt = doq_varlen(
            dO, O if want_delta else None, cu, actual,
            blk=_blocks(D)[0], want_delta=want_delta, want_twin=True,
            cu_seqlens_src=cu_src, total_padded=T_pad,
        )
        total_padded_sq = ctx.total_padded_sq
        if total_padded_sq is None:
            total_padded_sq = int(cu_sq[-1].item())
        n_rep = H // Hk
        hp = _bwd_heads_per_call(
            B, H, Hk, n_rep, T_pad,
            cu_padded_sq=cu_sq, total_padded_sq=total_padded_sq,
            causal=ctx.causal, total_padded=T_pad, head_dim=D,
        )
        per_group_delta = ctx.mode == "matched" and hp < H

        dO8_v = dO8.permute(1, 0, 2)
        Q8_v = Q8.permute(1, 0, 2)
        K8_v = K8.permute(1, 0, 2)
        V8_v = V8.permute(1, 0, 2)
        Lse_c = Lse.contiguous()
        if ctx.mode == "matched" and not per_group_delta:
            Dlt = ops.delta_fp8_varlen(
                dO8_v, Q8_v, K8_v, V8_v, Lse_c, kTt, Q8s, K8s, V8s, dO8s,
                cu, actual, cu_sq, total_padded_sq, ctx.causal,
            )

        bwd_args = (
            dO8_v, Q8_v, K8_v, V8_v, Lse_c,
            None if per_group_delta else Dlt.contiguous(),
            kTt, Qt, dOt, Q8s, K8s, V8s, dO8s,
        )
        if hp >= H:
            if cu_src is not None:
                dq, dk, dv = ops.bwd_fp8_t_varlen(
                    *bwd_args, cu, actual, cu_sq, total_padded_sq, sm, ctx.causal,
                    cu_src, T_src,
                )
            else:
                dq, dk, dv = ops.bwd_fp8_t_varlen(
                    *bwd_args, cu, actual, cu_sq, total_padded_sq, sm, ctx.causal,
                )
            if Hk < H:
                dk, dv = gqa_fold_dkv_varlen(dk, dv, n_rep)
        else:
            dq, dk, dv = _bwd_varlen_by_head_groups(
                ops, bwd_args, cu, actual, cu_sq, total_padded_sq, sm,
                H, Hk, n_rep, T_pad, D, hp, matched_delta=per_group_delta, causal=ctx.causal,
                cu_out=cu_src, total_out=T_src, fold_gqa=True,
            )
        if ctx.has_slack:
            _zero_varlen_slack(dq, cu_slack_save, seq_slack_save)
            _zero_varlen_slack(dk, cu_slack_save, seq_slack_save)
            _zero_varlen_slack(dv, cu_slack_save, seq_slack_save)
        return (dq, dk, dv, None, None, None, None, None, None, None, None, None, None)


def make_varlen_plan(
    cu_seqlens: torch.Tensor,
    head_dim: int = 128,
    sort_lpt: bool = True,
    seqused: torch.Tensor | None = None,
) -> dict:
    """Build reusable internal block-aligned metadata from FlashAttention cu_seqlens [B + 1]
    (and optional FA3 seqused [B]).

    Call once per batch and pass `plan=...` across all layers in a Transformer forward/backward
    for zero per-layer D2H sync (100% CUDA-Graph compatible) and cross-sequence LPT scheduling."""
    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.dtype != torch.int32 or cu_seqlens.dim() != 1:
        raise TypeError("delta_matching: cu_seqlens must be a 1-D int32 tensor of length B + 1")
    if cu_seqlens.numel() < 1:
        raise ValueError("delta_matching: cu_seqlens must have length >= 1")
    cu_in = cu_seqlens.contiguous()
    B = cu_in.numel() - 1
    align = varlen_align(head_dim)
    dev = cu_in.device
    if seqused is not None:
        if not isinstance(seqused, torch.Tensor) or seqused.dtype != torch.int32 or seqused.dim() != 1:
            raise TypeError("delta_matching: seqused must be a 1-D int32 tensor of length B")
        if seqused.numel() != B:
            raise ValueError(f"delta_matching: seqused length ({seqused.numel()}) must match batch size ({B})")
        if seqused.device != dev:
            raise ValueError("delta_matching: seqused must be on the same device as cu_seqlens")
        seqused_in = seqused.contiguous()
    else:
        seqused_in = None

    if B == 0:
        cu_pad = torch.zeros((1,), device=dev, dtype=torch.int32)
        actual = torch.zeros((0,), device=dev, dtype=torch.int32)
        cu_src = torch.zeros((0,), device=dev, dtype=torch.int32)
        cu_sq = torch.zeros((1,), device=dev, dtype=torch.int64)
        return {
            "cu_seqlens_padded": cu_pad,
            "seqlens_actual": actual,
            "cu_seqlens_src": cu_src,
            "cu_padded_sq": cu_sq,
            "total_padded": 0,
            "total_padded_sq": 0,
            "total_valid": 0,
            "cu_seqlens_in": cu_in,
            "seqused_in": seqused_in,
            "align": align,
            "head_dim": head_dim,
        }
    seqlens = seqused_in if seqused_in is not None else (cu_in[1:] - cu_in[:-1])
    starts = cu_in[:-1]
    if sort_lpt and B > 1:
        order = torch.argsort(seqlens, descending=True)
        actual = seqlens.index_select(0, order).contiguous()
        cu_src = starts.index_select(0, order).contiguous()
    else:
        actual = seqlens.contiguous()
        cu_src = starts.contiguous()
    padded = ((actual.to(torch.int64) + (align - 1)) // align) * align
    cu_i64 = torch.cumsum(padded, dim=0)
    sq_i64 = torch.cumsum(padded * padded, dim=0)
    cu_pad = torch.zeros((B + 1,), device=dev, dtype=torch.int32)
    cu_sq = torch.zeros((B + 1,), device=dev, dtype=torch.int64)
    cu_pad[1:] = cu_i64.to(torch.int32)
    cu_sq[1:] = sq_i64
    if seqused_in is not None:
        totals = torch.stack((cu_i64[-1], sq_i64[-1], seqlens.to(torch.int64).sum())).tolist()
        total_valid = int(totals[2])
    else:
        totals = torch.stack((cu_i64[-1], sq_i64[-1])).tolist()
        total_valid = -1
    total_padded = int(totals[0])
    total_padded_sq = int(totals[1])
    if total_padded > 0x7FFFFFFF:
        raise OverflowError("delta_matching: total padded tokens exceed int32 range")
    return {
        "cu_seqlens_padded": cu_pad,
        "seqlens_actual": actual,
        "cu_seqlens_src": cu_src,
        "cu_padded_sq": cu_sq,
        "total_padded": total_padded,
        "total_padded_sq": total_padded_sq,
        "total_valid": total_valid,
        "cu_seqlens_in": cu_in,
        "seqused_in": seqused_in,
        "align": align,
        "head_dim": head_dim,
    }


make_unpadded_varlen_plan = make_varlen_plan


def _check_self_attn_pair(name_q, val_q, name_k, val_k):
    if val_k is None or val_k is val_q:
        return
    if isinstance(val_q, torch.Tensor) and isinstance(val_k, torch.Tensor):
        if val_q.shape != val_k.shape or val_q.dtype != val_k.dtype or val_q.device != val_k.device:
            raise NotImplementedError(f"delta_matching: varlen self-attention requires {name_q} == {name_k}")
        if not torch.cuda.is_current_stream_capturing() and not torch.equal(val_q, val_k):
            raise NotImplementedError(f"delta_matching: varlen self-attention requires {name_q} == {name_k}")
    else:
        if int(val_q) != int(val_k):
            raise NotImplementedError(f"delta_matching: varlen self-attention requires {name_q} == {name_k}")


def dm_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    mode: str = "matched",
    sort_lpt: bool = True,
    plan: dict | None = None,
):
    """FlashAttention-aligned varlen FP8 attention on Hopper SM90.

    Accepts standard FlashAttention-2 / FlashAttention-3 unpadded 3-D tensors:
      q: (total_q, nheads, headdim) bf16 CUDA
      k, v: (total_k, nheads_k, headdim) bf16 CUDA (self-attention: total_k == total_q, nheads % nheads_k == 0)
      cu_seqlens_q: int32 [B + 1], cumulative token offsets
      cu_seqlens_k: optional int32 [B + 1] (defaults to cu_seqlens_q; must equal cu_seqlens_q)
      max_seqlen_q, max_seqlen_k: optional int (accepted for FlashAttention parity; must match if both given)
      seqused_q, seqused_k: optional int32 [B] (FA3 valid token lengths per sequence; must match if given)
      softmax_scale: optional float (must be headdim ** -0.5 if given)
      causal: bool (default False, matching FlashAttention)
      mode: "matched" (in-kernel matched delta, default) or "stale" (rowsum(dO * O))
      sort_lpt: internally schedule sequences longest-first (zero copy, output order preserved)
      plan: optional dict from make_varlen_plan(cu_seqlens_q, D, seqused=seqused_q) reused across layers
            for zero D2H sync (CUDA-Graph safe)
    Returns:
      O: (total_q, nheads, headdim) bf16 CUDA (gradients dq, dk, dv match input shapes directly).
    """
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("delta_matching: q, k, v must be torch tensors")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(f"delta_matching: q, k, v must be 3-D (TotalTokens, H, D) (got {q.dim()}-D, {k.dim()}-D, {v.dim()}-D)")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("delta_matching: q, k, v must be CUDA tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("delta_matching: q, k, v must be on one device")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise TypeError(f"delta_matching: q, k, v must be torch.bfloat16 (got {q.dtype}, {k.dtype}, {v.dtype})")
    if mode not in ("matched", "stale"):
        raise ValueError(f"delta_matching: mode must be 'matched' or 'stale' (got {mode!r})")
    T_src, H, D = q.shape
    Hk = k.shape[1]
    if k.shape != (T_src, Hk, D) or v.shape != (T_src, Hk, D):
        raise ValueError(f"delta_matching: k/v must be (T, Hk, D) matching q (q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)})")
    if H <= 0 or Hk <= 0 or H % Hk != 0:
        raise ValueError(f"delta_matching: nheads ({H}) must be a positive multiple of nheads_k ({Hk})")
    varlen_align(D)
    if softmax_scale is not None and abs(float(softmax_scale) - D ** -0.5) > 1e-12:
        raise NotImplementedError(
            f"delta_matching: softmax_scale is fixed at head_dim ** -0.5 = {D ** -0.5!r}; got {softmax_scale!r}"
        )
    major, minor = torch.cuda.get_device_capability(q.device)
    if (major, minor) != (9, 0):
        raise ValueError(f"delta_matching: needs a Hopper GPU (sm90); {q.device} is sm{major}{minor}")
    _check_self_attn_pair("cu_seqlens_q", cu_seqlens_q, "cu_seqlens_k", cu_seqlens_k)
    if max_seqlen_q is not None and max_seqlen_k is not None:
        _check_self_attn_pair("max_seqlen_q", max_seqlen_q, "max_seqlen_k", max_seqlen_k)
    if (seqused_q is None) != (seqused_k is None):
        raise NotImplementedError("delta_matching: seqused_q and seqused_k must both be set or both be None")
    if seqused_q is not None:
        _check_self_attn_pair("seqused_q", seqused_q, "seqused_k", seqused_k)
    if plan is None:
        if cu_seqlens_q.device != q.device:
            raise ValueError("delta_matching: cu_seqlens_q must be on the same device as inputs")
        plan = make_varlen_plan(cu_seqlens_q, head_dim=D, sort_lpt=sort_lpt, seqused=seqused_q)
    else:
        if plan["align"] != varlen_align(D):
            raise ValueError(f"delta_matching: plan align ({plan['align']}) does not match D={D}")
    has_slack = plan["seqused_in"] is not None and (0 <= plan["total_valid"] < T_src)
    return _DMAttnVarlen.apply(
        q, k, v,
        plan["cu_seqlens_padded"],
        plan["seqlens_actual"],
        plan["cu_padded_sq"],
        plan["total_padded_sq"],
        bool(causal),
        mode,
        plan["cu_seqlens_src"],
        plan["total_padded"],
        plan["cu_seqlens_in"] if has_slack else None,
        plan["seqused_in"] if has_slack else None,
    )


def dm_attn_varlen_unpadded_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    causal: bool = True,
    softmax_scale: float | None = None,
    mode: str = "matched",
    sort_lpt: bool = True,
    plan: dict | None = None,
):
    """Alias for dm_attn_varlen_func (with causal=True default)."""
    return dm_attn_varlen_func(
        q, k, v, cu_seqlens,
        causal=causal, softmax_scale=softmax_scale, mode=mode, sort_lpt=sort_lpt, plan=plan,
    )


def dm_attn_varlen_backward(
    q, k, v, dout, cu_seqlens_q, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None,
    seqused_q=None, seqused_k=None, softmax_scale=None, causal=False, mode="matched",
    sort_lpt=True, plan=None,
):
    """Run SM90 FlashAttention-aligned varlen forward + backward and return (dq, dk, dv)."""
    with torch.enable_grad():
        qr = q.detach().requires_grad_(True)
        kr = k.detach().requires_grad_(True)
        vr = v.detach().requires_grad_(True)
        out = dm_attn_varlen_func(
            qr, kr, vr, cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            seqused_q=seqused_q, seqused_k=seqused_k,
            softmax_scale=softmax_scale, causal=causal, mode=mode,
            sort_lpt=sort_lpt, plan=plan,
        )
        dq, dk, dv = torch.autograd.grad(out, (qr, kr, vr), grad_outputs=dout, allow_unused=False)
    return dq, dk, dv


def dm_attn_varlen_packed_func(
    q, k, v, cu_seqlens_padded, seqlens_actual,
    cu_padded_sq=None, causal=True, softmax_scale=None, mode="matched",
    total_padded_sq: int | None = None,
):
    """Low-level Route-A pre-padded (ALIGN=128) varlen FP8 attention on Hopper SM90.

    Inputs:
      q: (TotalPaddedTokens, H, D) bf16 CUDA
      k, v: (TotalPaddedTokens, Hk, D) bf16 CUDA (H % Hk == 0)
      cu_seqlens_padded: int32 [B + 1], cumulative padded offsets (each sequence padded to ALIGN)
      seqlens_actual: int32 [B], valid token lengths per sequence
      cu_padded_sq: optional int64 [B + 1], cumulative squared padded lengths (computed if None)
      causal: bool (default True)
      softmax_scale: optional float (must be D ** -0.5 if given)
      mode: "matched" (in-kernel matched delta, default) or "stale" (rowsum(dO * O))
      total_padded_sq: optional host int == int(cu_padded_sq[-1]) to avoid D2H sync (CUDA-Graph safe)
    """
    cu, actual, B = _check_varlen_attn_inputs(
        q, k, v, cu_seqlens_padded, seqlens_actual, causal, softmax_scale, mode,
    )
    if cu_padded_sq is None:
        cu_sq = torch.zeros((B + 1,), device=q.device, dtype=torch.int64)
        if B > 0:
            diffs = (cu[1:] - cu[:-1]).to(torch.int64)
            cu_sq[1:] = torch.cumsum(diffs * diffs, dim=0)
    else:
        if (
            not isinstance(cu_padded_sq, torch.Tensor)
            or cu_padded_sq.dtype != torch.int64
            or cu_padded_sq.dim() != 1
            or cu_padded_sq.shape[0] != B + 1
        ):
            raise ValueError(f"delta_matching: cu_padded_sq must be 1-D int64 of length {B + 1}")
        if cu_padded_sq.device != q.device:
            raise ValueError("delta_matching: cu_padded_sq must be on the same device as inputs")
        cu_sq = cu_padded_sq.contiguous()
    return _DMAttnVarlen.apply(q, k, v, cu, actual, cu_sq, total_padded_sq, bool(causal), mode)


def dm_attn_varlen_packed_backward(
    q, k, v, dout, cu_seqlens_padded, seqlens_actual,
    cu_padded_sq=None, causal=True, softmax_scale=None, mode="matched",
    total_padded_sq: int | None = None,
):
    """Run SM90 Route-A pre-padded varlen forward + backward and return (dq, dk, dv)."""
    with torch.enable_grad():
        qr = q.detach().requires_grad_(True)
        kr = k.detach().requires_grad_(True)
        vr = v.detach().requires_grad_(True)
        out = dm_attn_varlen_packed_func(
            qr, kr, vr, cu_seqlens_padded, seqlens_actual,
            cu_padded_sq=cu_padded_sq, causal=causal, softmax_scale=softmax_scale,
            mode=mode, total_padded_sq=total_padded_sq,
        )
        dq, dk, dv = torch.autograd.grad(out, (qr, kr, vr), grad_outputs=dout, allow_unused=False)
    return dq, dk, dv


def dm_attn_varlen_ref(
    q, k, v, cu_seqlens_padded, seqlens_actual,
    causal=True, softmax_scale=None,
):
    """Per-sequence FP32 reference for Route-A packed varlen attention (for tests & verification)."""
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("packed q, k, and v must be 3-D tensors")
    H, Hk = q.shape[1], k.shape[1]
    n_rep = H // Hk
    out = torch.zeros_like(q)
    sm = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    for start, nvalid in zip(cu_seqlens_padded[:-1].tolist(), seqlens_actual.tolist()):
        n = int(nvalid)
        if n == 0:
            continue
        qs = q[start:start + n].transpose(0, 1).float()
        ks = k[start:start + n].transpose(0, 1).float()
        vs = v[start:start + n].transpose(0, 1).float()
        if n_rep > 1:
            ks = ks.repeat_interleave(n_rep, dim=0)
            vs = vs.repeat_interleave(n_rep, dim=0)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * sm
        if causal:
            mask = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[start:start + n] = torch.matmul(probs, vs).transpose(0, 1).to(q.dtype)
    return out
