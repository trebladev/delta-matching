"""The backward on head groups (long context): the backward op materializes its dS' tiles in fp8 over [b*h, s_q, s_k]
(1 GiB at 8k for B1 H16, 64 GiB at 64k), so the call is split per KV-head group or per query head when that workspace
would exceed DM_BWD_WS_LIMIT_GB.  Heads are independent inside the ops (per-query-head dk/dv, fixed-order per-head
reductions), so the concatenation of the per-group results is bitwise the single call's result; in the matched mode the
delta is taken per group as well (pass 0 per group, bitwise the all-heads delta).  At head_dim 128 it is taken once on
all heads instead."""
from __future__ import annotations

import os as _os

import torch

# The backward op materializes its dS' tiles in fp8 over the whole [b*h, s_q, s_k] (1 GiB at
# 8k, 64 GiB at 64k). DM_BWD_HEAD_GROUPS = "auto" (default) calls the op per KV-head group (n_rep query heads) or per
# single query head when the whole-call workspace would exceed DM_BWD_WS_LIMIT_GB (8); "off" never chunks; "kv" /
# "head" force the split. Heads are independent inside the op (per-query-head dk/dv, fixed-order per-head reductions), so
# the concatenation of the per-group results is the single call's result; an 8k call (1 GiB at 16 heads) is not split.
_BWD_GROUPS = _os.environ.get("DM_BWD_HEAD_GROUPS", "auto").strip().lower()
_BWD_WS_LIMIT = float(_os.environ.get("DM_BWD_WS_LIMIT_GB", "8")) * 2 ** 30
# OPT-IN (default 1 = the sequential path above): DM_BWD_STREAMS=K runs the per-
# head-group backward calls round-robin on K CUDA streams, and under the matched delta computes each group's pass 0
# (delta_fp8) on that group's stream right before its pass 1 + pass 2. Heads are independent inside every op and each op
# is deterministic, so the per-group results are bitwise those of the sequential path (tests/test_api.py checks
# it); the streams only let the issue-bound pass 0 and the DRAM-bound pass 2 of one
# group overlap the latency-bound pass 1 of another. Memory: each stream holds its own dS' workspace (B*hp*N*N bytes).
_BWD_STREAMS = max(1, int(_os.environ.get("DM_BWD_STREAMS", "1")))
_bwd_stream_pool = {}


def _bwd_streams(device):
    key = (device.type, device.index)
    if key not in _bwd_stream_pool:
        _bwd_stream_pool[key] = [torch.cuda.Stream(device=device) for _ in range(_BWD_STREAMS)]
    return _bwd_stream_pool[key]


def _bwd_heads_per_call(
    B, H, Hkv, n_rep, N,
    cu_padded_sq=None, total_padded_sq=None,
    causal: bool = False, total_padded: int | None = None, head_dim: int | None = None,
):
    """Query heads per backward call.
    Dense: H (no split), n_rep (per KV group) or 1 (per head).
    Varlen: uses exact causal/full tile workspace and selects the largest multi-KV-group
    or intra-KV-group chunk size that fits DM_BWD_WS_LIMIT_GB."""
    is_varlen = (total_padded_sq is not None) or (cu_padded_sq is not None)
    if total_padded_sq is not None:
        total_sq = float(total_padded_sq)
    elif cu_padded_sq is None:
        total_sq = float(B) * N * N
    else:
        if cu_padded_sq.numel() != B + 1:
            raise ValueError("cu_padded_sq must have shape [B + 1]")
        total_sq = float(cu_padded_sq[-1].item())
    if is_varlen and causal and total_padded is not None and head_dim is not None:
        kbn = 128 if head_dim == 128 else 64
        tiles_per_head = (int(total_sq) // (2 * 64 * kbn)) + (int(total_padded) // 128)
        ws = float(tiles_per_head * (64 * kbn + 4))
    else:
        ws = total_sq
    if _BWD_GROUPS in ("off", "0", "1"):
        return H
    if _BWD_GROUPS == "kv":
        return n_rep
    if _BWD_GROUPS == "head":
        return 1
    if not is_varlen:
        for hp in (H, n_rep, 1):
            if ws * hp <= _BWD_WS_LIMIT:
                return hp
        return 1
    if ws <= 0.0 or ws * H <= _BWD_WS_LIMIT:
        return H
    if ws * n_rep <= _BWD_WS_LIMIT:
        kv_cnt = min(Hkv, max(1, int(_BWD_WS_LIMIT // (ws * n_rep))))
        return kv_cnt * n_rep
    return max(1, min(n_rep, int(_BWD_WS_LIMIT // ws)))


def _bwd_by_head_groups(ops, a, sm, B, H, Hkv, n_rep, N, D, hp, matched_delta=False, causal=True):
    """ops.bwd_fp8_t on hp query heads at a time (hp = n_rep or 1); layouts as bwd_args: dO8/Q8 (B, N, H, D),
    K8kv/V8kv (B, N, Hkv, D), Lse/Dlt (B, H, N), kTtkv (B, Hkv, D, N), Qt/dOt (B, H, D, N), Q8s/dO8s (B, H, nb),
    K8skv/V8skv (B, Hkv, nb); the op returns dq (B, N, h, D), dk/dv (B, N, h, D) per query head.
    matched_delta=True: the group's delta is ops.delta_fp8 on the group (pass 0 per group; Dlt in `a` is ignored), which
    is bitwise the all-heads delta_fp8 (per-head fixed-order reductions); at D 128 pass 0 runs once on all heads instead.
    With DM_BWD_STREAMS=K > 1 the groups run round-robin on K streams (see the note at _BWD_STREAMS)."""
    dO8, Q8, K8kv, V8kv, Lse, Dlt, kTtkv, Qt, dOt, Q8s, K8skv, V8skv, dO8s = a
    Lse3 = Lse.reshape(B, H, N)
    Dlt3 = Dlt.reshape(B, H, N) if Dlt is not None else None     # None on the per-group matched path (pass 0 per group below)
    assert matched_delta or Dlt3 is not None, "the all-heads delta is required unless the delta is taken per group"
    if matched_delta and D == 128:
        # D128: pass 0 once on all heads, sliced per group below (bitwise the per-group delta).
        Dlt3 = ops.delta_fp8(dO8, Q8, K8kv, V8kv, Lse3.contiguous(), kTtkv, Q8s, K8skv, V8skv, dO8s, causal).view(B, H, N)
        matched_delta = False
    groups = list(range(0, H, hp))
    K = min(_BWD_STREAMS, len(groups))
    cur = torch.cuda.current_stream(dO8.device)
    streams = _bwd_streams(dO8.device)[:K] if K > 1 else [cur]
    if K > 1:
        ready = torch.cuda.Event(); ready.record(cur)
        for s in streams:
            s.wait_event(ready)
    outs = []
    for i, h0 in enumerate(groups):
        hs = slice(h0, h0 + hp); g = h0 // n_rep; ks = slice(g, g + 1)
        assert (h0 + hp - 1) // n_rep == g, "a call must stay inside one KV group"
        s = streams[i % K]
        with torch.cuda.stream(s):
            dO8_g, Q8_g, K8_g, V8_g = dO8[:, :, hs].contiguous(), Q8[:, :, hs].contiguous(), K8kv[:, :, ks].contiguous(), V8kv[:, :, ks].contiguous()
            Lse_g, kTt_g = Lse3[:, hs].contiguous(), kTtkv[:, ks].contiguous()
            Q8s_g, K8s_g, V8s_g, dO8s_g = Q8s[:, hs].contiguous(), K8skv[:, ks].contiguous(), V8skv[:, ks].contiguous(), dO8s[:, hs].contiguous()
            if matched_delta:
                Dlt_g = ops.delta_fp8(dO8_g, Q8_g, K8_g, V8_g, Lse_g, kTt_g, Q8s_g, K8s_g, V8s_g, dO8s_g, causal).view(B, hp, N)
            else:
                Dlt_g = Dlt3[:, hs].contiguous()
            out = ops.bwd_fp8_t(dO8_g, Q8_g, K8_g, V8_g, Lse_g, Dlt_g, kTt_g, Qt[:, hs].contiguous(),
                                dOt[:, hs].contiguous(), Q8s_g, K8s_g, V8s_g, dO8s_g, sm, causal)
            if K > 1:
                for t in out:
                    t.record_stream(cur)
            outs.append(out)
    if K > 1:
        for s in streams:
            cur.wait_stream(s)
    return tuple(torch.cat([o[i] for o in outs], dim=2) for i in range(3))


def _bwd_varlen_by_head_groups(
    ops, a, cu, actual, cu_sq, total_padded_sq, sm,
    H, Hkv, n_rep, T, D, hp, matched_delta=False, causal=True,
    cu_out=None, total_out: int | None = None, fold_gqa: bool = False,
):
    """ops.bwd_fp8_t_varlen on hp query heads at a time (multi-KV-group or intra-KV-group);
    packed 3-D layouts: dO8/Q8 (T, H, D), K8kv/V8kv (T, Hkv, D), Lse/Dlt (H, T),
    kTtkv (Hkv, D, T), Qt/dOt (H, D, T), Q8s/dO8s (H, nb_q), K8skv/V8skv (Hkv, nb_k).
    Returns (dq [(T_out, H, D)], dk [(T_out, Hkv|H, D)], dv [(T_out, Hkv|H, D)]) bf16."""
    dO8, Q8, K8kv, V8kv, Lse, Dlt, kTtkv, Qt, dOt, Q8s, K8skv, V8skv, dO8s = a
    assert matched_delta or Dlt is not None, "the all-heads delta is required unless the delta is taken per group"
    if matched_delta and D == 128:
        Dlt = ops.delta_fp8_varlen(
            dO8, Q8, K8kv, V8kv, Lse.contiguous(), kTtkv, Q8s, K8skv, V8skv, dO8s,
            cu, actual, cu_sq, total_padded_sq, causal,
        )
        matched_delta = False

    if hp >= n_rep:
        kv_step = max(1, hp // n_rep)
        chunks = [
            (slice(g * n_rep, min(g + kv_step, Hkv) * n_rep), slice(g, min(g + kv_step, Hkv)))
            for g in range(0, Hkv, kv_step)
        ]
    else:
        chunks = []
        for g in range(Hkv):
            base = g * n_rep
            end = base + n_rep
            for h0 in range(base, end, hp):
                chunks.append((slice(h0, min(h0 + hp, end)), slice(g, g + 1)))

    T_out = T if total_out is None else int(total_out)
    dev = dO8.device
    inline_fold = fold_gqa and (Hkv < H) and (hp >= n_rep)
    dq_out = torch.empty((T_out, H, D), device=dev, dtype=torch.bfloat16)
    dk_out = torch.empty((T_out, Hkv if inline_fold else H, D), device=dev, dtype=torch.bfloat16)
    dv_out = torch.empty((T_out, Hkv if inline_fold else H, D), device=dev, dtype=torch.bfloat16)

    K = min(_BWD_STREAMS, len(chunks))
    cur = torch.cuda.current_stream(dev)
    streams = _bwd_streams(dev)[:K] if K > 1 else [cur]
    if K > 1:
        ready = torch.cuda.Event()
        ready.record(cur)
        for s in streams:
            s.wait_event(ready)
    for i, (hs, ks) in enumerate(chunks):
        s = streams[i % K]
        with torch.cuda.stream(s):
            dO8_g = dO8[:, hs]
            Q8_g = Q8[:, hs]
            K8_g = K8kv[:, ks]
            V8_g = V8kv[:, ks]
            if dO8_g.stride(-1) != 1:
                dO8_g = dO8_g.contiguous()
            if Q8_g.stride(-1) != 1:
                Q8_g = Q8_g.contiguous()
            if K8_g.stride(-1) != 1:
                K8_g = K8_g.contiguous()
            if V8_g.stride(-1) != 1:
                V8_g = V8_g.contiguous()
            Lse_g = Lse[hs].contiguous()
            kTt_g = kTtkv[ks].contiguous()
            Q8s_g = Q8s[hs].contiguous()
            K8s_g = K8skv[ks].contiguous()
            V8s_g = V8skv[ks].contiguous()
            dO8s_g = dO8s[hs].contiguous()
            if matched_delta:
                Dlt_g = ops.delta_fp8_varlen(
                    dO8_g, Q8_g, K8_g, V8_g, Lse_g, kTt_g, Q8s_g, K8s_g, V8s_g, dO8s_g,
                    cu, actual, cu_sq, total_padded_sq, causal,
                )
            else:
                Dlt_g = Dlt[hs].contiguous()
            if cu_out is not None:
                dq_g, dk_g, dv_g = ops.bwd_fp8_t_varlen(
                    dO8_g, Q8_g, K8_g, V8_g, Lse_g, Dlt_g,
                    kTt_g, Qt[hs].contiguous(), dOt[hs].contiguous(),
                    Q8s_g, K8s_g, V8s_g, dO8s_g,
                    cu, actual, cu_sq, total_padded_sq, sm, causal,
                    cu_out, T_out,
                )
            else:
                dq_g, dk_g, dv_g = ops.bwd_fp8_t_varlen(
                    dO8_g, Q8_g, K8_g, V8_g, Lse_g, Dlt_g,
                    kTt_g, Qt[hs].contiguous(), dOt[hs].contiguous(),
                    Q8s_g, K8s_g, V8s_g, dO8s_g,
                    cu, actual, cu_sq, total_padded_sq, sm, causal,
                )
            dq_out[:, hs].copy_(dq_g)
            if inline_fold:
                kv_cnt = ks.stop - ks.start
                dk_out[:, ks].copy_(dk_g.reshape(T_out, kv_cnt, n_rep, D).sum(2))
                dv_out[:, ks].copy_(dv_g.reshape(T_out, kv_cnt, n_rep, D).sum(2))
            else:
                dk_out[:, hs].copy_(dk_g)
                dv_out[:, hs].copy_(dv_g)
            if K > 1:
                dq_g.record_stream(cur)
                dk_g.record_stream(cur)
                dv_g.record_stream(cur)
    if K > 1:
        for s in streams:
            cur.wait_stream(s)
    if fold_gqa and (Hkv < H) and not inline_fold:
        dk_out = dk_out.reshape(T_out, Hkv, n_rep, D).sum(2)
        dv_out = dv_out.reshape(T_out, Hkv, n_rep, D).sum(2)
    return dq_out, dk_out, dv_out
