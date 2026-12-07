"""Tests for native unpadded external I/O over internal block-aligned (ALIGN=128) FP8 SM90 kernels,
cross-sequence LPT sorting, causal dS8 compression, multi-KV-group head splitting, and flash_attn_varlen_func."""
import pytest
import torch

from delta_matching import (
    dm_attn_varlen_func,
    dm_attn_varlen_packed_func,
    flash_attn_varlen_func,
    make_varlen_plan,
    pack_varlen_sequences,
    unpack_varlen_tensor,
)
from delta_matching.split import _bwd_heads_per_call
from delta_matching.varlen import kmean_varlen, _kmean_varlen_serial_kernel

BF = torch.bfloat16
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="needs a Hopper (SM90) CUDA device",
)


def _make_unpadded_and_packed(lens, H, Hk, D, seed=0):
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(seed)
    ql = [torch.randn(n, H, D, generator=g).to(dev, BF) for n in lens]
    kl = [(torch.randn(n, Hk, D, generator=g) + (i + 1) * 0.75).to(dev, BF) for i, n in enumerate(lens)]
    vl = [torch.randn(n, Hk, D, generator=g).to(dev, BF) for n in lens]
    dol = [torch.randn(n, H, D, generator=g).to(dev, BF) for n in lens]

    cu_unpad = torch.zeros((len(lens) + 1,), device=dev, dtype=torch.int32)
    if lens:
        cu_unpad[1:] = torch.cumsum(torch.tensor(lens, device=dev, dtype=torch.int32), dim=0)
    q_u = torch.cat(ql, dim=0) if sum(lens) > 0 else torch.empty((0, H, D), device=dev, dtype=BF)
    k_u = torch.cat(kl, dim=0) if sum(lens) > 0 else torch.empty((0, Hk, D), device=dev, dtype=BF)
    v_u = torch.cat(vl, dim=0) if sum(lens) > 0 else torch.empty((0, Hk, D), device=dev, dtype=BF)
    do_u = torch.cat(dol, dim=0) if sum(lens) > 0 else torch.empty((0, H, D), device=dev, dtype=BF)

    qp, kp, vp, cu_pad, actual, cu_sq = pack_varlen_sequences(ql, kl, vl)
    dop = torch.zeros_like(qp)
    for b, (st, n) in enumerate(zip(cu_pad[:-1].tolist(), lens)):
        if n > 0:
            dop[st:st + n] = dol[b]
    return (q_u, k_u, v_u, do_u, cu_unpad), (qp, kp, vp, dop, cu_pad, actual, cu_sq)


@pytest.mark.parametrize("D,lens", [
    (128, [1, 13, 64, 65, 127, 128, 129, 255, 256, 300, 513]),
    (128, [0, 0, 17, 0, 257, 0]),
    (128, [64, 128, 384, 1024]),
    (256, [1, 31, 64, 95, 128, 129, 257, 400]),
    (256, [0, 45, 0, 200, 0]),
])
@pytest.mark.parametrize("H,Hk", [(4, 4), (8, 2)])
@pytest.mark.parametrize("causal,mode", [(True, "matched"), (True, "stale"), (False, "matched"), (False, "stale")])
@pytest.mark.parametrize("sort_lpt", [True, False])
def test_unpadded_bitwise_matches_packed(D, lens, H, Hk, causal, mode, sort_lpt):
    """FlashAttention-aligned dm_attn_varlen_func (both sort_lpt=True and False) must match packed
    dm_attn_varlen_packed_func BITWISE on O, dQ, dK, dV across D=128/256, MHA/GQA, causal/non-causal, matched/stale."""
    (q_u, k_u, v_u, do_u, cu_u), (qp, kp, vp, dop, cu_p, actual, cu_sq) = _make_unpadded_and_packed(
        lens, H, Hk, D, seed=D * 1000 + H * 100 + len(lens) * 10 + int(causal) * 3 + (mode == "matched"),
    )

    qp_r = qp.detach().clone().requires_grad_(True)
    kp_r = kp.detach().clone().requires_grad_(True)
    vp_r = vp.detach().clone().requires_grad_(True)
    o_p = dm_attn_varlen_packed_func(qp_r, kp_r, vp_r, cu_p, actual, cu_padded_sq=cu_sq, causal=causal, mode=mode)
    dqp, dkp, dvp = torch.autograd.grad(o_p, (qp_r, kp_r, vp_r), grad_outputs=dop)
    o_ref = torch.cat(unpack_varlen_tensor(o_p, cu_p, actual), dim=0)
    dq_ref = torch.cat(unpack_varlen_tensor(dqp, cu_p, actual), dim=0)
    dk_ref = torch.cat(unpack_varlen_tensor(dkp, cu_p, actual), dim=0)
    dv_ref = torch.cat(unpack_varlen_tensor(dvp, cu_p, actual), dim=0)

    qu_r = q_u.detach().clone().requires_grad_(True)
    ku_r = k_u.detach().clone().requires_grad_(True)
    vu_r = v_u.detach().clone().requires_grad_(True)
    max_s = max(lens) if lens else 0
    o_u = dm_attn_varlen_func(
        qu_r, ku_r, vu_r, cu_u, cu_u, max_s, max_s,
        causal=causal, mode=mode, sort_lpt=sort_lpt,
    )
    dqu, dku, dvu = torch.autograd.grad(o_u, (qu_r, ku_r, vu_r), grad_outputs=do_u)

    assert o_u.shape == q_u.shape
    assert torch.equal(o_u, o_ref)
    assert torch.equal(dqu, dq_ref)
    assert torch.equal(dku, dk_ref)
    assert torch.equal(dvu, dv_ref)


@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("hp_target", [16, 8, 4, 2, 1])
def test_unpadded_head_group_split_bitwise(monkeypatch, D, hp_target):
    """Multi-KV-group (hp=16, 8, 4) and intra-KV-group (hp=2, 1) head splits must be bitwise identical to unsplit."""
    H, Hk = 16, 4
    lens = [37, 257, 128, 600, 0, 191]
    (q_u, k_u, v_u, do_u, cu_u), _ = _make_unpadded_and_packed(lens, H, Hk, D, seed=777 + D)
    plan = make_varlen_plan(cu_u, head_dim=D, sort_lpt=True)

    monkeypatch.setattr("delta_matching.split._BWD_GROUPS", "off")
    q0 = q_u.detach().clone().requires_grad_(True)
    k0 = k_u.detach().clone().requires_grad_(True)
    v0 = v_u.detach().clone().requires_grad_(True)
    o0 = dm_attn_varlen_func(q0, k0, v0, cu_u, causal=True, mode="matched", plan=plan)
    dq0, dk0, dv0 = torch.autograd.grad(o0, (q0, k0, v0), grad_outputs=do_u)

    monkeypatch.setattr("delta_matching.split._BWD_GROUPS", "auto")
    kbn = 128 if D == 128 else 64
    tiles_per_head = (plan["total_padded_sq"] // (2 * 64 * kbn)) + (plan["total_padded"] // 128)
    ws_per_head = tiles_per_head * (64 * kbn + 4)
    monkeypatch.setattr("delta_matching.split._BWD_WS_LIMIT", float(ws_per_head * hp_target + 1))
    got_hp = _bwd_heads_per_call(
        len(lens), H, Hk, H // Hk, plan["total_padded"],
        cu_padded_sq=plan["cu_padded_sq"], total_padded_sq=plan["total_padded_sq"],
        causal=True, total_padded=plan["total_padded"], head_dim=D,
    )
    assert got_hp == hp_target

    q1 = q_u.detach().clone().requires_grad_(True)
    k1 = k_u.detach().clone().requires_grad_(True)
    v1 = v_u.detach().clone().requires_grad_(True)
    o1 = dm_attn_varlen_func(q1, k1, v1, cu_u, causal=True, mode="matched", plan=plan)
    dq1, dk1, dv1 = torch.autograd.grad(o1, (q1, k1, v1), grad_outputs=do_u)

    assert torch.equal(o1, o0)
    assert torch.equal(dq1, dq0)
    assert torch.equal(dk1, dk0)
    assert torch.equal(dv1, dv0)


def test_kmean_varlen_parallel_1d_matches_serial_bitwise():
    """Verify the 1-D O(T) kmean_varlen partial+fold path (avg > 512) matches serial bitwise."""
    dev = "cuda"
    lens = [600, 1024, 513, 0, 777, 1500, 64, 900]
    Hk, D = 8, 128
    g = torch.Generator(device="cpu").manual_seed(99)
    kl = [torch.randn(n, Hk, D, generator=g).to(dev, BF) for n in lens]
    cu_u = torch.zeros((len(lens) + 1,), device=dev, dtype=torch.int32)
    cu_u[1:] = torch.cumsum(torch.tensor(lens, device=dev, dtype=torch.int32), dim=0)
    k_u = torch.cat(kl, dim=0)
    plan = make_varlen_plan(cu_u, head_dim=D, sort_lpt=True)

    km_par = kmean_varlen(
        k_u, plan["cu_seqlens_padded"], plan["seqlens_actual"],
        cu_seqlens_src=plan["cu_seqlens_src"], total_padded=plan["total_padded"],
    )
    km_ser = torch.zeros_like(km_par)
    B = len(lens)
    _kmean_varlen_serial_kernel[(B * Hk, D // 64)](
        k_u, plan["cu_seqlens_src"], plan["seqlens_actual"], km_ser,
        Hk, k_u.stride(0), k_u.stride(1), k_u.stride(2),
        D=D, BD=64,
    )
    assert torch.equal(km_par, km_ser)


def test_flash_attn_varlen_func_fa2_fa3_alignment_and_cudagraph():
    """Verify FA2 positional/keyword, FA3 seqused_q/k with slack, error validation, and CUDA Graph capture."""
    dev = "cuda"
    H, Hk, D = 8, 2, 128
    lens = [130, 0, 290, 75]
    (q_u, k_u, v_u, do_u, cu_u), (qp, kp, vp, dop, cu_p, actual, cu_sq) = _make_unpadded_and_packed(
        lens, H, Hk, D, seed=42,
    )
    max_s = max(lens)

    # 1) FA2 positional call: (q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, softmax_scale, causal, window_size, softcap, alibi, det, ret_probs, block_table)
    q0 = q_u.detach().clone().requires_grad_(True)
    k0 = k_u.detach().clone().requires_grad_(True)
    v0 = v_u.detach().clone().requires_grad_(True)
    o0 = flash_attn_varlen_func(
        q0, k0, v0, cu_u, cu_u, max_s, max_s,
        0.0, None, True, (-1, -1), 0.0, None, True, False, None,
    )
    dq0, dk0, dv0 = torch.autograd.grad(o0, (q0, k0, v0), grad_outputs=do_u)

    # 2) FA3 seqused_q/seqused_k call with slack tokens (non-ALIGN arbitrary slot sizes: +17 slack each)
    slots = [n + 17 for n in lens]
    cu_slot = torch.zeros((len(lens) + 1,), device=dev, dtype=torch.int32)
    cu_slot[1:] = torch.cumsum(torch.tensor(slots, device=dev, dtype=torch.int32), dim=0)
    T_slot = int(cu_slot[-1])
    q_s = torch.randn((T_slot, H, D), device=dev, dtype=BF)
    k_s = torch.randn((T_slot, Hk, D), device=dev, dtype=BF)
    v_s = torch.randn((T_slot, Hk, D), device=dev, dtype=BF)
    do_s = torch.randn((T_slot, H, D), device=dev, dtype=BF)
    pos_u = 0
    for b, n in enumerate(lens):
        st = int(cu_slot[b])
        if n > 0:
            q_s[st:st + n] = q_u[pos_u:pos_u + n]
            k_s[st:st + n] = k_u[pos_u:pos_u + n]
            v_s[st:st + n] = v_u[pos_u:pos_u + n]
            do_s[st:st + n] = do_u[pos_u:pos_u + n]
            pos_u += n
    q_sr = q_s.detach().clone().requires_grad_(True)
    k_sr = k_s.detach().clone().requires_grad_(True)
    v_sr = v_s.detach().clone().requires_grad_(True)
    o_s = flash_attn_varlen_func(
        q_sr, k_sr, v_sr, cu_slot, cu_slot, max_s, max_s,
        causal=True, seqused_q=actual, seqused_k=actual, deterministic=True,
    )
    dq_s, dk_s, dv_s = torch.autograd.grad(o_s, (q_sr, k_sr, v_sr), grad_outputs=do_s)
    pos_u = 0
    for b, n in enumerate(lens):
        st, ed = int(cu_slot[b]), int(cu_slot[b + 1])
        if n > 0:
            assert torch.equal(o_s[st:st + n], o0[pos_u:pos_u + n])
            assert torch.equal(dq_s[st:st + n], dq0[pos_u:pos_u + n])
            assert torch.equal(dk_s[st:st + n], dk0[pos_u:pos_u + n])
            assert torch.equal(dv_s[st:st + n], dv0[pos_u:pos_u + n])
            pos_u += n
        assert torch.count_nonzero(o_s[st + n:ed]) == 0
        assert torch.count_nonzero(dq_s[st + n:ed]) == 0
        assert torch.count_nonzero(dk_s[st + n:ed]) == 0
        assert torch.count_nonzero(dv_s[st + n:ed]) == 0

    # 3) Unsupported FA2/FA3 args raise NotImplementedError
    with pytest.raises(NotImplementedError):
        flash_attn_varlen_func(q_u, k_u, v_u, cu_u, cu_u, max_s, max_s, dropout_p=0.1)
    with pytest.raises(NotImplementedError):
        flash_attn_varlen_func(q_u, k_u, v_u, cu_u, cu_u, max_s, max_s, window_size=(64, 0))
    with pytest.raises(NotImplementedError):
        flash_attn_varlen_func(q_u, k_u, v_u, cu_u, cu_u, max_s, max_s, block_table=torch.zeros(1))
    with pytest.raises(NotImplementedError):
        flash_attn_varlen_func(q_u, k_u, v_u, cu_u, cu_u, max_s, max_s, return_attn_probs=True)

    # 4) Empty batch / all-zero lengths
    cu_zero = torch.zeros((3,), device=dev, dtype=torch.int32)
    q_e = torch.empty((0, H, D), device=dev, dtype=BF, requires_grad=True)
    k_e = torch.empty((0, Hk, D), device=dev, dtype=BF, requires_grad=True)
    v_e = torch.empty((0, Hk, D), device=dev, dtype=BF, requires_grad=True)
    o_e = flash_attn_varlen_func(q_e, k_e, v_e, cu_zero, cu_zero, 0, 0, causal=True)
    assert o_e.shape == (0, H, D)
    dq_e, dk_e, dv_e = torch.autograd.grad(o_e, (q_e, k_e, v_e), grad_outputs=torch.empty_like(o_e))
    assert dq_e.shape == (0, H, D) and dk_e.shape == (0, Hk, D) and dv_e.shape == (0, Hk, D)

    # 5) CUDA Graph capture with reusable plan (zero D2H sync)
    plan = make_varlen_plan(cu_u, head_dim=D, sort_lpt=True)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        q_g = q_u.detach().clone().requires_grad_(True)
        k_g = k_u.detach().clone().requires_grad_(True)
        v_g = v_u.detach().clone().requires_grad_(True)
        for _ in range(2):
            o_w = flash_attn_varlen_func(q_g, k_g, v_g, cu_u, cu_u, max_s, max_s, causal=True, mode="matched", plan=plan)
            torch.autograd.grad(o_w, (q_g, k_g, v_g), grad_outputs=do_u)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            o_c = flash_attn_varlen_func(q_g, k_g, v_g, cu_u, cu_u, max_s, max_s, causal=True, mode="matched", plan=plan)
            dq_c, dk_c, dv_c = torch.autograd.grad(o_c, (q_g, k_g, v_g), grad_outputs=do_u)
        g.replay()
    torch.cuda.current_stream(dev).wait_stream(s)
    assert torch.equal(o_c, o0)
    assert torch.equal(dq_c, dq0)
    assert torch.equal(dk_c, dk0)
    assert torch.equal(dv_c, dv0)


@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("n_rep", [2, 4, 8])
def test_gqa_fold_dkv_varlen_bitwise(D, n_rep):
    """Fused Triton GQA dK/dV fold must match ATen .reshape(...).sum(2) bitwise at T >= 1024."""
    from delta_matching.varlen import gqa_fold_dkv_varlen
    dev = "cuda"
    T = 1537
    Hk = 4
    H = Hk * n_rep
    g = torch.Generator(device="cpu").manual_seed(D * 10 + n_rep)
    dk = torch.randn((T, H, D), generator=g).to(dev, BF)
    dv = torch.randn((T, H, D), generator=g).to(dev, BF)
    dk[0, :, 0] = -0.0
    rk = dk.reshape(T, Hk, n_rep, D).sum(2)
    rv = dv.reshape(T, Hk, n_rep, D).sum(2)
    ok, ov = gqa_fold_dkv_varlen(dk, dv, n_rep)
    assert torch.equal(ok, rk)
    assert torch.equal(ov, rv)
    # Also test writing directly into a strided head slice (used by split.py inline fold)
    buf_k = torch.empty((T, Hk * 2, D), device=dev, dtype=BF)
    buf_v = torch.empty((T, Hk * 2, D), device=dev, dtype=BF)
    gqa_fold_dkv_varlen(dk, dv, n_rep, out_k=buf_k[:, 1:1 + Hk], out_v=buf_v[:, 1:1 + Hk])
    assert torch.equal(buf_k[:, 1:1 + Hk], rk)
    assert torch.equal(buf_v[:, 1:1 + Hk], rv)


@pytest.mark.parametrize("D", [128, 256])
def test_varlen_nograd_inference_bitwise_matches_grad(D):
    """Under torch.no_grad() (skipping Qt/kTt), forward output must match grad-enabled forward bitwise."""
    H, Hk = (16, 4) if D == 256 else (32, 8)
    lens = [130, 0, 513, 256, 65]
    (q_u, k_u, v_u, _, cu_u), _ = _make_unpadded_and_packed(lens, H, Hk, D, seed=1234 + D)
    plan = make_varlen_plan(cu_u, head_dim=D, sort_lpt=True)
    qr = q_u.detach().clone().requires_grad_(True)
    kr = k_u.detach().clone().requires_grad_(True)
    vr = v_u.detach().clone().requires_grad_(True)
    o_grad = dm_attn_varlen_func(qr, kr, vr, cu_u, causal=True, mode="matched", plan=plan)
    with torch.no_grad():
        o_infer = dm_attn_varlen_func(q_u, k_u, v_u, cu_u, causal=True, mode="matched", plan=plan)
    assert torch.equal(o_infer, o_grad)

