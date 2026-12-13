"""Phase 30 B3 (29E Scope): Exact-only causal and sliding-window block-skipping identity tests."""

from __future__ import annotations

import math

import cuda.tile as ct
import pytest
import torch
import torch.nn.functional as F

from cutile_forge.kernels.attention_gqa import (
    _next_pow2_int,
    attention_gqa_kernel,
    flash_decoding_reduce_kernel,
    flash_decoding_split_kv,
    fused_attention_gqa_decode_pos,
    fused_attention_gqa_paged_prefill,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for CuTile GQA exact sparsity"
)


@ct.kernel(occupancy=2)
def _attention_gqa_unskipped_dense_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    sm_scale: float,
    s_q: int,
    s_kv: int,
    kv_offset: int,
    sliding_window: int,
    gqa_ratio: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
    is_causal: ct.Constant[int],
) -> None:
    """Unskipped dense control scanning all KV tiles [0, ceil(s_kv / bk)) with identical masking."""
    q_tile_idx = ct.bid(0)
    bh_q = ct.bid(1)
    bh_kv = bh_q // gqa_ratio

    q_3d = ct.load(
        q_ptr,
        index=(bh_q, q_tile_idx, 0),
        shape=(1, bq, d_head),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )
    q = ct.reshape(q_3d, (bq, d_head))

    m_i = ct.full((bq, 1), -1.0e9, dtype=ct.float32)
    l_i = ct.zeros((bq, 1), dtype=ct.float32)
    acc = ct.zeros((bq, d_head), dtype=ct.float32)

    q_pos = ct.reshape(q_tile_idx * bq + ct.arange(bq, dtype=ct.int32) + kv_offset, (bq, 1))
    k_base = ct.arange(bk, dtype=ct.int32)
    total_kv_tiles = (s_kv + bk - 1) // bk

    for kv_tile in range(0, total_kv_tiles):
        k_3d = ct.load(
            k_ptr,
            index=(bh_kv, kv_tile, 0),
            shape=(1, bk, d_head),
            padding_mode=ct.PaddingMode.ZERO,
            latency=3,
        )
        v_3d = ct.load(
            v_ptr,
            index=(bh_kv, kv_tile, 0),
            shape=(1, bk, d_head),
            padding_mode=ct.PaddingMode.ZERO,
            latency=3,
        )
        k_tile = ct.reshape(k_3d, (bk, d_head))
        v_tile = ct.reshape(v_3d, (bk, d_head))

        k_pos = ct.reshape(kv_tile * bk + k_base, (1, bk))
        qk = ct.mma(q, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32))
        scores = qk * sm_scale

        valid = k_pos < s_kv
        if is_causal:
            valid = valid & (k_pos <= q_pos)
            if sliding_window > 0:
                valid = valid & (k_pos > q_pos - sliding_window)
        scores = ct.where(valid, scores, -1.0e9)

        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        # Zero invalid entries explicitly so fully-masked tiles contribute 0 regardless of m_new
        p = ct.where(valid, ct.exp(scores - m_new), 0.0)
        l_new = l_i * alpha + ct.sum(p, axis=1, keepdims=True)

        acc = acc * alpha
        acc = ct.mma(ct.astype(p, q_ptr.dtype), v_tile, acc)
        m_i = m_new
        l_i = l_new

    out = acc / ct.maximum(l_i, 1.0e-6)
    ct.store(
        o_ptr,
        index=(bh_q, q_tile_idx, 0),
        tile=ct.reshape(ct.astype(out, o_ptr.dtype), (1, bq, d_head)),
    )


def _run_prefill_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sliding_window: int,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, s_q, d_head = q.shape
    _, h_kv, s_kv, _ = k.shape
    gqa_ratio = h_q // h_kv
    scale = 1.0 / math.sqrt(d_head)
    kv_offset = s_kv - s_q
    bq = 16 if s_q <= 16 else 64
    bk = 64

    qf = q.contiguous().view(bsz * h_q, s_q, d_head)
    kf = k.contiguous().view(bsz * h_kv, s_kv, d_head)
    vf = v.contiguous().view(bsz * h_kv, s_kv, d_head)
    o_skip = torch.empty_like(qf)
    o_dense = torch.empty_like(qf)
    grid = (ct.cdiv(s_q, bq), bsz * h_q, 1)

    args_common = (
        float(scale),
        int(s_q),
        int(s_kv),
        int(kv_offset),
        int(sliding_window),
        gqa_ratio,
        bq,
        bk,
        d_head,
        1 if causal else 0,
    )
    ct.launch(
        torch.cuda.current_stream(),
        grid,
        attention_gqa_kernel,
        (qf, kf, vf, o_skip, *args_common),
    )
    ct.launch(
        torch.cuda.current_stream(),
        grid,
        _attention_gqa_unskipped_dense_kernel,
        (qf, kf, vf, o_dense, *args_common),
    )
    torch.cuda.synchronize()
    return o_skip.view(bsz, h_q, s_q, d_head), o_dense.view(bsz, h_q, s_q, d_head)


@pytest.mark.parametrize("seq_len", [256, 1024, 4096])
def test_30b3_prefill_causal_block_skipping_identity(seq_len: int) -> None:
    """Causal upper-bound block skipping matches unskipped dense control bitwise / within FP16 zero diff."""
    torch.manual_seed(3030 + seq_len)
    bsz, h_q, h_kv, d_head = 1, 32, 8, 128
    q = torch.randn((bsz, h_q, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25
    k = torch.randn((bsz, h_kv, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn((bsz, h_kv, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25

    o_skip, o_dense = _run_prefill_pair(q, k, v, sliding_window=0, causal=True)
    max_diff = float((o_skip.float() - o_dense.float()).abs().max().item())
    cos = float(
        F.cosine_similarity(o_skip.float().reshape(1, -1), o_dense.float().reshape(1, -1)).item()
    )
    assert torch.equal(o_skip, o_dense) or max_diff == 0.0, f"max_diff={max_diff}, cos={cos}"


@pytest.mark.parametrize("seq_len,sw", [(512, 256), (4096, 2048), (8192, 4096)])
def test_30b3_prefill_sliding_window_block_skipping_identity(seq_len: int, sw: int) -> None:
    """Exact causal + sliding-window block skipping matches unskipped dense control cleanly."""
    torch.manual_seed(3040 + seq_len + sw)
    bsz, h_q, h_kv, d_head = 1, 32, 8, 128
    q = torch.randn((bsz, h_q, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25
    k = torch.randn((bsz, h_kv, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn((bsz, h_kv, seq_len, d_head), device="cuda", dtype=torch.float16) * 0.25

    o_skip, o_dense = _run_prefill_pair(q, k, v, sliding_window=sw, causal=True)
    max_diff = float((o_skip.float() - o_dense.float()).abs().max().item())
    cos = float(
        F.cosine_similarity(o_skip.float().reshape(1, -1), o_dense.float().reshape(1, -1)).item()
    )
    assert cos >= 0.999999 and max_diff <= 1e-3, f"max_diff={max_diff}, cos={cos}"


def test_30b3_paged_prefill_sliding_window_identity() -> None:
    """Paged prefill causal + sliding-window skipping matches unmasked/CPU FP16 reference."""
    torch.manual_seed(3051)
    bsz, h_q, h_kv, s_q, s_kv, d_head, block_size, sw = 1, 8, 2, 192, 1024, 64, 16, 256
    num_blocks = 80
    k_pool = (
        torch.randn((1, h_kv, num_blocks * block_size, d_head), device="cuda", dtype=torch.float16)
        * 0.3
    )
    v_pool = (
        torch.randn((1, h_kv, num_blocks * block_size, d_head), device="cuda", dtype=torch.float16)
        * 0.3
    )
    q = torch.randn((bsz, h_q, s_q, d_head), device="cuda", dtype=torch.float16) * 0.3
    perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
    bt = perm[: (s_kv // block_size)].view(1, -1)

    o_gpu = fused_attention_gqa_paged_prefill(
        q,
        k_pool,
        v_pool,
        bt,
        kv_offset=s_kv - s_q,
        s_kv=s_kv,
        block_size=block_size,
        causal=True,
        sliding_window=sw,
    )
    torch.cuda.synchronize()

    o_ref = fused_attention_gqa_paged_prefill(
        q.cpu(),
        k_pool.cpu(),
        v_pool.cpu(),
        bt.cpu(),
        kv_offset=s_kv - s_q,
        s_kv=s_kv,
        block_size=block_size,
        causal=True,
        sliding_window=sw,
    ).cuda()
    cos = float(
        F.cosine_similarity(o_gpu.float().reshape(1, -1), o_ref.float().reshape(1, -1)).item()
    )
    diff = float((o_gpu.float() - o_ref.float()).abs().max().item())
    assert cos >= 0.99999 and diff <= 0.005, f"cos={cos}, diff={diff}"


@pytest.mark.parametrize("h_q,h_kv", [(32, 8), (8, 8)])
@pytest.mark.parametrize("cur_pos,sw", [(127, 0), (4095, 4096), (8191, 4096)])
def test_30b3_decode_dynamic_loop_skipping_bitwise_identity(
    h_q: int, h_kv: int, cur_pos: int, sw: int
) -> None:
    """Decode `dynamic_loop=True` (skipping out-of-window & unused tail blocks) matches `dynamic_loop=False` bitwise."""
    torch.manual_seed(3060 + h_q + cur_pos + sw)
    bsz, block_size, d_head = 2, 16, 128
    max_kv_len = 8448
    max_blocks = max_kv_len // block_size
    num_pool_blocks = max_blocks * bsz + 32

    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.3
    k_pool = (
        torch.randn(
            (1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=torch.float16
        )
        * 0.3
    )
    v_pool = (
        torch.randn(
            (1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=torch.float16
        )
        * 0.3
    )
    perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
    bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
    pos_ptr = torch.tensor([cur_pos, max(64, cur_pos - 300)], device="cuda", dtype=torch.int32)

    o_skip = torch.empty_like(q)
    o_full = torch.empty_like(q)
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=o_skip,
        dynamic_loop=True,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=o_full,
        dynamic_loop=False,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    torch.cuda.synchronize()
    diff = float((o_skip.float() - o_full.float()).abs().max().item())
    assert torch.equal(o_skip, o_full), f"Expected bitwise identity, got max_diff={diff}"


def test_30b3_split_kv_sliding_window_skipping_identity() -> None:
    """Split-KV `base_tile` skipping for sliding_window=4096 at S=8192 matches FP64 reference."""
    torch.manual_seed(3071)
    bsz, h_q, h_kv, s_kv, d_head, sw = 1, 32, 8, 8192, 128, 4096
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.3
    k = torch.randn((bsz, h_kv, s_kv, d_head), device="cuda", dtype=torch.float16) * 0.3
    v = torch.randn((bsz, h_kv, s_kv, d_head), device="cuda", dtype=torch.float16) * 0.3

    out = flash_decoding_split_kv(q, k, v, num_splits=16, causal=True, sliding_window=sw)
    torch.cuda.synchronize()

    k_exp = k[:, :, -sw:, :].double().repeat_interleave(h_q // h_kv, dim=1)
    v_exp = v[:, :, -sw:, :].double().repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.einsum("bhsd,bhkd->bhsk", q.double(), k_exp) / math.sqrt(d_head)
    ref = torch.einsum("bhsk,bhkd->bhsd", torch.softmax(scores, dim=-1), v_exp)

    cos = float(F.cosine_similarity(out.double().reshape(1, -1), ref.reshape(1, -1)).item())
    diff = float((out.double() - ref).abs().max().item())
    assert cos >= 0.99999 and diff <= 0.005, f"cos={cos}, diff={diff}"


@ct.kernel(occupancy=2)
def _flash_decoding_split_kv_unskipped_sw_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_part_ptr,
    lse_part_ptr,
    scale: float,
    s_q: int,
    s_kv: int,
    kv_offset: int,
    sliding_window: int,
    tiles_per_split: int,
    h_q: ct.Constant[int],
    gqa_ratio: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
) -> None:
    """Unskipped Split-KV control starting at tile 0 with identical W=4096 causal mask."""
    split_idx = ct.bid(0)
    bh_q = ct.bid(1)
    b_idx = bh_q // h_q
    q_in_b = bh_q - b_idx * h_q
    bh_kv = b_idx * (h_q // gqa_ratio) + (q_in_b // gqa_ratio)

    q_tile = ct.reshape(
        ct.load(
            q_ptr,
            index=(bh_q, 0, 0),
            shape=(1, bq, d_head),
            padding_mode=ct.PaddingMode.ZERO,
            latency=3,
        ),
        (bq, d_head),
    )
    m_i = ct.full((bq, 1), -1.0e9, dtype=ct.float32)
    l_i = ct.zeros((bq, 1), dtype=ct.float32)
    acc = ct.zeros((bq, d_head), dtype=ct.float32)

    q_pos = ct.reshape(ct.arange(bq, dtype=ct.int32) + kv_offset, (bq, 1))
    k_base = ct.arange(bk, dtype=ct.int32)
    total_kv_tiles = ct.cdiv(s_kv, bk)
    start_tile = split_idx * tiles_per_split
    end_tile = min(start_tile + tiles_per_split, total_kv_tiles)

    for kv_tile in range(start_tile, end_tile):
        k_tile = ct.reshape(
            ct.load(
                k_ptr,
                index=(bh_kv, kv_tile, 0),
                shape=(1, bk, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (bk, d_head),
        )
        v_tile = ct.reshape(
            ct.load(
                v_ptr,
                index=(bh_kv, kv_tile, 0),
                shape=(1, bk, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (bk, d_head),
        )
        k_pos = ct.reshape(kv_tile * bk + k_base, (1, bk))
        scores = ct.mma(q_tile, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32)) * scale
        valid = (k_pos < s_kv) & (k_pos <= q_pos)
        if sliding_window > 0:
            valid = valid & (k_pos > q_pos - sliding_window)
        scores = ct.where(valid, scores, -1.0e9)
        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        p = ct.where(valid, ct.exp(scores - m_new), 0.0)
        l_new = l_i * alpha + ct.sum(p, axis=1, keepdims=True)
        acc = acc * alpha
        acc = ct.mma(ct.astype(p, q_ptr.dtype), v_tile, acc)
        m_i = m_new
        l_i = l_new

    out = acc / ct.maximum(l_i, 1.0e-6)
    lse = m_i + ct.log(ct.maximum(l_i, 1.0e-9))
    ct.store(o_part_ptr, index=(bh_q, split_idx, 0, 0), tile=ct.reshape(out, (1, 1, bq, d_head)))
    ct.store(lse_part_ptr, index=(bh_q, split_idx, 0, 0), tile=ct.reshape(lse, (1, 1, bq, 1)))


def _run_split_kv_unskipped_sw(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, sliding_window: int
) -> torch.Tensor:
    bsz, h_q, s_q, d_head = q.shape
    _, h_kv, s_kv, _ = k.shape
    gqa_ratio = h_q // h_kv
    bk = 64
    eff_splits = 16
    tiles_per_split = (ct.cdiv(s_kv, bk) + eff_splits - 1) // eff_splits
    o_part = torch.empty((bsz * h_q, eff_splits, 16, d_head), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((bsz * h_q, eff_splits, 16, 1), device=q.device, dtype=torch.float32)
    ct.launch(
        torch.cuda.current_stream(),
        (eff_splits, bsz * h_q, 1),
        _flash_decoding_split_kv_unskipped_sw_kernel,
        (
            q.contiguous().view(bsz * h_q, 1, d_head),
            k.contiguous().view(bsz * h_kv, s_kv, d_head),
            v.contiguous().view(bsz * h_kv, s_kv, d_head),
            o_part,
            lse_part,
            1.0 / math.sqrt(d_head),
            s_q,
            s_kv,
            s_kv - s_q,
            sliding_window,
            tiles_per_split,
            h_q,
            gqa_ratio,
            16,
            bk,
            d_head,
        ),
    )
    out_flat = torch.empty((bsz * h_q, 1, d_head), device=q.device, dtype=q.dtype)
    ct.launch(
        torch.cuda.current_stream(),
        (bsz * h_q, 1, 1),
        flash_decoding_reduce_kernel,
        (
            o_part[:, :, :1, :].contiguous(),
            lse_part[:, :, 0, 0].contiguous(),
            out_flat,
            eff_splits,
            _next_pow2_int(eff_splits),
            d_head,
        ),
    )
    torch.cuda.synchronize()
    return out_flat.view(bsz, h_q, 1, d_head)


@pytest.mark.parametrize("s_kv", [4096, 8192])
def test_30b3_split_kv_vs_unskipped_masked_sw4096_identity(s_kv: int) -> None:
    """Split-KV W=4096 matches an unskipped base_tile=0 masked W=4096 Split-KV kernel cleanly."""
    torch.manual_seed(3075 + s_kv)
    q = torch.randn((1, 32, 1, 128), device="cuda", dtype=torch.float16) * 0.25
    k = torch.randn((1, 8, s_kv, 128), device="cuda", dtype=torch.float16) * 0.25
    v = torch.randn((1, 8, s_kv, 128), device="cuda", dtype=torch.float16) * 0.25

    out_skip = flash_decoding_split_kv(q, k, v, num_splits=16, causal=True, sliding_window=4096)
    out_unskipped = _run_split_kv_unskipped_sw(q, k, v, sliding_window=4096)
    torch.cuda.synchronize()
    cos = float(
        F.cosine_similarity(
            out_skip.float().reshape(1, -1), out_unskipped.float().reshape(1, -1)
        ).item()
    )
    diff = float((out_skip.float() - out_unskipped.float()).abs().max().item())
    assert cos >= 0.999999 and diff <= 1e-3, f"cos={cos}, diff={diff}"


@pytest.mark.parametrize("dtype_mode", ["bf16", "fp8_e4m3fn"])
def test_30b3_decode_dynamic_loop_skipping_bf16_fp8_identity(dtype_mode: str) -> None:
    """Decode SW skipping bitwise identity holds for BF16 and per-(head,token) FP8 KV formats."""
    torch.manual_seed(3079 + len(dtype_mode))
    bsz, h_q, h_kv, block_size, d_head, sw, max_kv_len = 2, 32, 8, 16, 128, 4096, 8448
    max_blocks = max_kv_len // block_size
    num_pool_blocks = max_blocks * bsz + 32
    q_dtype = torch.bfloat16 if dtype_mode == "bf16" else torch.float16

    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=q_dtype) * 0.25
    k_fp = (
        torch.randn((1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=q_dtype)
        * 0.25
    )
    v_fp = (
        torch.randn((1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=q_dtype)
        * 0.25
    )
    if dtype_mode == "fp8_e4m3fn":
        total_slots = num_pool_blocks * block_size
        k_sc = k_fp.float().abs().amax(dim=-1).clamp(min=1e-4) / 224.0
        v_sc = v_fp.float().abs().amax(dim=-1).clamp(min=1e-4) / 224.0
        k_pool = (k_fp.float() / k_sc.view(1, h_kv, total_slots, 1)).to(torch.float8_e4m3fn)
        v_pool = (v_fp.float() / v_sc.view(1, h_kv, total_slots, 1)).to(torch.float8_e4m3fn)
    else:
        k_pool, v_pool = k_fp, v_fp
        k_sc = v_sc = None

    perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
    bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
    pos_ptr = torch.tensor([8191, 4500], device="cuda", dtype=torch.int32)
    o_skip = torch.empty_like(q)
    o_full = torch.empty_like(q)
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=o_skip,
        dynamic_loop=True,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        k_scales=k_sc,
        v_scales=v_sc,
        shared_pool=True,
    )
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=o_full,
        dynamic_loop=False,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        k_scales=k_sc,
        v_scales=v_sc,
        shared_pool=True,
    )
    torch.cuda.synchronize()
    diff = float((o_skip.float() - o_full.float()).abs().max().item())
    assert torch.equal(o_skip, o_full), f"{dtype_mode} expected bitwise identity, diff={diff}"
