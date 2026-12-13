"""FlashAttention-2 style Grouped-Query Attention (GQA 32:8) in CuTile."""

from __future__ import annotations

import math
import os

import cuda.tile as ct
import torch

_DUMMY_SCALE_1X1: dict[torch.device, torch.Tensor] = {}
_DUMMY_POS_META_2: dict[torch.device, torch.Tensor] = {}


def _force_ungrouped_gqa() -> bool:
    """Return True when runtime env var disables grouped GQA decode dispatch."""
    return os.environ.get("CUTILE_FORCE_UNGROUPED_GQA", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _get_dummy_scale_1x1(device: torch.device) -> torch.Tensor:
    t = _DUMMY_SCALE_1X1.get(device)
    if t is None:
        t = torch.ones((1, 1), device=device, dtype=torch.float32)
        _DUMMY_SCALE_1X1[device] = t
    return t


def _get_dummy_pos_meta_2(device: torch.device) -> torch.Tensor:
    t = _DUMMY_POS_META_2.get(device)
    if t is None:
        t = torch.zeros((2,), device=device, dtype=torch.int32)
        _DUMMY_POS_META_2[device] = t
    return t


@ct.kernel(occupancy=2)
def attention_gqa_kernel(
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
    """FlashAttention-2 tiled GQA kernel with online softmax and optional sliding window."""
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

    max_k = (q_tile_idx + 1) * bq + kv_offset if is_causal else s_kv
    if max_k > s_kv:
        max_k = s_kv
    min_k = 0
    if is_causal and sliding_window > 0:
        cand_min = q_tile_idx * bq + kv_offset - sliding_window + 1
        if cand_min > 0:
            min_k = cand_min
    start_tile = min_k // bk
    num_kv_tiles = (max_k + bk - 1) // bk

    for kv_tile in range(start_tile, num_kv_tiles):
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
        if is_causal and sliding_window > 0:
            if kv_tile * bk < min_k:
                valid_col = ct.reshape(k_pos >= min_k, (bk, 1))
                k_tile = ct.where(valid_col, k_tile, ct.astype(0.0, q_ptr.dtype))
                v_tile = ct.where(valid_col, v_tile, ct.astype(0.0, q_ptr.dtype))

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
        p = ct.exp(scores - m_new)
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


@ct.kernel(occupancy=2)
def flash_decoding_split_kv_kernel(
    q_ptr,  # (B * H_q, S_q, D)
    k_ptr,  # (B * H_kv, S_kv, D)
    v_ptr,  # (B * H_kv, S_kv, D)
    k_scales_ptr,  # (B, S_kv) float32 or dummy (1, 1)
    v_scales_ptr,  # (B, S_kv) float32 or dummy (1, 1)
    o_part_ptr,  # (B * H_q, num_splits, bq, D) fp32
    lse_part_ptr,  # (B * H_q, num_splits, bq, 1) fp32
    scale: float,
    s_q: int,
    s_kv: int,
    kv_offset: int,
    base_tile: int,
    sliding_window: int,
    tiles_per_split: int,
    h_q: ct.Constant[int],
    gqa_ratio: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
    is_causal: ct.Constant[int],
    has_sw_edge: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
) -> None:
    """FlashDecoding Split-KV kernel: parallelizes long-context decode across 170 SMs."""
    split_idx = ct.bid(0)
    bh_q = ct.bid(1)
    b_idx = bh_q // h_q
    bh_kv = bh_q // gqa_ratio

    q_tile = ct.reshape(
        ct.load(
            q_ptr,
            index=(bh_q, 0, 0),
            shape=(1, bq, d_head),
            padding_mode=ct.PaddingMode.ZERO,
        ),
        (bq, d_head),
    )

    m_i = ct.full((bq, 1), -1.0e9, dtype=ct.float32)
    l_i = ct.zeros((bq, 1), dtype=ct.float32)
    acc = ct.zeros((bq, d_head), dtype=ct.float32)

    q_pos = ct.reshape(ct.arange(bq, dtype=ct.int32) + kv_offset, (bq, 1))
    k_base = ct.arange(bk, dtype=ct.int32)
    total_kv_tiles = ct.cdiv(s_kv, bk)
    start_tile = base_tile + split_idx * tiles_per_split
    end_tile = min(start_tile + tiles_per_split, total_kv_tiles)
    min_k = (
        ct.maximum(0, kv_offset - sliding_window + 1) if (is_causal and sliding_window > 0) else 0
    )

    for kv_tile in range(start_tile, end_tile):
        k_raw = ct.reshape(
            ct.load(
                k_ptr,
                index=(bh_kv, kv_tile, 0),
                shape=(1, bk, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (bk, d_head),
        )
        v_raw = ct.reshape(
            ct.load(
                v_ptr,
                index=(bh_kv, kv_tile, 0),
                shape=(1, bk, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (bk, d_head),
        )
        if has_kv_scales:
            k_sc = ct.reshape(
                ct.load(
                    k_scales_ptr,
                    index=(b_idx, kv_tile),
                    shape=(1, bk),
                    padding_mode=ct.PaddingMode.ZERO,
                ),
                (bk, 1),
            )
            v_sc = ct.reshape(
                ct.load(
                    v_scales_ptr,
                    index=(b_idx, kv_tile),
                    shape=(1, bk),
                    padding_mode=ct.PaddingMode.ZERO,
                ),
                (bk, 1),
            )
            k_tile = ct.astype(ct.astype(k_raw, ct.float32) * k_sc, q_ptr.dtype)
            v_tile = ct.astype(ct.astype(v_raw, ct.float32) * v_sc, q_ptr.dtype)
        else:
            k_tile = ct.astype(k_raw, q_ptr.dtype)
            v_tile = ct.astype(v_raw, q_ptr.dtype)
        k_pos = ct.reshape(kv_tile * bk + k_base, (1, bk))
        if has_sw_edge:
            if kv_tile * bk < min_k:
                valid_col = ct.reshape(k_pos >= min_k, (bk, 1))
                k_tile = ct.where(valid_col, k_tile, ct.astype(0.0, q_ptr.dtype))
                v_tile = ct.where(valid_col, v_tile, ct.astype(0.0, q_ptr.dtype))

        scores = ct.mma(q_tile, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32))
        scores = scores * scale

        valid = k_pos < s_kv
        if is_causal:
            valid = valid & (k_pos <= q_pos)
            if sliding_window > 0:
                valid = valid & (k_pos > q_pos - sliding_window)
        scores = ct.where(valid, scores, -1.0e9)

        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        p = ct.exp(scores - m_new)
        l_new = l_i * alpha + ct.sum(p, axis=1, keepdims=True)

        acc = acc * alpha
        acc = ct.mma(ct.astype(p, q_ptr.dtype), v_tile, acc)
        m_i = m_new
        l_i = l_new

    out = acc / ct.maximum(l_i, 1.0e-6)
    lse = m_i + ct.log(ct.maximum(l_i, 1.0e-6))
    ct.store(
        o_part_ptr,
        index=(bh_q, split_idx, 0, 0),
        tile=ct.reshape(out, (1, 1, bq, d_head)),
    )
    ct.store(
        lse_part_ptr,
        index=(bh_q, split_idx, 0, 0),
        tile=ct.reshape(lse, (1, 1, bq, 1)),
    )


@ct.kernel(occupancy=4)
def flash_decoding_reduce_kernel(
    o_part_ptr,  # (BH, splits, 1, D) fp32
    lse_part_ptr,  # (BH, splits) fp32
    out_ptr,  # (BH, 1, D) fp16
    num_splits: int,
    pad_splits: ct.Constant[int],
    d_head: ct.Constant[int],
) -> None:
    """Fuse FlashDecoding Split-KV log-sum-exp reduction in CuTile (zero ATen ops)."""
    bh = ct.bid(0)
    lse = ct.load(
        lse_part_ptr, index=(bh, 0), shape=(1, pad_splits), padding_mode=ct.PaddingMode.NEG_INF
    )
    s_ids = ct.reshape(ct.arange(pad_splits, dtype=ct.int32), (1, pad_splits))
    lse_valid = ct.where(s_ids < num_splits, lse, -1.0e9)
    m_max = ct.max(lse_valid, axis=1, keepdims=True)
    w = ct.where(s_ids < num_splits, ct.exp(lse_valid - m_max), 0.0)
    w_sum = ct.maximum(ct.sum(w, axis=1, keepdims=True), 1.0e-6)

    o_part = ct.reshape(
        ct.load(
            o_part_ptr,
            index=(bh, 0, 0, 0),
            shape=(1, pad_splits, 1, d_head),
            padding_mode=ct.PaddingMode.ZERO,
        ),
        (pad_splits, d_head),
    )
    w_col = ct.reshape(w / w_sum, (pad_splits, 1))
    out = ct.sum(o_part * w_col, axis=0, keepdims=True)
    ct.store(
        out_ptr, index=(bh, 0, 0), tile=ct.reshape(ct.astype(out, out_ptr.dtype), (1, 1, d_head))
    )


def _next_pow2_int(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def flash_decoding_split_kv(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_splits: int = 16,
    causal: bool = True,
    sm_scale: float | None = None,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    sliding_window: int = 0,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """FlashDecoding Split-KV attention partitioning `seq_kv` across `num_splits` parallel CTAs."""
    bsz, h_q, s_q, d_head = q.shape
    _, h_kv, s_kv, _ = k_cache.shape
    gqa_ratio = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)
    kv_offset = s_kv - s_q
    bq = 16
    bk = 64

    total_kv_tiles = (s_kv + bk - 1) // bk
    min_k_host = max(0, kv_offset - sliding_window + 1) if (causal and sliding_window > 0) else 0
    base_tile = min_k_host // bk
    has_sw_edge = 1 if (min_k_host % bk != 0) else 0
    active_tiles = max(1, total_kv_tiles - base_tile)
    eff_splits = max(1, min(num_splits, active_tiles))
    tiles_per_split = (active_tiles + eff_splits - 1) // eff_splits

    q_flat = (
        q.view(bsz * h_q, s_q, d_head)
        if q.is_contiguous()
        else q.contiguous().view(bsz * h_q, s_q, d_head)
    )
    k_flat = (
        k_cache.view(bsz * h_kv, s_kv, d_head)
        if k_cache.is_contiguous()
        else k_cache.contiguous().view(bsz * h_kv, s_kv, d_head)
    )
    v_flat = (
        v_cache.view(bsz * h_kv, s_kv, d_head)
        if v_cache.is_contiguous()
        else v_cache.contiguous().view(bsz * h_kv, s_kv, d_head)
    )
    has_kv_scales = 1 if (k_scales is not None and v_scales is not None) else 0
    if has_kv_scales:
        assert k_scales is not None and v_scales is not None
        k_sc_2d = (
            k_scales.view(bsz, -1)
            if k_scales.is_contiguous()
            else k_scales.contiguous().view(bsz, -1)
        )
        v_sc_2d = (
            v_scales.view(bsz, -1)
            if v_scales.is_contiguous()
            else v_scales.contiguous().view(bsz, -1)
        )
    else:
        k_sc_2d = torch.ones((1, 1), device=q.device, dtype=torch.float32)
        v_sc_2d = k_sc_2d

    o_part = (
        o_part_buf[: bsz * h_q, :eff_splits]
        if o_part_buf is not None
        else torch.empty((bsz * h_q, eff_splits, bq, d_head), device=q.device, dtype=torch.float32)
    )
    lse_part = (
        lse_part_buf[: bsz * h_q, :eff_splits]
        if lse_part_buf is not None
        else torch.empty((bsz * h_q, eff_splits, bq, 1), device=q.device, dtype=torch.float32)
    )

    grid = (eff_splits, bsz * h_q, 1)
    ct.launch(
        torch.cuda.current_stream(),
        grid,
        flash_decoding_split_kv_kernel,
        (
            q_flat,
            k_flat,
            v_flat,
            k_sc_2d,
            v_sc_2d,
            o_part,
            lse_part,
            float(scale),
            int(s_q),
            int(s_kv),
            int(kv_offset),
            int(base_tile),
            int(sliding_window),
            int(tiles_per_split),
            h_q,
            gqa_ratio,
            bq,
            bk,
            d_head,
            1 if causal else 0,
            has_sw_edge,
            has_kv_scales,
        ),
    )

    if s_q == 1:
        out_flat = (
            out.view(bsz * h_q, 1, d_head)
            if out is not None
            else torch.empty((bsz * h_q, 1, d_head), device=q.device, dtype=q.dtype)
        )
        o_s1 = o_part[:, :, :1, :].contiguous()
        lse_s1 = lse_part[:, :, 0, 0].contiguous()
        pad_splits = _next_pow2_int(eff_splits)
        ct.launch(
            torch.cuda.current_stream(),
            (bsz * h_q, 1, 1),
            flash_decoding_reduce_kernel,
            (o_s1, lse_s1, out_flat, eff_splits, pad_splits, d_head),
        )
        return out_flat.view(bsz, h_q, 1, d_head)

    lse_s = lse_part[:, :, :s_q, 0]  # (BH, splits, S_q)
    m_max = lse_s.max(dim=1, keepdim=True).values
    w = torch.exp(lse_s - m_max)
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=1e-6)
    res = (o_part[:, :, :s_q, :] * w.unsqueeze(-1)).sum(dim=1) / w_sum.squeeze(1).unsqueeze(-1)
    return res.to(q.dtype).view(bsz, h_q, s_q, d_head)


@ct.kernel(occupancy=2)
def attention_gqa_decode_pos_kernel(
    q_ptr,  # (B * H_q, 1, D) float16 / bfloat16
    k_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    v_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    pos_ptr,  # (B,) int32
    block_table_ptr,  # (B, max_blocks) int32 or dummy (1, 1)
    k_scales_ptr,  # (pool_rows [* H_kv], S_pool) float32 or dummy (1, 1)
    v_scales_ptr,  # (pool_rows [* H_kv], S_pool) float32 or dummy (1, 1)
    o_ptr,  # (B * H_q, 1, D) float16 / bfloat16
    sm_scale: float,
    max_kv_tiles: int,
    sliding_window: int,
    h_q: ct.Constant[int],
    h_kv: ct.Constant[int],
    gqa_ratio: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
    block_sz: ct.Constant[int],
    dynamic_loop: ct.Constant[int],
    is_paged: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Single-token GQA decode reading `s_kv = pos_ptr[b] + 1` on GPU (supports block_tables & FP8 scales)."""
    bh_q = ct.bid(1)
    b_idx = bh_q // h_q
    bh_kv = bh_q // gqa_ratio
    kv_h = bh_kv % h_kv
    pool_bh = kv_h if is_shared_pool == 1 else bh_kv
    scale_row_idx = pool_bh if per_head_scales == 1 else (0 if is_shared_pool == 1 else b_idx)

    cur_pos = ct.sum(
        ct.astype(
            ct.load(pos_ptr, index=(b_idx,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
            ct.int32,
        )
    )
    s_kv = cur_pos + 1

    q_3d = ct.load(
        q_ptr,
        index=(bh_q, 0, 0),
        shape=(1, bq, d_head),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )
    q = ct.reshape(q_3d, (bq, d_head))

    m_i = ct.full((bq, 1), -1.0e9, dtype=ct.float32)
    l_i = ct.zeros((bq, 1), dtype=ct.float32)
    acc = ct.zeros((bq, d_head), dtype=ct.float32)
    k_base = ct.arange(bk, dtype=ct.int32)

    min_k = ct.maximum(0, cur_pos - sliding_window + 1) if sliding_window > 0 else 0
    start_tile = (min_k // bk) if (sliding_window > 0 and dynamic_loop == 1) else 0
    loop_tiles = min(max_kv_tiles, (s_kv + bk - 1) // bk) if dynamic_loop == 1 else max_kv_tiles

    bh_3d = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1))
    d_3d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, d_head))
    b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))
    sc_row = ct.reshape(ct.full((1,), scale_row_idx, dtype=ct.int32), (1, 1))

    for kv_tile in range(start_tile, loop_tiles):
        s_ids = kv_tile * bk + k_base
        k_pos = ct.reshape(s_ids, (1, bk))
        if is_paged == 1:
            blk_idx = ct.reshape(s_ids // block_sz, (1, bk))
            blk_off = ct.reshape(s_ids % block_sz, (1, bk))
            phys_blk = ct.astype(
                ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32
            )
            slots_1d = ct.reshape(phys_blk * block_sz + blk_off, (bk,))
            slot_3d = ct.reshape(slots_1d, (1, bk, 1))
            k_raw = ct.reshape(
                ct.gather(k_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
                (bk, d_head),
            )
            v_raw = ct.reshape(
                ct.gather(v_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
                (bk, d_head),
            )
            if has_kv_scales == 1:
                slot_2d = ct.reshape(slots_1d, (1, bk))
                k_sc = ct.reshape(
                    ct.gather(k_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
                )
                v_sc = ct.reshape(
                    ct.gather(v_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
                )
        else:
            k_raw = ct.reshape(
                ct.load(
                    k_ptr,
                    index=(pool_bh, kv_tile, 0),
                    shape=(1, bk, d_head),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=3,
                ),
                (bk, d_head),
            )
            v_raw = ct.reshape(
                ct.load(
                    v_ptr,
                    index=(pool_bh, kv_tile, 0),
                    shape=(1, bk, d_head),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=3,
                ),
                (bk, d_head),
            )
            if has_kv_scales == 1:
                k_sc = ct.reshape(
                    ct.load(
                        k_scales_ptr,
                        index=(scale_row_idx, kv_tile),
                        shape=(1, bk),
                        padding_mode=ct.PaddingMode.ZERO,
                    ),
                    (bk, 1),
                )
                v_sc = ct.reshape(
                    ct.load(
                        v_scales_ptr,
                        index=(scale_row_idx, kv_tile),
                        shape=(1, bk),
                        padding_mode=ct.PaddingMode.ZERO,
                    ),
                    (bk, 1),
                )

        if has_kv_scales == 1:
            k_tile = ct.astype(ct.astype(k_raw, ct.float32) * k_sc, q_ptr.dtype)
            v_tile = ct.astype(ct.astype(v_raw, ct.float32) * v_sc, q_ptr.dtype)
        else:
            k_tile = ct.astype(k_raw, q_ptr.dtype)
            v_tile = ct.astype(v_raw, q_ptr.dtype)

        valid = k_pos < s_kv
        if sliding_window > 0:
            valid = valid & (k_pos >= min_k)
        valid_col = ct.reshape(valid, (bk, 1))
        k_tile = ct.where(valid_col, k_tile, ct.astype(0.0, q_ptr.dtype))
        v_tile = ct.where(valid_col, v_tile, ct.astype(0.0, q_ptr.dtype))

        qk = ct.mma(q, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32))
        scores = qk * sm_scale
        scores = ct.where(valid, scores, -1.0e9)

        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        p = ct.exp(scores - m_new)
        l_new = l_i * alpha + ct.sum(p, axis=1, keepdims=True)

        acc = acc * alpha
        acc = ct.mma(ct.astype(p, q_ptr.dtype), v_tile, acc)
        m_i = m_new
        l_i = l_new

    out = acc / ct.maximum(l_i, 1.0e-6)
    ct.store(
        o_ptr,
        index=(bh_q, 0, 0),
        tile=ct.reshape(ct.astype(out, o_ptr.dtype), (1, bq, d_head)),
    )


@ct.kernel(occupancy=2)
def attention_gqa_grouped_decode_pos_kernel(
    q_ptr,  # (B * H_kv, G, D) float16 / bfloat16
    k_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    v_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    pos_ptr,  # (B,) int32
    block_table_ptr,  # (B, max_blocks) int32 or dummy (B, 1)
    k_scales_ptr,  # (pool_rows [* H_kv], S_pool) float32 or dummy (1, 1)
    v_scales_ptr,  # (pool_rows [* H_kv], S_pool) float32 or dummy (1, 1)
    o_ptr,  # (B * H_kv, G, D) float16 / bfloat16
    sm_scale: float,
    max_kv_tiles: int,
    sliding_window: int,
    h_kv: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
    block_sz: ct.Constant[int],
    dynamic_loop: ct.Constant[int],
    is_paged: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Single-token GQA-grouped decode: loads each KV tile once per KV head across all `G` query heads."""
    bh_kv = ct.bid(1)
    b_idx = bh_kv // h_kv
    kv_h = bh_kv % h_kv
    pool_bh = kv_h if is_shared_pool == 1 else bh_kv
    scale_row_idx = pool_bh if per_head_scales == 1 else (0 if is_shared_pool == 1 else b_idx)

    cur_pos = ct.sum(
        ct.astype(
            ct.load(pos_ptr, index=(b_idx,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
            ct.int32,
        )
    )
    s_kv = cur_pos + 1

    q_3d = ct.load(
        q_ptr,
        index=(bh_kv, 0, 0),
        shape=(1, bq, d_head),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )
    q = ct.reshape(q_3d, (bq, d_head))

    m_i = ct.full((bq, 1), -1.0e9, dtype=ct.float32)
    l_i = ct.zeros((bq, 1), dtype=ct.float32)
    acc = ct.zeros((bq, d_head), dtype=ct.float32)
    k_base = ct.arange(bk, dtype=ct.int32)

    min_k = ct.maximum(0, cur_pos - sliding_window + 1) if sliding_window > 0 else 0
    start_tile = (min_k // bk) if (sliding_window > 0 and dynamic_loop == 1) else 0
    loop_tiles = min(max_kv_tiles, (s_kv + bk - 1) // bk) if dynamic_loop == 1 else max_kv_tiles

    bh_3d = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1))
    d_3d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, d_head))
    b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))
    sc_row = ct.reshape(ct.full((1,), scale_row_idx, dtype=ct.int32), (1, 1))

    for kv_tile in range(start_tile, loop_tiles):
        s_ids = kv_tile * bk + k_base
        k_pos = ct.reshape(s_ids, (1, bk))
        if is_paged == 1:
            blk_idx = ct.reshape(s_ids // block_sz, (1, bk))
            blk_off = ct.reshape(s_ids % block_sz, (1, bk))
            phys_blk = ct.astype(
                ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32
            )
            slots_1d = ct.reshape(phys_blk * block_sz + blk_off, (bk,))
            slot_3d = ct.reshape(slots_1d, (1, bk, 1))
            k_raw = ct.reshape(
                ct.gather(k_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
                (bk, d_head),
            )
            v_raw = ct.reshape(
                ct.gather(v_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
                (bk, d_head),
            )
            if has_kv_scales == 1:
                slot_2d = ct.reshape(slots_1d, (1, bk))
                k_sc = ct.reshape(
                    ct.gather(k_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
                )
                v_sc = ct.reshape(
                    ct.gather(v_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
                )
        else:
            k_raw = ct.reshape(
                ct.load(
                    k_ptr,
                    index=(pool_bh, kv_tile, 0),
                    shape=(1, bk, d_head),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=3,
                ),
                (bk, d_head),
            )
            v_raw = ct.reshape(
                ct.load(
                    v_ptr,
                    index=(pool_bh, kv_tile, 0),
                    shape=(1, bk, d_head),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=3,
                ),
                (bk, d_head),
            )
            if has_kv_scales == 1:
                k_sc = ct.reshape(
                    ct.load(
                        k_scales_ptr,
                        index=(scale_row_idx, kv_tile),
                        shape=(1, bk),
                        padding_mode=ct.PaddingMode.ZERO,
                    ),
                    (bk, 1),
                )
                v_sc = ct.reshape(
                    ct.load(
                        v_scales_ptr,
                        index=(scale_row_idx, kv_tile),
                        shape=(1, bk),
                        padding_mode=ct.PaddingMode.ZERO,
                    ),
                    (bk, 1),
                )

        if has_kv_scales == 1:
            k_tile = ct.astype(ct.astype(k_raw, ct.float32) * k_sc, q_ptr.dtype)
            v_tile = ct.astype(ct.astype(v_raw, ct.float32) * v_sc, q_ptr.dtype)
        else:
            k_tile = ct.astype(k_raw, q_ptr.dtype)
            v_tile = ct.astype(v_raw, q_ptr.dtype)

        valid = k_pos < s_kv
        if sliding_window > 0:
            valid = valid & (k_pos >= min_k)
        valid_col = ct.reshape(valid, (bk, 1))
        k_tile = ct.where(valid_col, k_tile, ct.astype(0.0, q_ptr.dtype))
        v_tile = ct.where(valid_col, v_tile, ct.astype(0.0, q_ptr.dtype))

        qk = ct.mma(q, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32))
        scores = qk * sm_scale
        scores = ct.where(valid, scores, -1.0e9)

        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        p = ct.exp(scores - m_new)
        l_new = l_i * alpha + ct.sum(p, axis=1, keepdims=True)

        acc = acc * alpha
        acc = ct.mma(ct.astype(p, q_ptr.dtype), v_tile, acc)
        m_i = m_new
        l_i = l_new

    out = acc / ct.maximum(l_i, 1.0e-6)
    ct.store(
        o_ptr,
        index=(bh_kv, 0, 0),
        tile=ct.reshape(ct.astype(out, o_ptr.dtype), (1, bq, d_head)),
    )


def fused_attention_gqa_decode_pos(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    pos_ptr: torch.Tensor,
    max_kv_len: int,
    out: torch.Tensor,
    sm_scale: float | None = None,
    dynamic_loop: bool = True,
    sliding_window: int = 0,
    block_table: torch.Tensor | None = None,
    block_size: int = 16,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    shared_pool: bool = False,
) -> torch.Tensor:
    """Launch CUDA-Graph-capturable GQA decode attention reading `pos_ptr` on GPU."""
    bsz, h_q, _, d_head = q.shape
    h_kv = k_pool.shape[1]
    pool_rows = k_pool.shape[0]
    total_slots = k_pool.shape[2]
    gqa_ratio = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)
    bq = 16
    bk = 64
    max_kv_tiles = (max_kv_len + bk - 1) // bk
    d_pad = 1
    while d_pad < d_head:
        d_pad *= 2

    k_flat = k_pool.view(pool_rows * h_kv, total_slots, d_head)
    v_flat = v_pool.view(pool_rows * h_kv, total_slots, d_head)

    is_paged = 1 if (block_table is not None or shared_pool) else 0
    bt_2d = (
        block_table.view(bsz, -1)
        if block_table is not None
        else torch.zeros((bsz, 1), device=q.device, dtype=torch.int32)
    )
    has_kv_scales = 1 if (k_scales is not None and v_scales is not None) else 0
    per_head_scales = 1 if (has_kv_scales and k_scales is not None and k_scales.ndim == 3) else 0
    if has_kv_scales:
        assert k_scales is not None and v_scales is not None
        k_sc_2d = (
            k_scales.view(pool_rows * h_kv, total_slots)
            if per_head_scales == 1
            else k_scales.view(pool_rows, total_slots)
        )
        v_sc_2d = (
            v_scales.view(pool_rows * h_kv, total_slots)
            if per_head_scales == 1
            else v_scales.view(pool_rows, total_slots)
        )
    else:
        k_sc_2d = _get_dummy_scale_1x1(q.device)
        v_sc_2d = k_sc_2d

    if 1 < gqa_ratio <= bq and not _force_ungrouped_gqa():
        q_c = q if q.is_contiguous() else q.contiguous()
        q_grouped = q_c.view(bsz * h_kv, gqa_ratio, d_head)
        out_target = out if out.is_contiguous() else torch.empty_like(q_c)
        o_grouped = out_target.view(bsz * h_kv, gqa_ratio, d_head)
        ct.launch(
            torch.cuda.current_stream(),
            (1, bsz * h_kv, 1),
            attention_gqa_grouped_decode_pos_kernel,
            (
                q_grouped,
                k_flat,
                v_flat,
                pos_ptr.view(bsz),
                bt_2d,
                k_sc_2d,
                v_sc_2d,
                o_grouped,
                float(scale),
                int(max_kv_tiles),
                int(sliding_window),
                h_kv,
                bq,
                bk,
                d_pad,
                int(block_size),
                1 if dynamic_loop else 0,
                is_paged,
                has_kv_scales,
                1 if shared_pool else 0,
                per_head_scales,
            ),
        )
        if out_target is not out:
            out.copy_(out_target)
        return out

    q_flat = q.view(bsz * h_q, 1, d_head)
    o_flat = out.view(bsz * h_q, 1, d_head)
    ct.launch(
        torch.cuda.current_stream(),
        (1, bsz * h_q, 1),
        attention_gqa_decode_pos_kernel,
        (
            q_flat,
            k_flat,
            v_flat,
            pos_ptr.view(bsz),
            bt_2d,
            k_sc_2d,
            v_sc_2d,
            o_flat,
            float(scale),
            int(max_kv_tiles),
            int(sliding_window),
            h_q,
            h_kv,
            gqa_ratio,
            bq,
            bk,
            d_pad,
            int(block_size),
            1 if dynamic_loop else 0,
            is_paged,
            has_kv_scales,
            1 if shared_pool else 0,
            per_head_scales,
        ),
    )
    return out


def fused_attention_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    sm_scale: float | None = None,
    sliding_window: int = 0,
) -> torch.Tensor:
    """Compute Grouped-Query FlashAttention-2 in CuTile (auto-dispatches FlashDecoding for long-KV decode).

    Args:
        q: (B, H_q, S_q, D) float16 CUDA tensor
        k: (B, H_kv, S_kv, D) float16 CUDA tensor
        v: (B, H_kv, S_kv, D) float16 CUDA tensor
        causal: Whether to apply causal masking (aligned to bottom-right for S_q <= S_kv).
        sm_scale: Optional softmax scale (defaults to 1 / sqrt(D)).
        sliding_window: Optional causal sliding window size (0 disables window clipping).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D tensors (B, H, S, D), got {q.shape}, {k.shape}, {v.shape}")

    bsz, h_q, s_q, d_head = q.shape
    _, h_kv, s_kv, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")

    if q.is_cuda and causal and s_q == 1 and s_kv >= 2048:
        return flash_decoding_split_kv(
            q,
            k,
            v,
            num_splits=16,
            causal=causal,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
        )

    gqa_ratio = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)
    kv_offset = s_kv - s_q

    bq = 16 if s_q <= 16 else 64
    bk = 64
    d_pad = 1
    while d_pad < d_head:
        d_pad *= 2

    q_flat = q.contiguous().view(bsz * h_q, s_q, d_head)
    k_flat = k.contiguous().view(bsz * h_kv, s_kv, d_head)
    v_flat = v.contiguous().view(bsz * h_kv, s_kv, d_head)
    o_flat = torch.empty_like(q_flat)

    grid = (ct.cdiv(s_q, bq), bsz * h_q, 1)
    ct.launch(
        torch.cuda.current_stream(),
        grid,
        attention_gqa_kernel,
        (
            q_flat,
            k_flat,
            v_flat,
            o_flat,
            float(scale),
            int(s_q),
            int(s_kv),
            int(kv_offset),
            int(sliding_window),
            gqa_ratio,
            bq,
            bk,
            d_pad,
            1 if causal else 0,
        ),
    )
    return o_flat.view(bsz, h_q, s_q, d_head)


@ct.kernel(occupancy=2)
def attention_gqa_paged_prefill_kernel(
    q_ptr,  # (B * H_q, S_q, D) float16 / bfloat16
    k_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    v_ptr,  # (pool_rows * H_kv, S_pool, D) float16 / bfloat16 / fp8
    block_table_ptr,  # (B, max_blocks) int32
    k_scales_ptr,  # (pool_rows, S_pool) float32 or dummy (1, 1)
    v_scales_ptr,  # (pool_rows, S_pool) float32 or dummy (1, 1)
    pos_meta_ptr,  # (2,) int32 [kv_offset, s_kv] or dummy (2,)
    o_ptr,  # (B * H_q, S_q, D) float16 / bfloat16
    sm_scale: float,
    s_q: int,
    s_kv: int,
    kv_offset: int,
    max_kv_tiles: int,
    sliding_window: int,
    h_q: ct.Constant[int],
    h_kv: ct.Constant[int],
    gqa_ratio: ct.Constant[int],
    bq: ct.Constant[int],
    bk: ct.Constant[int],
    d_head: ct.Constant[int],
    block_sz: ct.Constant[int],
    is_causal: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
    use_pos_meta: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Zero-copy paged GQA prefill reading physical blocks + FP8 scales via `block_table`."""
    q_tile_idx = ct.bid(0)
    bh_q = ct.bid(1)
    b_idx = bh_q // h_q
    kv_h = (bh_q // gqa_ratio) % h_kv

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

    if use_pos_meta == 1:
        eff_kv_off = ct.sum(
            ct.astype(
                ct.load(pos_meta_ptr, index=(0,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
                ct.int32,
            )
        )
        eff_s_kv = ct.sum(
            ct.astype(
                ct.load(pos_meta_ptr, index=(1,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
                ct.int32,
            )
        )
    else:
        eff_kv_off = kv_offset
        eff_s_kv = s_kv

    q_pos = ct.reshape(q_tile_idx * bq + ct.arange(bq, dtype=ct.int32) + eff_kv_off, (bq, 1))
    k_base = ct.arange(bk, dtype=ct.int32)

    max_k = (q_tile_idx + 1) * bq + eff_kv_off if is_causal else eff_s_kv
    if max_k > eff_s_kv:
        max_k = eff_s_kv
    min_k = 0
    if is_causal and sliding_window > 0:
        cand_min = q_tile_idx * bq + eff_kv_off - sliding_window + 1
        if cand_min > 0:
            min_k = cand_min
    start_tile = min_k // bk
    num_kv_tiles = (max_k + bk - 1) // bk
    if use_pos_meta == 1 and num_kv_tiles > max_kv_tiles:
        num_kv_tiles = max_kv_tiles

    bh_3d = ct.reshape(ct.full((1,), kv_h, dtype=ct.int32), (1, 1, 1))
    d_3d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, d_head))
    b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))
    sc_row = ct.reshape(ct.full((1,), kv_h if per_head_scales == 1 else 0, dtype=ct.int32), (1, 1))

    for kv_tile in range(start_tile, num_kv_tiles):
        s_ids = kv_tile * bk + k_base
        k_pos = ct.reshape(s_ids, (1, bk))
        blk_idx = ct.reshape(s_ids // block_sz, (1, bk))
        blk_off = ct.reshape(s_ids % block_sz, (1, bk))
        phys_blk = ct.astype(
            ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32
        )
        slots_1d = ct.reshape(phys_blk * block_sz + blk_off, (bk,))
        slot_3d = ct.reshape(slots_1d, (1, bk, 1))
        k_raw = ct.reshape(
            ct.gather(k_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
            (bk, d_head),
        )
        v_raw = ct.reshape(
            ct.gather(v_ptr, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3),
            (bk, d_head),
        )
        if has_kv_scales == 1:
            slot_2d = ct.reshape(slots_1d, (1, bk))
            k_sc = ct.reshape(
                ct.gather(k_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
            )
            v_sc = ct.reshape(
                ct.gather(v_scales_ptr, (sc_row, slot_2d), padding_value=1.0), (bk, 1)
            )
            k_tile = ct.astype(ct.astype(k_raw, ct.float32) * k_sc, q_ptr.dtype)
            v_tile = ct.astype(ct.astype(v_raw, ct.float32) * v_sc, q_ptr.dtype)
        else:
            k_tile = ct.astype(k_raw, q_ptr.dtype)
            v_tile = ct.astype(v_raw, q_ptr.dtype)

        valid_kv = k_pos < eff_s_kv
        if is_causal and sliding_window > 0:
            valid_kv = valid_kv & (k_pos >= min_k)
        valid_col = ct.reshape(valid_kv, (bk, 1))
        k_tile = ct.where(valid_col, k_tile, ct.astype(0.0, q_ptr.dtype))
        v_tile = ct.where(valid_col, v_tile, ct.astype(0.0, q_ptr.dtype))

        qk = ct.mma(q, ct.transpose(k_tile), ct.zeros((bq, bk), dtype=ct.float32))
        scores = qk * sm_scale

        valid = k_pos < eff_s_kv
        if is_causal:
            valid = valid & (k_pos <= q_pos)
            if sliding_window > 0:
                valid = valid & (k_pos > q_pos - sliding_window)
        scores = ct.where(valid, scores, -1.0e9)

        m_tile = ct.max(scores, axis=1, keepdims=True)
        m_new = ct.maximum(m_i, m_tile)
        alpha = ct.exp(m_i - m_new)
        p = ct.exp(scores - m_new)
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


def fused_attention_gqa_paged_prefill(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    *,
    kv_offset: int,
    s_kv: int,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    block_size: int = 16,
    causal: bool = True,
    sm_scale: float | None = None,
    sliding_window: int = 0,
    pos_meta_buf: torch.Tensor | None = None,
    max_kv_tiles: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute zero-copy GQA causal prefill over shared `DynamicBlockPool` pages."""
    bsz, h_q, s_q, d_head = q.shape
    pool_rows, h_kv, total_slots, _ = k_pool.shape
    gqa_ratio = h_q // h_kv
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)

    if not q.is_cuda:
        out_chunks: list[torch.Tensor] = []
        has_sc = k_scales is not None and v_scales is not None
        for b in range(bsz):
            ks_list = []
            vs_list = []
            for p in range(s_kv):
                bid = int(block_table[b, p // block_size].item())
                sl = bid * block_size + (p % block_size)
                kv_k = k_pool[0, :, sl, :].float()
                kv_v = v_pool[0, :, sl, :].float()
                if has_sc:
                    assert k_scales is not None and v_scales is not None
                    if k_scales.ndim == 3:
                        kv_k = kv_k * k_scales[0, :, sl].unsqueeze(-1)
                        kv_v = kv_v * v_scales[0, :, sl].unsqueeze(-1)
                    else:
                        kv_k = kv_k * k_scales[0, sl]
                        kv_v = kv_v * v_scales[0, sl]
                ks_list.append(kv_k)
                vs_list.append(kv_v)
            k_full = torch.stack(ks_list, dim=1).unsqueeze(0).to(q.dtype)
            v_full = torch.stack(vs_list, dim=1).unsqueeze(0).to(q.dtype)
            kr = k_full.repeat_interleave(gqa_ratio, dim=1)
            vr = v_full.repeat_interleave(gqa_ratio, dim=1)
            q_p = torch.arange(s_q, device=q.device).view(s_q, 1) + kv_offset
            k_p = torch.arange(s_kv, device=q.device).view(1, s_kv)
            mask = (k_p <= q_p) if causal else torch.ones((s_q, s_kv), dtype=torch.bool)
            if causal and sliding_window > 0:
                mask = mask & (k_p > q_p - sliding_window)
            out_b = torch.nn.functional.scaled_dot_product_attention(
                q[b : b + 1], kr, vr, attn_mask=mask, scale=scale
            )
            out_chunks.append(out_b)
        res = torch.cat(out_chunks, dim=0)
        if out is not None:
            out.copy_(res)
            return out
        return res

    bq = 16 if s_q <= 16 else 64
    bk = 64
    d_pad = 1
    while d_pad < d_head:
        d_pad *= 2

    q_flat = q.contiguous().view(bsz * h_q, s_q, d_head)
    k_flat = k_pool.view(pool_rows * h_kv, total_slots, d_head)
    v_flat = v_pool.view(pool_rows * h_kv, total_slots, d_head)
    o_flat = out.view(bsz * h_q, s_q, d_head) if out is not None else torch.empty_like(q_flat)
    bt_2d = (
        block_table.view(bsz, -1)
        if block_table.is_contiguous()
        else block_table.contiguous().view(bsz, -1)
    )

    has_kv_scales = 1 if (k_scales is not None and v_scales is not None) else 0
    per_head_scales = 1 if (has_kv_scales and k_scales is not None and k_scales.ndim == 3) else 0
    if has_kv_scales:
        assert k_scales is not None and v_scales is not None
        k_sc_2d = (
            k_scales.view(pool_rows * h_kv, total_slots)
            if per_head_scales == 1
            else k_scales.view(pool_rows, total_slots)
        )
        v_sc_2d = (
            v_scales.view(pool_rows * h_kv, total_slots)
            if per_head_scales == 1
            else v_scales.view(pool_rows, total_slots)
        )
    else:
        k_sc_2d = _get_dummy_scale_1x1(q.device)
        v_sc_2d = k_sc_2d

    use_pos_meta = 1 if pos_meta_buf is not None else 0
    pos_meta_ptr = pos_meta_buf if pos_meta_buf is not None else _get_dummy_pos_meta_2(q.device)
    eff_max_tiles = (
        int(max_kv_tiles)
        if max_kv_tiles is not None
        else max(1, (max(s_kv, int(bt_2d.shape[1]) * block_size) + bk - 1) // bk)
    )

    ct.launch(
        torch.cuda.current_stream(),
        (ct.cdiv(s_q, bq), bsz * h_q, 1),
        attention_gqa_paged_prefill_kernel,
        (
            q_flat,
            k_flat,
            v_flat,
            bt_2d,
            k_sc_2d,
            v_sc_2d,
            pos_meta_ptr,
            o_flat,
            float(scale),
            int(s_q),
            int(s_kv),
            int(kv_offset),
            eff_max_tiles,
            int(sliding_window),
            h_q,
            h_kv,
            gqa_ratio,
            bq,
            bk,
            d_pad,
            int(block_size),
            1 if causal else 0,
            has_kv_scales,
            use_pos_meta,
            per_head_scales,
        ),
    )
    return o_flat.view(bsz, h_q, s_q, d_head)
