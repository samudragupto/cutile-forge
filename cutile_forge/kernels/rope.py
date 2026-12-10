"""Rotary Position Embedding (RoPE) kernel in CuTile."""

from __future__ import annotations

import cuda.tile as ct
import torch


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


@ct.kernel(occupancy=2)
def rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    n_heads: int,
    seq_len: int,
    half_d_pad: ct.Constant[int],
) -> None:
    """Apply rotary position embeddings to (B * H * S, 2, half_d) -> out (supports non-pow2 half_d)."""
    row = ct.bid(0)
    seq_idx = row % seq_len

    x_pair = ct.astype(
        ct.load(
            x_ptr, index=(row, 0, 0), shape=(1, 2, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )
    x0 = ct.reshape(ct.extract(x_pair, index=(0, 0, 0), shape=(1, 1, half_d_pad)), (1, half_d_pad))
    x1 = ct.reshape(ct.extract(x_pair, index=(0, 1, 0), shape=(1, 1, half_d_pad)), (1, half_d_pad))

    c = ct.astype(
        ct.load(
            cos_ptr, index=(seq_idx, 0), shape=(1, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )
    s = ct.astype(
        ct.load(
            sin_ptr, index=(seq_idx, 0), shape=(1, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )

    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    out_pair = ct.cat(
        (ct.reshape(o0, (1, 1, half_d_pad)), ct.reshape(o1, (1, 1, half_d_pad))), axis=1
    )
    ct.store(out_ptr, index=(row, 0, 0), tile=ct.astype(out_pair, out_ptr.dtype))


@ct.kernel(occupancy=2)
def rope_pos_buf_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    pos_offset_ptr,  # (1,) int32
    out_ptr,
    n_heads: int,
    seq_len: int,
    half_d_pad: ct.Constant[int],
) -> None:
    """Apply rotary position embeddings using device-side `pos_offset_ptr` (CUDA-Graph safe)."""
    row = ct.bid(0)
    pos_off = ct.sum(
        ct.astype(
            ct.load(pos_offset_ptr, index=(0,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
            ct.int32,
        )
    )
    seq_idx = (row % seq_len) + pos_off

    x_pair = ct.astype(
        ct.load(
            x_ptr, index=(row, 0, 0), shape=(1, 2, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )
    x0 = ct.reshape(ct.extract(x_pair, index=(0, 0, 0), shape=(1, 1, half_d_pad)), (1, half_d_pad))
    x1 = ct.reshape(ct.extract(x_pair, index=(0, 1, 0), shape=(1, 1, half_d_pad)), (1, half_d_pad))

    c = ct.astype(
        ct.load(
            cos_ptr, index=(seq_idx, 0), shape=(1, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )
    s = ct.astype(
        ct.load(
            sin_ptr, index=(seq_idx, 0), shape=(1, half_d_pad), padding_mode=ct.PaddingMode.ZERO
        ),
        ct.float32,
    )

    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    out_pair = ct.cat(
        (ct.reshape(o0, (1, 1, half_d_pad)), ct.reshape(o1, (1, 1, half_d_pad))), axis=1
    )
    ct.store(out_ptr, index=(row, 0, 0), tile=ct.astype(out_pair, out_ptr.dtype))


def precompute_rope_freqs(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) tables of shape (max_seq_len, head_dim // 2) in float16."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(torch.float16), freqs.sin().to(torch.float16)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
    out: torch.Tensor | None = None,
    *,
    rotary_style: str = "half",
    rotary_dim: int | None = None,
    pos_offset_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE to `x` of shape (B, H, S, D) using CuTile (supports non-pow2 & partial rotary)."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H, S, D), got {x.shape}")
    bsz, n_heads, seq_len, d_head = x.shape
    eff_dim = d_head if rotary_dim is None else int(rotary_dim)
    if eff_dim <= 0 or eff_dim > d_head or eff_dim % 2 != 0:
        raise ValueError(f"Invalid rotary_dim={eff_dim} for d_head={d_head}")
    half_d = eff_dim // 2
    half_d_pad = _next_pow2(half_d)

    if eff_dim < d_head:
        x_rot = x[..., :eff_dim].contiguous()
        x_pass = x[..., eff_dim:]
    else:
        x_rot = x if x.is_contiguous() else x.contiguous()
        x_pass = None

    if rotary_style == "interleaved":
        # Convert even/odd pairs [x0, y0, x1, y1, ...] into (2, half_d) without compute ATen ops
        x_3d = x_rot.view(bsz * n_heads * seq_len, half_d, 2).transpose(1, 2).contiguous()
    else:
        x_3d = x_rot.view(bsz * n_heads * seq_len, 2, half_d)

    out_3d = (
        out.view(bsz * n_heads * seq_len, 2, half_d)
        if (out is not None and x_pass is None and rotary_style != "interleaved")
        else torch.empty_like(x_3d)
    )
    rows = x_3d.shape[0]

    if pos_offset_buf is not None and x.is_cuda:
        cos_tbl = (
            cos
            if (cos.shape[1] == half_d and cos.is_contiguous())
            else cos[:, :half_d].contiguous()
        )
        sin_tbl = (
            sin
            if (sin.shape[1] == half_d and sin.is_contiguous())
            else sin[:, :half_d].contiguous()
        )
        ct.launch(
            torch.cuda.current_stream(),
            (rows, 1, 1),
            rope_pos_buf_kernel,
            (
                x_3d,
                cos_tbl,
                sin_tbl,
                pos_offset_buf,
                out_3d,
                int(n_heads),
                int(seq_len),
                half_d_pad,
            ),
        )
    else:
        cos_slice = cos[position_offset : position_offset + seq_len, :half_d].contiguous()
        sin_slice = sin[position_offset : position_offset + seq_len, :half_d].contiguous()
        ct.launch(
            torch.cuda.current_stream(),
            (rows, 1, 1),
            rope_kernel,
            (x_3d, cos_slice, sin_slice, out_3d, int(n_heads), int(seq_len), half_d_pad),
        )
    if rotary_style == "interleaved":
        rot_4d = out_3d.transpose(1, 2).contiguous().view(bsz, n_heads, seq_len, eff_dim)
    else:
        rot_4d = out_3d.view(bsz, n_heads, seq_len, eff_dim)

    if x_pass is not None:
        res = torch.cat([rot_4d, x_pass], dim=-1)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if out is not None and rotary_style == "interleaved":
        out.copy_(rot_4d)
        return out
    return rot_4d


@ct.kernel(occupancy=4)
def rope_qk_kv_write_pos_kernel(
    qkv_ptr,  # (B, H_total, 2, half_d) float16
    cos_ptr,  # (MaxPos, half_d) float16
    sin_ptr,  # (MaxPos, half_d) float16
    pos_ptr,  # (B,) int32
    block_table_ptr,  # (B, MaxBlocks) int32
    q_out_ptr,  # (B * H_q, 2, half_d) float16
    k_pool_ptr,  # (B * H_kv, TotalSlots, 2, half_d) float16 / fp8
    v_pool_ptr,  # (B * H_kv, TotalSlots, 2, half_d) float16 / fp8
    half_d: int,
    n_q_heads: ct.Constant[int],
    n_kv_heads: ct.Constant[int],
    block_size: ct.Constant[int],
    half_d_pad: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
) -> None:
    """Fused Q/K RoPE + Paged KV-cache in-place write reading position from device `pos_ptr`."""
    head_idx = ct.bid(0)
    b_idx = ct.bid(1)

    pos_tile = ct.astype(
        ct.load(pos_ptr, index=(b_idx,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
        ct.int32,
    )
    pos_2d = ct.reshape(pos_tile, (1, 1))
    d_idx = ct.reshape(ct.arange(half_d_pad, dtype=ct.int32), (1, half_d_pad))

    x_pair = ct.load(
        qkv_ptr,
        index=(b_idx, head_idx, 0, 0),
        shape=(1, 1, 2, half_d_pad),
        padding_mode=ct.PaddingMode.ZERO,
    )

    if head_idx < n_q_heads:
        xf = ct.astype(x_pair, ct.float32)
        x0 = ct.reshape(
            ct.extract(xf, index=(0, 0, 0, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
        )
        x1 = ct.reshape(
            ct.extract(xf, index=(0, 0, 1, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
        )
        c = ct.astype(ct.gather(cos_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        s = ct.astype(ct.gather(sin_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        out_pair = ct.cat(
            (ct.reshape(o0, (1, 1, half_d_pad)), ct.reshape(o1, (1, 1, half_d_pad))), axis=1
        )
        ct.store(
            q_out_ptr,
            index=(b_idx * n_q_heads + head_idx, 0, 0),
            tile=ct.astype(out_pair, q_out_ptr.dtype),
        )
    else:
        blk_idx = ct.reshape(pos_tile // block_size, (1, 1))
        blk_off = pos_tile % block_size
        b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))
        phys_blk = ct.reshape(
            ct.astype(ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32),
            (1,),
        )
        phys_slot = ct.reshape(phys_blk * block_size + blk_off, (1, 1, 1, 1))
        p_idx = ct.reshape(ct.arange(2, dtype=ct.int32), (1, 1, 2, 1))
        d_4d = ct.reshape(ct.arange(half_d_pad, dtype=ct.int32), (1, 1, 1, half_d_pad))
        d_mask = d_4d < half_d

        if head_idx < n_q_heads + n_kv_heads:
            kv_h = head_idx - n_q_heads
            pool_bh = kv_h if is_shared_pool == 1 else b_idx * n_kv_heads + kv_h
            bh_kv = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1, 1))
            xf = ct.astype(x_pair, ct.float32)
            x0 = ct.reshape(
                ct.extract(xf, index=(0, 0, 0, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
            )
            x1 = ct.reshape(
                ct.extract(xf, index=(0, 0, 1, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
            )
            c = ct.astype(ct.gather(cos_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
            s = ct.astype(ct.gather(sin_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
            o0 = x0 * c - x1 * s
            o1 = x1 * c + x0 * s
            k_rot = ct.cat(
                (ct.reshape(o0, (1, 1, 1, half_d_pad)), ct.reshape(o1, (1, 1, 1, half_d_pad))),
                axis=2,
            )
            ct.scatter(
                k_pool_ptr,
                (bh_kv, phys_slot, p_idx, d_4d),
                ct.astype(k_rot, k_pool_ptr.dtype),
                mask=d_mask,
            )
        else:
            kv_h = head_idx - n_q_heads - n_kv_heads
            pool_bh = kv_h if is_shared_pool == 1 else b_idx * n_kv_heads + kv_h
            bh_kv = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1, 1))
            ct.scatter(
                v_pool_ptr,
                (bh_kv, phys_slot, p_idx, d_4d),
                ct.astype(x_pair, v_pool_ptr.dtype),
                mask=d_mask,
            )


@ct.kernel(occupancy=4)
def rope_qk_kv_write_pos_fp8_kernel(
    qkv_ptr,  # (B, H_total, 2, half_d) fp16/bf16
    cos_ptr,  # (MaxPos, half_d) fp16/bf16
    sin_ptr,  # (MaxPos, half_d) fp16/bf16
    pos_ptr,  # (B,) int32
    block_table_ptr,  # (B, MaxBlocks) int32
    q_out_ptr,  # (B * H_q, 2, half_d) fp16/bf16
    k_pool_ptr,  # (pool_rows * H_kv, TotalSlots, 2, half_d) fp8_e4m3fn
    v_pool_ptr,  # (pool_rows * H_kv, TotalSlots, 2, half_d) fp8_e4m3fn
    k_scales_ptr,  # (pool_rows [* H_kv], TotalSlots) float32
    v_scales_ptr,  # (pool_rows [* H_kv], TotalSlots) float32
    half_d: int,
    n_q_heads: ct.Constant[int],
    n_kv_heads: ct.Constant[int],
    block_size: ct.Constant[int],
    half_d_pad: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Fused Q/K RoPE + per-token or per-(head,token) FP8 E4M3 quantization + Paged KV write."""
    task_id = ct.bid(0)
    b_idx = ct.bid(1)

    pos_tile = ct.astype(
        ct.load(pos_ptr, index=(b_idx,), shape=(1,), padding_mode=ct.PaddingMode.ZERO),
        ct.int32,
    )
    pos_2d = ct.reshape(pos_tile, (1, 1))
    d_idx = ct.reshape(ct.arange(half_d_pad, dtype=ct.int32), (1, half_d_pad))

    if task_id < n_q_heads:
        x_pair = ct.load(
            qkv_ptr,
            index=(b_idx, task_id, 0, 0),
            shape=(1, 1, 2, half_d_pad),
            padding_mode=ct.PaddingMode.ZERO,
        )
        xf = ct.astype(x_pair, ct.float32)
        x0 = ct.reshape(
            ct.extract(xf, index=(0, 0, 0, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
        )
        x1 = ct.reshape(
            ct.extract(xf, index=(0, 0, 1, 0), shape=(1, 1, 1, half_d_pad)), (1, half_d_pad)
        )
        c = ct.astype(ct.gather(cos_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        s = ct.astype(ct.gather(sin_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        out_pair = ct.cat(
            (ct.reshape(o0, (1, 1, half_d_pad)), ct.reshape(o1, (1, 1, half_d_pad))), axis=1
        )
        ct.store(
            q_out_ptr,
            index=(b_idx * n_q_heads + task_id, 0, 0),
            tile=ct.astype(out_pair, q_out_ptr.dtype),
        )
        return

    blk_idx = ct.reshape(pos_tile // block_size, (1, 1))
    blk_off = pos_tile % block_size
    b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))
    phys_blk = ct.reshape(
        ct.astype(ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32),
        (1,),
    )
    phys_slot_val = phys_blk * block_size + blk_off
    pool_b = 0 if is_shared_pool == 1 else b_idx
    bh_kv = ct.reshape(
        pool_b * n_kv_heads + ct.arange(n_kv_heads, dtype=ct.int32), (n_kv_heads, 1, 1, 1)
    )
    phys_slot = ct.reshape(phys_slot_val, (1, 1, 1, 1))
    p_idx = ct.reshape(ct.arange(2, dtype=ct.int32), (1, 1, 2, 1))
    d_4d = ct.reshape(ct.arange(half_d_pad, dtype=ct.int32), (1, 1, 1, half_d_pad))
    d_mask = d_4d < half_d
    b_4d = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1, 1, 1))
    sc_b = ct.reshape(ct.full((1,), pool_b, dtype=ct.int32), (1, 1))
    sc_s = ct.reshape(phys_slot_val, (1, 1))

    if task_id == n_q_heads:
        h_k = ct.reshape(n_q_heads + ct.arange(n_kv_heads, dtype=ct.int32), (n_kv_heads, 1, 1, 1))
        k_all = ct.astype(ct.gather(qkv_ptr, (b_4d, h_k, p_idx, d_4d), padding_value=0), ct.float32)
        x0 = ct.reshape(
            ct.extract(k_all, index=(0, 0, 0, 0), shape=(n_kv_heads, 1, 1, half_d_pad)),
            (n_kv_heads, half_d_pad),
        )
        x1 = ct.reshape(
            ct.extract(k_all, index=(0, 0, 1, 0), shape=(n_kv_heads, 1, 1, half_d_pad)),
            (n_kv_heads, half_d_pad),
        )
        c = ct.astype(ct.gather(cos_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        s = ct.astype(ct.gather(sin_ptr, (pos_2d, d_idx), padding_value=0), ct.float32)
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        k_rot = ct.cat(
            (
                ct.reshape(o0, (n_kv_heads, 1, 1, half_d_pad)),
                ct.reshape(o1, (n_kv_heads, 1, 1, half_d_pad)),
            ),
            axis=2,
        )
        k_rot = ct.where(d_mask, k_rot, 0.0)
        if per_head_scales == 1:
            k_max_2d = ct.max(
                ct.abs(ct.reshape(k_rot, (n_kv_heads, 2 * half_d_pad))), axis=1, keepdims=True
            )
            k_sc64 = ct.maximum(
                ct.truediv(
                    ct.astype(k_max_2d, ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN
                ),
                1.0e-6,
            )
            k_inv = ct.reshape(
                ct.astype(ct.truediv(1.0, k_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32),
                (n_kv_heads, 1, 1, 1),
            )
            k_sc = ct.astype(k_sc64, ct.float32)
            kq = ct.astype(ct.maximum(ct.minimum(k_rot * k_inv, 448.0), -448.0), k_pool_ptr.dtype)
            ct.scatter(k_pool_ptr, (bh_kv, phys_slot, p_idx, d_4d), kq, mask=d_mask)
            sc_bh = ct.reshape(
                pool_b * n_kv_heads + ct.arange(n_kv_heads, dtype=ct.int32), (n_kv_heads, 1)
            )
            ct.scatter(k_scales_ptr, (sc_bh, sc_s), k_sc)
        else:
            k_sc64 = ct.maximum(
                ct.truediv(
                    ct.astype(ct.max(ct.abs(k_rot)), ct.float64),
                    448.0,
                    rounding_mode=ct.RoundingMode.RN,
                ),
                1.0e-6,
            )
            k_inv = ct.astype(ct.truediv(1.0, k_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32)
            k_sc = ct.astype(k_sc64, ct.float32)
            kq = ct.astype(ct.maximum(ct.minimum(k_rot * k_inv, 448.0), -448.0), k_pool_ptr.dtype)
            ct.scatter(k_pool_ptr, (bh_kv, phys_slot, p_idx, d_4d), kq, mask=d_mask)
            ct.scatter(k_scales_ptr, (sc_b, sc_s), ct.reshape(k_sc, (1, 1)))
    else:
        h_v = ct.reshape(
            n_q_heads + n_kv_heads + ct.arange(n_kv_heads, dtype=ct.int32), (n_kv_heads, 1, 1, 1)
        )
        v_all = ct.astype(ct.gather(qkv_ptr, (b_4d, h_v, p_idx, d_4d), padding_value=0), ct.float32)
        v_4d = ct.where(d_mask, ct.reshape(v_all, (n_kv_heads, 1, 2, half_d_pad)), 0.0)
        if per_head_scales == 1:
            v_max_2d = ct.max(
                ct.abs(ct.reshape(v_4d, (n_kv_heads, 2 * half_d_pad))), axis=1, keepdims=True
            )
            v_sc64 = ct.maximum(
                ct.truediv(
                    ct.astype(v_max_2d, ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN
                ),
                1.0e-6,
            )
            v_inv = ct.reshape(
                ct.astype(ct.truediv(1.0, v_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32),
                (n_kv_heads, 1, 1, 1),
            )
            v_sc = ct.astype(v_sc64, ct.float32)
            vq = ct.astype(ct.maximum(ct.minimum(v_4d * v_inv, 448.0), -448.0), v_pool_ptr.dtype)
            ct.scatter(v_pool_ptr, (bh_kv, phys_slot, p_idx, d_4d), vq, mask=d_mask)
            sc_bh = ct.reshape(
                pool_b * n_kv_heads + ct.arange(n_kv_heads, dtype=ct.int32), (n_kv_heads, 1)
            )
            ct.scatter(v_scales_ptr, (sc_bh, sc_s), v_sc)
        else:
            v_sc64 = ct.maximum(
                ct.truediv(
                    ct.astype(ct.max(ct.abs(v_4d)), ct.float64),
                    448.0,
                    rounding_mode=ct.RoundingMode.RN,
                ),
                1.0e-6,
            )
            v_inv = ct.astype(ct.truediv(1.0, v_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32)
            v_sc = ct.astype(v_sc64, ct.float32)
            vq = ct.astype(ct.maximum(ct.minimum(v_4d * v_inv, 448.0), -448.0), v_pool_ptr.dtype)
            ct.scatter(v_pool_ptr, (bh_kv, phys_slot, p_idx, d_4d), vq, mask=d_mask)
            ct.scatter(v_scales_ptr, (sc_b, sc_s), ct.reshape(v_sc, (1, 1)))


def apply_rope_qk_kv_write_pos(
    qkv_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ptr: torch.Tensor,
    block_table: torch.Tensor,
    q_out: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    block_size: int = 16,
    shared_pool: bool = False,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse Q/K RoPE + Paged KV write for `S_q=1` reading device `pos_ptr` (zero alloc/host sync)."""
    bsz = qkv_2d.shape[0]
    h_total = n_q_heads + 2 * n_kv_heads
    half_d = head_dim // 2
    half_d_pad = _next_pow2(half_d)
    qkv_4d = qkv_2d.view(bsz, h_total, 2, half_d)
    q_out_3d = q_out.view(bsz * n_q_heads, 2, half_d)
    pool_rows = k_pool.shape[0]
    total_slots = k_pool.shape[-2]
    k_pool_4d = k_pool.view(pool_rows * n_kv_heads, total_slots, 2, half_d)
    v_pool_4d = v_pool.view(pool_rows * n_kv_heads, total_slots, 2, half_d)
    bt_2d = block_table.view(bsz, -1)

    if k_scales is not None and v_scales is not None and k_pool.dtype == torch.float8_e4m3fn:
        per_head = 1 if k_scales.ndim == 3 else 0
        k_sc_2d = (
            k_scales.view(pool_rows * n_kv_heads, total_slots)
            if per_head == 1
            else k_scales.view(pool_rows, total_slots)
        )
        v_sc_2d = (
            v_scales.view(pool_rows * n_kv_heads, total_slots)
            if per_head == 1
            else v_scales.view(pool_rows, total_slots)
        )
        ct.launch(
            torch.cuda.current_stream(),
            (n_q_heads + 2, bsz, 1),
            rope_qk_kv_write_pos_fp8_kernel,
            (
                qkv_4d,
                cos,
                sin,
                pos_ptr.view(bsz),
                bt_2d,
                q_out_3d,
                k_pool_4d,
                v_pool_4d,
                k_sc_2d,
                v_sc_2d,
                int(half_d),
                n_q_heads,
                n_kv_heads,
                block_size,
                half_d_pad,
                1 if shared_pool else 0,
                per_head,
            ),
        )
        return q_out.view(bsz, n_q_heads, 1, head_dim)

    ct.launch(
        torch.cuda.current_stream(),
        (h_total, bsz, 1),
        rope_qk_kv_write_pos_kernel,
        (
            qkv_4d,
            cos,
            sin,
            pos_ptr.view(bsz),
            bt_2d,
            q_out_3d,
            k_pool_4d,
            v_pool_4d,
            int(half_d),
            n_q_heads,
            n_kv_heads,
            block_size,
            half_d_pad,
            1 if shared_pool else 0,
        ),
    )
    return q_out.view(bsz, n_q_heads, 1, head_dim)
