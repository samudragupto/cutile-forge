"""Native paged KV-cache manager with head-major physical blocks & device-position in-place write."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch

from cutile_forge.cuda_tile_init import ct
from cutile_forge.runtime.memory import PinnedHostPool
from cutile_forge.runtime.native_stream import NativeStreamManager


class KVCapacityError(RuntimeError):
    """Raised when KV block allocation exceeds GPU memory budget or pool capacity."""


class BlockState(StrEnum):
    """Lifecycle state of a physical block inside `DynamicBlockPool`."""

    FREE = "free"
    OWNED = "owned"
    SHARED = "shared"
    RECLAIMABLE = "reclaimable"
    RETIRING = "retiring"


@dataclass
class _BlockMeta:
    block_id: int
    state: BlockState = BlockState.FREE
    ref_count: int = 0
    owners: set[str | int] = field(default_factory=set)
    retire_event: Any | None = None
    prefix_key: Any | None = None
    token_ids: tuple[int, ...] = ()
    pos_offset: int = 0
    namespace: Any = None
    offloaded: bool = False
    host_k: list[torch.Tensor] | None = None
    host_v: list[torch.Tensor] | None = None
    host_k_sc: list[torch.Tensor] | None = None
    host_v_sc: list[torch.Tensor] | None = None
    dirty: bool = False


@ct.kernel(occupancy=4)
def cutile_kv_cache_write_hm_kernel(
    k_src,  # (B * H_kv, S_new, D)
    v_src,  # (B * H_kv, S_new, D)
    k_pool,  # (pool_rows * H_kv, S_total, D)
    v_pool,  # (pool_rows * H_kv, S_total, D)
    slots_ptr,  # (B, S_new) int32
    h_kv: ct.Constant[int],
    d_head: ct.Constant[int],
    d_pad: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
) -> None:
    """Write `(B * H_kv, S_new, D)` K/V slices directly into head-major physical HBM blocks."""
    tok_id = ct.bid(0)
    bh_id = ct.bid(1)
    b_idx = bh_id // h_kv
    kv_h = bh_id % h_kv
    pool_bh = kv_h if is_shared_pool == 1 else bh_id

    slot_val = ct.load(
        slots_ptr, index=(b_idx, tok_id), shape=(1, 1), padding_mode=ct.PaddingMode.ZERO
    )
    slot_3d = ct.reshape(ct.astype(slot_val, ct.int32), (1, 1, 1))
    bh_3d = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1))
    d_idx = ct.arange(d_pad, dtype=ct.int32)
    d_3d = ct.reshape(d_idx, (1, 1, d_pad))
    d_mask = d_3d < d_head

    k_t = ct.load(
        k_src,
        index=(bh_id, tok_id, 0),
        shape=(1, 1, d_pad),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )
    v_t = ct.load(
        v_src,
        index=(bh_id, tok_id, 0),
        shape=(1, 1, d_pad),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )

    ct.scatter(k_pool, (bh_3d, slot_3d, d_3d), ct.astype(k_t, k_pool.dtype), mask=d_mask)
    ct.scatter(v_pool, (bh_3d, slot_3d, d_3d), ct.astype(v_t, v_pool.dtype), mask=d_mask)


@ct.kernel(occupancy=4)
def cutile_kv_cache_write_fp8_hm_kernel(
    k_src,  # (B, S_new, H_kv, D) fp16/bf16
    v_src,  # (B, S_new, H_kv, D) fp16/bf16
    k_pool,  # (pool_rows, H_kv, S_total, D) fp8_e4m3fn
    v_pool,  # (pool_rows, H_kv, S_total, D) fp8_e4m3fn
    k_scales_ptr,  # (pool_rows [* H_kv], S_total) fp32
    v_scales_ptr,  # (pool_rows [* H_kv], S_total) fp32
    slots_ptr,  # (B, S_new) int32
    h_kv: ct.Constant[int],
    h_kv_pad: ct.Constant[int],
    d_head: ct.Constant[int],
    d_pad: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Quantize `(B, S_new, H_kv, D)` to per-token or per-(head,token) FP8 E4M3 + FP32 scale."""
    tok_id = ct.bid(0)
    b_idx = ct.bid(1)
    pool_b = 0 if is_shared_pool == 1 else b_idx

    slot_val = ct.astype(
        ct.load(slots_ptr, index=(b_idx, tok_id), shape=(1, 1), padding_mode=ct.PaddingMode.ZERO),
        ct.int32,
    )
    b_4d = ct.reshape(ct.full((1,), pool_b, dtype=ct.int32), (1, 1, 1, 1))
    s_4d = ct.reshape(slot_val, (1, 1, 1, 1))
    h_4d = ct.reshape(ct.arange(h_kv_pad, dtype=ct.int32), (1, h_kv_pad, 1, 1))
    d_4d = ct.reshape(ct.arange(d_pad, dtype=ct.int32), (1, 1, 1, d_pad))
    hd_mask = (h_4d < h_kv) & (d_4d < d_head)

    k_t = ct.astype(
        ct.reshape(
            ct.load(
                k_src,
                index=(b_idx, tok_id, 0, 0),
                shape=(1, 1, h_kv_pad, d_pad),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (1, h_kv_pad, 1, d_pad),
        ),
        ct.float32,
    )
    v_t = ct.astype(
        ct.reshape(
            ct.load(
                v_src,
                index=(b_idx, tok_id, 0, 0),
                shape=(1, 1, h_kv_pad, d_pad),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (1, h_kv_pad, 1, d_pad),
        ),
        ct.float32,
    )
    if per_head_scales == 1:
        k_max_2d = ct.max(ct.abs(ct.reshape(k_t, (h_kv_pad, d_pad))), axis=1, keepdims=True)
        v_max_2d = ct.max(ct.abs(ct.reshape(v_t, (h_kv_pad, d_pad))), axis=1, keepdims=True)
        k_sc64 = ct.maximum(
            ct.truediv(ct.astype(k_max_2d, ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN),
            1.0e-6,
        )
        v_sc64 = ct.maximum(
            ct.truediv(ct.astype(v_max_2d, ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN),
            1.0e-6,
        )
        k_inv = ct.reshape(
            ct.astype(ct.truediv(1.0, k_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32),
            (1, h_kv_pad, 1, 1),
        )
        v_inv = ct.reshape(
            ct.astype(ct.truediv(1.0, v_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32),
            (1, h_kv_pad, 1, 1),
        )
        k_sc = ct.astype(k_sc64, ct.float32)
        v_sc = ct.astype(v_sc64, ct.float32)
        kq = ct.astype(ct.maximum(ct.minimum(k_t * k_inv, 448.0), -448.0), k_pool.dtype)
        vq = ct.astype(ct.maximum(ct.minimum(v_t * v_inv, 448.0), -448.0), v_pool.dtype)

        ct.scatter(k_pool, (b_4d, h_4d, s_4d, d_4d), kq, mask=hd_mask)
        ct.scatter(v_pool, (b_4d, h_4d, s_4d, d_4d), vq, mask=hd_mask)
        sc_bh = ct.reshape(pool_b * h_kv + ct.arange(h_kv_pad, dtype=ct.int32), (h_kv_pad, 1))
        sc_s = ct.reshape(slot_val, (1, 1))
        sc_mask = ct.reshape(ct.arange(h_kv_pad, dtype=ct.int32), (h_kv_pad, 1)) < h_kv
        ct.scatter(k_scales_ptr, (sc_bh, sc_s), k_sc, mask=sc_mask)
        ct.scatter(v_scales_ptr, (sc_bh, sc_s), v_sc, mask=sc_mask)
    else:
        k_sc64 = ct.maximum(
            ct.truediv(
                ct.astype(ct.max(ct.abs(k_t)), ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN
            ),
            1.0e-6,
        )
        v_sc64 = ct.maximum(
            ct.truediv(
                ct.astype(ct.max(ct.abs(v_t)), ct.float64), 448.0, rounding_mode=ct.RoundingMode.RN
            ),
            1.0e-6,
        )
        k_inv = ct.astype(ct.truediv(1.0, k_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32)
        v_inv = ct.astype(ct.truediv(1.0, v_sc64, rounding_mode=ct.RoundingMode.RN), ct.float32)
        k_sc = ct.astype(k_sc64, ct.float32)
        v_sc = ct.astype(v_sc64, ct.float32)
        kq = ct.astype(ct.maximum(ct.minimum(k_t * k_inv, 448.0), -448.0), k_pool.dtype)
        vq = ct.astype(ct.maximum(ct.minimum(v_t * v_inv, 448.0), -448.0), v_pool.dtype)

        ct.scatter(k_pool, (b_4d, h_4d, s_4d, d_4d), kq, mask=hd_mask)
        ct.scatter(v_pool, (b_4d, h_4d, s_4d, d_4d), vq, mask=hd_mask)
        sc_b = ct.reshape(ct.full((1,), pool_b, dtype=ct.int32), (1, 1))
        sc_s = ct.reshape(slot_val, (1, 1))
        ct.scatter(k_scales_ptr, (sc_b, sc_s), ct.reshape(k_sc, (1, 1)))
        ct.scatter(v_scales_ptr, (sc_b, sc_s), ct.reshape(v_sc, (1, 1)))


@ct.kernel(occupancy=4)
def cutile_kv_cache_gather_hm_kernel(
    k_pool,  # (pool_rows * H_kv, S_total, D)
    v_pool,  # (pool_rows * H_kv, S_total, D)
    k_scales_ptr,  # (pool_rows [* H_kv], S_total) float32 or dummy (1, 1)
    v_scales_ptr,  # (pool_rows [* H_kv], S_total) float32 or dummy (1, 1)
    block_table_ptr,  # (B, max_blocks) int32
    k_out,  # (B * H_kv, seq_len, D)
    v_out,  # (B * H_kv, seq_len, D)
    seq_len: int,
    h_kv: ct.Constant[int],
    block_size: ct.Constant[int],
    tile_s: ct.Constant[int],
    d_head: ct.Constant[int],
    d_pad: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
    per_head_scales: ct.Constant[int] = 0,
) -> None:
    """Gather paged K/V blocks into contiguous `(B * H_kv, seq_len, D)` buffers when needed."""
    ts_id = ct.bid(0)
    bh_id = ct.bid(1)
    b_idx = bh_id // h_kv
    kv_h = bh_id % h_kv
    pool_bh = kv_h if is_shared_pool == 1 else bh_id
    sc_row_idx = pool_bh if per_head_scales == 1 else (0 if is_shared_pool == 1 else b_idx)

    s_ids = ts_id * tile_s + ct.arange(tile_s, dtype=ct.int32)
    in_seq = s_ids < seq_len
    s_safe = ct.where(in_seq, s_ids, 0)
    blk_idx = ct.reshape(s_safe // block_size, (1, tile_s))
    blk_off = ct.reshape(s_safe % block_size, (1, tile_s))
    b_row = ct.reshape(ct.full((1,), b_idx, dtype=ct.int32), (1, 1))

    phys_blk = ct.astype(ct.gather(block_table_ptr, (b_row, blk_idx), padding_value=0), ct.int32)
    slots = phys_blk * block_size + blk_off

    slot_3d = ct.reshape(slots, (1, tile_s, 1))
    bh_3d = ct.reshape(ct.full((1,), pool_bh, dtype=ct.int32), (1, 1, 1))
    d_3d = ct.reshape(ct.arange(d_pad, dtype=ct.int32), (1, 1, d_pad))

    kv = ct.gather(k_pool, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3)
    vv = ct.gather(v_pool, (bh_3d, slot_3d, d_3d), padding_value=0, latency=3)

    if has_kv_scales == 1:
        sc_row = ct.reshape(ct.full((1,), sc_row_idx, dtype=ct.int32), (1, 1))
        ks = ct.reshape(ct.gather(k_scales_ptr, (sc_row, slots), padding_value=1.0), (1, tile_s, 1))
        vs = ct.reshape(ct.gather(v_scales_ptr, (sc_row, slots), padding_value=1.0), (1, tile_s, 1))
        kv_out = ct.astype(ct.astype(kv, ct.float32) * ks, k_out.dtype)
        vv_out = ct.astype(ct.astype(vv, ct.float32) * vs, v_out.dtype)
    else:
        kv_out = ct.astype(kv, k_out.dtype)
        vv_out = ct.astype(vv, v_out.dtype)

    ct.store(k_out, index=(bh_id, ts_id, 0), tile=kv_out)
    ct.store(v_out, index=(bh_id, ts_id, 0), tile=vv_out)


def cutile_kv_cache_write(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    shared_pool: bool = False,
) -> None:
    """Launch in-place CuTile paged KV-cache write for `(B, H_kv, S_new, D)` into head-major pool."""
    bsz, h_kv, s_new, d_head = k_new.shape
    pool_rows = k_pool.shape[0]
    total_slots = k_pool.shape[2]
    slots_2d = (
        slot_mapping.view(1, s_new).expand(bsz, s_new).contiguous()
        if slot_mapping.ndim == 1
        else slot_mapping.contiguous().view(bsz, s_new)
    )

    if not k_new.is_cuda:
        k_flat = k_pool[:pool_rows].view(pool_rows, h_kv, total_slots, d_head)
        v_flat = v_pool[:pool_rows].view(pool_rows, h_kv, total_slots, d_head)
        for b in range(bsz):
            pb = 0 if shared_pool else b
            for i in range(s_new):
                sl = int(slots_2d[b, i].item())
                k_sl = k_new[b, :, i, :]
                v_sl = v_new[b, :, i, :]
                if k_scales is not None and v_scales is not None:
                    k_sc_v: torch.Tensor | float
                    v_sc_v: torch.Tensor | float
                    if k_scales.ndim == 3:
                        k_sc_t = (k_sl.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(
                            min=1e-6
                        )
                        v_sc_t = (v_sl.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(
                            min=1e-6
                        )
                        k_scales[pb, :, sl] = k_sc_t.squeeze(-1)
                        v_scales[pb, :, sl] = v_sc_t.squeeze(-1)
                        k_sc_v, v_sc_v = k_sc_t, v_sc_t
                    else:
                        k_sc_f = max(float(k_sl.abs().max().item()) / 448.0, 1e-6)
                        v_sc_f = max(float(v_sl.abs().max().item()) / 448.0, 1e-6)
                        k_scales[pb, sl] = k_sc_f
                        v_scales[pb, sl] = v_sc_f
                        k_sc_v, v_sc_v = k_sc_f, v_sc_f
                    k_flat[pb, :, sl, :].copy_(
                        (k_sl.float() / k_sc_v).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    )
                    v_flat[pb, :, sl, :].copy_(
                        (v_sl.float() / v_sc_v).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    )
                else:
                    k_flat[pb, :, sl, :].copy_(k_sl.to(k_pool.dtype))
                    v_flat[pb, :, sl, :].copy_(v_sl.to(v_pool.dtype))
        return

    if k_scales is not None and v_scales is not None and k_pool.dtype == torch.float8_e4m3fn:
        k_src_4d = k_new.transpose(1, 2).contiguous()  # (B, S_new, H_kv, D)
        v_src_4d = v_new.transpose(1, 2).contiguous()
        h_kv_pad = 1 << max(0, (h_kv - 1).bit_length())
        d_pad = 1 << max(0, (d_head - 1).bit_length())
        per_head = 1 if k_scales.ndim == 3 else 0
        k_sc_2d = (
            k_scales.view(pool_rows * h_kv, total_slots)
            if per_head == 1
            else k_scales.view(pool_rows, total_slots)
        )
        v_sc_2d = (
            v_scales.view(pool_rows * h_kv, total_slots)
            if per_head == 1
            else v_scales.view(pool_rows, total_slots)
        )
        ct.launch(
            torch.cuda.current_stream(),
            (s_new, bsz, 1),
            cutile_kv_cache_write_fp8_hm_kernel,
            (
                k_src_4d,
                v_src_4d,
                k_pool,
                v_pool,
                k_sc_2d,
                v_sc_2d,
                slots_2d,
                h_kv,
                h_kv_pad,
                d_head,
                d_pad,
                1 if shared_pool else 0,
                per_head,
            ),
        )
        return

    k_src = k_new.contiguous().view(bsz * h_kv, s_new, d_head)
    v_src = v_new.contiguous().view(bsz * h_kv, s_new, d_head)
    if shared_pool:
        k_flat = k_pool.view(pool_rows * h_kv, total_slots, d_head)
        v_flat = v_pool.view(pool_rows * h_kv, total_slots, d_head)
    else:
        k_flat = k_pool[:bsz].view(bsz * h_kv, total_slots, d_head)
        v_flat = v_pool[:bsz].view(bsz * h_kv, total_slots, d_head)
    d_pad = 1 << max(0, (d_head - 1).bit_length())
    ct.launch(
        torch.cuda.current_stream(),
        (s_new, bsz * h_kv, 1),
        cutile_kv_cache_write_hm_kernel,
        (
            k_src,
            v_src,
            k_flat,
            v_flat,
            slots_2d.contiguous(),
            h_kv,
            d_head,
            d_pad,
            1 if shared_pool else 0,
        ),
    )


class NativePagedKVCache:
    """Zero-cat paged KV-cache with head-major `(B, H_kv, S_total, D)` physical block pools."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        max_seq_len: int = 2048,
        max_batch_size: int = 1,
        kv_dtype: str = "fp16",
        device: str | torch.device = "cuda",
        stream_manager: NativeStreamManager | None = None,
        host_pool: PinnedHostPool | None = None,
    ) -> None:
        if kv_dtype not in ("fp16", "bf16", "fp8_e4m3fn"):
            raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_seq_len = max_seq_len
        self.max_batch_size = max(1, max_batch_size)
        self.kv_dtype = kv_dtype
        self.device = torch.device(
            device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.stream_manager = stream_manager or NativeStreamManager(self.device)
        self.host_pool = host_pool or PinnedHostPool()

        if kv_dtype == "fp8_e4m3fn" and hasattr(torch, "float8_e4m3fn") and self.use_cuda:
            self.storage_dtype = torch.float8_e4m3fn
            self.output_dtype = torch.float16
        elif kv_dtype == "bf16":
            self.storage_dtype = torch.bfloat16
            self.output_dtype = torch.bfloat16
        else:
            self.storage_dtype = torch.float16
            self.output_dtype = torch.float16

        self.blocks_per_layer = (max_seq_len + block_size - 1) // block_size
        self.total_slots = self.blocks_per_layer * block_size

        self.k_pools: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, num_kv_heads, self.total_slots, head_dim),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for _ in range(num_layers)
        ]
        self.v_pools: list[torch.Tensor] = [
            torch.zeros(
                (self.max_batch_size, num_kv_heads, self.total_slots, head_dim),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for _ in range(num_layers)
        ]
        self.k_scales: list[torch.Tensor] = (
            [
                torch.ones(
                    (self.max_batch_size, self.total_slots),
                    device=self.device,
                    dtype=torch.float32,
                )
                for _ in range(num_layers)
            ]
            if self.storage_dtype == torch.float8_e4m3fn
            else []
        )
        self.v_scales: list[torch.Tensor] = (
            [
                torch.ones(
                    (self.max_batch_size, self.total_slots),
                    device=self.device,
                    dtype=torch.float32,
                )
                for _ in range(num_layers)
            ]
            if self.storage_dtype == torch.float8_e4m3fn
            else []
        )
        base_table = (
            torch.arange(self.blocks_per_layer, device=self.device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(self.max_batch_size, -1)
            .contiguous()
        )
        self.block_tables: list[torch.Tensor] = [base_table.clone() for _ in range(num_layers)]
        self._is_linear_mapping: bool = True
        self.seq_lens: list[int] = [0] * num_layers

        # Preallocated linear slot index table [0, 1, ..., total_slots - 1] (zero runtime fill/arange)
        self._linear_slots = torch.arange(self.total_slots, device=self.device, dtype=torch.int32)

        # Lazy scratchpad only allocated if FP16/BF16 dequantization or non-linear gather is requested
        self._k_work: list[torch.Tensor] = []
        self._v_work: list[torch.Tensor] = []
        self._dummy_scale = torch.ones((1, 1), device=self.device, dtype=torch.float32)

    def bytes_per_token(self) -> float:
        """Exact K/V + scale storage bytes per token per layer (matching KVPage accounting)."""
        elem_b = 1 if self.storage_dtype == torch.float8_e4m3fn else 2
        scale_b = 8 if self.storage_dtype == torch.float8_e4m3fn else 0
        return float(2 * self.num_kv_heads * self.head_dim * elem_b + scale_b)

    def reset(self) -> None:
        self.seq_lens = [0] * self.num_layers

    def truncate(self, new_len: int) -> None:
        """Roll back KV sequence length across all layers to `new_len` (O(1) speculative rollback)."""
        clamped = max(0, min(new_len, self.max_seq_len))
        self.seq_lens = [clamped] * self.num_layers

    def ensure_batch_capacity(self, batch_size: int) -> None:
        """Expand physical KV pools to `batch_size`, preserving live slots in `[0:old_batch_size]`."""
        if batch_size <= self.max_batch_size:
            return
        old_bsz = self.max_batch_size
        self.max_batch_size = batch_size

        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []
        new_bt: list[torch.Tensor] = []
        base_row = torch.arange(self.blocks_per_layer, device=self.device, dtype=torch.int32)
        for idx in range(self.num_layers):
            kp = torch.zeros(
                (batch_size, self.num_kv_heads, self.total_slots, self.head_dim),
                device=self.device,
                dtype=self.storage_dtype,
            )
            vp = torch.zeros_like(kp)
            kp[:old_bsz].copy_(self.k_pools[idx])
            vp[:old_bsz].copy_(self.v_pools[idx])
            new_k.append(kp)
            new_v.append(vp)

            bt = torch.empty(
                (batch_size, self.blocks_per_layer), device=self.device, dtype=torch.int32
            )
            bt[:old_bsz].copy_(self.block_tables[idx])
            bt[old_bsz:].copy_(base_row.unsqueeze(0).expand(batch_size - old_bsz, -1))
            new_bt.append(bt)

        self.k_pools = new_k
        self.v_pools = new_v
        self.block_tables = new_bt

        if self.k_scales:
            new_ks: list[torch.Tensor] = []
            new_vs: list[torch.Tensor] = []
            for idx in range(self.num_layers):
                ks = torch.ones(
                    (batch_size, self.total_slots), device=self.device, dtype=torch.float32
                )
                vs = torch.ones_like(ks)
                ks[:old_bsz].copy_(self.k_scales[idx])
                vs[:old_bsz].copy_(self.v_scales[idx])
                new_ks.append(ks)
                new_vs.append(vs)
            self.k_scales = new_ks
            self.v_scales = new_vs

        if self._k_work:
            work_elems = batch_size * self.num_kv_heads * self.max_seq_len * self.head_dim
            self._k_work = [
                torch.empty((work_elems,), device=self.device, dtype=self.output_dtype)
                for _ in range(self.num_layers)
            ]
            self._v_work = [
                torch.empty((work_elems,), device=self.device, dtype=self.output_dtype)
                for _ in range(self.num_layers)
            ]

    def get_kv(
        self,
        layer_idx: int,
        end_pos: int | None = None,
        batch_size: int = 1,
        allow_native_dtype: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(B, H_kv, S_kv, D)` K and V views (FP16/BF16 by default, or native dtype if allowed)."""
        seq_len = self.seq_lens[layer_idx] if end_pos is None else end_pos
        if self._is_linear_mapping and (
            self.storage_dtype in (torch.float16, torch.bfloat16) or allow_native_dtype
        ):
            return (
                self.k_pools[layer_idx][:batch_size, :, :seq_len, :],
                self.v_pools[layer_idx][:batch_size, :, :seq_len, :],
            )

        if not self._k_work:
            work_elems = self.max_batch_size * self.num_kv_heads * self.max_seq_len * self.head_dim
            self._k_work = [
                torch.empty((work_elems,), device=self.device, dtype=self.output_dtype)
                for _ in range(self.num_layers)
            ]
            self._v_work = [
                torch.empty((work_elems,), device=self.device, dtype=self.output_dtype)
                for _ in range(self.num_layers)
            ]

        n_elems = batch_size * self.num_kv_heads * seq_len * self.head_dim
        k_out = self._k_work[layer_idx][:n_elems].view(
            batch_size * self.num_kv_heads, seq_len, self.head_dim
        )
        v_out = self._v_work[layer_idx][:n_elems].view(
            batch_size * self.num_kv_heads, seq_len, self.head_dim
        )

        has_scales = bool(self.k_scales and self.v_scales and not allow_native_dtype)
        if not self.use_cuda:
            bt = self.block_tables[layer_idx]
            for b in range(batch_size):
                for s in range(seq_len):
                    sl = int(bt[b, s // self.block_size].item()) * self.block_size + (
                        s % self.block_size
                    )
                    k_sl = self.k_pools[layer_idx][b, :, sl, :].float()
                    v_sl = self.v_pools[layer_idx][b, :, sl, :].float()
                    if has_scales:
                        k_sl = k_sl * self.k_scales[layer_idx][b, sl]
                        v_sl = v_sl * self.v_scales[layer_idx][b, sl]
                    k_out[b * self.num_kv_heads : (b + 1) * self.num_kv_heads, s, :].copy_(
                        k_sl.to(self.output_dtype)
                    )
                    v_out[b * self.num_kv_heads : (b + 1) * self.num_kv_heads, s, :].copy_(
                        v_sl.to(self.output_dtype)
                    )
            return (
                k_out.view(batch_size, self.num_kv_heads, seq_len, self.head_dim),
                v_out.view(batch_size, self.num_kv_heads, seq_len, self.head_dim),
            )

        tile_s = 16
        d_pad = 1 << max(0, (self.head_dim - 1).bit_length())
        k_sc_ptr = self.k_scales[layer_idx][:batch_size] if has_scales else self._dummy_scale
        v_sc_ptr = self.v_scales[layer_idx][:batch_size] if has_scales else self._dummy_scale
        ct.launch(
            torch.cuda.current_stream(),
            (ct.cdiv(seq_len, tile_s), batch_size * self.num_kv_heads, 1),
            cutile_kv_cache_gather_hm_kernel,
            (
                self.k_pools[layer_idx][:batch_size].view(
                    batch_size * self.num_kv_heads, self.total_slots, self.head_dim
                ),
                self.v_pools[layer_idx][:batch_size].view(
                    batch_size * self.num_kv_heads, self.total_slots, self.head_dim
                ),
                k_sc_ptr,
                v_sc_ptr,
                self.block_tables[layer_idx][:batch_size],
                k_out,
                v_out,
                seq_len,
                self.num_kv_heads,
                self.block_size,
                tile_s,
                self.head_dim,
                d_pad,
                1 if has_scales else 0,
                0,
                0,
            ),
        )
        return (
            k_out.view(batch_size, self.num_kv_heads, seq_len, self.head_dim),
            v_out.view(batch_size, self.num_kv_heads, seq_len, self.head_dim),
        )

    def append_and_get(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append `(B, H_kv, S_new, D)` in-place and return `(B, H_kv, S_tot, D)` FP16/BF16 views."""
        bsz = int(k_new.shape[0])
        self.ensure_batch_capacity(bsz)
        cur = self.seq_lens[layer_idx] if start_pos is None else start_pos
        s_new = int(k_new.shape[2])
        end_pos = cur + s_new
        if end_pos > self.max_seq_len:
            raise RuntimeError(
                f"KV sequence length {end_pos} exceeds max_seq_len={self.max_seq_len}"
            )

        if self._is_linear_mapping:
            slots = self._linear_slots[cur:end_pos]
        else:
            pos_vec = self._linear_slots[cur:end_pos]
            blk_idx = pos_vec // self.block_size
            blk_off = pos_vec % self.block_size
            slots = self.block_tables[layer_idx][:bsz, blk_idx] * self.block_size + blk_off
        k_sc = self.k_scales[layer_idx] if self.k_scales else None
        v_sc = self.v_scales[layer_idx] if self.v_scales else None
        cutile_kv_cache_write(
            k_new,
            v_new,
            self.k_pools[layer_idx],
            self.v_pools[layer_idx],
            slots,
            k_scales=k_sc,
            v_scales=v_sc,
        )
        self.seq_lens[layer_idx] = end_pos
        return self.get_kv(layer_idx, end_pos=end_pos, batch_size=bsz)


class DynamicBlockPool:
    """Shared dynamic physical KV-block allocator with stream-safe retirement & reclamation."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        gpu_budget_bytes: int = 512 * 1024 * 1024,
        num_blocks: int | None = None,
        kv_dtype: str = "fp16",
        device: str | torch.device = "cuda",
        stream_manager: NativeStreamManager | None = None,
        host_pool: PinnedHostPool | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if kv_dtype not in ("fp16", "bf16", "fp8_e4m3fn"):
            raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.kv_dtype = kv_dtype
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.device = torch.device(
            device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.stream_manager = stream_manager or NativeStreamManager(self.device)
        self.host_pool = host_pool or PinnedHostPool()

        if kv_dtype == "fp8_e4m3fn" and hasattr(torch, "float8_e4m3fn") and self.use_cuda:
            self.storage_dtype = torch.float8_e4m3fn
            self.output_dtype = torch.float16
            elem_bytes = 1
            scale_bytes = 2 * num_kv_heads * block_size * 4
        elif kv_dtype == "bf16":
            self.storage_dtype = torch.bfloat16
            self.output_dtype = torch.bfloat16
            elem_bytes = 2
            scale_bytes = 0
        else:
            self.storage_dtype = torch.float16
            self.output_dtype = torch.float16
            elem_bytes = 2
            scale_bytes = 0

        self.bytes_per_block_per_layer: int = (
            2 * num_kv_heads * block_size * head_dim * elem_bytes + scale_bytes
        )
        self.bytes_per_block_all_layers: int = num_layers * self.bytes_per_block_per_layer
        max_fit = self.gpu_budget_bytes // max(1, self.bytes_per_block_all_layers)
        if num_blocks is None:
            resolved_blocks = max_fit
        else:
            resolved_blocks = int(num_blocks)
            if resolved_blocks * self.bytes_per_block_all_layers > self.gpu_budget_bytes:
                raise KVCapacityError(
                    f"Requested num_blocks={resolved_blocks} "
                    f"({resolved_blocks * self.bytes_per_block_all_layers} bytes) exceeds "
                    f"gpu_budget_bytes={self.gpu_budget_bytes}"
                )
        if resolved_blocks < 1:
            raise KVCapacityError(
                f"gpu_budget_bytes={self.gpu_budget_bytes} cannot fit 1 block "
                f"({self.bytes_per_block_all_layers} bytes required across {num_layers} layers)"
            )

        self.total_blocks: int = resolved_blocks
        # Reserve one trailing internal sink block for padded CUDA Graph lanes and graph capture
        self.scratch_block_id: int = self.total_blocks
        self.total_slots: int = (self.total_blocks + 1) * self.block_size
        self.allocated_pool_bytes: int = self.total_blocks * self.bytes_per_block_all_layers

        self.k_pools: list[torch.Tensor] = [
            torch.zeros(
                (1, num_kv_heads, self.total_slots, head_dim),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for _ in range(num_layers)
        ]
        self.v_pools: list[torch.Tensor] = [
            torch.zeros(
                (1, num_kv_heads, self.total_slots, head_dim),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for _ in range(num_layers)
        ]
        self.k_scales: list[torch.Tensor] = (
            [
                torch.ones(
                    (1, num_kv_heads, self.total_slots), device=self.device, dtype=torch.float32
                )
                for _ in range(num_layers)
            ]
            if self.storage_dtype == torch.float8_e4m3fn
            else []
        )
        self.v_scales: list[torch.Tensor] = (
            [
                torch.ones(
                    (1, num_kv_heads, self.total_slots), device=self.device, dtype=torch.float32
                )
                for _ in range(num_layers)
            ]
            if self.storage_dtype == torch.float8_e4m3fn
            else []
        )
        self._dummy_scale = torch.ones((1, 1), device=self.device, dtype=torch.float32)

        self._lock = threading.RLock()
        self._blocks: dict[int, _BlockMeta] = {
            bid: _BlockMeta(block_id=bid) for bid in range(self.total_blocks)
        }
        self._free_queue: deque[int] = deque(range(self.total_blocks))
        self._reclaimable_lru: OrderedDict[int, Any] = OrderedDict()
        self._retiring_set: set[int] = set()
        self._req_blocks: dict[str | int, list[int | None]] = {}
        self._reclaim_callbacks: list[Callable[[int, Any], None]] = []

        self.evictions: int = 0
        self.evictions_by_reason: dict[str, int] = {
            "lru_capacity": 0,
            "namespace_invalidation": 0,
            "explicit_reclaim": 0,
        }
        self.offloads: int = 0
        self.restores: int = 0
        self.capacity_rejections: int = 0
        self.window_reclamations: int = 0
        self.kv_copy_count: int = 0
        self.cow_events: int = 0
        self.cow_block_copies: int = 0
        self.blocks_shared: int = 0
        self.shared_page_mutation_bytes: int = 0

    def register_reclaim_callback(self, cb: Callable[[int, Any], None]) -> None:
        self._reclaim_callbacks.append(cb)

    def _notify_reclaimed(self, block_id: int, prefix_key: Any) -> None:
        for cb in self._reclaim_callbacks:
            cb(block_id, prefix_key)

    def _zero_block_storage(self, block_id: int) -> None:
        start = block_id * self.block_size
        end = start + self.block_size
        for l_idx in range(self.num_layers):
            self.k_pools[l_idx][:, :, start:end, :].zero_()
            self.v_pools[l_idx][:, :, start:end, :].zero_()
            if self.k_scales:
                self.k_scales[l_idx][..., start:end].fill_(1.0)
                self.v_scales[l_idx][..., start:end].fill_(1.0)
        meta = self._blocks[block_id]
        meta.dirty = False
        meta.offloaded = False
        meta.host_k = None
        meta.host_v = None
        meta.host_k_sc = None
        meta.host_v_sc = None

    def poll_retired(self) -> int:
        """Transition any `RETIRING` blocks whose CUDA stream event completed to `FREE`."""
        with self._lock:
            completed = 0
            for bid in list(self._retiring_set):
                meta = self._blocks[bid]
                ev = meta.retire_event
                done = True if (ev is None or not self.use_cuda) else bool(ev.query())
                if done:
                    self._retiring_set.discard(bid)
                    meta.retire_event = None
                    meta.state = BlockState.FREE
                    meta.ref_count = 0
                    meta.owners.clear()
                    meta.token_ids = ()
                    meta.pos_offset = 0
                    meta.namespace = None
                    self._free_queue.append(bid)
                    completed += 1
            return completed

    def synchronize_retired(self) -> int:
        """Wait for all pending `RETIRING` CUDA events and recycle their blocks to `FREE`."""
        with self._lock:
            completed = 0
            for bid in sorted(self._retiring_set):
                meta = self._blocks[bid]
                ev = meta.retire_event
                if ev is not None and self.use_cuda:
                    ev.synchronize()
                self._retiring_set.discard(bid)
                meta.retire_event = None
                meta.state = BlockState.FREE
                meta.ref_count = 0
                meta.owners.clear()
                meta.token_ids = ()
                meta.pos_offset = 0
                meta.namespace = None
                self._free_queue.append(bid)
                completed += 1
            return completed

    def available_blocks_count(self, include_retiring: bool = False) -> int:
        with self._lock:
            self.poll_retired()
            total = len(self._free_queue) + len(self._reclaimable_lru)
            if include_retiring:
                total += len(self._retiring_set)
            return total

    def alloc_blocks(
        self,
        req_id: str | int,
        count: int,
        allow_reclaim: bool = True,
        zero_init: bool = True,
    ) -> list[int]:
        """Allocate `count` private `OWNED` blocks atomically, or raise `KVCapacityError`."""
        if count <= 0:
            return []
        with self._lock:
            self.poll_retired()
            avail = len(self._free_queue) + (len(self._reclaimable_lru) if allow_reclaim else 0)
            if avail < count and self._retiring_set:
                self.synchronize_retired()
                avail = len(self._free_queue) + (len(self._reclaimable_lru) if allow_reclaim else 0)
            if avail < count:
                self.capacity_rejections += 1
                raise KVCapacityError(
                    f"Cannot allocate {count} KV blocks for request {req_id!r}: "
                    f"available={avail}, free={len(self._free_queue)}, "
                    f"reclaimable={len(self._reclaimable_lru)}, retiring={len(self._retiring_set)}"
                )

            acquired: list[int] = []
            while len(acquired) < count and self._free_queue:
                acquired.append(self._free_queue.popleft())
            while len(acquired) < count and allow_reclaim and self._reclaimable_lru:
                bid, pkey = self._reclaimable_lru.popitem(last=False)
                meta = self._blocks[bid]
                if meta.retire_event is not None and self.use_cuda:
                    torch.cuda.current_stream().wait_event(meta.retire_event)
                    meta.retire_event = None
                meta.prefix_key = None
                meta.token_ids = ()
                meta.pos_offset = 0
                meta.namespace = None
                self.evictions += 1
                self.evictions_by_reason["lru_capacity"] += 1
                self._notify_reclaimed(bid, pkey)
                acquired.append(bid)

            req_list = self._req_blocks.setdefault(req_id, [])
            for bid in acquired:
                meta = self._blocks[bid]
                if meta.retire_event is not None and self.use_cuda:
                    torch.cuda.current_stream().wait_event(meta.retire_event)
                    meta.retire_event = None
                if zero_init and meta.dirty:
                    self._zero_block_storage(bid)
                meta.dirty = True
                meta.state = BlockState.OWNED
                meta.ref_count = 1
                meta.owners = {req_id}
                meta.prefix_key = None
                meta.token_ids = ()
                meta.pos_offset = 0
                meta.namespace = None
                req_list.append(bid)
            return acquired

    def touch_block(self, block_id: int) -> None:
        """Refresh LRU position of a reclaimable prefix block on cache hit."""
        with self._lock:
            if block_id in self._reclaimable_lru:
                self._reclaimable_lru.move_to_end(block_id)

    def mark_prefix_block(
        self,
        block_id: int,
        prefix_key: Any,
        req_id: str | int | None = None,
        *,
        token_ids: tuple[int, ...] | None = None,
        pos_offset: int | None = None,
        namespace: Any = None,
    ) -> None:
        """Promote a populated block to immutable `SHARED` (or `RECLAIMABLE` if unowned)."""
        with self._lock:
            meta = self._blocks[block_id]
            meta.prefix_key = prefix_key
            if token_ids is not None:
                meta.token_ids = (
                    token_ids if isinstance(token_ids, tuple) else tuple(int(x) for x in token_ids)
                )
            elif (
                isinstance(prefix_key, tuple)
                and len(prefix_key) >= 3
                and isinstance(prefix_key[2], tuple)
            ):
                blk_idx_in = int(prefix_key[1])
                raw_toks = prefix_key[2]
                meta.token_ids = tuple(int(x) for x in raw_toks[-self.block_size :])
                if pos_offset is None:
                    pos_offset = blk_idx_in * self.block_size
                if namespace is None:
                    namespace = prefix_key[0]
            if pos_offset is not None:
                meta.pos_offset = int(pos_offset)
            if namespace is not None:
                meta.namespace = namespace
            if req_id is not None and req_id not in meta.owners:
                meta.owners.add(req_id)
                self._req_blocks.setdefault(req_id, []).append(block_id)
            meta.ref_count = len(meta.owners)
            if meta.ref_count > 0:
                meta.state = BlockState.SHARED
                self._reclaimable_lru.pop(block_id, None)
            else:
                meta.state = BlockState.RECLAIMABLE
                self._reclaimable_lru[block_id] = prefix_key
                self._reclaimable_lru.move_to_end(block_id)

    def share_block(self, req_id: str | int, block_id: int) -> None:
        """Attach `req_id` as a shared reader of immutable prefix block `block_id`."""
        with self._lock:
            meta = self._blocks[block_id]
            if meta.state not in (BlockState.SHARED, BlockState.RECLAIMABLE, BlockState.OWNED):
                raise RuntimeError(f"Cannot share block {block_id} in state {meta.state}")
            if meta.state == BlockState.RECLAIMABLE:
                self._reclaimable_lru.pop(block_id, None)
            meta.retire_event = None
            meta.owners.add(req_id)
            meta.ref_count = len(meta.owners)
            meta.state = BlockState.SHARED
            self._req_blocks.setdefault(req_id, []).append(block_id)
            self.blocks_shared += 1

    def _retire_or_free_block(
        self,
        bid: int,
        record_stream_event: bool,
        shared_event: Any | None = None,
    ) -> None:
        meta = self._blocks[bid]
        meta.owners.clear()
        meta.ref_count = 0
        meta.prefix_key = None
        meta.token_ids = ()
        meta.pos_offset = 0
        meta.namespace = None
        if record_stream_event and self.use_cuda:
            if shared_event is None:
                ev = torch.cuda.Event(enable_timing=False)
                ev.record(torch.cuda.current_stream())
            else:
                ev = shared_event
            meta.retire_event = ev
            meta.state = BlockState.RETIRING
            self._retiring_set.add(bid)
        else:
            meta.retire_event = None
            meta.state = BlockState.FREE
            self._free_queue.append(bid)

    def free_request_blocks(self, req_id: str | int, record_stream_event: bool = True) -> int:
        """Release all blocks held by `req_id` cleanly without dropping shared blocks."""
        with self._lock:
            blk_list = self._req_blocks.pop(req_id, [])
            released = 0
            seen: set[int] = set()
            shared_ev: Any | None = None

            def _get_event() -> Any:
                nonlocal shared_ev
                if shared_ev is None:
                    ev = torch.cuda.Event(enable_timing=False)
                    ev.record(torch.cuda.current_stream())
                    shared_ev = ev
                return shared_ev

            for bid in blk_list:
                if bid is None or bid in seen:
                    continue
                seen.add(bid)
                meta = self._blocks[bid]
                meta.owners.discard(req_id)
                meta.ref_count = len(meta.owners)
                released += 1
                if meta.prefix_key is not None:
                    if meta.ref_count == 0:
                        if record_stream_event and self.use_cuda:
                            meta.retire_event = _get_event()
                        meta.state = BlockState.RECLAIMABLE
                        self._reclaimable_lru[bid] = meta.prefix_key
                        self._reclaimable_lru.move_to_end(bid)
                    else:
                        meta.state = BlockState.SHARED
                elif meta.ref_count > 0:
                    meta.state = BlockState.SHARED if meta.ref_count > 1 else BlockState.OWNED
                else:
                    self._retire_or_free_block(
                        bid,
                        record_stream_event=record_stream_event,
                        shared_event=(
                            _get_event() if (record_stream_event and self.use_cuda) else None
                        ),
                    )
            return released

    def invalidate_prefix_blocks(self, predicate: Callable[[Any], bool] | None = None) -> int:
        """Invalidate cached prefix blocks matching `predicate` (or all if None)."""
        with self._lock:
            invalidated = 0
            for bid, meta in self._blocks.items():
                if meta.prefix_key is None:
                    continue
                if predicate is not None and not predicate(meta.prefix_key):
                    continue
                meta.prefix_key = None
                meta.token_ids = ()
                meta.pos_offset = 0
                meta.namespace = None
                invalidated += 1
                self.evictions_by_reason["namespace_invalidation"] += 1
                if meta.state == BlockState.RECLAIMABLE:
                    self._reclaimable_lru.pop(bid, None)
                    if meta.retire_event is not None and self.use_cuda:
                        meta.state = BlockState.RETIRING
                        self._retiring_set.add(bid)
                    else:
                        meta.state = BlockState.FREE
                        self._free_queue.append(bid)
                elif meta.state == BlockState.SHARED and meta.ref_count == 1:
                    meta.state = BlockState.OWNED
            return invalidated

    def release_expired_window_blocks(
        self,
        req_id: str | int,
        current_pos: int,
        sliding_window: int,
        record_stream_event: bool = True,
    ) -> list[int]:
        """Reclaim leading private blocks strictly outside `current_pos - sliding_window`."""
        if sliding_window <= 0:
            return []
        with self._lock:
            req_list = self._req_blocks.get(req_id)
            if not req_list:
                return []
            cutoff = current_pos - sliding_window
            reclaimed_ids: list[int] = []
            for log_idx, bid in enumerate(req_list):
                if bid is None:
                    continue
                block_end_pos = (log_idx + 1) * self.block_size - 1
                if block_end_pos <= cutoff:
                    meta = self._blocks[bid]
                    if (
                        meta.state == BlockState.OWNED
                        and meta.owners == {req_id}
                        and meta.prefix_key is None
                    ):
                        req_list[log_idx] = None
                        self._retire_or_free_block(bid, record_stream_event=record_stream_event)
                        reclaimed_ids.append(bid)
                        self.window_reclamations += 1
                        self.evictions_by_reason["explicit_reclaim"] += 1
            return reclaimed_ids

    def ensure_blocks_for_pos(
        self,
        req_id: str | int,
        end_pos: int,
        sliding_window: int = 0,
        record_stream_event: bool = True,
        *,
        zero_init: bool = True,
    ) -> list[int]:
        """Reclaim expired window blocks and allocate any missing blocks up to `end_pos`."""
        with self._lock:
            if sliding_window > 0:
                self.release_expired_window_blocks(
                    req_id,
                    current_pos=max(0, end_pos - 1),
                    sliding_window=sliding_window,
                    record_stream_event=record_stream_event,
                )
            needed_logical = (end_pos + self.block_size - 1) // self.block_size
            cur_list = self._req_blocks.setdefault(req_id, [])
            missing = max(0, needed_logical - len(cur_list))
            if missing > 0:
                return self.alloc_blocks(req_id, missing, zero_init=zero_init)
            return []

    def get_request_block_ids(self, req_id: str | int) -> list[int | None]:
        with self._lock:
            return list(self._req_blocks.get(req_id, ()))

    def block_table_row_list(self, req_id: str | int, max_blocks: int) -> list[int]:
        """Build `max_blocks`-len physical block list padding missing/retired slots with `scratch_block_id`."""
        with self._lock:
            raw = self._req_blocks.get(req_id, [])
            resolved = [int(self.scratch_block_id if b is None else b) for b in raw[:max_blocks]]
            if len(resolved) < max_blocks:
                resolved.extend([self.scratch_block_id] * (max_blocks - len(resolved)))
            return resolved

    def block_table_for_request(
        self, req_id: str | int, max_blocks: int | None = None
    ) -> torch.Tensor:
        """Build `(1, num_blocks)` int32 physical block table substituting safe live block for None."""
        with self._lock:
            raw = self._req_blocks.get(req_id, [])
            fallback = next((b for b in raw if b is not None), self.scratch_block_id)
            resolved = [int(fallback if b is None else b) for b in raw]
            if max_blocks is not None and len(resolved) < max_blocks:
                resolved.extend([fallback] * (max_blocks - len(resolved)))
            elif not resolved:
                resolved = [self.scratch_block_id]
            return torch.tensor([resolved], device=self.device, dtype=torch.int32)

    def _cow_clone_block_locked(self, req_id: str | int, log_idx: int, old_bid: int) -> int:
        """Clone an immutable/shared physical block to a fresh private `OWNED` block for `req_id`."""
        old_meta = self._blocks[old_bid]
        self.restore_block(old_bid)
        new_bid = self.alloc_blocks(req_id, 1, zero_init=False)[0]
        blk_list = self._req_blocks[req_id]
        # `alloc_blocks` appends `new_bid` at the end; move it to `log_idx`.
        blk_list.pop()
        blk_list[log_idx] = new_bid

        src0 = old_bid * self.block_size
        src1 = src0 + self.block_size
        dst0 = new_bid * self.block_size
        dst1 = dst0 + self.block_size
        for l_idx in range(self.num_layers):
            self.k_pools[l_idx][:, :, dst0:dst1, :].copy_(self.k_pools[l_idx][:, :, src0:src1, :])
            self.v_pools[l_idx][:, :, dst0:dst1, :].copy_(self.v_pools[l_idx][:, :, src0:src1, :])
            if self.k_scales:
                self.k_scales[l_idx][..., dst0:dst1].copy_(self.k_scales[l_idx][..., src0:src1])
                self.v_scales[l_idx][..., dst0:dst1].copy_(self.v_scales[l_idx][..., src0:src1])

        old_meta.owners.discard(req_id)
        old_meta.ref_count = len(old_meta.owners)
        if old_meta.prefix_key is not None:
            if old_meta.ref_count == 0:
                old_meta.state = BlockState.RECLAIMABLE
                self._reclaimable_lru[old_bid] = old_meta.prefix_key
                self._reclaimable_lru.move_to_end(old_bid)
            else:
                old_meta.state = BlockState.SHARED
        elif old_meta.ref_count == 1:
            old_meta.state = BlockState.OWNED
        elif old_meta.ref_count == 0:
            self._retire_or_free_block(old_bid, record_stream_event=True)

        self.cow_events += 1
        self.cow_block_copies += 1
        return new_bid

    def write_kv(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        req_id: str | int,
        start_pos: int,
    ) -> None:
        """Write `(1, H_kv, S_new, D)` into request's physical blocks at `start_pos` (COW on shared)."""
        s_new = int(k_new.shape[2])
        if s_new <= 0:
            return
        end_pos = start_pos + s_new
        with self._lock:
            self.ensure_blocks_for_pos(req_id, end_pos)
            blk_list = self._req_blocks[req_id]
            first_blk = start_pos // self.block_size
            last_blk = (end_pos - 1) // self.block_size
            for log_idx in range(first_blk, last_blk + 1):
                bid = blk_list[log_idx]
                if bid is None:
                    raise RuntimeError(
                        f"Attempted write into retired logical block at log_idx={log_idx}"
                    )
                meta = self._blocks[bid]
                if (
                    meta.state in (BlockState.SHARED, BlockState.RECLAIMABLE)
                    or meta.ref_count > 1
                    or meta.prefix_key is not None
                ):
                    self._cow_clone_block_locked(req_id, log_idx, bid)

            slots = []
            for pos in range(start_pos, end_pos):
                bid = blk_list[pos // self.block_size]
                if bid is None:
                    raise RuntimeError(f"Attempted write into retired logical block at pos={pos}")
                self.restore_block(bid)
                slots.append(bid * self.block_size + (pos % self.block_size))
        slot_t = torch.tensor(slots, device=self.device, dtype=torch.int32)
        k_sc = self.k_scales[layer_idx] if self.k_scales else None
        v_sc = self.v_scales[layer_idx] if self.v_scales else None
        cutile_kv_cache_write(
            k_new,
            v_new,
            self.k_pools[layer_idx],
            self.v_pools[layer_idx],
            slot_t,
            k_scales=k_sc,
            v_scales=v_sc,
            shared_pool=True,
        )

    def get_kv(
        self,
        layer_idx: int,
        req_id: str | int,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather `(1, H_kv, seq_len, D)` KV views for `req_id`."""
        if seq_len <= 0:
            empty = torch.empty(
                (1, self.num_kv_heads, 0, self.head_dim),
                device=self.device,
                dtype=self.output_dtype,
            )
            return empty, empty
        raw = self._req_blocks.get(req_id, [])
        for b in raw:
            if b is not None:
                self.restore_block(b)
        bt = self.block_table_for_request(
            req_id, max_blocks=(seq_len + self.block_size - 1) // self.block_size
        )
        k_out = torch.empty(
            (self.num_kv_heads, seq_len, self.head_dim),
            device=self.device,
            dtype=self.output_dtype,
        )
        v_out = torch.empty_like(k_out)
        has_scales = bool(self.k_scales and self.v_scales)
        if not self.use_cuda:
            for s in range(seq_len):
                sl = int(bt[0, s // self.block_size].item()) * self.block_size + (
                    s % self.block_size
                )
                ks = self.k_pools[layer_idx][0, :, sl, :].float()
                vs = self.v_pools[layer_idx][0, :, sl, :].float()
                if has_scales:
                    if self.k_scales[layer_idx].ndim == 3:
                        ks = ks * self.k_scales[layer_idx][0, :, sl].unsqueeze(-1)
                        vs = vs * self.v_scales[layer_idx][0, :, sl].unsqueeze(-1)
                    else:
                        ks = ks * self.k_scales[layer_idx][0, sl]
                        vs = vs * self.v_scales[layer_idx][0, sl]
                k_out[:, s, :].copy_(ks.to(self.output_dtype))
                v_out[:, s, :].copy_(vs.to(self.output_dtype))
            return k_out.unsqueeze(0), v_out.unsqueeze(0)

        tile_s = 16
        d_pad = 1 << max(0, (self.head_dim - 1).bit_length())
        per_head_scales = 1 if (has_scales and self.k_scales[layer_idx].ndim == 3) else 0
        k_sc_ptr = (
            self.k_scales[layer_idx].view(self.num_kv_heads, self.total_slots)
            if per_head_scales == 1
            else (self.k_scales[layer_idx] if has_scales else self._dummy_scale)
        )
        v_sc_ptr = (
            self.v_scales[layer_idx].view(self.num_kv_heads, self.total_slots)
            if per_head_scales == 1
            else (self.v_scales[layer_idx] if has_scales else self._dummy_scale)
        )
        ct.launch(
            torch.cuda.current_stream(),
            (ct.cdiv(seq_len, tile_s), self.num_kv_heads, 1),
            cutile_kv_cache_gather_hm_kernel,
            (
                self.k_pools[layer_idx].view(self.num_kv_heads, self.total_slots, self.head_dim),
                self.v_pools[layer_idx].view(self.num_kv_heads, self.total_slots, self.head_dim),
                k_sc_ptr,
                v_sc_ptr,
                bt,
                k_out,
                v_out,
                seq_len,
                self.num_kv_heads,
                self.block_size,
                tile_s,
                self.head_dim,
                d_pad,
                1 if has_scales else 0,
                1,
                per_head_scales,
            ),
        )
        return k_out.unsqueeze(0), v_out.unsqueeze(0)

    def offload_block(self, block_id: int) -> None:
        """Copy block KV + FP8 scales to host DDR5 memory (preserving values & dtype)."""
        meta = self._blocks[block_id]
        if meta.offloaded:
            return
        start = block_id * self.block_size
        end = start + self.block_size
        hk: list[torch.Tensor] = []
        hv: list[torch.Tensor] = []
        hk_sc: list[torch.Tensor] = []
        hv_sc: list[torch.Tensor] = []
        pin = self.use_cuda
        for l_idx in range(self.num_layers):
            k_sl = self.k_pools[l_idx][:, :, start:end, :]
            v_sl = self.v_pools[l_idx][:, :, start:end, :]
            k_dst = torch.empty(k_sl.shape, dtype=k_sl.dtype, device="cpu", pin_memory=pin)
            v_dst = torch.empty(v_sl.shape, dtype=v_sl.dtype, device="cpu", pin_memory=pin)
            k_dst.copy_(k_sl)
            v_dst.copy_(v_sl)
            hk.append(k_dst)
            hv.append(v_dst)
            if self.k_scales:
                ks_sl = self.k_scales[l_idx][..., start:end]
                vs_sl = self.v_scales[l_idx][..., start:end]
                ks_d = torch.empty(ks_sl.shape, dtype=torch.float32, device="cpu", pin_memory=pin)
                vs_d = torch.empty(vs_sl.shape, dtype=torch.float32, device="cpu", pin_memory=pin)
                ks_d.copy_(ks_sl)
                vs_d.copy_(vs_sl)
                hk_sc.append(ks_d)
                hv_sc.append(vs_d)
        meta.host_k = hk
        meta.host_v = hv
        meta.host_k_sc = hk_sc if hk_sc else None
        meta.host_v_sc = hv_sc if hv_sc else None
        meta.offloaded = True
        self.offloads += 1

    def restore_block(self, block_id: int) -> None:
        """Restore previously offloaded block back into GPU HBM."""
        meta = self._blocks[block_id]
        if not meta.offloaded or meta.host_k is None or meta.host_v is None:
            return
        start = block_id * self.block_size
        end = start + self.block_size
        for l_idx in range(self.num_layers):
            self.k_pools[l_idx][:, :, start:end, :].copy_(meta.host_k[l_idx])
            self.v_pools[l_idx][:, :, start:end, :].copy_(meta.host_v[l_idx])
            if self.k_scales and meta.host_k_sc is not None and meta.host_v_sc is not None:
                self.k_scales[l_idx][..., start:end].copy_(meta.host_k_sc[l_idx])
                self.v_scales[l_idx][..., start:end].copy_(meta.host_v_sc[l_idx])
        meta.offloaded = False
        self.restores += 1

    def check_invariants(self) -> dict[str, int]:
        """Assert strict state conservation and refcount consistency across all blocks."""
        with self._lock:
            counts = {s.value: 0 for s in BlockState}
            for bid, meta in self._blocks.items():
                counts[meta.state.value] += 1
                if meta.state == BlockState.FREE:
                    assert meta.ref_count == 0 and not meta.owners and bid in self._free_queue
                elif meta.state == BlockState.OWNED:
                    assert meta.ref_count == 1 and len(meta.owners) == 1 and meta.prefix_key is None
                elif meta.state == BlockState.SHARED:
                    assert meta.ref_count >= 1 and len(meta.owners) == meta.ref_count
                elif meta.state == BlockState.RECLAIMABLE:
                    assert meta.ref_count == 0 and not meta.owners and bid in self._reclaimable_lru
                elif meta.state == BlockState.RETIRING:
                    assert meta.ref_count == 0 and not meta.owners and bid in self._retiring_set
            total = sum(counts.values())
            assert (
                total == self.total_blocks
            ), f"Block conservation violated: {total} != {self.total_blocks}"
            return counts

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self.poll_retired()
            counts = self.check_invariants()
            return {
                "total_blocks": self.total_blocks,
                "block_size": self.block_size,
                "gpu_budget_bytes": self.gpu_budget_bytes,
                "allocated_pool_bytes": self.allocated_pool_bytes,
                "active_requests": len(self._req_blocks),
                **counts,
                "evictions": self.evictions,
                "evictions_by_reason": dict(self.evictions_by_reason),
                "offloads": self.offloads,
                "restores": self.restores,
                "capacity_rejections": self.capacity_rejections,
                "window_reclamations": self.window_reclamations,
                "kv_copy_count": self.kv_copy_count,
                "cow_events": self.cow_events,
                "cow_block_copies": self.cow_block_copies,
                "blocks_shared": self.blocks_shared,
                "shared_page_mutation_bytes": self.shared_page_mutation_bytes,
            }
