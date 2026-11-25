"""Native paged KV-cache manager with head-major physical blocks & device-position in-place write."""

from __future__ import annotations

import torch

from cutile_forge.cuda_tile_init import ct
from cutile_forge.runtime.memory import PinnedHostPool
from cutile_forge.runtime.native_stream import NativeStreamManager


@ct.kernel(occupancy=4)
def cutile_kv_cache_write_hm_kernel(
    k_src,  # (B * H_kv, S_new, D)
    v_src,  # (B * H_kv, S_new, D)
    k_pool,  # (B * H_kv, S_total, D)
    v_pool,  # (B * H_kv, S_total, D)
    slots_ptr,  # (S_new,) int32
    d_head: ct.Constant[int],
) -> None:
    """Write `(B * H_kv, S_new, D)` K/V slices directly into head-major physical HBM blocks."""
    tok_id = ct.bid(0)
    bh_id = ct.bid(1)

    slot_val = ct.load(slots_ptr, index=(tok_id,), shape=(1,), padding_mode=ct.PaddingMode.ZERO)
    slot_3d = ct.reshape(ct.astype(slot_val, ct.int32), (1, 1, 1))
    bh_3d = ct.reshape(ct.full((1,), bh_id, dtype=ct.int32), (1, 1, 1))
    d_3d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, d_head))

    k_t = ct.load(
        k_src,
        index=(bh_id, tok_id, 0),
        shape=(1, 1, d_head),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )
    v_t = ct.load(
        v_src,
        index=(bh_id, tok_id, 0),
        shape=(1, 1, d_head),
        padding_mode=ct.PaddingMode.ZERO,
        latency=3,
    )

    ct.scatter(k_pool, (bh_3d, slot_3d, d_3d), ct.astype(k_t, k_pool.dtype))
    ct.scatter(v_pool, (bh_3d, slot_3d, d_3d), ct.astype(v_t, v_pool.dtype))


@ct.kernel(occupancy=4)
def cutile_kv_cache_write_fp8_hm_kernel(
    k_src,  # (B, S_new, H_kv, D) fp16/bf16
    v_src,  # (B, S_new, H_kv, D) fp16/bf16
    k_pool,  # (pool_rows, H_kv, S_total, D) fp8_e4m3fn
    v_pool,  # (pool_rows, H_kv, S_total, D) fp8_e4m3fn
    k_scales_ptr,  # (pool_rows, S_total) fp32
    v_scales_ptr,  # (pool_rows, S_total) fp32
    slots_ptr,  # (B, S_new) int32
    h_kv: ct.Constant[int],
    d_head: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
) -> None:
    """Quantize `(B, S_new, H_kv, D)` to per-token FP8 E4M3 + FP32 scale in HBM (zero sync)."""
    tok_id = ct.bid(0)
    b_idx = ct.bid(1)
    pool_b = 0 if is_shared_pool == 1 else b_idx

    slot_val = ct.astype(
        ct.load(slots_ptr, index=(b_idx, tok_id), shape=(1, 1), padding_mode=ct.PaddingMode.ZERO),
        ct.int32,
    )
    b_4d = ct.reshape(ct.full((1,), pool_b, dtype=ct.int32), (1, 1, 1, 1))
    s_4d = ct.reshape(slot_val, (1, 1, 1, 1))
    h_4d = ct.reshape(ct.arange(h_kv, dtype=ct.int32), (1, h_kv, 1, 1))
    d_4d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, 1, d_head))

    k_t = ct.astype(
        ct.reshape(
            ct.load(
                k_src,
                index=(b_idx, tok_id, 0, 0),
                shape=(1, 1, h_kv, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (1, h_kv, 1, d_head),
        ),
        ct.float32,
    )
    v_t = ct.astype(
        ct.reshape(
            ct.load(
                v_src,
                index=(b_idx, tok_id, 0, 0),
                shape=(1, 1, h_kv, d_head),
                padding_mode=ct.PaddingMode.ZERO,
                latency=3,
            ),
            (1, h_kv, 1, d_head),
        ),
        ct.float32,
    )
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

    ct.scatter(k_pool, (b_4d, h_4d, s_4d, d_4d), kq)
    ct.scatter(v_pool, (b_4d, h_4d, s_4d, d_4d), vq)
    sc_b = ct.reshape(ct.full((1,), pool_b, dtype=ct.int32), (1, 1))
    sc_s = ct.reshape(slot_val, (1, 1))
    ct.scatter(k_scales_ptr, (sc_b, sc_s), ct.reshape(k_sc, (1, 1)))
    ct.scatter(v_scales_ptr, (sc_b, sc_s), ct.reshape(v_sc, (1, 1)))


@ct.kernel(occupancy=4)
def cutile_kv_cache_gather_hm_kernel(
    k_pool,  # (pool_rows * H_kv, S_total, D)
    v_pool,  # (pool_rows * H_kv, S_total, D)
    k_scales_ptr,  # (pool_rows, S_total) float32 or dummy (1, 1)
    v_scales_ptr,  # (pool_rows, S_total) float32 or dummy (1, 1)
    block_table_ptr,  # (B, max_blocks) int32
    k_out,  # (B * H_kv, seq_len, D)
    v_out,  # (B * H_kv, seq_len, D)
    seq_len: int,
    h_kv: ct.Constant[int],
    block_size: ct.Constant[int],
    tile_s: ct.Constant[int],
    d_head: ct.Constant[int],
    has_kv_scales: ct.Constant[int],
    is_shared_pool: ct.Constant[int],
) -> None:
    """Gather paged K/V blocks into contiguous `(B * H_kv, seq_len, D)` buffers when needed."""
    ts_id = ct.bid(0)
    bh_id = ct.bid(1)
    b_idx = bh_id // h_kv
    kv_h = bh_id % h_kv
    pool_bh = kv_h if is_shared_pool == 1 else bh_id
    sc_row_idx = 0 if is_shared_pool == 1 else b_idx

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
    d_3d = ct.reshape(ct.arange(d_head, dtype=ct.int32), (1, 1, d_head))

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
                    k_sc = max(float(k_sl.abs().max().item()) / 448.0, 1e-6)
                    v_sc = max(float(v_sl.abs().max().item()) / 448.0, 1e-6)
                    k_scales[pb, sl] = k_sc
                    v_scales[pb, sl] = v_sc
                    k_flat[pb, :, sl, :].copy_(
                        (k_sl.float() / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    )
                    v_flat[pb, :, sl, :].copy_(
                        (v_sl.float() / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    )
                else:
                    k_flat[pb, :, sl, :].copy_(k_sl.to(k_pool.dtype))
                    v_flat[pb, :, sl, :].copy_(v_sl.to(v_pool.dtype))
        return

    if k_scales is not None and v_scales is not None and k_pool.dtype == torch.float8_e4m3fn:
        k_src_4d = k_new.transpose(1, 2).contiguous()  # (B, S_new, H_kv, D)
        v_src_4d = v_new.transpose(1, 2).contiguous()
        ct.launch(
            torch.cuda.current_stream(),
            (s_new, bsz, 1),
            cutile_kv_cache_write_fp8_hm_kernel,
            (
                k_src_4d,
                v_src_4d,
                k_pool,
                v_pool,
                k_scales,
                v_scales,
                slots_2d,
                h_kv,
                d_head,
                1 if shared_pool else 0,
            ),
        )
        return

    k_src = k_new.contiguous().view(bsz * h_kv, s_new, d_head)
    v_src = v_new.contiguous().view(bsz * h_kv, s_new, d_head)
    k_flat = k_pool[:bsz].view(bsz * h_kv, total_slots, d_head)
    v_flat = v_pool[:bsz].view(bsz * h_kv, total_slots, d_head)
    ct.launch(
        torch.cuda.current_stream(),
        (s_new, bsz * h_kv, 1),
        cutile_kv_cache_write_hm_kernel,
        (k_src, v_src, k_flat, v_flat, slots_2d[0].contiguous(), d_head),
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

        if kv_dtype == "fp8_e4m3fn" and hasattr(torch, "float8_e4m3fn"):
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
                1 if has_scales else 0,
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
