"""Native 100% CuTile FP16 decoder runtime with full-step CUDA Graph capture & NativePagedKVCache."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from cutile_forge.cuda_tile_init import ct
from cutile_forge.kernels.activations import cutile_scale
from cutile_forge.kernels.attention_gqa import (
    fused_attention_gqa,
    fused_attention_gqa_decode_pos,
    fused_attention_gqa_paged_prefill,
)
from cutile_forge.kernels.embedding_lmhead import (
    cutile_embedding_lookup,
    cutile_lm_head_fused,
    cutile_record_and_advance_step,
)
from cutile_forge.kernels.gemm_dequant import cutile_gemm_fp16
from cutile_forge.kernels.gemm_dequant_silu import fused_geglu_fp16, fused_swiglu_fp16
from cutile_forge.kernels.layernorm_residual import fused_rmsnorm_residual
from cutile_forge.kernels.rmsnorm import cutile_rmsnorm
from cutile_forge.kernels.rope import apply_rope, apply_rope_qk_kv_write_pos
from cutile_forge.runtime.native_engine import (
    DEFAULT_CONTEXT_BUCKETS,
    GraphStrategy,
    _next_pow2,
    extend_context_buckets,
)
from cutile_forge.runtime.native_kv_cache import NativePagedKVCache, cutile_kv_cache_write
from cutile_forge.runtime.native_stream import NativeStreamManager

if TYPE_CHECKING:
    from cutile_forge.models.model_graph import UnifiedModelGraph


@dataclass
class _PackedFP16Layer:
    """Contiguous FP16 layer weights with fused QKV weight & bias concatenation."""

    in_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    b_qkv: torch.Tensor | None
    w_o: torch.Tensor
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor


@dataclass
class _DecodeFP16Workspace:
    """Static preallocated buffers for zero-allocation CUDA Graph capture at fixed `batch_size`."""

    batch_size: int
    token_id: torch.Tensor
    pos_buf: torch.Tensor
    step_buf: torch.Tensor
    history_buf: torch.Tensor
    hidden: torch.Tensor
    norm: torch.Tensor
    qkv: torch.Tensor
    q_rot: torch.Tensor
    attn_out: torch.Tensor
    o_out: torch.Tensor
    res_mid: torch.Tensor
    swiglu_out: torch.Tensor
    splitk_part: torch.Tensor
    splitk_part2: torch.Tensor
    lm_scratch: dict[str, torch.Tensor]
    graphs_by_bucket: dict[int, torch.cuda.CUDAGraph]
    block_table_buf: torch.Tensor | None = None


@dataclass
class _PrefillChunkWorkspace:
    """Static preallocated buffers + CUDA Graphs for fixed `(bsz=1, chunk_len)` prefill chunks."""

    chunk_len: int
    bt_cols: int
    max_kv_tiles: int
    input_ids_buf: torch.Tensor
    pos_offset_buf: torch.Tensor
    pos_meta_buf: torch.Tensor
    block_table_buf: torch.Tensor
    write_slots_buf: torch.Tensor
    next_tok_buf: torch.Tensor
    lm_scratch: dict[str, torch.Tensor]
    host_pos: torch.Tensor
    host_meta: torch.Tensor
    host_bt: torch.Tensor
    host_wr: torch.Tensor
    graph_no_emit: torch.cuda.CUDAGraph
    graph_emit: torch.cuda.CUDAGraph


def _det_prefill_tile_shape(m: int, n: int, k: int) -> tuple[int, int, int] | None:
    """Force split_k=1, tk=64 for short suffix/read-only prefills when dims align cleanly."""
    if m <= 64 and k >= 64 and k % 64 == 0 and n >= 64 and n % 64 == 0:
        return (16, 64, 64) if m <= 16 else (64, 64, 64)
    return None


class NativeFP16DecoderRuntime:
    """End-to-end native CuTile FP16 decoder runtime (Qwen2.5 / Llama / Mistral FP16)."""

    def __init__(
        self,
        graph: UnifiedModelGraph,
        weights: dict[str, Any],
        max_seq_len: int | None = None,
        block_size: int = 16,
        kv_dtype: str = "fp16",
        use_cuda_graph: bool = True,
        graph_strategy: GraphStrategy = "bucketed",
        context_buckets: tuple[int, ...] = DEFAULT_CONTEXT_BUCKETS,
        max_batch_size: int = 1,
        enable_prefix_cache: bool = False,
        model_revision: str = "default",
        adapter_id: str = "",
        block_pool: Any | None = None,
    ) -> None:
        from types import SimpleNamespace

        from cutile_forge.models.model_graph import (
            DenseTransformerBlock,
            compute_scaled_rope_freqs,
        )

        if not graph.blocks or not all(isinstance(b, DenseTransformerBlock) for b in graph.blocks):
            raise TypeError("NativeFP16DecoderRuntime supports DenseTransformerBlock graphs only")
        b0 = graph.blocks[0]
        assert isinstance(b0, DenseTransformerBlock)
        if b0.norm_type not in ("rmsnorm", "gemma_rmsnorm") or b0.activation not in (
            "silu",
            "gelu",
            "gelu_pytorch_tanh",
        ):
            raise ValueError(f"Unsupported norm/activation: {b0.norm_type}/{b0.activation}")
        if b0.parallel_residual or b0.mlp_type != "gated" or b0.rotary_dim is not None:
            raise ValueError(
                "NativeFP16DecoderRuntime does not support parallel_residual, standard MLP, or partial RoPE"
            )
        self.norm_unit_offset: bool = b0.norm_type == "gemma_rmsnorm"
        self.activation: str = b0.activation
        self.embed_scale: float = float(getattr(graph.input_stage, "embed_scale", 1.0))

        hf_cfg = graph.metadata.get("hf_config") or {}
        if "max_position_embeddings" in hf_cfg and hf_cfg["max_position_embeddings"] is not None:
            model_max_pos = int(hf_cfg["max_position_embeddings"])
        else:
            model_max_pos = max(131072, int(max_seq_len or 2048))
        self.max_position_embeddings: int = model_max_pos
        if max_seq_len is None:
            resolved_max_seq = min(2048, model_max_pos)
        else:
            resolved_max_seq = int(max_seq_len)
            if resolved_max_seq > model_max_pos:
                raise ValueError(
                    f"max_seq_len={resolved_max_seq} exceeds model "
                    f"max_position_embeddings={model_max_pos}"
                )

        self.graph = graph
        self.num_layers = len(graph.blocks)
        self.num_attention_heads = b0.num_attention_heads
        self.num_key_value_heads = b0.num_key_value_heads
        self.head_dim = b0.head_dim
        self.hidden_size = self.num_attention_heads * self.head_dim
        self.rms_norm_eps = b0.rms_norm_eps
        self.sliding_window = int(b0.sliding_window or 0)
        self.max_seq_len = resolved_max_seq
        self.block_size = block_size
        self.max_batch_size = max(1, max_batch_size)
        self.graph_strategy: GraphStrategy = graph_strategy
        self.graph_fallback_count: int = 0

        self._embed_w = weights["embed_tokens"].contiguous()
        self.device = self._embed_w.device
        if abs(self.embed_scale - 1.0) > 1e-6:
            sc_f = float(torch.tensor(self.embed_scale, dtype=self._embed_w.dtype).item())
            self._embed_w = cutile_scale(self._embed_w, sc_f)
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.use_cuda_graph = use_cuda_graph and self.use_cuda

        self.context_buckets: tuple[int, ...] = extend_context_buckets(
            context_buckets, self.max_seq_len
        )

        self._norm_w = weights["norm_w"].contiguous()
        self._lm_head_rows = weights["lm_head"].t().contiguous()
        self.vocab_size = int(self._lm_head_rows.shape[0])
        self.config = SimpleNamespace(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps,
            sliding_window=self.sliding_window,
            max_position_embeddings=self.max_position_embeddings,
        )

        self._packed_layers: list[_PackedFP16Layer] = []
        for blk, bw in zip(graph.blocks, weights["blocks"], strict=True):
            assert isinstance(blk, DenseTransformerBlock)
            w_qkv = torch.cat([bw["wq"], bw["wk"], bw["wv"]], dim=1).contiguous()
            b_qkv = (
                torch.cat([bw["bq"], bw["bk"], bw["bv"]], dim=0).contiguous()
                if blk.qkv_bias
                else None
            )
            self._packed_layers.append(
                _PackedFP16Layer(
                    in_norm_w=bw["in_norm_w"].contiguous(),
                    post_norm_w=bw["post_norm_w"].contiguous(),
                    w_qkv=w_qkv,
                    b_qkv=b_qkv,
                    w_o=bw["wo"].contiguous(),
                    w_gate=bw["w_gate"].contiguous(),
                    w_up=bw["w_up"].contiguous(),
                    w_down=bw["w_down"].contiguous(),
                )
            )
        self.intermediate_size = int(self._packed_layers[0].w_gate.shape[1])

        self._cos, self._sin = compute_scaled_rope_freqs(
            self.max_seq_len,
            self.head_dim,
            theta=b0.rope_theta,
            rope_scaling=b0.rope_scaling,
            device=self.device,
            dtype=torch.float16,
        )
        self._cos = self._cos.contiguous()
        self._sin = self._sin.contiguous()
        self._prefill_chunk_workspaces: dict[int, _PrefillChunkWorkspace] = {}

        self.stream_manager = NativeStreamManager(self.device)
        self.block_pool: Any | None = block_pool
        self._slot_block_tables: dict[int, list[int]] = {}
        self._block_tables_dirty: bool = True
        self._max_pool_blocks: int = (self.max_seq_len + self.block_size - 1) // self.block_size
        self.kv_cache = NativePagedKVCache(
            num_layers=self.num_layers,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            block_size=block_size,
            max_seq_len=(self.block_size if block_pool is not None else self.max_seq_len),
            max_batch_size=(1 if block_pool is not None else self.max_batch_size),
            kv_dtype=kv_dtype,
            device=self.device,
            stream_manager=self.stream_manager,
        )
        self._workspaces: dict[int, _DecodeFP16Workspace] = {}
        self._last_slot_bucket: int = -1
        self._last_active_slots: tuple[int, ...] = ()
        self.enable_prefix_cache: bool = enable_prefix_cache
        self.model_revision: str = model_revision
        self.adapter_id: str = adapter_id
        from cutile_forge.engine.radix_cache import RadixPrefixCache

        self.radix_cache = RadixPrefixCache(max_entries=64)
        self._rope_config_hash: str = hashlib.sha256(
            json.dumps(
                {
                    "rope_theta": b0.rope_theta,
                    "rope_scaling": b0.rope_scaling,
                    "head_dim": self.head_dim,
                    "sliding_window": self.sliding_window,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        self.last_prefix_matched_tokens: int = 0

    def attach_block_pool(self, pool: Any) -> None:
        """Bind a shared `DynamicBlockPool` for zero-copy serving and rebuild workspaces."""
        self.block_pool = pool
        self._workspaces.clear()
        self._prefill_chunk_workspaces.clear()
        self._slot_block_tables.clear()
        self._last_slot_bucket = -1
        self._last_active_slots = ()
        self._block_tables_dirty = True

    def set_slot_block_table(self, slot_idx: int, block_ids: list[int | None]) -> None:
        """Record current physical block IDs for serving slot `slot_idx`."""
        scratch = int(getattr(self.block_pool, "scratch_block_id", 0)) if self.block_pool else 0
        self._slot_block_tables[int(slot_idx)] = [
            int(scratch if b is None else b) for b in block_ids
        ]
        self._block_tables_dirty = True

    def reset(self) -> None:
        self.kv_cache.reset()
        self._last_slot_bucket = -1
        self._last_active_slots = ()
        self._block_tables_dirty = True

    @torch.inference_mode()
    def clear_slot(self, slot_idx: int) -> None:
        """Clear cached slot tracking and mark slot block table dirty for refill."""
        self._slot_block_tables.pop(int(slot_idx), None)
        if slot_idx in self._last_active_slots:
            self._last_slot_bucket = -1
            self._last_active_slots = ()
        self._block_tables_dirty = True

    def bucket_len_for_pos(self, pos: int) -> int:
        """Return the context bucket length selected for position `pos`."""
        return self._select_bucket(pos)

    @staticmethod
    def _batch_bucket_for(needed_slots: int) -> int:
        for b in (1, 2, 4, 8, 16, 32, 64):
            if needed_slots <= b:
                return b
        return _next_pow2(needed_slots)

    def invalidate_prefix_cache(
        self,
        model_revision: str | None = None,
        adapter_id: str | None = None,
        tenant_id: str | None = None,
    ) -> int:
        """Invalidate isolated prefix cache entries on model/adapter/tenant change."""
        return self.radix_cache.invalidate_model(
            model_revision=model_revision,
            adapter_id=adapter_id,
            tenant_id=tenant_id,
        )

    def _select_bucket(self, pos: int) -> int:
        if self.graph_strategy == "device_masked":
            return self.max_seq_len
        needed = pos + 1
        for b in self.context_buckets:
            if needed <= b:
                return b
        return self.max_seq_len

    def _get_or_create_workspace(self, batch_size: int) -> _DecodeFP16Workspace:
        if batch_size in self._workspaces:
            return self._workspaces[batch_size]
        self.kv_cache.ensure_batch_capacity(batch_size)
        qkv_dim = (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim
        num_vt = ct.cdiv(self.vocab_size, 256)

        token_id = torch.zeros((batch_size, 1), device=self.device, dtype=torch.int32)
        pos_buf = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        step_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        history_buf = torch.zeros(
            (self.max_seq_len, _next_pow2(batch_size)), device=self.device, dtype=torch.int32
        )
        hidden = torch.zeros(
            (batch_size, self.hidden_size), device=self.device, dtype=torch.float16
        )
        norm = torch.zeros((batch_size, self.hidden_size), device=self.device, dtype=torch.float16)
        qkv = torch.zeros((batch_size, qkv_dim), device=self.device, dtype=torch.float16)
        q_rot = torch.zeros(
            (batch_size, self.num_attention_heads, 1, self.head_dim),
            device=self.device,
            dtype=torch.float16,
        )
        attn_out = torch.zeros(
            (batch_size, self.num_attention_heads, 1, self.head_dim),
            device=self.device,
            dtype=torch.float16,
        )
        o_out = torch.zeros((batch_size, self.hidden_size), device=self.device, dtype=torch.float16)
        res_mid = torch.zeros(
            (batch_size, self.hidden_size), device=self.device, dtype=torch.float16
        )
        swiglu_out = torch.zeros(
            (batch_size, self.intermediate_size), device=self.device, dtype=torch.float16
        )
        max_sk_n = max(self.hidden_size, self.intermediate_size, qkv_dim)
        splitk_part = torch.empty(
            (4 * batch_size * max_sk_n,), device=self.device, dtype=torch.float32
        )
        splitk_part2 = torch.empty(
            (4 * batch_size * self.intermediate_size,), device=self.device, dtype=torch.float32
        )
        lm_scratch = {
            "norm_out": torch.zeros(
                (batch_size, self.hidden_size), device=self.device, dtype=torch.float16
            ),
            "part_val": torch.zeros((batch_size, num_vt), device=self.device, dtype=torch.float32),
            "part_idx": torch.zeros((batch_size, num_vt), device=self.device, dtype=torch.int32),
            "out_val": torch.zeros((batch_size, 1), device=self.device, dtype=torch.float32),
            "out_idx": token_id,
        }
        bt_buf = (
            torch.full(
                (batch_size, self._max_pool_blocks),
                int(self.block_pool.scratch_block_id),
                device=self.device,
                dtype=torch.int32,
            )
            if self.block_pool is not None
            else None
        )
        ws = _DecodeFP16Workspace(
            batch_size=batch_size,
            token_id=token_id,
            pos_buf=pos_buf,
            step_buf=step_buf,
            history_buf=history_buf,
            hidden=hidden,
            norm=norm,
            qkv=qkv,
            q_rot=q_rot,
            attn_out=attn_out,
            o_out=o_out,
            res_mid=res_mid,
            swiglu_out=swiglu_out,
            splitk_part=splitk_part,
            splitk_part2=splitk_part2,
            lm_scratch=lm_scratch,
            graphs_by_bucket={},
            block_table_buf=bt_buf,
        )
        self._workspaces[batch_size] = ws
        return ws

    def _execute_decode_step_in_workspace(self, ws: _DecodeFP16Workspace, bucket_len: int) -> None:
        """Execute 1 complete FP16 decode step inside `ws` using only static addresses."""
        bsz = ws.batch_size
        dyn_loop = self.graph_strategy == "bucketed"
        pool = self.block_pool
        use_shared = pool is not None and ws.block_table_buf is not None

        cutile_embedding_lookup(ws.token_id.view(bsz), self._embed_w, out=ws.hidden)

        for idx, pl in enumerate(self._packed_layers):
            cutile_rmsnorm(
                ws.hidden,
                pl.in_norm_w,
                eps=self.rms_norm_eps,
                out=ws.norm,
                unit_offset=self.norm_unit_offset,
            )
            cutile_gemm_fp16(ws.norm, pl.w_qkv, out=ws.qkv, part_buf=ws.splitk_part, bias=pl.b_qkv)
            if use_shared:
                assert pool is not None and ws.block_table_buf is not None
                k_pool_i = pool.k_pools[idx]
                v_pool_i = pool.v_pools[idx]
                k_sc_i = pool.k_scales[idx] if pool.k_scales else None
                v_sc_i = pool.v_scales[idx] if pool.v_scales else None
                bt_i = ws.block_table_buf
            else:
                k_pool_i = self.kv_cache.k_pools[idx][:bsz]
                v_pool_i = self.kv_cache.v_pools[idx][:bsz]
                k_sc_i = self.kv_cache.k_scales[idx][:bsz] if self.kv_cache.k_scales else None
                v_sc_i = self.kv_cache.v_scales[idx][:bsz] if self.kv_cache.v_scales else None
                bt_i = self.kv_cache.block_tables[idx][:bsz]

            apply_rope_qk_kv_write_pos(
                ws.qkv,
                self._cos,
                self._sin,
                ws.pos_buf,
                bt_i,
                ws.q_rot,
                k_pool_i,
                v_pool_i,
                n_q_heads=self.num_attention_heads,
                n_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                block_size=self.block_size,
                shared_pool=use_shared,
                k_scales=k_sc_i,
                v_scales=v_sc_i,
            )
            fused_attention_gqa_decode_pos(
                ws.q_rot,
                k_pool_i,
                v_pool_i,
                ws.pos_buf,
                max_kv_len=bucket_len,
                out=ws.attn_out,
                dynamic_loop=dyn_loop,
                sliding_window=self.sliding_window,
                k_scales=k_sc_i,
                v_scales=v_sc_i,
                block_table=(
                    bt_i if (use_shared or not self.kv_cache._is_linear_mapping) else None
                ),
                block_size=self.block_size,
                shared_pool=use_shared,
            )
            cutile_gemm_fp16(
                ws.attn_out.view(bsz, self.hidden_size),
                pl.w_o,
                out=ws.o_out,
                part_buf=ws.splitk_part,
            )
            fused_rmsnorm_residual(
                ws.o_out,
                ws.hidden,
                pl.post_norm_w,
                eps=self.rms_norm_eps,
                out_norm=ws.norm,
                out_res=ws.res_mid,
                unit_offset=self.norm_unit_offset,
            )
            if self.activation == "silu":
                fused_swiglu_fp16(
                    ws.norm,
                    pl.w_gate,
                    pl.w_up,
                    out=ws.swiglu_out,
                    part_g_buf=ws.splitk_part,
                    part_u_buf=ws.splitk_part2,
                )
            else:
                fused_geglu_fp16(ws.norm, pl.w_gate, pl.w_up, out=ws.swiglu_out)
            cutile_gemm_fp16(
                ws.swiglu_out,
                pl.w_down,
                out=ws.hidden,
                part_buf=ws.splitk_part,
                residual=ws.res_mid,
            )

        cutile_lm_head_fused(
            ws.hidden,
            self._norm_w,
            self._lm_head_rows,
            eps=self.rms_norm_eps,
            top_k=1,
            scratch=ws.lm_scratch,
            unit_offset=self.norm_unit_offset,
        )
        cutile_record_and_advance_step(
            ws.token_id,
            ws.pos_buf,
            ws.step_buf,
            ws.history_buf,
            bsz=bsz,
        )

    def _capture_full_step_graph(
        self, ws: _DecodeFP16Workspace, bucket_len: int
    ) -> torch.cuda.CUDAGraph:
        if bucket_len in ws.graphs_by_bucket:
            return ws.graphs_by_bucket[bucket_len]

        saved_tok = ws.token_id.clone()
        saved_pos = ws.pos_buf.clone()
        saved_step = ws.step_buf.clone()
        if self.block_pool is not None and ws.block_table_buf is not None:
            saved_bt = ws.block_table_buf.clone()
            ws.block_table_buf.fill_(int(self.block_pool.scratch_block_id))
            ws.pos_buf.fill_(0)
            ws.step_buf.fill_(0)
            self._execute_decode_step_in_workspace(ws, bucket_len)
            torch.cuda.synchronize()

            ws.pos_buf.fill_(0)
            ws.step_buf.fill_(0)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._execute_decode_step_in_workspace(ws, bucket_len)
            torch.cuda.synchronize()

            ws.block_table_buf.copy_(saved_bt)
            ws.token_id.copy_(saved_tok)
            ws.pos_buf.copy_(saved_pos)
            ws.step_buf.copy_(saved_step)
            ws.graphs_by_bucket[bucket_len] = g
            return g

        scratch_slot = min(bucket_len - 1, self.max_seq_len - 1)
        saved_k = [kp[: ws.batch_size, :, scratch_slot, :].clone() for kp in self.kv_cache.k_pools]
        saved_v = [vp[: ws.batch_size, :, scratch_slot, :].clone() for vp in self.kv_cache.v_pools]
        saved_ks = (
            [ks[: ws.batch_size, scratch_slot].clone() for ks in self.kv_cache.k_scales]
            if self.kv_cache.k_scales
            else []
        )
        saved_vs = (
            [vs[: ws.batch_size, scratch_slot].clone() for vs in self.kv_cache.v_scales]
            if self.kv_cache.v_scales
            else []
        )

        ws.pos_buf.fill_(scratch_slot)
        ws.step_buf.fill_(0)
        self._execute_decode_step_in_workspace(ws, bucket_len)
        torch.cuda.synchronize()

        ws.pos_buf.fill_(scratch_slot)
        ws.step_buf.fill_(0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._execute_decode_step_in_workspace(ws, bucket_len)
        torch.cuda.synchronize()

        for idx in range(self.num_layers):
            self.kv_cache.k_pools[idx][: ws.batch_size, :, scratch_slot, :].copy_(saved_k[idx])
            self.kv_cache.v_pools[idx][: ws.batch_size, :, scratch_slot, :].copy_(saved_v[idx])
            if saved_ks:
                self.kv_cache.k_scales[idx][: ws.batch_size, scratch_slot].copy_(saved_ks[idx])
                self.kv_cache.v_scales[idx][: ws.batch_size, scratch_slot].copy_(saved_vs[idx])
        ws.token_id.copy_(saved_tok)
        ws.pos_buf.copy_(saved_pos)
        ws.step_buf.copy_(saved_step)

        ws.graphs_by_bucket[bucket_len] = g
        return g

    def _forward_prefill_layer(
        self,
        idx: int,
        x_2d: torch.Tensor,
        pos_offset: int,
        seq_len: int,
        batch_size: int,
        slot_indices: list[int] | None = None,
        slot_tensor: torch.Tensor | None = None,
        *,
        read_only_kv: bool = False,
        slot_block_tables: torch.Tensor | None = None,
        write_slots_2d: torch.Tensor | None = None,
        pos_offset_buf: torch.Tensor | None = None,
        pos_meta_buf: torch.Tensor | None = None,
        max_kv_tiles: int | None = None,
    ) -> torch.Tensor:
        pl = self._packed_layers[idx]
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        use_pool = self.block_pool is not None and slot_block_tables is not None
        m_tok = int(x_2d.shape[0])

        x_n = cutile_rmsnorm(
            x_2d, pl.in_norm_w, eps=self.rms_norm_eps, unit_offset=self.norm_unit_offset
        )
        qkv_ts = (
            _det_prefill_tile_shape(m_tok, int(pl.w_qkv.shape[1]), int(pl.w_qkv.shape[0]))
            if use_pool
            else None
        )
        qkv = cutile_gemm_fp16(x_n, pl.w_qkv, bias=pl.b_qkv, tile_shape=qkv_ts)
        q = (
            qkv[:, :q_dim]
            .reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            qkv[:, q_dim : q_dim + kv_dim]
            .reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            qkv[:, q_dim + kv_dim :]
            .reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = apply_rope(
            q, self._cos, self._sin, position_offset=pos_offset, pos_offset_buf=pos_offset_buf
        )
        k = apply_rope(
            k, self._cos, self._sin, position_offset=pos_offset, pos_offset_buf=pos_offset_buf
        )
        if use_pool:
            pool = self.block_pool
            assert pool is not None and slot_block_tables is not None
            end_p = pos_offset + seq_len
            if pos_meta_buf is None:
                self._validate_context_end(end_p)
            k_sc_ptr = pool.k_scales[idx] if pool.k_scales else None
            v_sc_ptr = pool.v_scales[idx] if pool.v_scales else None
            if not read_only_kv:
                assert write_slots_2d is not None
                cutile_kv_cache_write(
                    k,
                    v,
                    pool.k_pools[idx],
                    pool.v_pools[idx],
                    write_slots_2d,
                    k_scales=k_sc_ptr,
                    v_scales=v_sc_ptr,
                    shared_pool=True,
                )
            attn_out = fused_attention_gqa_paged_prefill(
                q,
                pool.k_pools[idx],
                pool.v_pools[idx],
                slot_block_tables,
                kv_offset=pos_offset,
                s_kv=end_p,
                k_scales=k_sc_ptr,
                v_scales=v_sc_ptr,
                block_size=self.block_size,
                causal=True,
                sliding_window=self.sliding_window,
                pos_meta_buf=pos_meta_buf,
                max_kv_tiles=max_kv_tiles,
            )
        elif slot_indices is not None:
            end_p = pos_offset + seq_len
            self._validate_context_end(end_p)
            slot_t = (
                slot_tensor
                if slot_tensor is not None
                else torch.tensor(slot_indices, device=self.device, dtype=torch.long)
            )
            if self.kv_cache.storage_dtype == torch.float8_e4m3fn and self.kv_cache.k_scales:
                req_k_sc64 = (k.abs().amax(dim=(1, 3)).double() / 448.0).clamp(min=1e-6)
                req_v_sc64 = (v.abs().amax(dim=(1, 3)).double() / 448.0).clamp(min=1e-6)
                inv_k = (1.0 / req_k_sc64).float().unsqueeze(1).unsqueeze(-1)
                inv_v = (1.0 / req_v_sc64).float().unsqueeze(1).unsqueeze(-1)
                self.kv_cache.k_scales[idx][slot_t, pos_offset:end_p] = req_k_sc64.float()
                self.kv_cache.v_scales[idx][slot_t, pos_offset:end_p] = req_v_sc64.float()
                self.kv_cache.k_pools[idx][slot_t, :, pos_offset:end_p, :] = (
                    (k.float() * inv_k).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
                self.kv_cache.v_pools[idx][slot_t, :, pos_offset:end_p, :] = (
                    (v.float() * inv_v).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
                if pos_offset == 0:
                    k_full, v_full = k, v
                else:
                    ks = self.kv_cache.k_scales[idx][slot_t, :end_p].unsqueeze(1).unsqueeze(-1)
                    vs = self.kv_cache.v_scales[idx][slot_t, :end_p].unsqueeze(1).unsqueeze(-1)
                    k_full = (self.kv_cache.k_pools[idx][slot_t, :, :end_p, :].float() * ks).to(
                        q.dtype
                    )
                    v_full = (self.kv_cache.v_pools[idx][slot_t, :, :end_p, :].float() * vs).to(
                        q.dtype
                    )
            else:
                self.kv_cache.k_pools[idx][slot_t, :, pos_offset:end_p, :] = k.to(
                    self.kv_cache.storage_dtype
                )
                self.kv_cache.v_pools[idx][slot_t, :, pos_offset:end_p, :] = v.to(
                    self.kv_cache.storage_dtype
                )
                if pos_offset == 0:
                    k_full, v_full = k, v
                else:
                    k_full = self.kv_cache.k_pools[idx][slot_t, :, :end_p, :].to(q.dtype)
                    v_full = self.kv_cache.v_pools[idx][slot_t, :, :end_p, :].to(q.dtype)
            attn_out = fused_attention_gqa(
                q, k_full, v_full, causal=True, sliding_window=self.sliding_window
            )
        else:
            k_full, v_full = self.kv_cache.append_and_get(idx, k, v, start_pos=pos_offset)
            if k_full.dtype != q.dtype:
                k_full = k_full.to(q.dtype)
                v_full = v_full.to(q.dtype)
            attn_out = fused_attention_gqa(
                q, k_full, v_full, causal=True, sliding_window=self.sliding_window
            )
        attn_2d = (
            attn_out.view(batch_size, self.hidden_size)
            if seq_len == 1
            else attn_out.transpose(1, 2).contiguous().view(batch_size * seq_len, self.hidden_size)
        )
        wo_ts = (
            _det_prefill_tile_shape(m_tok, int(pl.w_o.shape[1]), int(pl.w_o.shape[0]))
            if use_pool
            else None
        )
        o_proj = cutile_gemm_fp16(attn_2d, pl.w_o, tile_shape=wo_ts)
        post_norm, res_mid = fused_rmsnorm_residual(
            o_proj,
            x_2d,
            pl.post_norm_w,
            eps=self.rms_norm_eps,
            unit_offset=self.norm_unit_offset,
        )
        if self.activation == "silu":
            sw_ts = (
                _det_prefill_tile_shape(m_tok, int(pl.w_gate.shape[1]), int(pl.w_gate.shape[0]))
                if use_pool
                else None
            )
            act_mul = fused_swiglu_fp16(post_norm, pl.w_gate, pl.w_up, tile_shape=sw_ts)
        else:
            act_mul = fused_geglu_fp16(post_norm, pl.w_gate, pl.w_up)
        wd_ts = (
            _det_prefill_tile_shape(m_tok, int(pl.w_down.shape[1]), int(pl.w_down.shape[0]))
            if use_pool
            else None
        )
        return cutile_gemm_fp16(act_mul, pl.w_down, residual=res_mid, tile_shape=wd_ts)

    def _validate_context_end(self, end_pos: int) -> None:
        limit = min(self.max_seq_len, self.max_position_embeddings)
        if end_pos > limit:
            raise ValueError(
                f"Context length {end_pos} exceeds max_position_embeddings="
                f"{self.max_position_embeddings} / max_seq_len={self.max_seq_len}"
            )

    @torch.inference_mode()
    def prefill_chunk(
        self,
        chunk_ids: torch.Tensor,
        start_pos: int,
        emit_next_token: bool = False,
    ) -> torch.Tensor | None:
        """Process one chunk `(B, S_chunk)` at `start_pos` for long-context chunked prefill."""
        if start_pos == 0:
            self.reset()
        ids = chunk_ids.to(self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, s_chunk = int(ids.shape[0]), int(ids.shape[1])
        self._validate_context_end(start_pos + s_chunk)
        self.kv_cache.ensure_batch_capacity(bsz)
        h = cutile_embedding_lookup(ids.reshape(bsz * s_chunk), self._embed_w).view(
            bsz * s_chunk, self.hidden_size
        )
        for idx in range(self.num_layers):
            h = self._forward_prefill_layer(
                idx, h, pos_offset=start_pos, seq_len=s_chunk, batch_size=bsz
            )
        if not emit_next_token:
            return None
        h_last = h.view(bsz, s_chunk, self.hidden_size)[:, -1, :].contiguous()
        _, next_tok = cutile_lm_head_fused(
            h_last,
            self._norm_w,
            self._lm_head_rows,
            eps=self.rms_norm_eps,
            top_k=1,
            unit_offset=self.norm_unit_offset,
        )
        ws = self._get_or_create_workspace(bsz)
        ws.token_id.copy_(next_tok.view(bsz, 1).to(torch.int32))
        ws.pos_buf.fill_(start_pos + s_chunk)
        ws.step_buf.fill_(0)
        return next_tok.view(bsz, 1)

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: int | None = None,
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = None,
        adapter_id: str | None = None,
        multimodal_hash: str = "",
        use_prefix_cache: bool | None = None,
    ) -> torch.Tensor:
        """Prefill `(B, S)` prompt using native CuTile kernels (chunked & prefix-cache aware)."""
        ids = input_ids.to(self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        self._validate_context_end(seq_len)
        self.last_prefix_matched_tokens = 0

        use_pc = (self.enable_prefix_cache if use_prefix_cache is None else use_prefix_cache) and (
            bsz == 1 and seq_len > self.block_size
        )
        rev = self.model_revision if model_revision is None else model_revision
        adp = self.adapter_id if adapter_id is None else adapter_id
        cache_kw: dict[str, Any] = {
            "tenant_id": tenant_id,
            "model_revision": rev,
            "adapter_id": adp,
            "kv_dtype": self.kv_cache.kv_dtype,
            "kv_layout": "paged_bh_sd",
            "rope_config_hash": self._rope_config_hash,
            "sliding_window": self.sliding_window,
            "multimodal_hash": multimodal_hash,
        }
        tok_list: list[int] = [int(t) for t in ids[0].tolist()] if use_pc else []
        matched_len = 0
        if use_pc:
            m_len, cached_kv, cached_sc, _ = self.radix_cache.match_prefix_ex(tok_list, **cache_kw)
            # Ensure block-aligned prefix leaves >= 1 uncached tail token
            m_len = min(m_len, ((seq_len - 1) // self.block_size) * self.block_size)
            if m_len > 0 and cached_kv is not None:
                self.reset()
                self.kv_cache.ensure_batch_capacity(1)
                for l_idx, (k_c, v_c) in cached_kv.items():
                    self.kv_cache.k_pools[l_idx][0:1, :, :m_len, :].copy_(
                        k_c[:, :, :m_len, :].to(
                            device=self.device, dtype=self.kv_cache.storage_dtype
                        )
                    )
                    self.kv_cache.v_pools[l_idx][0:1, :, :m_len, :].copy_(
                        v_c[:, :, :m_len, :].to(
                            device=self.device, dtype=self.kv_cache.storage_dtype
                        )
                    )
                    if (
                        cached_sc is not None
                        and l_idx in cached_sc
                        and self.kv_cache.k_scales
                        and self.kv_cache.v_scales
                    ):
                        ks_c, vs_c = cached_sc[l_idx]
                        self.kv_cache.k_scales[l_idx][0:1, :m_len].copy_(
                            ks_c[:, :m_len].to(device=self.device, dtype=torch.float32)
                        )
                        self.kv_cache.v_scales[l_idx][0:1, :m_len].copy_(
                            vs_c[:, :m_len].to(device=self.device, dtype=torch.float32)
                        )
                self.kv_cache.seq_lens = [m_len] * self.num_layers
                self.last_prefix_matched_tokens = m_len
                matched_len = m_len

        eff_chunk = (
            chunk_size if chunk_size is not None else (4096 if seq_len - matched_len > 8192 else 0)
        )
        if matched_len > 0:
            rem_start = matched_len
            if eff_chunk > 0 and (seq_len - rem_start) > eff_chunk:
                out_tok: torch.Tensor | None = None
                for start in range(rem_start, seq_len, eff_chunk):
                    end = min(seq_len, start + eff_chunk)
                    out_tok = self.prefill_chunk(
                        ids[:, start:end],
                        start_pos=start,
                        emit_next_token=(end == seq_len),
                    )
                assert out_tok is not None
            else:
                out_tok = self.prefill_chunk(
                    ids[:, rem_start:seq_len],
                    start_pos=rem_start,
                    emit_next_token=True,
                )
                assert out_tok is not None
            next_tok_out = out_tok
        elif eff_chunk > 0 and seq_len > eff_chunk:
            self.reset()
            out_tok = None
            for start in range(0, seq_len, eff_chunk):
                end = min(seq_len, start + eff_chunk)
                out_tok = self.prefill_chunk(
                    ids[:, start:end],
                    start_pos=start,
                    emit_next_token=(end == seq_len),
                )
            assert out_tok is not None
            next_tok_out = out_tok
        else:
            self.reset()
            self.kv_cache.ensure_batch_capacity(bsz)
            h = cutile_embedding_lookup(ids.reshape(bsz * seq_len), self._embed_w).view(
                bsz * seq_len, self.hidden_size
            )
            for idx in range(self.num_layers):
                h = self._forward_prefill_layer(
                    idx, h, pos_offset=0, seq_len=seq_len, batch_size=bsz
                )
            h_last = h.view(bsz, seq_len, self.hidden_size)[:, -1, :].contiguous()
            _, next_tok = cutile_lm_head_fused(
                h_last,
                self._norm_w,
                self._lm_head_rows,
                eps=self.rms_norm_eps,
                top_k=1,
                unit_offset=self.norm_unit_offset,
            )
            ws = self._get_or_create_workspace(bsz)
            ws.token_id.copy_(next_tok.view(bsz, 1).to(torch.int32))
            ws.pos_buf.fill_(seq_len)
            ws.step_buf.fill_(0)
            next_tok_out = next_tok.view(bsz, 1)

        if use_pc:
            aligned_end = (seq_len // self.block_size) * self.block_size
            if aligned_end > matched_len and aligned_end >= self.block_size:
                snap = {
                    l_idx: (
                        self.kv_cache.k_pools[l_idx][0:1, :, :aligned_end, :].clone(),
                        self.kv_cache.v_pools[l_idx][0:1, :, :aligned_end, :].clone(),
                    )
                    for l_idx in range(self.num_layers)
                }
                snap_scales = (
                    {
                        l_idx: (
                            self.kv_cache.k_scales[l_idx][0:1, :aligned_end].clone(),
                            self.kv_cache.v_scales[l_idx][0:1, :aligned_end].clone(),
                        )
                        for l_idx in range(self.num_layers)
                    }
                    if self.kv_cache.k_scales and self.kv_cache.v_scales
                    else None
                )
                self.radix_cache.insert(
                    tok_list[:aligned_end],
                    snap,
                    next_tok_out.float(),
                    kv_scales_per_layer=snap_scales,
                    **cache_kw,
                )
        return next_tok_out

    @torch.inference_mode()
    def decode_step(
        self,
        token_id: torch.Tensor | None = None,
        pos: int | None = None,
        use_graph: bool | None = None,
        sync_pos: bool = True,
    ) -> torch.Tensor:
        """Execute a single autoregressive FP16 decode step (zero ATen compute ops on CUDA)."""
        use_g = self.use_cuda_graph if use_graph is None else (use_graph and self.use_cuda)
        bsz = 1 if token_id is None else max(1, int(token_id.shape[0]) if token_id.ndim >= 2 else 1)

        cur_pos = self.kv_cache.seq_lens[0] if pos is None else pos
        self._validate_context_end(cur_pos + 1)

        if use_g and self.use_cuda:
            ws = self._get_or_create_workspace(bsz)
            bucket_len = self._select_bucket(cur_pos)
            try:
                graph = self._capture_full_step_graph(ws, bucket_len)
            except RuntimeError:
                self.use_cuda_graph = False
                self.graph_fallback_count += 1
            else:
                if token_id is not None and token_id.data_ptr() != ws.token_id.data_ptr():
                    ws.token_id.copy_(token_id.view(bsz, 1))
                if sync_pos and pos is not None:
                    ws.pos_buf.fill_(pos)
                graph.replay()
                self.kv_cache.seq_lens = [cur_pos + 1] * self.num_layers
                return ws.token_id.view(bsz, 1)

        assert token_id is not None
        cur_pos = self.kv_cache.seq_lens[0] if pos is None else pos
        h = cutile_embedding_lookup(token_id.to(self.device).view(bsz), self._embed_w).view(
            bsz, self.hidden_size
        )
        for idx in range(self.num_layers):
            h = self._forward_prefill_layer(idx, h, pos_offset=cur_pos, seq_len=1, batch_size=bsz)
        _, next_tok = cutile_lm_head_fused(
            h,
            self._norm_w,
            self._lm_head_rows,
            eps=self.rms_norm_eps,
            top_k=1,
            unit_offset=self.norm_unit_offset,
        )
        return next_tok.view(bsz, 1)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        sync_interval: int = 32,
        *,
        tenant_id: str | None = "default",
        model_revision: str | None = None,
        adapter_id: str | None = None,
        use_prefix_cache: bool | None = None,
        chunk_size: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Generate `max_new_tokens` greedily using native FP16 CUDA Graphs."""
        ids = (
            torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            if isinstance(prompt_ids, list)
            else prompt_ids.to(self.device).view(1, -1)
        )
        t0 = time.perf_counter()
        next_tok = self.prefill(
            ids,
            chunk_size=chunk_size,
            tenant_id=tenant_id,
            model_revision=model_revision,
            adapter_id=adapter_id,
            use_prefix_cache=use_prefix_cache,
        )
        if self.use_cuda:
            torch.cuda.synchronize()
        t_prefill = (time.perf_counter() - t0) * 1000.0

        generated: list[int] = [int(next_tok.item())]
        cur_pos = int(ids.shape[1])
        rem_tokens = max(0, max_new_tokens - 1)

        if rem_tokens == 0:
            return generated, {
                "prompt_tokens": int(ids.shape[1]),
                "generated_tokens": 1,
                "prefill_ms": round(t_prefill, 2),
                "decode_ms": 0.0,
                "decode_tok_s": 0.0,
                "ms_per_token": 0.0,
            }

        stride = max(1, sync_interval)
        limit = min(self.max_seq_len, self.max_position_embeddings)
        if self.use_cuda_graph and self.use_cuda:
            self._validate_context_end(cur_pos + 1)
            ws = self._get_or_create_workspace(1)
            last_bucket = self._select_bucket(cur_pos)
            _ = self._capture_full_step_graph(ws, last_bucket)
            ws.step_buf.fill_(0)
            t_dec0 = time.perf_counter()
            steps_left = rem_tokens
            while steps_left > 0:
                self._validate_context_end(cur_pos + 1)
                b_len = self._select_bucket(cur_pos)
                max_in_bucket = max(1, min(b_len, limit) - cur_pos)
                chunk = min(steps_left, stride, max_in_bucket)
                ws.step_buf.fill_(0)
                graph = self._capture_full_step_graph(ws, b_len)
                for _ in range(chunk):
                    graph.replay()
                chunk_ids = [int(t) for t in ws.history_buf[:chunk, 0].cpu().tolist()]
                cur_pos += chunk
                self.kv_cache.seq_lens = [cur_pos] * self.num_layers
                steps_left -= chunk
                for tid in chunk_ids:
                    generated.append(tid)
                    if eos_token_id is not None and tid == eos_token_id:
                        steps_left = 0
                        break
            torch.cuda.synchronize()
            t_decode = (time.perf_counter() - t_dec0) * 1000.0
        else:
            t_dec0 = time.perf_counter()
            for _ in range(rem_tokens):
                next_tok = self.decode_step(next_tok, pos=cur_pos, use_graph=False)
                cur_pos += 1
                tid = int(next_tok.item())
                generated.append(tid)
                if eos_token_id is not None and tid == eos_token_id:
                    break
            if self.use_cuda:
                torch.cuda.synchronize()
            t_decode = (time.perf_counter() - t_dec0) * 1000.0

        gen_n = max(1, len(generated) - 1)
        return generated, {
            "prompt_tokens": int(ids.shape[1]),
            "generated_tokens": len(generated),
            "prefill_ms": round(t_prefill, 2),
            "decode_ms": round(t_decode, 2),
            "decode_tok_s": round((gen_n / max(1e-6, t_decode)) * 1000.0, 2),
            "ms_per_token": round(t_decode / gen_n, 2),
            "prefix_matched_tokens": self.last_prefix_matched_tokens,
        }

    def _build_prefill_pool_tensors(
        self,
        slot_indices: list[int],
        pos_offset: int,
        seq_len: int,
        read_only_kv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self.block_pool is not None
        scratch = int(self.block_pool.scratch_block_id)
        end_p = pos_offset + seq_len
        raw_blocks = max(1, (end_p + self.block_size - 1) // self.block_size)
        n_blocks = ((raw_blocks + 3) // 4) * 4
        rows: list[list[int]] = []
        write_rows: list[list[int]] = []
        for sid in slot_indices:
            bids = self._slot_block_tables.get(sid, [])
            padded = list(bids[:n_blocks])
            if len(padded) < n_blocks:
                padded.extend([scratch] * (n_blocks - len(padded)))
            rows.append(padded)
            if not read_only_kv:
                w_r = [
                    padded[p // self.block_size] * self.block_size + (p % self.block_size)
                    for p in range(pos_offset, end_p)
                ]
                write_rows.append(w_r)
        bt_t = torch.tensor(rows, device=self.device, dtype=torch.int32)
        wr_t = (
            torch.tensor(write_rows, device=self.device, dtype=torch.int32)
            if not read_only_kv
            else None
        )
        return bt_t, wr_t

    def _sync_block_tables_to_workspace(
        self, ws: _DecodeFP16Workspace, active_slots: list[int]
    ) -> None:
        if self.block_pool is None or ws.block_table_buf is None:
            return
        scratch = int(self.block_pool.scratch_block_id)
        cols = int(ws.block_table_buf.shape[1])
        rows = [[scratch] * cols for _ in range(ws.batch_size)]
        for sid in active_slots:
            bids = self._slot_block_tables.get(sid, ())
            n_cp = min(len(bids), cols)
            rows[sid][:n_cp] = bids[:n_cp]
        ws.block_table_buf.copy_(torch.tensor(rows, dtype=torch.int32, device=self.device))

    @torch.inference_mode()
    def prepare_prefill_chunk_graphs(self, chunk_size: int = 256) -> None:
        """Capture CUDA Graphs for fixed `(bsz=1, chunk_len)` prefill chunks using device metadata."""
        cs = int(chunk_size)
        if (
            not self.use_cuda
            or not self.use_cuda_graph
            or self.block_pool is None
            or cs <= 0
            or cs > self.max_seq_len
            or cs in self._prefill_chunk_workspaces
        ):
            return
        pool = self.block_pool
        scratch = int(pool.scratch_block_id)
        bt_cols = max(4, ((self._max_pool_blocks + 3) // 4) * 4)
        max_kv_tiles = max(1, (self.max_seq_len + 63) // 64)
        input_ids_buf = torch.ones((1, cs), device=self.device, dtype=torch.long)
        pos_offset_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        pos_meta_buf = torch.tensor([0, cs], device=self.device, dtype=torch.int32)
        block_table_buf = torch.full((1, bt_cols), scratch, device=self.device, dtype=torch.int32)
        wr_init = [scratch * self.block_size + (i % self.block_size) for i in range(cs)]
        write_slots_buf = torch.tensor([wr_init], device=self.device, dtype=torch.int32)
        next_tok_buf = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        num_vt = ct.cdiv(self.vocab_size, 256)
        lm_scratch = {
            "norm_out": torch.empty((1, self.hidden_size), device=self.device, dtype=torch.float16),
            "part_val": torch.empty((1, num_vt), device=self.device, dtype=torch.float32),
            "part_idx": torch.empty((1, num_vt), device=self.device, dtype=torch.int32),
            "out_val": torch.empty((1, 1), device=self.device, dtype=torch.float32),
            "out_idx": torch.empty((1, 1), device=self.device, dtype=torch.int32),
        }

        def _body(emit_next: bool) -> None:
            h = cutile_embedding_lookup(input_ids_buf.view(cs), self._embed_w).view(
                cs, self.hidden_size
            )
            for idx in range(self.num_layers):
                h = self._forward_prefill_layer(
                    idx,
                    h,
                    pos_offset=0,
                    seq_len=cs,
                    batch_size=1,
                    slot_indices=[0],
                    read_only_kv=False,
                    slot_block_tables=block_table_buf,
                    write_slots_2d=write_slots_buf,
                    pos_offset_buf=pos_offset_buf,
                    pos_meta_buf=pos_meta_buf,
                    max_kv_tiles=max_kv_tiles,
                )
            if emit_next:
                h_last = h.view(1, cs, self.hidden_size)[:, -1, :].contiguous()
                cutile_lm_head_fused(
                    h_last,
                    self._norm_w,
                    self._lm_head_rows,
                    eps=self.rms_norm_eps,
                    top_k=1,
                    scratch=lm_scratch,
                    unit_offset=self.norm_unit_offset,
                )
                next_tok_buf.copy_(lm_scratch["out_idx"])

        # Warmup JIT outside CUDA graph capture
        _body(True)
        torch.cuda.synchronize()

        g_no_emit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_no_emit):
            _body(False)
        torch.cuda.synchronize()

        g_emit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_emit):
            _body(True)
        torch.cuda.synchronize()

        self._prefill_chunk_workspaces[cs] = _PrefillChunkWorkspace(
            chunk_len=cs,
            bt_cols=bt_cols,
            max_kv_tiles=max_kv_tiles,
            input_ids_buf=input_ids_buf,
            pos_offset_buf=pos_offset_buf,
            pos_meta_buf=pos_meta_buf,
            block_table_buf=block_table_buf,
            write_slots_buf=write_slots_buf,
            next_tok_buf=next_tok_buf,
            lm_scratch=lm_scratch,
            host_pos=torch.zeros((1,), dtype=torch.int32, pin_memory=True),
            host_meta=torch.zeros((2,), dtype=torch.int32, pin_memory=True),
            host_bt=torch.full((1, bt_cols), scratch, dtype=torch.int32, pin_memory=True),
            host_wr=torch.zeros((1, cs), dtype=torch.int32, pin_memory=True),
            graph_no_emit=g_no_emit,
            graph_emit=g_emit,
        )

    @torch.inference_mode()
    def prefill_into_slots(
        self,
        slot_indices: list[int],
        input_ids: torch.Tensor,
        pos_offset: int = 0,
        *,
        read_only_kv: bool = False,
        slot_block_tables: torch.Tensor | None = None,
        emit_next_token: bool = True,
    ) -> torch.Tensor:
        """Prefill `(B_group, S)` into specific KV cache slots starting at `pos_offset`."""
        if not slot_indices:
            cols = 1 if emit_next_token else 0
            return torch.empty((0, cols), dtype=torch.long, device=self.device)
        ids = input_ids
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        if bsz != len(slot_indices):
            raise ValueError(f"slot_indices length {len(slot_indices)} != batch size {bsz}")
        self._validate_context_end(pos_offset + seq_len)

        ws_chunk = self._prefill_chunk_workspaces.get(seq_len)
        if (
            ws_chunk is not None
            and bsz == 1
            and self.use_cuda
            and self.use_cuda_graph
            and self.block_pool is not None
            and not read_only_kv
            and slot_block_tables is None
        ):
            scratch = int(self.block_pool.scratch_block_id)
            end_p = pos_offset + seq_len
            raw_blocks = max(1, (end_p + self.block_size - 1) // self.block_size)
            bids = self._slot_block_tables.get(int(slot_indices[0]), [])
            padded = list(bids[:raw_blocks])
            if len(padded) < raw_blocks:
                padded.extend([scratch] * (raw_blocks - len(padded)))
            ws_chunk.host_pos[0] = int(pos_offset)
            ws_chunk.host_meta[0] = int(pos_offset)
            ws_chunk.host_meta[1] = int(end_p)
            bt_full = padded + [scratch] * max(0, ws_chunk.bt_cols - len(padded))
            ws_chunk.host_bt[0].copy_(torch.tensor(bt_full[: ws_chunk.bt_cols], dtype=torch.int32))
            wr_list = [
                padded[p // self.block_size] * self.block_size + (p % self.block_size)
                for p in range(pos_offset, end_p)
            ]
            ws_chunk.host_wr[0].copy_(torch.tensor(wr_list, dtype=torch.int32))
            ws_chunk.input_ids_buf.copy_(ids)
            ws_chunk.pos_offset_buf.copy_(ws_chunk.host_pos)
            ws_chunk.pos_meta_buf.copy_(ws_chunk.host_meta)
            ws_chunk.block_table_buf.copy_(ws_chunk.host_bt)
            ws_chunk.write_slots_buf.copy_(ws_chunk.host_wr)
            if emit_next_token:
                ws_chunk.graph_emit.replay()
                return ws_chunk.next_tok_buf.clone()
            ws_chunk.graph_no_emit.replay()
            return torch.empty((1, 0), dtype=torch.long, device=self.device)

        ids = ids.to(self.device)
        bt_t: torch.Tensor | None = slot_block_tables
        wr_t: torch.Tensor | None = None
        if self.block_pool is not None:
            if bt_t is None or not read_only_kv:
                built_bt, wr_t = self._build_prefill_pool_tensors(
                    slot_indices, pos_offset, seq_len, read_only_kv
                )
                if bt_t is None:
                    bt_t = built_bt
        else:
            needed_cap = max(slot_indices) + 1
            if needed_cap > self.kv_cache.max_batch_size:
                self.kv_cache.ensure_batch_capacity(needed_cap)

        slot_t = torch.tensor(slot_indices, device=self.device, dtype=torch.long)
        h = cutile_embedding_lookup(ids.reshape(bsz * seq_len), self._embed_w).view(
            bsz * seq_len, self.hidden_size
        )
        for idx in range(self.num_layers):
            h = self._forward_prefill_layer(
                idx,
                h,
                pos_offset=pos_offset,
                seq_len=seq_len,
                batch_size=bsz,
                slot_indices=slot_indices,
                slot_tensor=slot_t,
                read_only_kv=read_only_kv,
                slot_block_tables=bt_t,
                write_slots_2d=wr_t,
            )
        if not emit_next_token:
            return torch.empty((bsz, 0), dtype=torch.long, device=self.device)
        h_last = h.view(bsz, seq_len, self.hidden_size)[:, -1, :].contiguous()
        _, next_tok = cutile_lm_head_fused(
            h_last,
            self._norm_w,
            self._lm_head_rows,
            eps=self.rms_norm_eps,
            top_k=1,
            unit_offset=self.norm_unit_offset,
        )
        return next_tok.view(bsz, 1)

    @torch.inference_mode()
    def decode_slots_step(
        self,
        active_slots: list[int],
        token_ids: list[int],
        positions: list[int],
        sync_inputs: bool = True,
    ) -> list[int]:
        """Run one decode step across ragged per-slot `(token_id, pos)` pairs."""
        if not active_slots:
            return []
        if not (len(active_slots) == len(token_ids) == len(positions)):
            raise ValueError("active_slots, token_ids, and positions must have matching lengths")
        self._validate_context_end(max(int(p) for p in positions) + 1)

        if self.use_cuda:
            b_cap = self._batch_bucket_for(max(active_slots) + 1)
            ws = self._get_or_create_workspace(b_cap)
            bucket_len = self._select_bucket(max(positions))

            slots_key = tuple(active_slots)
            need_sync = (
                sync_inputs
                or b_cap != self._last_slot_bucket
                or slots_key != self._last_active_slots
            )
            if need_sync:
                tok_vals = [1] * b_cap
                pos_vals = [0] * b_cap
                for sid, tid, pos in zip(active_slots, token_ids, positions, strict=True):
                    tok_vals[sid] = int(tid)
                    pos_vals[sid] = int(pos)
                ws.token_id[:, 0].copy_(
                    torch.tensor(tok_vals, dtype=torch.int32, device=self.device)
                )
                ws.pos_buf.copy_(torch.tensor(pos_vals, dtype=torch.int32, device=self.device))
            if self.block_pool is not None and (need_sync or self._block_tables_dirty):
                self._sync_block_tables_to_workspace(ws, active_slots)
                self._block_tables_dirty = False
            ws.step_buf.fill_(0)

            ran_graph = False
            if self.use_cuda_graph:
                try:
                    graph = self._capture_full_step_graph(ws, bucket_len)
                    graph.replay()
                    ran_graph = True
                except RuntimeError:
                    self.use_cuda_graph = False
                    self.graph_fallback_count += 1
            if not ran_graph:
                self._execute_decode_step_in_workspace(ws, bucket_len)

            self._last_slot_bucket = b_cap
            self._last_active_slots = slots_key
            out_cpu = ws.token_id[:b_cap, 0].cpu().tolist()
            return [int(out_cpu[sid]) for sid in active_slots]

        out_tokens: list[int] = []
        for sid, tid, pos in zip(active_slots, token_ids, positions, strict=True):
            t_in = torch.tensor([tid], dtype=torch.long, device=self.device)
            slot_t = torch.tensor([sid], dtype=torch.long, device=self.device)
            bt_1: torch.Tensor | None = None
            wr_1: torch.Tensor | None = None
            if self.block_pool is not None:
                bt_1, wr_1 = self._build_prefill_pool_tensors([sid], int(pos), 1, False)
            h = cutile_embedding_lookup(t_in, self._embed_w).view(1, self.hidden_size)
            for idx in range(self.num_layers):
                h = self._forward_prefill_layer(
                    idx,
                    h,
                    pos_offset=int(pos),
                    seq_len=1,
                    batch_size=1,
                    slot_indices=[sid],
                    slot_tensor=slot_t,
                    slot_block_tables=bt_1,
                    write_slots_2d=wr_1,
                )
            _, next_tok = cutile_lm_head_fused(
                h,
                self._norm_w,
                self._lm_head_rows,
                eps=self.rms_norm_eps,
                top_k=1,
                unit_offset=self.norm_unit_offset,
            )
            out_tokens.append(int(next_tok.item()))
        return out_tokens

    @torch.inference_mode()
    def decode_slots_steps(
        self,
        active_slots: list[int],
        token_ids: list[int],
        positions: list[int],
        num_steps: int = 1,
        sync_inputs: bool = True,
    ) -> list[list[int]]:
        """Run `num_steps` chained decode steps per active slot with one D2H sync."""
        if not active_slots:
            return []
        if not (len(active_slots) == len(token_ids) == len(positions)):
            raise ValueError("active_slots, token_ids, and positions must have matching lengths")
        steps = max(1, int(num_steps))
        self._validate_context_end(max(int(p) for p in positions) + steps)
        if steps == 1:
            one = self.decode_slots_step(
                active_slots, token_ids, positions, sync_inputs=sync_inputs
            )
            return [[t] for t in one]

        if self.use_cuda:
            steps = min(steps, self.max_seq_len)
            b_cap = self._batch_bucket_for(max(active_slots) + 1)
            ws = self._get_or_create_workspace(b_cap)
            max_pos = max(positions)
            bucket_len = self._select_bucket(max_pos + steps - 1)

            slots_key = tuple(active_slots)
            need_sync = (
                sync_inputs
                or b_cap != self._last_slot_bucket
                or slots_key != self._last_active_slots
            )
            if need_sync:
                tok_vals = [1] * b_cap
                pos_vals = [0] * b_cap
                for sid, tid, pos in zip(active_slots, token_ids, positions, strict=True):
                    tok_vals[sid] = int(tid)
                    pos_vals[sid] = int(pos)
                ws.token_id[:, 0].copy_(
                    torch.tensor(tok_vals, dtype=torch.int32, device=self.device)
                )
                ws.pos_buf.copy_(torch.tensor(pos_vals, dtype=torch.int32, device=self.device))
            if self.block_pool is not None and (need_sync or self._block_tables_dirty):
                self._sync_block_tables_to_workspace(ws, active_slots)
                self._block_tables_dirty = False
            ws.step_buf.fill_(0)

            ran_graph = False
            if self.use_cuda_graph:
                try:
                    graph = self._capture_full_step_graph(ws, bucket_len)
                    for _ in range(steps):
                        graph.replay()
                    ran_graph = True
                except RuntimeError:
                    self.use_cuda_graph = False
                    self.graph_fallback_count += 1
            if not ran_graph:
                for _ in range(steps):
                    self._execute_decode_step_in_workspace(ws, bucket_len)

            self._last_slot_bucket = b_cap
            self._last_active_slots = slots_key
            hist_cpu = ws.history_buf[:steps, :b_cap].cpu().tolist()
            return [[int(hist_cpu[st_i][sid]) for st_i in range(steps)] for sid in active_slots]

        per_slot: list[list[int]] = [[] for _ in active_slots]
        cur_toks = list(token_ids)
        cur_pos = list(positions)
        for step_i in range(steps):
            nxt = self.decode_slots_step(
                active_slots, cur_toks, cur_pos, sync_inputs=(sync_inputs and step_i == 0)
            )
            for idx_s, tok in enumerate(nxt):
                per_slot[idx_s].append(int(tok))
                cur_toks[idx_s] = int(tok)
                cur_pos[idx_s] += 1
        return per_slot
