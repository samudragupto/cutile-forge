"""Phase 30 A1 Diagnostics (Tasks 1-4): bisect FP8 256-tok divergence, layer accumulation, storage formats, & FP32 accum."""

from __future__ import annotations

import gc
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HELDOUT_PATH = ROOT / "phase29" / "workloads" / "heldout_prompts.json"
OUT_DIR = ROOT / "phase30" / "a1_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cos_fp64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _logits_from_hidden(rt: Any, h: torch.Tensor) -> torch.Tensor:
    from cutile_forge.kernels.rmsnorm import cutile_rmsnorm

    hn = cutile_rmsnorm(h, rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset)
    return torch.matmul(hn.float(), rt._lm_head_rows.t().float()).view(-1)


def _forward_step_with_hooks(
    rt: Any,
    token_ids: list[int],
    pos_offset: int,
    slot_block_tables: torch.Tensor,
    write_slots_2d: torch.Tensor,
    *,
    read_only_kv: bool = False,
    capture_attn: bool = False,
    capture_kv: bool = False,
    use_pure_fp32_attn: bool = False,
) -> dict[str, Any]:
    """Execute prefill/1-token step through NativeFP16DecoderRuntime layers with optional telemetry."""
    from cutile_forge.kernels.attention_gqa import fused_attention_gqa_paged_prefill
    from cutile_forge.kernels.embedding_lmhead import cutile_embedding_lookup
    from cutile_forge.kernels.gemm_dequant import cutile_gemm_fp16
    from cutile_forge.kernels.gemm_dequant_silu import fused_swiglu_fp16
    from cutile_forge.kernels.layernorm_residual import fused_rmsnorm_residual
    from cutile_forge.kernels.rmsnorm import cutile_rmsnorm
    from cutile_forge.kernels.rope import apply_rope
    from cutile_forge.runtime.native_kv_cache import cutile_kv_cache_write

    seq_len = len(token_ids)
    batch_size = 1
    ids_t = torch.tensor([token_ids], dtype=torch.long, device=rt.device)
    h = cutile_embedding_lookup(ids_t.view(-1), rt._embed_w).view(seq_len, rt.hidden_size)
    pool = rt.block_pool
    assert pool is not None

    attn_hidden_per_layer: list[torch.Tensor] = []
    kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]] = []

    q_dim = rt.num_attention_heads * rt.head_dim
    kv_dim = rt.num_key_value_heads * rt.head_dim
    end_p = pos_offset + seq_len

    for idx in range(rt.num_layers):
        if not use_pure_fp32_attn:
            pl = rt._packed_layers[idx]
            x_n = cutile_rmsnorm(
                h, pl.in_norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
            )
            qkv = cutile_gemm_fp16(x_n, pl.w_qkv, bias=pl.b_qkv)
            q = (
                qkv[:, :q_dim]
                .reshape(batch_size, seq_len, rt.num_attention_heads, rt.head_dim)
                .transpose(1, 2)
            )
            k = (
                qkv[:, q_dim : q_dim + kv_dim]
                .reshape(batch_size, seq_len, rt.num_key_value_heads, rt.head_dim)
                .transpose(1, 2)
            )
            v = (
                qkv[:, q_dim + kv_dim :]
                .reshape(batch_size, seq_len, rt.num_key_value_heads, rt.head_dim)
                .transpose(1, 2)
            )
            q = apply_rope(q, rt._cos, rt._sin, position_offset=pos_offset)
            k = apply_rope(k, rt._cos, rt._sin, position_offset=pos_offset)
            if capture_kv:
                kv_per_layer.append((k[0].detach().cpu(), v[0].detach().cpu()))

            k_sc_ptr = pool.k_scales[idx] if pool.k_scales else None
            v_sc_ptr = pool.v_scales[idx] if pool.v_scales else None
            if not read_only_kv:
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
                block_size=rt.block_size,
                causal=True,
                sliding_window=rt.sliding_window,
            )
            attn_2d = (
                attn_out.view(batch_size, rt.hidden_size)
                if seq_len == 1
                else attn_out.transpose(1, 2).contiguous().view(seq_len, rt.hidden_size)
            )
            o_proj = cutile_gemm_fp16(attn_2d, pl.w_o)
            if capture_attn:
                attn_hidden_per_layer.append(o_proj[-1:, :].detach().cpu())
            post_norm, res_mid = fused_rmsnorm_residual(
                o_proj, h, pl.post_norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
            )
            mlp = fused_swiglu_fp16(post_norm, pl.w_gate, pl.w_up)
            h = cutile_gemm_fp16(mlp, pl.w_down, residual=res_mid)
        else:
            # Isolated pure FP32 score and P*V accumulation from cached FP8 pool
            pl = rt._packed_layers[idx]
            x_n = cutile_rmsnorm(
                h, pl.in_norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
            )
            qkv = cutile_gemm_fp16(x_n, pl.w_qkv, bias=pl.b_qkv)
            q = (
                qkv[:, :q_dim]
                .reshape(batch_size, seq_len, rt.num_attention_heads, rt.head_dim)
                .transpose(1, 2)
            )
            k = (
                qkv[:, q_dim : q_dim + kv_dim]
                .reshape(batch_size, seq_len, rt.num_key_value_heads, rt.head_dim)
                .transpose(1, 2)
            )
            v = (
                qkv[:, q_dim + kv_dim :]
                .reshape(batch_size, seq_len, rt.num_key_value_heads, rt.head_dim)
                .transpose(1, 2)
            )
            q = apply_rope(q, rt._cos, rt._sin, position_offset=pos_offset)
            k = apply_rope(k, rt._cos, rt._sin, position_offset=pos_offset)
            k_sc_ptr = pool.k_scales[idx] if pool.k_scales else None
            v_sc_ptr = pool.v_scales[idx] if pool.v_scales else None
            if not read_only_kv:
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
            # Read cached FP8 KV and accumulate QK^T and P*V in pure FP32
            pos_range = torch.arange(0, end_p, device=rt.device, dtype=torch.long)
            slots = slot_block_tables[0, pos_range // rt.block_size].to(
                torch.long
            ) * rt.block_size + (pos_range % rt.block_size)
            k_raw = pool.k_pools[idx][0, :, slots, :].float()
            v_raw = pool.v_pools[idx][0, :, slots, :].float()
            if k_sc_ptr is not None and v_sc_ptr is not None:
                ks = k_sc_ptr[0, slots].float().view(1, end_p, 1)
                vs = v_sc_ptr[0, slots].float().view(1, end_p, 1)
                k_fp32 = k_raw * ks
                v_fp32 = v_raw * vs
            else:
                k_fp32, v_fp32 = k_raw, v_raw
            gqa_r = rt.num_attention_heads // rt.num_key_value_heads
            k_exp = k_fp32.repeat_interleave(gqa_r, dim=0)
            v_exp = v_fp32.repeat_interleave(gqa_r, dim=0)
            qf = q[0].float()
            scores = torch.einsum("hqd,hkd->hqk", qf, k_exp) * (1.0 / math.sqrt(rt.head_dim))
            if seq_len > 1:
                q_pos = torch.arange(pos_offset, end_p, device=rt.device).view(1, seq_len, 1)
                k_pos = pos_range.view(1, 1, end_p)
                scores = scores.masked_fill(k_pos > q_pos, -1.0e9)
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hqk,hkd->hqd", probs, v_exp).to(torch.float16).unsqueeze(0)
            attn_2d = (
                attn_out.view(batch_size, rt.hidden_size)
                if seq_len == 1
                else attn_out.transpose(1, 2).contiguous().view(seq_len, rt.hidden_size)
            )
            o_proj = cutile_gemm_fp16(attn_2d, pl.w_o)
            post_norm, res_mid = fused_rmsnorm_residual(
                o_proj, h, pl.post_norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
            )
            mlp = fused_swiglu_fp16(post_norm, pl.w_gate, pl.w_up)
            h = cutile_gemm_fp16(mlp, pl.w_down, residual=res_mid)

    logits = _logits_from_hidden(rt, h[-1:, :].contiguous()).detach().cpu()
    return {
        "logits": logits,
        "attn_hidden_per_layer": attn_hidden_per_layer,
        "kv_per_layer": kv_per_layer,
    }


def _round_trip_fp8_stats(x: torch.Tensor, mode: str, block_size: int = 16) -> dict[str, float]:
    """Compute round-trip FP8 E4M3 quantization error for shape (H_kv, S, D)."""
    xf = x.float()
    h_kv, s_len, d_head = xf.shape
    if mode == "per_token":
        sc = (xf.abs().amax(dim=(0, 2), keepdim=True) / 448.0).clamp(min=1e-6)
    elif mode == "per_head":
        sc = (xf.abs().amax(dim=2, keepdim=True) / 448.0).clamp(min=1e-6)
    elif mode == "per_block":
        n_blk = (s_len + block_size - 1) // block_size
        pad_s = n_blk * block_size - s_len
        xp = F.pad(xf, (0, 0, 0, pad_s)) if pad_s > 0 else xf
        xb = xp.view(h_kv, n_blk, block_size, d_head)
        sc_b = (xb.abs().amax(dim=(0, 2, 3), keepdim=True) / 448.0).clamp(min=1e-6)
        xq_b = (xb / sc_b).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        xrec = (xq_b.float() * sc_b).view(h_kv, n_blk * block_size, d_head)[:, :s_len, :]
        err = (xrec - xf).abs()
        rmse = float(torch.sqrt(torch.mean((xrec - xf) ** 2)).item())
        return {
            "max_abs_diff": round(float(err.max().item()), 6),
            "rmse": round(rmse, 6),
            "cosine_fp64": round(_cos_fp64(xrec, xf), 8),
        }
    elif mode == "per_channel":
        sc = (xf.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-6)
    elif mode == "per_channel_head_token":
        # Per (H_kv, D) scale? same as per_channel; also test per-group-16 along D
        g = 16
        xg = xf.view(h_kv, s_len, d_head // g, g)
        sc_g = (xg.abs().amax(dim=3, keepdim=True) / 448.0).clamp(min=1e-6)
        xq_g = (xg / sc_g).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        xrec = (xq_g.float() * sc_g).view(h_kv, s_len, d_head)
        err = (xrec - xf).abs()
        rmse = float(torch.sqrt(torch.mean((xrec - xf) ** 2)).item())
        return {
            "max_abs_diff": round(float(err.max().item()), 6),
            "rmse": round(rmse, 6),
            "cosine_fp64": round(_cos_fp64(xrec, xf), 8),
        }
    else:
        raise ValueError(mode)

    xq = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    xrec = xq.float() * sc
    err = (xrec - xf).abs()
    rmse = float(torch.sqrt(torch.mean((xrec - xf) ** 2)).item())
    return {
        "max_abs_diff": round(float(err.max().item()), 6),
        "rmse": round(rmse, 6),
        "cosine_fp64": round(_cos_fp64(xrec, xf), 8),
    }


def main() -> None:
    from transformers import AutoModelForCausalLM

    import cutile_forge
    from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
    from cutile_forge.server.scheduler import ContinuousBatchScheduler

    mod_path = Path(cutile_forge.__file__).resolve()
    assert str(mod_path).startswith(str((ROOT / "cutile_forge").resolve()))

    hp = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))
    prompt = next(p for p in hp["prompts"] if p["id"] == "hel_0_mid_53")
    p_ids = [int(x) for x in prompt["token_ids"]]

    hf_m = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    _clear_cuda()
    cfg = graph.blocks[0]

    def _make_runtime(kv_dtype: str) -> tuple[Any, Any]:
        pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim),
            block_size=16,
            num_blocks=512,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        rt = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=4096,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=4,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        return rt, pool

    # ------------------------------------------------------------------
    # Part A: Check warm vs cold FP8 scheduler logits / step divergence
    # ------------------------------------------------------------------
    import asyncio

    def _run_sched(sched: Any, pids: list[int], allow: bool, max_tok: int = 256) -> list[int]:
        async def _go() -> list[int]:
            r = sched.enqueue(
                pids, max_tokens=max_tok, stream=False, tenant_id="t0", allow_prefix_reuse=allow
            )
            assert r.future is not None
            return list(await asyncio.wait_for(r.future, timeout=120.0))

        return asyncio.run(_go())

    rt_s16, pool_s16 = _make_runtime("fp16")
    sched_16 = ContinuousBatchScheduler(
        rt_s16, max_batch_size=4, batch_wait_ms=0.5, block_pool=pool_s16, prefix_cache=None
    )
    fp16_cold_tokens = _run_sched(sched_16, p_ids, False, 256)
    del sched_16, rt_s16, pool_s16
    _clear_cuda()

    rt_s8, pool_s8 = _make_runtime("fp8_e4m3fn")
    brc_8 = BlockRadixPrefixCache(pool_s8)
    ns_kw = {"model_revision": "qwen@fp8_e4m3fn", "kv_dtype": "fp8_e4m3fn"}
    sched_8_cold = ContinuousBatchScheduler(
        rt_s8,
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool_s8,
        prefix_cache=None,
        prefix_namespace_kwargs=ns_kw,
    )
    sched_8_warm = ContinuousBatchScheduler(
        rt_s8,
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool_s8,
        prefix_cache=brc_8,
        prefix_namespace_kwargs=ns_kw,
    )
    _ = _run_sched(sched_8_warm, [1, 2, 3], False, 4)
    brc_8.clear()
    fp8_cold_tokens = _run_sched(sched_8_cold, p_ids, False, 256)
    aligned_len = ((len(p_ids) - 1) // 16) * 16
    alt_seed = p_ids[:aligned_len] + [(t + 13) % 151640 for t in p_ids[aligned_len:]]
    brc_8.clear()
    _ = _run_sched(sched_8_warm, alt_seed, True, 8)
    fp8_warm_partial_tokens = _run_sched(sched_8_warm, p_ids, True, 256)
    brc_8.clear()
    _ = _run_sched(sched_8_warm, p_ids, True, 8)
    fp8_warm_ident_tokens = _run_sched(sched_8_warm, p_ids, True, 256)

    del sched_8_cold, sched_8_warm, rt_s8, brc_8, pool_s8
    _clear_cuda()

    def _first_div(a: list[int], b: list[int]) -> int | None:
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if x != y:
                return i
        return None

    warm_partial_vs_cold_div = _first_div(fp8_warm_partial_tokens, fp8_cold_tokens)
    warm_ident_vs_cold_div = _first_div(fp8_warm_ident_tokens, fp8_cold_tokens)
    fp8_cold_vs_fp16_cold_div = _first_div(fp8_cold_tokens, fp16_cold_tokens)
    fp8_warm_vs_fp16_cold_div = _first_div(fp8_warm_partial_tokens, fp16_cold_tokens)

    # ------------------------------------------------------------------
    # Part B: Teacher-forced 256-step comparison (FP8 KV vs FP16 KV + pure FP32 accum)
    # Using FP16 KV rollout `fp16_cold_tokens` as teacher tokens!
    # Also capture per-layer post-attention hidden state diffs at steps [1, 32, 64, 128, 256].
    # ------------------------------------------------------------------
    capture_steps = {1, 32, 64, 128, 256}
    rt16, pool16 = _make_runtime("fp16")
    rt8, pool8 = _make_runtime("fp8_e4m3fn")
    rt8_f32, pool8_f32 = _make_runtime("fp8_e4m3fn")

    n_total_blks = (len(p_ids) + 256 + 15) // 16
    pool16.alloc_blocks("tf16", n_total_blks, zero_init=False)
    pool8.alloc_blocks("tf8", n_total_blks, zero_init=False)
    pool8_f32.alloc_blocks("tf8_f32", n_total_blks, zero_init=False)

    rt16.set_slot_block_table(0, pool16.get_request_block_ids("tf16"))
    rt8.set_slot_block_table(0, pool8.get_request_block_ids("tf8"))
    rt8_f32.set_slot_block_table(0, pool8_f32.get_request_block_ids("tf8_f32"))

    bt16, wr16 = rt16._build_prefill_pool_tensors([0], 0, len(p_ids), False)
    bt8, wr8 = rt8._build_prefill_pool_tensors([0], 0, len(p_ids), False)
    bt8_f32, wr8_f32 = rt8_f32._build_prefill_pool_tensors([0], 0, len(p_ids), False)

    out16 = _forward_step_with_hooks(rt16, p_ids, 0, bt16, wr16, capture_kv=True)
    out8 = _forward_step_with_hooks(rt8, p_ids, 0, bt8, wr8, capture_kv=True)
    out8_f32 = _forward_step_with_hooks(
        rt8_f32, p_ids, 0, bt8_f32, wr8_f32, use_pure_fp32_attn=True
    )

    k_pref_list = [kv[0] for kv in out16["kv_per_layer"]]
    v_pref_list = [kv[1] for kv in out16["kv_per_layer"]]
    k_step_lists: list[list[torch.Tensor]] = [[k] for k in k_pref_list]
    v_step_lists: list[list[torch.Tensor]] = [[v] for v in v_pref_list]

    tf_fp8_div_step: dict[str, Any] | None = None
    tf_fp8_f32_div_step: dict[str, Any] | None = None
    tf_fp8_mismatch_count = 0
    tf_fp8_f32_mismatch_count = 0
    layer_error_by_step: dict[str, list[dict[str, Any]]] = {}

    # Record step 0 logit stats (step 1 in 1-indexed steps)
    def _step_diag(step_idx: int, l16: torch.Tensor, l8: torch.Tensor) -> dict[str, Any]:
        top2_16 = torch.topk(l16, 2)
        top2_8 = torch.topk(l8, 2)
        id16 = int(top2_16.indices[0].item())
        id8 = int(top2_8.indices[0].item())
        margin16 = float((top2_16.values[0] - top2_16.values[1]).item())
        margin8 = float((top2_8.values[0] - top2_8.values[1]).item())
        delta = (l8 - l16).abs()
        return {
            "step_0idx": step_idx,
            "fp16_top1": id16,
            "fp8_top1": id8,
            "fp16_margin": round(margin16, 6),
            "fp8_margin": round(margin8, 6),
            "logit_max_abs_diff": round(float(delta.max().item()), 6),
            "logit_cos": round(_cos_fp64(l8, l16), 8),
            "fp16_top1_logit_delta": round(float((l8[id16] - l16[id16]).item()), 6),
        }

    # Note: logits after prefill predict generated token at step_0idx=0 (which matches step 1)
    first_diag = _step_diag(0, out16["logits"], out8["logits"])
    if first_diag["fp16_top1"] != first_diag["fp8_top1"]:
        tf_fp8_div_step = first_diag
        tf_fp8_mismatch_count += 1
    first_diag_f32 = _step_diag(0, out16["logits"], out8_f32["logits"])
    if first_diag_f32["fp16_top1"] != first_diag_f32["fp8_top1"]:
        tf_fp8_f32_div_step = first_diag_f32
        tf_fp8_f32_mismatch_count += 1

    # Step loop for steps 1..255 (step_1idx = 1..256)
    for step_idx in range(1, 257):
        tok = [fp16_cold_tokens[step_idx - 1]]
        pos = len(p_ids) + step_idx - 1
        cap_attn = step_idx in capture_steps
        # Collect KV up to step 256 so we cover the full range at divergence point
        cap_kv = True
        bt16_s, wr16_s = rt16._build_prefill_pool_tensors([0], pos, 1, False)
        bt8_s, wr8_s = rt8._build_prefill_pool_tensors([0], pos, 1, False)
        bt8_f32_s, wr8_f32_s = rt8_f32._build_prefill_pool_tensors([0], pos, 1, False)

        o16 = _forward_step_with_hooks(
            rt16, tok, pos, bt16_s, wr16_s, capture_attn=cap_attn, capture_kv=cap_kv
        )
        o8 = _forward_step_with_hooks(rt8, tok, pos, bt8_s, wr8_s, capture_attn=cap_attn)
        o8_f32 = _forward_step_with_hooks(
            rt8_f32, tok, pos, bt8_f32_s, wr8_f32_s, use_pure_fp32_attn=True
        )
        for li in range(rt16.num_layers):
            k_step_lists[li].append(o16["kv_per_layer"][li][0])
            v_step_lists[li].append(o16["kv_per_layer"][li][1])

        if cap_attn:
            lrows: list[dict[str, Any]] = []
            for li in range(rt16.num_layers):
                h16_l = o16["attn_hidden_per_layer"][li].float()
                h8_l = o8["attn_hidden_per_layer"][li].float()
                diff = float((h8_l - h16_l).abs().max().item())
                cos = _cos_fp64(h8_l, h16_l)
                lrows.append({"layer": li, "max_abs_diff": round(diff, 6), "cosine": round(cos, 8)})
            layer_error_by_step[f"step_{step_idx}"] = lrows

        if step_idx < 256:
            sd = _step_diag(step_idx, o16["logits"], o8["logits"])
            if sd["fp16_top1"] != sd["fp8_top1"]:
                tf_fp8_mismatch_count += 1
                if tf_fp8_div_step is None:
                    tf_fp8_div_step = sd
            sd_f32 = _step_diag(step_idx, o16["logits"], o8_f32["logits"])
            if sd_f32["fp16_top1"] != sd_f32["fp8_top1"]:
                tf_fp8_f32_mismatch_count += 1
                if tf_fp8_f32_div_step is None:
                    tf_fp8_f32_div_step = sd_f32

    # ------------------------------------------------------------------
    # Task 3: Round-trip FP8 storage format audit on real K/V tensors across 24 layers
    # ------------------------------------------------------------------
    storage_modes = ("per_token", "per_block", "per_head", "per_channel", "per_channel_head_token")
    storage_audit: dict[str, Any] = {}
    for mode in storage_modes:
        k_diffs, v_diffs, k_rmses, v_rmses, k_cos, v_cos = [], [], [], [], [], []
        for li in range(rt16.num_layers):
            k_cat = torch.cat(k_step_lists[li], dim=1)  # (H_kv, 53+256, D)
            v_cat = torch.cat(v_step_lists[li], dim=1)
            ks = _round_trip_fp8_stats(k_cat, mode)
            vs = _round_trip_fp8_stats(v_cat, mode)
            k_diffs.append(ks["max_abs_diff"])
            v_diffs.append(vs["max_abs_diff"])
            k_rmses.append(ks["rmse"])
            v_rmses.append(vs["rmse"])
            k_cos.append(ks["cosine_fp64"])
            v_cos.append(vs["cosine_fp64"])
        storage_audit[mode] = {
            "K_worst_max_abs_diff": max(k_diffs),
            "K_mean_rmse": round(sum(k_rmses) / len(k_rmses), 6),
            "K_min_cosine": min(k_cos),
            "V_worst_max_abs_diff": max(v_diffs),
            "V_mean_rmse": round(sum(v_rmses) / len(v_rmses), 6),
            "V_min_cosine": min(v_cos),
        }

    del rt16, pool16, rt8, pool8, rt8_f32, pool8_f32
    _clear_cuda()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "prompt_id": "hel_0_mid_53",
        "model": MODEL_ID,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "scheduler_divergence_audit": {
            "fp16_cold_vs_fp8_cold_first_div_step": fp8_cold_vs_fp16_cold_div,
            "fp16_cold_vs_fp8_cold_mismatches_256": sum(
                1 for a, b in zip(fp8_cold_tokens, fp16_cold_tokens, strict=True) if a != b
            ),
            "fp16_cold_vs_fp8_warm_partial_first_div_step": fp8_warm_vs_fp16_cold_div,
            "fp16_cold_vs_fp8_warm_partial_mismatches_256": sum(
                1 for a, b in zip(fp8_warm_partial_tokens, fp16_cold_tokens, strict=True) if a != b
            ),
            "fp8_warm_partial_vs_fp8_cold_first_div_step": warm_partial_vs_cold_div,
            "fp8_warm_partial_vs_fp8_cold_mismatches_256": sum(
                1 for a, b in zip(fp8_warm_partial_tokens, fp8_cold_tokens, strict=True) if a != b
            ),
            "fp8_warm_ident_vs_fp8_cold_first_div_step": warm_ident_vs_cold_div,
            "fp8_warm_ident_vs_fp8_cold_mismatches_256": sum(
                1 for a, b in zip(fp8_warm_ident_tokens, fp8_cold_tokens, strict=True) if a != b
            ),
        },
        "teacher_forced_fp8_vs_fp16": {
            "current_fp8_first_divergence": tf_fp8_div_step,
            "current_fp8_mismatch_steps_of_256": tf_fp8_mismatch_count,
            "isolated_pure_fp32_accum_first_divergence": tf_fp8_f32_div_step,
            "isolated_pure_fp32_accum_mismatch_steps_of_256": tf_fp8_f32_mismatch_count,
        },
        "per_layer_post_attn_error_summary": {
            st: {
                "max_abs_diff_across_layers": max(r["max_abs_diff"] for r in rows),
                "worst_layer_diff": max(rows, key=lambda r: r["max_abs_diff"]),
                "min_cosine_across_layers": min(r["cosine"] for r in rows),
                "worst_layer_cos": min(rows, key=lambda r: r["cosine"]),
                "all_layers": rows,
            }
            for st, rows in layer_error_by_step.items()
        },
        "storage_format_audit": {
            "current_code_variant": "per_token (1 FP32 scale per token across all H_kv and D; shape=(pool_rows, S_total))",
            "matches_29b_29d_config": True,
            "variants": storage_audit,
        },
        "accumulation_precision_audit": {
            "attention_gqa_grouped_decode_pos_kernel": "qk and acc accumulate in ct.float32; k_tile, v_tile, and p are cast to q_ptr.dtype (fp16) prior to ct.mma.",
            "attention_gqa_decode_pos_kernel": "qk and acc accumulate in ct.float32; k_tile, v_tile, and p are cast to q_ptr.dtype (fp16) prior to ct.mma.",
            "attention_gqa_paged_prefill_kernel": "qk and acc accumulate in ct.float32; k_tile, v_tile, and p are cast to q_ptr.dtype (fp16) prior to ct.mma.",
        },
    }
    out_path = OUT_DIR / "a1_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "scheduler_divergence_audit": report["scheduler_divergence_audit"],
                "teacher_forced_fp8_vs_fp16": report["teacher_forced_fp8_vs_fp16"],
                "storage_variants": storage_audit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
