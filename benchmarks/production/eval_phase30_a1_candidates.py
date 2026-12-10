"""Phase 30 A1 Candidate Evaluation (Task 6): compare FP8 KV fix candidates before choosing."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import statistics
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import cutile_forge.runtime.native_fp16_engine as nfe

ROOT = Path(__file__).resolve().parents[2]
HELDOUT_PATH = ROOT / "phase29" / "workloads" / "heldout_prompts.json"
OUT_DIR = ROOT / "phase30" / "a1_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
TARGET_PROMPT_IDS = [
    "hel_0_mid_53",
    "hel_1_exact_64",
    "hel_2_mid_137",
    "hel_3_exact_256",
    "hel_4_mid_311",
]
T_0975_DF4 = 2.776445


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cos_fp64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _ci95_n5(vals: list[float], dec: int = 2) -> dict[str, Any]:
    mean_v = float(statistics.mean(vals))
    med_v = float(statistics.median(vals))
    sd_v = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    half = T_0975_DF4 * sd_v / math.sqrt(len(vals))
    return {
        "n": len(vals),
        "raw": [round(v, dec) for v in vals],
        "median": round(med_v, dec),
        "mean": round(mean_v, dec),
        "std": round(sd_v, dec),
        "ci95_low": round(mean_v - half, dec),
        "ci95_high": round(mean_v + half, dec),
    }


def _bytes_per_tok(mode: str, h_kv: int, d_head: int) -> float:
    if mode == "baseline_fp16":
        return float(2 * h_kv * d_head * 2)
    if mode in ("baseline_fp8_per_token", "cand_b_fp32_accum"):
        return float(2 * h_kv * d_head + 8)
    if mode == "cand_a_per_block":
        return float(2 * h_kv * d_head) + 8.0 / 16.0
    if mode == "cand_c1_per_head":
        return float(2 * h_kv * d_head + 2 * h_kv * 4)
    if mode == "cand_c2_subvec16":
        return float(2 * h_kv * d_head + 2 * h_kv * (d_head // 16) * 4)
    if mode in ("cand_d_fp8k_fp16v", "cand_d_alt_fp16k_fp8v"):
        return float(h_kv * d_head * 1 + 4 + h_kv * d_head * 2)
    raise ValueError(mode)


def _quant_dequant_fp8(
    k: torch.Tensor, v: torch.Tensor, mode: str, *, pos_offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and immediately dequantize `(B, H_kv, S, D)` to simulate target KV format."""
    kf = k.float()
    vf = v.float()
    if mode == "baseline_fp16":
        return k, v
    if mode in ("baseline_fp8_per_token", "cand_b_fp32_accum"):
        k_sc = (kf.abs().amax(dim=(1, 3), keepdim=True) / 448.0).clamp(min=1e-6)
        v_sc = (vf.abs().amax(dim=(1, 3), keepdim=True) / 448.0).clamp(min=1e-6)
        return ((kf / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * k_sc).to(
            k.dtype
        ), ((vf / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * v_sc).to(v.dtype)
    if mode == "cand_a_per_block":
        bsz, h_kv, s_len, d_head = kf.shape
        blk = 16
        # Group by block aligned to absolute position when prefilling
        start_pad = pos_offset % blk
        if start_pad:
            kf_p = F.pad(kf, (0, 0, start_pad, 0))
            vf_p = F.pad(vf, (0, 0, start_pad, 0))
        else:
            kf_p, vf_p = kf, vf
        rem = kf_p.shape[2] % blk
        end_pad = (blk - rem) if rem else 0
        if end_pad:
            kf_p = F.pad(kf_p, (0, 0, 0, end_pad))
            vf_p = F.pad(vf_p, (0, 0, 0, end_pad))
        nb = kf_p.shape[2] // blk
        kb = kf_p.view(bsz, h_kv, nb, blk, d_head)
        vb = vf_p.view(bsz, h_kv, nb, blk, d_head)
        k_sc = (kb.abs().amax(dim=(1, 3, 4), keepdim=True) / 448.0).clamp(min=1e-6)
        v_sc = (vb.abs().amax(dim=(1, 3, 4), keepdim=True) / 448.0).clamp(min=1e-6)
        kq = (
            ((kb / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * k_sc)
            .view(bsz, h_kv, nb * blk, d_head)[:, :, start_pad : start_pad + s_len, :]
            .to(k.dtype)
        )
        vq = (
            ((vb / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * v_sc)
            .view(bsz, h_kv, nb * blk, d_head)[:, :, start_pad : start_pad + s_len, :]
            .to(v.dtype)
        )
        return kq, vq
    if mode == "cand_c1_per_head":
        k_sc = (kf.abs().amax(dim=3, keepdim=True) / 448.0).clamp(min=1e-6)
        v_sc = (vf.abs().amax(dim=3, keepdim=True) / 448.0).clamp(min=1e-6)
        return ((kf / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * k_sc).to(
            k.dtype
        ), ((vf / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * v_sc).to(v.dtype)
    if mode == "cand_c2_subvec16":
        bsz, h_kv, s_len, d_head = kf.shape
        g = 16
        kg = kf.view(bsz, h_kv, s_len, d_head // g, g)
        vg = vf.view(bsz, h_kv, s_len, d_head // g, g)
        k_sc = (kg.abs().amax(dim=4, keepdim=True) / 448.0).clamp(min=1e-6)
        v_sc = (vg.abs().amax(dim=4, keepdim=True) / 448.0).clamp(min=1e-6)
        kq = (
            ((kg / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * k_sc)
            .view(bsz, h_kv, s_len, d_head)
            .to(k.dtype)
        )
        vq = (
            ((vg / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * v_sc)
            .view(bsz, h_kv, s_len, d_head)
            .to(v.dtype)
        )
        return kq, vq
    if mode == "cand_d_fp8k_fp16v":
        k_sc = (kf.abs().amax(dim=(1, 3), keepdim=True) / 448.0).clamp(min=1e-6)
        kq = ((kf / k_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * k_sc).to(k.dtype)
        return kq, v
    if mode == "cand_d_alt_fp16k_fp8v":
        v_sc = (vf.abs().amax(dim=(1, 3), keepdim=True) / 448.0).clamp(min=1e-6)
        vq = ((vf / v_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * v_sc).to(v.dtype)
        return k, vq
    raise ValueError(mode)


@contextmanager
def _patch_candidate_mode(mode: str):
    """Store simulated candidate KV as dequantized FP16 inside DynamicBlockPool so scheduler/prefix-cache paths are exact."""
    if mode in ("baseline_fp16", "baseline_fp8_per_token"):
        yield
        return

    orig_kv_write = nfe.cutile_kv_cache_write
    orig_rope_write = nfe.apply_rope_qk_kv_write_pos
    orig_prefill_attn = nfe.fused_attention_gqa_paged_prefill
    orig_decode_attn = nfe.fused_attention_gqa_decode_pos

    def _cand_kv_write(
        k: torch.Tensor,
        v: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        slots_2d: torch.Tensor,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        shared_pool: bool = False,
    ) -> None:
        kq, vq = _quant_dequant_fp8(k, v, mode)
        orig_kv_write(
            kq, vq, k_pool, v_pool, slots_2d, k_scales=None, v_scales=None, shared_pool=shared_pool
        )

    def _cand_rope_write(
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_buf: torch.Tensor,
        block_table: torch.Tensor,
        q_rot: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        *,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        shared_pool: bool = False,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
    ) -> None:
        orig_rope_write(
            qkv,
            cos,
            sin,
            pos_buf,
            block_table,
            q_rot,
            k_pool,
            v_pool,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            shared_pool=shared_pool,
            k_scales=None,
            v_scales=None,
        )
        bsz = qkv.shape[0]
        pos_l = pos_buf[:bsz].tolist()
        for b in range(bsz):
            p = int(pos_l[b])
            pb = int(block_table[b, p // block_size].item())
            sl = pb * block_size + (p % block_size)
            pr = 0 if shared_pool else b
            k_slice = k_pool[pr : pr + 1, :, sl : sl + 1, :]
            v_slice = v_pool[pr : pr + 1, :, sl : sl + 1, :]
            kq, vq = _quant_dequant_fp8(k_slice, v_slice, mode, pos_offset=p)
            k_pool[pr, :, sl, :].copy_(kq[0, :, 0, :])
            v_pool[pr, :, sl, :].copy_(vq[0, :, 0, :])

    def _cand_prefill_fp32(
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
        if mode != "cand_b_fp32_accum":
            return orig_prefill_attn(
                q,
                k_pool,
                v_pool,
                block_table,
                kv_offset=kv_offset,
                s_kv=s_kv,
                k_scales=None,
                v_scales=None,
                block_size=block_size,
                causal=causal,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                pos_meta_buf=pos_meta_buf,
                max_kv_tiles=max_kv_tiles,
                out=out,
            )
        bsz, h_q, s_q, d_head = q.shape
        h_kv = k_pool.shape[1]
        gqa = h_q // h_kv
        scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)
        pos_r = torch.arange(0, s_kv, device=q.device, dtype=torch.long)
        outs = []
        for b in range(bsz):
            slots = block_table[b, pos_r // block_size].to(torch.long) * block_size + (
                pos_r % block_size
            )
            kf = k_pool[0, :, slots, :].float()
            vf = v_pool[0, :, slots, :].float()
            if k_scales is not None and v_scales is not None:
                kf = kf * k_scales[0, slots].float().view(1, s_kv, 1)
                vf = vf * v_scales[0, slots].float().view(1, s_kv, 1)
            kf = kf.repeat_interleave(gqa, dim=0)
            vf = vf.repeat_interleave(gqa, dim=0)
            sc = torch.einsum("hqd,hkd->hqk", q[b].float(), kf) * scale
            if causal:
                qp = torch.arange(kv_offset, kv_offset + s_q, device=q.device).view(1, s_q, 1)
                sc = sc.masked_fill(pos_r.view(1, 1, s_kv) > qp, -1.0e9)
            pr = torch.softmax(sc, dim=-1)
            outs.append(torch.einsum("hqk,hkd->hqd", pr, vf).to(q.dtype))
        res = torch.stack(outs, dim=0)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _cand_decode_fp32(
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
        if mode != "cand_b_fp32_accum":
            return orig_decode_attn(
                q,
                k_pool,
                v_pool,
                pos_ptr,
                max_kv_len,
                out,
                sm_scale=sm_scale,
                dynamic_loop=dynamic_loop,
                sliding_window=sliding_window,
                block_table=block_table,
                block_size=block_size,
                k_scales=None,
                v_scales=None,
                shared_pool=shared_pool,
            )
        bsz, h_q, _, d_head = q.shape
        h_kv = k_pool.shape[1]
        gqa = h_q // h_kv
        scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d_head)
        for b in range(bsz):
            cp = int(pos_ptr[b].item())
            skv = cp + 1
            pr = torch.arange(0, skv, device=q.device, dtype=torch.long)
            assert block_table is not None
            slots = block_table[b, pr // block_size].to(torch.long) * block_size + (pr % block_size)
            row = 0 if shared_pool else b
            kf = k_pool[row, :, slots, :].float()
            vf = v_pool[row, :, slots, :].float()
            if k_scales is not None and v_scales is not None:
                kf = kf * k_scales[row, slots].float().view(1, skv, 1)
                vf = vf * v_scales[row, slots].float().view(1, skv, 1)
            kf = kf.repeat_interleave(gqa, dim=0)
            vf = vf.repeat_interleave(gqa, dim=0)
            sc = torch.einsum("hd,hsd->hs", q[b, :, 0, :].float(), kf) * scale
            probs = torch.softmax(sc, dim=-1)
            out[b, :, 0, :].copy_(torch.einsum("hs,hsd->hd", probs, vf).to(out.dtype))
        return out

    if mode != "cand_b_fp32_accum":
        nfe.cutile_kv_cache_write = _cand_kv_write
        nfe.apply_rope_qk_kv_write_pos = _cand_rope_write
    if mode == "cand_b_fp32_accum":
        nfe.fused_attention_gqa_paged_prefill = _cand_prefill_fp32
        nfe.fused_attention_gqa_decode_pos = _cand_decode_fp32
    try:
        yield
    finally:
        nfe.cutile_kv_cache_write = orig_kv_write
        nfe.apply_rope_qk_kv_write_pos = orig_rope_write
        nfe.fused_attention_gqa_paged_prefill = orig_prefill_attn
        nfe.fused_attention_gqa_decode_pos = orig_decode_attn


def _bench_b16_s2048_decode(rt: Any, pool: Any, mode: str) -> dict[str, Any]:
    """Measure B=16, S_kv=2048 single-step decode tok/s across 5 runs of 16 decode steps."""
    bsz = 16
    s_kv = 2048
    n_blks = s_kv // 16
    pool.reset() if hasattr(pool, "reset") else None
    slots = list(range(bsz))
    for b in slots:
        req_id = f"b16_{b}"
        pool.alloc_blocks(req_id, n_blks, zero_init=False)
        rt.set_slot_block_table(b, pool.get_request_block_ids(req_id))
    # Fill KV pools with synthetic normal tensors + unit scales
    for idx in range(rt.num_layers):
        k_tmp = (
            torch.randn(
                (1, rt.num_key_value_heads, bsz * n_blks * 16, rt.head_dim),
                device="cuda",
                dtype=torch.float16,
            )
            * 0.1
        )
        if pool.k_pools[idx].dtype == torch.float8_e4m3fn:
            pool.k_pools[idx][:, :, : k_tmp.shape[2], :].copy_(k_tmp.to(torch.float8_e4m3fn))
            pool.v_pools[idx][:, :, : k_tmp.shape[2], :].copy_(k_tmp.to(torch.float8_e4m3fn))
        else:
            pool.k_pools[idx][:, :, : k_tmp.shape[2], :].copy_(k_tmp)
            pool.v_pools[idx][:, :, : k_tmp.shape[2], :].copy_(k_tmp)
    rt._last_active_slots = ()

    toks = [100] * bsz
    pos_start = s_kv - 16
    _clear_cuda()
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    for st in range(4):
        _ = rt.decode_slots_step(slots, toks, [pos_start + st] * bsz)
    torch.cuda.synchronize()
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

    tok_s_runs: list[float] = []
    for _ in range(5):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for st in range(16):
            _ = rt.decode_slots_step(slots, toks, [pos_start + st] * bsz)
        e_ev.record()
        torch.cuda.synchronize()
        ms = float(s_ev.elapsed_time(e_ev))
        tok_s_runs.append((bsz * 16) / (ms / 1000.0))

    for b in slots:
        rt.clear_slot(b)
        pool.free_request_blocks(f"b16_{b}", record_stream_event=False)
    return {"decode_b16_s2048_tok_s": _ci95_n5(tok_s_runs, dec=2), "peak_vram_mb": peak_vram_mb}


def main() -> None:
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
    from cutile_forge.server.scheduler import ContinuousBatchScheduler

    hp = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))
    by_id = {str(p["id"]): p for p in hp["prompts"]}
    prompts = [by_id[pid] for pid in TARGET_PROMPT_IDS]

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

    candidates = [
        ("baseline_fp16", "fp16", True, "FP16 reference KV baseline"),
        ("baseline_fp8_per_token", "fp8_e4m3fn", True, "Current FP8 per_token + FP16 mma cast"),
        ("cand_a_per_block", "fp16", False, "(a) Per-block (16-tok) FP8 scales"),
        (
            "cand_b_fp32_accum",
            "fp8_e4m3fn",
            False,
            "(b) Pure FP32 QK^T & P*V with FP8 per_token KV",
        ),
        ("cand_c1_per_head", "fp16", False, "(c1) Per-(head, token) FP8 scales"),
        ("cand_c2_subvec16", "fp16", False, "(c2) Per-(head, token, subvec-16) FP8 scales"),
        ("cand_d_fp8k_fp16v", "fp16", False, "(d) Mixed FP8 per_token K + FP16 V"),
        ("cand_d_alt_fp16k_fp8v", "fp16", False, "(d_alt) Mixed FP16 K + FP8 per_token V"),
    ]

    def _run_sched(sched: Any, pids: list[int], allow: bool, max_tok: int = 256) -> list[int]:
        async def _go() -> list[int]:
            r = sched.enqueue(
                pids, max_tokens=max_tok, stream=False, tenant_id="t0", allow_prefix_reuse=allow
            )
            assert r.future is not None
            return list(await asyncio.wait_for(r.future, timeout=180.0))

        return asyncio.run(_go())

    results: list[dict[str, Any]] = []
    fp16_cold_by_prompt: dict[str, list[int]] = {}

    for mode, pool_dtype, use_graph, desc in candidates:
        pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim),
            block_size=16,
            num_blocks=2560,
            kv_dtype=pool_dtype,
            device="cuda",
        )
        brc = BlockRadixPrefixCache(pool)
        rt = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=4096,
            block_size=16,
            kv_dtype=pool_dtype,
            use_cuda_graph=use_graph,
            max_batch_size=16,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        ns_kw = {"model_revision": f"qwen@{mode}", "kv_dtype": pool_dtype}
        sched_cold = ContinuousBatchScheduler(
            rt,
            max_batch_size=4,
            batch_wait_ms=0.5,
            block_pool=pool,
            prefix_cache=None,
            prefix_namespace_kwargs=ns_kw,
        )
        sched_warm = ContinuousBatchScheduler(
            rt,
            max_batch_size=4,
            batch_wait_ms=0.5,
            block_pool=pool,
            prefix_cache=brc,
            prefix_namespace_kwargs=ns_kw,
        )

        partial_mm_total = 0
        ident_mm_total = 0
        vs_fp16_cold_mm_total = 0
        prefill_cos_min = 1.0
        prefill_diff_max = 0.0
        per_prompt_mm: list[dict[str, Any]] = []

        with _patch_candidate_mode(mode):
            _ = _run_sched(sched_warm, [1, 2, 3], False, 4)
            brc.clear()

            for p in prompts:
                pid = str(p["id"])
                p_ids = [int(x) for x in p["token_ids"]]
                aligned_len = ((len(p_ids) - 1) // 16) * 16
                alt_seed = p_ids[:aligned_len] + [(t + 13) % 151640 for t in p_ids[aligned_len:]]

                cold_out = _run_sched(sched_cold, p_ids, False, 256)
                if mode == "baseline_fp16":
                    fp16_cold_by_prompt[pid] = cold_out
                vs_fp16_mm = sum(
                    1 for a, b in zip(cold_out, fp16_cold_by_prompt[pid], strict=True) if a != b
                )

                brc.clear()
                _ = _run_sched(sched_warm, alt_seed, True, 8)
                warm_p = _run_sched(sched_warm, p_ids, True, 256)
                mm_p = sum(1 for a, b in zip(warm_p, cold_out, strict=True) if a != b)

                brc.clear()
                _ = _run_sched(sched_warm, p_ids, True, 8)
                warm_i = _run_sched(sched_warm, p_ids, True, 256)
                mm_i = sum(1 for a, b in zip(warm_i, cold_out, strict=True) if a != b)

                # Prefill final-logit cos/max_diff vs cold
                bt_c, wr_c = rt._build_prefill_pool_tensors([0], 0, len(p_ids), False)
                pool.alloc_blocks("lc", (len(p_ids) + 15) // 16, zero_init=False)
                rt.set_slot_block_table(0, pool.get_request_block_ids("lc"))
                bt_c, wr_c = rt._build_prefill_pool_tensors([0], 0, len(p_ids), False)
                from benchmarks.production.diag_phase30_a1_fp8_kv import _forward_step_with_hooks

                oc = _forward_step_with_hooks(
                    rt, p_ids, 0, bt_c, wr_c, use_pure_fp32_attn=(mode == "cand_b_fp32_accum")
                )
                l_c = oc["logits"]
                rt.clear_slot(0)
                pool.free_request_blocks("lc", record_stream_event=False)

                brc.clear()
                pool.alloc_blocks("ls", (len(alt_seed) + 15) // 16, zero_init=False)
                rt.set_slot_block_table(0, pool.get_request_block_ids("ls"))
                bt_s, wr_s = rt._build_prefill_pool_tensors([0], 0, len(alt_seed), False)
                _ = _forward_step_with_hooks(
                    rt, alt_seed, 0, bt_s, wr_s, use_pure_fp32_attn=(mode == "cand_b_fp32_accum")
                )
                brc.register_completed_blocks(
                    "ls", alt_seed, tenant_id="t0", **ns_kw, include_final_block=True
                )
                rt.clear_slot(0)
                pool.free_request_blocks("ls", record_stream_event=False)
                mlen, _ = brc.match_blocks(
                    p_ids, req_id="lw", tenant_id="t0", **ns_kw, allow_full_prompt=True
                )
                rem_b = ((len(p_ids) + 15) // 16) - (mlen // 16)
                if rem_b > 0:
                    pool.alloc_blocks("lw", rem_b, zero_init=False)
                rt.set_slot_block_table(0, pool.get_request_block_ids("lw"))
                bt_w, wr_w = rt._build_prefill_pool_tensors([0], mlen, len(p_ids) - mlen, False)
                ow = _forward_step_with_hooks(
                    rt,
                    p_ids[mlen:],
                    mlen,
                    bt_w,
                    wr_w,
                    use_pure_fp32_attn=(mode == "cand_b_fp32_accum"),
                )
                l_w = ow["logits"]
                rt.clear_slot(0)
                pool.free_request_blocks("lw", record_stream_event=False)
                brc.clear()

                p_cos = _cos_fp64(l_w, l_c)
                p_diff = float((l_w - l_c).abs().max().item())
                prefill_cos_min = min(prefill_cos_min, p_cos)
                prefill_diff_max = max(prefill_diff_max, p_diff)

                partial_mm_total += mm_p
                ident_mm_total += mm_i
                vs_fp16_cold_mm_total += vs_fp16_mm
                per_prompt_mm.append(
                    {
                        "prompt_id": pid,
                        "partial_mm": mm_p,
                        "ident_mm": mm_i,
                        "vs_fp16_cold_mm": vs_fp16_mm,
                    }
                )

            perf_b16 = _bench_b16_s2048_decode(rt, pool, mode)

        del sched_cold, sched_warm, rt, brc, pool
        _clear_cuda()

        rec = {
            "mode": mode,
            "description": desc,
            "cached_vs_uncached_partial_mm_of_1280": partial_mm_total,
            "cached_vs_uncached_ident_mm_of_1280": ident_mm_total,
            "cached_vs_uncached_total_mm": partial_mm_total + ident_mm_total,
            "match_rate_5x256_pct": round(
                100.0 * (2560 - partial_mm_total - ident_mm_total) / 2560.0, 4
            ),
            "vs_fp16_cold_mm_of_1280": vs_fp16_cold_mm_total,
            "min_prefill_cosine": round(prefill_cos_min, 8),
            "max_prefill_abs_diff": round(prefill_diff_max, 6),
            "bytes_per_tok_qwen": _bytes_per_tok(mode, 2, 64),
            "bytes_per_tok_mistral": _bytes_per_tok(mode, 8, 128),
            "decode_b16_s2048_tok_s": perf_b16["decode_b16_s2048_tok_s"],
            "peak_vram_mb": perf_b16["peak_vram_mb"],
            "eval_path": "Native CUDA Graph" if use_graph else "Eager prototype patch (ungraphed)",
            "gate_0_mm_passed": (partial_mm_total + ident_mm_total) == 0,
            "per_prompt": per_prompt_mm,
        }
        results.append(rec)
        print(
            f"[{mode}] mm={partial_mm_total}+{ident_mm_total} vs_fp16={vs_fp16_cold_mm_total} "
            f"cos={rec['min_prefill_cosine']:.6f} diff={rec['max_prefill_abs_diff']:.4f} "
            f"B/tok={rec['bytes_per_tok_qwen']} tok/s={rec['decode_b16_s2048_tok_s']['median']} "
            f"VRAM={rec['peak_vram_mb']}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = {
        "model": MODEL_ID,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "candidates": results,
    }
    (OUT_DIR / "a1_candidates.json").write_text(
        json.dumps(out_json, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
