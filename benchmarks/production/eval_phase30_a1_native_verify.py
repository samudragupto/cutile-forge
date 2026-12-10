"""Phase 30 A1 Native Verification: 5x256 FP8 parity, CUDA-graphed B=16 S_kv=2048 tok/s & isolated VRAM."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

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


def _isolated_b16_s2048_worker(kv_dtype: str) -> None:
    """Measure B=16, S_kv=2048 native CUDA-graphed decode tok/s & isolated peak VRAM."""
    from transformers import AutoModelForCausalLM

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool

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

    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=2560,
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
        max_batch_size=16,
        enable_prefix_cache=True,
        block_pool=pool,
    )

    bsz = 16
    s_kv = 2048
    n_blks = s_kv // 16
    slots = list(range(bsz))
    for b in slots:
        req_id = f"b16_{b}"
        pool.alloc_blocks(req_id, n_blks, zero_init=False)
        rt.set_slot_block_table(b, pool.get_request_block_ids(req_id))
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
    # Warmup (triggers CUDA Graph capture at B=16)
    for step in range(4):
        rt.decode_slots_step(slots, toks, [pos_start + step] * bsz)
    torch.cuda.synchronize()
    tok_s_runs: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for step in range(16):
            rt.decode_slots_step(slots, toks, [pos_start + (step % 15)] * bsz)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s_runs.append((16 * bsz) / dt)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    for b in slots:
        rt.clear_slot(b)
        pool.free_request_blocks(f"b16_{b}", record_stream_event=False)
    print(
        json.dumps(
            {
                "kv_dtype": kv_dtype,
                "decode_b16_s2048_tok_s": _ci95_n5(tok_s_runs, dec=2),
                "peak_vram_mb": peak_vram_mb,
            }
        )
    )


def _run_isolated_b16_bench(kv_dtype: str) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, __file__, "--b16-worker", kv_dtype],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    return dict(json.loads(last_line))


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--b16-worker":
        _isolated_b16_s2048_worker(sys.argv[2])
        return

    from transformers import AutoModelForCausalLM

    from benchmarks.production.diag_phase30_a1_fp8_kv import _forward_step_with_hooks
    from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool, NativePagedKVCache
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

    def _run_sched(sched: Any, pids: list[int], allow: bool, max_tok: int = 256) -> list[int]:
        async def _go() -> list[int]:
            r = sched.enqueue(
                pids, max_tokens=max_tok, stream=False, tenant_id="t0", allow_prefix_reuse=allow
            )
            assert r.future is not None
            return list(await asyncio.wait_for(r.future, timeout=180.0))

        return asyncio.run(_go())

    fp16_cold_by_prompt: dict[str, list[int]] = {}
    fp16_cold_logits_by_prompt: dict[str, torch.Tensor] = {}
    parity_rows: list[dict[str, Any]] = []

    for kv_dtype in ("fp16", "fp8_e4m3fn"):
        pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim),
            block_size=16,
            num_blocks=2560,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        brc = BlockRadixPrefixCache(pool)
        rt = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=4096,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=16,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        ns_kw = {"model_revision": f"qwen_native@{kv_dtype}", "kv_dtype": kv_dtype}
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
        _ = _run_sched(sched_warm, [1, 2, 3], False, 4)
        brc.clear()

        partial_mm_total = 0
        ident_mm_total = 0
        vs_fp16_cold_mm_total = 0
        warm_vs_cold_cos_min = 1.0
        warm_vs_cold_diff_max = 0.0
        vs_fp16_cos_min = 1.0
        vs_fp16_diff_max = 0.0
        per_prompt: list[dict[str, Any]] = []

        for p in prompts:
            pid = str(p["id"])
            p_ids = [int(x) for x in p["token_ids"]]
            aligned_len = ((len(p_ids) - 1) // 16) * 16
            alt_seed = p_ids[:aligned_len] + [(t + 13) % 151640 for t in p_ids[aligned_len:]]

            cold_out = _run_sched(sched_cold, p_ids, False, 256)
            if kv_dtype == "fp16":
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

            # Prefill final-logit cos/max_diff via native kernels + real per-(head,token) scales
            pool.alloc_blocks("lc", (len(p_ids) + 15) // 16, zero_init=False)
            rt.set_slot_block_table(0, pool.get_request_block_ids("lc"))
            bt_c, wr_c = rt._build_prefill_pool_tensors([0], 0, len(p_ids), False)
            l_c = _forward_step_with_hooks(rt, p_ids, 0, bt_c, wr_c)["logits"].detach()
            if kv_dtype == "fp16":
                fp16_cold_logits_by_prompt[pid] = l_c.clone()
            rt.clear_slot(0)
            pool.free_request_blocks("lc", record_stream_event=False)

            brc.clear()
            pool.alloc_blocks("ls", (len(alt_seed) + 15) // 16, zero_init=False)
            rt.set_slot_block_table(0, pool.get_request_block_ids("ls"))
            bt_s, wr_s = rt._build_prefill_pool_tensors([0], 0, len(alt_seed), False)
            _ = _forward_step_with_hooks(rt, alt_seed, 0, bt_s, wr_s)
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
            l_w = _forward_step_with_hooks(rt, p_ids[mlen:], mlen, bt_w, wr_w)["logits"].detach()
            rt.clear_slot(0)
            pool.free_request_blocks("lw", record_stream_event=False)
            brc.clear()

            wc_cos = _cos_fp64(l_w, l_c)
            wc_diff = float((l_w - l_c).abs().max().item())
            fp16_cos = _cos_fp64(l_c, fp16_cold_logits_by_prompt[pid])
            fp16_diff = float((l_c - fp16_cold_logits_by_prompt[pid]).abs().max().item())

            warm_vs_cold_cos_min = min(warm_vs_cold_cos_min, wc_cos)
            warm_vs_cold_diff_max = max(warm_vs_cold_diff_max, wc_diff)
            vs_fp16_cos_min = min(vs_fp16_cos_min, fp16_cos)
            vs_fp16_diff_max = max(vs_fp16_diff_max, fp16_diff)

            partial_mm_total += mm_p
            ident_mm_total += mm_i
            vs_fp16_cold_mm_total += vs_fp16_mm
            per_prompt.append(
                {
                    "prompt_id": pid,
                    "partial_mm": mm_p,
                    "ident_mm": mm_i,
                    "vs_fp16_cold_mm": vs_fp16_mm,
                    "warm_vs_cold_prefill_cos": round(wc_cos, 8),
                    "warm_vs_cold_prefill_diff": round(wc_diff, 6),
                    "vs_fp16_prefill_cos": round(fp16_cos, 8),
                    "vs_fp16_prefill_diff": round(fp16_diff, 6),
                }
            )

        qwen_bpt = round(pool.bytes_per_block_per_layer / 16.0, 2)
        mistral_pool = DynamicBlockPool(
            num_layers=1,
            num_kv_heads=8,
            head_dim=128,
            block_size=16,
            num_blocks=2,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        mistral_bpt = round(mistral_pool.bytes_per_block_per_layer / 16.0, 2)
        del mistral_pool, sched_cold, sched_warm, rt, brc, pool
        _clear_cuda()

        parity_rows.append(
            {
                "kv_dtype": kv_dtype,
                "use_cuda_graph": True,
                "cached_vs_uncached_partial_mm_of_1280": partial_mm_total,
                "cached_vs_uncached_ident_mm_of_1280": ident_mm_total,
                "cached_vs_uncached_total_mm": partial_mm_total + ident_mm_total,
                "match_rate_5x256_pct": round(
                    100.0 * (2560 - partial_mm_total - ident_mm_total) / 2560.0, 4
                ),
                "vs_fp16_cold_mm_of_1280": vs_fp16_cold_mm_total,
                "warm_vs_cold_prefill_cos_min": round(warm_vs_cold_cos_min, 8),
                "warm_vs_cold_prefill_diff_max": round(warm_vs_cold_diff_max, 6),
                "vs_fp16_prefill_cos_min": round(vs_fp16_cos_min, 8),
                "vs_fp16_prefill_diff_max": round(vs_fp16_diff_max, 6),
                "dynamic_pool_bytes_per_tok_qwen": qwen_bpt,
                "dynamic_pool_bytes_per_tok_mistral": mistral_bpt,
                "gate_0_mm_passed": (partial_mm_total + ident_mm_total) == 0,
                "per_prompt": per_prompt,
            }
        )

    del weights, graph
    _clear_cuda()

    legacy_kv8 = NativePagedKVCache(
        32, 8, 128, block_size=16, max_seq_len=128, kv_dtype="fp8_e4m3fn", device="cuda"
    )
    legacy_bpt = legacy_kv8.bytes_per_token()
    del legacy_kv8
    _clear_cuda()

    b16_fp16 = _run_isolated_b16_bench("fp16")
    b16_fp8 = _run_isolated_b16_bench("fp8_e4m3fn")

    out = {
        "model": MODEL_ID,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "parity": parity_rows,
        "b16_s2048_isolated": {"fp16": b16_fp16, "fp8_e4m3fn": b16_fp8},
        "native_paged_kv_cache_fp8_bytes_per_token_mistral": legacy_bpt,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "a1_native_verify.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
