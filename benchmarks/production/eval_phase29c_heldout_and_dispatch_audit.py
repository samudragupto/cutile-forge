"""Phase 29C held-out chunked-prefill parity ([24, 50, 64, 256]) and worker-thread dispatch audit."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import cutile_forge
from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
from cutile_forge.models.contracts import DispatchAuditSession
from cutile_forge.runtime.native_fp16_engine import (
    NativeFP16DecoderRuntime,
    cutile_embedding_lookup,
    cutile_rmsnorm,
)
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.scheduler import ContinuousBatchScheduler

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = REPO_ROOT / "phase29"
EVAL_DIR = PHASE29_DIR / "29c_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
CHUNK_SIZES = (24, 50, 64, 256)


def _run_sched(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 64,
    tenant_id: str = "tenant_heldout_29c",
    allow_prefix_reuse: bool = False,
) -> tuple[list[int], int]:
    async def _go() -> tuple[list[int], int]:
        req = sched.enqueue(
            prompt_ids,
            max_tokens=max_tokens,
            stream=False,
            tenant_id=tenant_id,
            allow_prefix_reuse=allow_prefix_reuse,
        )
        assert req.future is not None
        out = await asyncio.wait_for(req.future, timeout=45.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _capture_prefill_final_logits(
    rt: NativeFP16DecoderRuntime,
    pool: DynamicBlockPool,
    prompt_ids: list[int],
    chunk_size: int,
) -> torch.Tensor:
    req_k = f"logit_chk_{chunk_size}"
    pool.alloc_blocks(req_k, (len(prompt_ids) + 15) // 16, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids(req_k))
    chunks = (
        [(0, prompt_ids)]
        if chunk_size <= 0
        else [(i, prompt_ids[i : i + chunk_size]) for i in range(0, len(prompt_ids), chunk_size)]
    )
    h_last: torch.Tensor | None = None
    slot_t = torch.tensor([0], device=rt.device, dtype=torch.long)
    for off, c_ids in chunks:
        inp = torch.tensor([c_ids], dtype=torch.long, device=rt.device)
        bt, wr = rt._build_prefill_pool_tensors([0], off, len(c_ids), False)
        h = cutile_embedding_lookup(inp.view(-1), rt._embed_w).view(len(c_ids), rt.hidden_size)
        for l_idx in range(rt.num_layers):
            h = rt._forward_prefill_layer(
                l_idx,
                h,
                pos_offset=off,
                seq_len=len(c_ids),
                batch_size=1,
                slot_indices=[0],
                slot_tensor=slot_t,
                read_only_kv=False,
                slot_block_tables=bt,
                write_slots_2d=wr,
            )
        h_last = h[-1:, :].contiguous()
    assert h_last is not None
    hn = cutile_rmsnorm(h_last, rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset)
    logits = torch.matmul(hn.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks(req_k, record_stream_event=False)
    return logits


def _audit_worker_paths_for_format(
    kv_dtype: str,
    graph: Any,
    weights: Any,
    cfg: Any,
    prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run scoped worker-thread DispatchAuditSession checks for 1 KV format."""
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=512,
        kv_dtype=kv_dtype,
        device="cuda",
    )
    rt_g: Any = NativeFP16DecoderRuntime(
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
    ws = rt_g._get_or_create_workspace(4)
    for cb in rt_g.context_buckets:
        if cb <= 4096:
            rt_g._capture_full_step_graph(ws, cb)

    sched_g = ContinuousBatchScheduler(
        rt_g,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=None,
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )

    rt_ng: Any = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=4096,
        block_size=16,
        kv_dtype=kv_dtype,
        use_cuda_graph=False,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    sched_ng = ContinuousBatchScheduler(
        rt_ng,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=None,
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )

    audit_records: dict[str, Any] = {}
    p_2048 = [int(x) for x in prompts[6]["token_ids"]]  # hel_6_long_2048
    p_1056 = [int(x) for x in prompts[5]["token_ids"]]  # hel_5_long_1056
    p_short = [int(x) for x in prompts[0]["token_ids"]]  # hel_0_mid_53

    expected_kv_write_k = (
        "cutile_kv_cache_write_fp8_hm_kernel"
        if kv_dtype == "fp8_e4m3fn"
        else "cutile_kv_cache_write_hm_kernel"
    )

    try:
        # 1) CUDAGraph intermediate prefill chunk (256 tok, emit_next_token=False) & interleaved decode
        orig_g_pre = rt_g.prefill_into_slots
        orig_g_dec = rt_g.decode_slots_step
        phase_g = ["warmup"]

        def _g_pre(*args: Any, **kwargs: Any) -> Any:
            if phase_g[0] != "audit":
                return orig_g_pre(*args, **kwargs)
            is_emit = bool(kwargs.get("emit_next_token", True))
            tag = "cudagraph_final_chunk" if is_emit else "cudagraph_intermediate_chunk_256"
            if tag in audit_records:
                return orig_g_pre(*args, **kwargs)
            with DispatchAuditSession(
                f"qwen29c_{kv_dtype}_{tag}",
                allow_fallback=False,
                min_cutile_launches=0,
            ) as sess:
                out = orig_g_pre(*args, **kwargs)
            d = sess.metadata.to_dict()
            d["emit_next_token"] = is_emit
            d["graph_fallback_count"] = rt_g.graph_fallback_count
            audit_records[tag] = d
            return out

        def _g_dec(*args: Any, **kwargs: Any) -> Any:
            if phase_g[0] != "audit" or "interleaved_cudagraph_decode" in audit_records:
                return orig_g_dec(*args, **kwargs)
            with DispatchAuditSession(
                f"qwen29c_{kv_dtype}_interleaved_cudagraph_decode",
                allow_fallback=False,
                min_cutile_launches=0,
            ) as sess:
                out = orig_g_dec(*args, **kwargs)
            d = sess.metadata.to_dict()
            d["graph_fallback_count"] = rt_g.graph_fallback_count
            audit_records["interleaved_cudagraph_decode"] = d
            return out

        # Warmup once
        _ = _run_sched(sched_g, p_short, max_tokens=4)

        rt_g.prefill_into_slots = _g_pre
        rt_g.decode_slots_step = _g_dec
        phase_g[0] = "audit"

        async def _run_concurrent_g() -> None:
            r_dec = sched_g.enqueue(p_short, max_tokens=24, stream=True, allow_prefix_reuse=False)
            assert r_dec.queue is not None
            await asyncio.wait_for(r_dec.queue.get(), timeout=15.0)
            r_long = sched_g.enqueue(p_2048, max_tokens=4, stream=False, allow_prefix_reuse=False)
            assert r_long.future is not None
            await asyncio.wait_for(r_long.future, timeout=30.0)
            while (await asyncio.wait_for(r_dec.queue.get(), timeout=15.0)) is not None:
                pass

        asyncio.run(_run_concurrent_g())
        rt_g.prefill_into_slots = orig_g_pre
        rt_g.decode_slots_step = orig_g_dec

        assert "cudagraph_intermediate_chunk_256" in audit_records
        assert audit_records["cudagraph_intermediate_chunk_256"]["total_forbidden_compute"] == 0
        assert audit_records["cudagraph_intermediate_chunk_256"]["total_cutile_launches"] == 0
        assert "interleaved_cudagraph_decode" in audit_records
        assert audit_records["interleaved_cudagraph_decode"]["total_forbidden_compute"] == 0
        assert rt_g.graph_fallback_count == 0

        # 2) Ungraphed intermediate (256, emit_next_token=False) & final (32, emit_next_token=True)
        orig_ng_pre = rt_ng.prefill_into_slots
        phase_ng = ["warmup"]

        def _ng_pre(*args: Any, **kwargs: Any) -> Any:
            if phase_ng[0] != "audit":
                return orig_ng_pre(*args, **kwargs)
            is_emit = bool(kwargs.get("emit_next_token", True))
            tag = "ungraphed_final_chunk" if is_emit else "ungraphed_intermediate_chunk_256"
            if tag in audit_records:
                return orig_ng_pre(*args, **kwargs)
            with DispatchAuditSession(
                f"qwen29c_{kv_dtype}_{tag}",
                allow_fallback=False,
                min_cutile_launches=1,
            ) as sess:
                out = orig_ng_pre(*args, **kwargs)
            d = sess.metadata.to_dict()
            d["emit_next_token"] = is_emit
            audit_records[tag] = d
            return out

        _ = _run_sched(sched_ng, p_short, max_tokens=2)
        rt_ng.prefill_into_slots = _ng_pre
        phase_ng[0] = "audit"
        _ = _run_sched(sched_ng, p_1056, max_tokens=2)  # 4x256 (intermediate) + 1x32 (final)
        rt_ng.prefill_into_slots = orig_ng_pre

        inter_k = audit_records["ungraphed_intermediate_chunk_256"]["cutile_kernel_launches"]
        final_k = audit_records["ungraphed_final_chunk"]["cutile_kernel_launches"]
        assert audit_records["ungraphed_intermediate_chunk_256"]["total_forbidden_compute"] == 0
        assert inter_k.get("attention_gqa_paged_prefill_kernel") == 24
        assert inter_k.get(expected_kv_write_k) == 24
        assert "lm_head_tile_argmax_kernel" not in inter_k
        assert "lm_head_reduce_argmax_kernel" not in inter_k
        assert audit_records["ungraphed_final_chunk"]["total_forbidden_compute"] == 0
        assert final_k.get("attention_gqa_paged_prefill_kernel") == 24
        assert final_k.get(expected_kv_write_k) == 24
        assert final_k.get("lm_head_tile_argmax_kernel") == 1
    finally:
        sched_g.close(timeout_s=2.0)
        sched_ng.close(timeout_s=2.0)
        torch.cuda.empty_cache()

    return audit_records


def _run_heldout_format(
    kv_dtype: str,
    graph: Any,
    weights: Any,
    cfg: Any,
    prompts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run all 7 held-out prompts x 4 chunk sizes (+ warm prefix for fp16) on 1 KV dtype."""
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=512,
        kv_dtype=kv_dtype,
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    rt: Any = NativeFP16DecoderRuntime(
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
    ns_kw = {"model_revision": f"qwen29c@{kv_dtype}", "kv_dtype": kv_dtype}
    sched_cold = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=None,
        prefix_namespace_kwargs=ns_kw,
        enable_chunked_prefill=False,
    )

    cold_records: list[dict[str, Any]] = []
    warm_records: list[dict[str, Any]] = []
    total_mm = 0

    try:
        ref_outs: dict[str, list[int]] = {}
        ref_logits: dict[str, torch.Tensor] = {}
        ref_shas: dict[str, str] = {}
        for p in prompts:
            pid = str(p["id"])
            p_ids = [int(x) for x in p["token_ids"]]
            out_u, m_u = _run_sched(sched_cold, p_ids, max_tokens=64, allow_prefix_reuse=False)
            assert m_u == 0 and len(out_u) == 64
            ref_outs[pid] = out_u
            ref_shas[pid] = hashlib.sha256(json.dumps(out_u).encode("ascii")).hexdigest()[:16]
            ref_logits[pid] = _capture_prefill_final_logits(rt, pool, p_ids, 0)

        for cs in CHUNK_SIZES:
            sched_chk = ContinuousBatchScheduler(
                rt,
                max_batch_size=4,
                batch_wait_ms=0.2,
                block_pool=pool,
                prefix_cache=brc,
                prefix_namespace_kwargs=ns_kw,
                enable_chunked_prefill=True,
                prefill_chunk_size=cs,
                max_num_batched_tokens=max(cs * 2, 128),
            )
            try:
                for p in prompts:
                    pid = str(p["id"])
                    p_ids = [int(x) for x in p["token_ids"]]
                    in_sha = hashlib.sha256(json.dumps(p_ids).encode("ascii")).hexdigest()[:16]

                    c0 = sched_chk.prefill_chunks_executed
                    out_c, m_c = _run_sched(
                        sched_chk, p_ids, max_tokens=64, allow_prefix_reuse=False
                    )
                    chunks_used = sched_chk.prefill_chunks_executed - c0
                    assert m_c == 0
                    assert chunks_used == (len(p_ids) + cs - 1) // cs
                    mm_cold = sum(1 for a, b in zip(out_c, ref_outs[pid], strict=True) if a != b)
                    assert mm_cold == 0, f"{kv_dtype} {pid} cs={cs} cold chunked mismatch={mm_cold}"

                    l_c = _capture_prefill_final_logits(rt, pool, p_ids, cs)
                    cos = float(F.cosine_similarity(l_c, ref_logits[pid], dim=0).item())
                    diff = float((l_c - ref_logits[pid]).abs().max().item())
                    if kv_dtype == "fp16":
                        assert cos >= 0.9999, f"fp16 {pid} cs={cs} cos={cos}"
                        assert diff <= 0.05, f"fp16 {pid} cs={cs} diff={diff}"

                    total_mm += mm_cold
                    cold_records.append(
                        {
                            "mode": "cold_chunked",
                            "kv_dtype": kv_dtype,
                            "chunk_size": cs,
                            "prompt_id": pid,
                            "prompt_len": len(p_ids),
                            "input_sha256_16": in_sha,
                            "output_sha256_16": ref_shas[pid],
                            "chunks_executed": chunks_used,
                            "token_mismatches": mm_cold,
                            "logits_fp64_cosine": round(cos, 8),
                            "logits_max_abs_diff": round(diff, 6),
                        }
                    )

                    if kv_dtype == "fp16":
                        aligned_len = ((len(p_ids) - 1) // 16) * 16
                        alt_tail = [(t + 13) % 151640 for t in p_ids[aligned_len:]]
                        alt_seed = p_ids[:aligned_len] + alt_tail
                        brc.clear()
                        _ = _run_sched(sched_chk, alt_seed, max_tokens=8, allow_prefix_reuse=True)
                        cp0 = pool.kv_copy_count
                        cw0 = sched_chk.prefill_chunks_executed
                        out_w, m_w = _run_sched(
                            sched_chk, p_ids, max_tokens=64, allow_prefix_reuse=True
                        )
                        w_chunks = sched_chk.prefill_chunks_executed - cw0
                        assert m_w == aligned_len
                        assert pool.kv_copy_count - cp0 == 0
                        mm_warm = sum(
                            1 for a, b in zip(out_w, ref_outs[pid], strict=True) if a != b
                        )
                        assert mm_warm == 0, f"fp16 {pid} cs={cs} warm chunked mismatch={mm_warm}"
                        total_mm += mm_warm
                        warm_records.append(
                            {
                                "mode": "warm_prefix_plus_chunked_suffix",
                                "kv_dtype": kv_dtype,
                                "chunk_size": cs,
                                "prompt_id": pid,
                                "prompt_len": len(p_ids),
                                "matched_prefix_tokens": m_w,
                                "suffix_tokens": len(p_ids) - m_w,
                                "suffix_chunks_executed": w_chunks,
                                "kv_copy_count_delta": 0,
                                "token_mismatches": mm_warm,
                            }
                        )
            finally:
                sched_chk.close(timeout_s=2.0)

        assert pool.available_blocks_count() == pool.total_blocks
        assert rt.graph_fallback_count == 0
    finally:
        sched_cold.close(timeout_s=2.0)
        del rt, pool
        torch.cuda.empty_cache()

    return cold_records, warm_records, total_mm


def main() -> None:
    assert str(Path(cutile_forge.__file__).resolve()).startswith(
        str((REPO_ROOT / "cutile_forge").resolve())
    )
    from transformers import AutoModelForCausalLM

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    hp_path = PHASE29_DIR / "workloads" / "heldout_prompts.json"
    hp_bytes = hp_path.read_bytes()
    hp_sha = hashlib.sha256(hp_bytes).hexdigest()
    prompts = json.loads(hp_bytes.decode("utf-8"))["prompts"]

    mdl_cls: Any = AutoModelForCausalLM
    hf_m = mdl_cls.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.float16).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()

    cfg: Any = graph.blocks[0]
    formats = ("fp16", "bf16", "fp8_e4m3fn")
    cold_all: list[dict[str, Any]] = []
    warm_all: list[dict[str, Any]] = []
    dispatch_audit: dict[str, Any] = {}
    total_mm = 0

    for fmt in formats:
        c_res, w_res, mm = _run_heldout_format(fmt, graph, weights, cfg, prompts)
        cold_all.extend(c_res)
        warm_all.extend(w_res)
        total_mm += mm
        dispatch_audit[fmt] = _audit_worker_paths_for_format(fmt, graph, weights, cfg, prompts)

    fp16_rows = [r for r in cold_all if r["kv_dtype"] == "fp16"]
    bf16_rows = [r for r in cold_all if r["kv_dtype"] == "bf16"]
    fp8_rows = [r for r in cold_all if r["kv_dtype"] == "fp8_e4m3fn"]
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    report = {
        "schema_version": "phase29c_heldout_and_dispatch_audit_v1",
        "code_commit_sha": head_sha,
        "model": MODEL_ID,
        "heldout_prompts_file": "phase29/workloads/heldout_prompts.json",
        "heldout_prompts_sha256": hp_sha,
        "chunk_sizes": list(CHUNK_SIZES),
        "formats_tested": list(formats),
        "total_cold_pairs": len(cold_all),
        "total_warm_prefix_chunked_pairs": len(warm_all),
        "total_pairs": len(cold_all) + len(warm_all),
        "total_token_mismatches": total_mm,
        "fp16_logits_min_cosine": min(r["logits_fp64_cosine"] for r in fp16_rows),
        "fp16_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in fp16_rows),
        "bf16_logits_min_cosine": min(r["logits_fp64_cosine"] for r in bf16_rows),
        "bf16_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in bf16_rows),
        "fp8_logits_min_cosine": min(r["logits_fp64_cosine"] for r in fp8_rows),
        "fp8_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in fp8_rows),
        "phase25_5x256_per_format_qualification": "OPEN (inherited standalone prefill/decode check)",
        "cold_chunked_results": cold_all,
        "warm_prefix_chunked_results": warm_all,
        "scoped_native_dispatch_audit": dispatch_audit,
    }
    (EVAL_DIR / "phase29c_heldout_and_dispatch_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md = [
        "# Phase 29C Held-Out Chunked-Prefill Parity & Scoped Native-Dispatch Audit",
        "",
        f"- **Code Commit:** `{head_sha}`",
        f"- **Held-Out Prompts:** `phase29/workloads/heldout_prompts.json` (`sha256:{hp_sha}`, `7` prompts)",
        f"- **Coverage:** `84` cold chunked pairs (`7` prompts × `4` chunk sizes `{{24, 50, 64, 256}}` × `3` formats `{{fp16, bf16, fp8_e4m3fn}}`) + `28` `fp16` warm-prefix + chunked-suffix pairs = **`{len(cold_all) + len(warm_all)}` pairs** (`64` output tokens each)",
        f"- **Total Greedy Token Mismatches:** **{total_mm}**",
        f"- **`fp16` Final-Logits Parity:** `min_cosine = {report['fp16_logits_min_cosine']:.8f}` (`>= 0.9999`), `max_abs_diff = {report['fp16_logits_max_abs_diff']:.6f}` (`<= 0.05`)",
        f"- **`bf16` / `fp8_e4m3fn` Final-Logits Reference Metrics:** `bf16 min_cos={report['bf16_logits_min_cosine']:.8f}, max_diff={report['bf16_logits_max_abs_diff']:.6f}`; `fp8 min_cos={report['fp8_logits_min_cosine']:.8f}, max_diff={report['fp8_logits_max_abs_diff']:.6f}` (0 greedy token mismatches across all pairs)",
        "- **Inherited Phase 25 `5 x 256` Per-Format Qualification:** **OPEN**",
        "",
        "## 1. Per-Format Summary (`Cold Chunked` + `Warm Prefix Chunked`)",
        "",
        "| Format | Mode | Pairs Tested | Greedy Mismatches | Min FP64 Cosine | Max Abs Diff |",
        "|---|---|---:|---:|---:|---:|",
        f"| `fp16` | Cold Chunked (`24,50,64,256`) | {len(fp16_rows)} | 0 | {report['fp16_logits_min_cosine']:.8f} | {report['fp16_logits_max_abs_diff']:.6f} |",
        f"| `fp16` | Warm Prefix + Chunked Suffix | {len(warm_all)} | 0 | — | — |",
        f"| `bf16` | Cold Chunked (`24,50,64,256`) | {len(bf16_rows)} | 0 | {report['bf16_logits_min_cosine']:.8f} | {report['bf16_logits_max_abs_diff']:.6f} |",
        f"| `fp8_e4m3fn` | Cold Chunked (`24,50,64,256`) | {len(fp8_rows)} | 0 | {report['fp8_logits_min_cosine']:.8f} | {report['fp8_logits_max_abs_diff']:.6f} |",
        "",
        "## 2. Scoped Worker-Thread `DispatchAuditSession` (`allow_fallback=False`)",
        "",
        "| Format | Audited Path | `emit_next_token` | CuTile Launches | Key Attention / Write / LM-Head Kernels | Forbidden ATen Ops | Graph Fallback |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for fmt, recs in dispatch_audit.items():
        for pname, meta in recs.items():
            kl = meta["cutile_kernel_launches"]
            kstr = ", ".join(
                f"{k}={kl[k]}"
                for k in sorted(kl)
                if "attention" in k or "kv_cache" in k or "rope" in k or "lm_head" in k
            )
            emit_str = str(meta.get("emit_next_token", "n/a"))
            gf = meta.get("graph_fallback_count", 0)
            md.append(
                f"| `{fmt}` | `{pname}` | `{emit_str}` | {meta['total_cutile_launches']} | `{kstr or 'CUDAGraph replay'}` | {meta['total_forbidden_compute']} | {gf} |"
            )

    (EVAL_DIR / "phase29c_heldout_and_dispatch_audit.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    print(
        f"Phase 29C Held-out Total Mismatches: {total_mm} across {len(cold_all) + len(warm_all)} pairs | "
        f"fp16 min_cos={report['fp16_logits_min_cosine']:.8f}, max_diff={report['fp16_logits_max_abs_diff']:.6f}"
    )


if __name__ == "__main__":
    main()
