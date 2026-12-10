"""Phase 29G Item 1: Held-Out 5 x 256 Cached vs. Uncached Parity per KV Format (`fp16`, `bf16`, `fp8_e4m3fn`)."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = ROOT / "phase29"
OUT_DIR = PHASE29_DIR / "29g_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
EVALUATED_KERNEL_COMMIT = "76df6560e64db8909a913fef3c96683684d06a10"
TARGET_PROMPT_IDS = [
    "hel_0_mid_53",
    "hel_1_exact_64",
    "hel_2_mid_137",
    "hel_3_exact_256",
    "hel_4_mid_311",
]
FORMATS = ("fp16", "bf16", "fp8_e4m3fn")
MAX_NEW_TOKENS = 256


def _git_rev(spec: str) -> str:
    return subprocess.check_output(["git", "rev-parse", spec], cwd=ROOT, text=True).strip()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _run_sched(
    sched: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int = MAX_NEW_TOKENS,
    tenant_id: str = "tenant_heldout",
    allow_prefix_reuse: bool = True,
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
        out = await asyncio.wait_for(req.future, timeout=120.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _capture_prefill_final_logits(
    rt: Any,
    pool: Any,
    brc: Any,
    prompt_ids: list[int],
    aligned_len: int,
    alt_seed_ids: list[int],
    kv_dtype: str,
) -> tuple[float, float]:
    from cutile_forge.kernels.embedding_lmhead import cutile_embedding_lookup
    from cutile_forge.kernels.rmsnorm import cutile_rmsnorm

    device = rt.device
    brc.clear()

    # 1. Cold full prefill into slot 0
    pool.alloc_blocks("logit_cold", (len(prompt_ids) + 15) // 16, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_cold"))
    ids_full = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    bt_cold, wr_cold = rt._build_prefill_pool_tensors([0], 0, len(prompt_ids), False)
    h_c = cutile_embedding_lookup(ids_full.view(-1), rt._embed_w).view(
        len(prompt_ids), rt.hidden_size
    )
    for l_idx in range(rt.num_layers):
        h_c = rt._forward_prefill_layer(
            l_idx,
            h_c,
            pos_offset=0,
            seq_len=len(prompt_ids),
            batch_size=1,
            slot_indices=[0],
            read_only_kv=False,
            slot_block_tables=bt_cold,
            write_slots_2d=wr_cold,
        )
    hn_c = cutile_rmsnorm(
        h_c[-1:, :].contiguous(), rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
    )
    logits_cold = torch.matmul(hn_c.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks("logit_cold", record_stream_event=False)

    # 2. Seed shared prefix, then warm suffix prefill
    n_seed_blks = (len(alt_seed_ids) + 15) // 16
    pool.alloc_blocks("logit_seed", n_seed_blks, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_seed"))
    _ = rt.prefill_into_slots([0], torch.tensor([alt_seed_ids], dtype=torch.long, device=device))
    brc.register_completed_blocks(
        "logit_seed",
        alt_seed_ids,
        tenant_id="tenant_heldout",
        model_revision=f"qwen@{kv_dtype}",
        kv_dtype=kv_dtype,
        include_final_block=True,
    )
    rt.clear_slot(0)
    pool.free_request_blocks("logit_seed", record_stream_event=False)

    mlen, _ = brc.match_blocks(
        prompt_ids,
        req_id="logit_warm",
        tenant_id="tenant_heldout",
        model_revision=f"qwen@{kv_dtype}",
        kv_dtype=kv_dtype,
        allow_full_prompt=True,
    )
    assert mlen == aligned_len
    rem_blks = ((len(prompt_ids) + 15) // 16) - (mlen // 16)
    if rem_blks > 0:
        pool.alloc_blocks("logit_warm", rem_blks, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_warm"))
    suffix = prompt_ids[mlen:]
    ids_suf = torch.tensor([suffix], dtype=torch.long, device=device)
    bt_w, wr_w = rt._build_prefill_pool_tensors([0], mlen, len(suffix), False)
    h_w = cutile_embedding_lookup(ids_suf.view(-1), rt._embed_w).view(len(suffix), rt.hidden_size)
    for l_idx in range(rt.num_layers):
        h_w = rt._forward_prefill_layer(
            l_idx,
            h_w,
            pos_offset=mlen,
            seq_len=len(suffix),
            batch_size=1,
            slot_indices=[0],
            read_only_kv=False,
            slot_block_tables=bt_w,
            write_slots_2d=wr_w,
        )
    hn_w = cutile_rmsnorm(
        h_w[-1:, :].contiguous(), rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
    )
    logits_warm = torch.matmul(hn_w.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks("logit_warm", record_stream_event=False)
    brc.clear()

    cos = float(F.cosine_similarity(logits_warm, logits_cold, dim=0).item())
    max_diff = float((logits_warm - logits_cold).abs().max().item())
    return round(cos, 8), round(max_diff, 6)


def _run_format(
    kv_dtype: str, graph: Any, weights: Any, cfg: Any, prompts: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
    from cutile_forge.server.scheduler import ContinuousBatchScheduler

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
    telem_cold: dict[str, Any] = {}
    telem_warm: dict[str, Any] = {}
    ns_kw = {"model_revision": f"qwen@{kv_dtype}", "kv_dtype": kv_dtype}
    sched_cold = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telem_cold,
        block_pool=pool,
        prefix_cache=None,
        prefix_namespace_kwargs=ns_kw,
    )
    sched_warm = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telem_warm,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs=ns_kw,
    )

    _ = _run_sched(sched_warm, [1, 2, 3], max_tokens=4, allow_prefix_reuse=False)
    brc.clear()

    rows: list[dict[str, Any]] = []
    partial_mm_total = 0
    ident_mm_total = 0

    for p in prompts:
        pid = str(p["id"])
        p_ids = [int(x) for x in p["token_ids"]]
        p_sha = hashlib.sha256(json.dumps(p_ids).encode("ascii")).hexdigest()[:16]
        aligned_len = ((len(p_ids) - 1) // 16) * 16
        alt_tail = [(t + 13) % 151640 for t in p_ids[aligned_len:]]
        alt_seed = p_ids[:aligned_len] + alt_tail

        # 1. Cold uncached 256-token greedy generation
        cold_out, cold_m = _run_sched(
            sched_cold, p_ids, max_tokens=MAX_NEW_TOKENS, allow_prefix_reuse=False
        )
        assert cold_m == 0
        assert len(cold_out) == MAX_NEW_TOKENS, f"{kv_dtype} {pid}: got {len(cold_out)} tokens"
        cold_sha = hashlib.sha256(json.dumps(cold_out).encode("ascii")).hexdigest()[:16]

        # 2. Partial shared-block warm hit (256 greedy tokens)
        brc.clear()
        _, m_seed = _run_sched(sched_warm, alt_seed, max_tokens=8, allow_prefix_reuse=True)
        assert m_seed == 0
        c_copy0 = pool.kv_copy_count
        c_shared0 = pool.blocks_shared
        warm_partial_out, wp_m = _run_sched(
            sched_warm, p_ids, max_tokens=MAX_NEW_TOKENS, allow_prefix_reuse=True
        )
        assert wp_m == aligned_len
        assert len(warm_partial_out) == MAX_NEW_TOKENS
        mm_partial = sum(1 for a, b in zip(warm_partial_out, cold_out, strict=True) if a != b)
        kv_copy_partial = int(pool.kv_copy_count - c_copy0)
        blocks_shared_partial = int(pool.blocks_shared - c_shared0)
        partial_mm_total += mm_partial

        # 3. Identical prompt warm hit (256 greedy tokens)
        brc.clear()
        _, _ = _run_sched(sched_warm, p_ids, max_tokens=8, allow_prefix_reuse=True)
        c_copy1 = pool.kv_copy_count
        mut0 = pool.shared_page_mutation_bytes
        dbl0 = sched_warm.double_cache_advance_count
        warm_ident_out, wi_m = _run_sched(
            sched_warm, p_ids, max_tokens=MAX_NEW_TOKENS, allow_prefix_reuse=True
        )
        expected_ident_match = (len(p_ids) // 16) * 16
        assert wi_m == expected_ident_match
        assert len(warm_ident_out) == MAX_NEW_TOKENS
        mm_ident = sum(1 for a, b in zip(warm_ident_out, cold_out, strict=True) if a != b)
        kv_copy_ident = int(pool.kv_copy_count - c_copy1)
        mut_delta = int(pool.shared_page_mutation_bytes - mut0)
        dbl_delta = int(sched_warm.double_cache_advance_count - dbl0)
        ident_mm_total += mm_ident

        cos_fp64, diff_abs = _capture_prefill_final_logits(
            rt, pool, brc, p_ids, aligned_len, alt_seed, kv_dtype
        )

        rows.append(
            {
                "kv_dtype": kv_dtype,
                "prompt_id": pid,
                "prompt_len": len(p_ids),
                "input_sha256_16": p_sha,
                "output_tokens": MAX_NEW_TOKENS,
                "cold_output_sha256_16": cold_sha,
                "partial_hit_tokens": wp_m,
                "partial_hit_blocks": wp_m // 16,
                "partial_blocks_shared": blocks_shared_partial,
                "partial_token_mismatches": mm_partial,
                "partial_kv_copy_count_delta": kv_copy_partial,
                "identical_hit_tokens": wi_m,
                "identical_hit_blocks": wi_m // 16,
                "identical_read_only_1tok_path": (len(p_ids) % 16 == 0),
                "identical_token_mismatches": mm_ident,
                "identical_kv_copy_count_delta": kv_copy_ident,
                "identical_shared_page_mutation_bytes_delta": mut_delta,
                "identical_double_cache_advance_count_delta": dbl_delta,
                "prefill_logits_fp64_cosine": cos_fp64,
                "prefill_logits_max_abs_diff": diff_abs,
                "comparator": "== 0",
                "passed": (
                    mm_partial == 0
                    and mm_ident == 0
                    and kv_copy_partial == 0
                    and kv_copy_ident == 0
                    and mut_delta == 0
                    and dbl_delta == 0
                ),
            }
        )

    del sched_cold, sched_warm, rt, brc, pool
    _clear_cuda()

    summary = {
        "kv_dtype": kv_dtype,
        "prompts_tested": len(prompts),
        "tokens_per_prompt": MAX_NEW_TOKENS,
        "total_tokens_per_mode": len(prompts) * MAX_NEW_TOKENS,
        "partial_token_mismatches_total": partial_mm_total,
        "identical_token_mismatches_total": ident_mm_total,
        "total_mismatches": partial_mm_total + ident_mm_total,
        "min_prefill_cos": min(r["prefill_logits_fp64_cosine"] for r in rows),
        "max_prefill_abs_diff": max(r["prefill_logits_max_abs_diff"] for r in rows),
        "comparator": "== 0",
        "threshold": 0,
        "passed": (partial_mm_total + ident_mm_total) == 0 and all(r["passed"] for r in rows),
    }
    return rows, summary


def main() -> None:
    from transformers import AutoModelForCausalLM

    import cutile_forge
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    mod_path = Path(cutile_forge.__file__).resolve()
    expected_prefix = (ROOT / "cutile_forge").resolve()
    if not str(mod_path).startswith(str(expected_prefix)):
        raise RuntimeError(f"Wrong cutile_forge imported: {mod_path}")

    head_sha = _git_rev("HEAD")
    tree_sha = _git_rev("HEAD:cutile_forge")
    expected_tree_sha = _git_rev(f"{EVALUATED_KERNEL_COMMIT}:cutile_forge")
    if tree_sha != expected_tree_sha:
        raise RuntimeError(f"cutile_forge tree SHA {tree_sha} != {expected_tree_sha}")

    hp_path = PHASE29_DIR / "workloads" / "heldout_prompts.json"
    hp_bytes = hp_path.read_bytes()
    hp_sha = hashlib.sha256(hp_bytes).hexdigest()
    hp_data = json.loads(hp_bytes.decode("utf-8"))
    by_id = {str(p["id"]): p for p in hp_data["prompts"]}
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

    all_rows: list[dict[str, Any]] = []
    format_summaries: list[dict[str, Any]] = []
    for kv_dtype in FORMATS:
        rows, summ = _run_format(kv_dtype, graph, weights, cfg, prompts)
        all_rows.extend(rows)
        format_summaries.append(summ)

    del weights, graph
    _clear_cuda()

    all_passed = all(s["passed"] for s in format_summaries)
    report = {
        "schema_version": "phase29g_heldout_5x256_per_format_v1",
        "imported_cutile_forge_file": str(mod_path),
        "commit": head_sha,
        "cutile_forge_tree": tree_sha,
        "evaluated_kernel_commit": EVALUATED_KERNEL_COMMIT,
        "model": MODEL_ID,
        "heldout_prompts_file": "phase29/workloads/heldout_prompts.json",
        "heldout_prompts_sha256": hp_sha,
        "prompt_ids": TARGET_PROMPT_IDS,
        "tokens_per_prompt": MAX_NEW_TOKENS,
        "all_passed": all_passed,
        "format_gates": format_summaries,
        "per_prompt_results": all_rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "heldout_5x256_per_format.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Phase 29G Held-Out 5 x 256 Cached vs. Uncached Parity per KV Format",
        "",
        f"- **Imported module:** `{report['imported_cutile_forge_file']}`",
        f"- **Commit / `cutile_forge` tree:** `{head_sha}` / `{tree_sha}` (`== 76df656`)",
        f"- **Model:** `{MODEL_ID}` via `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache`",
        f"- **Held-Out Manifest:** `phase29/workloads/heldout_prompts.json` (`sha256:{hp_sha}`, first `5` prompts x `{MAX_NEW_TOKENS}` tokens)",
        f"- **Overall Gate Verdict:** **{'PASS' if all_passed else 'FAIL'}** (closes inherited Phase 25 `5 x 256` per-format gate)",
        "",
        "## 1. Per-Format Gate Summary (`total_mismatches == 0`)",
        "",
        "| KV Format | Prompts x Tokens | Partial Mismatches | Identical Mismatches | Total Mismatches | Min Prefill Cos (FP64) | Max Prefill Diff | Gate Comparator | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in format_summaries:
        verdict = "PASS" if s["passed"] else "FAIL"
        md.append(
            f"| `{s['kv_dtype']}` | {s['prompts_tested']} x {s['tokens_per_prompt']} ({s['total_tokens_per_mode']}) | "
            f"{s['partial_token_mismatches_total']} | {s['identical_token_mismatches_total']} | "
            f"{s['total_mismatches']} | {s['min_prefill_cos']:.8f} | {s['max_prefill_abs_diff']:.6f} | "
            f"`== 0` | **{verdict}** |"
        )

    md.extend(
        [
            "",
            "## 2. Per-Prompt Raw Results",
            "",
            "| Format | Prompt ID | Len | Input SHA-16 | Cold SHA-16 | Partial Hit (tok/blk) | Partial MM | Identical Hit (tok/blk) | Read-Only 1-Tok | Identical MM | `kv_copy` | Cos (FP64) | Max Diff | Pass |",
            "|---|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in all_rows:
        md.append(
            f"| `{r['kv_dtype']}` | `{r['prompt_id']}` | {r['prompt_len']} | `{r['input_sha256_16']}` | "
            f"`{r['cold_output_sha256_16']}` | {r['partial_hit_tokens']} / {r['partial_hit_blocks']} | "
            f"{r['partial_token_mismatches']} | {r['identical_hit_tokens']} / {r['identical_hit_blocks']} | "
            f"`{r['identical_read_only_1tok_path']}` | {r['identical_token_mismatches']} | "
            f"{r['partial_kv_copy_count_delta'] + r['identical_kv_copy_count_delta']} | "
            f"{r['prefill_logits_fp64_cosine']:.8f} | {r['prefill_logits_max_abs_diff']:.6f} | "
            f"**{'PASS' if r['passed'] else 'FAIL'}** |"
        )

    md_path = OUT_DIR / "heldout_5x256_per_format.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "report": str(json_path)}, indent=2))


if __name__ == "__main__":
    main()
