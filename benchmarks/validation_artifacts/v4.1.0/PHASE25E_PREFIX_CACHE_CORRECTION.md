# Phase 25E Correction Note: Prefix Caching Claims Superseded

- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **Original Phase 25 Qualified Source SHA:** `e43cda76e830824fd079707644cf47bd3307db66`
- **Status:** `memory_and_prefix.json` (`prefix_cache` subsections) and `memory_and_prefix.md` (`prefix_cache` table) are **SUPERSEDED** by Phase 29A/29B (`phase29/29A_prefix_audit.json`, `phase29/baseline_v500/v500_http_baseline_7runs.json`, and Phase 29B).
- **Retention Rule:** `benchmarks/validation_artifacts/v4.1.0/phase25_qual/memory_and_prefix.json` is retained on disk and explicitly marked `"status": "SUPERSEDED"` rather than deleted.

## What Phase 25E Actually Measured vs. What It Claimed

1. **Single-sequence dense KV cloning (`RadixPrefixCache`), not physical block sharing:**
   Phase 25E (`eval_phase25_qual.py::run_memory_and_prefix_suite`) benchmarked `InferenceEngine` / `NativeFP16ModelRuntime.generate(..., radix_cache=...)`, which stored detached clones of dense `k, v` tensors in `RadixPrefixCache` (`kv_per_layer[l] = (k.detach().clone(), v.detach().clone())`) and copied tensors back into private slot buffers on hit. No physical `DynamicBlockPool` KV blocks were shared across sequences.
2. **Logged `hit_rate: 0.0`:**
   In `memory_and_prefix.json`, `qwen2.5-0.5b.prefix_cache.hit_rate` was recorded as `0.0` because `RadixPrefixCache.clear()` / telemetry accounting did not reflect serving-path hits, and `mistral-7b-v0.1-gptq.prefix_cache` omitted `hit_rate` altogether.
3. **Zero reuse and negative net performance on the shipped HTTP serving path (`v5.0.0` `d14ad846`):**
   As audited in `phase29/29A_prefix_audit.json` and measured in `phase29/baseline_v500/v500_http_baseline_7runs.json`:
   - `ContinuousBatchScheduler` called `RadixPrefixCache` only at full prompt length rounded down to `block_size` (`(len(prompt_ids) // 16) * 16`) rather than per-block prefix chains, yielding **`0/32` prefix hits (`0` saved tokens)** on the shared-prefix HTTP workload (`shared_prefix_workload.json`, diverging after token `1030`).
   - On the cold zero-hit `mixed_length_trace` (`0/48` hits), dense KV cloning in `ContinuousBatchScheduler._insert_prefix_from_slot` degraded throughput by **`-4.24%`**, increased TTFT p50 by **`+18.37%`**, and increased peak allocated VRAM by **`+8.37%` (`+235.85 MB`)** relative to `enable_prefix_cache=False`.
4. **Scope of Valid Retained Data:**
   The `kv_dtypes` (`fp16`, `bf16`, `fp8_e4m3fn` per-token memory footprint and `32/32` greedy token match) rows in `memory_and_prefix.json` remain valid historical Phase 25 records for the standalone dtype storage layout, while all prefix-cache reuse and speedup claims in `memory_and_prefix.{json,md}` and `PHASE25_QUALIFICATION_REPORT.md` line 18 are superseded by Phase 29A/29B.
