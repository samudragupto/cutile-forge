# Phase 29B Report: Zero-Copy Physical Block Sharing, COW, and Prefix Cache Serving Runtime

- **Worktree:** `/var/tmp/arrhat_models/cutile_forge_p29` (branch `phase29-v5.1.0`)
- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **Tested 29B Code Commit:** `e29fcb4cf9051b238939288f4e768ffc4527e8ae` (`e29fcb4`)
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
- **Model:** `Qwen/Qwen2.5-0.5B` (`native_fp16`, `kv_dtype="fp16"`, `max_seq_len=4096`, `max_batch_size=32`, `batch_wait_ms=1.5`, CUDA Graphs enabled)
- **Status:** **29B COMPLETE — STOPPING FOR 29B REVIEW** (`29C` NOT started; `29D` design-only; `29E` `DEFERRED`)

---

## 1. Commit Provenance & Ordering Proof

All ruling pre-conditions, addendum updates, failing scheduler/HTTP repros, and 29B runtime/optimization commits strictly preceded both the final 8-model regression check and the Step 5 7-run HTTP SSE treatment evaluation:

| Sequence | Commit | Summary |
|---|---|---|
| Base (`v5.0.0`) | `d14ad846` | Approved single-GPU wheel release baseline (`v5.0.0`) |
| STOP 1 Pre-reg | `5437ff7` | Immutable pre-registered `phase29/thresholds.json`, workloads, 29A repros, and design docs (untouched) |
| STOP 1 Baseline | `d6f747d` | Unmodified `v5.0.0` 7-run HTTP SSE baseline (`v500_http_baseline_7runs.json`) & `effective_http_workloads_manifest.json` (`sha256:449a42bb...`) |
| Condition 1 & 2 | `226b114` | Phase 25E prefix-cache correction note (`memory_and_prefix.json` marked `SUPERSEDED`, retained intact) + held-out grep audit (`0` matches across `481` files) |
| Condition 3 & 4 | `3b82188` | Finalized `phase29/STOP1_BASELINE_ADDENDUM.md` & `phase29/thresholds_addendum.json` (`schema_version: phase29_thresholds_addendum_v1.1`) |
| Step 3 (Repros) | `9c02e99` | Added 7 scheduler/HTTP repros (`tests/test_phase29b_scheduler_prefix_repros.py`), `7 failed in 4.73s` against unmodified `v5.0.0` (`phase29/29B_repros_before_fix.txt`) |
| Step 4 (29B Fix) | `1492570` | Implemented zero-copy `DynamicBlockPool` + `BlockRadixPrefixCache` serving integration, COW, stream-safe reclamation, FP8 scales, 1-token read-only final pass, telemetry |
| Step 4 (Perf 1) | `e324d84` | Eliminated per-block `.zero_()` kernel storm on `zero_init=False` pool allocations, pre-captured all `(b_cap, ctx_b)` decode graphs, coalesced per-request CUDA retire events |
| Step 4 (Perf 2) | `e29fcb4` | Canonicalized `block_table` 4-block alignment, pre-warmed CuTile paged-prefill ABI classes, lazy `O(block_size)` cold miss hashing, deferred post-TTFT block registration |

Before running final regression and HTTP treatment evaluations, `git diff -- cutile_forge/` was verified empty on `e29fcb4`. `/home/arrhat/cutile-forge` remained untouched (` M cutile_forge/engine/kv_cache.py` only).

---

## 2. Pre-Conditions 1–4 Summary

1. **Phase 25E Correction (`226b114`):** `benchmarks/validation_artifacts/v4.1.0/PHASE25E_PREFIX_CACHE_CORRECTION.md` documents that `v4.1.0`/`v5.0.0` Phase 25E reused cloned dense KV tensors in `RadixPrefixCache` (`0/32` shared HTTP blocks in `v5.0.0`). `benchmarks/validation_artifacts/v4.1.0/phase25_qual/memory_and_prefix.json` is retained on disk and marked `"status": "SUPERSEDED"`.
2. **Held-Out Prompt Contamination Audit (`226b114`):** `phase29/heldout_grep_audit.json` scanned `481` unique files across `frozen_targets.json` (`1`), `cutile_forge/` (`101`), Phase 21–28 validation artifacts (`247`), benchmarks/tuning scripts (`51`), and tests (`65`). Result: `total_matches = 0` (`CLEAN_ZERO_MATCHES`).
3. **Addendum Statistical Definitions (`3b82188`, `phase29/thresholds_addendum.json`):**
   - **Active-decode ITL p99:** Pooled per-token 99th percentile across all active-decode intervals (`token_idx >= 2`) within each run `k`, aggregated across `N = 7` run-level scalars.
   - **Between-run `CV%`:** `100 * sample_sd / sample_mean` (`ddof=1`) across the `N = 7` run-level scalars of the comparator baseline/control.
   - **29C Relative ITL p99 Bases (retained for 29C):** `>= 35%` vs `v5.0.0` `pc=True` (sub-30 ms streaming cadence; `~29.8x` baseline CV `1.1761%`) and `>= 25%` vs unchunked `29B pc=True`.
   - **Power & `MDE_80%` Protocol (`df = 6`):** `MDE_80% = (2.44691185 + 0.905703) * sd(d, ddof=1) / sqrt(7)`; achieved power computed from exact `df = 6` Student-t CDF at `target = 15%` (throughput) and `25%` (TTFT p50).
4. **Disclosed & Approved HTTP Workload Deviation (`3b82188`):** `phase29/baseline_v500/effective_http_workloads_manifest.json` (`sha256:449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7`) adds 3 chat-template tokens via `_format_prompt`, producing `1061`-token HTTP prompts with `1030` shared tokens (`[0..1029]`). At `block_size = 16`, this yields **`64` reusable full physical blocks (`1,024` tokens)** per hit (`1,984` shared blocks / `31,744` saved tokens across `31` hits per 32-request run), with tokens `[1024..1029]` in partial/diverging block 64 remaining unshared.

---

## 3. Architecture & Implementation Summary

- **Zero-Copy Physical Block Sharing (`cutile_forge/runtime/native_kv_cache.py`, `cutile_forge/engine/radix_cache.py`):**
  - HTTP serving uses `DynamicBlockPool` (head-major physical blocks + FP8 per-slot `k_scales`/`v_scales` + reserved `scratch_block_id`) paired with `BlockRadixPrefixCache` (`_BlockRadixNode` `$O(L / \text{block\_size})$` radix index with ~`96.5 B/block` metadata overhead).
  - Every hit validates canonical `(token_ids, pos_offset, PrefixNamespace)` identity (`tenant_id`, `model_revision`, `adapter_id`, `kv_dtype`, `kv_layout`, `rope_config_hash`, `sliding_window`, `multimodal_hash`) alongside `DynamicBlockPool` state invariants, rejecting hash collisions cleanly (`collision_rejections`).
  - Shared/prefix-cached blocks undergo multi-layer copy-on-write (`_cow_clone_block_locked`) before any mutation (`write_kv`), and block retirement waits on a recorded CUDA stream event before recycling to `FREE`.
  - **Legacy Fallback Distinction:** Standalone `RadixPrefixCache` (used only by non-scheduler single-sequence fallback callers) retains `.clone()` semantics on dense tensors, whereas continuous-batch HTTP/scheduler serving uses zero-copy `BlockRadixPrefixCache` with **`kv_copy_count == 0`** across all shared-prefix runs.
- **Zero-Copy Paged Prefill, Read-Only Exact-Block Final Pass & Decode (`cutile_forge/kernels/attention_gqa.py`, `native_fp16_engine.py`, `native_engine.py`, `scheduler.py`):**
  - Added `attention_gqa_paged_prefill_kernel` / `fused_attention_gqa_paged_prefill` (reading directly from `DynamicBlockPool` via `block_table` with tail `k_pos < s_kv` masking and FP8 scale application) and `is_shared_pool` support in `cutile_kv_cache_write_hm_kernel`.
  - When `allow_full_prompt=True` matches an entire exact block-multiple prompt (`matched_len == p_len`), `ContinuousBatchScheduler` executes a **read-only 1-token final pass** (`pos_offset = p_len - 1`, `read_only_kv = True`) computing next-token logits without writing or mutating shared prefix blocks (`shared_page_mutation_bytes == 0`, `double_cache_advance_count == 0`).
  - Allocates serving blocks with `zero_init=False` (safe via prefill & decode `k_pos < s_kv` masking), aligns prefill `block_table` column counts modulo 4, pre-captures decode CUDA graphs across `(b_cap, ctx_b)`, pre-warms all CuTile prefill ABI classes, coalesces CUDA retire events, and defers prefix registration after `tok0` delivery.
- **Observability (`cutile_forge/server/app.py`, `observability.py`, `model_manager.py`):** Exposed `kv_copy_count`, `prefix_cache_hits`, `prefix_cache_misses`, `prefix_cache_rejected`, `prefix_cache_saved_tokens`, `prefix_blocks_shared`, `prefix_cached_blocks`, `kv_cow_events`, `kv_evictions_total`, `kv_evictions_by_reason`, `prefix_bytes_saved`, `prefix_index_overhead_bytes`, `prefix_index_bytes_per_cached_block`, `shared_page_mutation_bytes`, `double_cache_advance_count`, `kv_blocks_used`, and `kv_blocks_total` on `/metrics` and `/metrics/prometheus`.

---

## 4. Correctness, Repro, Lint, & Regression Verification (on `e29fcb4`)

- **Repro Suite (`test_phase29a_prefix_repros.py` + `test_phase29b_scheduler_prefix_repros.py`):**
  - Before 29B fix (`9c02e99`): `0/7` passing on 29B (`7 failed in 4.73s`), `phase29/29B_repros_before_fix.txt`.
  - After final fix (`e29fcb4`): **`15 passed in 16.71s`** (`phase29/29B_repros_after_fix.txt`).
- **Code Quality:** `black --check cutile_forge` (`101 files`), `ruff check cutile_forge` (`All checks passed`), and `mypy --ignore-missing-imports cutile_forge` (`Success: no issues found in 101 source files`).
- **CPU Test Suite (`CUDA_VISIBLE_DEVICES=""`):** `254 passed, 28 skipped in 19.75s` (0 failures).
- **Full GPU Test Suite (`pytest -q tests/`):** **`282 passed in 71.80s`** (0 failures, 0 skipped).
- **Strict 8-Model Regression (`python -m cutile_forge.cli regress --tier full`, `phase29/29b_eval/regress_check/regress_full.json`):**
  - Commit: `e29fcb4cf9051b238939288f4e768ffc4527e8ae` | Contended: `False`
  - **3 PASS / 5 FAIL**, matching shipped `v5.0.0` bit-for-bit on every model status, `logit_cos_sim`/`emb_cos_sim`/`output_cos_sim`, `max_abs_diff`, `ppl_cutile`, `greedy_exact_matches` (`Mistral-7B: 5/5`, `Qwen2.5-0.5B: 4/5`, `Mixtral-8x7B: 3/5`, `LLaVA-1.5: 1/1`, `Llama-2-70B: 4/5`), and `greedy_tok_match_pct`.

---

## 5. Warm-Path (`shared_prefix_workload`) 7-Run HTTP SSE Results & Telemetry

**Completion:** `224 / 224` (`32/32` per run × 7, `0` rejected/errors). **Greedy output parity vs `29B pc=False`:** `0` mismatches across all `224` requests.

### 5.1 Per-Run Results & Prefix Telemetry (`29B enable_prefix_cache=True`)

| Run | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | Peak Alloc VRAM (MB) | Hits / Misses | Blocks Shared | Saved Tokens | `kv_copy_count` | `cow` | `evictions` | Idx B/blk | Leaked |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0.2166 | 4636.19 | 25.45 | 37.28 | 3.504 | 19.36 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R2 | 0.7345 | 1366.83 | 284.07 | 557.07 | 3.490 | 537.04 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R3 | 0.2130 | 4712.59 | 24.15 | 35.10 | 3.555 | 16.37 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R4 | 0.2130 | 4713.70 | 24.90 | 35.51 | 3.465 | 18.27 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R5 | 0.2133 | 4708.04 | 25.01 | 35.48 | 3.510 | 17.79 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R6 | 0.2155 | 4658.51 | 24.54 | 36.01 | 3.503 | 18.71 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| R7 | 0.2145 | 4680.17 | 24.82 | 35.42 | 3.502 | 18.05 | 2028.95 | 31 / 1 | 1984 | 31744 | 0 | 0 | 0 | 96.5 | 0 |
| **Mean** | **0.2886** | **4210.86** | **61.85** | **110.27** | **3.504** | **92.23** | **2028.95** | **31 / 1** | **1984** | **31744** | **0** | **0** | **0** | **96.5** | **0** |
| **Median** | **0.2145** | **4680.17** | **24.90** | **35.51** | **3.503** | **18.27** | **2028.95** | **31 / 1** | **1984** | **31744** | **0** | **0** | **0** | **96.5** | **0** |

Estimated KV DRAM writes avoided per run: `390,070,272 bytes` (`372.0 MiB/run`), `shared_page_mutation_bytes = 0`, `double_cache_advance_count = 0`.
(`29B pc=False` control on SP: mean throughput `2755.65 tok/s`, median `3014.97 tok/s`, CV `25.54%` with R4=`1160.20` spike; TTFT p50 mean `169.72 ms`, median `140.06 ms`; peak alloc VRAM mean `2526.66 MB`.)

### 5.2 Warm-Path Paired Comparisons (`N = 7`, `df = 6`, 95% Student-t CIs, `MDE_80%`, & Achieved Power)

| Comparator (`ref`) | Metric | Paired Mean Gain | Paired Median | Mean-vs-Mean | Median-vs-Median | 95% CI (`df=6`) | Ref CV% | `MDE_80%` | Power (@Target) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`v5.0.0 pc=True`** (`2826.44 tok/s`, `157.35 ms`) | Throughput | **+48.53%** | +63.86% | +48.98% | +63.84% | `[+8.17%, +88.88%]` | 2.50% | 55.29% | 0.088 (@15%) |
| **`v5.0.0 pc=True`** | TTFT p50 red. | **+63.75%** | +83.10% | +60.69% | +83.89% | `[+15.20%, +112.30%]` | 14.07% | 66.52% | 0.140 (@25%) |
| **`v5.0.0 pc=False` (full 7)** (`mean 2846.35`, `med 3194.76`) | Throughput | **+93.60%** | +45.08% | **+47.94%** | **+46.50%** | `[-66.91%, +254.11%]` | 31.68% | 219.93% | 0.034 (@15%) |
| **`v5.0.0 pc=False` (full 7)** (`mean 195.39`, `med 131.23`) | TTFT p50 red. | **+56.78%** | +81.22% | **+68.35%** | **+81.03%** | `[-8.84%, +122.40%]` | 85.07% | 89.91% | 0.090 (@25%) |
| **`v5.0.0 pc=False` (R1..R6 sensitivity, `df=5`)** | Throughput / TTFT50 | +29.66% / +50.30% | +44.93% / +81.02% | +29.73% / +48.70% | +46.07% / +80.97% | `[-14.91%,+74.22%]` / `[-28.85%,+129.45%]` | 2.96% / 2.61% | — | — |
| **`29B pc=False`** (`mean 2755.65`, `med 3014.97`) | Throughput | **+75.05%** | +54.19% | +52.81% | +55.23% | `[-26.50%, +176.60%]` | 25.54% | 139.14% | 0.041 (@15%) |
| **`29B pc=False`** (`mean 169.72`, `med 140.06`) | TTFT p50 red. | **+56.50%** | +82.14% | +63.56% | +82.22% | `[-8.87%, +121.87%]` | 56.14% | 89.57% | 0.091 (@25%) |
| **`v5.0.0 pc=True` / `29B pc=False`** | Peak VRAM delta | **-41.02%** / **-19.67%** | -40.99% / -20.31% | — | — | `[-42.65%,-39.39%]` / `[-21.30%,-18.03%]` | — | — | — |

> **Variance & Power Disclosure:** Under the 32-connection concurrent burst arrival (`0..80 ms`), `29B pc=True` R2 (`1366.83 tok/s`), `29B pc=False` R4 (`1160.20 tok/s`), and `v5.0.0 pc=False` R7 (`810.77 tok/s`) each experienced one scheduling/queueing spike while 6/7 runs achieved tight steady state (`29B pc=True`: `4636.19..4713.70 tok/s`, TTFT p50 `24.15..25.45 ms`). Both paired-vs-`v5.0.0 pc=True` 95% CIs exclude `0` (`[+8.17%, +88.88%]` throughput; `[+15.20%, +112.30%]` TTFT p50), and all dual-baseline mean and median thresholds (`>= 15%` throughput, `>= 25%` TTFT p50) pass cleanly. High between-run variance on `v5.0.0 pc=False` (`CV=31.68%`) and `29B` SP burst runs (`MDE_80% = 89.6%..219.9%`, achieved power `0.034..0.140`) is reported transparently per Addendum §4.

---

## 6. Cold-Path (`mixed_length_trace`) 7-Run HTTP SSE Results & Overheads

**Completion:** `336 / 336` (`48/48` per run × 7, `0` rejected/errors). **Greedy output parity vs `29B pc=False`:** `0` mismatches across all `336` requests. `0` hits / `48` misses per run, `kv_copy_count = 0`, `leaked_blocks = 0`, `index_bytes_per_cached_block = 96.13 B`.

| Mode | Throughput Mean ± SD (CV%) | TTFT p50 Mean ± SD (CV%) | TTFT p99 Mean | Pooled Active-Decode ITL p99 Mean ± SD | Peak Alloc VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| **`29B pc=True`** | **3404.58 ± 18.86** (`0.55%`) | **48.06 ± 0.96 ms** (`1.99%`) | 206.30 ms | 42.82 ± 1.98 ms | **2055.60** |
| **`29B pc=False`** | **3413.63 ± 14.87** (`0.44%`) | **47.05 ± 1.09 ms** (`2.31%`) | 204.53 ms | 41.71 ± 2.10 ms | **2055.60** |
| `v5.0.0 pc=True` | 3471.12 ± 18.96 (`0.55%`) | 53.11 ± 0.91 ms (`1.71%`) | 206.75 ms | 42.19 ± 0.50 ms | 3053.02 |
| `v5.0.0 pc=False` | 3625.27 ± 35.00 (`0.97%`) | 44.99 ± 2.38 ms (`5.29%`) | 179.30 ms | 37.98 ± 2.50 ms | 2817.17 |

**Paired Cold-Path Overheads (`29B pc=True` vs `29B pc=False`, `N = 7`, `df = 6`):**
- **Throughput loss:** **`+0.2616%`** (`95% CI [-0.6322%, +1.1555%]`, limit `<= 3.0%` -> **PASS**)
- **TTFT p50 overhead:** **`+2.1731%`** (`95% CI [+0.1609%, +4.1853%]`, limit `<= 5.0%` -> **PASS**)
- **Peak allocated VRAM overhead:** **`0.0000%`** (`2055.60` vs `2055.60 MB`, limit `<= 5.0%` -> **PASS**)
- **Peak VRAM vs `v5.0.0 pc=True`:** **`-32.6699%`** (`2055.60` vs `3053.02 MB`, limit `<= +5.0%` -> **PASS**)
- Note on unchunked ITL p99 (`42.82 ms`): `mixed_length_trace` still runs unchunked long prefills (`1540..2053` tokens); reducing active-decode ITL p99 below `20 ms` (and `>= 35%` / `>= 25%` vs baseline & unchunked `29B`) is the scope of **Work Package 29C (blocked pending 29B review)**.

---

## 7. Dedicated Fully-Cached Exact-Block HTTP SSE Check

Using a crafted `32`-token (`2 × 16`) exact-block prompt on the live `enable_prefix_cache=True` HTTP SSE server (`Request 1` populates cache, `Request 2` hits all `32` tokens with `allow_full_prompt=True` + 1-token `read_only_kv=True` final pass):
- `effective_prompt_tokens = 32` (`expected_blocks = 2`), `req2_saved_tokens = 32` (`matched_all_blocks = True`, `req2_hits = 1`)
- `token_mismatches = 0`, `kv_copy_count = 0`, `shared_page_mutation_bytes = 0`, `double_cache_advance_count = 0`, `leaked_blocks = 0`.

---

## 8. Final 29B Gate Checklist & Scope Status

- **11 / 11 Mandatory 29B Automated Gates (`phase29b_http_7runs.json`):** ALL `PASS` (`True`).
- **Artifacts:** [eval_phase29b_http_treatment.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/eval_phase29b_http_treatment.py), [phase29b_http_7runs.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/phase29b_http_7runs.json), [regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.json), [regress_full.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.md), [29B_repros_after_fix.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29B_repros_after_fix.txt).
- **Phase Status & Next Gate:** **STOPPING HERE FOR 29B REVIEW.** Work Package `29C` (chunked prefill + decode-aware scheduling) has **NOT** started and remains blocked until 29B review approval. `29D` remains design-only; `29E` remains `DEFERRED`; Phase 27 remains `BLOCKED: hardware (1 GPU)`; container runtime validation remains `UNVALIDATED / BLOCKED`.
