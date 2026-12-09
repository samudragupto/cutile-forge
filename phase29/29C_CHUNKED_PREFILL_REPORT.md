# Phase 29C Report: Chunked Prefill with Decode-Aware Scheduling

- **Worktree:** `/var/tmp/arrhat_models/cutile_forge_p29` (branch `phase29-v5.1.0`)
- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **29C Failing Repro Commit:** `9e7d75a4bd89595ae4c6c72d833e6fb446f1c5ee` (`9e7d75a`, `tests/test_phase29c_chunked_prefill_repros.py`, `4 failed in 2.32s` logged in `phase29/29C_repros_before_fix.txt`)
- **29C Implementation & Fix Commits:**
  - `efde98cbca4b829a0b95b7659d2c6bc48735ba9e` (`efde98c`): CUDA-graphed prefill chunk workspaces, dynamic `pos_meta_ptr` / `rope_pos_buf_kernel`, `emit_next_token`, decode-first `_worker_loop_chunked_iter`, and `/metrics` telemetry.
  - `c7431bcb8cd1fd8f704bf6ad7711216d5c5d67e6` (`c7431bc`): Block-aligned cohort batching, removal of `rem_budget < prefill_chunk_size` early breaks, shape-based `by_group` batching, and incremental non-final prefix-block publication.
  - `95140ac4ed47cb1c38f8834e11a1388a4adfc69b` (`95140ac` — evaluated `HEAD`): Restored `max_groups = 2 if decoded_tokens > 0 else 8` to bound active-decode ITL while preserving incremental prefix publication and cohort batching.
- **Pinned 29B Unchunked Reference:** `e29fcb4cf9051b238939288f4e768ffc4527e8ae` (`e29fcb4`, `phase29/29b_eval/phase29b_http_7runs.json`)
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
- **Model & Serving Config:** `Qwen/Qwen2.5-0.5B` (`native_fp16`, `max_batch_size=32`, `max_seq_len=4096`, `enable_chunked_prefill=True`, `prefill_chunk_size=256`, `max_num_batched_tokens=512`, CUDA Graphs enabled)
- **Status:** **29C CANDIDATE EVALUATED — STOP FOR 29C REVIEW (3 BINDING GATES FAILED HONESTLY)**
  - `29D` NOT started; `29E` `DEFERRED`; Phase 27 `BLOCKED`; container runtime `UNVALIDATED / BLOCKED`; inherited Phase 25 `5 x 256` per-format standalone qualification `OPEN`. **NO** version bump, merge, tag, or push.

---

## 1. Implementation & Architecture Summary (29C)

1. **Dynamic-Offset / Non-Emitting Chunked Prefill Kernels & CUDA Graphs (`cutile_forge/kernels/rope.py`, `attention_gqa.py`, `native_fp16_engine.py`, `native_engine.py`):**
   - Added `rope_pos_buf_kernel` and device buffer `pos_offset_buf` in `apply_rope` so CUDA Graph capture replays across varying chunk `pos_offset` values without recapture or graph fallbacks.
   - Added dynamic `pos_meta_ptr` (`[kv_offset, s_kv]`), `max_kv_tiles`, and `use_pos_meta` to `attention_gqa_paged_prefill_kernel` / `fused_attention_gqa_paged_prefill` so chunked causal attention indexes arbitrary prior cached KV blocks cleanly inside captured graphs.
   - Added `emit_next_token: bool` (suppressing `lm_head` projection on non-final chunks) and `prepare_prefill_chunk_graphs(chunk_size)` / `_PrefillChunkWorkspace` (`graph_no_emit`, `graph_emit`, `bsz=1`) on `NativeFP16DecoderRuntime` while supporting batched eager execution for `bsz >= 2` matching `(step_len, pos_off, read_only_kv, is_final)`.
2. **Decode-First Continuous Batch Scheduler (`cutile_forge/server/scheduler.py`):**
   - Implemented `_InFlightPrefill` and `_worker_loop_chunked_iter`: executes `_run_decode_batch(decode_list, allow_multi=not has_prefill_work)` **before** prefill chunks in every active iteration.
   - Enforces token budget `rem_budget = max(min(prefill_chunk_size, 64), max_num_batched_tokens - decoded_tokens)` when decodes are active, `max_groups = 2 if decoded_tokens > 0 else 8`, block-aligned equal splitting for matching `(cursor, read_only_kv)` cohorts, incremental non-final block registration into `BlockRadixPrefixCache`, and clean cancellation/release (`0` leaked blocks).
3. **Configuration & Telemetry (`cutile_forge/server/{model_manager.py,app.py,observability.py}`, `cli.py`):**
   - Wired `enable_chunked_prefill`, `prefill_chunk_size`, and `max_num_batched_tokens` across manifests, admin API, and CLI (`ModelManifest` defaults: `True`, `256`, `512`).
   - Exposed `prefill_chunks_executed`, `prefill_tokens_chunked`, and `decode_first_interleaves` on `/metrics` and `/metrics/prometheus`.

---

## 2. Frozen Thresholds & Machine-Generated Gate Reconciliation Table

All pre-registered thresholds (`phase29/thresholds.json @ 5437ff7`, `sha256:aec3285759ad622d012e65ae79cd1f6f30cebdc3a3c6ccbdd41b1fbe9c5f28b4`) and addendum thresholds (`phase29/thresholds_addendum.json @ 3b82188`, `sha256:3720a7b662a0149e2841f70eb7245341c68b14332021b5b9d1354d8b03e3c51d`) remained **unmodified**. Per STOP 2 ruling, the four 29B statistical `FAIL` rows (plus `R1..R6 DESCRIPTIVE_ONLY` and `29E DEFERRED`) are preserved unchanged alongside 29C gates in `phase29/29c_eval/phase29c_gate_reconciliation.{json,md}` (`95140ac`):

| Gate source | Comparison | Estimator | Result | Uncertainty | Comparator | Verdict |
|---|---|---|---|---|---|---|
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: mixed_length_chunked_prefill_workload.active_decode_itl_p99_ms` | 29C chunked pc=True (N=7, mixed_length_trace) | Pooled per-token active-decode ITL p99 across N=7 runs | mean=18.4018 ms, median=18.6619 ms, max=20.0227 ms | 95% CI [17.4212, 19.3824] ms; SD=1.0603 ms (CV=5.7618%) | `<= 20.0 ms` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.relative_active_decode_itl_p99_improvement.vs_v500_main_baseline` | 29C chunked pc=True vs v5.0.0 pc=True main baseline (N=7 paired, MX) | Mean of paired % reductions in pooled active-decode ITL p99 (df=6) | paired_mean=+56.3859% (18.40 vs 42.19 ms; ratio=+56.3843%, med=+55.9174%) | 95% CI [+54.1465%, +58.6253%]; ref_CV=1.1761%, 2*ref_CV=2.3522% | `mean >= 35.0% AND CI95_low >= 5.0% AND CI95_low > 2*ref_CV%` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.relative_active_decode_itl_p99_improvement.vs_29b_unchunked_same_cache` | 29C chunked pc=True vs pinned 29B unchunked pc=True (e29fcb4, N=7 paired, MX) | Mean of paired % reductions in pooled active-decode ITL p99 (df=6) | paired_mean=+56.9372% (18.40 vs 42.82 ms; ratio=+57.0214%, med=+57.7328%) | 95% CI [+53.9605%, +59.9139%]; ref_CV=4.6135%, 2*ref_CV=9.2270% | `mean >= 25.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: mixed_length_chunked_prefill_workload.ttft_p99_regression_pct_vs_unchunked` | 29C chunked pc=True vs pinned 29B unchunked pc=True (e29fcb4, N=7 paired, MX) | Mean of paired % TTFT p99 change (+ ratio-of-means) | paired_mean=+124.7313% (463.44 vs 206.30 ms) | 95% CI [+118.7033%, +130.7593%]; max_run_pct=+133.7711% | `<= +15.0%` | **FAIL** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: mixed_length_chunked_prefill_workload.queue_wait_max_ms` | 29C chunked pc=True across all 7 x 48 = 336 MX requests | Maximum single-request queue wait (first chunk admission - enqueue) | max_observed=446.4157 ms (7-run mean max=435.5218 ms) | 95% CI [429.7226, 441.3211] ms; SD=6.2705 ms | `<= 2000.0 ms` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: cold_path_overhead_limits (29C pc=True vs 29C pc=False, MX)` | 29C chunked pc=True vs 29C chunked pc=False (N=7 paired, MX) | Mean of paired % overhead (throughput loss, TTFT p50, VRAM) | TP_loss=+1.9000%, TTFT50=+3.5946%, VRAM=-0.0115% | TP CI95 [+1.0074%, +2.7927%]; TTFT50 CI95 [+0.9421%, +6.2471%] | `TP_loss <= 3.0% AND TTFT50 <= 5.0% AND VRAM <= 5.0%` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: memory.peak_vram_allocated_increase_pct & leaked_blocks_after_trace` | 29C pc=True vs v5.0.0 pc=True & 29B pc=True across all 28 trace runs | Mean paired % peak alloc VRAM delta + exact post-run block leak sum | VRAM vs v5.0.0=-34.3129% (2005.44 vs 3053.02 MB); vs 29B=-2.4402% (2055.60 MB); leaked=0 | SD = 0.0000% (deterministic VRAM across 7 MX runs; 0 leaked across 28/28 runs) | `VRAM_delta <= 5.0% AND leaked_blocks == 0` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: parity.chunked_vs_unchunked_{token_mismatches,logits_min_cosine,logits_max_abs_diff}` | 29C chunked [24, 50, 64, 256] vs unchunked across 7 heldout_prompts (84 cold + 28 warm fp16) | Exact greedy token mismatches + FP64 final-logit cosine & max_abs_diff (fp16) | mismatches=0/112, fp16 min_cos=0.99999782, fp16 max_diff=0.032942 | Deterministic comparison across 112 pairs (bf16/fp8 also 0 token mismatches) | `mismatches == 0 AND cos >= 0.9999 AND max_abs_diff <= 0.05` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: isolation.cross_request_mixed_trace_output_mismatches` | 29C concurrent MX (7 pc=True + 7 pc=False) vs standalone sequential 48-req HTTP baseline | Exact HTTP response SHA-256 mismatch count across all 14 MX runs (672 responses) | concurrent_vs_standalone_mismatches=0 | Deterministic SHA-256 check across all 48 x 14 concurrent vs 48 standalone requests | `== 0` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.minimum_successful_request_rate & cudagraph_fallback_invariant` | 29C pc=True & pc=False HTTP SSE (SP + MX) across 28 runs | Exact completed/offered ratio & sum(runtime.graph_fallback_count) | SP=224/224, MX=336/336 (both pc=True & pc=False), graph_fallback_count=0 | Deterministic count across 28/28 timed HTTP runs | `success_rate == 1.0 AND graph_fallback_count == 0` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: disclosed_workload_deviation.expected_reusable_prefix_blocks (29C SP check)` | 29C chunked pc=True on SP HTTP (N=7 runs, regression non-degradation check) | Exact hits, physical blocks_shared, kv_copy_count, & parity vs 29C pc=False | hits=31/32, blocks_shared=1984 (R4/R6: 1968), kv_copy_count=0, SP_parity_mm=0 | Deterministic across 7/7 timed SP runs | `hits == 31 AND blocks_shared == 1984 AND kv_copy_count == 0` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: statistical_protocol.noise_floor_rule (vs v5.0.0 pc=True TTFT p50)` | 29B pc=True vs v5.0.0 pc=True (N=7 paired, SP TTFT p50) | Lower bound of df=6 paired 95% CI vs 2 * baseline between-run CV% | CI95_low=+15.2033% vs 2*ref_CV=28.1454% | ref_mean=157.3451 ms, ref_sd=22.1427 ms, ref_CV=14.0727% (2*ref_CV=28.1454%) | `CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.shared_prefix_dual_baseline_requirement (throughput)` | 29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | paired_mean=+93.5997%, ratio_of_means=+47.9392%, median_vs_median=+46.4951% | 95% CI [-66.9145%, +254.1139%]; ref_CV=31.6804%, 2*ref_CV=63.3608%; MDE_80%=219.93%, shift_power@15%=0.0342, nct_power@15%=0.0388 | `mean >= 15.0% AND median >= 15.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.shared_prefix_dual_baseline_requirement (ttft_p50)` | 29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | paired_mean=+56.7802%, ratio_of_means=+68.3468%, median_vs_median=+81.0285% | 95% CI [-8.8389%, +122.3992%]; ref_CV=85.0674%, 2*ref_CV=170.1348%; MDE_80%=89.91%, shift_power@25%=0.0903, nct_power@25%=0.1213 | `mean >= 25.0% AND median >= 25.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: power_and_mde_protocol.high_variance_control_disclosure` | 29B pc=True vs v5.0.0 pc=False (R1..R6 sensitivity, df=5; R2 still in treatment) | Descriptive mean of paired % effects (df=5) | TP paired_mean=+29.6582% (ratio=+29.7285%); TTFT50 paired_mean=+50.2996% (ratio=+48.6951%) | TP CI95 [-14.9056%, +74.2219%]; TTFT50 CI95 [-28.8485%, +129.4476%] | `Descriptive sensitivity only (cannot replace N=7 primary gate)` | **DESCRIPTIVE_ONLY** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: same_codebase_warm_diagnostic` | 29B pc=True vs 29B pc=False same-codebase control (N=7 paired, SP; R2 & R4 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | TP paired_mean=+75.0495% (ratio=+52.8084%, med=+55.2311%); TTFT50 paired_mean=+56.4990% (ratio=+63.5588%, med=+82.2243%) | TP CI95 [-26.5005%, +176.5995%] (ref_CV=25.54%, MDE_80%=139.14%); TTFT50 CI95 [-8.8705%, +121.8685%] (ref_CV=56.14%, MDE_80%=89.57%) | `TP >= 15% & TTFT50 >= 25% & CI95_low > 0% (diagnostic)` | **FAIL** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: parity.exact_sparse_vs_dense_token_mismatches` | Exact block-skipping sparse attention vs dense reference (29E scope) | Greedy token mismatches | DEFERRED (29E track) | n/a | `== 0` | **DEFERRED (29E)** |

### Analysis of the Three 29C `FAIL` Rows

1. **`active_decode_itl_p99_ms` (`mean = 18.4018 ms`, 95% CI `[17.4212, 19.3824] ms`, `median = 18.6619 ms`, `max = 20.0227 ms`, comparator `<= 20.0 ms`):**
   - Chunked prefill cut pooled active-decode ITL p99 by **`56.39%`** vs `v5.0.0 pc=True` (`42.19 ms`, **PASS**) and **`56.94%`** vs pinned `29B unchunked pc=True` (`42.82 ms`, **PASS**), with overlapping-prefill ITL p99 dropping to `19.19 ms` (`-55.62%` vs `29B`) across `1,104..1,112` overlapping decode tokens/run.
   - However, **R1 recorded `20.0227 ms` (`+0.0227 ms` / `22.7 us` above `20.0 ms`)** while R2–R7 were `17.07..19.10 ms`, triggering `FAIL` under the strict all-runs comparator `mean <= 20.0 and max <= 20.0`.
2. **`ttft_p99_regression_pct_vs_unchunked` (`+124.7313%`, `463.44 ms` vs `206.30 ms`, comparator `<= +15.0%`):**
   - Structural cause measured via CUDA profiling (`Qwen/Qwen2.5-0.5B`): an unchunked `2048`-token prefill runs in `15.19 ms` (`14.99 ms` GPU time), whereas `8 x 256`-token chunks execute `3.36..4.76 ms/chunk` (`31.33 ms` total, `2.06x` HBM weight-streaming cost across 8 passes) plus `70` decode-first interleaved decode iterations (`~1.011s` vs `~0.754s` unchunked wall time, `-25.64%` aggregate throughput). Under `max_num_batched_tokens = 512`, `prefill_chunk_size = 256`, and strict decode-first priority on `mixed_length_trace`, long prompts span `70.5..111.6 ms` across `7..9` chunks (`mx_08, mx_10, mx_19, mx_22`) while late-arriving requests queue behind active decodes (`max_queue_wait = 446.42 ms <= 2000.0 ms`). Thus `+15.0%` TTFT p99 regression cannot be met alongside `56%` ITL reduction at `chunk_size=256`.
3. **`29C SP check` (`hits = 31/32` across `7/7` runs, `kv_copy_count = 0`, `SP_parity_mm = 0`, `blocks_shared = 1984` in 5/7 runs and `1968` in R4/R6):**
   - Incremental non-final block registration (`c7431bc`) eliminated misses on `sp_01` (`hits = 31/32` on all 7 runs). In runs R4 and R6, `sp_01` arrived (`t = 20 ms`) after `sp_00` had registered `48` blocks (`768` tokens across 3 chunks) but before chunk 4 (`1024` tokens / `64` blocks) completed, yielding `1,968` shared blocks instead of `1,984` and tripping the strict `all(blocks_shared == 1984)` check. All `7 x 32 = 224` responses matched `29C pc=False` (`SP_parity_mm = 0`).

---

## 3. `mixed_length_trace` 7-Run Per-Run Breakdown (`95140ac`)

### A. `29C pc=True` (`enable_chunked_prefill=True, prefill_chunk_size=256, max_num_batched_tokens=512`)

| Run | Comp/Off | Tok/s | Wall (s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | ITL Max (ms) | Overlap ITLs / p99 (ms) | QWait Max (ms) | Alloc VRAM (MB) | Chunks / Toks | Decode-First | Hits / Miss | Leaked | GFB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 48/48 | 2498.54 | 1.025 | 231.28 | 476.79 | 8.16 | 20.02 | 21.66 | 1112 / 21.04 | 446.42 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R2 | 48/48 | 2550.13 | 1.004 | 227.35 | 456.54 | 8.28 | 17.23 | 20.34 | 1104 / 18.76 | 429.44 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R3 | 48/48 | 2529.76 | 1.012 | 238.70 | 464.21 | 7.95 | 18.66 | 20.17 | 1107 / 20.09 | 436.75 | 2006.82 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R4 | 48/48 | 2516.22 | 1.017 | 238.56 | 468.57 | 8.17 | 18.82 | 19.65 | 1110 / 19.11 | 440.35 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R5 | 48/48 | 2531.47 | 1.011 | 236.28 | 462.04 | 7.95 | 17.91 | 19.32 | 1110 / 17.36 | 434.28 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R6 | 48/48 | 2544.16 | 1.006 | 233.27 | 460.26 | 7.87 | 17.07 | 19.30 | 1105 / 17.06 | 432.66 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| R7 | 48/48 | 2551.59 | 1.003 | 225.88 | 455.66 | 8.33 | 19.10 | 21.09 | 1112 / 20.92 | 428.76 | 2005.21 | 128 / 23248 | 70 | 0 / 48 | 0 | 0 |
| **Mean** | **48/48** | **2531.70** | **1.011** | **233.05** | **463.44** | **8.10** | **18.40** | **20.22** | **19.19** | **435.52** | **2005.44** | **128 / 23248** | **70.0** | **0 / 48** | **0** | **0** |

- **R1 Queue Wait by Bucket (`ms`):** `short` (`n=24`): p50 `287.13`, p99 `430.01`, max `446.42`; `medium` (`n=16`): p50 `147.44`, p99 `239.19`, max `239.42`; `long` (`n=8`): p50 `189.35`, p99 `378.26`, max `378.35`.
- **R1 Long-Prefill Chunk Overlaps (selected):** `mx_08` (`9` chunks `[256x8, 5]`, `89.26 ms` span, max `9` active decodes), `mx_10` (`7` chunks `[240x6, 101]`, `70.51 ms` span, max `9` active decodes), `mx_19` (`8` chunks `[256x7, 4]`, `87.68 ms` span, max `21` active decodes), `mx_22` (`9` chunks `[224x4, 256x4, 133]`, `111.56 ms` span, max `24` active decodes).
- **MX Concurrent vs. Standalone Request Isolation:** `0` HTTP response SHA-256 mismatches across `48 x 14 = 672` concurrent MX runs (`pc=True` + `pc=False`) vs. standalone sequential 48-req HTTP run.

### B. `29C pc=False` (`Cold-Path Control`, `N = 7`, `mixed_length_trace`)

- **Mean Summary:** Throughput `2580.82 tok/s` (95% CI `[2565.98, 2595.65]`), TTFT p50 `225.00 ms` (`[222.70, 227.29]`), TTFT p99 `444.50 ms`, active-decode ITL p99 `17.76 ms` (`[17.14, 18.39]`), queue wait max `418.07 ms`, alloc VRAM `2005.67 MB`, `128` chunks / `23,248` chunked tokens / `69.71` decode-first interleaves, `0` leaked blocks, `0` graph fallbacks.
- **Cold-Path Overhead (`29C pc=True` vs `29C pc=False`):**
  - Throughput loss: **`+1.9000%`** (`[+1.0074%, +2.7927%]`, `<= 3.0%` -> **PASS**)
  - TTFT p50 overhead: **`+3.5946%`** (`[+0.9421%, +6.2471%]`, `<= 5.0%` -> **PASS**)
  - Peak VRAM overhead: **`-0.0115%`** (`[-0.0627%, +0.0398%]`, `<= 5.0%` -> **PASS**)

---

## 4. `shared_prefix_workload` Non-Regression Check (`N = 7`, `95140ac`)

- **`29C pc=True` Mean Summary:** Throughput `4518.01 tok/s` (median `4617.82`, 95% CI `[4186.15, 4849.88]`), TTFT p50 `33.00 ms` (median `25.60`), active-decode ITL p50 `3.51 ms` / p99 `17.06 ms`, `hits = 31/32` (`7/7` runs), `misses = 1/32` (`7/7` runs), `kv_copy_count = 0` (`7/7` runs), `blocks_shared = 1984` in R1, R2, R3, R5, R7 and `1968` in R4, R6 (mean `1979.43`), `leaked_blocks = 0`, `graph_fallback_count = 0`, `SP_parity_mm = 0`.
- **`29C pc=False` Mean Summary:** Throughput `1134.78 tok/s` (`[1128.79, 1140.76]`), TTFT p50 `381.59 ms` (chunking splits 32 cold `1061`-tok prefills into `162` chunks with `67` decode-first interleaves).

---

## 5. Parity, Dispatch Audit, Test Suites, and Unchanged Regression (`3 PASS / 5 FAIL`)

1. **Held-Out Chunked Parity & Native Dispatch Audit (`95140ac`, `phase29/29c_eval/phase29c_heldout_and_dispatch_audit.{json,md}`):**
   - `112/112` held-out pairs (`7` prompts × chunk sizes `{24, 50, 64, 256}` × `{fp16, bf16, fp8_e4m3fn}` cold + `28` `fp16` warm prefix + chunked suffix pairs, `64` output tokens): **`0` greedy token mismatches**.
   - `fp16` final-logits parity: `min_cosine = 0.99999782` (`>= 0.9999`), `max_abs_diff = 0.032942` (`<= 0.05`).
   - `bf16`: `min_cos = 0.99998391`, `max_diff = 0.105713`; `fp8_e4m3fn`: `min_cos = 0.99978326`, `max_diff = 0.306719` (`0` greedy mismatches).
   - `15/15` worker-thread `DispatchAuditSession(allow_fallback=False)` checks (`{fp16, bf16, fp8_e4m3fn}` × 5 paths): `0` forbidden ATen ops, `0` graph fallbacks, `0` `lm_head` launches on `emit_next_token=False` chunks.
2. **Code Quality & Pytest Suites (`95140ac`):**
   - `black --check`, `ruff check`, `mypy --ignore-missing-imports cutile_forge/` (`101` source files): `0` issues.
   - `pytest -q tests/test_phase29c_chunked_prefill_repros.py`: **`4 passed in 10.72s`** (`phase29/29C_repros_after_fix.txt`).
   - Combined Phase 29 suite (`29a + 29b + poison + 29c`): **`21 passed in 16.77s`**.
   - Baseline-equivalent GPU suite (`pytest -q tests/ benchmarks/correctness/`): **`379 passed in 97.91s`** (`0` failed, `0` skipped; `phase29/29c_eval/pytest_baseline_equiv_gpu.txt`).
   - Baseline-equivalent CPU suite (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`, run on identical kernels/pre-cap `scheduler.py`): **`254 passed, 125 skipped in 20.05s`** (`phase29/29c_eval/pytest_baseline_equiv_cpu.txt`).
3. **Unchanged 8-Model Strict Regression (`phase29/29c_eval/regress_check/regress_full.{json,md}`):**
   - Executed `python -m cutile_forge.cli regress --tier full --output phase29/29c_eval/regress_check` against the identical `cutile_forge/kernels/` and `cutile_forge/runtime/` code (`efde98c`; note `regress` invokes `UnifiedModelExecutor` / `NativeModelRuntime` directly and is unaffected by the 1-line `max_groups` scheduler cap in `95140ac`):
   - **Result: `3 PASS / 5 FAIL`** (`Mistral-7B PASS`, `LLaVA-1.5 PASS`, `DiT-XL/2 PASS`; `Qwen2.5-0.5B FAIL 4/5`, `Mixtral-8x7B FAIL 3/5`, `SigLIP FAIL diff=0.1250`, `Whisper FAIL diff=0.3135`, `Llama-2-70B FAIL 4/5`) — **100% identical numerical parity metrics (`cos`, `max_abs_diff`, `ppl`, `greedy_exact_matches`) and gate booleans** to `v5.0.0` (`d14ad846`) and `29B` (`e29fcb4`).

---

## 6. Immutability & Scope Boundaries

- **Immutable Artifacts Verified Clean (`git diff d14ad846..HEAD`):** `phase29/thresholds.json` (`sha256:aec32857...`), `phase29/thresholds_addendum.json` (`sha256:3720a7b6...`), `phase29/workloads/*` (`mixed_length_trace.json`, `shared_prefix_workload.json`, `heldout_prompts.json`), `phase29/baseline_v500/*`, `phase29/29b_eval/*`, `phase29/29B_PREFIX_CACHE_REPORT.md`, and `/home/arrhat/cutile-forge` (`M cutile_forge/engine/kv_cache.py` only) are completely untouched.
- **Explicit Scope Boundaries:**
  - `29D` (GQA-aware attention & KV layout): **NOT STARTED**
  - `29E` (exact sparse execution): **DEFERRED**
  - Phase 27 (multi-GPU distributed): **BLOCKED: hardware**
  - Container runtime validation: **UNVALIDATED (BLOCKED)**
  - Inherited Phase 25 `5 x 256` per-format standalone qualification: **OPEN**
  - Release actions: **NONE** (no version bump, merge, tag, or push; held pending STOP 2 / 29C review).
