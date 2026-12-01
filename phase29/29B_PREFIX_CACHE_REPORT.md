# Phase 29B Report: Zero-Copy Physical Block Sharing, COW, and Prefix Cache Serving Runtime

- **Worktree:** `/var/tmp/arrhat_models/cutile_forge_p29` (branch `phase29-v5.1.0`)
- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **29B HTTP Evaluation Commit:** `e29fcb4cf9051b238939288f4e768ffc4527e8ae` (`e29fcb4`)
- **29B Verification / Telemetry Commit:** `2151d4cc4014361e7a60df7e2a11e08e37493899` (`2151d4c`)
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
- **Model:** `Qwen/Qwen2.5-0.5B` (`native_fp16`, `max_seq_len=4096`, `max_batch_size=32` HTTP / `4` held-out scheduler, CUDA Graphs enabled)
- **Status:** **29B RECONCILED CANDIDATE — HELD PENDING REVIEW SIGN-OFF** (`29C` NOT started; `29D` design-only; `29E` `DEFERRED`; inherited Phase 25 `5 x 256` per-format standalone qualification `OPEN`)

---

## 1. Commit Provenance & Ordering Proof

All ruling pre-conditions, addendum updates, failing scheduler/HTTP repros, and 29B runtime/optimization commits strictly preceded the Step 5 7-run HTTP SSE evaluation (`e29fcb4`) and post-review verification (`2151d4c`):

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
| Step 4 (Perf 2) | `e29fcb4` | Canonicalized `block_table` 4-block alignment, pre-warmed CuTile paged-prefill ABI classes, lazy `O(block_size)` cold miss hashing, deferred post-TTFT block registration (`phase29b_http_7runs.json` & `regress_full.json`) |
| Review Checks | `2151d4c` | Separated `cow_block_copies` from `kv_copy_count`; added recursive `sys.getsizeof` CPython radix overhead helpers; added reclaimed-page poison tests for `zero_init=False` (`fp16`/`bf16`/`fp8_e4m3fn`) |

> **Invalid Prior Regression Run Disclosure (Excluded):** An earlier bare-CLI invocation (`/home/arrhat/cutile-forge/.venv/bin/cutile-forge regress --tier full`) executed without `PYTHONPATH=/var/tmp/arrhat_models/cutile_forge_p29` resolved `/home/arrhat/cutile-forge` (`c252c81`) via the editable `.venv` `.pth` file and produced an erroneous regression comparison. That wrong-worktree run is **INVALID and excluded from all qualification evidence**. Only runs executed with explicit `PYTHONPATH=/var/tmp/arrhat_models/cutile_forge_p29` (`python -m ...` and verified `cutile_forge.__file__` provenance inside the `cutile_forge_p29` worktree) are retained here (`regress_full.json` @ `e29fcb4`, `pytest_baseline_equiv_{cpu,gpu}.txt` @ `2151d4c`, `phase29b_heldout_and_dispatch_audit.json` @ `2151d4c`). `/home/arrhat/cutile-forge` remained untouched (` M cutile_forge/engine/kv_cache.py` only).

---

## 2. Pre-Conditions 1–4 Summary

1. **Phase 25E Correction (`226b114`):** `benchmarks/validation_artifacts/v4.1.0/PHASE25E_PREFIX_CACHE_CORRECTION.md` documents that `v4.1.0`/`v5.0.0` Phase 25E reused cloned dense KV tensors in `RadixPrefixCache` (`0/32` shared HTTP blocks in `v5.0.0`). `benchmarks/validation_artifacts/v4.1.0/phase25_qual/memory_and_prefix.json` is retained on disk and marked `"status": "SUPERSEDED"`.
2. **Held-Out Prompt Contamination Audit (`226b114`):** `phase29/heldout_grep_audit.json` scanned `481` unique files across `frozen_targets.json` (`1`), `cutile_forge/` (`101`), Phase 21–28 validation artifacts (`247`), benchmarks/tuning scripts (`51`), and tests (`65`). Result: `total_matches = 0` (`CLEAN_ZERO_MATCHES`).
3. **Addendum Statistical Definitions (`3b82188`, `phase29/thresholds_addendum.json`):**
   - **Active-decode ITL p99:** Pooled per-token 99th percentile across all active-decode intervals (`token_idx >= 2`) within each run `k`, aggregated across `N = 7` run-level scalars.
   - **Between-run `CV%`:** `100 * sample_sd / sample_mean` (`ddof=1`) across the `N = 7` run-level scalars of the comparator baseline/control.
   - **Noise-floor rule:** Required relative improvement `CI95_low > 0%` AND `CI95_low > 2 * ref_CV%`.
   - **Power & `MDE_80%` Protocol (`df = 6`):** `MDE_80% = (2.44691185 + 0.905703) * sd(d, ddof=1) / sqrt(7)`; achieved power at `target = 15%` (throughput) / `25%` (TTFT p50) is reported under both the Addendum Student-t shift approximation (`1 - cdf_t6(t_0.975,6 - delta * sqrt(7) / sd)`) and exact noncentral-$t_6$ quadrature.
4. **Disclosed & Approved HTTP Workload Deviation (`3b82188`):** `phase29/baseline_v500/effective_http_workloads_manifest.json` (`sha256:449a42bb...`) adds 3 chat-template tokens via `_format_prompt`, producing `1061`-token HTTP prompts with `1030` shared tokens (`[0..1029]`). At `block_size = 16`, this yields **`64` reusable full physical blocks (`1,024` tokens)** per hit (`1,984` shared blocks / `31,744` saved tokens across `31` hits per 32-request run), with tokens `[1024..1029]` in partial/diverging block 64 remaining unshared.

---

## 3. Architecture & Implementation Summary

- **Zero-Copy Physical Block Sharing (`cutile_forge/runtime/native_kv_cache.py`, `cutile_forge/engine/radix_cache.py`):**
  - HTTP serving uses `DynamicBlockPool` paired with `BlockRadixPrefixCache` (`_BlockRadixNode` `$O(L / \text{block\_size})$` radix index).
  - **Index Memory Footprint (`128`-block SP tree, `2151d4c`):**
    - **Accounted metadata estimate (`96 B/node + 64 B/root`):** `12,352 B` (**`96.5 B/block`**) — deterministic field/slot estimate excluding Python GC headers, dicts, and tuples.
    - **Measured CPython object graph (`sys.getsizeof` recursive):** `20,769 B` (**`162.26 B/block`**), exposed via `cpython_index_overhead_bytes()` and `cpython_index_bytes_per_cached_block()`.
  - **Avoided Cloning vs. Copy-on-Write (`2151d4c`):** `kv_copy_count` tracks prefix-hit tensor/KV clones (strictly **`0`** in `BlockRadixPrefixCache` HTTP serving and held-out serving), whereas legitimate copy-on-write forks triggered by `_cow_clone_block_locked` are tracked separately in `cow_events` (`kv_cow_events`) and `cow_block_copies` (`kv_cow_block_copies`). Both are verified independently by `test_29b_cow_telemetry_separated_from_avoided_cloning`.
  - Every hit validates canonical `(token_ids, pos_offset, PrefixNamespace)` identity alongside `DynamicBlockPool` state invariants, and block retirement waits on a coalesced CUDA stream event before recycling to `FREE`.
- **Zero-Copy Paged Prefill, Read-Only Exact-Block Final Pass & Decode (`cutile_forge/kernels/attention_gqa.py`, `native_fp16_engine.py`, `native_engine.py`, `scheduler.py`):**
  - Added `attention_gqa_paged_prefill_kernel` / `fused_attention_gqa_paged_prefill` and `is_shared_pool` support in `cutile_kv_cache_write_hm_kernel` / `cutile_kv_cache_write_fp8_hm_kernel`.
  - When `allow_full_prompt=True` matches an entire exact block-multiple prompt (`matched_len == p_len`), `ContinuousBatchScheduler` runs a **read-only 1-token final pass** (`pos_offset = p_len - 1`, `read_only_kv = True`) without writing or mutating shared prefix blocks (`shared_page_mutation_bytes == 0`, `double_cache_advance_count == 0`).
  - Allocates serving blocks with `zero_init=False` (safe via explicit `k_pos < s_kv` masking across prefill and decode kernels), aligns prefill `block_table` column counts modulo 4, pre-captures decode CUDA graphs, pre-warms ABI classes, and defers prefix registration until after `tok0`.
- **Observability (`cutile_forge/server/app.py`, `observability.py`):** Exposes `kv_copy_count`, `kv_cow_events`, `kv_cow_block_copies`, `prefix_cache_hits`, `prefix_cache_misses`, `prefix_cache_rejected`, `prefix_cache_saved_tokens`, `prefix_blocks_shared`, `prefix_cached_blocks`, `kv_evictions_total`, `kv_evictions_by_reason`, `prefix_bytes_saved`, `prefix_index_overhead_bytes`, `prefix_index_bytes_per_cached_block`, `prefix_cpython_index_overhead_bytes`, `prefix_cpython_index_bytes_per_cached_block`, `shared_page_mutation_bytes`, `double_cache_advance_count`, `kv_blocks_used`, and `kv_blocks_total` on `/metrics` and `/metrics/prometheus`.

---

## 4. Correctness, Baseline-Equivalent Suite, Held-Out Parity, & Dispatch Audit

- **Repro & Reclaimed Poisoned-Page Suite (`tests/test_phase29a_prefix_repros.py`, `tests/test_phase29b_scheduler_prefix_repros.py`, `tests/test_phase29b_reclaimed_poison_and_heldout.py`):**
  - Before 29B fix (`9c02e99`): `0/7` passing on 29B (`7 failed in 4.73s`), [29B_repros_before_fix.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29B_repros_before_fix.txt).
  - On `e29fcb4`: `15 passed in 16.71s` ([29B_repros_after_fix.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29B_repros_after_fix.txt)).
  - On `2151d4c` (including reclaimed `zero_init=False` KV + FP8-scale poisoning across `fp16`, `bf16`, `fp8_e4m3fn` and COW telemetry separation): **`17 passed in 11.89s`**.
- **Baseline-Equivalent Test Suite Scope (`2151d4c`, exact `tests/ benchmarks/correctness/`):**
  - **CPU (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`):** **`254 passed, 121 skipped in 20.42s`** ([pytest_baseline_equiv_cpu.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/pytest_baseline_equiv_cpu.txt)).
  - **GPU (`pytest -q tests/ benchmarks/correctness/`):** **`375 passed in 106.86s`** (`0` failed, `0` skipped, [pytest_baseline_equiv_gpu.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/pytest_baseline_equiv_gpu.txt)).
  - **Collection Reconciliation vs `v5.0.0` ([pytest_gpu_v500_rc.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/validation_artifacts/v5.0.0/pytest_gpu_v500_rc.txt)):** `v5.0.0` had `358` tests (`267` in `tests/` + `91` in `benchmarks/correctness/`); adding `+8` (29A) + `+7` (29B) + `+2` (poisoned reclamation & COW telemetry) = **`375`**, with **`0` tests removed or relaxed**.
- **Strict 8-Model Regression (`python -m cutile_forge.cli regress --tier full` on `e29fcb4` with `PYTHONPATH=/var/tmp/arrhat_models/cutile_forge_p29`, [regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.json), [regress_full.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.md)):**
  - **3 PASS / 5 FAIL**, with **identical reported regression metrics** to shipped `v5.0.0` across all 8 models (`Mistral-7B: PASS, greedy=5/5, ppl=5.147`; `Qwen2.5-0.5B: FAIL, greedy=4/5, ppl=12.938`; `Mixtral-8x7B: FAIL, greedy=3/5, ppl=4.348`; `SigLIP: FAIL, max_abs_diff=0.1250`; `Whisper-Tiny: FAIL, max_abs_diff=0.3135`; `LLaVA-1.5: PASS, greedy=1/1`; `DiT-XL/2: PASS, cos=0.999999`; `Llama-2-70B: FAIL, greedy=4/5, ppl=4.815`). Does **not** by itself qualify the new shared-block serving paths, which are verified separately below.
- **Held-Out Shared-Block Serving Parity (`21/21`) & Worker-Thread `DispatchAuditSession` (`12/12`, `2151d4c`):**
  - Artifacts: [eval_phase29b_reconciliation_and_heldout.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/eval_phase29b_reconciliation_and_heldout.py), [phase29b_heldout_and_dispatch_audit.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/phase29b_heldout_and_dispatch_audit.md), [phase29b_heldout_and_dispatch_audit.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/phase29b_heldout_and_dispatch_audit.json).
  - Tested all `7` uncontaminated prompts (`hel_0_mid_53` .. `hel_6_long_2048`) × `3` KV formats (`fp16`, `bf16`, `fp8_e4m3fn`) = **`21` pairs** through live `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache` (`64` output tokens per condition):
    - **Token mismatches:** **`0`** across all `21/21` partial-hit pairs AND all `21/21` identical-prompt pairs (`kv_copy_count_delta = 0`, `cow_block_copies_delta = 0`, `shared_page_mutation_bytes_delta = 0`, `double_cache_advance_count_delta = 0`).
    - **Prefill logits FP64 cosine range:** `0.999998–0.999999` (`fp16`), `0.999984–0.999999` (`bf16`), `0.999783–0.999981` (`fp8_e4m3fn`).
  - **Worker-Thread `DispatchAuditSession(allow_fallback=False)` (`12/12` across `fp16`, `bf16`, `fp8_e4m3fn`):**
    - `prefix_hit_suffix_prefill`: `244` CuTile launches (`attention_gqa_paged_prefill_kernel=24`, `cutile_kv_cache_write{_fp8}_hm_kernel=24`, `rope_kernel=48`), `0` forbidden ATen compute ops.
    - `prefix_hit_read_only_prefill`: `220` CuTile launches (`attention_gqa_paged_prefill_kernel=24`, `rope_kernel=48`, **zero** KV cache writes), `0` forbidden ATen compute ops.
    - `decode_cudagraph_replay`: `0` eager CuTile launches (`CUDAGraph replay`), `graph_fallback_count = 0`, `0` forbidden ATen compute ops.
    - `decode_ungraphed_cached`: `293` CuTile launches (`attention_gqa_decode_pos_kernel=24`, `rope_qk_kv_write_pos{_fp8}_kernel=24`), `0` forbidden ATen compute ops.
  - **Inherited Phase 25 `5 x 256` Per-Format Qualification:** **`OPEN`** (tracked separately from Phase 29B).

---

## 5. Warm-Path (`shared_prefix_workload`) 7-Run HTTP SSE Results & Telemetry (`e29fcb4`)

**Completion:** `224 / 224` (`32/32` per run × 7, `0` rejected/errors). **Greedy output parity vs `29B pc=False`:** `0` mismatches across all `224` requests.

### 5.1 Per-Run Results & Prefix Telemetry (`29B enable_prefix_cache=True`)

| Run | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | Peak Alloc VRAM (MB) | Hits / Misses | Blocks Shared | Saved Tokens | `kv_copy_count` | `cow` | `evictions` | Est Idx B/blk | Leaked |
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

Estimated KV DRAM writes avoided per run: `390,070,272 bytes` (`372.0 MiB/run`), `shared_page_mutation_bytes = 0`, `double_cache_advance_count = 0`. Note that `96.5 B/block` is the **accounted metadata estimate** (`12,352 B` / 128 blocks); measured live CPython `sys.getsizeof` object-graph footprint for the same 128-block tree is `20,769 B` (`162.26 B/block`).
(`29B pc=False` control on SP: mean throughput `2755.65 tok/s`, median `3014.97 tok/s`, CV `25.54%` with R4=`1160.20` spike; TTFT p50 mean `169.72 ms`, median `140.06 ms`; peak alloc VRAM mean `2526.66 MB`.)

> **Variance & Statistical Disclosure (`N = 7`, R2 & R7 retained):** Under the 32-connection concurrent burst arrival (`0..80 ms`), `29B pc=True` R2 (`1366.83 tok/s`), `29B pc=False` R4 (`1160.20 tok/s`), and `v5.0.0 pc=False` R7 (`810.77 tok/s`) each experienced one scheduling/queueing spike while 6/7 runs achieved tight steady state (`29B pc=True`: `4636.19..4713.70 tok/s`, TTFT p50 `24.15..25.45 ms`). Because frozen `thresholds_addendum.json` requires `df = 6` full-7 paired CIs (`CI95_low > 0%` and `CI95_low > 2 * ref_CV%`), the existing `N = 7` run series passes `thresholds.json` vs `v5.0.0 pc=True` (`+48.53%` throughput, `+63.75%` TTFT p50) but **FAILS** the `v5.0.0 pc=True` TTFT p50 noise-floor rule (`+15.20% <= 28.15%`), both `v5.0.0 pc=False` dual-baseline CIs (`[-66.91%, +254.11%]` throughput, `[-8.84%, +122.40%]` TTFT p50), and the `29B pc=False` same-codebase diagnostic CIs due to low statistical power (`0.034..0.186`) from those single-run outliers (`MDE_80% = 55.29%..219.93%`). Per Addendum §4, `R1..R6` is retained as `DESCRIPTIVE_ONLY` and a non-significant `N = 7` CI must not be mischaracterized as "no effect" or hidden as PASS.

---

## 6. Cold-Path (`mixed_length_trace`) 7-Run HTTP SSE Results & Overheads (`e29fcb4`)

**Completion:** `336 / 336` (`48/48` per run × 7, `0` rejected/errors). **Greedy output parity vs `29B pc=False`:** `0` mismatches across all `336` requests. `0` hits / `48` misses per run, `kv_copy_count = 0`, `leaked_blocks = 0`, accounted metadata estimate `index_bytes_per_cached_block = 96.13 B`.

| Mode | Throughput Mean ± SD (CV%) | TTFT p50 Mean ± SD (CV%) | TTFT p99 Mean | Pooled Active-Decode ITL p99 Mean ± SD | Peak Alloc VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| **`29B pc=True`** | **3404.58 ± 18.86** (`0.55%`) | **48.06 ± 0.96 ms** (`1.99%`) | 206.30 ms | 42.82 ± 1.98 ms | **2055.60** |
| **`29B pc=False`** | **3413.63 ± 14.87** (`0.44%`) | **47.05 ± 1.09 ms** (`2.31%`) | 204.53 ms | 41.71 ± 2.10 ms | **2055.60** |
| `v5.0.0 pc=True` | 3471.12 ± 18.96 (`0.55%`) | 53.11 ± 0.91 ms (`1.71%`) | 206.75 ms | 42.19 ± 0.50 ms | 3053.02 |
| `v5.0.0 pc=False` | 3625.27 ± 35.00 (`0.97%`) | 44.99 ± 2.38 ms (`5.29%`) | 179.30 ms | 37.98 ± 2.50 ms | 2817.17 |

- **Paired Cold-Path Overheads (`29B pc=True` vs `29B pc=False`, `N = 7`, `df = 6`):**
  - **Throughput loss:** **`+0.2616%`** (`95% CI [-0.6322%, +1.1555%]`, limit `<= 3.0%` -> **PASS**)
  - **TTFT p50 overhead:** **`+2.1731%`** (`95% CI [+0.1609%, +4.1853%]`, limit `<= 5.0%` -> **PASS**)
  - **Peak allocated VRAM overhead:** **`0.0000%`** (`2055.60` vs `2055.60 MB`, limit `<= 5.0%` -> **PASS**)
  - **Peak VRAM vs `v5.0.0 pc=True`:** **`-32.6699%`** (`2055.60` vs `3053.02 MB`, limit `<= +5.0%` -> **PASS**)
  - Note on unchunked ITL p99 (`42.82 ms`): reducing active-decode ITL p99 below `20 ms` (and `>= 35%` vs `v5.0.0` / `>= 25%` vs unchunked `29B`) is in scope of **Work Package 29C (`OUT_OF_SCOPE_29B (29C_HOLD)`)**.

---

## 7. Dedicated Fully-Cached Exact-Block HTTP SSE Check (`e29fcb4`)

Using a crafted `32`-token (`2 × 16`) exact-block prompt on the live `enable_prefix_cache=True` HTTP SSE server (`Request 1` populates cache, `Request 2` hits all `32` tokens with `allow_full_prompt=True` + 1-token `read_only_kv=True` final pass):
- `effective_prompt_tokens = 32` (`expected_blocks = 2`), `req2_saved_tokens = 32` (`matched_all_blocks = True`, `req2_hits = 1`)
- `token_mismatches = 0`, `kv_copy_count = 0`, `shared_page_mutation_bytes = 0`, `double_cache_advance_count = 0`, `leaked_blocks = 0`.

---

## 8. Reconciled Binding Gate Matrix (Machine-Generated) & Scope Status

Reconciled verbatim from [phase29b_gate_reconciliation.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/phase29b_gate_reconciliation.md) and [phase29b_gate_reconciliation.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/phase29b_gate_reconciliation.json) against frozen `phase29/thresholds.json` (`5437ff7`, blob `d109753421b6`) and `phase29/thresholds_addendum.json` (`3b82188`, blob `8c7369ada4f3`):

| Gate source | Comparison | Estimator | Result | Uncertainty | Comparator | Verdict |
|---|---|---|---|---|---|---|
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: shared_prefix_workload.throughput_gain_pct` | 29B pc=True vs v5.0.0 pc=True (N=7 paired, SP; R2 retained) | Mean of paired % effects (+ ratio-of-means & median-vs-median) | paired_mean=+48.5262%, ratio_of_means=+48.9811%, median_vs_median=+63.8420% | 95% CI [+8.1729%, +88.8795%]; ref_CV=2.4967%, 2*ref_CV=4.9934%; MDE_80%=55.29%, shift_power@15%=0.0876, nct_power@15%=0.1175 | `paired_mean >= 15.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: shared_prefix_workload.ttft_p50_reduction_pct` | 29B pc=True vs v5.0.0 pc=True (N=7 paired, SP; R2 retained) | Mean of paired % effects (+ ratio-of-means & median-vs-median) | paired_mean=+63.7501%, ratio_of_means=+60.6925%, median_vs_median=+83.8919% | 95% CI [+15.2033%, +112.2968%]; MDE_80%=66.52%, shift_power@25%=0.1401, nct_power@25%=0.186 | `paired_mean >= 25.0% AND CI95_low > 0%` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: statistical_protocol.noise_floor_rule (vs v5.0.0 pc=True TTFT p50)` | 29B pc=True vs v5.0.0 pc=True (N=7 paired, SP TTFT p50) | Lower bound of df=6 paired 95% CI vs 2 * baseline between-run CV% | CI95_low=+15.2033% vs 2*ref_CV=28.1454% | ref_mean=157.3451 ms, ref_sd=22.1427 ms, ref_CV=14.0727% (2*ref_CV=28.1454%) | `CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.shared_prefix_dual_baseline_requirement (throughput)` | 29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | paired_mean=+93.5997%, ratio_of_means=+47.9392%, median_vs_median=+46.4951% | 95% CI [-66.9145%, +254.1139%]; ref_CV=31.6804%, 2*ref_CV=63.3608%; MDE_80%=219.93%, shift_power@15%=0.0342, nct_power@15%=0.0388 | `mean >= 15.0% AND median >= 15.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.shared_prefix_dual_baseline_requirement (ttft_p50)` | 29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | paired_mean=+56.7802%, ratio_of_means=+68.3468%, median_vs_median=+81.0285% | 95% CI [-8.8389%, +122.3992%]; ref_CV=85.0674%, 2*ref_CV=170.1348%; MDE_80%=89.91%, shift_power@25%=0.0903, nct_power@25%=0.1213 | `mean >= 25.0% AND median >= 25.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: power_and_mde_protocol.high_variance_control_disclosure` | 29B pc=True vs v5.0.0 pc=False (R1..R6 sensitivity, df=5; R2 still in treatment) | Descriptive mean of paired % effects (df=5) | TP paired_mean=+29.6582% (ratio=+29.7285%); TTFT50 paired_mean=+50.2996% (ratio=+48.6951%) | TP CI95 [-14.9056%, +74.2219%]; TTFT50 CI95 [-28.8485%, +129.4476%] | `Descriptive sensitivity only (cannot replace N=7 primary gate)` | **DESCRIPTIVE_ONLY** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: same_codebase_warm_diagnostic` | 29B pc=True vs 29B pc=False same-codebase control (N=7 paired, SP; R2 & R4 retained) | Mean of paired % effects + ratio-of-means % + median-vs-median % | TP paired_mean=+75.0495% (ratio=+52.8084%, med=+55.2311%); TTFT50 paired_mean=+56.4990% (ratio=+63.5588%, med=+82.2243%) | TP CI95 [-26.5005%, +176.5995%] (ref_CV=25.54%, MDE_80%=139.14%); TTFT50 CI95 [-8.8705%, +121.8685%] (ref_CV=56.14%, MDE_80%=89.57%) | `TP >= 15% & TTFT50 >= 25% & CI95_low > 0% (diagnostic)` | **FAIL** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: cold_path_overhead_limits.cold_path_throughput_loss_pct_vs_cache_disabled_max` | 29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace) | Mean of paired % throughput loss | +0.2616% | 95% CI [-0.6322%, +1.1555%] | `<= 3.0%` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: cold_path_overhead_limits.cold_path_ttft_p50_overhead_pct_vs_cache_disabled_max` | 29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace) | Mean of paired % TTFT p50 increase | +2.1731% | 95% CI [+0.1609%, +4.1853%] | `<= 5.0%` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: cold_path_overhead_limits.cold_path_peak_vram_increase_pct_vs_cache_disabled_max` | 29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace) | Mean of paired % peak alloc VRAM increase | +0.0000% (2055.60 vs 2055.60 MB) | SD = 0.0000% | `<= 5.0%` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: memory.peak_vram_allocated_increase_pct` | 29B pc=True vs v5.0.0 pc=True (N=7 paired, SP & MX) | Mean of paired % peak alloc VRAM delta | SP=-41.0178% (2028.95 vs 3442.60 MB); MX=-32.6699% (2055.60 vs 3053.02 MB) | SP CI95 [-42.6489%, -39.3866%]; MX SD=0.0000% | `<= 5.0%` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: memory.leaked_blocks_after_trace` | 29B pc=True & pc=False across all 28 trace runs (SP + MX) | Exact sum of owned + shared + retiring + active_requests post-run | 0 | Deterministic count across 28/28 runs | `== 0` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.minimum_successful_request_rate` | 29B pc=True & pc=False offered vs completed HTTP SSE requests | Exact completed / offered ratio | SP=224/224 (1.0), MX=336/336 (1.0), 0 rejected (both pc=True and pc=False) | Deterministic count across 28/28 runs | `== 1.0` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: addendum_gates.fully_cached_identical_prompt_gate` | 29B pc=True exact 32-tok prompt Req2 vs Req1 on live HTTP SSE server | Exact token mismatch & mutation-byte counts | token_mismatches=0, saved=32/32, shared_page_mutation_bytes=0, double_cache_advance_count=0 | Exact byte/counter assertion | `token_mismatches == 0 AND mutation_bytes == 0 AND double_cache_advance == 0` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: isolation.cross_tenant_prefix_hits & cross_request_mixed_trace_output_mismatches` | 29B pc=True vs pc=False (test_29b_5 + concurrent HTTP SP & MX traces) | Exact mismatch & cross-tenant hit counts | cross_tenant_hits=0, SP_parity_mismatches=0, MX_parity_mismatches=0 | Exact count across 224 SP + 336 MX requests + test_29b_5 | `== 0` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: parity.cached_vs_uncached_token_mismatches` | 29B ContinuousBatchScheduler warm vs cold across 7 heldout_prompts x 3 dtypes (fp16, bf16, fp8_e4m3fn) | Exact greedy token mismatches (partial prefix hit & identical prompt hit) | total_token_mismatches=0 (across 21 pairs x 2 modes x 64 tokens) | Deterministic greedy token-by-token comparison (2151d4c) | `== 0` | **PASS** |
| `phase29/thresholds_addendum.json @ 3b82188 (blob 8c7369ada4f3) :: disclosed_workload_deviation.expected_reusable_prefix_blocks` | 29B pc=True across 7/7 SP HTTP runs (32 requests/run, 64 reusable blocks/hit) | Exact per-run sum of hits, physical blocks_shared, and kv_copy_count | hits=31/32, blocks_shared=1984 (= 31 * 64), kv_copy_count=0 | Deterministic across 7/7 timed SP runs | `hits == 31 AND blocks_shared == 1984 AND kv_copy_count == 0` | **PASS** |
| `phase29/thresholds.json @ 5437ff7 & thresholds_addendum.json @ 3b82188 :: mixed_length_chunked_prefill_workload.active_decode_itl_p99_ms & relative_itl_p99_gates` | 29B unchunked pc=True baseline (pre-29C; mixed_length_trace) | Pooled per-token active-decode ITL p99 across N=7 runs | 42.8162 ms (unchunked baseline before 29C) | 95% CI [40.9893, 44.6430] ms; CV=4.6135% | `<= 20.0 ms AND >= 35% vs v5.0.0 AND >= 25% vs unchunked 29B (evaluated at 29C)` | **OUT_OF_SCOPE_29B (29C_HOLD)** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: mixed_length_chunked_prefill_workload.ttft_p99_regression_pct_vs_unchunked` | 29B unchunked pc=True baseline (pre-29C; mixed_length_trace) | Run-level TTFT p99 ms mean & 95% CI (unchunked reference for 29C) | 206.2960 ms (unchunked baseline before 29C) | 95% CI [203.0997, 209.4923] ms; SD=3.4560 ms | `<= +15.0% regression vs unchunked (evaluated at 29C)` | **OUT_OF_SCOPE_29B (29C_HOLD)** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: mixed_length_chunked_prefill_workload.queue_wait_max_ms` | 29B unchunked pc=True baseline (pre-29C; mixed_length_trace) | Run-level maximum single-request queue wait (ms) across 48 requests/run | 180.5857 ms (max observed=183.0844 ms) | 95% CI [178.2775, 182.8940] ms; SD=2.4958 ms | `<= 2000.0 ms (evaluated at 29C)` | **OUT_OF_SCOPE_29B (29C_HOLD)** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: parity.chunked_vs_unchunked_{token_mismatches,logits_min_cosine,logits_max_abs_diff}` | Chunk sizes {24, 50, 64, 256} vs unchunked (29C scope) | Greedy token mismatches, FP64 logit cosine similarity, max abs diff | NOT_EVALUATED (awaiting 29C authorization) | n/a | `mismatches == 0 AND cos >= 0.9999 AND max_abs_diff <= 0.05` | **OUT_OF_SCOPE_29B (29C_HOLD)** |
| `phase29/thresholds.json @ 5437ff7 (blob d109753421b6) :: parity.exact_sparse_vs_dense_token_mismatches` | Exact block-skipping sparse attention vs dense reference (29E scope) | Greedy token mismatches | DEFERRED (29E track) | n/a | `== 0` | **DEFERRED (29E)** |

### Summary of Scope & Open Decisions
- **In-scope functional/memory/cold-path/held-out/isolation checks (`12` rows):** **`12 PASS`** (including `21/21` held-out shared-block serving parity, `12/12` `DispatchAuditSession(allow_fallback=False)` checks with `0` forbidden ops, poisoned `zero_init=False`, `31 x 64 = 1,984` shared blocks with `kv_copy_count == 0`, `leaked_blocks == 0`, and cold-path overheads within `3%`/`5%`).
- **In-scope statistical warm-path rows (`4` binding checks + `1` descriptive sensitivity row):** **`4 FAIL`**, **`1 DESCRIPTIVE_ONLY`**, driven by high single-run burst variance (`R2` in `29B pc=True`, `R4` in `29B pc=False`, `R7` in `v5.0.0 pc=False`) at `N = 7`. We did **not** collect extra runs or drop outliers from primary estimators.
- **29C / 29E rows (`5` rows):** **`4 OUT_OF_SCOPE_29B (29C_HOLD)`**, **`1 DEFERRED (29E)`**.
- **Phase Status & Next Gate:** **STOPPING HERE FOR 29B REVIEW.** Work Package `29C` has **NOT** started; awaiting review ruling on `29B` sign-off (or waiver/re-measurement policy for `N=7` burst-variance statistical CIs) before touching `29C`. Phase 25 `5 x 256` per-format standalone qualification remains `OPEN`; `29D` design-only; `29E` `DEFERRED`; Phase 27 `BLOCKED: hardware (1 GPU)`; container runtime validation `UNVALIDATED / BLOCKED`.
