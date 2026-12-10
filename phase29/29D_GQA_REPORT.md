  # Phase 29D Report: GQA-Aware Grouped Decode Attention

  - **Worktree:** `/var/tmp/arrhat_models/cutile_forge_p29` (branch `phase29-v5.1.0`)
  - **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
  - **Audit & Baseline Commit:** `cf6f144264a0e6f4108ad82f8ee6bf458a8c90b3` (`cf6f144`, [29D_GQA_AUDIT.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_GQA_AUDIT.md); pre-29D baseline measurements recorded at `6a8022db2436ef11104f9c7805943a01e875d764`, identical `cutile_forge/` tree to `cf6f144`)
  - **Pre-Implementation Passing Reference/Parity Suite Commit:** `736686050fc5fd55a97b6cf9a90f278344d52dae` (`7366860`, [test_phase29d_gqa_parity.py](file:///var/tmp/arrhat_models/cutile_forge_p29/tests/test_phase29d_gqa_parity.py), `31 passed in 13.49s` logged in [29D_tests_before_impl.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_tests_before_impl.txt); no failing repro preceded this optimization)
  - **Grouped Kernel Implementation Commit:** `76df6560e64db8909a913fef3c96683684d06a10` (`76df656`, [attention_gqa.py](file:///var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/kernels/attention_gqa.py))
  - **Launch-Path Trace & Provenance Artifact:** [29d_launch_traces.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_launch_traces.json) via [trace_phase29d_launch_paths.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/trace_phase29d_launch_paths.py)
  - **Imported Module Provenance (`cutile_forge.__file__`):**
    - Pre-`76df656` trace import: `/tmp/cutile_p29_cf6f144/cutile_forge/__init__.py` (`6a8022db2436ef11104f9c7805943a01e875d764`, temporary clean worktree removed after trace)
    - Post-`76df656` trace & evaluation import: `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py` (`76df6560e64db8909a913fef3c96683684d06a10`)
    - Regression before vs. after artifacts: [29b_eval regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.json) (`e29fcb4cf9051b238939288f4e768ffc4527e8ae`) vs. [29d_eval regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/regress_check/regress_full.json) (`76df6560e64db8909a913fef3c96683684d06a10`)
    - Benchmark before vs. after artifacts: [29d_gqa_audit_baseline.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_gqa_audit_baseline.json) (`6a8022db2436ef11104f9c7805943a01e875d764`) vs. [29d_gqa_treatment_7runs.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_gqa_treatment_7runs.json) (`76df6560e64db8909a913fef3c96683684d06a10`)
  - **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
  - **Status:** **29D CLOSURE READY — ALL 29D CONDITIONS MET (`15/15` FROZEN GATES PASS)** (`29E` `DEFERRED`; Phase 27 `BLOCKED`; container runtime `UNVALIDATED (BLOCKED)`; inherited Phase 25 `5 x 256` per-format standalone qualification `OPEN`; **NO** version bump, merge, tag, or push).

  ---

  ## 1. Implementation Scope & Measurement Caveats

  1. **Kernel Change (`cutile_forge/kernels/attention_gqa.py` @ `76df656`):**
    - Added `attention_gqa_grouped_decode_pos_kernel` with `grid = (1, B * H_kv, 1)` (`1` CTA per `(batch_slot, kv_head)` instead of `(1, B * H_q, 1)`).
    - `fused_attention_gqa_decode_pos` dispatches to the grouped kernel whenever `1 < gqa_ratio <= 16` (`q.view(B * H_kv, G, D)`, `out.view(B * H_kv, G, D)` padded in `bq = 16`), loading K/V tiles and FP8 KV scales **once per KV head** across all `G` query heads in the group. MHA (`G == 1`) and `G > 16` continue on `attention_gqa_decode_pos_kernel`.
    - **Strict Scope Limit:** Measured improvements apply **only** to `fused_attention_gqa_decode_pos` for `1 < G <= 16` on the tested FP16 checkpoints (`Qwen/Qwen2.5-0.5B`, `unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-2b-it`) and GPTQ-4bit with FP16 KV (`Mistral-7B-4bit`) at the tested batch sizes and context lengths (`S_kv in [512, 2048]`, `B in [1, 8, 16, 32]`). Split-K decode (`flash_decoding_split_kv_kernel`) and prefill (`attention_gqa_kernel`) still use per-query-head loads; this is **not** a general GQA or system-wide KV-bandwidth reduction. fp8_e4m3fn KV is verified for parity (Section 2), not for throughput; the fp8 KV throughput delta was not measured in 29D.
  2. **Analytic vs. Hardware DRAM Labeling:**
    - Because `ncu` hardware counters remain blocked (`ERR_NVGPUCTRPERM`), all KV-byte figures and `75%–87.5%` reductions below are **analytically estimated logical kernel load-volume estimates** (CTA load requests issued by kernels), **not measured physical DRAM savings** (L2 cache reuse reduces physical DRAM reads below issued CTA load volumes).
  3. **Runtime Opt-Out Decision (`Condition 6`):**
    - **No runtime opt-out flag:** `fused_attention_gqa_decode_pos` has **no** environment variable or config flag to disable `attention_gqa_grouped_decode_pos_kernel` and fall back to `attention_gqa_decode_pos_kernel`. Grouped dispatch is a deterministic pure-GQA CTA remapping for `1 < G <= 16` (`G == 1` and `G > 16` remain on `attention_gqa_decode_pos_kernel`) verified at `>= 0.99999` head-expanded parity with zero numerical shift on `Mistral-7B`; omitting a runtime toggle avoids maintaining an unvalidated fallback configuration matrix (recorded in [OPERATIONAL_LIMITS.md](file:///var/tmp/arrhat_models/cutile_forge_p29/docs/OPERATIONAL_LIMITS.md)).

  ---

  ## 2. Head-Expanded Parity, Layout Coverage & Test Suites (`76df656`)

  - **Pre-implementation passing reference/parity suite (`7366860`):** `pytest -q tests/test_phase29d_gqa_parity.py` passed **`31 passed in 13.49s`** before implementation ([29D_tests_before_impl.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_tests_before_impl.txt)). No failing repro preceded this optimization (the suite served as a head-expanded parity guard rather than a failing repro).
  - **Post-implementation (`76df656` + CI dispatch guard):** Added `test_29d_grouped_kernel_dispatch_assertion` (`G in {3, 4, 7, 8}`) verifying `attention_gqa_grouped_decode_pos_kernel` is launched and `attention_gqa_decode_pos_kernel` is never called; `pytest -q tests/test_phase29d_gqa_parity.py` -> **`35 passed in 1.90s`** (prior 31-test suite on `76df656`: `31 passed in 13.52s` in [29D_tests_after_impl.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_tests_after_impl.txt)) covering:
    - Exact FP64 head-expanded (`repeat_interleave(G)`) reference parity across `G in {1, 3, 4, 7, 8}` (`(4,4)`, `(9,3)` non-power-of-2, `(32,8)`, `(14,2)` odd non-power-of-2, `(8,1)`) in `fp16` and `bf16` (`cosine >= 0.99999`).
    - Padded `D in {64, 96, 128, 256}` (`D=96 -> d_pad=128`) and odd/unaligned `G in {3, 7, 8}` inside `bq=16`.
    - Non-contiguous shuffled `DynamicBlockPool`-style page tables (`shared_pool=True`, `block_size=16`) with ragged `pos_ptr = [17, 63, 129, 255]`.
    - Sliding window clipping (`sliding_window=128` at `s_kv=300`) in both `fp16` and `fp8_e4m3fn` with per-token `k_scales`/`v_scales`.
    - Strict `DispatchAuditSession(allow_fallback=False, enforce=True)`: `0` forbidden ATen ops, `1` CuTile kernel launch.
  - **Full Code-Quality & Baseline-Equivalent Suites (`76df656`):**
    - `black --check`, `ruff check`, `mypy --ignore-missing-imports cutile_forge/` (`101` source files): **`0` issues**.
    - CPU suite (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`): **`254 passed, 156 skipped in 19.61s`** ([pytest_baseline_equiv_cpu.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/pytest_baseline_equiv_cpu.txt)).
    - GPU suite (`pytest -q tests/ benchmarks/correctness/`): **`410 passed in 137.75s`** (`0` failed, `0` skipped — [pytest_baseline_equiv_gpu.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/pytest_baseline_equiv_gpu.txt)).

  ---

  ## 3. Launch-Path Provenance & Strict 8-Model Regression Comparison (Before vs. After `76df656`)

  Live `cuda.tile.launch` traces were captured via [trace_phase29d_launch_paths.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/trace_phase29d_launch_paths.py) ([29d_launch_traces.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_launch_traces.json)), comparing `/tmp/cutile_p29_cf6f144/cutile_forge/__init__.py` (`6a8022db2436ef11104f9c7805943a01e875d764`, identical `cutile_forge/` tree to `cf6f144`) against `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py` (`76df6560e64db8909a913fef3c96683684d06a10`).

  ### 3.1 Live `ct.launch` Kernel Traces (Before vs. After `76df656`)

  | Checkpoint / Path | Config | Before `76df656` (`6a8022d`) | After `76df656` (`phase29-v5.1.0`) |
  |---|---|---|---|
  | `Qwen/Qwen2.5-0.5B` (FP16) | `B=32`, `H_q=14`, `H_kv=2`, `G=7` | `attention_gqa_decode_pos_kernel` `grid=[1, 448, 1]` | `attention_gqa_grouped_decode_pos_kernel` `grid=[1, 64, 1]` (`24` iso; `144` captures `[2,4,8,16,32,64]`) |
  | `unsloth/Llama-3.2-1B-Instruct` (FP16) | `B=32`, `H_q=32`, `H_kv=8`, `G=4` | `attention_gqa_decode_pos_kernel` `grid=[1, 1024, 1]` | `attention_gqa_grouped_decode_pos_kernel` `grid=[1, 256, 1]` (`16` iso; `96` captures `[8..256]`) |
  | `unsloth/gemma-2b-it` (FP16) | `B=16`, `H_q=8`, `H_kv=1`, `G=8` | `attention_gqa_decode_pos_kernel` `grid=[1, 128, 1]` | `attention_gqa_grouped_decode_pos_kernel` `grid=[1, 16, 1]` (`18` iso; `108` captures `[1..16]`) |
  | `Mistral-7B-4bit` (GPTQ + FP16 KV) | `B=16`, `H_q=32`, `H_kv=8`, `G=4` | `attention_gqa_decode_pos_kernel` `grid=[1, 512, 1]` | `attention_gqa_grouped_decode_pos_kernel` `grid=[1, 128, 1]` (`32` iso; `192` captures `[8..128]`) |
  | `Mistral-7B` (`regress._eval_mistral_native`) | `B=1`, `H_q=32`, `H_kv=8`, `G=4` | `attention_gqa_decode_pos_kernel` `grid=[1, 32, 1]` | `NativeModelRuntime.__init__`: `[]` (lazy capture); `rt.generate()`: `attention_gqa_grouped_decode_pos_kernel` `grid=[1, 8, 1]` (`64` launches) + `attention_gqa_kernel` `grid=[1, 32, 1]` (`32` prefill) |

  ### 3.2 Strict 8-Model Regression Dispatch Classification & Raw Results

  Under unchanged strict gates, `cutile-forge regress --tier full` was compared between before-artifact [29b_eval regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29b_eval/regress_check/regress_full.json) (`e29fcb4cf9051b238939288f4e768ffc4527e8ae`) and after-artifact [29d_eval regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/regress_check/regress_full.json) (`76df6560e64db8909a913fef3c96683684d06a10`; [regress_full.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/regress_check/regress_full.md)). Only `Mistral-7B` (`_eval_mistral_native`) reaches `attention_gqa_grouped_decode_pos_kernel`; the other 7 models run through unchanged `fused_attention_gqa` paths and therefore establish **non-regression**, not grouped-kernel full-generation parity. **Every model retained `gates_eq=True` and `mismatches_eq=True` (`3 PASS / 5 FAIL`, zero numerical shift, zero new failures):**

  | Model | Gate Status | Measured Dispatch Path | Reaches Grouped Kernel? | Evidentiary Role |
  |---|---|---|---|---|
  | `Mistral-7B` | `PASS` | `NativeModelRuntime -> fused_attention_gqa_decode_pos -> attention_gqa_grouped_decode_pos_kernel (grid=(1, 8, 1) at B=1)` | Yes | Exercises grouped decode kernel in CUDA-graphed full `5 x 256` generation |
  | `Qwen2.5-0.5B` | `FAIL` | `UnifiedModelExecutor -> model_graph.fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel` | No | Non-regression check only (unchanged path) |
  | `Mixtral-8x7B` | `FAIL` | `Mistral7B.forward(backend='cutile') -> fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel` | No | Non-regression check only (unchanged path) |
  | `Llama-2-70B` | `FAIL` | `Mistral7B.forward(backend='cutile') -> fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel` | No | Non-regression check only (unchanged path) |
  | `SigLIP ViT-B/16` | `FAIL` | `UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA encoder)` | No | Non-regression check only (unchanged path) |
  | `Whisper-Tiny` | `FAIL` | `UnifiedModelExecutor -> audio_seq2seq.fused_attention_gqa -> attention_gqa_kernel (MHA encoder)` | No | Non-regression check only (unchanged path) |
  | `LLaVA-1.5` | `PASS` | `UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA)` | No | Non-regression check only (unchanged path) |
  | `DiT-XL/2` | `PASS` | `UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA)` | No | Non-regression check only (unchanged path) |

  | Model | Status (Before -> After) | Cosine (`cos` / Gate Raw) | `max_abs_diff` | PPL (`cu vs ref` / `ppl_rel_diff`) | Greedy Matches | Mismatch Diagnostics (`before == after`) |
  |---|---|---|---|---|---|---|
  | `Mistral-7B` | `PASS` -> `PASS` | `1.000000` (`0.99999952`) -> `1.000000` (`0.99999952`) | `0.0244` -> `0.0244` | `5.1475 vs 5.1473` (`2.897e-5`) -> **identical** | `5/5 (100.0%)` -> `5/5 (100.0%)` | `[]` == `[]` |
  | `Qwen2.5-0.5B` | `FAIL` -> `FAIL` | `0.999997` (`0.99999750`) -> `0.999997` (`0.99999750`) | `0.0366` -> `0.0366` | `12.9381 vs 12.9413` (`2.510e-4`) -> **identical** | `4/5 (99.92%)` -> `4/5 (99.92%)` | Prompt 0 step 97 `ONE_SIDED_TIE` (1 ULP `0.015625`), identical |
  | `Mixtral-8x7B` | `FAIL` -> `FAIL` | `0.999995` (`0.99999458`) -> `0.999995` (`0.99999458`) | `0.0566` -> `0.0566` | `4.3484 vs 4.3427` (`1.313e-3`) -> **identical** | `3/5 (99.84%)` -> `3/5 (99.84%)` | Same 2 prompt divergences (step 45 `ONE_SIDED_TIE`, `SUBSTANTIVE_DIVERGENCE`), identical |
  | `SigLIP ViT-B/16` | `FAIL` -> `FAIL` | `0.999979` (`0.99997926`) -> `0.999979` (`0.99997926`) | `0.1250` -> `0.1250` | n/a | n/a | `max_abs_diff < 0.05` FAIL, identical |
  | `Whisper-Tiny` | `FAIL` -> `FAIL` | `0.999996` (`0.99999583`) -> `0.999996` (`0.99999583`) | `0.31348` -> `0.31348` | n/a | n/a | `max_abs_diff < 0.1` FAIL, identical |
  | `LLaVA-1.5` | `PASS` -> `PASS` | `1.000000` (`0.99999982`) -> `1.000000` (`0.99999982`) | `0.0156` -> `0.0156` | n/a | `16/16 (100.0%)` -> `16/16 (100.0%)` | `None` == `None` |
  | `DiT-XL/2` | `PASS` -> `PASS` | `0.999999` (`0.99999863`) -> `0.999999` (`0.99999863`) | `0.00439` -> `0.00439` | n/a | n/a | `None` == `None` |
  | `Llama-2-70B` | `FAIL` -> `FAIL` | `0.999998` (`0.99999797`) -> `0.999998` (`0.99999797`) | `0.0254` -> `0.0254` | `4.8154 vs 4.8143` (`2.381e-4`) -> **identical** | `4/5 (99.92%)` -> `4/5 (99.92%)` | Prompt 2 step 124 `ONE_SIDED_TIE` (1 ULP `0.015625`), identical |

  ---

  ## 4. Real-Checkpoint `N = 7` Decode Latency & Throughput Comparison (`cf6f144` vs. `76df656`)

  All KV byte columns below are **analytically estimated kernel load volumes**, **not measured physical DRAM traffic** ([29d_gqa_treatment_7runs.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_gqa_treatment_7runs.json), [29d_comparison_summary.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_comparison_summary.md)):

  | Checkpoint (`G`) | `B` | `S_kv` | Analytic Issued KV (Before -> After) | Attn ms (Before -> After) | Attn Delta (95% CI) | E2E `tok/s` (Before -> After) | E2E Delta (95% CI) |
  |---|---:|---:|---|---|---|---|---|
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 1 | 512 | 42.00 -> 6.00 MB (`-85.7%`) | 0.336 -> 0.312 | **+7.26%** `[+6.95%, +7.56%]` | 730.6 -> 739.7 | **+1.25%** `[+0.12%, +2.38%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 1 | 2048 | 168.00 -> 24.00 MB (`-85.7%`) | 0.940 -> 0.942 | **-0.22%** `[-2.47%, +2.02%]` | 526.2 -> 527.6 | **+0.26%** `[-1.35%, +1.88%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 8 | 512 | 336.00 -> 48.00 MB (`-85.7%`) | 0.340 -> 0.319 | **+6.27%** `[+6.18%, +6.35%]` | 5642.3 -> 5702.6 | **+1.07%** `[+0.29%, +1.84%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 8 | 2048 | 1344.00 -> 192.00 MB (`-85.7%`) | 0.981 -> 0.946 | **+3.57%** `[+1.32%, +5.82%]` | 4086.4 -> 4117.1 | **+0.75%** `[-1.23%, +2.73%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 16 | 512 | 672.00 -> 96.00 MB (`-85.7%`) | 0.400 -> 0.319 | **+20.29%** `[+20.10%, +20.49%]` | 10683.8 -> 11194.2 | **+4.78%** `[+3.41%, +6.14%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 16 | 2048 | 2688.00 -> 384.00 MB (`-85.7%`) | 1.183 -> 0.949 | **+19.73%** `[+17.00%, +22.46%]` | 7383.3 -> 8140.2 | **+10.25%** `[+8.65%, +11.85%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 32 | 512 | 1344.00 -> 192.00 MB (`-85.7%`) | 0.632 -> 0.288 | **+54.42%** `[+54.26%, +54.58%]` | 15414.5 -> 18401.2 | **+19.38%** `[+19.30%, +19.45%]` |
  | `Qwen/Qwen2.5-0.5B` (`7x`) | 32 | 2048 | 5376.00 -> 768.00 MB (`-85.7%`) | 2.195 -> 0.882 | **+59.81%** `[+55.45%, +64.16%]` | 8928.2 -> 13134.2 | **+47.11%** `[+39.23%, +54.99%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 1 | 512 | 64.00 -> 16.00 MB (`-75.0%`) | 0.224 -> 0.211 | **+6.02%** `[+5.61%, +6.43%]` | 466.2 -> 480.6 | **+3.08%** `[+0.72%, +5.45%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 1 | 2048 | 256.00 -> 64.00 MB (`-75.0%`) | 0.621 -> 0.601 | **+3.25%** `[-1.81%, +8.31%]` | 412.4 -> 410.9 | **-0.38%** `[-0.77%, +0.01%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 8 | 512 | 512.00 -> 128.00 MB (`-75.0%`) | 0.271 -> 0.220 | **+18.77%** `[+18.68%, +18.87%]` | 3557.0 -> 3764.6 | **+5.84%** `[+0.07%, +11.60%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 8 | 2048 | 2048.00 -> 512.00 MB (`-75.0%`) | 0.765 -> 0.620 | **+19.01%** `[+16.95%, +21.08%]` | 3101.8 -> 3228.1 | **+4.07%** `[+3.43%, +4.72%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 16 | 512 | 1024.00 -> 256.00 MB (`-75.0%`) | 0.487 -> 0.244 | **+49.80%** `[+49.76%, +49.85%]` | 6400.7 -> 7294.1 | **+13.96%** `[+7.59%, +20.33%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 16 | 2048 | 4096.00 -> 1024.00 MB (`-75.0%`) | 1.426 -> 0.727 | **+49.04%** `[+48.42%, +49.67%]` | 4793.7 -> 6083.8 | **+26.91%** `[+26.53%, +27.29%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 32 | 512 | 2048.00 -> 512.00 MB (`-75.0%`) | 0.754 -> 0.403 | **+46.61%** `[+46.57%, +46.64%]` | 10329.2 -> 11711.8 | **+13.38%** `[+6.06%, +20.71%]` |
  | `unsloth/Llama-3.2-1B-Instruct` (`4x`) | 32 | 2048 | 8192.00 -> 2048.00 MB (`-75.0%`) | 2.656 -> 1.369 | **+48.45%** `[+48.09%, +48.80%]` | 6436.0 -> 8972.2 | **+39.41%** `[+36.20%, +42.61%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 1 | 512 | 72.00 -> 9.00 MB (`-87.5%`) | 0.916 -> 0.748 | **+18.31%** `[+15.19%, +21.43%]` | 229.2 -> 232.4 | **+1.40%** `[-5.45%, +8.25%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 1 | 2048 | 288.00 -> 36.00 MB (`-87.5%`) | 2.790 -> 2.553 | **+8.51%** `[+5.30%, +11.71%]` | 158.8 -> 169.1 | **+6.46%** `[+3.80%, +9.12%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 8 | 512 | 576.00 -> 72.00 MB (`-87.5%`) | 0.968 -> 0.863 | **+10.86%** `[+10.51%, +11.22%]` | 1805.8 -> 1797.9 | **-0.44%** `[-4.06%, +3.18%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 8 | 2048 | 2304.00 -> 288.00 MB (`-87.5%`) | 3.369 -> 2.678 | **+20.51%** `[+16.50%, +24.53%]` | 1161.9 -> 1282.6 | **+10.39%** `[+8.00%, +12.78%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 16 | 512 | 1152.00 -> 144.00 MB (`-87.5%`) | 1.071 -> 0.850 | **+20.66%** `[+19.41%, +21.91%]` | 3407.3 -> 3548.7 | **+4.15%** `[-0.90%, +9.20%]` |
  | `unsloth/gemma-2b-it` (`8x`) | 16 | 2048 | 4608.00 -> 576.00 MB (`-87.5%`) | 3.832 -> 2.681 | **+30.03%** `[+29.84%, +30.22%]` | 2119.0 -> 2528.9 | **+19.34%** `[+15.03%, +23.65%]` |
  | `Mistral-7B-4bit` (`4x`) | 1 | 512 | 256.00 -> 64.00 MB (`-75.0%`) | 0.567 -> 0.543 | **+4.21%** `[+3.51%, +4.91%]` | 224.6 -> 222.0 | **-1.16%** `[-5.54%, +3.21%]` |
  | `Mistral-7B-4bit` (`4x`) | 1 | 2048 | 1024.00 -> 256.00 MB (`-75.0%`) | 1.972 -> 1.849 | **+6.24%** `[+2.37%, +10.11%]` | 176.1 -> 177.2 | **+0.65%** `[+0.34%, +0.95%]` |
  | `Mistral-7B-4bit` (`4x`) | 8 | 512 | 2048.00 -> 512.00 MB (`-75.0%`) | 0.775 -> 0.668 | **+13.78%** `[+13.73%, +13.83%]` | 1712.9 -> 1734.3 | **+1.25%** `[-1.78%, +4.29%]` |
  | `Mistral-7B-4bit` (`4x`) | 8 | 2048 | 8192.00 -> 2048.00 MB (`-75.0%`) | 2.226 -> 1.944 | **+12.65%** `[+12.56%, +12.75%]` | 1284.0 -> 1331.6 | **+3.70%** `[-0.55%, +7.95%]` |
  | `Mistral-7B-4bit` (`4x`) | 16 | 512 | 4096.00 -> 1024.00 MB (`-75.0%`) | 1.376 -> 0.850 | **+38.21%** `[+36.93%, +39.49%]` | 2971.7 -> 3204.7 | **+7.84%** `[+0.96%, +14.72%]` |
  | `Mistral-7B-4bit` (`4x`) | 16 | 2048 | 16384.00 -> 4096.00 MB (`-75.0%`) | 4.405 -> 2.741 | **+37.78%** `[+34.17%, +41.40%]` | 1896.9 -> 2324.4 | **+22.54%** `[+18.33%, +26.74%]` |

  ### Observations, Inconclusive Cells & Scope Limits
  - **Scoped `B = 16–32, S_kv = 2048` benefit:** Inside the tested `fused_attention_gqa_decode_pos` (`1 < G <= 16`) configurations at `S_kv = 2048`, all four real checkpoints exhibit statistically significant end-to-end throughput gains whose 95% CIs exclude zero: **`+47.11%`** on `Qwen/Qwen2.5-0.5B` (`B=32`), **`+39.41%`** on `Llama-3.2-1B-Instruct` (`B=32`), **`+19.34%`** on `gemma-2b-it` (`B=16`), and **`+22.54%`** on `Mistral-7B-4bit` (`B=16`).
- **Inconclusive small-`B` / short-context cells:** At `B = 1` or `S_kv = 512`, fewer CTAs (`B * H_kv = 1..8`) mean weight streaming dominates over attention: four isolated cells show negative point estimates whose 95% CIs all cross zero (`Qwen B=1 S=2048` attn `-0.22%`, `Llama B=1 S=2048` E2E `-0.38%`, `gemma B=8 S=512` E2E `-0.44%`, `Mistral B=1 S=512` E2E `-1.16%`). These small-`B` cells are **inconclusive** — neither wins nor statistically established regressions.
- **No generalized GQA or DRAM savings claim:** The `75.0%–87.5%` figures in the table above are **analytically estimated logical CTA KV load-volume reductions** on `fused_attention_gqa_decode_pos`, **not measured DRAM bandwidth reductions**. Split-K decode (`flash_decoding_split_kv_kernel`) and prefill (`attention_gqa_kernel`) still load KV once per query head.
- **FP8 KV throughput & Gemma regression scope (`Conditions 4–5`):** fp8_e4m3fn KV is verified for parity (Section 2), not for throughput; the fp8 KV throughput delta was not measured in 29D. Gemma-2B is evaluated at the kernel level (parity supported by `test_phase29d_gqa_parity.py` `G=8` `(8,1)`) but is not in the eight-model strict regression suite; full-model parity is not gated in this release.

---

## 5. Canonical Frozen 15/15 Performance Gate Re-Verification (`76df656`)

Re-executed via [eval_phase29d_frozen_15.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/eval_phase29d_frozen_15.py) against [frozen_targets.json](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json) and `v5.0.0` baseline [frozen_15_gates_reconciliation.json](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/validation_artifacts/v5.0.0/frozen_15_gates_reconciliation.json). Imported `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py` (`cutile_forge` tree `0341b2375d7e241cd94e12e0412e3f0d1865f460` = `76df656`). **Canonical artifact for 29F/29G reuse:** [frozen_15_report.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/frozen_15_check/frozen_15_report.json) ([frozen_15_report.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/frozen_15_check/frozen_15_report.md)) — **`15/15 PASS`** (`inproc_c64_tok_s = 3317.45 tok/s`; supplementary SSE `C=64` median `2936.35 tok/s`, `88.51%` of in-process).

| Gate ID | Description | `v5.0.0` Before | `76df656` After (Med) | Mean | N | 95% CI | Target | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | 53.923 | **53.9** | 53.469 | 5 | [52.499, 54.439] | `<= 55.0` | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | 6.46 | **6.37** | 6.332 | 5 | [6.132, 6.532] | `<= 10.5` | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | 4.147 | **4.131** | 6.68 | 5 | [-0.409, 13.768] | `<= 8.0` | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | 828.01 | **833.54** | 834.7 | 5 | [832.12, 837.28] | `>= 500.0` | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | 251.33 | **252.34** | 249.87 | 5 | [245.04, 254.71] | `>= 220.0` | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | 919.23 | **904.05** | 900.89 | 5 | [868.74, 933.04] | `>= 800.0` | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | 3355.41 | **3380.61** | 3360.41 | 5 | [3210.33, 3510.5] | `>= 2850.0` | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | 3.98 | **3.963** | 4.003 | 5 | [3.924, 4.081] | `<= 4.5` | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | 138.68 | **140.62** | 137.92 | 5 | [127.26, 148.59] | `>= 62.0` | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | 0.0 | **0.0** | 0.0 | 1 | [0.0, 0.0] | `<= 0.0` | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | **2056.0** | 2056.0 | 1 | [2056.0, 2056.0] | `<= 2056.0` | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | 8616.6 | **8616.6** | 8616.6 | 1 | [8616.6, 8616.6] | `<= 8800.0` | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | 3.8255 | **3.82** | 3.8195 | 5 | [3.8116, 3.8275] | `<= 3.86` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | 90.5 | **89.92** | 89.82 | 3 | [88.72, 90.92] | `>= 88.0` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | 2986.09 | **2983.03** | 2979.77 | 3 | [2943.35, 3016.18] | `>= 2610.0` | **PASS** |

- **Qwen prefill CI skew:** `small_lm_qwen25_05b.prefill_512_ms` has a skewed distribution due to a run-0 outlier (`16.892 ms` vs `[4.172, 4.123, 4.131, 4.081] ms`), yielding median `4.131 ms`, mean `6.680 ms`, and 95% CI `[-0.409, 13.768] ms`. **Median** is the canonical gate statistic (consistent with Phase 26/28 `frozen_targets.json` methodology), and both median and mean pass `<= 8.0 ms`.
- **HTTP nonstream % denominator drift:** `http_nonstream_pct` moved from `90.5%` to `89.92%` (`-0.58%`) with flat absolute throughput (`2,986.09 -> 2,983.03 tok/s`, `-0.1%`). This is **denominator drift, not throughput regression** (in-process `C=64` moved from `3,299.39` to `3,317.45 tok/s`).
