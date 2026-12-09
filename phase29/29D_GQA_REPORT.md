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
- **Status:** **29D CONDITIONALLY ACCEPTED — UPDATED FOR 29D CLOSURE REVIEW** (`29E` `DEFERRED`; Phase 27 `BLOCKED`; container runtime `UNVALIDATED (BLOCKED)`; inherited Phase 25 `5 x 256` per-format standalone qualification `OPEN`; **NO** version bump, merge, tag, or push).

---

## 1. Implementation Scope & Measurement Caveats

1. **Kernel Change (`cutile_forge/kernels/attention_gqa.py` @ `76df656`):**
   - Added `attention_gqa_grouped_decode_pos_kernel` with `grid = (1, B * H_kv, 1)` (`1` CTA per `(batch_slot, kv_head)` instead of `(1, B * H_q, 1)`).
   - `fused_attention_gqa_decode_pos` dispatches to the grouped kernel whenever `1 < gqa_ratio <= 16` (`q.view(B * H_kv, G, D)`, `out.view(B * H_kv, G, D)` padded in `bq = 16`), loading K/V tiles and FP8 KV scales **once per KV head** across all `G` query heads in the group. MHA (`G == 1`) and `G > 16` continue on `attention_gqa_decode_pos_kernel`.
   - **Strict Scope Limit:** Measured improvements apply **only** to `fused_attention_gqa_decode_pos` for `1 < G <= 16` on the tested FP16 checkpoints (`Qwen/Qwen2.5-0.5B`, `unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-2b-it`) and GPTQ-4bit with FP16 KV (`Mistral-7B-4bit`) at the tested batch sizes and context lengths (`S_kv in [512, 2048]`, `B in [1, 8, 16, 32]`). Split-K decode (`flash_decoding_split_kv_kernel`) and prefill (`attention_gqa_kernel`) still use per-query-head loads; this is **not** a general GQA or system-wide KV-bandwidth reduction.
2. **Analytic vs. Hardware DRAM Labeling:**
   - Because `ncu` hardware counters remain blocked (`ERR_NVGPUCTRPERM`), all KV-byte figures and `75%–87.5%` reductions below are **analytically estimated logical kernel load-volume estimates** (CTA load requests issued by kernels), **not measured physical DRAM savings** (L2 cache reuse reduces physical DRAM reads below issued CTA load volumes).

---

## 2. Head-Expanded Parity, Layout Coverage & Test Suites (`76df656`)

- **Pre-implementation passing reference/parity suite (`7366860`):** `pytest -q tests/test_phase29d_gqa_parity.py` passed **`31 passed in 13.49s`** before implementation ([29D_tests_before_impl.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_tests_before_impl.txt)). No failing repro preceded this optimization (the suite served as a head-expanded parity guard rather than a failing repro).
- **Post-implementation (`76df656`):** `pytest -q tests/test_phase29d_gqa_parity.py` -> **`31 passed in 13.52s`** ([29D_tests_after_impl.txt](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29D_tests_after_impl.txt)) covering:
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
