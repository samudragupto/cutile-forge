# Phase 29G Validation & External Engine Comparison Report (`CuTileForge v5.1.0-candidate`)

- **Evaluated Commit (`HEAD` / Code Tree):** `ea3089852665741b813973f87477c54fd0f4682f` (`cutile_forge` tree `0341b2375d7e241cd94e12e0412e3f0d1865f460` == `76df656`)
- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
- **Code Identity Proof (`76df656..HEAD`):** `git diff --stat 76df656..HEAD -- cutile_forge/` is empty (runtime code unchanged since 29D kernel commit `76df656`).
- **Companion Dashboard:** [29F_QUALIFICATION_DASHBOARD.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29F_QUALIFICATION_DASHBOARD.md)

---

## 1. Held-Out `5 x 256` Cached vs. Uncached Parity per KV Format (`Item 1`)

Executed via [eval_phase29g_heldout_5x256.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/eval_phase29g_heldout_5x256.py) ([heldout_5x256_per_format.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/heldout_5x256_per_format.json), [heldout_5x256_per_format.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/heldout_5x256_per_format.md)) on `Qwen/Qwen2.5-0.5B` through `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache` across the first `5` prompts of [heldout_prompts.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/workloads/heldout_prompts.json) (`sha256:857d51a53498ef8db08520f18ee4877f8a35734b3d52475867360555eca5567d`) at `256` greedy tokens per condition (`1,280` tokens per mode per format). **Closes the inherited Phase 25 `OPEN` gate:**

| KV Format | Prompts x Tokens | Partial Mismatches | Identical Mismatches | Total Mismatches | Min Prefill Cos (FP64) | Max Prefill Diff | Gate Comparator | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `fp16` | 5 x 256 (1280) | 0 | 0 | 0 | 0.99999782 | 0.032942 | `== 0` | **PASS** |
| `bf16` | 5 x 256 (1280) | 0 | 0 | 0 | 0.99998391 | 0.105713 | `== 0` | **PASS** |
| `fp8_e4m3fn` | 5 x 256 (1280) | 40 | 40 | **80** | 0.99978338 | 0.266303 | `== 0` | **FAIL** |

- **Exact `fp8_e4m3fn` Failure Disclosure:** Prompts `hel_1_exact_64`, `hel_2_mid_137`, `hel_3_exact_256`, and `hel_4_mid_311` matched `256/256` tokens (`0` mismatches) under both partial-hit and identical-hit reuse. Prompt `hel_0_mid_53` (`len = 53`, `48/3` blocks hit, `kv_copy_count = 0`, `shared_page_mutation_bytes = 0`, prefill `cos = 0.99986981`) diverged after token 64 (remembering 29B tested `64` tokens with `0` mismatches), yielding `40` partial-hit and `40` identical-hit token mismatches. The `fp8_e4m3fn` `5 x 256` gate is recorded as **`FAIL`** unchanged.

---

## 2. Reused 29C Chunked-Prefill & Mixed-Trace Request Isolation Evidence (`Items 2–3`)

Because `git diff --stat 76df656..HEAD -- cutile_forge/` is empty (and 29C runtime code is unchanged since `7765dcd` / `76df656`), the canonical 29C parity and isolation artifacts are reused without alteration:
- **Chunked vs. Unchunked Identity ([phase29c_heldout_and_dispatch_audit.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29c_eval/phase29c_heldout_and_dispatch_audit.md)):** `0/112` greedy token mismatches across chunk sizes `[24, 50, 64, 256]`; `fp16` `min_cos = 0.99999782 >= 0.9999`, `max_abs_diff = 0.032942 <= 0.05` (`PASS`).
- **Request Isolation Under Mixed Trace ([phase29c_gate_reconciliation.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29c_eval/phase29c_gate_reconciliation.md)):** `0` concurrent-vs-standalone HTTP response SHA-256 mismatches across `14` runs (`672` responses, `mx_concurrent_vs_standalone = 0`, `PASS`).

---

## 3. Strict 8-Model Regression Rerun on `ea30898` (`Item 4`)

Re-executed via `cutile_forge.cli regress --tier full --output phase29/29g_eval/regress_check` ([regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/regress_check/regress_full.json), [regress_full.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/regress_check/regress_full.md)). Every gate status (`3 PASS / 5 FAIL`), boolean, cosine, `max_abs_diff`, perplexity, greedy exact-match count, and mismatch diagnostic is **identical** to `76df656` ([29d regress_full.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/regress_check/regress_full.json)):

| Model | Gate Status (`76df656` -> `ea30898`) | `logit/emb_cos_sim` (`>= 0.9999`) | `max_abs_diff` | `ppl_rel_diff` (`<= 0.01`) | Greedy Gate (`== threshold`) |
|---|---|---|---|---|---|
| `Mistral-7B` | `PASS` -> **`PASS`** | `0.99999952` (`PASS`) | `0.0244` | `2.897e-5` (`PASS`) | `5/5 == 5.0` (`PASS`) |
| `Qwen2.5-0.5B` | `FAIL` -> **`FAIL`** | `0.99999750` (`PASS`) | `0.0366` | `2.510e-4` (`PASS`) | `4/5 == 5.0` (`FAIL`, step 97 `ONE_SIDED_TIE`) |
| `Mixtral-8x7B` | `FAIL` -> **`FAIL`** | `0.99999458` (`PASS`) | `0.0566` | `1.313e-3` (`PASS`) | `3/5 == 5.0` (`FAIL`, step 45 tie + step 255 diff) |
| `SigLIP ViT-B/16` | `FAIL` -> **`FAIL`** | `0.99997926` (`PASS`) | `0.125` (`< 0.05` `FAIL`) | n/a | n/a |
| `Whisper-Tiny` | `FAIL` -> **`FAIL`** | `0.99999583` (`PASS`) | `0.31348` (`< 0.1` `FAIL`) | n/a | n/a |
| `LLaVA-1.5` | `PASS` -> **`PASS`** | `0.99999982` (`PASS`) | `0.0156` | n/a | `16/16 == 16.0` (`PASS`) |
| `DiT-XL/2` | `PASS` -> **`PASS`** | `0.99999863` (`PASS`) | `0.00439` (`< 0.05` `PASS`) | n/a | n/a |
| `Llama-2-70B` | `FAIL` -> **`FAIL`** | `0.99999797` (`PASS`) | `0.0254` | `2.381e-4` (`PASS`) | `4/5 == 5.0` (`FAIL`, step 124 `ONE_SIDED_TIE`) |

---

## 4. External Comparison vs. Pinned `vLLM 0.34.0` & `SGLang 0.5.23` (`Item 5`)

Executed via [eval_phase29g_external_comparison.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/eval_phase29g_external_comparison.py) ([external_comparison.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/external_comparison/external_comparison.json), [external_comparison.md](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/external_comparison/external_comparison.md)) on **`Qwen/Qwen2.5-0.5B` FP16** using [effective_http_workloads_manifest.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/baseline_v500/effective_http_workloads_manifest.json) (`sha256:449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7`, `1` warmup + `N=3` timed runs via `/v1/chat/completions` SSE).

- **Version Pin Verification ([version_pin_drift_check.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/external_comparison/version_pin_drift_check.json)):** `drift_detected = false` (`0` diffs across `vllm==0.34.0` / `torch==2.14.0+cu130` / `transformers==5.22.2`, `sglang==0.5.23` / `torch==2.14.1+cu130` / `transformers==5.19.0`, and `cutile_env` / `torch==2.15.0+cu132` / `transformers==5.23.0` / `cuda-tile==1.8.1`).

### 4.1 Shared-Prefix Workload (`32` reqs/run, `max_tokens = 32`, `N = 3`)

| Engine | Completed | Throughput tok/s Mean `[95% CI]` (Med) | TTFT p50 ms Mean `[95% CI]` | TTFT p99 ms Mean `[95% CI]` | ITL p50 ms Mean `[95% CI]` | ITL p99 ms Mean `[95% CI]` |
|---|---:|---|---|---|---|---|
| `CuTileForge v5.1.0` (`pc=True`, `chunked=False` default) | 96/96 | **5801.19** `[5493.72, 6108.66]` (5809.83) | 12.46 `[12.07, 12.85]` | 17.46 `[16.99, 17.94]` | 2.58 `[2.31, 2.86]` | 9.73 `[9.13, 10.33]` |
| `CuTileForge v5.1.0` (`pc=True`, `chunked=True` opt-in) | 96/96 | **5803.78** `[5570.44, 6037.12]` (5790.85) | 12.83 `[10.88, 14.77]` | 17.94 `[16.39, 19.50]` | 2.59 `[2.35, 2.84]` | 9.72 `[9.43, 10.00]` |
| `vLLM 0.34.0` (`prefix-caching`, `chunked-prefill`) | 96/96 | **6949.85** `[6837.80, 7061.90]` (6942.87) | 14.69 `[12.28, 17.10]` | 17.90 `[17.36, 18.44]` | 1.94 `[1.67, 2.21]` | 3.97 `[3.82, 4.12]` |
| `SGLang 0.5.23` (`RadixAttention`, `chunked-prefill`) | 96/96 | **6848.87** `[6436.44, 7261.31]` (6780.91) | 26.52 `[-8.53, 61.57]` | 37.71 `[-21.17, 96.59]` | 1.45 `[1.34, 1.57]` | 28.91 `[-15.03, 72.86]` |

### 4.2 Mixed-Length Trace (`48` reqs/run, `max_tokens in {32,48,64}`, `N = 3`)

| Engine | Completed | Throughput tok/s Mean `[95% CI]` (Med) | TTFT p50 ms Mean `[95% CI]` | TTFT p99 ms Mean `[95% CI]` | ITL p50 ms Mean `[95% CI]` | ITL p99 ms Mean `[95% CI]` |
|---|---:|---|---|---|---|---|
| `CuTileForge v5.1.0` (`pc=True`, `chunked=False` default) | 144/144 | **4453.67** `[4217.14, 4690.20]` (4426.13) | 13.28 `[11.03, 15.52]` | 65.36 `[3.34, 127.38]` | 3.03 `[2.30, 3.76]` | 35.31 `[-52.50, 123.12]` |
| `CuTileForge v5.1.0` (`pc=True`, `chunked=True` opt-in) | 144/144 | **4352.21** `[4227.39, 4477.03]` (4326.02) | 12.55 `[11.41, 13.69]` | 53.44 `[47.62, 59.25]` | 3.22 `[2.98, 3.46]` | 11.99 `[10.97, 13.01]` |
| `vLLM 0.34.0` (`prefix-caching`, `chunked-prefill`) | 144/144 | **5267.35** `[5257.06, 5277.65]` (5265.57) | 9.36 `[9.18, 9.54]` | 13.58 `[12.05, 15.10]` | 1.68 `[1.61, 1.75]` | 2.96 `[2.79, 3.13]` |
| `SGLang 0.5.23` (`RadixAttention`, `chunked-prefill`) | 144/144 | **5307.70** `[5247.41, 5367.98]` (5304.63) | 20.35 `[18.26, 22.45]` | 29.09 `[26.66, 31.52]` | 1.60 `[1.53, 1.67]` | 40.71 `[18.10, 63.32]` |

- **Where CuTileForge Is Slower (Mandatory Disclosure):**
  - On `Shared-Prefix`: `cutile_default` is **16.5% slower** in aggregate throughput than `vLLM 0.34.0` (`5801.19` vs `6949.85 tok/s`) and **15.3% slower** than `SGLang 0.5.23` (`6848.87 tok/s`); ITL p50 is slower than both (`2.58` vs `1.94` and `1.45 ms`), and ITL p99 is slower than vLLM (`9.73` vs `3.97 ms`). `cutile_default` achieved lower mean TTFT p50 (`12.46 ms`) than vLLM (`14.69 ms`) and SGLang (`26.52 ms`).
  - On `Mixed-Length`: both `cutile_default` and `cutile_chunked` are **15.4%–18.0% slower** in aggregate throughput (`4453.67` / `4352.21` vs `5267.35 tok/s` on vLLM and `5307.70 tok/s` on SGLang), and slower than `vLLM 0.34.0` on TTFT p50 (`12.55–13.28` vs `9.36 ms`), TTFT p99 (`53.44–65.36` vs `13.58 ms`), ITL p50 (`3.03–3.22` vs `1.68 ms`), and ITL p99 (`11.99–35.31` vs `2.96 ms`). `cutile_chunked` recorded lower mean TTFT p50 (`12.55` vs `20.35 ms`) and ITL p99 (`11.99` vs `40.71 ms`) than `SGLang 0.5.23`.
- **Raw Logs:** [raw_logs/](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29g_eval/external_comparison/raw_logs/) contains full server `stdout`/`stderr` and per-run `.jsonl` logs for all 4 configurations.

---

## 5. Scope Exclusions, Canonical 29D Reuse & Standing Release Framing (`Items 6–7`)

1. **Exact Sparsity Gate (`29E`) — Not Applicable:** Package `29E` (exact block-skipping sparse attention) remains **`DEFERRED`**, so no `29E` gate appears in `29G`.
2. **Frozen `15/15` Gate Citation (`Item 7`):** Frozen `15/15` was closed on `76df656` in Phase 29D ([frozen_15_report.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/frozen_15_check/frozen_15_report.json), `15/15 PASS`) and is **not duplicated** here (`cutile_forge/` is bit-identical to `76df656`).
3. **Standing Release Framing Summary for `v5.1.0`:**
   - **29B (Prefix Cache):** **default-on**; zero numerical shift and exact-block fully-cached check passes (`1,984` shared blocks, `0` KV copies); four statistical `FAIL` rows remain recorded as measured.
   - **29C (Chunked Prefill):** **default-off, opt-in**; three `FAIL` lines remain (`R1` ITL `+22.7 us`, TTFT p99 `+125%`, `R4`/`R6` partial overlap).
   - **29D (GQA Grouped Decode):** accepted (`15/15` frozen gates pass), zero numerical shift on `Mistral-7B`, `+47%` / `+39%` / `+19%` / `+23%` high-batch decode gains on the four tested checkpoints, **`fp8` KV throughput not measured**, split-K and prefill unoptimized, no runtime opt-out.
   - **Inherited / Deferred / Blocked Items:** Phase 22 root cause (`UNRESOLVED`), Mixtral bisect (`OPEN`), `5 x 256` per-format gate (closed in `29G`: `fp16 PASS`, `bf16 PASS`, `fp8_e4m3fn FAIL`), Mixtral `3/5 FAIL`, FP8 attention margin distribution (`OPEN`), Phase 27 distributed multi-GPU (`BLOCKED: hardware`), and Container runtime (`UNVALIDATED / BLOCKED`).
