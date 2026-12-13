# Phase 30 STOP 4: `v5.2.0` Release Readiness & Verification Report

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Verified Code Commit (`HEAD` evaluated):** `8c8e5aced329521286da50d57fb5d0e82454897b`
- **Isolated Import Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Hardware:** Single `NVIDIA GeForce RTX 5090 (sm_120)`
- **Version / Promotion Discipline:** Version remains at `5.1.0` in `pyproject.toml` and `cutile_forge/__init__.py`; no merge, tag, or push executed pending final promotion authorization.
- **Immutable Artifacts (`phase29/` & `benchmarks/validation_artifacts/` diff vs `d44ad0b`):** `0` bytes.
- **Primary Sources:**
  - Machine Summary: [`phase30/STOP4_RELEASE_READINESS_REPORT.json`](STOP4_RELEASE_READINESS_REPORT.json)
  - Strict 8-Model Regression: [`phase30/stop4_eval/regress_full/regress_full.json`](stop4_eval/regress_full/regress_full.json) (`sha256:78c169c205ac9e5c...`)
  - Canonical Frozen 15/15: [`phase30/stop4_eval/frozen_15_check/frozen_15_report.json`](stop4_eval/frozen_15_check/frozen_15_report.json) (`sha256:c40c444bfe84440e...`)
  - Updated Dashboard: [`phase30/PHASE30_QUALIFICATION_DASHBOARD.md`](PHASE30_QUALIFICATION_DASHBOARD.md)

---

## 1. Full Verification Summary on `8c8e5aced329521286da50d57fb5d0e82454897b`

### 1.1 Strict 8-Model Regression (`cutile-forge regress --tier full`) — `3 PASS / 5 FAIL` (Identical to Part A4)
All 8 model statuses, gate raw values, and gate booleans match Part A4 (`67ebd38`) without deviation:
- **`Mistral-7B`**: **PASS** (`logit_cos_sim = 0.99999952`, `ppl_rel_diff = 2.897e-5`, `greedy = 5/5`)
- **`Qwen2.5-0.5B`**: **FAIL** (`logit_cos_sim = 0.99999750`, `ppl_rel_diff = 2.510e-4`, `greedy = 4/5`)
- **`Mixtral-8x7B`**: **FAIL** (`logit_cos_sim = 0.99999458`, `ppl_rel_diff = 1.313e-3`, `greedy = 3/5`)
- **`SigLIP ViT-B/16`**: **FAIL** (`emb_cos_sim = 0.99997926`, `max_abs_diff = 0.125 < 0.05`)
- **`Whisper-Tiny`**: **FAIL** (`emb_cos_sim = 0.99999583`, `max_abs_diff = 0.31347656 < 0.1`)
- **`LLaVA-1.5`**: **PASS** (`logit_cos_sim = 0.99999982`, `greedy_token_matches = 16/16`)
- **`DiT-XL/2`**: **PASS** (`output_cos_sim = 0.99999863`, `max_abs_diff = 0.00439453 < 0.05`)
- **`Llama-2-70B`**: **FAIL** (`logit_cos_sim = 0.99999797`, `ppl_rel_diff = 2.381e-4`, `greedy = 4/5`)

### 1.2 Canonical Frozen `15/15` Non-Regression (`15/15 PASS`, `inproc_c64 = 3,300.51 tok/s`)
| Gate ID | `v5.0.0` Before | STOP 4 Med (`8c8e5ac`) | Mean | 95% CI | Target | Boolean |
|---|---:|---:|---:|---|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | `53.923` | **`47.22`** | `47.228` | `[47.207, 47.248]` | `<= 55.0` | `True` |
| `prefill_mistral7b_gptq.c1_ttft_ms` | `6.46` | **`6.44`** | `6.55` | `[6.212, 6.888]` | `<= 10.5` | `True` |
| `small_lm_qwen25_05b.prefill_512_ms` | `4.147` | **`3.634`** | `6.101` | `[-0.765, 12.967]` | `<= 8.0` | `True` |
| `small_lm_qwen25_05b.c1_decode_tok_s` | `828.01` | **`875.51`** | `874.47` | `[870.03, 878.91]` | `>= 500.0` | `True` |
| `decode_mistral7b_gptq.c1_tok_s` | `251.33` | **`252.22`** | `247.81` | `[239.59, 256.02]` | `>= 220.0` | `True` |
| `decode_mistral7b_gptq.c4_tok_s` | `919.23` | **`932.59`** | `932.43` | `[931.57, 933.28]` | `>= 800.0` | `True` |
| `decode_mistral7b_gptq.c16_tok_s` | `3355.41` | **`3487.66`** | `3486.73` | `[3483.74, 3489.72]` | `>= 2850.0` | `True` |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | `3.98` | **`3.965`** | `4.038` | `[3.903, 4.173]` | `<= 4.5` | `True` |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | `138.68` | **`143.48`** | `140.98` | `[136.51, 145.45]` | `>= 62.0` | `True` |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | `0.0` | **`0.0`** | `0.0` | `[0.0, 0.0]` | `<= 0.0` | `True` |
| `memory_and_fp8_kv.fp8_bytes_per_token` | `2056.0` | **`2056.0`** | `2056.0` | `[2056.0, 2056.0]` | `<= 2056.0` | `True` |
| `memory_and_fp8_kv.mistral_vram_mb` | `8616.6` | **`8616.6`** | `8616.6` | `[8616.6, 8616.6]` | `<= 8800.0` | `True` |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | `3.8255` | **`3.2862`** | `3.2859` | `[3.2828, 3.2890]` | `<= 3.86` | `True` |
| `http_serving_c64_nonstream.http_nonstream_pct` | `90.5` | **`92.34`** | `92.36` | `[90.60, 94.11]` | `>= 88.0` | `True` |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | `2986.09` | **`3047.74`** | `3048.31` | `[2990.49, 3106.13]` | `>= 2610.0` | `True` |

### 1.3 Pytest, Linters & Static Type Checking
- **GPU Pytest (`pytest -q tests/ benchmarks/correctness/`):** **`445 passed, 1 warning in 156.93s`** (`0 failed`, `0 skipped`).
- **CPU Pytest (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`):** **`254 passed, 191 skipped in 19.94s`** (`0 failed`).
- **`black --check cutile_forge/ tests/ benchmarks/`:** **`259 files would be left unchanged`**.
- **`ruff check cutile_forge/ tests/ benchmarks/`:** **`All checks passed!`**.
- **`mypy --ignore-missing-imports cutile_forge/`:** **`Success: no issues found in 101 source files`**.

---

## 2. Draft `v5.2.0` Release Notes (Committed in `CHANGELOG.md`)

1. **Part A Numerical Correctness Closures:**
   - **A1 FP8 E4M3 KV 256-token parity:** Resolved `29G` `80/1280` `hel_0_mid_53` failure via 3D per-(head, token) FP32 scaling in `DynamicBlockPool`; `5 x 256` held-out cached-vs-uncached passes **`0/2,560`** on `fp16`, `bf16`, and `fp8_e4m3fn` (`max_diff = 0.438317` for FP8 vs `0.032942` for FP16). Disclosed cost: FP8 cold vs FP16 cold retains `253/1280` mismatches on `hel_0_mid_53`, and `B=16, S_kv=2048` FP8 decode runs at `5,254.77` vs `7,042.41 tok/s` (`-25%`) while saving `228.36 MB` VRAM.
   - **A2 Mixtral P2 @ step 185 & Phase 22 root cause:** Isolated 19-commit 4-way bisect traces disappearance strictly to Phase 24 (`b759afcd`, Split-K INT4 dequant GEMM re-tiling), classified as `ACCIDENTAL_NUMERICAL_SHIFT`; back-to-back `5 x 256` determinism passes **`1,280/1,280`** identical tokens while `Mixtral` stays `FAIL 3/5`.
   - **A3 FP8 32L 32K attention margin (`N=21`):** `0/21` runs exceeded `3.86 ms` (`median 3.8242 ms`, `CV = 0.13%`, `95% CI [3.8229, 3.8274] ms`), running `0.66%` faster than FP16 (`3.8496 ms`) with `49.8%` fewer KV bytes.
2. **Part B Targeted Optimizations:**
   - **B1 Chunked-prefill sweet spot (`512/2048`):** Halves long-prompt chunk count (`9 -> 4.5`) and eliminates `78.1%` queue-wait stalling, cutting active-decode ITL p99 by **`-53.89%`** (`42.51 -> 19.54 ms`, `max 20.61 <= 25 ms`) at **`+47.89%`** TTFT p99 (`CI95_high = +52.11%`), `+128.76%` TTFT p50, and `-12.39%` throughput, with `0/672` isolation mismatches and `0/140` held-out parity mismatches (`enable_chunked_prefill=False` default preserved).
   - **B2 Runtime GQA fallback (`CUTILE_FORCE_UNGROUPED_GQA=1`) & `G = 32`:** Live Qwen trace verifies `[1, 8, 1] -> [1, 56, 1]` switch (`0/64` mismatches), `31/31` forced parity, `16/16` fallback tests, and synthetic `G = 32` auto-routing (`cos >= 0.99999996`, `max_diff <= 8.2e-5`); documented in `docs/OPERATIONAL_LIMITS.md`.
   - **B3 Exact-only sparsity (`29E` scope):** Bitwise identity (`max_abs_diff = 0.0`) across `12/12` Mistral-7B cells (`N=7`) and `14/14` tests; SW-4096 decode delivers `3.62x` (16K) and `8.97x` (32K) at `B=1` (`3.70x` / `7.32x` at `B=16`), split-KV `1.89x`/`3.18x`, and prefill `1.10x`/`2.25x`, while causal-only prefill (`W=0`) honestly reports **`0.52x–0.55x` (`NO_SIGNIFICANT_GAIN`)** due to variable loop bounds inhibiting CuTile pipelining.
3. **Preserved Standing Invariants:**
   - Retained unchanged: `29B` 4 statistical `FAIL` rows, `29C` `256/512` 3 `FAIL` dispositions, strict 8-model `3 PASS / 5 FAIL`, Phase 16 historical `84.99%` `FAIL`, Phase 27 distributed `BLOCKED: hardware`, container runtime `UNVALIDATED / BLOCKED`, independent reproduction `PENDING`, and historical `v3.8.0`/`v4.2.0` unapproved tag-and-push process violations.
