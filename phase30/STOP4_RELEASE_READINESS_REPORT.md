# Phase 30 STOP 4: `v5.2.0` Release Readiness & Verification Report (Amended)

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47` (tag object `ed31fba2e8d0c6ba6fd50fedcf4641ec33a5699a`)
- **Verified Code Commit (`HEAD` code evaluated):** `8c8e5aced329521286da50d57fb5d0e82454897b`
- **Isolated Import Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Main Worktree (`/home/arrhat/cutile-forge`):** Untouched (`git status --short` clean).
- **Version / Promotion Discipline:** Version remains at `5.1.0` in `pyproject.toml` and `cutile_forge/__init__.py`; **no merge, tag, or push executed**.
- **Immutable Artifacts (`phase29/` & `benchmarks/validation_artifacts/` diff vs `d44ad0b`):** `0` bytes.
- **Full Commit Chain (`v5.1.0..67d40dd`):**
  `758154f` (entry criteria) -> `d3d79c6` (A1 failing repro) -> `58173a2` (A1 per-(head,token) FP8 fix) -> `3fae75e` (A1 report) -> `e31974d` (A1 follow-up docs) -> `8884305` (A2 Mixtral bisect + determinism) -> `67ebd38` (A3 `N=21` FP8 margin) -> `a2e7918` (A4 rerun) -> `23915ec` (B1 sweep + `N=7`) -> `8c8e5ac` (B2 fallback + B3 audit/bench) -> `67d40dd` (initial STOP 4) -> *this revision*.

---

## 1. Hard Blocker Root Cause: `32l_32k_fp8` (`3.8144 -> 3.2862 ms`)

1. **Zero code change to the `32l_32k_fp8` or GEMM/KV paths (`git diff 67ebd38..8c8e5ac -- cutile_forge/`):**
   ```diff
   diff --git a/cutile_forge/kernels/attention_gqa.py b/cutile_forge/kernels/attention_gqa.py
   @@ -3,6 +3,7 @@ from __future__ import annotations
    import math
   +import os
   @@ -11,6 +12,16 @@ _DUMMY_SCALE_1X1: dict[torch.device, torch.Tensor] = {}
   +def _force_ungrouped_gqa() -> bool: ...
   @@ -838,7 +849,7 @@ def fused_attention_gqa_decode_pos(
   -    if 1 < gqa_ratio <= bq:
   +    if 1 < gqa_ratio <= bq and not _force_ungrouped_gqa():
   ```
   Nothing in `flash_decoding_split_kv`, `flash_decoding_split_kv_kernel`, `flash_decoding_reduce_kernel`, or `NativePagedKVCache` changed. (`git diff --stat 23915ec..8c8e5ac -- benchmarks/production/` adds only `eval_phase30_b2_gqa_fallback.py` and `eval_phase30_b3_exact_sparsity.py`.)
2. **Import-Path & Code Provenance Verified:** [`phase30/stop4_eval/frozen_15_check/frozen_15_report.json`](stop4_eval/frozen_15_check/frozen_15_report.json) records `"imported_cutile_forge_file": "/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py"`, `"commit": "8c8e5aced329521286da50d57fb5d0e82454897b"`, `"cutile_forge_tree": "aef1e826485c207fd5ae0eea1c0f84ded95ca977"`.
3. **Exact Path Verification & Host-Wide Dec 11 vs Dec 13 Shift:**
   - Direct isolated execution on Dec 13 with `NativePagedKVCache(..., max_seq_len=32768, kv_dtype="fp8_e4m3fn")` and `flash_decoding_split_kv(..., num_splits=32, causal=False, k_scales=..., v_scales=...)` confirms `bytes_per_token = 2056.0` (scaled-FP8 path intact) and reproduces **`[3.2722, 3.2807, 3.2705, 3.2700, 3.2696, 3.2714, 3.2719] ms`** (and **`[3.3402, 3.2900, 3.2837, 3.2913, 3.2850, 3.2848, 3.2861] ms`** after 20 warmup iterations, while `fp16` at the exact same moment measured `[3.5739, 3.5019, 3.5079, 3.4985, 3.4977, 3.5098, 3.5020] ms`, `2640 MHz` vs Dec 11 `3.8496 ms`).
   - Across the entire Dec 13 STOP 4 Frozen-15 run, higher-concurrency and multi-split benchmarks improved together vs Dec 11 (`A4`) while single-stream `Mistral C=1` was essentially flat (`252.3 -> 252.22 tok/s`, `C=1` ITL p50 `3.963 -> 3.965 ms`): `Mistral prefill_512` `53.923 -> 47.22 ms`, `Mistral C=4` `897.42 -> 932.59 tok/s`, `Mistral C=16` `3,332.55 -> 3,487.66 tok/s`, `Qwen C=1` `823.77 -> 875.51 tok/s`, `Mixtral C=1` `139.71 -> 143.48 tok/s`, `http_nonstream C=64` `89.89% -> 92.34%`. Hardware/env JSONs (`driver 595.58.03`, `CUDA 13.2`, `torch 2.15.0+cu132`, `cuda-tile 1.8.1`) are identical; that pattern indicates a **Dec 11 vs Dec 13 host-load/contention shift** (contention relief at higher batch/split counts) rather than a uniform GPU clock change.
   - **Canonical Disposition:** **A3 (`3.8242 ms` median across `N=21` / 3 fresh sessions, `CV = 0.13%`) remains the canonical conservative `32l_32k_fp8` margin benchmark and is NOT superseded.**

---

## 2. Full STOP 4 Verification on `8c8e5ac` (+ Re-verified B3 Identity Tests)

### 2.1 Strict 8-Model Regression (`cutile-forge regress --tier full`) — `3 PASS / 5 FAIL` (Identical to A4)
Source: [`phase30/stop4_eval/regress_full/regress_full.json`](stop4_eval/regress_full/regress_full.json) (`sha256:78c169c205ac9e5c...`).
`Mistral-7B` **PASS** (`cos=0.99999952, greedy=5/5`), `LLaVA-1.5` **PASS** (`cos=0.99999982, 16/16`), `DiT-XL/2` **PASS** (`cos=0.99999863, diff=0.0044`); `Qwen2.5-0.5B` **FAIL** (`4/5`), `Mixtral-8x7B` **FAIL** (`3/5`), `Llama-2-70B` **FAIL** (`4/5`), `SigLIP ViT-B/16` **FAIL** (`diff=0.125`), `Whisper-Tiny` **FAIL** (`diff=0.3135`).

### 2.2 Held-Out `5 x 256` Carryover Justification
From `A4` (`67ebd38`/`a2e7918`) to `8c8e5ac`, `git diff 67ebd38..8c8e5ac -- cutile_forge/` changes only `_force_ungrouped_gqa()` (inert when `CUTILE_FORCE_UNGROUPED_GQA` is unset); zero lines changed in `DynamicBlockPool`, `rope.py`, or any kernel invoked when the env var is unset, so A4's `5 x 256` result (`0/2,560` per format across `fp16`, `bf16`, `fp8_e4m3fn`) carries over cleanly (supplemented by newly added `bf16`/`fp8` B3 identity tests).

### 2.3 Canonical Frozen `15/15` Full Table (`15/15 PASS`, `inproc_c64 = 3,300.51 tok/s`)
Source: [`phase30/stop4_eval/frozen_15_check/frozen_15_report.json`](stop4_eval/frozen_15_check/frozen_15_report.json) (`sha256:c40c444bfe84440e...`).
*Notes:* `N=1` rows are single-point observations (`ci95_low == ci95_high`); `small_lm_qwen25_05b.prefill_512_ms` has a right-skewed cold run (`[15.993, 3.654, 3.614, 3.634, 3.610] ms`, giving `CI [-0.765, 12.967]`), evaluated on the canonical **median** (`3.634 ms <= 8.0 ms`).

| # | Gate ID | `v5.0.0` Before | STOP 4 Med (`8c8e5ac`) | Mean | N | 95% CI | Target | Boolean |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 1 | `prefill_mistral7b_gptq.prefill_512_ms` | `53.923` | **`47.22`** | `47.228` | `5` | `[47.207, 47.248]` | `<= 55.0` | `True` |
| 2 | `prefill_mistral7b_gptq.c1_ttft_ms` | `6.46` | **`6.44`** | `6.55` | `5` | `[6.212, 6.888]` | `<= 10.5` | `True` |
| 3 | `small_lm_qwen25_05b.prefill_512_ms` | `4.147` | **`3.634`** *(skewed)* | `6.101` | `5` | `[-0.765, 12.967]` | `<= 8.0` | `True` |
| 4 | `small_lm_qwen25_05b.c1_decode_tok_s` | `828.01` | **`875.51`** | `874.47` | `5` | `[870.03, 878.91]` | `>= 500.0` | `True` |
| 5 | `decode_mistral7b_gptq.c1_tok_s` | `251.33` | **`252.22`** | `247.81` | `5` | `[239.59, 256.02]` | `>= 220.0` | `True` |
| 6 | `decode_mistral7b_gptq.c4_tok_s` | `919.23` | **`932.59`** | `932.43` | `5` | `[931.57, 933.28]` | `>= 800.0` | `True` |
| 7 | `decode_mistral7b_gptq.c16_tok_s` | `3355.41` | **`3487.66`** | `3486.73` | `5` | `[3483.74, 3489.72]` | `>= 2850.0` | `True` |
| 8 | `decode_mistral7b_gptq.c1_itl_p50_ms` | `3.98` | **`3.965`** | `4.038` | `5` | `[3.903, 4.173]` | `<= 4.5` | `True` |
| 9 | `decode_mixtral_8x7b_gptq.c1_tok_s` | `138.68` | **`143.48`** | `140.98` | `5` | `[136.51, 145.45]` | `>= 62.0` | `True` |
| 10 | `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | `0.0` | **`0.0`** | `0.0` | `1` *(single obs.)* | `[0.0, 0.0]` | `<= 0.0` | `True` |
| 11 | `memory_and_fp8_kv.fp8_bytes_per_token` | `2056.0` | **`2056.0`** | `2056.0` | `1` *(single obs.)* | `[2056.0, 2056.0]` | `<= 2056.0` | `True` |
| 12 | `memory_and_fp8_kv.mistral_vram_mb` | `8616.6` | **`8616.6`** | `8616.6` | `1` *(single obs.)* | `[8616.6, 8616.6]` | `<= 8800.0` | `True` |
| 13 | `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | `3.8255` | **`3.2862`** *(A3 `3.8242` canon.)* | `3.2859` | `5` | `[3.2828, 3.2890]` | `<= 3.86` | `True` |
| 14 | `http_serving_c64_nonstream.http_nonstream_pct` | `90.5` | **`92.34`** | `92.36` | `3` | `[90.60, 94.11]` | `>= 88.0` | `True` |
| 15 | `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | `2986.09` | **`3047.74`** | `3048.31` | `3` | `[2990.49, 3106.13]` | `>= 2610.0` | `True` |

### 2.4 Final Pytest, Linters & Typing (After Added B3 Tests)
- **GPU Pytest (`pytest -q tests/ benchmarks/correctness/`):** **`449 passed, 1 warning in 100.18s`** (`0 failed`, `0 skipped`).
- **CPU Pytest (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`):** **`254 passed, 195 skipped in 19.98s`** (`0 failed`).
- **`black --check cutile_forge/ tests/ benchmarks/`:** **`259 files would be left unchanged`**.
- **`ruff check cutile_forge/ tests/ benchmarks/`:** **`All checks passed!`**.
- **`mypy --ignore-missing-imports cutile_forge/`:** **`Success: no issues found in 101 source files`**.

---

## 3. Summary of Release-Note & Doc Corrections Applied
- **A1:** Explicitly pairs `DynamicBlockPool` (`2,112.0 B/tok/layer` Mistral / `272.0 B/tok/layer` Qwen) with frozen `NativePagedKVCache` (`2,056.0 B/tok/layer`), clarifies `0 / 2,560` is per format (`1,280` partial + `1,280` identical; 29G was `80 / 2,560`), and discloses `fp8_e4m3fn` held-out prefill `max_abs_diff = 0.438317` (`cos = 0.99937582`) in A4 vs `0.343151` in A1 and `0.266` in 29G.
- **A2:** Stated as **"closed as explained (`ACCIDENTAL_NUMERICAL_SHIFT`), not fixed; inherent FP16 near-tie flip risk remains."**
- **B1:** `c512_b2048` explicitly reported as **FAIL** on frozen Phase 29C gates (`+47.89% > +15%`; `max 20.6104 ms > 20.0 ms`), passing only an **exploratory opt-in target** (`<= +50% / <= 25 ms`, with `CI95_high=+52.11%` & `R6=+56.44%`), selected and validated in-sample on `mixed_length_trace`.
- **B2:** Discloses `CUTILE_FORCE_UNGROUPED_GQA` capture-time semantics, `48 = 24L x 2` warmup+capture launches, and all `12/12` `G = 32` raw metrics across `fp16`, `bf16`, and `fp8_e4m3fn`.
- **B3:** Explicitly states **zero modifications to `attention_gqa.py`**, relabels all `CI95_high < 1.0` cells as **`SIGNIFICANT_REGRESSION`** (all 3 `causal_only_sw0` prefill cells `0.49x–0.54x` + `4K W=4096` prefill `0.53x`), presents all 15 cells with 95% CIs, marks Split-KV `W=4096` vs `W=0` latency-only above 4K alongside the `W=4096` vs unskipped-masked `W=4096` identity check (`cos=1.0, max_diff=8e-6` at `8K`), discloses synthetic FP16 / unmeasured BF16+FP8 throughput, and notes `dynamic_loop=True` default-on & CUDA-Graph-compatible in serving.
- **External engines, open items, & process records:** Pinned `vLLM 0.34.0` / `SGLang 0.5.23` (`-15.3%` to `-18.0%` throughput deficit, `3.03` vs `1.68 / 1.60 ms` ITL p50, no competitive claims) and Phase 21.1 **encoder gate calibration** (`OPEN`) are both carried forward; `v5.1.0` (`d44ad0b`, tag `ed31fba`) on `origin` confirmed as approved prior to push (historical unapproved `v3.8.0`/`v4.2.0` violations retained, plus Phase 30 skipped B3/STOP 4 hold note).
- **Synchronized across:** `CHANGELOG.md`, `README.md`, `docs/OPERATIONAL_LIMITS.md`, `phase30/PHASE30_QUALIFICATION_DASHBOARD.md`, `phase30/B1_chunked_prefill_sweep.{md,json}`, `phase30/B2_B3_gqa_fallback_and_exact_sparsity.{md,json}`, and `phase30/STOP4_RELEASE_READINESS_REPORT.{md,json}`.
