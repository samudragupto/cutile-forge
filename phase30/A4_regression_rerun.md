# Phase 30 Task A4: Full Numerical Correctness & Frozen-15 Regression Rerun

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Evaluated Commit (`A4`):** `67ebd38863e832f5faba9b737ac0637b4ad02f48`
- **A1 Fix Commit:** `58173a240a2000140152b4dcfeb46a2214dac540`
- **Runtime Code Diff vs A3 (`8884305..67ebd38 -- cutile_forge/`):** `0` bytes (zero runtime code changes)
- **Runtime Code Diff vs A1 Fix (`58173a2..67ebd38 -- cutile_forge/`):** `0` bytes (zero runtime code changes)
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120, single-GPU)`

---

## 1. Strict 8-Model Regression (`cutile-forge regress --tier full`) — `3 PASS / 5 FAIL`

Source: [`phase30/a4_eval/regress_full/regress_full.json`](a4_eval/regress_full/regress_full.json) (commit `67ebd38863e832f5faba9b737ac0637b4ad02f48`, imported `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`).

| Model | Status | Gate | Raw Value | Comparator | Threshold | Boolean |
|---|---|---|---:|---|---:|---|
| `Mistral-7B` | **PASS** | `logit_cos_sim` | `0.99999952` | `>=` | `0.9999` | `True` |
| `Mistral-7B` | **PASS** | `ppl_rel_diff` | `0.00002897` | `<=` | `0.01` | `True` |
| `Mistral-7B` | **PASS** | `greedy_exact_matches` | `5.0` | `==` | `5.0` | `True` |
| `Qwen2.5-0.5B` | **FAIL** | `logit_cos_sim` | `0.99999750` | `>=` | `0.9999` | `True` |
| `Qwen2.5-0.5B` | **FAIL** | `ppl_rel_diff` | `0.00025102` | `<=` | `0.01` | `True` |
| `Qwen2.5-0.5B` | **FAIL** | `greedy_exact_matches` | `4.0` | `==` | `5.0` | `False` |
| `Mixtral-8x7B` | **FAIL** | `logit_cos_sim` | `0.99999458` | `>=` | `0.9999` | `True` |
| `Mixtral-8x7B` | **FAIL** | `ppl_rel_diff` | `0.00131264` | `<=` | `0.01` | `True` |
| `Mixtral-8x7B` | **FAIL** | `greedy_exact_matches` | `3.0` | `==` | `5.0` | `False` |
| `SigLIP ViT-B/16` | **FAIL** | `emb_cos_sim` | `0.99997926` | `>=` | `0.9999` | `True` |
| `SigLIP ViT-B/16` | **FAIL** | `max_abs_diff` | `0.12500000` | `<` | `0.05` | `False` |
| `Whisper-Tiny` | **FAIL** | `emb_cos_sim` | `0.99999583` | `>=` | `0.9999` | `True` |
| `Whisper-Tiny` | **FAIL** | `max_abs_diff` | `0.31347656` | `<` | `0.1` | `False` |
| `LLaVA-1.5` | **PASS** | `logit_cos_sim` | `0.99999982` | `>=` | `0.9999` | `True` |
| `LLaVA-1.5` | **PASS** | `greedy_token_matches` | `16.0` | `==` | `16.0` | `True` |
| `DiT-XL/2` | **PASS** | `output_cos_sim` | `0.99999863` | `>=` | `0.9999` | `True` |
| `DiT-XL/2` | **PASS** | `max_abs_diff` | `0.00439453` | `<` | `0.05` | `True` |
| `Llama-2-70B` | **FAIL** | `logit_cos_sim` | `0.99999797` | `>=` | `0.9999` | `True` |
| `Llama-2-70B` | **FAIL** | `ppl_rel_diff` | `0.00023809` | `<=` | `0.01` | `True` |
| `Llama-2-70B` | **FAIL** | `greedy_exact_matches` | `4.0` | `==` | `5.0` | `False` |

---

## 2. Held-Out `5 × 256` Parity per KV Format (`fp16`, `bf16`, `fp8_e4m3fn`)

Source: [`phase30/a4_eval/heldout_5x256/heldout_5x256_per_format.json`](a4_eval/heldout_5x256/heldout_5x256_per_format.json) (`all_passed = True`, `Qwen/Qwen2.5-0.5B`).

| KV Format | Partial MM (/1280) | Identical MM (/1280) | Total MM (/2560) | Min Prefill Cos | Max Prefill Diff | Gate | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `fp16` | `0` | `0` | `0` | `0.99999782` | `0.032942` | `== 0` | **PASS** |
| `bf16` | `0` | `0` | `0` | `0.99998391` | `0.105713` | `== 0` | **PASS** |
| `fp8_e4m3fn` | `0` | `0` | `0` | `0.99937582` | `0.438317` | `== 0` | **PASS** |

- `fp8_e4m3fn` matches the A1 fix result (`0/1280` partial + `0/1280` identical = `0/2560` mismatches), closing the 29G held-out parity gap across all three formats.

---

## 3. Frozen `15/15` Non-Regression (`15/15 PASS`)

Source: [`phase30/a4_eval/frozen_15_check/frozen_15_report.json`](a4_eval/frozen_15_check/frozen_15_report.json) (`all_passed = True`, in-process `C=64 = 3317.0 tok/s`, supplementary SSE `C=64` median `2955.41 tok/s` / `89.1%`).

| Gate ID | `v5.0.0` Before | `29D` (`76df656`) | `A4` (`67ebd38`) Med | Mean (N) | 95% CI | Target | Boolean |
|---|---:|---:|---:|---|---|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | `53.923` | `53.9` | **`53.923`** | `53.207` (`N=5`) | `[51.756, 54.658]` | `<= 55.0` | **`True`** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | `6.46` | `6.37` | **`6.46`** | `6.44` (`N=5`) | `[6.374, 6.506]` | `<= 10.5` | **`True`** |
| `small_lm_qwen25_05b.prefill_512_ms` | `4.147` | `4.131` | **`4.601`** | `6.69` (`N=5`) | `[0.276, 13.103]` | `<= 8.0` | **`True`** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | `828.01` | `833.54` | **`823.77`** | `805.72` (`N=5`) | `[764.56, 846.88]` | `>= 500.0` | **`True`** |
| `decode_mistral7b_gptq.c1_tok_s` | `251.33` | `252.34` | **`251.85`** | `249.82` (`N=5`) | `[245.07, 254.56]` | `>= 220.0` | **`True`** |
| `decode_mistral7b_gptq.c4_tok_s` | `919.23` | `904.05` | **`897.42`** | `894.78` (`N=5`) | `[866.58, 922.98]` | `>= 800.0` | **`True`** |
| `decode_mistral7b_gptq.c16_tok_s` | `3355.41` | `3380.61` | **`3332.55`** | `3337.42` (`N=5`) | `[3226.06, 3448.79]` | `>= 2850.0` | **`True`** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | `3.98` | `3.963` | **`3.971`** | `4.004` (`N=5`) | `[3.927, 4.081]` | `<= 4.5` | **`True`** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | `138.68` | `140.62` | **`139.71`** | `138.77` (`N=5`) | `[131.43, 146.11]` | `>= 62.0` | **`True`** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | `0.0` | `0.0` | **`0.0`** | `0.0` (`N=1`) | `[0.0, 0.0]` | `<= 0.0` | **`True`** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | `2056.0` | `2056.0` | **`2056.0`** | `2056.0` (`N=1`) | `[2056.0, 2056.0]` | `<= 2056.0` | **`True`** |
| `memory_and_fp8_kv.mistral_vram_mb` | `8616.6` | `8616.6` | **`8616.6`** | `8616.6` (`N=1`) | `[8616.6, 8616.6]` | `<= 8800.0` | **`True`** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | `3.8255` | `3.82` | **`3.8144`** | `3.8149` (`N=5`) | `[3.8101, 3.8197]` | `<= 3.86` | **`True`** |
| `http_serving_c64_nonstream.http_nonstream_pct` | `90.5` | `89.92` | **`89.89`** | `89.82` (`N=3`) | `[89.04, 90.61]` | `>= 88.0` | **`True`** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | `2986.09` | `2983.03` | **`2981.7`** | `2979.5` (`N=3`) | `[2953.33, 3005.67]` | `>= 2610.0` | **`True`** |

---

## 4. Full Pytest Suite Counts (`tests/ benchmarks/correctness/`) & Immutability

- **CPU Pytest (`CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/`):** collected `415`, **254 passed, 161 skipped, 0 failed** (`20.07s`).
- **GPU Pytest (`pytest -q tests/ benchmarks/correctness/`):** collected `415`, **415 passed, 0 skipped, 0 failed**, `1` warning (`99.23s`).
- **Formatting & Linting (`run_phase30_a4_wrappers.py`):** `black --check` and `ruff check` clean.
- **Immutable artifacts diff (`git diff d44ad0b -- phase29/ benchmarks/validation_artifacts/`):** `0` bytes (empty).
