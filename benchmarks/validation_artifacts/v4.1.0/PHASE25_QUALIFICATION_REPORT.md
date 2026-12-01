# CuTileForge `v4.1.0` — Phase 25 Qualification Report

- **Target Tag / Release:** `v4.1.0` (branch `phase25-v4.1.0`, from baseline `v4.0.0` `ed53d3b`)
- **Qualified Runtime Source SHA (`S_final`):** `e43cda76e830824fd079707644cf47bd3307db66` (`cutile_forge` tree SHA `54d8554f2433b7d9c9cc263a1a16cf3b1626ea87`)
- **Qualification Harness SHA:** `be94efdcb5581711a31a5d08852673791508ec50` (identical `cutile_forge` runtime tree `54d8554`)
- **Hardware / Software:** `NVIDIA GeForce RTX 5090 (sm_120)`, `CUDA 13.2`, `torch 2.15.0+cu132`, `cuda_tile 1.8.1`, `transformers 5.23.0`

## 1. Test & Static Analysis Summary (`S_final = e43cda7`)

| Verification Check | Scope | Result | Artifact |
|---|---|---:|---|
| Lint / Format / Types | `ruff`, `black`, `mypy --ignore-missing-imports` (`96` modules) | `0` errors | CI / Local |
| Full CPU Test Suite | `CUDA_VISIBLE_DEVICES="" pytest -q tests/ benchmarks/correctness/` | **219 passed, 110 skipped** (`329` collected) | [`pytest_cpu_full.txt`](phase25_qual/pytest_cpu_full.txt) |
| Full GPU Test Suite | `pytest -q tests/ benchmarks/correctness/` | **329 passed** (`0` failed, `0` skipped) | [`pytest_gpu_full.txt`](phase25_qual/pytest_gpu_full.txt) |
| Phase 25 Pre-Fix Repros | `pytest -q tests/test_phase25_repros.py` | **6 passed** (from `6 failed` on baseline) | [`repro_after_fix.txt`](phase25b/repro_after_fix.txt) |
| Held-Out Q/K/V Oracle | Seeds `1001..1016`, FP16/BF16/FP8 + `600×` outlier + offload | **12/12 PASS** | [`oracle_and_precision.md`](phase25_qual/oracle_and_precision.md) |
| Serving Tenant Isolation & Reclaim | HTTP `tenant_api_keys` spoof defense + default-off unauth + CUDA `SHARED`/`RETIRING` | **PASS (`0` spoof hits)** | [`serving_tenant_and_reclaim_audit.md`](phase25_qual/serving_tenant_and_reclaim_audit.md) |
| Real-Ckpt Precision & Prefix Reuse | `Qwen2.5-0.5B` & `Mistral-7B-GPTQ` (`kv_dtypes` valid; `prefix_cache` **SUPERSEDED**) | **32/32 dtype parity; prefix claims superseded by Phase 29A/29B** | [`PHASE25E_PREFIX_CACHE_CORRECTION.md`](PHASE25E_PREFIX_CACHE_CORRECTION.md) / [`memory_and_prefix.md`](phase25_qual/memory_and_prefix.md) |
| Long Context & Cached-Decode Limits | `Llama-3.2-1B` 128K (`prompt=131,064`, `decode=8`, `max_pos=131,071`); `Mistral`/`Qwen` 32K; `Mixtral` UNVALIDATED | **PASS** (graph & eager limit checks) | [`long_context.md`](phase25_qual/long_context.md) |
| Mixtral P2 4-Way Replay | `256/256` own rollout + canonical `v3.9.0` 198-tok 4-way replay | **4/4 select `28725` at step 185 (`0` non-tie diffs)** | [`mixtral_p2_replay_final.md`](phase25_qual/mixtral_p2_replay_final.md) |
| Cached Checkpoint Dispatch Audit | `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Mistral-7B`, `Mixtral-8x7B` | **`0` forbidden ATen compute, `0` syncs** | [`cached_models_audit.md`](phase25_qual/cached_models_audit.md) |
| Reconciled Original Frozen Targets | 13 non-serving + 2 HTTP non-stream C=64 (`3-boot × 3-pass`) | **15/15 PASS** | [`reconciled_15_frozen_gates.md`](phase25_qual/reconciled_15_frozen_gates.md) |
| Strict 8-Model Regression | `cutile-forge regress --tier full` (unchanged strict thresholds) | **3 PASS / 5 FAIL** (`0` regressions) | [`regress_full.md`](phase25_regression/regress_full.md) |

## 2. Reconciled `15/15` Original `v4.0.0` Frozen Gates

Authoritative gate definitions in [`frozen_targets.json`](../v4.0.0/phase24_freeze/frozen_targets.json).

| Gate ID | Workload Metric | v4.0.0 RC2 | v4.1.0 (`e43cda7`) | Comparator | Frozen Target | Verdict |
|---|---|---:|---:|:---:|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | 48.03 | 53.151 | `<=` | 55.0 | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | 8.43 | 6.24 | `<=` | 10.5 | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | 5.39 | 4.145 | `<=` | 8.0 | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | 892.75 | 828.3 | `>=` | 500.0 | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | 241.0 | 251.32 | `>=` | 220.0 | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | 815.9 | 914.84 | `>=` | 800.0 | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | 2917.4 | 3341.6 | `>=` | 2850.0 | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | 4.15 | 3.98 | `<=` | 4.5 | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | 69.25 | 138.71 | `>=` | 62.0 | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | 0.0 | 0.0 | `<=` | 0.0 | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | 2056.0 | `<=` | 2056.0 | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | 8592.0 | 8616.6 | `<=` | 8800.0 | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | 3.59 | 3.8204 | `<=` | 3.86 | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | 88.77 | 89.35 | `>=` | 88.0 | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | 2947.99 | 2946.19 | `>=` | 2610.0 | **PASS** |

- **Supplementary Non-Frozen Serving Telemetry:** 3-boot `http_stream_c64` median = **`2,985.39 tok/s`** (**`90.54%`** of `3,297.39 tok/s` in-process, CV=`0.98%`).
- **Provenance Detail:** Full per-artifact SHA & `cutile_forge/` tree map recorded in [`sha_provenance_map.md`](phase25_qual/sha_provenance_map.md).
