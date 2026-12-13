# Phase 29D Canonical Frozen 15/15 Verification (`76df656`)

- **Imported module:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Commit / `cutile_forge` tree:** `8c8e5aced329521286da50d57fb5d0e82454897b` / `aef1e826485c207fd5ae0eea1c0f84ded95ca977` (matches `8c8e5aced329521286da50d57fb5d0e82454897b`)
- **v5.0.0 Baseline Artifact:** `benchmarks/validation_artifacts/v5.0.0/frozen_15_gates_reconciliation.json` (`741cf5a` / `v5.0.0` `15/15`)
- **Frozen Manifest:** `benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json`
- **Result:** **15/15 PASS** (`all_passed=True`)

| Gate ID | Description | `v5.0.0` Before | `76df656` After (Med) | Mean | N | 95% CI | Target | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | 53.923 | **47.22** | 47.228 | 5 | [47.207, 47.248] | `<= 55.0` | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | 6.46 | **6.44** | 6.55 | 5 | [6.212, 6.888] | `<= 10.5` | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | 4.147 | **3.634** | 6.101 | 5 | [-0.765, 12.967] | `<= 8.0` | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | 828.01 | **875.51** | 874.47 | 5 | [870.03, 878.91] | `>= 500.0` | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | 251.33 | **252.22** | 247.81 | 5 | [239.59, 256.02] | `>= 220.0` | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | 919.23 | **932.59** | 932.43 | 5 | [931.57, 933.28] | `>= 800.0` | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | 3355.41 | **3487.66** | 3486.73 | 5 | [3483.74, 3489.72] | `>= 2850.0` | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | 3.98 | **3.965** | 4.038 | 5 | [3.903, 4.173] | `<= 4.5` | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | 138.68 | **143.48** | 140.98 | 5 | [136.51, 145.45] | `>= 62.0` | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | 0.0 | **0.0** | 0.0 | 1 | [0.0, 0.0] | `<= 0.0` | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | **2056.0** | 2056.0 | 1 | [2056.0, 2056.0] | `<= 2056.0` | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | 8616.6 | **8616.6** | 8616.6 | 1 | [8616.6, 8616.6] | `<= 8800.0` | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | 3.8255 | **3.2862** | 3.2859 | 5 | [3.2828, 3.289] | `<= 3.86` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | 90.5 | **92.34** | 92.36 | 3 | [90.6, 94.11] | `>= 88.0` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | 2986.09 | **3047.74** | 3048.31 | 3 | [2990.49, 3106.13] | `>= 2610.0` | **PASS** |

In-process C=64 median: `3300.51 tok/s`. Supplementary SSE C=64 median: `3041.89 tok/s` (`92.16%` of in-process).
