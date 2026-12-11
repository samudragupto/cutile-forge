# Phase 29D Canonical Frozen 15/15 Verification (`76df656`)

- **Imported module:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Commit / `cutile_forge` tree:** `67ebd38863e832f5faba9b737ac0637b4ad02f48` / `cef71cc996403297b66b1a8a071dc9b18ff8f9e8` (matches `67ebd38863e832f5faba9b737ac0637b4ad02f48`)
- **v5.0.0 Baseline Artifact:** `benchmarks/validation_artifacts/v5.0.0/frozen_15_gates_reconciliation.json` (`741cf5a` / `v5.0.0` `15/15`)
- **Frozen Manifest:** `benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json`
- **Result:** **15/15 PASS** (`all_passed=True`)

| Gate ID | Description | `v5.0.0` Before | `76df656` After (Med) | Mean | N | 95% CI | Target | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | 53.923 | **53.923** | 53.207 | 5 | [51.756, 54.658] | `<= 55.0` | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | 6.46 | **6.46** | 6.44 | 5 | [6.374, 6.506] | `<= 10.5` | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | 4.147 | **4.601** | 6.69 | 5 | [0.276, 13.103] | `<= 8.0` | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | 828.01 | **823.77** | 805.72 | 5 | [764.56, 846.88] | `>= 500.0` | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | 251.33 | **251.85** | 249.82 | 5 | [245.07, 254.56] | `>= 220.0` | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | 919.23 | **897.42** | 894.78 | 5 | [866.58, 922.98] | `>= 800.0` | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | 3355.41 | **3332.55** | 3337.42 | 5 | [3226.06, 3448.79] | `>= 2850.0` | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | 3.98 | **3.971** | 4.004 | 5 | [3.927, 4.081] | `<= 4.5` | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | 138.68 | **139.71** | 138.77 | 5 | [131.43, 146.11] | `>= 62.0` | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | 0.0 | **0.0** | 0.0 | 1 | [0.0, 0.0] | `<= 0.0` | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | **2056.0** | 2056.0 | 1 | [2056.0, 2056.0] | `<= 2056.0` | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | 8616.6 | **8616.6** | 8616.6 | 1 | [8616.6, 8616.6] | `<= 8800.0` | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | 3.8255 | **3.8144** | 3.8149 | 5 | [3.8101, 3.8197] | `<= 3.86` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | 90.5 | **89.89** | 89.82 | 3 | [89.04, 90.61] | `>= 88.0` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | 2986.09 | **2981.7** | 2979.5 | 3 | [2953.33, 3005.67] | `>= 2610.0` | **PASS** |

In-process C=64 median: `3317.0 tok/s`. Supplementary SSE C=64 median: `2955.41 tok/s` (`89.1%` of in-process).
