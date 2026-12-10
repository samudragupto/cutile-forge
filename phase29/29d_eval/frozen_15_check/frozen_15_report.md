# Phase 29D Canonical Frozen 15/15 Verification (`76df656`)

- **Imported module:** `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py`
- **Commit / `cutile_forge` tree:** `41f9beaac41378f37f7dab3304d203a07a2c19f3` / `0341b2375d7e241cd94e12e0412e3f0d1865f460` (matches `76df6560e64db8909a913fef3c96683684d06a10`)
- **v5.0.0 Baseline Artifact:** `benchmarks/validation_artifacts/v5.0.0/frozen_15_gates_reconciliation.json` (`741cf5a` / `v5.0.0` `15/15`)
- **Frozen Manifest:** `benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json`
- **Result:** **15/15 PASS** (`all_passed=True`)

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

In-process C=64 median: `3317.45 tok/s`. Supplementary SSE C=64 median: `2936.35 tok/s` (`88.51%` of in-process).

### Notes
1. **Qwen prefill CI skew:** `small_lm_qwen25_05b.prefill_512_ms` has a skewed distribution due to a run-0 outlier (`16.892 ms` vs `[4.172, 4.123, 4.131, 4.081] ms`), giving median `4.131 ms`, mean `6.680 ms`, and 95% CI `[-0.409, 13.768] ms`. **Median** is the canonical gate statistic (consistent with Phase 26/28 `frozen_targets.json` methodology), and both median and mean pass `<= 8.0 ms`.
2. **HTTP nonstream % denominator drift:** `http_nonstream_pct` moved from `90.5%` to `89.92%` (`-0.58%`) while absolute throughput was flat (`2,986.09 -> 2,983.03 tok/s`, `-0.1%`). This is **denominator drift, not throughput regression** (the in-process `C=64` baseline moved from `3,299.39` to `3,317.45 tok/s`).
