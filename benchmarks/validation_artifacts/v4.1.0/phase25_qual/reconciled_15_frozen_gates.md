# Reconciled 15/15 Original Frozen Gates (`v4.0.0` Manifest vs `v4.1.0`)

- Harness SHA (`HEAD`): `be94efdcb5581711a31a5d08852673791508ec50` (`cutile_forge` tree: `54d8554f2433b7d9c9cc263a1a16cf3b1626ea87`)
- Non-Regression SHA: `e43cda76e830824fd079707644cf47bd3307db66` | Serving SHA: `e43cda76e830824fd079707644cf47bd3307db66`
- **Gates Passed: 15/15**

| Gate ID | Workload Metric | v4.0.0 RC2 | v4.1.0 Measured | Comparator | Frozen Target | Verdict |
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

## Supplementary Non-Frozen Serving Telemetry
- `http_stream_c64` (3-boot median): **2985.39 tok/s** (**90.54%** of in-process, CV=0.98%)
