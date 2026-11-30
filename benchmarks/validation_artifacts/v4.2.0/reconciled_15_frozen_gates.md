# Reconciled 15/15 Original Frozen Gates (`v4.0.0` Manifest vs Phase 26 `v4.2.0` Candidate)

- Tested Source SHA: `8a111dc5c5c2f326b7af5027211019f893be6562` (`cutile_forge` tree: `111aa0536330d9703966c8f4de45d3bc0350dcff`)
- Descends from verified `v4.1.0` (`3479f3d69bd7c09f1681ef0c66ce11980ee93dbc`): **True** ([Phase 25 Sign-Off](../v4.1.0/PHASE25_QUALIFICATION_REPORT.md), [Phase 25 SHA Map](../v4.1.0/phase25_qual/sha_provenance_map.md))
- Non-Regression SHA: `8a111dc5c5c2f326b7af5027211019f893be6562` | Serving SHA: `8a111dc5c5c2f326b7af5027211019f893be6562`
- **Gates Passed: 15/15** | Request Isolation: **PASS** | Disconnect Cleanup: **PASS**

| Gate ID | Workload Metric | v4.0.0 RC2 | Phase 26 Measured | Comparator | Frozen Target | Verdict |
|---|---|---:|---:|:---:|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | 48.03 | 53.899 | `<=` | 55.0 | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | 8.43 | 6.54 | `<=` | 10.5 | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | 5.39 | 4.151 | `<=` | 8.0 | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | 892.75 | 828.4 | `>=` | 500.0 | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | 241.0 | 250.74 | `>=` | 220.0 | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | 815.9 | 919.9 | `>=` | 800.0 | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | 2917.4 | 3363.49 | `>=` | 2850.0 | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | 4.15 | 3.99 | `<=` | 4.5 | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | 69.25 | 138.29 | `>=` | 62.0 | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | 0.0 | 0.0 | `<=` | 0.0 | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | 2056.0 | `<=` | 2056.0 | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | 8592.0 | 8616.6 | `<=` | 8800.0 | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | 3.59 | 3.821 | `<=` | 3.86 | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | 88.77 | 88.79 | `>=` | 88.0 | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | 2947.99 | 2930.15 | `>=` | 2610.0 | **PASS** |

## Serving Safety Checks (3-Boot HTTP Runner)
- Request Isolation (`C=4: 4/4`, `C=16: 16/16` across 3 boots): **PASS**
- Mid-stream Disconnect Cleanup (`inflight_after=0`, `active_kv_slots_after=0`, `disconnects_delta>=1` across 3 boots): **PASS**

## Supplementary Non-Frozen Serving Telemetry
- `http_stream_c64` (3-boot median): **2981.84 tok/s** (**90.36%** of in-process, CV=0.32%)
