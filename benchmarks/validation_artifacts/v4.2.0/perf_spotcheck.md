# Phase 26 Performance Spot-Check vs v4.0.0 Frozen Targets (`v4.2.0-candidate`)

- Commit: `8a111dc5c5c2f326b7af5027211019f893be6562` | `cutile_forge` tree: `111aa0536330d9703966c8f4de45d3bc0350dcff` | Gates Passed: **13/13**

| Gate | Measured | v4.0.0 Target | Pass |
|---|---:|---:|---|
| Mistral-7B Prefill S=512 (ms) | 53.899 | <= 55.0 | True |
| Mistral-7B C=1 TTFT (ms) | 6.54 | <= 10.5 | True |
| Mistral-7B C=1 Decode (tok/s) | 250.74 | >= 220.0 | True |
| Mistral-7B C=4 Decode (tok/s) | 919.9 | >= 800.0 | True |
| Mistral-7B C=16 Decode (tok/s) | 3363.49 | >= 2850.0 | True |
| Mistral-7B C=1 ITL p50 (ms) | 3.99 | <= 4.5 | True |
| Mistral-7B Peak VRAM (MB) | 8616.6 | <= 8800.0 | True |
| Qwen2.5-0.5B Prefill S=512 (ms) | 4.151 | <= 8.0 | True |
| Qwen2.5-0.5B C=1 Decode (tok/s) | 828.4 | >= 500.0 | True |
| Mixtral-8x7B C=1 Decode (tok/s) | 138.29 | >= 62.0 | True |
| Mixtral-8x7B Routing Host Syncs / Step | 0 | <= 0 | True |
| 32L 32K FP8 Step Latency (ms) | 3.821 | <= 3.86 | True |
| FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | <= 2056.0 | True |

Supplementary (`Llama-3.2-1B-Instruct` CUDA Graph C=1): `prefill_512_ms=7.575`, `c1_tok_s=519.53`, `graph_fallback_count=0`.
