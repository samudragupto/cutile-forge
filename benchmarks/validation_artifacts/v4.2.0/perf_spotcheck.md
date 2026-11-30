# Phase 26 Performance Spot-Check vs v4.0.0 Frozen Targets (`v4.2.0-candidate`)

- Commit: `76cf7a0bdcc392687aa96bee97c3780accba38a9` | `cutile_forge` tree: `790a65da8e5fef6decf8d70cbf75ba7697a3cb3d` | Gates Passed: **13/13**

| Gate | Measured | v4.0.0 Target | Pass |
|---|---:|---:|---|
| Mistral-7B Prefill S=512 (ms) | 53.839 | <= 55.0 | True |
| Mistral-7B C=1 TTFT (ms) | 6.29 | <= 10.5 | True |
| Mistral-7B C=1 Decode (tok/s) | 251.69 | >= 220.0 | True |
| Mistral-7B C=4 Decode (tok/s) | 918.39 | >= 800.0 | True |
| Mistral-7B C=16 Decode (tok/s) | 3358.38 | >= 2850.0 | True |
| Mistral-7B C=1 ITL p50 (ms) | 3.97 | <= 4.5 | True |
| Mistral-7B Peak VRAM (MB) | 8616.6 | <= 8800.0 | True |
| Qwen2.5-0.5B Prefill S=512 (ms) | 4.141 | <= 8.0 | True |
| Qwen2.5-0.5B C=1 Decode (tok/s) | 829.29 | >= 500.0 | True |
| Mixtral-8x7B C=1 Decode (tok/s) | 137.69 | >= 62.0 | True |
| Mixtral-8x7B Routing Host Syncs / Step | 0 | <= 0 | True |
| 32L 32K FP8 Step Latency (ms) | 3.8244 | <= 3.86 | True |
| FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | <= 2056.0 | True |

Supplementary (`Llama-3.2-1B-Instruct` CUDA Graph C=1): `prefill_512_ms=7.537`, `c1_tok_s=519.36`, `graph_fallback_count=0`.
