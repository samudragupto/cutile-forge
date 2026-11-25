# Phase 25 Real-Checkpoint Precision, Memory & Prefix Caching Evaluation

- Commit: `33883957b45741d1a8835375e0a171f8575f3baf`

| Checkpoint | KV Dtype | Greedy vs FP16 | Bytes/tok/layer | Decode tok/s | Peak VRAM (MB) |
|---|---|---|---:|---:|---:|
| `qwen2.5-0.5b` | `fp16` | 32/32 | 512.0 | 798.04 | 1533.5 |
| `qwen2.5-0.5b` | `bf16` | 32/32 | 512.0 | 795.93 | 1533.5 |
| `qwen2.5-0.5b` | `fp8_e4m3fn` | 32/32 | 264.0 | 790.57 | 1539.7 |
| `mistral-7b-v0.1-gptq` | `fp16` | 32/32 | 4096.0 | 229.36 | 4605.3 |
| `mistral-7b-v0.1-gptq` | `bf16` | 32/32 | 4096.0 | 227.89 | 4605.3 |
| `mistral-7b-v0.1-gptq` | `fp8_e4m3fn` | 32/32 | 2056.0 | 216.73 | 4669.6 |

| Checkpoint | Shared Prefix (tok) | Cold TTFT (ms) | Warm TTFT (ms) | Warm Ratio | Greedy Match | Cross-Tenant Hits |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | 1024 | 10.76 | 4.99 | 0.464 | 100.0% | 0 |
| `mistral-7b-v0.1-gptq` | 528 | 58.51 | 7.14 | 0.122 | 100.0% | 0 |
