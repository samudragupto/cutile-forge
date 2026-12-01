# Phase 25 Real-Checkpoint Precision, Memory & Prefix Caching Evaluation

> [!WARNING]
> **SUPERSEDED (Prefix Caching Claims):** See [`PHASE25E_PREFIX_CACHE_CORRECTION.md`](../PHASE25E_PREFIX_CACHE_CORRECTION.md). The prefix caching table below measured single-sequence cloned dense KV tensors in `RadixPrefixCache` (`hit_rate` logged `0.0`, `0` physical `DynamicBlockPool` blocks shared) rather than physical KV block sharing through `ContinuousBatchScheduler`, which yielded `0/32` hits on `v5.0.0`. The KV dtype rows remain historical dtype layout records only.

- Commit: `e43cda76e830824fd079707644cf47bd3307db66`

| Checkpoint | KV Dtype | Greedy vs FP16 | Bytes/tok/layer | Decode tok/s | Peak VRAM (MB) |
|---|---|---|---:|---:|---:|
| `qwen2.5-0.5b` | `fp16` | 32/32 | 512.0 | 799.82 | 1533.5 |
| `qwen2.5-0.5b` | `bf16` | 32/32 | 512.0 | 796.32 | 1533.5 |
| `qwen2.5-0.5b` | `fp8_e4m3fn` | 32/32 | 264.0 | 791.68 | 1539.7 |
| `mistral-7b-v0.1-gptq` | `fp16` | 32/32 | 4096.0 | 229.33 | 4605.3 |
| `mistral-7b-v0.1-gptq` | `bf16` | 32/32 | 4096.0 | 227.98 | 4605.3 |
| `mistral-7b-v0.1-gptq` | `fp8_e4m3fn` | 32/32 | 2056.0 | 216.80 | 4669.6 |

| Checkpoint | Shared Prefix (tok) | Cold TTFT (ms) | Warm TTFT (ms) | Warm Ratio | Greedy Match | Cross-Tenant Hits |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | 1024 | 10.72 | 4.75 | 0.443 | 100.0% | 0 |
| `mistral-7b-v0.1-gptq` | 528 | 58.42 | 6.94 | 0.119 | 100.0% | 0 |
