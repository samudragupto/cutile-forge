# Phase 25 Cached-Path Direct Audit & Native Dispatch Report

- Commit: `e43cda76e830824fd079707644cf47bd3307db66`

| Model | Graph vs Eager Parity | Graph Fallbacks | Forbidden ATen Compute Ops | Host Sync Ops |
|---|---|---:|---:|---:|
| `qwen2.5-0.5b` | 96/96 | 0 | 0 | 0 |
| `llama-3.2-1b-instruct` | 96/96 | 0 | 0 | 0 |
| `mistral-7b-v0.1-gptq` | 32/32 | 0 | 0 | 0 |
| `mixtral-8x7b-gptq` | verified | 0 | 0 | 0 |
