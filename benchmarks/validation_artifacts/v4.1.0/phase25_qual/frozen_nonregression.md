# Phase 25 Frozen Performance Non-Regression vs v4.0.0 Targets

- Commit: `33883957b45741d1a8835375e0a171f8575f3baf` | Gates Passed: **12/12**

| Gate | Measured | v4.0.0 Target | Pass |
|---|---:|---:|---|
| Mistral-7B Prefill S=512 (ms) | 53.824 | <= 55.0 | True |
| Mistral-7B C=1 TTFT (ms) | 6.29 | <= 10.5 | True |
| Mistral-7B C=1 Decode (tok/s) | 251.28 | >= 220.0 | True |
| Mistral-7B C=4 Decode (tok/s) | 912.39 | >= 800.0 | True |
| Mistral-7B C=16 Decode (tok/s) | 3373.41 | >= 2850.0 | True |
| Mistral-7B C=1 ITL p50 (ms) | 3.98 | <= 4.5 | True |
| Mistral-7B Peak VRAM (MB) | 8616.6 | <= 8800.0 | True |
| Qwen2.5-0.5B Prefill S=512 (ms) | 4.135 | <= 8.0 | True |
| Qwen2.5-0.5B C=1 Decode (tok/s) | 828.03 | >= 500.0 | True |
| Mixtral-8x7B C=1 Decode (tok/s) | 139.68 | >= 62.0 | True |
| 32L 32K FP8 Step Latency (ms) | 3.8226 | <= 3.86 | True |
| FP8 KV Bytes/tok/layer (H_kv=8, D=128) | 2056.0 | <= 2056.0 | True |
