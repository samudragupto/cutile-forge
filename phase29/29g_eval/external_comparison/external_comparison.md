# Phase 29G External Engine Comparison (`Qwen/Qwen2.5-0.5B` FP16)

- **Imported `cutile_forge`:** `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py`
- **Commit / Tree:** `ea3089852665741b813973f87477c54fd0f4682f` / `0341b2375d7e241cd94e12e0412e3f0d1865f460` (`== 76df656`)
- **Pinned Version Drift (`external_baseline_env.json`):** `drift_detected=False` ([version_pin_drift_check.json](version_pin_drift_check.json))
- **Workloads Manifest:** `phase29/baseline_v500/effective_http_workloads_manifest.json` (`sha256:449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7`; `N = 3` timed runs + `1` warmup per engine/workload via `/v1/chat/completions` SSE)

## Shared-Prefix Workload (32 reqs/run, `max_tokens=32`)

| Engine | Completed | Throughput tok/s Mean `[95% CI]` (Med) | TTFT p50 ms Mean `[95% CI]` | TTFT p99 ms Mean `[95% CI]` | ITL p50 ms Mean `[95% CI]` | ITL p99 ms Mean `[95% CI]` |
|---|---:|---|---|---|---|---|
| CuTileForge v5.1.0 (`pc=True`, `chunked=False` default) | 96/96 | **5801.19** `[5493.72, 6108.66]` (5809.83) | 12.46 `[12.07, 12.85]` | 17.46 `[16.99, 17.94]` | 2.58 `[2.31, 2.86]` | 9.73 `[9.13, 10.33]` |
| CuTileForge v5.1.0 (`pc=True`, `chunked=True` opt-in) | 96/96 | **5803.78** `[5570.44, 6037.12]` (5790.85) | 12.83 `[10.88, 14.77]` | 17.94 `[16.39, 19.50]` | 2.59 `[2.35, 2.84]` | 9.72 `[9.43, 10.00]` |
| vLLM 0.34.0 (`enable-prefix-caching`, `enable-chunked-prefill`) | 96/96 | **6949.85** `[6837.80, 7061.90]` (6942.87) | 14.69 `[12.28, 17.10]` | 17.90 `[17.36, 18.44]` | 1.94 `[1.67, 2.21]` | 3.97 `[3.82, 4.12]` |
| SGLang 0.5.23 (`RadixAttention` + `chunked-prefill` default) | 96/96 | **6848.87** `[6436.44, 7261.31]` (6780.91) | 26.52 `[-8.53, 61.57]` | 37.71 `[-21.17, 96.59]` | 1.45 `[1.34, 1.57]` | 28.91 `[-15.03, 72.86]` |

## Mixed-Length Trace (48 reqs/run, `max_tokens in {32,48,64}`)

| Engine | Completed | Throughput tok/s Mean `[95% CI]` (Med) | TTFT p50 ms Mean `[95% CI]` | TTFT p99 ms Mean `[95% CI]` | ITL p50 ms Mean `[95% CI]` | ITL p99 ms Mean `[95% CI]` |
|---|---:|---|---|---|---|---|
| CuTileForge v5.1.0 (`pc=True`, `chunked=False` default) | 144/144 | **4453.67** `[4217.14, 4690.20]` (4426.13) | 13.28 `[11.03, 15.52]` | 65.36 `[3.34, 127.38]` | 3.03 `[2.30, 3.76]` | 35.31 `[-52.50, 123.12]` |
| CuTileForge v5.1.0 (`pc=True`, `chunked=True` opt-in) | 144/144 | **4352.21** `[4227.39, 4477.03]` (4326.02) | 12.55 `[11.41, 13.69]` | 53.44 `[47.62, 59.25]` | 3.22 `[2.98, 3.46]` | 11.99 `[10.97, 13.01]` |
| vLLM 0.34.0 (`enable-prefix-caching`, `enable-chunked-prefill`) | 144/144 | **5267.35** `[5257.06, 5277.65]` (5265.57) | 9.36 `[9.18, 9.54]` | 13.58 `[12.05, 15.10]` | 1.68 `[1.61, 1.75]` | 2.96 `[2.79, 3.13]` |
| SGLang 0.5.23 (`RadixAttention` + `chunked-prefill` default) | 144/144 | **5307.70** `[5247.41, 5367.98]` (5304.63) | 20.35 `[18.26, 22.45]` | 29.09 `[26.66, 31.52]` | 1.60 `[1.53, 1.67]` | 40.71 `[18.10, 63.32]` |

## Raw Server & Request Logs

- **cutile_default**: `phase29/29g_eval/external_comparison/raw_logs/cutile_default_server.stdout.log`, `phase29/29g_eval/external_comparison/raw_logs/cutile_default_server.stderr.log`, `phase29/29g_eval/external_comparison/raw_logs/cutile_default_shared_prefix_workload_runs.jsonl`, `phase29/29g_eval/external_comparison/raw_logs/cutile_default_mixed_length_trace_runs.jsonl`
- **cutile_chunked**: `phase29/29g_eval/external_comparison/raw_logs/cutile_chunked_server.stdout.log`, `phase29/29g_eval/external_comparison/raw_logs/cutile_chunked_server.stderr.log`, `phase29/29g_eval/external_comparison/raw_logs/cutile_chunked_shared_prefix_workload_runs.jsonl`, `phase29/29g_eval/external_comparison/raw_logs/cutile_chunked_mixed_length_trace_runs.jsonl`
- **vllm_0_34_0**: `phase29/29g_eval/external_comparison/raw_logs/vllm_0_34_0_server.stdout.log`, `phase29/29g_eval/external_comparison/raw_logs/vllm_0_34_0_server.stderr.log`, `phase29/29g_eval/external_comparison/raw_logs/vllm_0_34_0_shared_prefix_workload_runs.jsonl`, `phase29/29g_eval/external_comparison/raw_logs/vllm_0_34_0_mixed_length_trace_runs.jsonl`
- **sglang_0_5_23**: `phase29/29g_eval/external_comparison/raw_logs/sglang_0_5_23_server.stdout.log`, `phase29/29g_eval/external_comparison/raw_logs/sglang_0_5_23_server.stderr.log`, `phase29/29g_eval/external_comparison/raw_logs/sglang_0_5_23_shared_prefix_workload_runs.jsonl`, `phase29/29g_eval/external_comparison/raw_logs/sglang_0_5_23_mixed_length_trace_runs.jsonl`
