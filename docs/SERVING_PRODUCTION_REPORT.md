# Serving Stress & Sustained Soak Report (`CuTileForge v3.1.0`)

> Live OpenAI HTTP (`127.0.0.1`) validation artifact: `benchmarks/validation_artifacts/v3.1.0/phase14f_serving_stress/manifest.json`

## Concurrency Sweep

| Concurrency | Sent / OK | Success (%) | Agg Throughput (`tok/s`) | Per-Req p50 (`tok/s`) | TTFT p50/p95/p99 (ms) | ITL p50/p95/p99 (ms) | Server VRAM Alloc (MB) | Server RSS (MB) |
|---:|---|---:|---:|---:|---|---|---:|---:|
| 1 | 1 / 1 | 100.0% | 87.93 | 87.96 | 82.22/82.22/82.22 | 6.63/6.71/6.78 | 9080.97 | 5437.3 |
| 4 | 4 / 4 | 100.0% | 113.41 | 63.32 | 36.35/116.16/125.72 | 6.61/6.83/6.88 | 9247.08 | 5437.3 |
| 16 | 16 / 16 | 100.0% | 189.42 | 17.24 | 116.03/887.29/951.16 | 6.62/6.81/6.93 | 9760.66 | 5437.3 |
| 64 | 64 / 64 | 100.0% | 189.01 | 5.01 | 464.99/4371.0/4715.95 | 6.61/6.77/6.83 | 10446.85 | 5437.3 |
| 128 | 128 / 128 | 100.0% | 198.86 | 2.69 | 883.18/8402.1/9124.34 | 6.62/6.76/6.93 | 10451.46 | 5437.3 |

## Sustained Soak Summary

- **Duration:** `900.1 s` | **Succeeded / Failed:** `10092 / 0`
- **Injected Malformed Requests Rejected Safely:** `505`
- **User Output Isolation Verified:** `True`
- **TTFT p50/p95/p99:** `22.56 / 145.07 / 145.96 ms`
- **ITL p50/p95/p99:** `6.62 / 22.13 / 22.4 ms`
## Post-Warmup Host RSS & Short-Duration Loopback Soak (`v3.1.0` & `v5.0.0`)

- **Phase 14F Single-Model Soak (`v3.1.0`):** `900.1 s`, `10,092 / 0` reqs, `505` malformed rejected, `-0.0 MB/min` RSS slope.
- **Phase 28 Multi-Model Single-GPU Short-Duration Soak (`v5.0.0` @ `741cf5a`, [`phase28_platform_qual.json`](../benchmarks/validation_artifacts/v5.0.0/phase28_platform_qual.json)):**
  - **Concurrent Resident Models:** `mistral-7b-4bit` + `qwen2.5-0.5b` (`7,938.21 MB` allocated, `8,260.72 MB` peak `<= 16,384 MB`), `8/8` (`100%`) concurrent interleaved greedy parity.
  - **Measured Short-Duration Mixed Loopback Soak (`92.05 s`):** `3,852` requests, `0` errors (`0.0%`), **`0.0 MB`** post-warmup VRAM drift (`7,976.22 MB` stable), **`0`** post-drain inflight/active slots/used KV blocks (measured `92.05s` evidence on `127.0.0.1` loopback, **not** a long-duration reliability guarantee).
  - **Latency Percentiles (`LatencyTracker` / `/metrics/prometheus`):** TTFT p50/p95/p99 `23.49 / 82.94 / 84.20 ms`, ITL p50/p95/p99 `4.33 / 4.36 / 4.40 ms`, E2E p50/p95/p99 `71.42 / 96.61 / 97.84 ms`.
  - **Frozen `C=64` Loopback Serving (`bench_phase16_serving.py --repro-runs 3` on `741cf5a`, `phase28_serving_c64`):** `http_nonstream C=64` 3-boot median **`2,986.09 tok/s`** (**`90.5%`** of `3,299.39 tok/s` in-proc, CV `0.11%`); supplementary `http_stream C=64` = `2,907.76 tok/s` (`88.13%`).
- **Post-Warmup Host RSS Slope (Historical `v3.1.0`):** `-0.0 MB/min`
