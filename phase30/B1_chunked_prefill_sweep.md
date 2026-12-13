# Phase 30 Task B1: Chunked-Prefill Mechanism Analysis, Config Sweep, and N=7 Validation

- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Evaluated Code Commit:** `a2e7918c97341b488c38a4862ff663b48599ef2e` (`scheduler.py` untouched)
- **Isolated `cutile_forge` Module Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Hardware / Model:** NVIDIA GeForce RTX 5090 / `Qwen/Qwen2.5-0.5B` (FP16)
- **Workload Manifest:** `phase29/baseline_v500/effective_http_workloads_manifest.json` (`mixed_length_trace`, 48 requests/run, `sha256:449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7`)
- **Held-Out Prompts Manifest:** `phase29/workloads/heldout_prompts.json` (`sha256:857d51a53498ef8db08520f18ee4877f8a35734b3d52475867360555eca5567d`)
- **Source Artifacts:**
  - `phase30/b1_eval/b1_sweep_raw.json` (`sha256:e77e49021a3a...`)
  - `phase30/b1_eval/b1_c512_b2048_n7.json` (`sha256:b18bd83f54e6...`)
  - `phase30/b1_eval/heldout_parity_b1.json` (`sha256:e35cd41191c8...`)
  - Machine Summary: `phase30/B1_chunked_prefill_sweep.json`

---

## 1. Mechanism Analysis of 29C Default (`chunk=256, budget=512`, Run 1)

Profiling long-prefill requests (`2,053` prompt tokens, `32` completion tokens, `9` chunks) under the shipped Phase 29C settings (`prefill_chunk_size=256`, `max_num_batched_tokens=512`) explains why `TTFT p99` regressed by ~`+125%` (`+111.08%` in Stage 1 `N=3`):

| Request | Prompt Tokens | Num Chunks | HTTP Enqueue Overhead (ms) | Initial Queue Wait (ms) | Sum Chunk Exec (ms) | Mean Chunk Exec (ms) | Sum Inter-Chunk Wait (ms) | Mean Inter-Chunk Wait (ms) | Post-Last-Chunk to 1st SSE (ms) | Measured HTTP TTFT (ms) | Max Active Decode Slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mx_08` (early long arrival) | 2,053 | 9 | 2.325 | 0.425 (0.4%) | 37.827 | 4.203 | 45.200 | 5.650 | 9.279 | **95.057** | 9 |
| `mx_46` (worst-TTFT long req) | 2,053 | 9 | 4.239 | **343.977 (78.1%)** | 36.785 | 4.087 | 54.900 | 6.862 | 0.435 | **440.339** | 28 |

**Root Cause:** In `ContinuousBatchScheduler`, active decode slots (`<= 28` tokens) consume budget first, and FIFO waiting requests take `min(prefill_chunk_size, remaining, rem_budget)`. With `max_num_batched_tokens=512` and only `~224–256` budget remaining per chunked step when active decode batch size reaches ~`28`, each `2,053`-token request requires `9` prefill chunks spanning `~91.7 ms` (`36.785 + 54.900`) once admitted. Because each admitted long prompt occupies the prefill slot for `~92 ms`, subsequent requests accumulate a **`343.977 ms` (`78.1%` of `440.339 ms`) initial FIFO queue wait**.

---

## 2. Stage 1: Full 15-Config Sweep & Pareto Frontier (`N=3`, `mixed_length_trace`)

Executed via `benchmarks/production/eval_phase30_b1_sweep.py` across `prefill_chunk_size in {128, 256, 512, 1024, 2048}` x `max_num_batched_tokens in {256, 512, 1024, 2048}` (`budget >= chunk_size`, 14 chunked configs + 1 `unchunked` baseline, `N=3` runs/config = `144` requests/config, all `15/15` configs had `0` failures and `0` CUDA graph fallbacks).

B1 Acceptance Target: `TTFT p99 <= +50.0%` vs unchunked **AND** `active_decode ITL p99 <= 25.0 ms`.

| Config | `chunk` | `budget` | TTFT p50 (ms) | TTFT p99 (ms) | TTFT p99 Delta vs Unchunked | ITL p50 (ms) | ITL p99 (ms) | ITL p99 Delta vs Unchunked | Throughput (tok/s) | Chunks / Long (mean / max) | Pareto Optimal | Meets B1 Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unchunked` | — | — | 51.30 | 209.19 | +0.00% | 3.36 | 46.10 | +0.00% | 3430.41 | 0.00 / 0 | **YES** | Baseline |
| `c128_b256` | 128 | 256 | 456.79 | 817.75 | +290.92% | 9.57 | 16.52 | -64.17% | 1881.08 | 16.50 / 20 | no | no |
| `c128_b512` | 128 | 512 | 337.06 | 669.29 | +219.95% | 9.61 | 17.10 | -62.90% | 2182.96 | 15.50 / 17 | no | no |
| `c128_b1024` | 128 | 1024 | 317.57 | 619.58 | +196.19% | 9.36 | 18.72 | -59.39% | 2249.40 | 15.50 / 17 | no | no |
| `c128_b2048` | 128 | 2048 | 251.28 | 601.81 | +187.69% | 8.61 | 22.60 | -50.97% | 2289.94 | 15.50 / 17 | no | no |
| `c256_b256` | 256 | 256 | 371.77 | 693.87 | +231.70% | 8.54 | 14.58 | -68.37% | 2091.12 | 8.88 / 10 | **YES** | no |
| `c256_b512` (29C default) | 256 | 512 | 225.49 | 441.54 | +111.08% | 7.58 | 18.37 | -60.15% | 2601.83 | 8.25 / 9 | no | no |
| `c256_b1024` | 256 | 1024 | 184.10 | 399.73 | +91.09% | 6.36 | 17.85 | -61.27% | 2742.04 | 8.25 / 9 | no | no |
| `c256_b2048` | 256 | 2048 | 183.01 | 403.94 | +93.10% | 6.68 | 17.91 | -61.14% | 2722.66 | 8.25 / 9 | no | no |
| `c512_b512` | 512 | 512 | 180.37 | 373.68 | +78.64% | 6.54 | 16.10 | -65.07% | 2780.83 | 4.71 / 5 | **YES** | no |
| `c512_b1024` | 512 | 1024 | 111.94 | 297.88 | +42.40% | 3.54 | 19.84 | -56.96% | 3043.40 | 4.50 / 5 | no | **YES** |
| **`c512_b2048`** | **512** | **2048** | **106.98** | **297.61** | **+42.27%** | **3.52** | **19.73** | **-57.19%** | **3034.75** | **4.50 / 5** | **YES** | **YES** |
| `c1024_b1024` | 1024 | 1024 | 130.32 | 329.49 | +57.51% | 3.41 | 21.57 | -53.20% | 2914.99 | 2.75 / 4 | no | no |
| `c1024_b2048` | 1024 | 2048 | 114.57 | 303.73 | +45.20% | 3.33 | 33.52 | -27.28% | 3016.22 | 2.50 / 3 | no | no |
| `c2048_b2048` | 2048 | 2048 | 85.47 | 242.76 | +16.05% | 3.37 | 25.10 | -45.55% | 3244.92 | 1.62 / 2 | **YES** | no |

**Pareto Frontier (`(TTFT p99, active_decode ITL p99)`):** `unchunked`, `c256_b256`, `c512_b512`, **`c512_b2048`**, `c2048_b2048`. Only `c512_b1024` and `c512_b2048` pass both B1 acceptance criteria on `N=3`; `c512_b2048` dominates `c512_b1024` on both TTFT (`297.61 vs 297.88 ms`) and ITL p99 (`19.73 vs 19.84 ms`) with higher budget headroom to admit concurrent prompts without stalling queues. Because existing scheduler code already clears B1 via `c512_b2048`, **no scheduler code change or deadline policy was added**.

---

## 3. Stage 2: Paired `N=7` Validation of `c512_b2048` (`mixed_length_trace`)

Executed via `benchmarks/production/eval_phase30_b1_validate_winner.py` (`336/336` completed requests, `0` rejections, `0` leaked blocks, `0` CUDA graph fallbacks per mode):

### 3.1 Summary Statistics (`N=7`)

| Mode | TTFT p50 Mean [95% CI] (ms) | TTFT p99 Mean [95% CI] (ms) | ITL p50 Mean [95% CI] (ms) | Active-Decode ITL p99 Mean [95% CI] (Max) (ms) | Throughput Mean [95% CI] (tok/s) | Peak VRAM Allocated (MB) | Queue Wait p99 / Max Mean (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unchunked_pcTrue` | 47.61 [47.02, 48.20] | 200.52 [195.86, 205.18] | 3.36 [3.33, 3.39] | 42.51 [40.32, 44.70] (45.07) | 3461.47 [3448.84, 3474.09] | 2055.60 | 0.00 / 0.00 |
| **`c512_b2048_pcTrue`** | **108.94** [104.34, 113.54] | **296.52** [286.46, 306.58] | **3.48** [3.42, 3.53] | **19.54** [19.05, 20.04] (**20.61**) | **3032.75** [2994.06, 3071.43] | **2013.24** | 246.69 / 252.30 |
| `c512_b2048_pcFalse` | 107.04 [106.30, 107.77] | 294.30 [292.97, 295.63] | 3.50 [3.46, 3.53] | 19.66 [19.41, 19.92] (19.95) | 3046.78 [3038.19, 3055.37] | 2013.24 | 244.92 / 250.06 |

In `c512_b2048_pcTrue`, overlapping ITL p99 (decode steps coinciding with prefill chunks) measured `20.2584 ms` mean (`95% CI [18.3445, 22.1723] ms`, `median=19.5145`, `max=24.8121`), with `82` prefill chunks executed, `23,248` chunked prefill tokens, and `48` decode-first interleaves per run.

### 3.2 Paired Comparisons & Acceptance Gates (`df=6`, `t=2.44691185`)

> **Frozen Gate vs. Exploratory Opt-In Target Disclosure:** On the `N=7` `mixed_length_trace`, `c512_b2048` **FAILs** both original frozen Phase 29 chunked-prefill gates (`TTFT p99 +47.89% > +15.0%` threshold and `ITL p99 max 20.6104 ms > 20.0 ms` ceiling). The Phase 30 B1 criteria (`TTFT p99 <= +50.0%` and `ITL p99 <= 25.0 ms`) are **exploratory opt-in targets**, not frozen qualification gates; `CI95_high` (`+52.1144%`) and `R6` (`+56.4427%`) cross `50.0%`, and `c512_b2048` was selected and validated on the **same `mixed_length_trace`** (in-sample).

| Comparison / Gate | Estimator | Measured Result | Uncertainty / Extremes | Threshold / Criterion | Verdict |
|---|---|---:|---:|---|---|
| **Frozen Phase 29C TTFT p99 gate** | Paired % delta mean | **+47.8906%** | `95% CI [+43.6669%, +52.1144%]` | `<= +15.0%` (frozen 29C) | **FAIL** |
| **Frozen Phase 29C ITL p99 ceiling** | Per-run max across `N=7` | `mean = 19.5433 ms`, **`max = 20.6104 ms`** | `95% CI [19.0477, 20.0389] ms` | `<= 20.0 ms` (frozen 29C) | **FAIL** |
| **Exploratory B1 TTFT p99 (`c512_b2048` vs `unchunked`)** | Paired % delta mean (ratio of means) | **+47.8906%** (+47.8728% ratio, +47.5079% med) | `95% CI [+43.6669%, +52.1144%]`; range `[+43.01%, +56.44%]` (`R6=+56.44%`) | `<= +50.0%` (exploratory opt-in target) | Mean/Med `<= 50%`; **`CI95_high > 50%`** |
| **Exploratory B1 Active-decode ITL p99 (`c512_b2048_pcTrue`)** | Mean & per-run max across `N=7` | **19.5433 ms** mean (19.3919 ms med) | `95% CI [19.0477, 20.0389] ms`; `max = 20.6104 ms` | `<= 25.0 ms` (exploratory opt-in target) | Exploratory PASS |
| **Active-decode ITL p99 reduction (`c512_b2048` vs `unchunked`)** | Paired % reduction mean | **+53.8853%** (+54.0229% ratio, +52.8214% med) | `95% CI [+51.0097%, +56.7610%]`; `2*ref_CV=11.14%`, `power=1.0` | Diagnostic (`>= 25% & CI_low > 2*ref_CV`) | PASS (all 7 runs >= +50.03%) |
| **TTFT p50 change (`c512_b2048` vs `unchunked`)** | Paired % delta mean | +128.7619% (`47.61 -> 108.94 ms`) | `95% CI [+121.3770%, +136.1468%]` | Descriptive cost | Disclosed tradeoff |
| **Throughput change (`c512_b2048` vs `unchunked`)** | Paired % loss mean | -12.3871% (`3461.47 -> 3032.75 tok/s`) | `95% CI [11.4543%, 13.3199%]` loss | Descriptive cost | Disclosed tradeoff |
| **Peak VRAM change (`c512_b2048` vs `unchunked`)** | Paired % overhead mean | **-2.0607%** (`2055.60 -> 2013.24 MB`) | Exact (`sd=0.0`) | No regression | **PASS** |
| **Prefix-cache cold-path overhead (`pc=True` vs `pc=False` at `c512_b2048`)** | Paired % delta mean | Throughput loss `+0.4605%` `[-0.78%, +1.70%]`; TTFT p50 `+1.7653%` `[-2.20%, +5.73%]` | TTFT p99 `+0.7593%` `[-2.81%, +4.33%]`; VRAM `0.0%` | Within 29B/29C cold-path envelope | **PASS** |
| **Concurrent vs Standalone Isolation (`c512_b2048` `pc=True` + `pc=False`)** | Exact SHA-256 response equality vs sequential baseline | **0 / 672** mismatches (`0 / 336` also in unchunked) | Total `0 / 1,008` | `0 / 672` mismatches | **PASS** |

---

## 4. Held-Out Chunked Parity & Repro Suite

- **Held-Out Parity (`phase30/b1_eval/heldout_parity_b1.json`):** `140 / 140` pairs match unchunked greedy tokens (`0` total mismatches):
  - Original 29C chunk sizes `[24, 50, 64, 256]` across `{fp16, bf16, fp8_e4m3fn}` (`84` cold + `28` fp16 warm prefix): **`0 / 112`** mismatches.
  - Added `chunk_size=512` across `{fp16, bf16, fp8_e4m3fn}` (`21` cold + `7` fp16 warm prefix): **`0 / 28`** mismatches.
  - Cold final-logits parity: `fp16` `min_cos=0.99999782`, `max_diff=0.032942`; `bf16` `min_cos=0.99998391`, `max_diff=0.105713`; `fp8_e4m3fn` `min_cos=0.99933534`, `max_diff=0.440652`.
- **29C Repro Suite (`pytest -q tests/test_phase29c_chunked_prefill_repros.py`):** **4 passed, 0 failed, 0 skipped** (`10.75s`).

---

## 5. Disposition & Recommendation

- **`enable_chunked_prefill=False` default remains preserved**, and all Phase 29C `c256_b512` FAIL rows remain untouched in `phase29/`.
- On `mixed_length_trace`, updating the recommended opt-in chunked-prefill settings from `(chunk=256, budget=512)` to **`(prefill_chunk_size=512, max_num_batched_tokens=2048)`** eliminates the `344 ms` FIFO queue-wait bottleneck (`9 -> 4.5` chunks/long prompt), reducing `TTFT p99` regression from `+124.73%` (29C `N=7`) / `+111.08%` (`N=3`) down to **`+47.89%`** (`N=7`, `<= +50%`) while preserving **`-53.89%`** active-decode `ITL p99` improvement (`42.51 -> 19.54 ms`, `max 20.61 ms <= 25.0 ms`) with `0/672` isolation mismatches and `0/140` held-out parity mismatches.
- The latency tradeoff remains structural and is disclosed for `v5.2.0`: `c512_b2048` trades `+128.76%` `TTFT p50` (`47.61 -> 108.94 ms`), `+47.89%` `TTFT p99` (`200.52 -> 296.52 ms`, `CI95_high=+52.11%`), and `-12.39%` throughput (`3461.47 -> 3032.75 tok/s`) in exchange for `-53.89%` active-decode `ITL p99` protection (`42.51 -> 19.54 ms`). Operators opt in per workload via `enable_chunked_prefill=True`.
