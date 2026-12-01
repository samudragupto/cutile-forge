# Phase 29 `STOP 1` Baseline Addendum (`v5.0.0` `d14ad846`) & Gate Extensions

- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001` (`0` diff lines under `cutile_forge/`)
- **Intact Pre-Registered `STOP 1` Commit:** `5437ff7076fb052aefea525028b552a1e915a4dd` ([`thresholds.json`](thresholds.json) blob `d109753421b6a5760ef14c8f07051b3a8c433a20` untouched)
- **Baseline Harness & Raw Artifact:** [`eval_phase29_v500_baseline.py`](../benchmarks/production/eval_phase29_v500_baseline.py), [`v500_http_baseline_7runs.json`](baseline_v500/v500_http_baseline_7runs.json), [`effective_http_workloads_manifest.json`](baseline_v500/effective_http_workloads_manifest.json)
- **Addendum Gate File:** [`thresholds_addendum.json`](thresholds_addendum.json)

---

## 1. Experimental Protocol (Exact Shipped HTTP Path)

- **Model & Server:** `ModelLifecycleManager(vram_budget_mb=24576.0, target="sm_120", batch_wait_ms=1.5)` loading `Qwen/Qwen2.5-0.5B` (`runtime_kind="native_fp16"`, `kv_dtype="fp16"`, `max_seq_len=4096`, `max_batch_size=32`, `use_cuda_graph=True`, `radix_cache_entries=64`) behind FastAPI/Uvicorn `POST /v1/chat/completions` (`stream=True`, `stream_options={"include_usage": true}`, `temperature=0.0`).
- **Tenant Auth & Connection Policy:** Server-trusted `tenant_api_keys` (`sk-shared -> tenant_shared_bench`, `sk-alpha -> tenant_alpha`, `sk-beta -> tenant_beta`, `sk-gamma -> tenant_gamma`), `Connection: close` (`max_keepalive_connections=0`).
- **Effective HTTP Token Lengths (via `_format_prompt`):** `shared_prefix_workload.json` produces `1061` effective prompt tokens (`1030`-token shared prefix = `64` full 16-token blocks + `31` unique suffix tokens); `mixed_length_trace.json` produces `53..2053` effective prompt tokens (`short`: `53–133`, `medium`: `260–517`, `long`: `1540–2053`).
- **Warmup & Reset:** `1` full warmup pass of both workloads prior to timing to capture all CUDA Graphs; before each of the **`N = 7`** timed runs, `entry.radix_cache.clear()`, `gc.collect()`, `torch.cuda.synchronize()`, and `torch.cuda.reset_peak_memory_stats()`.

---

## 2. Measured `v5.0.0` `7`-Run Summaries & Why Shipped `pc=True` Underperforms `pc=False`

| Mode / Workload (`N = 7`) | Completed / Offered | Hits / Misses (per run) | Throughput tok/s `mean ± SD` (`CV%`) | TTFT p50 ms `mean ± SD` | TTFT p99 ms `mean ± SD` | Active ITL p50 ms | Active ITL p99 ms `mean ± SD` (`CV%`) | Overlap ITL p99 ms | Peak Alloc VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Main Baseline (`pc=True`) — Shared Prefix** | `224/224` (`0` rej) | `0 / 32` | `2826.44 ± 70.57` (`2.50%`) | `157.35 ± 22.14` | `189.62 ± 19.78` | `3.14` | `43.86 ± 24.94` (`56.85%`) | — | `3442.60 ± 104.24` |
| **Control (`pc=False`) — Shared Prefix** | `224/224` (`0` rej) | `0 / 0` | `2846.35 ± 901.73` (`31.68%`)* | `195.39 ± 166.22` | `293.60 ± 346.41` | `3.11` | `227.44 ± 343.57` | — | `3307.88 ± 38.05` |
| **Main Baseline (`pc=True`) — Mixed Trace** | `336/336` (`0` rej) | `0 / 48` | `3471.12 ± 18.96` (`0.55%`) | `53.11 ± 0.91` | `206.75 ± 2.01` | `3.10` | **`42.19 ± 0.50`** (`1.18%`) | **`43.11 ± 0.99`** | `3053.02 ± 0.00` |
| **Control (`pc=False`) — Mixed Trace** | `336/336` (`0` rej) | `0 / 0` | `3625.27 ± 35.00` (`0.97%`) | `44.99 ± 2.38` | `179.30 ± 6.79` | `3.11` | `37.98 ± 2.50` (`6.59%`) | `39.27 ± 1.19` | `2817.17 ± 0.00` |

*\*Note on Shared-Prefix Control (`pc=False`) Run 7:* Runs `R1..R6` achieved `3014.33–3282.32 tok/s` (median **`3194.76 tok/s`**) and `ttft_p50 = 130.40–139.49 ms` (median **`131.23 ms`**); `R7` experienced a `1010.96 ms` ITL stall (`wall = 1.2383s, tps = 810.77 tok/s`), retained un-trimmed in `N = 7`.

**Two Critical Shipped `v5.0.0` Findings:**
1. **Zero Reuse & Cold Cloning Penalty (`RadixPrefixCache`):** Because `scheduler.py:354` inserts only whole-prompt aligned entries (`1061 // 16 * 16 = 1056`) rather than per-block prefix chains, `sp_01..sp_31` diverge from `sp_00` at token `1030` and achieve **`0/32` cache hits** (`0` saved tokens). Worse, cloning full dense KV tensors on `0/48` zero-hit `mixed_length_trace` imposes a paired overhead of **`-4.24%` throughput** (`95% CI [-5.43%, -3.05%]`), **`+18.37%` TTFT p50**, **`+11.47%` ITL p99**, and **`+8.37%` (`+235.85 MB`) peak VRAM**.
2. **Active-Decode Starvation Under Overlapping Long Prefills:** In `mixed_length_trace`, all `8` long prompts (`1540–2053` tokens, `12.35–17.01 ms` GPU prefill) execute while **`8` to `32` decoding requests** are actively in flight, driving `active_decode_itl_p99_ms` to **`42.19 ms`** (`> 2×` the `20.0 ms` ceiling) with very low run-to-run variation (`SD = 0.50 ms`, `CV = 1.18%`).

---

## 3. Raw Per-Run Baseline Tables (`N = 7`)

### 3A. Main Baseline (`enable_prefix_cache=True`) — Shared Prefix (`32` reqs/run)

| Run | Completed / Offered | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | ITL max (ms) | QWait max (ms) | Hits / Misses | Peak Alloc / Resv (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 32/32 (`0` rej) | 0.3579 | 2805.01 | 191.30 | 220.36 | 3.14 | 8.21 | 166.79 | 54.57 | 0/32 | 3598.6 / 4078.0 |
| R2 | 32/32 (`0` rej) | 0.3668 | 2737.39 | 183.01 | 212.12 | 3.18 | 21.23 | 159.49 | 160.79 | 0/32 | 3565.0 / 4050.0 |
| R3 | 32/32 (`0` rej) | 0.3673 | 2733.21 | 142.92 | 195.18 | 3.15 | 77.50 | 119.39 | 116.97 | 0/32 | 3369.2 / 3962.0 |
| R4 | 32/32 (`0` rej) | 0.3509 | 2861.06 | 154.56 | 174.40 | 3.13 | 37.95 | 132.71 | 131.52 | 0/32 | 3438.2 / 4020.0 |
| R5 | 32/32 (`0` rej) | 0.3494 | 2873.25 | 143.89 | 175.02 | 3.15 | 54.70 | 119.66 | 120.44 | 0/32 | 3369.2 / 3962.0 |
| R6 | 32/32 (`0` rej) | 0.3515 | 2856.51 | 155.39 | 175.15 | 3.15 | 38.41 | 132.49 | 132.26 | 0/32 | 3438.2 / 4020.0 |
| R7 | 32/32 (`0` rej) | 0.3440 | 2918.64 | 130.33 | 175.11 | 3.09 | 69.04 | 106.81 | 105.35 | 0/32 | 3319.8 / 3904.0 |
| **Summary** | **224/224** | **0.3554** | **2826.44 ± 70.57** | **157.35 ± 22.14** | **189.62 ± 19.78** | **3.14** | **43.86 ± 24.94** | **133.91** | **117.41** | **0/224** | **3442.6 / 3999.4** |

### 3B. Control (`enable_prefix_cache=False`) — Shared Prefix (`32` reqs/run)

| Run | Completed / Offered | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | ITL max (ms) | QWait max (ms) | Peak Alloc / Resv (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 32/32 (`0` rej) | 0.3331 | 3014.33 | 131.07 | 164.94 | 3.11 | 59.70 | 105.49 | 106.04 | 3307.4 / 3412.0 |
| R2 | 32/32 (`0` rej) | 0.3181 | 3156.28 | 139.49 | 168.74 | 3.13 | 107.03 | 107.20 | 61.77 | 3335.2 / 3444.0 |
| R3 | 32/32 (`0` rej) | 0.3091 | 3248.16 | 130.72 | 160.02 | 3.10 | 106.75 | 106.85 | 53.97 | 3335.2 / 3648.0 |
| R4 | 32/32 (`0` rej) | 0.3143 | 3194.76 | 132.57 | 162.35 | 3.11 | 103.35 | 103.69 | 59.18 | 3307.4 / 3646.0 |
| R5 | 32/32 (`0` rej) | 0.3059 | 3282.32 | 130.40 | 159.54 | 3.03 | 106.58 | 106.87 | 52.38 | 3335.2 / 3648.0 |
| R6 | 32/32 (`0` rej) | 0.3120 | 3217.80 | 131.23 | 160.46 | 3.13 | 103.07 | 103.35 | 58.43 | 3307.4 / 3646.0 |
| R7 | 32/32 (`0` rej) | 1.2383 | 810.77 | 572.27 | 1079.16 | 3.16 | 1005.61 | 1010.96 | 69.96 | 3227.5 / 3608.0 |
| **Summary** | **224/224** | **0.4473** | **2846.35** (med **3194.76**) | **195.39** (med **131.23**) | **293.60** (med **162.35**) | **3.11** | **227.44** | **234.92** | **65.96** | **3307.9 / 3578.9** |

### 3C. Main Baseline (`enable_prefix_cache=True`) — Mixed Length Trace (`48` reqs/run)

| Run | Completed / Offered | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | Overlap ITL p99 (ms) | QWait max (ms) | Peak Alloc / Resv (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 48/48 (`0` rej) | 0.7404 | 3457.58 | 52.24 | 207.75 | 3.10 | 42.52 | 42.93 | 185.42 | 3053.0 / 3206.0 |
| R2 | 48/48 (`0` rej) | 0.7372 | 3472.36 | 52.35 | 204.61 | 3.10 | 41.55 | 42.20 | 182.51 | 3053.0 / 3206.0 |
| R3 | 48/48 (`0` rej) | 0.7323 | 3495.83 | 52.93 | 205.91 | 3.10 | 41.48 | 42.26 | 182.37 | 3053.0 / 3206.0 |
| R4 | 48/48 (`0` rej) | 0.7394 | 3462.08 | 53.08 | 207.38 | 3.10 | 42.15 | 42.82 | 185.45 | 3053.0 / 3206.0 |
| R5 | 48/48 (`0` rej) | 0.7324 | 3495.33 | 53.16 | 206.55 | 3.08 | 42.76 | 43.38 | 182.90 | 3053.0 / 3206.0 |
| R6 | 48/48 (`0` rej) | 0.7378 | 3469.87 | 53.00 | 204.68 | 3.11 | 42.33 | 45.14 | 182.43 | 3053.0 / 3206.0 |
| R7 | 48/48 (`0` rej) | 0.7431 | 3444.80 | 55.00 | 210.39 | 3.10 | 42.52 | 43.01 | 186.57 | 3053.0 / 3206.0 |
| **Summary** | **336/336** | **0.7375** | **3471.12 ± 18.96** | **53.11 ± 0.91** | **206.75 ± 2.01** | **3.10** | **42.19 ± 0.50** | **43.11 ± 0.99** | **183.95** | **3053.0 / 3206.0** |

### 3D. Control (`enable_prefix_cache=False`) — Mixed Length Trace (`48` reqs/run)

| Run | Completed / Offered | Wall (s) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | Overlap ITL p99 (ms) | QWait max (ms) | Peak Alloc / Resv (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 48/48 (`0` rej) | 0.7135 | 3587.76 | 48.03 | 188.57 | 3.14 | 38.91 | 39.38 | 163.48 | 2817.2 / 2918.0 |
| R2 | 48/48 (`0` rej) | 0.6978 | 3668.61 | 43.50 | 169.80 | 3.05 | 37.29 | 37.85 | 152.81 | 2817.2 / 2918.0 |
| R3 | 48/48 (`0` rej) | 0.7113 | 3599.23 | 47.97 | 177.59 | 3.11 | 32.87 | 38.57 | 166.96 | 2817.2 / 2918.0 |
| R4 | 48/48 (`0` rej) | 0.7032 | 3640.38 | 42.61 | 180.62 | 3.09 | 40.83 | 41.50 | 155.61 | 2817.2 / 2918.0 |
| R5 | 48/48 (`0` rej) | 0.7145 | 3582.69 | 45.94 | 187.22 | 3.14 | 39.32 | 39.98 | 162.39 | 2817.2 / 2918.0 |
| R6 | 48/48 (`0` rej) | 0.7035 | 3638.97 | 44.50 | 177.52 | 3.12 | 38.16 | 38.68 | 158.92 | 2817.2 / 2918.0 |
| R7 | 48/48 (`0` rej) | 0.6996 | 3659.29 | 42.38 | 173.79 | 3.11 | 38.51 | 38.92 | 156.54 | 2817.2 / 2918.0 |
| **Summary** | **336/336** | **0.7062** | **3625.27 ± 35.00** | **44.99 ± 2.38** | **179.30 ± 6.79** | **3.11** | **37.98 ± 2.50** | **39.27 ± 1.19** | **159.53** | **2817.2 / 2918.0** |

### 3E. Queue Wait by Prompt-Length Group & Long-Prefill Decode Overlap (`Mixed Trace`, `Main Baseline pc=True`)

- **Queue Wait by Group (7-run means):**
  - `short` (`24` reqs/run): p50 = **`125.79 ms`**, p99 = **`181.98 ms`**, max = **`183.95 ms`**
  - `medium` (`16` reqs/run): p50 = **`30.09 ms`**, p99 = **`40.20 ms`**, max = **`40.77 ms`**
  - `long` (`8` reqs/run): p50 = **`27.63 ms`**, p99 = **`169.04 ms`**, max = **`169.29 ms`**
- **Long-Prefill / Active-Decode Overlap Evidence (`R1` GPU Prefill Windows):**
  - `mx_08` (`2053` tok): prefill `[79.74, 96.74] ms` (`17.00 ms`), **`8`** active decode slots
  - `mx_10` (`1541` tok): prefill `[105.71, 118.06] ms` (`12.35 ms`), **`9`** active decode slots
  - `mx_19` (`1796` tok): prefill `[178.72, 194.54] ms` (`15.82 ms`), **`19`** active decode slots
  - `mx_22` (`2053` tok): prefill `[210.56, 226.58] ms` (`16.02 ms`), **`22`** active decode slots
  - `mx_31` (`1541` tok): prefill `[290.38, 302.78] ms` (`12.39 ms`), **`30`** active decode slots
  - `mx_33` (`2053` tok): prefill `[396.88, 413.89] ms` (`17.01 ms`), **`31`** GPU active slots (`32` HTTP overlapping decoders)
  - `mx_45` (`1796` tok): prefill `[536.20, 549.84] ms` (`13.64 ms`), **`29`** active decode slots
  - `mx_46` (`2053` tok): prefill `[549.92, 564.52] ms` (`14.61 ms`), **`29`** active decode slots

---

- **Pre-Conditions 1 & 2 Commit:** `226b114335bbb53f8e59f42aba443df710705cd7` ([`PHASE25E_PREFIX_CACHE_CORRECTION.md`](../benchmarks/validation_artifacts/v4.1.0/PHASE25E_PREFIX_CACHE_CORRECTION.md), [`heldout_grep_audit.md`](heldout_grep_audit.md))
- **Disclosed & Approved HTTP Workload Deviation:**
  - Pre-registered raw workload [`shared_prefix_workload.json`](workloads/shared_prefix_workload.json) (`sha256:96262991ed7e45f6c78ad7680673b6595ce9e9598f5d3cd1aea2c09cf5a51168`) specifies a `1024`-token shared prefix (`64 × 16`).
  - Through shipped HTTP `_format_prompt` (`user: <content>\nassistant:`), [`effective_http_workloads_manifest.json`](baseline_v500/effective_http_workloads_manifest.json) (`sha256:449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7`) yields **`1061` effective tokens** with a **`1030`-token common prefix** (diverging at token index `1030`). Both files remain untouched on disk, and the effective HTTP manifest is approved as the workload of record for HTTP gates.
  - Because KV block size is **`16` tokens**, the expected reusable prefix is `floor(1030 / 16) =` **`64` full blocks (`1024` tokens)**; **all 29B hit assertions MUST check for `64` physical shared blocks (`1024` tokens)** per warm hit, NOT `1030` tokens (trailing tokens `[1024..1029]` share block `64` with diverging suffix tokens `[1030..1039]`).

## 4. Acceptance Thresholds Addendum (`thresholds_addendum.json`)

All original `5437ff7` gates remain unchanged. The addendum (`v1.1`) specifies:
1. **Binding Estimators & Definitions (`N = 7` paired Student-$t$, `df = 6`):**
   - **Binding `active_decode_itl_p99` estimator:** **Pooled per-token 99th percentile** (`np.percentile(..., 99)`) across all active-decode inter-token intervals (`token_idx >= 2`, after TTFT) pooled across all completed requests in run $k$ (matches `eval_phase29_v500_baseline.py` line 368; not p99 of per-request p99s).
   - **Unambiguous `"CV%"` definition:** The **between-run coefficient of variation (`100.0 * sample_sd / sample_mean`, `ddof = 1` over the `N = 7` run-level scalars)** of the **paired control or baseline series** (`v5.0.0 pc=True` mixed-trace ITL p99 `baseline_CV% = 1.1761%` -> `2 × CV% = 2.3522%`; or `29B unchunked pc=True` `control_CV%` when gating 29C vs 29B).
   - **Relative Active-Decode ITL p99 Improvement (`mixed_length_trace`):**
     - `>= 35.0%` vs shipped `v5.0.0 pc=True` (`CI95_low > 5.0%`). *Independent basis:* reduces >40 ms prefill stalls into the ~25–27 ms human-perceptible smooth interactive streaming regime prior to the `<= 20.0 ms` ceiling, while separating signal from baseline jitter by **`~29.8×` `baseline_CV%` (`1.1761%`)**.
     - `>= 25.0%` vs 29B unchunked (`CI95_low > max(0.0%, 2 × control_CV%)`) plus `<= 20.0 ms`. *Independent basis:* isolates the **29C** chunked-prefill scheduler (`chunk_size = 256` bounding GPU prefill slice `6x–8x` below 1540–2053-token prefills -> `>= 1.33×` end-to-end ITL p99 gain over unchunked 29B).
2. **Dual-Baseline Shared-Prefix Requirement & Power/MDE Rule (`shared_prefix_workload`, `N = 7`):**
   - `>= 25.0%` TTFT p50 reduction and `>= 15.0%` throughput gain (`95% CI` excludes zero) must hold against **both** shipped `v5.0.0 pc=True` AND `v5.0.0 pc=False` (mean and median).
   - Because `v5.0.0` shared-prefix `pc=False` control has `CV = 31.68%` (`SD = 901.73 tok/s`, driven by `R7 = 810.77 tok/s`), statistical power at `N = 7` (`df = 6`) is low; reports MUST publish **80%-power minimum detectable effect $\text{MDE}_{80\%} = (t_{0.975,6} + t_{0.80,6}) \cdot \text{SD}(d)/\sqrt{7} \approx 1.267 \cdot \text{SD}(d)$** and achieved post-hoc power (alongside `R1..R6` sensitivity), and must NEVER report a non-significant interval vs `pc=False` as "no effect."
3. **Cold-Path Overhead Limits (`mixed_length_trace`, `0/48` hits, evaluated at 29B and 29C):** Relative to matching `enable_prefix_cache=False`, `enable_prefix_cache=True` must stay within **`<= 3.0%`** throughput loss (`v5.0.0` was `-4.24%`), **`<= 5.0%`** TTFT p50 overhead (`v5.0.0` was `+18.37%`), and **`<= 5.0%`** peak allocated VRAM increase (`v5.0.0` was `+8.37%`).
4. **Minimum Successful-Request Rate:** **`1.0` (`100.0%`)** across all 7 runs (`32/32` per shared-prefix run, `48/48` per mixed-trace run, `0` rejections/timeouts).
5. **Dedicated Fully-Cached Prompt Gate (29B):** `0` token mismatches, `0` shared-page mutations, `0` double cache advances when `len(prompt_ids)` is an exact block multiple and all blocks hit.
6. **Scope & Unchanged Suites:** Next execution is **29B ONLY** (stopping for prefix-cache review before 29C). **29D** and **29E** stay design-only (**29E** exact sparse = **`DEFERRED`**); multi-GPU = `DEFERRED / BLOCKED: hardware`; container runtime = `UNVALIDATED / BLOCKED`. Strict 8-model regression and `15/15` inherited `v4.0.0` frozen gates remain unchanged.
