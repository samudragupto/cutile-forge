# Phase 30 Task A3: 32L 32K FP8 vs FP16 Attention Margin Distribution (`N=21`)

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Evaluated Commit:** `88843052d4bf9c7f2250016708180d08b5b647c3` (A2 HEAD)
- **Hardware:** NVIDIA GeForce RTX 5090 (`sm_120`, single-GPU)
- **Verified Import Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Gate Verdict (`<= 3.86 ms`):** **PASS** (`0/21` runs exceed `3.86 ms`; max `3.8321 ms`, `CI95_high = 3.8274 ms`).

---

## 1. Workload Specification

Identical to the frozen 15/15 `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` configuration (`benchmarks/production/eval_phase25_qual.py`, `eval_phase29d_frozen_15.py`):
- **Cache:** `NativePagedKVCache(num_layers=32, num_kv_heads=8, head_dim=128, block_size=16, max_seq_len=32768, kv_dtype=..., device="cuda")`, `seq_lens=[32768]*32`
- **Kernel:** `flash_decoding_split_kv(..., num_splits=32, causal=False)` across all `32` layers per step (`q` shape `(1, 32, 1, 128)`)
- **Sampling protocol:** `3` independent fresh subprocess sessions per KV dtype (simulating server restarts) × (`3` warmup steps + `7` CUDA-event-timed steps) = **`N=21` runs per format** ([`eval_phase30_a3_fp8_margin.py`](../benchmarks/production/eval_phase30_a3_fp8_margin.py)).

---

## 2. Side-by-Side `N=21` Latency Distributions (`fp8_e4m3fn` vs `fp16`)

| Metric | `fp8_e4m3fn` (`N=21`) | `fp16` (`N=21`) | Delta (`FP8 - FP16`) |
|---|---:|---:|---:|
| Median (`ms`) | **`3.8242`** | `3.8496` | **`-0.0254` (`-0.66%`)** |
| Mean (`ms`) | **`3.8252`** | `3.8503` | **`-0.0251` (`-0.65%`)** |
| SD (`ddof=1`, `ms`) | `0.0049` | `0.0084` | `-0.0035` |
| `[Min, Max]` (`ms`) | `[3.8157, 3.8321]` | `[3.8336, 3.8678]` | — |
| 95% CI (`df=20`, `t=2.085963`) | `[3.8229, 3.8274]` | `[3.8464, 3.8541]` | — |
| `p95` / `p99` (`ms`) | `3.8320` / `3.8321` | `3.8620` / `3.8666` | — |
| Skewness (`g1` / sample `G1`) | `-0.43338` / `-0.467455` (slight left skew) | `0.104316` / `0.112518` (near-symmetric) | — |
| Bytes/token/layer | `2,056.0` | `4,096.0` | `-49.8%` KV bytes |
| Runs `> 3.86 ms` | **`0/21`** | `3/21` (`3.8611, 3.8678, 3.8620`) | — |

### Per-Session Raw Measurements (`ms`)
- **`fp8_e4m3fn`:**
  - Session 1: `[3.8321, 3.8287, 3.8241, 3.818, 3.8242, 3.8287, 3.8161]`
  - Session 2: `[3.832, 3.8305, 3.8305, 3.8243, 3.8287, 3.8297, 3.8278]`
  - Session 3: `[3.8242, 3.8233, 3.8238, 3.8235, 3.8238, 3.8194, 3.8157]`
- **`fp16`:**
  - Session 1: `[3.8516, 3.8467, 3.8483, 3.8491, 3.8493, 3.8502, 3.8611]`
  - Session 2: `[3.8496, 3.86, 3.8557, 3.8519, 3.8678, 3.8391, 3.8418]`
  - Session 3: `[3.8432, 3.8538, 3.8452, 3.8336, 3.862, 3.8396, 3.856]`

---

## 3. Gate Evaluation & Pre-Registered Margin Assessment

- **Frozen `3.86 ms` gate verdict:** **PASS**
  - `0/21` FP8 runs exceed `3.86 ms` (worst run `3.8321 ms` stays `0.0279 ms` below `3.86 ms`; median headroom `0.0358 ms`; `CI95_high = 3.8274 ms` is `6.6 SD` below `3.86 ms`).
  - Both FP8 and FP16 cluster around `3.82–3.85 ms` (`-0.65%` FP8 mean overhead, i.e., FP8 is marginally faster) because at `batch=1` with `32 layers × 32 splits = 1,024` split-K invocations per step, execution time is dominated by fixed launch/reduction latency rather than DRAM traffic.
  - Across three fresh CUDA process restarts, `std_ms = 0.0049 ms` (`CV = 0.13%`), confirming the `~0.9%` median margin below `3.86 ms` is consistent rather than statistical noise, though absolute headroom (`~0.03 ms`) remains narrow against external GPU clock or thermal shifts.
- **Pre-registered revision proposal (not applied):**
  - Pre-registered before evaluation: if any run exceeded `3.86 ms`, revise to `ceil((p99_empirical * 1.10) * 100) / 100`. Under the measured distribution (`p99 = 3.8321 ms`), that rule yields `4.22 ms`; because `0/21` runs failed `3.86 ms`, the frozen `3.86 ms` gate stands unchanged (`applied = false`).

---

## 4. Cleanliness & Immutability

- `black --check` and `ruff check` on `benchmarks/production/eval_phase30_a3_fp8_margin.py`: **clean (exit 0)**.
- `git diff d44ad0b -- phase29/ benchmarks/validation_artifacts/`: **`0` bytes**.
