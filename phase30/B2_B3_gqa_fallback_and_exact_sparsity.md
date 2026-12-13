# Phase 30 Tasks B2 & B3: Runtime GQA Fallback (`G > 16`) and Exact-Only Block Sparsity (29E Scope)

- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Code Commit (`cutile_forge/`):** `8c8e5aced329521286da50d57fb5d0e82454897b` (diff vs Part A `67ebd38`: only the 12-line `_force_ungrouped_gqa()` opt-out guard in `fused_attention_gqa_decode_pos`; **B3 did NOT modify `cutile_forge/kernels/attention_gqa.py`**)
- **Isolated `cutile_forge` Module Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Hardware:** NVIDIA GeForce RTX 5090
- **Machine Summary & Raw Artifacts:**
  - Combined JSON: [`phase30/B2_B3_gqa_fallback_and_exact_sparsity.json`](B2_B3_gqa_fallback_and_exact_sparsity.json)
  - B2 Live Trace & `G=32` Parity: [`phase30/b2_eval/b2_gqa_fallback.json`](b2_eval/b2_gqa_fallback.json)
  - B3 Exact-Sparsity Benchmark: [`phase30/b3_eval/b3_exact_sparsity.json`](b3_eval/b3_exact_sparsity.json)

---

## Part B2: Runtime GQA Fallback Flag & `G > 16` Validation

### 1. Implementation & Dispatch Semantics
- **Code Change (`cutile_forge/kernels/attention_gqa.py`):** Added `_force_ungrouped_gqa()` checking `CUTILE_FORCE_UNGROUPED_GQA` (`"1"`, `"true"`, `"yes"`, `"on"`). In `fused_attention_gqa_decode_pos`, grouped CTA dispatch (`1 < gqa_ratio <= 16`) is guarded by `not _force_ungrouped_gqa()`, falling back to `attention_gqa_decode_pos_kernel` (`grid=(1, B * H_q, 1)`).
- **Capture-Time Evaluation:** `CUTILE_FORCE_UNGROUPED_GQA` is evaluated in Python at kernel dispatch / CUDA Graph capture time; changing the env var requires a fresh runtime or graph recapture to take effect.
- **Documentation (`docs/OPERATIONAL_LIMITS.md`):** Documented `CUTILE_FORCE_UNGROUPED_GQA=1` and automatic `G > 16` ungrouped routing (no real `G > 16` checkpoint exists in the shipped matrix).

### 2. Live Checkpoint Launch Trace (`Qwen/Qwen2.5-0.5B`, `G = 7`, `H_q = 14, H_kv = 2`)
Executed via `benchmarks/production/eval_phase30_b2_gqa_fallback.py` (`B=4`, `16` decode steps = `64` generated tokens across `24` Qwen layers). In CUDA-Graph mode, `_capture_full_step_graph` runs `1` warmup pass + `1` graph capture pass (`24 layers x 2 = 48` Python-visible `ct.launch` calls) before graph replays execute on GPU:

| Mode (`CUTILE_FORCE_UNGROUPED_GQA`) | Prefill Attention Kernel & Grid | Decode Attention Kernel & Grid | Decode Launches | Token Mismatches vs Default |
|---|---|---|---:|---:|
| `0` (unset/default) | `attention_gqa_kernel` `[1, 56, 1]` (`24`) | **`attention_gqa_grouped_decode_pos_kernel`** `[1, 8, 1]` | `48` (`24L x 2`) | — |
| `1` (forced fallback) | `attention_gqa_kernel` `[1, 56, 1]` (`24`) | **`attention_gqa_decode_pos_kernel`** `[1, 56, 1]` | `48` (`24L x 2`) | **`0 / 64`** |

### 3. Synthetic `G = 32` (`H_q = 64, H_kv = 2`) Auto-Fallback Validation (`12 / 12 PASS`)
With `CUTILE_FORCE_UNGROUPED_GQA` unset, all 12 synthetic `G=32` variants (`d_head in {64, 128}` x `{contiguous sw=0, paged sw=64}` x `{fp16, bf16, fp8_e4m3fn}`) auto-dispatch to `attention_gqa_decode_pos_kernel` with `grid=(1, 128, 1)` (`B=2`):

| `dtype_mode` | `d_head` | Layout / SW | Kernel & Grid | Cosine vs FP64 Ref | Max Abs Diff | Status |
|---|---:|---|---|---:|---:|---|
| `fp16` | 64 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999996` | `0.000048` | PASS |
| `fp16` | 64 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999996` | `0.000071` | PASS |
| `fp16` | 128 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999996` | `0.000049` | PASS |
| `fp16` | 128 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999996` | `0.000084` | PASS |
| `bf16` | 64 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999723` | `0.000328` | PASS |
| `bf16` | 64 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999752` | `0.000538` | PASS |
| `bf16` | 128 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999753` | `0.000372` | PASS |
| `bf16` | 128 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999745` | `0.000740` | PASS |
| `fp8_e4m3fn` | 64 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999993` | `0.000048` | PASS |
| `fp8_e4m3fn` | 64 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999994` | `0.000074` | PASS |
| `fp8_e4m3fn` | 128 | contiguous (`sw=0`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999994` | `0.000060` | PASS |
| `fp8_e4m3fn` | 128 | paged (`sw=64`) | `attention_gqa_decode_pos_kernel` `[1, 128, 1]` | `0.99999994` | `0.000088` | PASS |

---

## Part B3: Exact-Only Structured Sparsity (29E Scope)

### 1. Audit Scope & Provenance (`b3_modified_attention_gqa_py = false`)
- **Zero Kernel Modifications in B3:** B3 audited the **already-shipped** exact block-skipping logic in `cutile_forge/kernels/attention_gqa.py` (`git diff 67ebd38..8c8e5ac -- cutile_forge/` shows ONLY the 12-line `_force_ungrouped_gqa()` opt-out guard from B2; zero lines of `attention_gqa_kernel`, `attention_gqa_paged_prefill_kernel`, `attention_gqa_decode_pos_kernel`, `attention_gqa_grouped_decode_pos_kernel`, or `flash_decoding_split_kv_kernel` were altered). Zero approximate or heuristic pruning was introduced.
- **Serving Path Activation (`dynamic_loop=True`):** In both `NativeModelRuntime` and `NativeFP16DecoderRuntime`, `dynamic_loop` defaults to `True` whenever `graph_strategy == "bucketed"` (the default CUDA Graph serving configuration) and is captured directly inside full-step CUDA Graphs.
- **Tensors & Dtype Scope:** Latency benchmarks below use **synthetic shape-matched FP16 tensors** matching Mistral-7B (`H_q=32, H_kv=8, D=128, W=4096`). **BF16 and FP8 throughput deltas were not measured** in B3 (`bf16`/`fp8_e4m3fn` exact decode skipping identity is verified in `tests/test_phase30b3_exact_sparsity.py`, with bitwise `torch.equal` identity at `cur_pos=8191, sw=4096`).

### 2. Identity Verification (`tests/test_phase30b3_exact_sparsity.py`: `18 / 18 PASS`)
- Prefill `attention_gqa_kernel` causal (`256/1024/4096`) and `12/12` `4K/16K/32K` benchmark cells: **`torch.equal` bitwise identity (`max_abs_diff = 0.0`)** against unskipped dense control `_attention_gqa_unskipped_dense_kernel`.
- Decode `fused_attention_gqa_decode_pos` (`dynamic_loop=True` vs `False`) across `(32,8)` & `(8,8)`, `cur_pos in {127, 4095, 8191}`, `W in {0, 4096}`, across `fp16`, `bf16`, and per-(head, token) `fp8_e4m3fn`: **`torch.equal` bitwise identity (`max_abs_diff = 0.0`)**.
- Split-KV `flash_decoding_split_kv(..., sliding_window=4096)` vs unskipped masked `W=4096` control (`_flash_decoding_split_kv_unskipped_sw_kernel` scanning from `tile=0` with identical `W=4096` mask): `cos = 1.0`, `max_abs_diff = 8e-6` at `S=8192` (`<= 1e-3` across `4K` & `8K`).

### 3. Mistral-7B Geometry Benchmark (`H_q = 32, H_kv = 8, D = 128, FP16, W = 4096`, `N = 7`, 95% CI `df = 6`)

> **Verdict Rule:** `CI95_low > 1.0 -> SIGNIFICANT_GAIN`; `CI95_high < 1.0 -> SIGNIFICANT_REGRESSION`; CI crossing `1.0 -> NO_SIGNIFICANT_GAIN`.

#### 3.1 Prefill (`B = 1`, `attention_gqa_kernel` vs unskipped constant-start dense control `_attention_gqa_unskipped_dense_kernel`)

| Mode | `S` | Bitwise Eq / MaxDiff | Dense Mean [95% CI] (Med) ms | Sparse Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---|---:|---|---:|---:|---:|---|
| `causal_only_sw0` | 4,096 | `True` / `0.0` | 1.4636 [1.4623, 1.4648] (1.4633) | 2.7774 [2.7659, 2.7889] (2.7792) | **0.5270x** [0.5250, 0.5289] (0.5272x) | **SIGNIFICANT_REGRESSION** |
| `causal_only_sw0` | 16,384 | `True` / `0.0` | 22.8566 [22.8429, 22.8703] (22.8545) | 42.4270 [42.2715, 42.5826] (42.4065) | **0.5387x** [0.5367, 0.5408] (0.5393x) | **SIGNIFICANT_REGRESSION** |
| `causal_only_sw0` | 32,768 | `True` / `0.0` | 90.7163 [90.5829, 90.8497] (90.6836) | 186.3751 [185.0418, 187.7084] (186.2514) | **0.4868x** [0.4833, 0.4903] (0.4868x) | **SIGNIFICANT_REGRESSION** |
| `causal_plus_sw4096` | 4,096 | `True` / `0.0` | 1.5485 [1.5446, 1.5524] (1.5474) | 2.9100 [2.8933, 2.9267] (2.9140) | **0.5321x** [0.5297, 0.5346] (0.5310x) | **SIGNIFICANT_REGRESSION** |
| `causal_plus_sw4096` | 16,384 | `True` / `0.0` | 25.6450 [25.5394, 25.7505] (25.5971) | 22.2301 [22.1796, 22.2805] (22.1927) | **1.1536x** [1.1478, 1.1595] (1.1531x) | **SIGNIFICANT_GAIN** |
| `causal_plus_sw4096` | 32,768 | `True` / `0.0` | 95.1330 [93.3711, 101.2469] (95.1330) | 43.3416 [43.2998, 43.3834] (43.3505) | **2.2451x** [2.1555, 2.3347] (2.1963x) | **SIGNIFICANT_GAIN** |

**Audit Note on Shipped Kernel (Pre-Existing Behavior, Not B3-Introduced):** The prefill `SIGNIFICANT_REGRESSION` cells describe pre-existing `attention_gqa_kernel` loop-pipelining behavior (`start_tile` plus the inner-loop `if is_causal and sliding_window > 0:` branch inhibits CuTile `latency=3` loop pipelining relative to a fixed-0 loop bound); B3 made zero kernel edits (auditing the already-shipped prefill and `dynamic_loop=True` decode paths), and the shipped prefill path is unchanged, as confirmed by the non-regressing frozen Mistral `prefill_512` gate.

#### 3.2 Decode (`attention_gqa_grouped_decode_pos_kernel`, `dynamic_loop=True` vs `dynamic_loop=False`, `W = 4096`)

| `B` | `S_kv` | Tiles Skipped | Bitwise Eq / MaxDiff | Full-Scan Mean [95% CI] (Med) ms | SW-Skip Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 4,096 | 0% | `True` / `0.0` | 0.1033 [0.1027, 0.1039] (0.1031) | 0.1033 [0.1022, 0.1043] (0.1026) | **1.0000x** [0.9910, 1.0090] (1.0016x) | **NO_SIGNIFICANT_GAIN** |
| 1 | 16,384 | 75.0% | `True` / `0.0` | 0.3704 [0.3693, 0.3716] (0.3699) | 0.1026 [0.1019, 0.1034] (0.1026) | **3.6097x** [3.5790, 3.6405] (3.5996x) | **SIGNIFICANT_GAIN** |
| 1 | 32,768 | 87.5% | `True` / `0.0` | 0.9238 [0.9223, 0.9252] (0.9243) | 0.1029 [0.1018, 0.1040] (0.1028) | **8.9783x** [8.8937, 9.0630] (9.0100x) | **SIGNIFICANT_GAIN** |
| 16 | 4,096 | 0% | `True` / `0.0` | 0.1764 [0.1745, 0.1783] (0.1760) | 0.1771 [0.1758, 0.1784] (0.1772) | **0.9959x** [0.9855, 1.0063] (0.9930x) | **NO_SIGNIFICANT_GAIN** |
| 16 | 16,384 | 75.0% | `True` / `0.0` | 0.6502 [0.6486, 0.6517] (0.6500) | 0.1762 [0.1750, 0.1773] (0.1759) | **3.6907x** [3.6653, 3.7161] (3.6956x) | **SIGNIFICANT_GAIN** |
| 16 | 32,768 | 87.5% | `True` / `0.0` | 1.2813 [1.2799, 1.2827] (1.2814) | 0.1766 [0.1751, 0.1782] (0.1766) | **7.2542x** [7.1860, 7.3223] (7.2430x) | **SIGNIFICANT_GAIN** |

#### 3.3 Split-KV Decode (`flash_decoding_split_kv`, `B = 1`, `W = 4096` vs `W = 0`, Latency-Only Above 4K)
Above `4K`, `W=4096` and `W=0` evaluate different attention spans; equivalence of the `base_tile` skip itself is established against the unskipped masked `W=4096` kernel above (`cos = 1.0`, `max_abs_diff = 8e-6` at `S=8192`).

| `S_kv` | Comparison Type | Full Causal Mean [95% CI] (Med) ms | SW-4096 Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---:|---|---:|---:|---:|---|
| 4,096 | Identical math (`<= 4K`) | 0.0408 [0.0395, 0.0420] (0.0404) | 0.0430 [0.0403, 0.0457] (0.0413) | **0.9514x** [0.8845, 1.0183] (0.9441x) | **NO_SIGNIFICANT_GAIN** |
| 16,384 | Latency-only (SW vs causal) | 0.0767 [0.0759, 0.0774] (0.0769) | 0.0427 [0.0408, 0.0445] (0.0426) | **1.8001x** [1.7238, 1.8764] (1.8128x) | **SIGNIFICANT_GAIN** |
| 32,768 | Latency-only (SW vs causal) | 0.1302 [0.1290, 0.1315] (0.1305) | 0.0421 [0.0403, 0.0440] (0.0415) | **3.0960x** [2.9674, 3.2246] (3.1391x) | **SIGNIFICANT_GAIN** |
