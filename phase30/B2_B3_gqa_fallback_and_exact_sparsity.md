# Phase 30 Tasks B2 & B3: Runtime GQA Fallback (`G > 16`) and Exact-Only Block Sparsity (29E Scope)

- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **Isolated `cutile_forge` Module Path:** `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`
- **Hardware:** NVIDIA GeForce RTX 5090
- **Machine Summary & Raw Artifacts:**
  - Combined JSON: [`phase30/B2_B3_gqa_fallback_and_exact_sparsity.json`](B2_B3_gqa_fallback_and_exact_sparsity.json)
  - B2 Live Trace & `G=32` Parity: [`phase30/b2_eval/b2_gqa_fallback.json`](b2_eval/b2_gqa_fallback.json) (`sha256:c6834251021f6804...`)
  - B3 Exact-Sparsity Benchmark: [`phase30/b3_eval/b3_exact_sparsity.json`](b3_eval/b3_exact_sparsity.json) (`sha256:bff0136a8ad3f686...`)

---

## Part B2: Runtime GQA Fallback Flag & `G > 16` Validation

### 1. Implementation & Operational Documentation
- **Code Change (`cutile_forge/kernels/attention_gqa.py`):** Added `_force_ungrouped_gqa()` checking `CUTILE_FORCE_UNGROUPED_GQA` (`"1"`, `"true"`, `"yes"`, `"on"`). In `fused_attention_gqa_decode_pos`, grouped CTA dispatch (`1 < gqa_ratio <= 16`) is guarded by `not _force_ungrouped_gqa()`, falling back to the per-query-head kernel `attention_gqa_decode_pos_kernel` (`grid=(1, B * H_q, 1)`). Default behavior when unset is unchanged.
- **Documentation (`docs/OPERATIONAL_LIMITS.md`):** Updated Section 8 and added Section 10 documenting `CUTILE_FORCE_UNGROUPED_GQA=1` and automatic `G > 16` ungrouped routing (noting no real `G > 16` checkpoint exists in the shipped matrix).

### 2. Live Checkpoint Launch Trace (`Qwen/Qwen2.5-0.5B`, `G = 7`, `H_q = 14, H_kv = 2`)
Executed eager/CUDA-Graph-captured `B=4` (`16` decode steps = `64` generated tokens, `24` layers) via `benchmarks/production/eval_phase30_b2_gqa_fallback.py`:

| Mode (`CUTILE_FORCE_UNGROUPED_GQA`) | Prefill Attention Kernel & Grid | Decode Attention Kernel & Grid | Decode Launches | Token Mismatches vs Default |
|---|---|---|---:|---:|
| `0` (unset/default) | `attention_gqa_kernel` `[1, 56, 1]` (`24`) | **`attention_gqa_grouped_decode_pos_kernel`** `[1, 8, 1]` | `48` | — |
| `1` (forced fallback) | `attention_gqa_kernel` `[1, 56, 1]` (`24`) | **`attention_gqa_decode_pos_kernel`** `[1, 56, 1]` | `48` | **`0 / 64`** |

### 3. Unit Suite & Synthetic `G = 32` (`H_q = 64, H_kv = 2`) Validation
- **Default suite (`pytest -q tests/test_phase29d_gqa_parity.py tests/test_phase30b2_gqa_fallback.py tests/test_phase30b3_exact_sparsity.py`):** **65 passed in 6.05s** (`35` in `test_phase29d_gqa_parity.py`, `16` in `test_phase30b2_gqa_fallback.py`, `14` in `test_phase30b3_exact_sparsity.py`).
- **Forced fallback parity (`CUTILE_FORCE_UNGROUPED_GQA=1 pytest -q tests/test_phase29d_gqa_parity.py -k "not dispatch_assertion"`):** **31 passed, 4 deselected in 1.84s**.
- **Synthetic `G = 32` (`H_q = 64, H_kv = 2`, flag unset):** Automatically routed all `12` test variants (`d_head in {64, 128}` x `{contiguous, paged sw=64}` x `{fp16, bf16, fp8_e4m3fn}`) to `attention_gqa_decode_pos_kernel` with `grid=(1, 128, 1)` (`B=2`). On the `4` recorded benchmark traces (`d_head in {64, 128}`, contiguous/paged FP16), `cosine = 0.99999996`, `max_abs_diff <= 8.2e-5` vs head-expanded FP64 reference (**4/4 PASS**).

---

## Part B3: Exact-Only Structured Sparsity (29E Scope)

### 1. Kernel Skipping Audit (Exact Only; Zero Approximations Added)
No approximate pruning (e.g., top-k attention) was introduced. Existing CuTile attention kernels in `cutile_forge/kernels/attention_gqa.py` implement exact zero-contribution block skipping via loop bounds:
- `attention_gqa_kernel`: causal upper bound `max_k = (q_tile_idx + 1) * bq + kv_offset -> num_kv_tiles`, sliding-window lower bound `min_k = max(0, q_tile_idx * bq + kv_offset - sliding_window + 1) -> start_tile = min_k // bk`.
- `attention_gqa_paged_prefill_kernel`: same exact causal + sliding-window `[start_tile, num_kv_tiles)` bounds on paged blocks.
- `attention_gqa_grouped_decode_pos_kernel` & `attention_gqa_decode_pos_kernel`: `dynamic_loop=1` restricts KV iteration to `[start_tile, loop_tiles)` where `start_tile = (cur_pos - sliding_window + 1) // bk` when `sliding_window > 0` and `loop_tiles = min(max_kv_tiles, cdiv(s_kv, bk))`.
- `flash_decoding_split_kv_kernel`: `base_tile = min_k_host // bk` partitions only the active window `[base_tile, total_kv_tiles)` across `eff_splits`.

### 2. Identity Verification (`tests/test_phase30b3_exact_sparsity.py` & `eval_phase30_b3_exact_sparsity.py`)
- **Pytest (`14 passed`):** Bitwise identity (`torch.equal`) holds for `attention_gqa_kernel` causal skipping (`S in {256, 1024, 4096}` vs unskipped dense control) and for `fused_attention_gqa_decode_pos` `dynamic_loop=True` vs `dynamic_loop=False` across `(32,8)` & `(8,8)` at `cur_pos in {127, 4095, 8191}` (`W in {0, 4096}`); sliding-window prefill (`S in {512, 4096, 8192}`, `W in {256, 4096}`), paged prefill (`W=256`), and split-KV (`S=8192, W=4096`) match within `cos >= 0.999999`, `max_diff <= 1e-3` (and in fact **bitwise `max_diff = 0.0`** on every `4K / 16K / 32K` benchmark cell in Section 3).

### 3. Mistral-7B Geometry Benchmark (`H_q = 32, H_kv = 8, D = 128, FP16, W = 4096`, `N = 7`, 95% CI `df = 6`)

#### 3.1 Prefill (`B = 1`, `attention_gqa_kernel` vs unskipped constant-start dense control `_attention_gqa_unskipped_dense_kernel`)

| Mode | `S` | Bitwise Eq / MaxDiff | Dense Mean [95% CI] (Med) ms | Sparse Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---|---:|---|---:|---:|---:|---|
| `causal_only_sw0` | 4,096 | `True` / `0.0` | 1.5370 [1.5065, 1.5675] (1.5515) | 2.7955 [2.7609, 2.8300] (2.7928) | **0.5499x** [0.5360, 0.5638] (0.5543x) | **NO_SIGNIFICANT_GAIN** |
| `causal_only_sw0` | 16,384 | `True` / `0.0` | 22.7971 [22.7158, 22.8783] (22.8249) | 42.4242 [42.1635, 42.6849] (42.2899) | **0.5374x** [0.5323, 0.5425] (0.5405x) | **NO_SIGNIFICANT_GAIN** |
| `causal_only_sw0` | 32,768 | `True` / `0.0` | 90.7994 [90.5852, 91.0136] (90.7544) | 174.5344 [168.2861, 180.7828] (170.9353) | **0.5209x** [0.5034, 0.5384] (0.5307x) | **NO_SIGNIFICANT_GAIN** |
| `causal_plus_sw4096` | 4,096 | `True` / `0.0` | 1.5791 [1.5783, 1.5799] (1.5792) | 2.8961 [2.8740, 2.9182] (2.8913) | **0.5453x** [0.5412, 0.5494] (0.5462x) | **NO_SIGNIFICANT_GAIN** |
| `causal_plus_sw4096` | 16,384 | `True` / `0.0` | 24.2395 [23.2912, 25.1879] (23.7168) | 22.1313 [22.0190, 22.2436] (22.1308) | **1.0951x** [1.0561, 1.1342] (1.0744x) | **SIGNIFICANT_GAIN** |
| `causal_plus_sw4096` | 32,768 | `True` / `0.0` | 97.4604 [93.4494, 101.4715] (95.6954) | 43.3178 [43.2679, 43.3676] (43.3390) | **2.2498x** [2.1585, 2.3412] (2.2097x) | **SIGNIFICANT_GAIN** |

**Honest Pre-Registered Observation:** On `causal_only_sw0` (and `4K` `W=4096`), `attention_gqa_kernel` is **slower (`0.52x–0.55x`)** than the unskipped dense control because variable `start_tile` plus the inner-loop `if is_causal and sliding_window > 0:` branch in `attention_gqa_kernel` inhibits CuTile `latency=3` loop pipelining relative to a fixed-0 loop bound. Once `S` exceeds `W=4096`, skipping out-of-window blocks overcomes that overhead (**`1.10x`** at `16K` and **`2.25x`** at `32K` vs dense control; `1.92x` at `16K` and `4.03x` at `32K` relative to `causal_only_sw0` of the same kernel).

#### 3.2 Decode (`attention_gqa_grouped_decode_pos_kernel`, `dynamic_loop=True` vs `dynamic_loop=False`, `W = 4096`)

| `B` | `S_kv` | Tiles Skipped | Bitwise Eq / MaxDiff | Full-Scan Mean [95% CI] (Med) ms | SW-Skip Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 4,096 | 0% | `True` / `0.0` | 0.1037 [0.1032, 0.1042] (0.1037) | 0.1026 [0.1013, 0.1040] (0.1017) | **1.0106x** [0.9931, 1.0282] (1.0192x) | **NO_SIGNIFICANT_GAIN** |
| 1 | 16,384 | 75.0% | `True` / `0.0` | 0.3692 [0.3688, 0.3697] (0.3689) | 0.1019 [0.1008, 0.1030] (0.1015) | **3.6225x** [3.5862, 3.6587] (3.6354x) | **SIGNIFICANT_GAIN** |
| 1 | 32,768 | 87.5% | `True` / `0.0` | 0.9148 [0.9134, 0.9163] (0.9152) | 0.1020 [0.1014, 0.1027] (0.1018) | **8.9664x** [8.9088, 9.0240] (8.9789x) | **SIGNIFICANT_GAIN** |
| 16 | 4,096 | 0% | `True` / `0.0` | 0.1757 [0.1749, 0.1766] (0.1759) | 0.1769 [0.1752, 0.1785] (0.1765) | **0.9937x** [0.9841, 1.0033] (0.9906x) | **NO_SIGNIFICANT_GAIN** |
| 16 | 16,384 | 75.0% | `True` / `0.0` | 0.6527 [0.6513, 0.6542] (0.6520) | 0.1766 [0.1752, 0.1779] (0.1762) | **3.6964x** [3.6710, 3.7218] (3.6949x) | **SIGNIFICANT_GAIN** |
| 16 | 32,768 | 87.5% | `True` / `0.0` | 1.2881 [1.2850, 1.2912] (1.2868) | 0.1759 [0.1750, 0.1767] (0.1760) | **7.3246x** [7.2903, 7.3590] (7.3176x) | **SIGNIFICANT_GAIN** |

#### 3.3 Split-KV Decode (`flash_decoding_split_kv`, `B = 1`, `W = 4096` vs `W = 0`)

| `S_kv` | Semantics | Full Causal Mean [95% CI] (Med) ms | SW-4096 Mean [95% CI] (Med) ms | Speedup Mean [95% CI] (Med) | Disposition |
|---:|---|---:|---:|---:|---|
| 4,096 | Identical (`<= 4K`) | 0.0398 [0.0389, 0.0408] (0.0396) | 0.0431 [0.0409, 0.0452] (0.0423) | **0.9264x** [0.8976, 0.9552] (0.9236x) | **NO_SIGNIFICANT_GAIN** |
| 16,384 | SW-4096 (`base_tile` skip) | 0.0771 [0.0762, 0.0780] (0.0769) | 0.0408 [0.0391, 0.0425] (0.0407) | **1.8907x** [1.8138, 1.9675] (1.8604x) | **SIGNIFICANT_GAIN** |
| 32,768 | SW-4096 (`base_tile` skip) | 0.1310 [0.1293, 0.1327] (0.1306) | 0.0412 [0.0401, 0.0424] (0.0414) | **3.1786x** [3.1066, 3.2505] (3.1747x) | **SIGNIFICANT_GAIN** |
