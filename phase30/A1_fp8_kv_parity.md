# Phase 30 Task A1: FP8 E4M3 KV 256-Token Parity Report (STOP 1)

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47` (tag object `ed31fba2e8d0c6ba6fd50fedcf4641ec33a5699a`)
- **Entry Criteria Commit:** `758154f` (`phase30/entry_criteria.json`, `phase30/entry_criteria.md`)
- **Failing Repro Commit:** `d3d79c6eb61b344884a4970a7e3c0d1da0c6f4db` (`tests/test_phase30_a1_fp8_kv_repro.py`, `phase30/A1_repro_before_fix.txt`)
- **Fix Commit:** `58173a240a2000140152b4dcfeb46a2214dac540`
- **Hardware:** NVIDIA GeForce RTX 5090 (`sm_120`, single-GPU)
- **Model:** `Qwen/Qwen2.5-0.5B` (24 layers, `H_q=14`, `H_kv=2`, `D=64`, block size 16)
- **Overall Result:** **PASS** on the 29G `5 × 256` cached-vs-uncached parity gate (`0/1280` partial + `0/1280` identical = **0/2560 mismatches**, 100.0% agreement).

---

## 1. Tasks 1–4 Root-Cause Diagnostics (`phase30/a1_eval/a1_diagnostics.json`)

Evaluated on `hel_0_mid_53` at commit `d3d79c6eb61b344884a4970a7e3c0d1da0c6f4db` via `benchmarks/production/diag_phase30_a1_fp8_kv.py`:

### Task 1: Divergence Bisection (Scheduler & Teacher-Forced)
- **Scheduler divergence audit (256 greedy tokens):**
  - `fp8_cold` vs `fp16_cold`: first divergence at step `11`, `230/256` mismatches.
  - `fp8_warm_partial` vs `fp16_cold`: first divergence at step `11`, `230/256` mismatches.
  - `fp8_warm_partial` vs `fp8_cold`: first divergence at step `165`, `40/256` mismatches.
  - `fp8_warm_ident` vs `fp8_cold`: first divergence at step `165`, `40/256` mismatches.
- **Teacher-forced FP8 vs FP16 on the 256-step FP16 greedy trajectory:**
  - `current_fp8` (per-token scale + `ct.float32` accum with `fp16` `ct.mma` operands): first top-1 divergence at `step_0idx=11` (`fp16_top1=23`, `fp8_top1=22`, `fp16_margin=0.018473`, `fp8_margin=0.000853`, `logit_max_abs_diff=0.785263`, `logit_cos=0.99919042`, `fp16_top1_logit_delta=-0.063211`), `6/256` mismatch steps.
- **Mechanism:** Under prefix caching, `warm_partial` (48 cached + 5 suffix prefill tokens) and `cold` (53 prefill tokens) take different `_det_prefill_tile_shape` prefill GEMM schedules, introducing tiny ULP deltas. Under `fp16`/`bf16` those deltas cause `0/1280` mismatches, whereas coarse `per_token` FP8 quantization (`K_worst_max_abs_diff=7.383926`) amplifies the delta until warm and cold diverge at step 165 (`40/256` mismatches in both modes).

### Task 2: Per-Layer Post-Attention Quantization Error Accumulation (FP8 vs FP16)
Captured across all 24 Qwen2.5-0.5B layers at steps `1, 32, 64, 128, 256` (`hel_0_mid_53`):

| Step | Max `max_abs_diff` Across Layers | Worst Diff Layer | Min `cosine` Across Layers | Worst Cos Layer |
|---:|---:|---:|---:|---:|
| `1` | `0.96875` | Layer `23` (`cos=0.99594969`) | `0.76494459` | Layer `2` (`diff=0.322632`) |
| `32` | `0.65625` | Layer `23` (`cos=0.99921791`) | `0.88981344` | Layer `2` (`diff=0.441986`) |
| `64` | `0.829102` | Layer `23` (`cos=0.99520594`) | `0.92383612` | Layer `5` (`diff=0.536621`) |
| `128` | `0.523438` | Layer `21` (`cos=0.99640593`) | `0.97278415` | Layer `4` (`diff=0.154053`) |
| `256` | `1.03125` | Layer `23` (`cos=0.99699327`) | `0.96893963` | Layer `14` (`diff=0.518555`) |

Early transformer layers (notably Layer `2` at steps `1`/`32`) exhibit the largest directional distortion (`cosine` `0.7649` -> `0.8898`), while residual accumulation drives output magnitude drift at Layers `21`–`23`.

### Task 3: Storage Format Audit Across 24 Layers
Current production code uses `per_token` scaling: `1` FP32 scale per token shared across all `H_kv` heads and `D` elements (`shape=(pool_rows, S_total)`), matching the 29B/29D test configuration.

| Scale Granularity | K Worst `max_abs_diff` | K Mean RMSE | K Min Cosine | V Worst `max_abs_diff` | V Mean RMSE | V Min Cosine |
|---|---:|---:|---:|---:|---:|---:|
| `per_token` (current) | `7.383926` | `0.124952` | `0.99966439` | `0.396206` | `0.018573` | `0.99967272` |
| `per_block` (16-tok) | `6.875000` | `0.129857` | `0.99961548` | `0.487722` | `0.019811` | `0.99963905` |
| `per_head` (`per-(head, token)`) | `7.383926` | `0.115547` | `0.99966590` | `0.396205` | `0.018056` | `0.99968895` |
| `per_channel` | `7.750000` | `0.130555` | `0.99964235` | `0.544642` | `0.019674` | `0.99963798` |
| `per_channel_head_token` (`g=16`) | `7.383926` | `0.098636` | `0.99975323` | `0.338169` | `0.015784` | `0.99975528` |

### Task 4: Accumulation Precision Audit
- All three CuTile attention kernels (`attention_gqa_grouped_decode_pos_kernel`, `attention_gqa_decode_pos_kernel`, `attention_gqa_paged_prefill_kernel` in `cutile_forge/kernels/attention_gqa.py`) accumulate `qk` and `acc` (`P·V`) in `ct.float32`, while casting dequantized `k_tile`, `v_tile`, and softmax probabilities `p` to `q_ptr.dtype` (`fp16`) prior to `ct.mma`.
- **Isolated pure-FP32 check:** Promoting attention score and `P·V` operands strictly to FP32 teacher-forced on `hel_0_mid_53` (`isolated_pure_fp32_accum`) **did not eliminate divergence**: `step_0idx=11`, `fp16_margin=0.018473`, `fp8_margin=0.001062`, `logit_max_abs_diff=0.965739`, `logit_cos=0.99907772`, `6/256` mismatch steps.

---

## 2. Task 6 Candidate Prototype Evaluation (`phase30/a1_eval/a1_candidates.json`)

Evaluated on `Qwen/Qwen2.5-0.5B` via `benchmarks/production/eval_phase30_a1_candidates.py` (`5 × 256` held-out prompts through `ContinuousBatchScheduler`).
**Methodological note:** Baselines ran with `use_cuda_graph=True`; prototype candidates `(a)`–`(d)` ran under an **ungraphed Python hook patch** (`use_cuda_graph=False` + per-token host sync), so prototype throughput (`285–600 tok/s`) and cumulative allocator VRAM in that sequential run do not reflect native kernel performance (see Section 3 for isolated CUDA-graphed native verification).

| Mode | Partial MM (/1280) | Identical MM (/1280) | Match Rate (5×256) | `vs_fp16_cold` MM (/1280) | Qwen B/tok | Mistral B/tok | Eval Path | Proto Decode B=16 S=2048 Median (tok/s) | Proto Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `baseline_fp16` | `0` | `0` | `100.0%` | `0` | `512.0` | `4096.0` | Native CUDA Graph | `7006.81` | `2014.76` |
| `baseline_fp8_per_token` | `40` | `40` | `96.875%` (FAIL) | `230` | `264.0` | `2056.0` | Native CUDA Graph | `5192.99` | `2575.75` |
| `cand_a_per_block` | `0` | `0` | `100.0%` (PASS) | `253` | `256.5` | `2048.5` | Ungraphed hook | `300.49` | `3371.17` |
| `cand_b_fp32_accum` | `191` | `191` | `85.0781%` (FAIL) | `226` | `264.0` | `2056.0` | Ungraphed hook | `285.95` | `3978.78` |
| `cand_c1_per_head` | `0` | `0` | `100.0%` (PASS) | `253` | `272.0` | `2112.0` | Ungraphed hook | `395.63` | `4727.91` |
| `cand_c2_subvec16` | `195` | `195` | `84.7656%` (FAIL) | `226` | `320.0` | `2560.0` | Ungraphed hook | `381.67` | `5523.31` |
| `cand_d_fp8k_fp16v` | `196` | `196` | `84.6875%` (FAIL) | `226` | `388.0` | `3076.0` | Ungraphed hook | `600.36` | `6318.70` |
| `cand_d_alt_fp16k_fp8v` | `2` | `2` | `99.8438%` (FAIL) | `0` | `388.0` | `3076.0` | Ungraphed hook | `598.36` | `7114.10` |

### Selection Decision: `cand_c1_per_head` (Per-(Head, Token) FP8 Scales)
- Candidates `(b)`, `(c2)`, `(d)`, and `(d_alt)` all fail the `0/1280` cached-vs-uncached gate. (`cand_d_alt_fp16k_fp8v` confirms `K` quantization drives the step-11 `vs_fp16_cold` divergence, leaving `2+2=4` warm-vs-cold mismatches).
- Candidate `(a)` (`per_block`) was rejected as a design decision due to a shared-block mutation hazard: in a prefix-cached paged KV pool, when a subsequent decode step appends a new token into a partially filled prefix-cached block, updating the block's single shared FP32 scale to accommodate a new value magnitude would require rescaling all previously written tokens in that block in place—corrupting any other concurrent sequence sharing that block. Per-(head, token) scaling avoids this completely because each token carries its own independent per-head FP32 scale and existing tokens are never rescaled.
- Candidate **`(c1)` (`per-(head, token)`)** passes `0+0=0/2560` cleanly, keeps every token and KV head independent (`(1, H_kv, total_slots)` FP32 scales in `DynamicBlockPool`), is CUDA-Graph-safe and COW-safe, and costs `+8 B/tok` Qwen (`272.0` vs `264.0`, still `-46.9%` vs FP16 `512.0`) / `+56 B/tok` Mistral (`2112.0` vs `2056.0`, still `-48.4%` vs FP16 `4096.0`).
- `NativePagedKVCache` keeps 2D `(max_batch_size, total_slots)` scales (`2056.0 B/tok` on `H_kv=8, D=128`), leaving the frozen 15/15 gates (`memory_and_fp8_kv.fp8_bytes_per_token <= 2056.0` and `32L 32K FP8 <= 3.86 ms`) completely untouched.

---

## 3. Native CUDA-Graphed Fix Verification (`phase30/a1_eval/a1_native_verify.json`)

Implemented at commit `58173a240a2000140152b4dcfeb46a2214dac540` across:
- `cutile_forge/runtime/native_kv_cache.py` (`DynamicBlockPool` 3D `(1, H_kv, total_slots)` scales + `per_head_scales` in `cutile_kv_cache_write_fp8_hm_kernel`, `cutile_kv_cache_gather_hm_kernel`, CPU/COW/offload/restore paths)
- `cutile_forge/kernels/rope.py` (`rope_qk_kv_write_pos_fp8_kernel` + `apply_rope_qk_kv_write_pos`)
- `cutile_forge/kernels/attention_gqa.py` (`attention_gqa_decode_pos_kernel`, `attention_gqa_grouped_decode_pos_kernel`, `attention_gqa_paged_prefill_kernel`, and their host launchers)

Verified on `58173a240a2000140152b4dcfeb46a2214dac540` via `benchmarks/production/eval_phase30_a1_native_verify.py` (`use_cuda_graph=True`, isolated subprocesses for `B=16, S_kv=2048`):

| Format | Cached vs Uncached Partial (/1280) | Cached vs Uncached Identical (/1280) | Match Rate | `vs_fp16_cold` MM (/1280) | Warm vs Cold Prefill Cos Min | Warm vs Cold Prefill Max Diff | Qwen B/tok | Mistral B/tok | B=16 S=2048 Decode Median (N=5, CI95) | Isolated Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | `0` | `0` | `100.0%` | `0` | `0.99999795` | `0.031563` | `512.0` | `4096.0` | `7042.41` tok/s (mean `7039.82`, std `8.82`, CI `[7028.86, 7050.77]`) | `2014.56` |
| `fp8_e4m3fn` (`per-(head, token)`) | `0` | `0` | **`100.0%` (PASS)** | `253` | `0.99982158` | `0.343151` | `272.0` | `2112.0` | `5254.77` tok/s (mean `5254.48`, std `2.81`, CI `[5250.98, 5257.97]`) | `1786.20` |

- **Per-prompt breakdown (`fp8_e4m3fn`):** `hel_0_mid_53` (`partial=0, ident=0, vs_fp16=253`), `hel_1_exact_64` (`0, 0, 0`), `hel_2_mid_137` (`0, 0, 0`), `hel_3_exact_256` (`0, 0, 0`), `hel_4_mid_311` (`0, 0, 0`).
- **Explicit FP8-vs-FP16 cold disclosure:** Native `per-(head, token)` FP8 closes the 29G `5 × 256` cached-vs-uncached self-consistency gate (`0/2560` mismatches) with no throughput regression vs `baseline_fp8_per_token` (`5254.77` vs `5192.99` tok/s median, and `-228.36 MB` VRAM vs FP16 at `num_blocks=2560`). However, FP8 cold vs FP16 cold still shows `253/1280` mismatches concentrated on `hel_0_mid_53` (step-11 tight margin `0.018473` + Layer 2 K outlier quantization), while matching FP16 `0/256` on `hel_1`–`hel_4`.
- **`NativePagedKVCache.bytes_per_token()` (`H_kv=8, D=128`):** `2056.0` (unchanged).

---

## 4. Local Quality Gates, Tests Added/Changed, & Immutability

- **Repro before fix (`d3d79c6eb61b344884a4970a7e3c0d1da0c6f4db`):** `pytest -q tests/test_phase30_a1_fp8_kv_repro.py` -> **1 failed in 9.79s** (`partial_mm=40, ident_mm=40`, `phase30/A1_repro_before_fix.txt`).
- **Repro after fix (`58173a240a2000140152b4dcfeb46a2214dac540`):** `pytest -q tests/test_phase30_a1_fp8_kv_repro.py` -> **1 passed in 3.78s** (`phase30/A1_repro_after_fix.txt`).
- **Full GPU Suite (`tests/ benchmarks/correctness/`):** **415 passed, 1 warning in 96.81s** (`0` failures, `0` skipped).
- **Formatting / Linting / Typing:**
  - `black --check` (8 touched files): **All done! 8 files would be left unchanged.**
  - `ruff check` (8 touched files): **All checks passed!**
  - `mypy` (`native_kv_cache.py`, `rope.py`, `attention_gqa.py`): **Success: no issues found in 3 source files.**
- **Tests added or changed (zero threshold modifications):**
  - Added `tests/test_phase30_a1_fp8_kv_repro.py` (256-token FP8 E4M3 `ContinuousBatchScheduler` parity check on `hel_0_mid_53`).
  - Updated `tests/test_phase29b_scheduler_prefix_repros.py` (`_snapshot_block_bytes` lines 124 and 132 changed from `[0, s0:s1]` to `[..., s0:s1]` so the COW byte-snapshot helper works for both 2D `(1, total_slots)` and 3D `(1, H_kv, total_slots)` FP8 scale tensors; all assertions and thresholds unchanged). This change preserves the exact bug-detection sensitivity of the test—detecting unauthorized block KV/scale mutations and stale scale reads across all `H_kv` heads and all 16 slots of the shared block—whereas the prior `[0, s0:s1]` slice erroneously indexed axis 1 (`H_kv`) rather than axis 2 (`total_slots`) once `DynamicBlockPool.k_scales`/`v_scales` moved to 3D.
- **Immutable artifacts check:** `git diff d44ad0b -- phase29/ benchmarks/validation_artifacts/` is **0 bytes** (empty).
