# Phase 30 Task A2: Phase 22 Root Cause & Mixtral-8x7B Bisect Report

- **Branch / Worktree:** `phase30-v5.2.0` in `/var/tmp/arrhat_models/cutile_forge_p30`
- **Base Commit (`v5.1.0`):** `d44ad0b0e69a98c07563d3d6e721b4a311339e47`
- **A1 Fix Commit:** `58173a240a2000140152b4dcfeb46a2214dac540` (doc follow-up `e31974d24f5221fef46d61666070462ed3e81566`)
- **Hardware / Model:** NVIDIA GeForce RTX 5090 (`sm_120`, single-GPU), `/var/tmp/arrhat_models/mixtral_8x7b_4bit` (32 layers)
- **Status:** **CLOSED** (`ACCIDENTAL_NUMERICAL_SHIFT`; back-to-back `5 × 256` determinism **PASS** `5/5`, `1,280/1,280` tokens identical; remaining FP16 near-tie risk documented).

---

## 1. Isolated 4-Way Bisect (`6fca8719..ed53d3b7`, 19 Commits)

Executed via [`benchmarks/production/bisect_phase30_a2_mixtral.py`](../benchmarks/production/bisect_phase30_a2_mixtral.py) -> [`phase30/a2_eval/bisect_raw.json`](a2_eval/bisect_raw.json).
Every candidate commit ran in an isolated temporary detached worktree (`/var/tmp/arrhat_models/p30_a2_bisect_wt`) with `cwd`, `PYTHONPATH`, `python -B` (`PYTHONDONTWRITEBYTECODE=1`), an explicit path guard asserting `cutile_forge.__file__` resolved inside the checked-out worktree (`/var/tmp/arrhat_models/p30_a2_bisect_wt/cutile_forge/__init__.py`), and per-file SHA-256 hashes recorded on disk.

All runs replayed the canonical `v3.9.0` 198-token P2 prefix (`canonical_mixtral_p2_prefix_198.json`, `prompt_len=13`, `186` steps up to `step 185`, `abs_pos=197`) across all 4 paths (`cu_kv`, `cu_nokv`, `pt_kv`, `pt_nokv`):

| Idx | Commit | Subject | `gemm_dequant.py` SHA-256 (12c) | `kv_cache.py` / `moe_fused.py` SHA-256 (12c) | `cu_kv` @ 185 (28725 vs 28723, margin) | `cu_nokv` @ 185 | `pt_kv` / `pt_nokv` @ 185 | `cu_kv_vs_cu_nokv` Mismatches | Reproduces Step 185? |
|---:|---|---|---|---|---|---|---|---|---|
| `0` | `6fca8719` (`v3.9.0`) | release v3.9.0 | `f93558dc39f2` | `5083d05aa6e7` / `cfcb3cf5bf3d` | **`28723`** (`22.39062` vs `22.4375`, `m=0.046875`) | `28725` (`m=0.078125`) | `28725` / `28725` (`m=0.078125` / `0.0625`) | `[51, 62, 185]` | **True** |
| `2` | `fd448a9b` (Stage 24A) | baseline bottleneck profile | `f93558dc39f2` | `5083d05aa6e7` / `cfcb3cf5bf3d` | **`28723`** (`22.39062` vs `22.4375`, `m=0.046875`) | `28725` (`m=0.078125`) | `28725` / `28725` (`m=0.078125` / `0.0625`) | `[51, 62, 185]` | **True** |
| **`3`** | **`b759afcd`** | **Split-K INT4 dequant GEMMs & tiles** | **`bd0437896106`** | `5083d05aa6e7` / `cfcb3cf5bf3d` | **`28725`** (`22.5` vs `22.42188`, `m=0.078125`) | `28725` (`22.5` vs `22.42188`, `m=0.078125`) | `28725` / `28725` | **`[]`** (`0` steps) | **False (FIRST FIXED)** |
| `4` | `17543ec7` | direct FP8 KV in flash_decoding | `bd0437896106` | `5083d05aa6e7` / `cfcb3cf5bf3d` | **`28725`** (`22.5` vs `22.42188`, `m=0.078125`) | `28725` (`m=0.078125`) | `28725` / `28725` | `[]` | **False** |
| `9` | `21540931` | defer model_graph import | `5c935dad3623` | `5083d05aa6e7` / `9c654cceac95` | **`28725`** (`22.5` vs `22.4375`, `m=0.0625`) | `28725` (`m=0.078125`) | `28725` / `28725` | `[]` | **False** |
| `18` | `ed53d3b7` (`v4.0.0`) | release v4.0.0 | `aaf9ef3b0b29` | `5083d05aa6e7` / `9c654cceac95` | **`28725`** (`22.5` vs `22.4375`, `m=0.0625`) | `28725` (`m=0.078125`) | `28725` / `28725` | `[]` | **False** |

- **Last reproducing commit:** `fd448a9b73469397b1b51489e634b255fb91384d`
- **First commit where step-185 divergence disappears:** `b759afcdbdece1b5a15067e94dfbe3bd9f1cc2f1` (`perf(phase24b): Split-K INT4 dequant GEMMs, prefill tiles, and fused RMSNorm-permute`)

---

## 2. Phase 22 Root-Cause Classification (`ACCIDENTAL_NUMERICAL_SHIFT`)

- **Attribution (GEMM kernel accumulation-order change, NOT KV-cache / MoE / harness):**
  - Across `fd448a9b..b759afcd`, `cutile_forge/engine/model.py`, `cutile_forge/engine/kv_cache.py`, `cutile_forge/engine/weight_loader.py`, `cutile_forge/kernels/moe_fused.py`, and `cutile_forge/kernels/attention_gqa.py` were **100% unchanged** (identical SHA-256 hashes).
  - The only modified files reachable on the `Mistral7B` (`Mixtral-8x7B-GPTQ`) path in `b759afcd` were:
    - `cutile_forge/kernels/gemm_dequant.py`: `_select_gemm_tiles` (`m<=16 -> (16,64,128)` vs `(16,32,128)`; `m>64 -> (64,128,tk)` vs `(128,128,32)`) and `_select_dequant_decode_splitk` (`split_k=4` with FP32 partial-sum accumulation + `splitk_reduce_fp16_kernel` for decode `m<=16`).
    - `cutile_forge/kernels/gemm_dequant_silu.py`: `_select_swiglu_tiles` (`m<=16 -> tk_dec=128` vs `64`; `m>64 -> (64,64,tk)` vs `(128,64,tk)`) and `splitk_reduce_swiglu_fp16_kernel` inside `fused_gemm_dequant_silu`.
  - Both `cu_kv` (`m=1` decode) and `cu_nokv` (`m=198` prefill) shifted their step-185 logits across this commit (`22.4375 / 22.39062 -> 22.5 / 22.42188` on `cu_kv`; `22.48438 / 22.40625 -> 22.5 / 22.42188` on `cu_nokv`), converging `cu_kv_vs_cu_nokv` to `[]` (`0` mismatches across all 186 steps).

- **Classification (`ACCIDENTAL_NUMERICAL_SHIFT`):**
  - The disappearance of P2 @ step 185 in `b759afcd` was **accidental** rather than a targeted correctness fix. `28725` and `28723` at `abs_pos=197` were separated by a tight FP16 near-tie (`margin=0.046875` on `cu_kv` before `b759afcd`, `0.0625` on `pt_nokv`, i.e., ~3–4 FP16 ULPs at magnitude `22.5`), and re-tiling / Split-K FP32 accumulation happened to tip `28725` ahead by `0.078125` (~5 FP16 ULPs).
  - Step `62` (`652` vs `706`, `margin=0.046875`) against PyTorch (`cu_kv_vs_pt_nokv`, `cu_nokv_vs_pt_nokv`) and steps `51`, `57` between `pt_kv` and `pt_nokv` remain unchanged as FP16 near-ties (`substantive_non_tie_mismatches = 0`).

- **Remaining Risk:**
  - Because FP16 non-associativity across GEMM tile shapes and Split-K reductions is inherent to FP16 arithmetic, Mixtral-8x7B (and other FP16 GPTQ/MoE models) can still flip top-1 tokens on other prompts where competing logit or MoE router margins lie within FP16 accumulation noise (`<= ~0.06–0.125`). No KV-cache, MoE-routing, or harness bug is implicated, and `Mixtral-8x7B` remains `FAIL 3/5` under unchanged strict regression gates.

---

## 3. Back-to-Back Mixtral `5 × 256` Determinism (`phase30/A2_determinism.json`)

Executed on commit `e31974d24f5221fef46d61666070462ed3e81566` via [`benchmarks/production/eval_phase30_a2_determinism.py`](../benchmarks/production/eval_phase30_a2_determinism.py) with verified import path `/var/tmp/arrhat_models/cutile_forge_p30/cutile_forge/__init__.py`:

- **`deterministic_5x256`:** **True** (`5/5` prompts, `1,280/1,280` generated tokens identical between Run 1 and Run 2).

| Prompt | Prompt Len (w/ BOS) | Tokens Generated | Exact Identical (`run1 == run2`) | Mismatch Steps |
|---|---:|---:|---|---|
| `P0` | `14` | `256` | **True** | `[]` |
| `P1` | `13` | `256` | **True** | `[]` |
| `P2` | `13` | `256` | **True** | `[]` |
| `P3` | `26` | `256` | **True** | `[]` |
| `P4` | `13` | `256` | **True** | `[]` |

Full token ID lists for both back-to-back runs are stored in [`phase30/A2_determinism.json`](A2_determinism.json).

---

## 4. Cleanliness & Immutability Verification

- **Formatting / Linting (`bisect_phase30_a2_mixtral.py`, `eval_phase30_a2_determinism.py`):** `black --check` and `ruff check` exit `0`.
- **Immutable artifacts diff (`git diff d44ad0b -- phase29/ benchmarks/validation_artifacts/`):** `0` bytes (empty).
