# Phase 29G Held-Out 5 x 256 Cached vs. Uncached Parity per KV Format

- **Imported module:** `/var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/__init__.py`
- **Commit / `cutile_forge` tree:** `ea3089852665741b813973f87477c54fd0f4682f` / `0341b2375d7e241cd94e12e0412e3f0d1865f460` (`== 76df656`)
- **Model:** `Qwen/Qwen2.5-0.5B` via `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache`
- **Held-Out Manifest:** `phase29/workloads/heldout_prompts.json` (`sha256:857d51a53498ef8db08520f18ee4877f8a35734b3d52475867360555eca5567d`, first `5` prompts x `256` tokens)
- **Overall Gate Verdict:** **FAIL** (closes inherited Phase 25 `5 x 256` per-format gate)

## 1. Per-Format Gate Summary (`total_mismatches == 0`)

| KV Format | Prompts x Tokens | Partial Mismatches | Identical Mismatches | Total Mismatches | Min Prefill Cos (FP64) | Max Prefill Diff | Gate Comparator | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `fp16` | 5 x 256 (1280) | 0 | 0 | 0 | 0.99999782 | 0.032942 | `== 0` | **PASS** |
| `bf16` | 5 x 256 (1280) | 0 | 0 | 0 | 0.99998391 | 0.105713 | `== 0` | **PASS** |
| `fp8_e4m3fn` | 5 x 256 (1280) | 40 | 40 | 80 | 0.99978338 | 0.266303 | `== 0` | **FAIL** |

## 2. Per-Prompt Raw Results

| Format | Prompt ID | Len | Input SHA-16 | Cold SHA-16 | Partial Hit (tok/blk) | Partial MM | Identical Hit (tok/blk) | Read-Only 1-Tok | Identical MM | `kv_copy` | Cos (FP64) | Max Diff | Pass |
|---|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|
| `fp16` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `364e0af9c341543e` | 48 / 3 | 0 | 48 / 3 | `False` | 0 | 0 | 0.99999782 | 0.032942 | **PASS** |
| `fp16` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `8525db8af0d3b47c` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0 | 0.99999894 | 0.020103 | **PASS** |
| `fp16` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `65282bc67c935c67` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0 | 0.99999934 | 0.021392 | **PASS** |
| `fp16` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `f02bd39b7aaae3eb` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0 | 0.99999941 | 0.025733 | **PASS** |
| `fp16` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `bb1bc22df3fa9be7` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0 | 0.99999913 | 0.023997 | **PASS** |
| `bf16` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `364e0af9c341543e` | 48 / 3 | 0 | 48 / 3 | `False` | 0 | 0 | 0.99998391 | 0.105713 | **PASS** |
| `bf16` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `8525db8af0d3b47c` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0 | 0.99999686 | 0.035842 | **PASS** |
| `bf16` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `65282bc67c935c67` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0 | 0.99999914 | 0.025043 | **PASS** |
| `bf16` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `f02bd39b7aaae3eb` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0 | 0.99999813 | 0.042952 | **PASS** |
| `bf16` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `bb1bc22df3fa9be7` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0 | 0.99999895 | 0.025733 | **PASS** |
| `fp8_e4m3fn` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `78eb6719b7421e9d` | 48 / 3 | 40 | 48 / 3 | `False` | 40 | 0 | 0.99986981 | 0.197126 | **FAIL** |
| `fp8_e4m3fn` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `8525db8af0d3b47c` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0 | 0.99978338 | 0.266303 | **PASS** |
| `fp8_e4m3fn` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `65282bc67c935c67` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0 | 0.99989445 | 0.258909 | **PASS** |
| `fp8_e4m3fn` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `f02bd39b7aaae3eb` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0 | 0.99995181 | 0.246158 | **PASS** |
| `fp8_e4m3fn` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `bb1bc22df3fa9be7` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0 | 0.99997286 | 0.166056 | **PASS** |
