# Phase 29B Held-Out Shared-Block Parity & Scoped Native-Dispatch Audit

- **Candidate Code Commit:** `2151d4cc4014361e7a60df7e2a11e08e37493899`
- **Held-Out Prompts:** `phase29/workloads/heldout_prompts.json` (`sha256:857d51a53498ef8db08520f18ee4877f8a35734b3d52475867360555eca5567d`, `7` prompts)
- **Formats:** `fp16`, `bf16`, `fp8_e4m3fn` (`21` `(prompt, format)` pairs via `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache`)
- **Output Length:** `64` greedy tokens per condition (`cold`, `partial_shared_hit`, `identical_prompt_hit`)
- **Total Token Mismatches:** **0**
- **Inherited Phase 25 `5 x 256` Per-Format Qualification:** **OPEN** (tracked separately; not closed by 29B)

## 1. Held-Out Warm vs Cold Scheduler Agreement (`21 / 21` Exact Match)

| Format | Prompt ID | Prompt Len | Input SHA-16 | Cold Output SHA-16 | Partial Match (tok/blks) | Partial Mismatches | Identical Match (tok/blks) | Read-Only 1-Tok | Identical Mismatches | Prefill Logits Cos (FP64) | Prefill Max Diff |
|---|---|---:|---|---|---|---:|---|---|---:|---:|---:|
| `fp16` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `9a6839f234b3aea8` | 48 / 3 | 0 | 48 / 3 | `False` | 0 | 0.99999782 | 0.032942 |
| `fp16` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `4cc25874508fbd2f` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0.99999894 | 0.020103 |
| `fp16` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `a08242fdf3eff885` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0.99999934 | 0.021392 |
| `fp16` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `3c53ea38d06d116c` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0.99999941 | 0.025733 |
| `fp16` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `c1b5461029353b88` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0.99999913 | 0.023997 |
| `fp16` | `hel_5_long_1056` | 1056 | `b00815191d8ef20c` | `3fefc6808265a811` | 1040 / 65 | 0 | 1056 / 66 | `True` | 0 | 0.99999852 | 0.032120 |
| `fp16` | `hel_6_long_2048` | 2048 | `5ca9236d2ba55f15` | `8032459beba39d1f` | 2032 / 127 | 0 | 2048 / 128 | `True` | 0 | 0.99999891 | 0.029337 |
| `bf16` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `9a6839f234b3aea8` | 48 / 3 | 0 | 48 / 3 | `False` | 0 | 0.99998391 | 0.105713 |
| `bf16` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `4cc25874508fbd2f` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0.99999686 | 0.035842 |
| `bf16` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `a08242fdf3eff885` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0.99999914 | 0.025043 |
| `bf16` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `3c53ea38d06d116c` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0.99999813 | 0.042952 |
| `bf16` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `c1b5461029353b88` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0.99999895 | 0.025733 |
| `bf16` | `hel_5_long_1056` | 1056 | `b00815191d8ef20c` | `3fefc6808265a811` | 1040 / 65 | 0 | 1056 / 66 | `True` | 0 | 0.99999837 | 0.037771 |
| `bf16` | `hel_6_long_2048` | 2048 | `5ca9236d2ba55f15` | `8032459beba39d1f` | 2032 / 127 | 0 | 2048 / 128 | `True` | 0 | 0.99999684 | 0.042611 |
| `fp8_e4m3fn` | `hel_0_mid_53` | 53 | `5b57b734f3caa908` | `76471510933eff53` | 48 / 3 | 0 | 48 / 3 | `False` | 0 | 0.99986981 | 0.197126 |
| `fp8_e4m3fn` | `hel_1_exact_64` | 64 | `7f41eb2bb45efe23` | `4cc25874508fbd2f` | 48 / 3 | 0 | 64 / 4 | `True` | 0 | 0.99978338 | 0.266303 |
| `fp8_e4m3fn` | `hel_2_mid_137` | 137 | `bfce17fc2b79c80d` | `a08242fdf3eff885` | 128 / 8 | 0 | 128 / 8 | `False` | 0 | 0.99989445 | 0.258909 |
| `fp8_e4m3fn` | `hel_3_exact_256` | 256 | `7029fce9006deb6b` | `3c53ea38d06d116c` | 240 / 15 | 0 | 256 / 16 | `True` | 0 | 0.99995181 | 0.246158 |
| `fp8_e4m3fn` | `hel_4_mid_311` | 311 | `6db75c62c38d4588` | `c1b5461029353b88` | 304 / 19 | 0 | 304 / 19 | `False` | 0 | 0.99997286 | 0.166056 |
| `fp8_e4m3fn` | `hel_5_long_1056` | 1056 | `b00815191d8ef20c` | `3fefc6808265a811` | 1040 / 65 | 0 | 1056 / 66 | `True` | 0 | 0.99993711 | 0.214436 |
| `fp8_e4m3fn` | `hel_6_long_2048` | 2048 | `5ca9236d2ba55f15` | `8032459beba39d1f` | 2032 / 127 | 0 | 2048 / 128 | `True` | 0 | 0.99998084 | 0.114983 |

## 2. Scoped Worker-Thread `DispatchAuditSession` (`allow_fallback=False`)

| Format | Audited Path | CuTile Kernel Launches | Attention / Write Kernels Observed | Forbidden ATen Compute Ops | Graph Fallback | Native Execution |
|---|---|---:|---|---:|---:|---|
| `fp16` | `prefix_hit_suffix_prefill` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `fp16` | `prefix_hit_read_only_prefill` | 220 | `attention_gqa_paged_prefill_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `fp16` | `decode_cudagraph_replay` | 0 | `CUDAGraph replay` | 0 | 0 | `True` |
| `fp16` | `decode_ungraphed_cached` | 293 | `attention_gqa_decode_pos_kernel=24, rope_qk_kv_write_pos_kernel=24` | 0 | 0 | `True` |
| `bf16` | `prefix_hit_suffix_prefill` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `bf16` | `prefix_hit_read_only_prefill` | 220 | `attention_gqa_paged_prefill_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `bf16` | `decode_cudagraph_replay` | 0 | `CUDAGraph replay` | 0 | 0 | `True` |
| `bf16` | `decode_ungraphed_cached` | 293 | `attention_gqa_decode_pos_kernel=24, rope_qk_kv_write_pos_kernel=24` | 0 | 0 | `True` |
| `fp8_e4m3fn` | `prefix_hit_suffix_prefill` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_fp8_hm_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `fp8_e4m3fn` | `prefix_hit_read_only_prefill` | 220 | `attention_gqa_paged_prefill_kernel=24, rope_kernel=48` | 0 | 0 | `True` |
| `fp8_e4m3fn` | `decode_cudagraph_replay` | 0 | `CUDAGraph replay` | 0 | 0 | `True` |
| `fp8_e4m3fn` | `decode_ungraphed_cached` | 293 | `attention_gqa_decode_pos_kernel=24, rope_qk_kv_write_pos_fp8_kernel=24` | 0 | 0 | `True` |

## 3. Radix Index Memory Footprint Measurement (`128`-Block Tree)

- **Cached Blocks:** `128`
- **Accounted Metadata Estimate (`96 B/node + 64 B/root`):** `12352 B` (`96.5 B/block`)
- **Measured CPython Object Graph (`sys.getsizeof` recursive):** `20769 B` (`162.2578 B/block`)
