# Phase 29C Held-Out Chunked-Prefill Parity & Scoped Native-Dispatch Audit

- **Code Commit:** `95140ac4ed47cb1c38f8834e11a1388a4adfc69b`
- **Held-Out Prompts:** `phase29/workloads/heldout_prompts.json` (`sha256:857d51a53498ef8db08520f18ee4877f8a35734b3d52475867360555eca5567d`, `7` prompts)
- **Coverage:** `84` cold chunked pairs (`7` prompts × `4` chunk sizes `{24, 50, 64, 256}` × `3` formats `{fp16, bf16, fp8_e4m3fn}`) + `28` `fp16` warm-prefix + chunked-suffix pairs = **`112` pairs** (`64` output tokens each)
- **Total Greedy Token Mismatches:** **0**
- **`fp16` Final-Logits Parity:** `min_cosine = 0.99999782` (`>= 0.9999`), `max_abs_diff = 0.032942` (`<= 0.05`)
- **`bf16` / `fp8_e4m3fn` Final-Logits Reference Metrics:** `bf16 min_cos=0.99998391, max_diff=0.105713`; `fp8 min_cos=0.99978326, max_diff=0.306719` (0 greedy token mismatches across all pairs)
- **Inherited Phase 25 `5 x 256` Per-Format Qualification:** **OPEN**

## 1. Per-Format Summary (`Cold Chunked` + `Warm Prefix Chunked`)

| Format | Mode | Pairs Tested | Greedy Mismatches | Min FP64 Cosine | Max Abs Diff |
|---|---|---:|---:|---:|---:|
| `fp16` | Cold Chunked (`24,50,64,256`) | 28 | 0 | 0.99999782 | 0.032942 |
| `fp16` | Warm Prefix + Chunked Suffix | 28 | 0 | — | — |
| `bf16` | Cold Chunked (`24,50,64,256`) | 28 | 0 | 0.99998391 | 0.105713 |
| `fp8_e4m3fn` | Cold Chunked (`24,50,64,256`) | 28 | 0 | 0.99978326 | 0.306719 |

## 2. Scoped Worker-Thread `DispatchAuditSession` (`allow_fallback=False`)

| Format | Audited Path | `emit_next_token` | CuTile Launches | Key Attention / Write / LM-Head Kernels | Forbidden ATen Ops | Graph Fallback |
|---|---|---|---:|---|---:|---:|
| `fp16` | `cudagraph_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
| `fp16` | `interleaved_cudagraph_decode` | `n/a` | 0 | `CUDAGraph replay` | 0 | 0 |
| `fp16` | `cudagraph_intermediate_chunk_256` | `False` | 0 | `CUDAGraph replay` | 0 | 0 |
| `fp16` | `ungraphed_intermediate_chunk_256` | `False` | 241 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, rope_kernel=48` | 0 | 0 |
| `fp16` | `ungraphed_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
| `bf16` | `cudagraph_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
| `bf16` | `interleaved_cudagraph_decode` | `n/a` | 0 | `CUDAGraph replay` | 0 | 0 |
| `bf16` | `cudagraph_intermediate_chunk_256` | `False` | 0 | `CUDAGraph replay` | 0 | 0 |
| `bf16` | `ungraphed_intermediate_chunk_256` | `False` | 241 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, rope_kernel=48` | 0 | 0 |
| `bf16` | `ungraphed_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
| `fp8_e4m3fn` | `cudagraph_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_fp8_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
| `fp8_e4m3fn` | `interleaved_cudagraph_decode` | `n/a` | 0 | `CUDAGraph replay` | 0 | 0 |
| `fp8_e4m3fn` | `cudagraph_intermediate_chunk_256` | `False` | 0 | `CUDAGraph replay` | 0 | 0 |
| `fp8_e4m3fn` | `ungraphed_intermediate_chunk_256` | `False` | 241 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_fp8_hm_kernel=24, rope_kernel=48` | 0 | 0 |
| `fp8_e4m3fn` | `ungraphed_final_chunk` | `True` | 244 | `attention_gqa_paged_prefill_kernel=24, cutile_kv_cache_write_fp8_hm_kernel=24, lm_head_reduce_argmax_kernel=1, lm_head_tile_argmax_kernel=1, rope_kernel=48` | 0 | 0 |
