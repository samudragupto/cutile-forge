# Phase 25A KV Cache & Execution Path Inventory

- **Baseline Tag:** `v4.0.0` (`ed53d3b7264c`) | **Original Worktree (`/home/arrhat/cutile-forge`):** untouched (`M cutile_forge/engine/kv_cache.py`)

## 1. Active Cache Backends

| Backend | Module | Layout | Dtypes | Scales & Bytes/Tok | Gaps / Findings |
|---|---|---|---|---|---|
| `PagedKVCache` | `cutile_forge/engine/kv_cache.py` | Ordered pages dict[(layer_idx, page_idx)] -> KVPage of (1, H_kv, page_size, D) | fp16, fp8_e4m3fn | fp16: 4 * H_kv * D; fp8_e4m3fn (page=16, H_kv=8, D=128): 2*H_kv*D + 8 = 2056 B/tok | get_kv() concatenates all live pages into a fresh contiguous buffer on every decode step (O(S_kv) host+device copy).; Single-sequence only (B=1 enforced); no multi-request block pool, refcounting, or stream-safe free-list reuse. |
| `NativePagedKVCache` | `cutile_forge/runtime/native_kv_cache.py` | Preallocated head-major pools k_pools[layer], v_pools[layer] of shape (max_batch_size, H_kv, total_slots, D) | fp16, fp8_e4m3fn (unscaled direct cast) | fp16: 4 * H_kv * D; fp8_e4m3fn: 2 * H_kv * D (plus block_tables int32 (max_batch, blocks_per_layer) per layer) | CRITICAL: NativePagedKVCache(kv_dtype='fp8_e4m3fn') stores unscaled float8_e4m3fn without scale factors.; CRITICAL: attention_gqa_decode_pos_kernel reads k_ptr[bh_kv, kv_tile] linearly and ignores block_tables, breaking non-linear/shared physical block mappings. |
| `RadixPrefixCache` | `cutile_forge/engine/radix_cache.py` | Token trie storing PrefixCacheEntry(token_ids, dict[layer -> cloned (K, V)], last_logits) | inherits PagedKVCache (cloned tensor) | Cloned (1, H_kv, S_prefix, D) * 4 B * num_layers per entry (outside PagedKVCache gpu_budget_bytes) | Not connected to NativeModelRuntime, NativeFP16DecoderRuntime, or ContinuousBatchScheduler.; Keyed strictly by raw tuple(token_ids) with NO tenant, model_id/revision, quant, adapter, RoPE/sliding_window, or kv_dtype isolation. |
| `BatchedKVCache` | `cutile_forge/engine/inference.py` | Per-layer list of contiguous (B, H_kv, S_kv, D) tensors grown via torch.cat | inherits model dtype (fp16) | 4 * H_kv * D (+ repeated O(S_kv) reallocs) | Deprecated O(S_kv^2) torch.cat path used only as fallback in InferenceEngine.generate_batch. |
| `DistributedPagedKVCache` | `cutile_forge/distributed/runtime.py` | 2D grid [pp_stage][tp_rank] of NativePagedKVCache | fp16, fp8_e4m3fn | Inherits NativePagedKVCache | Deferred to Phase 27 (out of single-GPU Phase 25/26/28 campaign scope). |

## 2. Official `regress --tier full` Cache & Attention Dispatch Map

| Model | Runtime | Cache Backend | Mode | Prefill / Decode Kernels |
|---|---|---|---|---|
| Mistral-7B | `NativeModelRuntime` | `NativePagedKVCache (max_seq_len=2048, block_size=16, kv_dtype='fp16')` | CUDA Graph replay (sync_interval=32, _capture_full_step_graph) | prefill: fused_attention_gqa (attention_gqa_kernel bq=64/16); decode: fused_attention_gqa_decode_pos (attention_gqa_decode_pos_kernel, dynamic_loop=True, sw=4096) |
| Qwen2.5-0.5B | `UnifiedModelExecutor` | `None (uncached greedy decode in _eval_qwen25 despite cached support in UnifiedModelExecutor)` | Eager | fused_attention_gqa (attention_gqa_kernel, full sequence recompute each step) |
| Mixtral-8x7B | `Mistral7B(backend='cutile', 32L HBM)` | `PagedKVCache (page_size=16, gpu_budget_bytes=2GB, kv_dtype='fp16', sliding_window=None)` | Eager | prefill: attention_gqa_kernel (bq=64 when s_q>16, bq=16 when s_q<=16); decode: attention_gqa_kernel (bq=16, s_q=1) |
| Llama-2-70B | `Mistral7B(backend='cutile', Stage -1 55 HBM + 25 DDR5)` | `PagedKVCache (page_size=16, gpu_budget_bytes=2GB, kv_dtype='fp16')` | Eager | prefill & decode: attention_gqa_kernel (flash_decoding_split_kv if s_kv>=2048) |
| SigLIP ViT-B/16 | `UnifiedModelExecutor` | `None (bidirectional encoder)` | Eager | fused_attention_gqa(causal=False) |
| Whisper-Tiny | `UnifiedModelExecutor` | `None (encoder only in v4.0.0)` | Eager | fused_attention_gqa(causal=False) |
| LLaVA-1.5 | `UnifiedModelExecutor` | `PagedKVCache (page_size=16, device='cuda', kv_dtype='fp16')` | Eager | ViT: attention_gqa_kernel(causal=False); Text prefill+decode: attention_gqa_kernel(causal=True) |
| DiT-XL/2 | `UnifiedModelExecutor` | `None (bidirectional diffusion denoiser)` | Eager | fused_attention_gqa(causal=False, d_head=72) |

## 3. Frozen Benchmark & Serving Cache Dispatch Map

| Workload | Runtime | Cache Backend | Mode | Kernels |
|---|---|---|---|---|
| Mistral-7B S=512 prefill & C=1/4/16 decode (v4.0.0) | `NativeModelRuntime` | `NativePagedKVCache(max_seq_len=2048, block_size=16, kv_dtype='fp16')` | prefill: eager NativeModelRuntime.prefill; decode: CUDA Graph replay | fused_attention_gqa (prefill) / apply_rope_qk_kv_write_pos + attention_gqa_decode_pos_kernel (decode) |
| Qwen2.5-0.5B S=512 prefill & C=1 decode (v4.0.0) | `NativeFP16DecoderRuntime` | `NativePagedKVCache(max_seq_len=2048, block_size=16, kv_dtype='fp16')` | prefill: eager; decode: CUDA Graph replay (bucket=[512], sync_interval=32) | fused_attention_gqa / apply_rope_qk_kv_write_pos + attention_gqa_decode_pos_kernel |
| HTTP Serving C=1/4/16/64 (cutile-forge serve --native-runtime) | `ContinuousBatchScheduler -> NativeModelRuntime` | `NativePagedKVCache(max_batch_size=64, max_seq_len=auto<=2304, kv_dtype='fp16')` | prefill_into_slots: eager; decode_slots_step / decode_slots_steps: CUDA Graph replay | fused_attention_gqa / apply_rope_qk_kv_write_pos + attention_gqa_decode_pos_kernel |
| 32L 32K FP8 KV Attention (synthetic) | `Direct NativePagedKVCache + flash_decoding_split_kv` | `NativePagedKVCache(kv_dtype='fp8_e4m3fn') with zeros` | Eager | flash_decoding_split_kv_kernel(allow_native_dtype=True) + flash_decoding_reduce_kernel |
| PagedKVCache FP8 Bytes/Token | `Direct PagedKVCache` | `PagedKVCache(kv_dtype='fp8_e4m3fn', page_size=16, H_kv=8, D=128)` | Eager | KVPage.nbytes = 32,896 B (2,056.0 B/tok including k_scales/v_scales) |
