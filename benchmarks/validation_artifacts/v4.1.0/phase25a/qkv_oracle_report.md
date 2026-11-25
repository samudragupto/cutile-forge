# Phase 25A Deterministic Q/K/V Oracle Report

## Tier 1 — Storage & Addressing

| Check | Status | Details |
|---|---|---|
| `PagedKVCache_fp16_chunked_vs_oneshot` | **PASS** | k_eq=True |
| `PagedKVCache_fp16_lru_eviction_roundtrip` | **PASS** | k_eq=True |
| `NativePagedKVCache_fp16_nonlinear_block_table` | **FAIL (confirmed bug)** | cutile_kv_cache_gather_hm_kernel honors block_tables; attention_gqa_decode_pos_kernel reads physical blocks linearly and ignores block_tables (BUG confirmed). |
| `NativePagedKVCache_ensure_batch_capacity_preserves_live` | **FAIL (confirmed bug)** | ensure_batch_capacity reallocates fresh zeros, silently erasing live slots (BUG confirmed). |

## Tier 2 — Quantization & Dequantization

| Check | Status | Metrics / Finding |
|---|---|---|
| `PagedKVCache_fp8_per_token_scale_with_eviction` | **PASS** | {'max_abs_diff': 0.0, 'rmse': 0.0, 'cos_sim': 0.99999994, 'finite': True} |
| `NativePagedKVCache_fp8_vs_oracles` | **FAIL (unscaled FP8 confirmed)** | NativePagedKVCache(fp8_e4m3fn) performs unscaled cast without k_scales/v_scales, clipping values >448 and losing small-magnitude dynamic range. |
| `bf16_kv_dtype_support` | **UNSUPPORTED_IN_V4_0_0** |  |

## Tier 3 — Attention Arithmetic vs FP64 Contiguous Oracle

| Arch / Config | `s_kv` | CuTile `s_q=1` max_diff | SDPA FP16 max_diff | `decode_pos` max_diff | `bq16 vs bq64` max_diff |
|---|---:|---:|---:|---:|---:|
| `mistral_mixtral` | 16 | 7.2e-05 | 7.2e-05 | 7.2e-05 | — |
| `mistral_mixtral` | 63 | 3.8e-05 | 3.8e-05 | 3.8e-05 | — |
| `mistral_mixtral` | 64 | 3.6e-05 | 3.6e-05 | 3.6e-05 | 0.0 |
| `mistral_mixtral` | 65 | 3.7e-05 | 3.7e-05 | 3.7e-05 | 0.0 |
| `mistral_mixtral` | 197 | 3.2e-05 | 3.2e-05 | 3.2e-05 | 0.0 |
| `mistral_mixtral` | 512 | 1.4e-05 | 1.4e-05 | 1.4e-05 | 0.0 |
| `mistral_mixtral` | 2048 | 9e-06 | 8e-06 | 9e-06 | 1.5e-05 |
| `mistral_mixtral` | 4096 | 5e-06 | 5e-06 | 5e-06 | 8e-06 |
| `qwen25` | 16 | 7.4e-05 | 7.4e-05 | 7.4e-05 | — |
| `qwen25` | 63 | 3.5e-05 | 3.5e-05 | 3.5e-05 | — |
| `qwen25` | 64 | 3.1e-05 | 3.1e-05 | 3.1e-05 | 0.0 |
| `qwen25` | 65 | 3.5e-05 | 3.5e-05 | 3.5e-05 | 0.0 |
| `qwen25` | 197 | 1.8e-05 | 2e-05 | 1.8e-05 | 0.0 |
| `qwen25` | 512 | 1.1e-05 | 1.2e-05 | 1.1e-05 | 0.0 |
| `qwen25` | 2048 | 5e-06 | 5e-06 | 4e-06 | 8e-06 |
| `qwen25` | 4096 | 5e-06 | 5e-06 | 5e-06 | 8e-06 |
