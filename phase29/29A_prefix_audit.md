# Phase 29A Prefix-Cache Invariants, Code Audit, & Pre-Fix Repros

- **Base Commit:** `d14ad846ba28441a384b4064a9c41a807ab99001` (`v5.0.0`)
- **Committed Repro SHA:** `c5f60e025361819401244adecaf1730c67198b2e` ([`tests/test_phase29a_prefix_repros.py`](../tests/test_phase29a_prefix_repros.py))
- **Pre-Fix Test Output:** [`29A_repros_before_fix.txt`](29A_repros_before_fix.txt) — **8 failed in 3.56s** on `NVIDIA GeForce RTX 5090 (sm_120)`

## 1. Phase 25E Prefix-Cache Reconciliation

In [`memory_and_prefix.json`](../benchmarks/validation_artifacts/v4.1.0/phase25_qual/memory_and_prefix.json) and [`test_phase25_kv_engineering.py`](../tests/test_phase25_kv_engineering.py):
- Real-checkpoint Phase 25E warm TTFT numbers (`0.443×` on `Qwen2.5-0.5B`, `0.119×` on `Mistral-7B-GPTQ`) came solely from `RadixPrefixCache` **dense full-tensor cloning** (`blocks_shared = 0`; `hit_rate` logged `0.0` in `memory_and_prefix.json`), NOT from physical KV block sharing.
- Meanwhile, `ContinuousBatchScheduler`'s `DynamicBlockPool` + `BlockRadixPrefixCache` path was only unit-tested with `_DummySchedRuntime`: on real `v5.0.0` GPU inference, `scheduler.py` tracks metadata counters while leaving `DynamicBlockPool.k_pools` all zeros and prefilling 100% of prompt tokens from `pos = 0` (`prefix_cache_saved_tokens = 0`).

## 2. Formal Prefix-Cache Invariants & Pre-Fix Repro Status

| # | Invariant | `v5.0.0` Status | Partial Passing Sub-Evidence | Concrete Defect Found |
|---|---|---|---|---|
| 1 | Hit == miss (`FP16`/`BF16`/`FP8`) + real block sharing | **FAIL** | Standalone `NativeFP16DecoderRuntime` warm vs cold greedy `16/16` matched (`fp16`/`bf16`/`fp8_e4m3fn`) on `Qwen2.5-0.5B` | `ContinuousBatchScheduler` + `BlockRadixPrefixCache` hit gave `prefix_cache_saved_tokens=0` and all-zero `DynamicBlockPool` (`scheduler.py:484-578`) |
| 2 | Forced hash collision never shares; metadata validates tokens & offset | **FAIL** | Python `dict` equality blocked dict-key aliasing | `_BlockMeta` lacks `token_ids` and `pos_offset` fields; index uses $O(B^2)$ tuple copies |
| 3 | Position-offset correctness (`pos=0` never reused at `pos=16`) | **FAIL** | — | `RadixPrefixCache.match_prefix`/`insert` and `PrefixNamespace` lack `pos_offset` (`TypeError` / silent offset mismatch) |
| 4 | Reference counting (`N=3` live refs prevent reclamation) | **FAIL** | `DynamicBlockPool` standalone tracked `ref_count: 3->2->1->0` (`SHARED` -> `RECLAIMABLE`) | Active runtime `RadixPrefixCache` has zero pinning/refcounting and evicts live entries |
| 5 | Copy-on-write on shared block write | **FAIL** | — | `DynamicBlockPool.write_kv` (`native_kv_cache.py:1017-1050`) overwrites shared slots in-place, corrupting `seq_b`'s KV |
| 6 | Eviction under pressure preserves live refs & true LRU order | **FAIL** | `DynamicBlockPool` skips `SHARED` blocks during reclaim | `BlockRadixPrefixCache.match_blocks(..., req_id=None)` does not move `bid` in `pool._reclaimable_lru`, causing LRU eviction of MRU-hit block `U1` |
| 7 | Tenant & namespace isolation under concurrency | **FAIL** | `tenant_a` vs `tenant_b` string isolation blocked cross-tenant reuse | `ContinuousBatchScheduler` omits `**self.prefix_namespace_kwargs` on `block_pool` lines `489`/`620`, leaking `rev_a` blocks into `rev_b` (`2` false hits); `RadixPrefixCache`/`BlockRadixPrefixCache` lack `RLock` |
| 8 | Block-boundary alignment (mid-block & exact-boundary full blocks) | **FAIL** | — | `NativeFP16DecoderRuntime.prefill` (`:788`), `NativeModelRuntime.prefill` (`:1132`), and `BlockRadixPrefixCache.register_completed_blocks` (`:359`) clamp insert to `(len-1)//block_size`, dropping the 2nd full block of a 32-token prompt so a 40-token extension matches `16` instead of `32` |

## 3. File-by-File Code Audit

- [`cutile_forge/engine/radix_cache.py`](../cutile_forge/engine/radix_cache.py):
  - `RadixPrefixCache`: dense cloning (`clone()`), no `pos_offset`, no refcounting, no `RLock`, `_clear_tree_key` leaves orphan `_RadixNode` chains in `_roots`.
  - `BlockRadixPrefixCache`: stores `(ns, blk_idx, tuple(prompt_ids[:end]))` -> $O(B^2)$ integer tuple storage across blocks; `(len-1)//block_size` insert cutoff; `match_blocks(req_id=None)` misses `pool._reclaimable_lru.move_to_end(bid)`; lacks `RLock`.
- [`cutile_forge/runtime/native_kv_cache.py`](../cutile_forge/runtime/native_kv_cache.py):
  - `DynamicBlockPool`: `write_kv` lacks COW guard (`state == BlockState.SHARED or ref_count > 1 or prefix_key is not None`); `_BlockMeta` lacks `token_ids` and `pos_offset`; lacks `cow_events`, `blocks_shared`, `evictions_by_reason` telemetry. `NativePagedKVCache` uses contiguous batch slots separate from `DynamicBlockPool`.
- [`cutile_forge/engine/kv_cache.py`](../cutile_forge/engine/kv_cache.py):
  - `PagedKVCache`: single-request CPU/GPU LRU page store preserving per-token FP8 scales across offload/restore; no multi-request sharing, refcounts, COW, or `pos_offset`.
- [`cutile_forge/runtime/native_engine.py`](../cutile_forge/runtime/native_engine.py) & [`cutile_forge/runtime/native_fp16_engine.py`](../cutile_forge/runtime/native_fp16_engine.py):
  - Both support single-sequence (`bsz==1`) `RadixPrefixCache` only, clamp insert to `(seq_len-1)//block_size`, omit `pos_offset`, and dequantize FP8->FP16 on insert / re-quantize FP16->FP8 on hit (`append_and_get`).
- [`cutile_forge/engine/inference.py`](../cutile_forge/engine/inference.py):
  - `InferenceEngine.prefill` (`:343-410`) inserts unaligned token lengths verbatim into `RadixPrefixCache`.
- [`cutile_forge/server/scheduler.py`](../cutile_forge/server/scheduler.py):
  - `block_pool` path (`:463-520`, `:613-622`) does not map `shared_blks` or `pos_offset` to runtime KV, never writes KV to `DynamicBlockPool`, drops `**self.prefix_namespace_kwargs`, and `radix_cache` path (`:332-346`) re-quantizes FP8 cached tensors. Also `_worker_loop` (`:531`) requires callers passing `telemetry={}` to pre-populate `batches_executed`/`batch_size_*`/`queue_wait_ms_*` keys (observed during repro execution).
