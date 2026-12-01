# Phase 29 Design & Telemetry Specification (29B–29E)

- **Base Commit:** `d14ad846ba28441a384b4064a9c41a807ab99001` (`v5.0.0`)
- **29A Repro Commit:** `c5f60e025361819401244adecaf1730c67198b2e` ([`tests/test_phase29a_prefix_repros.py`](../tests/test_phase29a_prefix_repros.py))
- **Status at `STOP 1`:** Design only — NO runtime edits under `cutile_forge/` prior to `STOP 1` approval.

---

## 1. Work Package 29B: Shared Physical Prefix KV Blocks & Telemetry

### 1.1 Fixes Addressing 29A Invariants 1–8
1. **End-to-End Physical Block Sharing in `ContinuousBatchScheduler` & Native Runtimes (Invariant 1):**
   - When `ContinuousBatchScheduler` runs with `block_pool: DynamicBlockPool` + `prefix_cache: BlockRadixPrefixCache` (wired by default in serving creation when `enable_prefix_cache=True`), runtime prefill and decode operate on shared physical block tables backed by `DynamicBlockPool`:
     - On admission (`scheduler.py`), `brc.match_blocks(prompt_ids, req_id=req.req_key, tenant_id=req.tenant_id, **self.prefix_namespace_kwargs)` attaches `shared_blks` (`BlockState.SHARED`, `ref_count += 1`) covering `matched_len = len(shared_blks) * block_size` tokens (clamped `<= ((len(prompt_ids) - 1) // block_size) * block_size` on match so `>= 1` tail token runs prefill/logits).
     - `DynamicBlockPool` allocates only the missing private tail blocks (`rem_blks = need_blks - len(shared_blks)`), writes prefill suffix KV `[matched_len : seq_len]` into those private blocks at `pos_offset = matched_len`, and passes the combined `block_table` (`[shared_blks..., private_blks...]`) into native attention kernels (`fused_attention_gqa_decode_pos`, paged prefill kernel) — **zero KV tensor cloning on prefix hit**.
   - **Exact FP8 preservation (no FP8->FP16->FP8 drift):** Shared physical blocks in `DynamicBlockPool` store raw `float8_e4m3fn` payloads + per-token `float32` `k_scales`/`v_scales` directly in GPU HBM; `RadixPrefixCache` snapshot fallback stores raw storage `dtype` tensors + `(k_scales, v_scales)` tuples so `hit` equals `cold` bit-for-bit across `fp16`, `bf16`, and `fp8_e4m3fn`.
2. **$O(1)$-per-Block Chained Radix Index & Collision Proof (Invariant 2):**
   - Replace `(ns, blk_idx, tuple(prompt_ids[:end]))` full-prefix keys in `BlockRadixPrefixCache` (which consumed $O(B^2)$ integer tuple memory) with a chained block-node tree:
     - Key each cached block by `(ns, parent_block_hash_or_id, block_tokens_16, pos_offset)` using a fixed-width `uint64`/SHA-256 chain hash plus **exact equality check** of both canonical `BlockMeta.token_ids: tuple[int, ...]` (16 ints) and `BlockMeta.pos_offset: int` stored directly on `_BlockMeta`.
     -Forced hash collisions can never share a block because hit verification explicitly asserts `meta.token_ids == block_toks and meta.pos_offset == blk_idx * block_size and meta.namespace == ns`.
     - On eviction/invalidation, prune empty parent radix nodes bottom-up so index memory returns to 0 bytes cleanly (also prune empty `_RadixNode` chains in `RadixPrefixCache._clear_tree_key`).
3. **Position-Offset Keying (`pos_offset`) Across Cache APIs (Invariant 3):**
   - Add explicit `pos_offset: int = 0` to `PrefixNamespace` / lookup keys in `RadixPrefixCache` (`match_prefix` / `insert` / `acquire_ref` / `release_ref`) and `BlockRadixPrefixCache` (`pos_offset = blk_idx * block_size`). Prefixes cached at offset `P0` never match queries at `P1 != P0`.
4. **Live-Sequence Reference Counting & `RadixPrefixCache` Pinning (Invariant 4):**
   - `DynamicBlockPool` keeps strict per-owner reference sets (`owners: set[str | int]`, `ref_count == len(owners)`).
   - Add `acquire_ref(entry_key, holder_id)` / `release_ref(entry_key, holder_id)` (`pin_count`) to `RadixPrefixCache` so live sequences cannot have an in-use prefix entry evicted under `max_entries` pressure.
5. **Copy-on-Write (`COW`) in `DynamicBlockPool.write_kv` (Invariant 5):**
   - Before writing tokens into logical block `log_idx -> bid`: if `meta.state == BlockState.SHARED or meta.ref_count > 1 or meta.prefix_key is not None`:
     1. Atomically allocate 1 fresh private `OWNED` block `new_bid = self.alloc_blocks_single(req_id)` (preserving existing slots `[0..block_size)` by copying `k_pools`/`v_pools` + `k_scales`/`v_scales` from `bid` to `new_bid` on the active CUDA stream for `[l_idx = 0..num_layers-1]`).
     2. Decrement `bid`'s `owners`/`ref_count` (moving `bid` back to `RECLAIMABLE` if `ref_count == 0` and still prefix-indexed).
     3. Update `_req_blocks[req_id][log_idx] = new_bid`, increment `self.cow_events += 1`, and perform the write into `new_bid`.
6. **Synchronized LRU & Eviction Policy (Invariant 6):**
   - Add `pool.touch_reclaimable(bid)` inside `BlockRadixPrefixCache.match_blocks` (both `req_id is None` probe hits and `req_id is not None` attach hits) so `pool._reclaimable_lru.move_to_end(bid)` stays strictly synchronized with `_block_map`. Live blocks (`state == BlockState.SHARED` or `OWNED`, `ref_count > 0`) are never in `_reclaimable_lru`.
   - Record every eviction in `evictions_by_reason`: `{"capacity_pressure": int, "namespace_invalidation": int, "sliding_window_expiry": int, "admin_clear": int}`.
7. **Concurrent Tenant & Namespace Isolation + Missing `setdefault` Fix (Invariant 7):**
   - Guard all mutations/lookups in `RadixPrefixCache` and `BlockRadixPrefixCache` with `threading.RLock`.
   - Pass `**self.prefix_namespace_kwargs` on every `BlockRadixPrefixCache.match_blocks` and `register_completed_blocks` call inside `ContinuousBatchScheduler`.
   - Ensure `ContinuousBatchScheduler.__init__` initializes all telemetry keys (`batches_executed`, `batch_size_sum`, `batch_size_max`, `queue_wait_ms_sum`, `queue_wait_ms_max`, plus all 29B prefix telemetry keys) via `setdefault`.
8. **Uniform Full-Block Boundary Rule (Invariant 8):**
   - **INSERT rule:** Register every **completed full block** `[0 .. (seq_len // block_size) * block_size)` (so `len=23 -> 16` tokens / 1 block, and exact multiple `len=32 -> 32` tokens / 2 full blocks). Incomplete trailing tokens `[aligned..seq_len)` stay private to the owning request's tail block.
   - **MATCH rule:** Match longest contiguous completed prefix blocks up to `((seq_len - 1) // block_size) * block_size` so every hit leaves `>= 1` uncached tail token to run prefill + emit next-token logits cleanly (`P32` after `P32` hits `16` tokens, while `P40 = P32 + 8` after `P32` hits all `32` tokens!). Update `InferenceEngine.prefill` to enforce the same full-block rule when `block_size > 1`.

### 1.2 Telemetry Schema (`/metrics`, `/metrics/prometheus`, & Workload Reports)
Exposed under `telemetry["prefix_cache"]` AND top-level keys in `/metrics` and `/metrics/prometheus`:
- `hit_count`: integer count of requests matching `>= 1` prefix block/tokens (`alias: prefix_cache_hits`)
- `miss_count`: integer count of cacheable lookups matching `0` prefix tokens (`alias: prefix_cache_misses`)
- `hit_tokens`: total matched prefix tokens reused across requests (`alias: prefix_cache_saved_tokens`)
- `blocks_shared`: cumulative & active physical prefix blocks shared across requests (`blocks_shared_total`, `blocks_shared_active`)
- `cow_events`: count of Copy-on-Write block bifurcations triggered by `DynamicBlockPool.write_kv`
- `evictions_by_reason`: `{"capacity_pressure": int, "namespace_invalidation": int, "sliding_window_expiry": int, "admin_clear": int}`
- `bytes_saved`: cumulative KV bytes avoided/reused (`hit_tokens * num_layers * bytes_per_token_per_layer`, where `bytes_per_token_per_layer` accounts for storage dtype + FP8 scales)
- `index_overhead_bytes_total` & `index_bytes_per_cached_block`: exact recursive host memory footprint of the prefix-index Python objects (`_nodes`, `_by_block_id`, lookup dicts, tuple/dataclass metadata via recursive object graph walk excluding PyTorch CUDA tensors) divided by `max(1, cached_blocks_count)`.

---

## 2. Work Package 29C: Chunked Prefill with Decode-Aware Scheduling

### 2.1 Scheduler Design inside `ContinuousBatchScheduler`
Existing Phase 25 chunked prefill (`NativeFP16DecoderRuntime.prefill` / `NativeModelRuntime.prefill`) only runs synchronously inside single-request prefill when `seq_len > 8192`, blocking the scheduler worker loop for the entire prefill duration and starving active decodes on long prompts (`1K–8K` too!). Phase 29C moves chunked prefill **inside `ContinuousBatchScheduler._worker_loop`** driven by the per-iteration token budget:
- **Configuration parameters on `ContinuousBatchScheduler`:**
  - `enable_chunked_prefill: bool = False` (opt-in / enabled cleanly via server & scheduler config)
  - `prefill_chunk_size: int = 256` (configurable chunk size, tested across both block-aligned e.g. `64, 256` and block-splitting e.g. `24, 50` values)
  - `max_num_batched_tokens: int = 512` (per-iteration token budget across active decodes + prefill chunks)
- **Strict Decode-First Per-Iteration Dispatch:**
  In every iteration of `_worker_loop`:
  1. **Active Decode Phase FIRST:** Collect all active decoding slots (`D = len(decode_list)` tokens, 1 token per decoding request). Run **1 decode step** (never multi-step chaining when chunked prefills are active/pending, so long prefills cannot starve decodes!) using CUDA Graph buckets (`graph_fallback_count == 0`). Deduct `D` from `max_num_batched_tokens`.
  2. **Prefill-Chunk Budget Allocation:** Compute `chunk_budget = max(0, self.max_num_batched_tokens - D)` (if no pending/in-flight decode slots exist, full `max_num_batched_tokens` is available; if `D >= max_num_batched_tokens` and an in-flight chunked request needs forward progress once decodes clear or via minimum guarantee `min(prefill_chunk_size, remaining)` when `D < max_batch_size`, document exact tie-break so FIFO queued requests meet the fairness bound without unbounded starvation).
  3. **FIFO In-Flight Chunking State:** Maintain `_prefill_queue` of admitted slots whose uncached suffix `[pos_offset : len(prompt_ids)]` is still incomplete (`prefill_cursor < len(prompt_ids)`). Allocate `step_len = min(prefill_chunk_size, remaining_budget, len(prompt_ids) - prefill_cursor)` and invoke `runtime.prefill_into_slots([sid], chunk_t, pos_offset=prefill_cursor, emit_next_token=(end == len(prompt_ids)))`. Only when `end == len(prompt_ids)` does the request register completed prefix blocks, emit `tok0` (`TTFT`), and transition into `_active` decoding!
  4. **CUDA Graph Bucketing & Fallback Audit:** Decode steps keep static padded batch-bucket workspaces `(1, 2, 4, 8, 16, 32, 64)` and context buckets so `decode_slots_step` runs inside captured CUDA Graphs with **`graph_fallback_count == 0`** during chunked prefill interleaving; chunk prefill executes `attention_gqa_kernel` / native kernels supporting arbitrary `s_q = step_len` and `s_kv = end` (`kv_offset = prefill_cursor`) without falling back or invalidating decode graphs.

### 2.2 Mandatory 29C Pre-Implementation Repros (Committed Before 29C Code)
1. **Parity (block-splitting & block-aligned):** Chunked prefill (`chunk_size` in `[24, 50, 64, 256]`) matches unchunked prefill (`chunk_size=0`) token-for-token (`0` mismatches) and final logits (`cosine >= 0.9999`, `max_abs_diff <= 0.05`) on held-out prompts.
2. **CUDA Graph Fallback = 0:** Mixed decode + chunked-prefill execution triggers `0` `graph_fallback_count` increments (`0` unexpected recaptures/eager fallbacks).
3. **Decode ITL Non-Starvation:** With active decodes running concurrently alongside a long (`2048`-token) prefill, active-decode `ITL p99 <= 20.0 ms` under chunked prefill (failing on current `v5.0.0` where unchunked 2048 prefill blocks all active decodes in the single worker thread!).
4. **Fairness Queue Wait Bound:** Under `phase29/workloads/mixed_length_trace.json`, no queued request exceeds `queue_wait_max_ms <= 2000.0 ms`.

---

## 3. Work Package 29D: GQA-Aware Attention & KV Layout

### 3.1 Code & Real-Checkpoint `config.json` GQA Audit
- **Kernel Handling (`v5.0.0` baseline):** Audited [`cutile_forge/kernels/attention_gqa.py`](../cutile_forge/kernels/attention_gqa.py):
  - `attention_gqa_kernel` (prefill, lines 12–112): grid `(ct.cdiv(s_q, bq), bsz * H_q, 1)`, indexes KV head via `bh_kv = bh_q // gqa_ratio`, loads `(1, bk, D)` per query CTA. **Each KV head tile is loaded `gqa_ratio` independent times** across query heads sharing that KV head.
  - `flash_decoding_split_kv_kernel` (long decode `s_q == 1, s_kv >= 2048`, lines 115–252): grid `(eff_splits, bsz * H_q, 1)`, indexes `bh_kv = bh_q // gqa_ratio`. Again loads each KV + FP8 scale tile **`gqa_ratio` times**.
  - `attention_gqa_decode_pos_kernel` (CUDA Graph paged decode, lines 429–594): grid `(1, bsz * H_q, 1)`, indexes `bh_kv = bh_q // gqa_ratio`, `kv_h = bh_kv % H_kv`, `pool_bh = kv_h if is_shared_pool else bh_kv`. Again **loads `k_ptr` and `v_ptr` tiles `gqa_ratio` times**, AND uses `bq = 16` where **rows `1..15` of the Q tile are zeros (`15/16 = 93.75%` wasted MMA rows)**!
- **Real-Checkpoint GQA Group Sizes (`config.json` Verified):**

| Model / Family | Role | `H_q` | `H_kv` | `gqa_ratio` | `head_dim` | `sliding_window` |
|---|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B` | Regress + External Baseline | 14 | 2 | **7 (odd non-pow2)** | 64 | 32768 |
| `HuggingFaceTB/SmolVLM-256M-Instruct` | Phase 26 VLM text | 9 | 3 | **3 (odd non-pow2)** | 64 | None |
| `unsloth/gemma-2b-it` | Phase 26 Decoder | 8 | 1 | **8 (MQA)** | 256 | None |
| `Mistral-7B-v0.1-GPTQ` | Regress + Phase 26 | 32 | 8 | **4** | 128 | 4096 |
| `Mixtral-8x7B-4bit` | Regress + MoE | 32 | 8 | **4** | 128 | 4096 |
| `unsloth/Llama-3.2-1B-Instruct` | Phase 26 Decoder | 32 | 8 | **4** | 64 | None |
| `Llama-2-70B-4bit` | Regress + Large | 64 | 8 | **8** | 128 | None |
| `llava-hf/llava-1.5-7b-hf` (text) | Regress + VLM | 32 | 32 | **1 (MHA)** | 128 | None |
| `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | Phase 26 MoE | 16 | 16 | **1 (MHA)** | 128 | 32768 |
| `estrogen/DeepSeekMoE-3B` | Phase 26 MoE | 10 | 10 | **1 (MHA)** | 128 | None |
| `microsoft/Phi-3-mini-4k-instruct` | Phase 26 Decoder | 32 | 32 | **1 (MHA)** | 96 | 2047 |
| `microsoft/phi-1_5` | Phase 26 Decoder | 32 | 32 | **1 (MHA)** | 64 | None |
| Vision / Audio / Diffusion (`CLIP`, `SigLIP`, `ViT`, `DiT`, `PixArt`, `Whisper`, `S2T`) | Phase 26 & Regress | 4–16 | 4–16 | **1 (MHA)** | 64–72 | None |

### 3.2 Proposed GQA-Grouped Decode Design & Acceptance Gate
- Launch `attention_gqa_grouped_decode_pos_kernel` over **`(1, bsz * H_kv, 1)`** (or split-K over `H_kv`) instead of `(1, bsz * H_q, 1)`:
  - Each CTA loads all `G = gqa_ratio` query heads sharing KV head `(b_idx, kv_h)` into rows `0..G-1` of a padded `(pad_g, d_head)` Q tile (`pad_g = max(16, next_pow2(G))`, handling `G = 1, 3, 4, 7, 8` natively with zero special cases), computes QK^T and PV against a **single load per KV tile**, and stores only rows `0..G-1` (`h_idx < G`).
  - Theoretical KV HBM traffic drops by **`gqa_ratio ×`** (`7×` for `Qwen2.5-0.5B`, `3×` for `SmolVLM-256M`, `4×` for `Mistral-7B`/`Llama-3.2-1B`, `8×` for `Gemma-2B`/`Llama-2-70B`).
  - Measure KV bytes read per decode step (analytical + Nsight/profiler or kernel-launch byte counter) and decode tok/s across batch sizes `1, 4, 16, 64`. Accept **only** if parity passes against a head-expanded FP64/FP16 reference on ALL group sizes `{1, 3, 4, 7, 8}` AND measured decode throughput or KV bytes read improves on real checkpoints.

---

## 4. Work Package 29E: Exact-Only Sparse Execution

### 4.1 Mathematical Zero-Contribution Proof & Kernel Design
- Strictly **exact** block skipping (zero weight sparsity, zero approximate top-k/magnitude dropping):
  1. **Tighter Causal Upper Bound in `attention_gqa_kernel`:** Currently `max_k = min(s_kv, (q_tile_idx + 1) * bq + kv_offset)` skips strictly upper-triangular blocks (`k_pos > q_pos` where causal mask is identically `0` after softmax `-inf`). Ensure chunked prefill passes exact `kv_offset = start_pos` so prefix chunks skip all suffix tiles mathematically guaranteed above the causal diagonal, AND verify edge tiles near `q_tile_idx` when `s_q < bq` (`max_k = min(s_kv, kv_offset + min(s_q, (q_tile_idx + 1) * bq))`).
  2. **Exact Sliding-Window Lower Bound Across Decode & Prefill:** When `sliding_window = W > 0` (e.g., `Mistral-7B` `W = 4096`, `Phi-3-mini` `W = 2047`), any key position `k < cur_pos - W + 1` has attention mask `-inf -> exp(-inf) = 0.0`, so every KV tile with `(kv_tile + 1) * bk - 1 <= cur_pos - W` contributes **exact zero (`0.0`)** to both softmax normalizer `l_i` and weighted value `acc`. Skipping `0 .. base_tile - 1` (`start_tile = min_k // bk`) yields bitwise-identical (or IEEE `-inf` masking identical within existing gate) attention outputs while bounding work to `W` tokens at `4K, 16K, 32K`!
  3. **Audit `-1.0e9` vs `-inf` under empty-tile / large magnitude:** Audit `-1.0e9` vs `-float("inf")` masking so skipped out-of-window tiles truly contribute exact zero (`0.0`).
  4. **Benchmark Plan:** Compare dense (`sliding_window=0` / full causal) vs exact-sparse kernels at Phase 25 contexts **`4K, 16K, 32K`** on real `Mistral-7B-GPTQ` (`W=4096`) & `Qwen2.5-0.5B` with `n_runs` and `95% CI`s.
