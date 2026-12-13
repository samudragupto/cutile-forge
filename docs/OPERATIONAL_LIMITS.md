# Operational Limits, Known Failure Modes & Unsupported Configurations (`CuTileForge v5.2.0`)

All limits below trace directly to verified artifacts under [`benchmarks/validation_artifacts/`](../benchmarks/validation_artifacts/). Metrics are reported strictly with provenance labels; unvalidated or hardware-blocked targets are explicitly excluded from verified claims.

---

## 1. Strict Numerical & 256-Token Greedy Parity Limits

Even when all transformer/encoder operators execute natively on CuTile FP16 (`0` PyTorch compute fallbacks and cosine similarity $\ge 0.999979$), FP16 accumulation ordering across 24–80 layers causes strict tolerance misses relative to upstream PyTorch/HF/Diffusers FP16/FP32 references (unchanged full regression on `v4.2.0` `8a111dc`: **`3 PASS / 5 FAIL`** in [`v4.2.0/regress_full/regress_full.json`](../benchmarks/validation_artifacts/v4.2.0/regress_full/regress_full.json), with `Mistral-7B`, `LLaVA-1.5`, and `DiT-XL/2` `PASS`; see also [`v4.1.0 regress_full.json`](../benchmarks/validation_artifacts/v4.1.0/phase25_regression/regress_full.json)):

| Model / Architecture | Artifact | Measured Difference | Strict Gate Miss / Status |
|---|---|---|---|
| `Mistral-7B-v0.1-GPTQ` (32L) | `v4.1.0/phase25_regression/regress_full.json` | `cos=1.000000`, `ppl=5.1475 vs 5.1473`, `max_diff=0.0244` | **`PASS`** (`greedy=5/5`, `100.0%` tokens) |
| `Qwen/Qwen2.5-0.5B` (24L) | `v4.1.0/phase25_regression/regress_full.json` | `cos=0.999997`, `ppl=12.938 vs 12.941`, `max_diff=0.0366` | `greedy=4/5` prompts (`99.9%` tokens, uncached executor) |
| `Mixtral-8x7B-GPTQ` (32L) | `v4.1.0/phase25_regression/regress_full.json` | `cos=0.999996`, `ppl=4.342 vs 4.343`, `max_diff=0.0664` | `greedy=3/5` prompts (`99.8%` tokens; top-k router ties) |
| `Llama-2-70B-GPTQ` (80L PCIe) | `v4.1.0/phase25_regression/regress_full.json` | `cos=0.999998`, `ppl=4.815 vs 4.814`, `max_diff=0.0254` | `greedy=4/5` prompts (`99.9%` tokens over 256 tok) |
| `SigLIP ViT-B/16` (12L) | `v4.1.0/phase25_regression/regress_full.json` | `emb_cos_sim=0.999979` | `max_abs_diff=0.1250` (gate `< 0.05`) |
| `Whisper-Tiny` Encoder (4L) | `v4.1.0/phase25_regression/regress_full.json` | `emb_cos_sim=0.999996` | `max_abs_diff=0.3135` (gate `< 0.1`) |
| `DiT-XL/2-256` (28L Diffusion) | `v4.1.0/phase25_regression/regress_full.json` | `cos=0.999999`, `max_abs_diff=0.0044` | **`PASS`** |

Additionally, in multi-layer FP16 MoE models (`deepseek_moe`), near-tied router logits (`~3.7e-5` difference, smaller than FP16 machine epsilon `9.77e-4`) can flip top-k expert selection on individual tokens between PyTorch FP32 reference and native CuTile FP16 execution.

---

## 2. Context-Length & Sliding-Window Attention Limits

Source: [`benchmarks/validation_artifacts/v3.1.0/phase14c_long_context/manifest.json`](../benchmarks/validation_artifacts/v3.1.0/phase14c_long_context/manifest.json).

- **64K context (`65,536` tokens) on `Mistral-7B-v0.1`:** **`UNSUPPORTED`** (and explicitly rejected with `ValueError` in `NativeModelRuntime` / `HTTP 400`). Exceeds `max_position_embeddings=32768`; similarly `Qwen/Qwen2.5-0.5B` (`32,768`) passes `32K` (`prompt=32,760`, `decode_appended=8`, `max_abs_position=32,767`) and rejects `64K`/`128K` with `ValueError`. By contrast, `unsloth/Llama-3.2-1B-Instruct` (`max_position_embeddings=131,072`, Llama-3 scaled RoPE) executes **32K, 64K, and 128K** (`prompt_tokens=131,064`, `decode_tokens_appended=8`, `max_abs_position=131,071`, `8,016.9 MB` peak VRAM) via chunked prefill + bucketed CUDA Graphs on a single RTX 5090 and rejects over-limit init, prefill, and cached decode (both CUDA Graph and eager) at `131,072` and smaller configured `max_seq_len` caps (`v4.1.0/phase25_qual/long_context.json`).
- **Context `8,192`–`32,768` on `Mistral-7B-v0.1-GPTQ` (`sliding_window=4096`):** Memory, KV paging (`0` evictions), `DynamicBlockPool` sliding-window reclamation (`prompt=32,760`, `decode_appended=8`, `max_abs_position=32,767`, `4,177.62 ms` prefill, `131.33 tok/s` decode, `9,023.0 MB` peak VRAM in `v4.1.0`), and cached-decode limit checks complete cleanly up to `32,768` tokens, **but** note historical `Phase 14` global perplexity drift above `8K` under unclipped reference mismatch (`tail_ppl=602.0` at 8K FP16, `9,572` at 16K, `12,157` at 32K vs `1.0118` at 4K).
- **Large MoE single-GPU long-context ceiling (`Mixtral-8x7B-GPTQ`):** **`UNVALIDATED`**. Only standard short-prompt (`<= 4096`) decode and P2 replay paths are validated on a single 32 GB RTX 5090 (`24 GB` weights leave tight KV headroom); any arithmetic ceiling estimate is explicitly unvalidated, and bursts exceeding configured `gpu_budget_bytes` raise `KVCapacityError` (`HTTP 503`).
- **80-layer `Llama-2-70B-GPTQ` on 32 GB RTX 5090:** Requires Stage -1 PCIe streaming (`55` layers HBM + `25` layers pinned DDR5), limiting single-stream decode to `3.88–3.89 tok/s` (`v3.5.0/phase18_regression/regress_full.json`).

---

## 3. Quantization & Format Support Limits

Source: [`benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json`](../benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json).

- **`GGUF Q5_0` tensors (`UNSUPPORTED`):** Loading mixed-quantization GGUF files containing `Q5_0` tensors (such as `Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)` on tensor `blk.0.attn_q.weight`) fails with:
  `GGML tensor type 'Q5_0' has no native CuTile kernel`.
  Verified GGUF types: `Q4_0`, `Q8_0`, `Q6_K`, and pure `Q4_K_M` (`TheBloke/Mistral-7B-v0.1-GGUF`).
- **Real MoE checkpoints (`v4.2.0`):** Both `estrogen/DeepSeekMoE-3B` (`use_mla=False`, `64` routed + `2` shared experts) and `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` (`60` routed experts + `shared_expert_gate`) are verified on real checkpoints (`cos=0.999890` vs composed `Llama+DeepseekV2Moe` ref and `cos=0.999374` vs CPU `Qwen2MoeForCausalLM` BF16 ref, `0` host syncs, `0` forbidden ATen compute ops), superseding the historical `v3.5.0` `SYNTHETIC-ONLY` limitation. (`DeepSeekMoE-3B` uses `"use_mla": false, "kv_lora_rank": null` which built-in `transformers` `DeepseekV2Config` rejects on `AutoConfig`, so `extract_deepseek_moe_checkpoint` loads its safetensors directly under `ArchitectureConfigContract`.)

---

## 4. Runtime Execution Path & Throughput Deficits

Source: [`docs/EXTERNAL_ENGINE_COMPARISON.md`](EXTERNAL_ENGINE_COMPARISON.md).

- **`UnifiedModelExecutor` has no persistent KV-cache or CUDA Graph decode loop:** For unquantized FP16 small decoders (`Qwen/Qwen2.5-0.5B`), `UnifiedModelExecutor` recomputes full sequences on each decode token (`92.7 tok/s`), losing substantially to `SGLang`, `vLLM`, and even eager `HF Transformers`.
- **`Mistral-7B-v0.1-GPTQ` vs `SGLang`:** On single and batched decode (`C=1/4/16`), `SGLang` achieves higher throughput and lower ITL than `NativeModelRuntime` (`v3.6.0/phase20_external_engines/manifest.json`). CuTileForge's advantage on this checkpoint is native `desc_act=True` GPTQ support (where `vLLM==0.34.0` raises a `VllmConfig` `ValidationError`) and lower static VRAM footprint (`~8.6 GB` allocated vs `~18.5 GB` static allocation).
- **Phase 16 `http_nonstream` `C=64` Throughput Gate (`FAIL`):** Under strict Rule 1 (`>= 85%` of in-process batched throughput), the 3-run median for non-streaming HTTP at `C=64` (`2,519.59 tok/s`, `84.99%` of in-process, `v3.3.0/phase16_optimized/manifest.json`) is **`FAIL`**; the single run-0 measurement (`85.02%`) does not override the 3-run median. Streaming SSE `C=64` passes at `90.98%` (`2,697.14 tok/s`).

---

## 5. Hardware, Distribution, Security & Container Limits

- **RTX 4060 Laptop (`sm_89`, 8 GB):** **`UNVALIDATED`**. One-command runner [`scripts/run_laptop_4060.sh`](../scripts/run_laptop_4060.sh) and `cutile-forge import-hardware-report` exist, but real 4060 hardware execution was deferred.
- **Physical Multi-GPU, NCCL & Distributed Paged KV:** **`BLOCKED: hardware`**. This workstation has 1 physical GPU (`nvidia-smi -L` -> `GPU 0: NVIDIA GeForce RTX 5090`). Loopback `LoopbackCommTransport` tests establish mathematical sharding equivalence **only** (`SIMULATED`) and cannot measure inter-GPU bandwidth or scaling.
- **Independent Reproduction:** **`PENDING_INDEPENDENT_RUN`** (`benchmarks/repro_kit/expected_ranges.json` has not yet been executed by an operator other than the agent).
- **Local Container Daemon Check:** **`BLOCKED`** (`no sudo` / user not in `docker` group: `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`). GHCR image builds run via [`.github/workflows/docker.yml`](../.github/workflows/docker.yml) on GitHub runners instead.
- **HTTP Serving, Tenant Isolation & Prefix Reuse Boundaries:** Cross-request HTTP prefix caching requires trusted server-side per-tenant identity via `tenant_api_keys` / `--tenant-api-key TENANT=KEY` (`hmac.compare_digest` bearer-token verification); client-supplied `X-Tenant-ID`/`X-User-ID` headers are ignored (`0` cross-tenant spoof hits verified in `v4.1.0/phase25_qual/serving_tenant_and_reclaim_audit.json`). When trusted per-tenant server identity is unavailable (`api_key=None` or single shared `api_key`), cross-request prefix reuse is **disabled by default** on HTTP endpoints. `/v1/chat/completions` returns `Connection: close` for `127.0.0.1` loopback C=64 throughput (`88.79%` = `2,930.15 tok/s` in `v4.2.0`; reverse-proxy/TLS behavior not measured here), while `/health` and `/metrics` remain keep-alive. Excessive prompts/context raise `HTTP 400`, schema errors `HTTP 422`, excess concurrency `HTTP 429`, and KV pool exhaustion `HTTP 503`.

---

## 6. Phase 26 Architecture Contracts & Execution Boundaries (`v4.2.0`)

Source: [`benchmarks/validation_artifacts/v4.2.0/unresolved_paths.md`](../benchmarks/validation_artifacts/v4.2.0/unresolved_paths.md).

- **Explicit Rejections (`UnsupportedArchitectureFeatureError`):** DeepSeek MLA (`use_mla=True`), `gemma2`/`gemma3` logit/attention soft-capping and interleaved SWA, `trust_remote_code=True`, multi-GPU configs (`world_size > 1`), and unknown `model_type` or activation functions fail explicitly rather than falling back to ATen compute ops.
- **CUDA Graph vs. Eager Native Execution Scope:** Bucketed CUDA Graph capture/replay is scoped to dense pre-RMSNorm gated-MLP FP16 decoders in `NativeFP16DecoderRuntime` (`Llama`, `Qwen2`, `Gemma`, `Phi-3`) and GPTQ `Mistral-7B` in `NativeModelRuntime`. `Phi-1.5` (`parallel_residual=True`, `LayerNorm`, `rotary_dim=32`), MoE (`Mixtral`, `DeepSeekMoE`, `Qwen2Moe`), Vision, Audio Seq2Seq, Multimodal, and Diffusion models execute eagerly through native CuTile kernels via `UnifiedModelExecutor` / `AudioSeq2SeqExecutor`.
- **Diffusion Pipeline Boundary:** On `DiT-XL-2-256` and `PixArt-Sigma-XL-2-256`, only the denoiser transformer forward runs natively in CuTile; CFG linear blending and `DDIMScheduler` multi-step noise updates run in host/PyTorch, and VAE / PixArt T5 encoders are excluded.

---

## 7. Phase 28 Single-GPU Platform Boundaries (`v5.0.0`)

Source: [`benchmarks/validation_artifacts/v5.0.0/PHASE28_PLATFORM_REPORT.md`](../benchmarks/validation_artifacts/v5.0.0/PHASE28_PLATFORM_REPORT.md).

- **Single-GPU Co-Hosting Budget:** Multi-model serving via `ModelLifecycleManager` enforces `vram_budget_mb` (validated at `<= 16,384 MB` with `mistral-7b-4bit` + `qwen2.5-0.5b` at `7,938.21 MB` allocated / `8,260.72 MB` peak) and raises `KVCapacityError` (`HTTP 503`) before exceeding budget or silently changing KV/weight precision. Models share one `gpu_lock` across per-model schedulers so concurrent single-GPU workloads serialize safely without CUDA Graph contention.
- **Model Administration Protection (`/v1/admin/models/{load,unload,swap}`):** Disabled by default (`admin_api_key=None` → `HTTP 403` `admin_disabled`, even if inference `api_key` or `tenant_api_keys` are configured). Enabling `--admin-api-key` requires that distinct operator token (`HTTP 401` on missing credentials, `HTTP 403` on client/tenant/wrong tokens with `0` state mutations).
- **Timeout, Queue Depth & Client Error Mapping:** Unknown model IDs return `HTTP 404`, unsupported OpenAI parameters (such as `n > 1`) return `HTTP 400`, pydantic schema mismatches return `HTTP 422`, unauthorized bearer tokens return `HTTP 401`, forbidden/disabled admin actions return `HTTP 403`, scheduler queue/concurrency limits return `HTTP 429`, KV exhaustion/draining models return `HTTP 503`, and requests exceeding `request_timeout_s` cancel cleanly (`cancel_event.set()`, `0` leaked slots/blocks) and return `HTTP 504`.
- **Single-GPU Horizontal Scaling Boundary:** Distributed multi-GPU execution (Phase 27) remains `BLOCKED: hardware`. Scaling across multiple GPUs or hosts requires stateless load-balanced single-GPU replicas without shared radix KV state or NCCL coordination ([`SINGLE_GPU_DEPLOYMENT.md`](SINGLE_GPU_DEPLOYMENT.md)).
- **Container Deployment Status (`UNVALIDATED`):** `Dockerfile` and `docker-compose.yml` exist in-tree, **but live container GPU execution remains `UNVALIDATED`** (`BLOCKED` on the RTX 5090 host due to `/var/run/docker.sock` permission denial and no authorized rootless/GPU container runtime). Neither wheel smoke testing nor CI image publication establishes live container runtime support.

---

## 8. Phase 29 Memory, Scheduling, GQA Dispatch & Precision Boundaries (`v5.1.0`)

- **No runtime opt-out flag (`attention_gqa_grouped_decode_pos_kernel`) in `v5.1.0` (superseded by Phase 30 B2 below):** In `v5.1.0`, `fused_attention_gqa_decode_pos` had no runtime opt-out flag. Grouped dispatch is a deterministic CTA remapping for `1 < G <= 16` verified at `>= 0.99999` head-expanded parity with zero numerical shift on `Mistral-7B`.
- **`fp8_e4m3fn` KV 256-token autoregressive generation (`FAIL / UNVERIFIED` in `v5.1.0`, updated by Phase 30 A1 below):** Under the 29G `5 x 256` held-out parity gate on `Qwen/Qwen2.5-0.5B` ([`heldout_5x256_per_format.md`](../phase29/29g_eval/heldout_5x256_per_format.md)), `fp8_e4m3fn` KV fails (`80/1280` mismatches, min prefill cos `0.99978`, max abs diff `0.266`), concentrated on `hel_0_mid_53` after token 64 in both partial-hit (`40`) and identical-hit (`40`) modes (`fp16` and `bf16` pass `0/1280`). Because divergence appears across both cached and uncached paths, it implicates FP8 quantization error accumulation over long decode rather than prefix-cache reuse. `fp8_e4m3fn` KV is **correctness-verified for short sequences (16–64 tokens)** and **unverified for 256-token autoregressive generation**; FP8 KV throughput delta was also unmeasured in `29D`.
- **Additional `29D`/`29C`/`29E` operational boundaries:** Split-K decode (`flash_decoding_split_kv_kernel`) and prefill (`attention_gqa_kernel`) continue to load KV once per query head; `G > 16` fallback on `fused_attention_gqa_decode_pos` was untested in `v5.1.0` (synthetic `G = 32` parity and dispatch verified in Phase 30 B2 below; real checkpoints with `G > 16` remain untested); `Gemma-2B` is evaluated at the kernel and Phase 26 levels and is not in the 8-model strict regression suite; `enable_chunked_prefill` defaults to `false` (enabling it reduces active-decode ITL p99 `-56.39%` at `+124.73%` TTFT p99 cost under `256/512`, or `-53.89%` ITL p99 at `+47.89%` TTFT p99 under `512/2048` in Phase 30 B1); and exact sparse execution (`29E`) is evaluated in Phase 30 B3 below. See [`29F_QUALIFICATION_DASHBOARD.md`](../phase29/29F_QUALIFICATION_DASHBOARD.md) (frozen `v5.1.0`) and [`PHASE30_QUALIFICATION_DASHBOARD.md`](../phase30/PHASE30_QUALIFICATION_DASHBOARD.md) (`v5.2.0` candidate).

---

## 9. Phase 30 A1 FP8 E4M3 KV Storage & Parity Boundaries (`phase30-v5.2.0`)

Source: [`phase30/A1_fp8_kv_parity.md`](../phase30/A1_fp8_kv_parity.md) (`58173a2`).

- **Why per-block FP8 scaling was not chosen (design decision):** In `DynamicBlockPool`, per-(head, token) FP8 scaling (`(1, H_kv, total_slots)` FP32 scales: `272.0 B/tok` Qwen2.5-0.5B, `2,112.0 B/tok` Mistral-7B) was selected instead of per-block scaling (`256.5` / `2,048.5 B/tok`). When a subsequent decode step appends a new token into a partially populated prefix-cached block, per-block scaling would require updating the block's single shared FP32 scale and rescaling previously written tokens in place—corrupting other concurrent sequences sharing that block. Per-(head, token) avoids this mutation/rescaling hazard because each token carries its own independent scale per KV head, while `NativePagedKVCache` keeps 2D per-token scales (`2,056.0 B/tok` on `H_kv=8, D=128`).
- **FP8 E4M3 KV vs FP16 KV numerical divergence:** With per-(head, token) scaling, `fp8_e4m3fn` KV passes the `5 × 256` cached-vs-uncached self-consistency gate (`0/2560` mismatches across partial and identical hits on `Qwen/Qwen2.5-0.5B`). However, **FP8 E4M3 KV produces `253/1280` token mismatches vs FP16 KV on one of five held-out prompts (`hel_0_mid_53`) at 256 tokens** (`0/256` on the other four prompts).
- **FP8 E4M3 KV decode throughput vs VRAM tradeoff (`B=16, S_kv=2048`):** On `Qwen/Qwen2.5-0.5B` with CUDA Graphs, `fp8_e4m3fn` decode achieves `5,254.77 tok/s` median (`1,786.20 MB` peak VRAM) vs `7,042.41 tok/s` for FP16 (`2,014.56 MB` peak VRAM)—~25% slower decode throughput in exchange for `228.36 MB` VRAM savings at `num_blocks=2560`.

---

## 10. Phase 30 Part B: GQA Fallback (`B2`), Exact Sparsity (`B3`), & Chunked Prefill (`B1`) Boundaries (`phase30-v5.2.0`)

- **Runtime opt-out (`CUTILE_FORCE_UNGROUPED_GQA=1`):** Setting `CUTILE_FORCE_UNGROUPED_GQA=1` (also accepts `true`/`yes`/`on`) forces `fused_attention_gqa_decode_pos` to bypass `attention_gqa_grouped_decode_pos_kernel` and dispatch to the per-query-head `attention_gqa_decode_pos_kernel` (`grid=(1, B * H_q, 1)`). Evaluated at dispatch / **CUDA Graph capture time** (changing the env var requires a fresh runtime or graph recapture); verified across `G in {3, 4, 7, 8}` (`31/31` parity) and live `Qwen/Qwen2.5-0.5B` (`0/64` token mismatches).
- **`G > 16` automatic fallback:** Because the grouped decode kernel loads queries with fixed tile `BQ = 16`, `fused_attention_gqa_decode_pos` automatically routes `G > 16` (as well as `G == 1`) to `attention_gqa_decode_pos_kernel` even without `CUTILE_FORCE_UNGROUPED_GQA=1`. Verified synthetically across all `12/12` `G = 32` (`H_q = 64, H_kv = 2`) combinations (`d_head in {64, 128}` x `{contiguous, paged sw=64}` x `{fp16, bf16, fp8_e4m3fn}`); no real checkpoint with `G > 16` exists in the shipped matrix.
- **Exact-only structured sparsity (`B3` / `29E` scope, audit-only — zero kernel changes in B3):** No approximate attention or heuristic pruning is implemented; `dynamic_loop=True` is default-on and CUDA-Graph-compatible in serving (`graph_strategy=="bucketed"`). Exact sliding-window block skipping (`W=4096`, synthetic FP16 Mistral-7B `32:8 D=128`; BF16/FP8 throughput unmeasured) achieves significant decode speedups beyond the window with bitwise identity (`max_abs_diff = 0.0`): `3.61x` at 16K / `8.98x` at 32K for `B=1`, `3.69x` / `7.25x` for `B=16`, `1.80x` / `3.10x` split-KV latency-only vs causal, and `1.15x` / `2.25x` prefill (`W=4096`), with **no significant gain at `<= 4K` (`1.00x / 1.00x` decode)** and **`SIGNIFICANT_REGRESSION` (`0.49x–0.54x`, `CI95_high < 1.0`) on causal-only prefill (`W=0`) and `4K W=4096` prefill** vs a fixed-0 dense control ([`B2_B3_gqa_fallback_and_exact_sparsity.md`](../phase30/B2_B3_gqa_fallback_and_exact_sparsity.md)). The prefill `SIGNIFICANT_REGRESSION` cells describe pre-existing `attention_gqa_kernel` loop-pipelining behavior; B3 made zero kernel edits (auditing the already-shipped prefill and `dynamic_loop=True` decode paths), and the shipped prefill path is unchanged, as confirmed by the non-regressing frozen Mistral `prefill_512` gate.
- **Opt-in chunked prefill (`B1`):** `enable_chunked_prefill` stays `false` by default. Opt-in chunked prefill at `chunk=512`/`budget=2048` reduces the TTFT p99 regression from `+124.7%` (29C) to `+47.9%` (`+47.89%`, `CI95_high=+52.11%`) and brings ITL p99 to `19.5 ms` (`19.54 ms`, `max 20.61 ms`, `-53.89%`), **but still FAILS the original frozen 29C thresholds (`+15%` TTFT p99, `20.0 ms` ITL); it meets only the exploratory opt-in target and was selected in-sample on `mixed_length_trace`** (trading `+128.76%` TTFT p50 and `-12.39%` throughput, [`B1_chunked_prefill_sweep.md`](../phase30/B1_chunked_prefill_sweep.md)).
