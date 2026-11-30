# Phase 26 Audited Architecture Qualification & Verification Report (`v4.2.0`)

**Release Tag:** `v4.2.0` (Phase 26 — Audited Native Execution Across 18 Real Checkpoints in 6 Architecture Families)  
**Source Provenance:**  
- **Qualified Candidate SHA (`HEAD` at full test execution):** `8a111dc5c5c2f326b7af5027211019f893be6562` (`cutile_forge/` tree `111aa0536330d9703966c8f4de45d3bc0350dcff`)  
- **Lineage Ancestor:** Verified `v4.1.0` release `3479f3d69bd7c09f1681ef0c66ce11980ee93dbc` ([`PHASE25_QUALIFICATION_REPORT.md`](../v4.1.0/PHASE25_QUALIFICATION_REPORT.md), [`v4.1.0 sha_provenance_map.md`](../v4.1.0/phase25_qual/sha_provenance_map.md))  
- **Release Bump Scope:** Final `v4.2.0` commit changes only `__version__ = "4.2.0"` inside `cutile_forge/` (`pyproject.toml`, `cutile_forge/__init__.py`, `tests/test_v100_fx_compiler.py`, and release documentation/artifacts).  
**Hardware / Software:** Single NVIDIA GeForce RTX 5090 (`sm_120`, 31.35 GB VRAM), `CUDA 13.2`, `torch 2.15+cu132`, `cuda-tile 1.8.1`, `transformers 5.23.0` (`trust_remote_code=False`, `local_files_only=True`)

---

## 1. Executive Summary & Separation of Claims

All metrics below come directly from verified artifacts on `8a111dc5c5c2f326b7af5027211019f893be6562` ([`sha_provenance_map.md`](sha_provenance_map.md)) and keep **Audited Real-Checkpoint Scope**, **Native Dispatch**, **Unclamped FP64 Numerical Parity**, **Multi-Prefix CUDA Graph Parity**, **15/15 Reconciled `v4.0.0` Frozen Gates**, and **Unchanged Strict `regress --tier full`** strictly separate:

1. **Scoped Claim (`18` Named Checkpoints Across `6` Architecture Families):** Phase 26 establishes native CuTile dispatch and numerical parity for **18 audited real-checkpoint cases across six architecture families** (`6` dense decoders, `3` MoE models, `3` vision encoders/projectors, `2` audio encoder-decoders, `2` multimodal VLMs, `2` diffusion denoisers), **not** universal support for arbitrary unseen checkpoints or unsupported features (e.g., DeepSeek MLA, Gemma 2/3 soft-capping, `trust_remote_code=True`).
2. **Native Dispatch (`18/18 PASS`):** Every audited checkpoint executes natively through CuTile kernels with **`0` forbidden ATen compute ops**, **`0` fallbacks**, and **`0` metadata activation violations** ([`coverage_matrix.json`](coverage_matrix.json), `dispatch_traces/*.json`).
3. **Unclamped FP64 Cosine & Frozen Phase 26 Gates (`18/18 PASS`):** All cosine values are computed via `compute_cosine_fp64` (`cutile_forge/models/contracts.py`) using `torch.float64` dot products and L2 norms without clamping (`test_fp64_cosine_metric_sanity_unclamped` reproduces the historical `(1, 1500, 384)` FP32 `> 1.0004` overflow and verifies `<= 1.0` in FP64 without clamping). On `openai/whisper-tiny`, encoder flat FP64 cosine is **`0.999995544966713`** (per-frame `dim=-1` mean `0.999993359295`, min `0.999626766850`, decoder prefill logits `0.999987604821`), evaluated against frozen thresholds in [`phase26_frozen_budgets.json`](phase26_frozen_budgets.json) (frozen at `a5f1ac3`), while unconstrained **`19/19`** greedy token matching is evaluated separately.
4. **Direct Path Evidence (Stage Counters, CUDA Graph `96/96`, & Explicit Reference/Denoiser Labels):**
   - **SmolVLM-256M & LLaVA-1.5-7B (`stage_call_counts`):** Explicit stage counters inside `UnifiedModelExecutor` prove vision embed + vision blocks (`12` / `23`) + projector (`1`) run on multimodal prefill and **`0`** vision/projector stage calls occur during cached text decode (`pixel_values=None`).
   - **5-Model Multi-Prefix CUDA Graph vs. Eager Parity ([`cuda_graph_vs_eager_parity.md`](cuda_graph_vs_eager_parity.md)):** All 5 CUDA-Graph-claimed decoders (`gemma_2b_it`, `llama_3_2_1b`, `mistral_7b_gptq`, `phi3_mini_4k`, `qwen2_5_0_5b`) pass **`96/96`** exact emitted tokens across 3 shared prefixes (`len=19, 48, 64` × `32` steps) with **`0`** fallbacks, **`0`** replay forbidden ATen ops, `global_min_logits_cosine_fp64 >= 0.9999999999999996`, and `global_max_logits_abs_diff = 0.0`.
   - **Reference & Diffusion Boundaries:** `deepseek_moe_3b` is evaluated against a composed built-in Transformers reference (`LlamaForCausalLM + DeepseekV2Moe`, `trust_remote_code=False`), `qwen1_5_moe_a2_7b_gptq` against a CPU BF16 `Qwen2MoeForCausalLM` reference, and `dit_xl_2_256` / `pixart_sigma_xl_2_256` claim **native denoiser execution** only (`DDIMScheduler` and CFG execute on host/PyTorch; VAE/T5 excluded).
5. **Reconciled `15/15` Frozen `v4.0.0` Gates (`reconciled_15_frozen_gates.md`):** All **13** non-serving gates (`perf_spotcheck.json`) plus both **HTTP non-streaming `C=64`** gates across 3 boots × 3 passes (`phase26_serving/manifest.json`: **`2,930.15 tok/s >= 2,610.0`** and **`88.79% >= 88.0%`** of `3,300.04 tok/s` in-proc; request isolation `4/4` & `16/16`; disconnect cleanup `inflight=0, kv_slots=0, disconnects_delta=1`) pass on `8a111dc`.
6. **Full Suites & Unchanged 8-Model Regression on `8a111dc`:**
   - Full GPU pytest (`tests/ benchmarks/correctness/`): **`346 passed`** (`0 failed, 0 skipped`, `77.19 s`, [`pytest_gpu_full.txt`](pytest_gpu_full.txt)).
   - Full CPU pytest (`tests/ benchmarks/correctness/`): **`236 passed, 110 skipped`** (`0 failed`, `15.60 s`, [`pytest_cpu_full.txt`](pytest_cpu_full.txt)).
   - `ruff check`, `black --check` (`227` files), `mypy` (`98` sources): all clean.
   - Unchanged `cutile-forge regress --tier full` ([`regress_full/regress_full.json`](regress_full/regress_full.json)): **`3 PASS / 5 FAIL`** (`Mistral-7B`, `LLaVA-1.5`, `DiT-XL/2` `PASS`; zero new regressions vs `v4.0.0`/`v4.1.0`).
   - Phase 27 distributed multi-GPU execution remains **`BLOCKED: hardware`**.

---

## 2. Source & Verification Provenance Map (`8a111dc`)

Source: [`sha_provenance_map.json`](sha_provenance_map.json) / [`sha_provenance_map.md`](sha_provenance_map.md). Every qualification, regression, pytest, non-serving perf, and serving run executed sequentially on `8a111dc5c5c2f326b7af5027211019f893be6562` (`cutile_forge/` tree `111aa0536330d9703966c8f4de45d3bc0350dcff`):

| Suite / Artifact | Tested Source SHA | `cutile_forge` Tree SHA | Matches | Verdict |
|---|---|---|---:|---|
| 18-Checkpoint Architecture Matrix ([`coverage_matrix.json`](coverage_matrix.json)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **PASS (18/18)** |
| 5-Model CUDA Graph vs Eager Parity ([`cuda_graph_vs_eager_parity.json`](cuda_graph_vs_eager_parity.json)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **PASS (5×96/96)** |
| 13 Non-Serving `v4.0.0` Perf Gates ([`perf_spotcheck.json`](perf_spotcheck.json)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **PASS (13/13)** |
| 3-Boot HTTP Non-Stream `C=64` + Safety ([`phase26_serving/manifest.json`](phase26_serving/manifest.json)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **PASS (2/2 + Safety)** |
| Unchanged 8-Model Regression ([`regress_full/regress_full.json`](regress_full/regress_full.json)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **3 PASS / 5 FAIL** |
| CPU Full Pytest ([`pytest_cpu_full.txt`](pytest_cpu_full.txt)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **236 passed, 110 skipped** |
| GPU Full Pytest ([`pytest_gpu_full.txt`](pytest_gpu_full.txt)) | `8a111dc5c5c2f326b7af5027211019f893be6562` | `111aa0536330d9703966c8f4de45d3bc0350dcff` | True | **346 passed, 0 failed** |

Pre-fix repro evidence remains archived on `a5f1ac3` in `phase26_repros_before_fix.txt` (`6 failed`, all 6 passing in `8a111dc` full suites).

---

## 3. Audited 18-Checkpoint Qualification Matrix (Unclamped FP64 Cosine & Separate Gates)

Frozen thresholds from [`phase26_frozen_budgets.json`](phase26_frozen_budgets.json) (`a5f1ac3`): `>= 0.995` (`fp16_decoder_final`, `fp16_decoder_intermediate`, `fp16_moe_final`, `fp16_moe_intermediate`, `vision_final`, `vision_intermediate`, `audio_encoder`, `audio_decoder_logits`, `multimodal_prefill`, `multimodal_cached_decode`, `diffusion_single_step`), `>= 0.99` (`int4_gptq_final`, `diffusion_multistep_denoised`), `>= 0.999` (`paged_decode_cross_page_cosine`), `<= 0.05` (`paged_decode_cross_page_max_abs_diff`), and separate `>= 0.90` (`audio_greedy_token_match_min_ratio`).

| ID | Family | Checkpoint | Native Dispatch | Numerical Parity | Raw Parity Metrics (FP64 Cosine Unclamped) & Path Evidence |
|---|---|---|---|---|---|
| `llama_3_2_1b` | `decoder_only` | `unsloth/Llama-3.2-1B-Instruct` | **PASS** (`0` forbidden) | **PASS** | `cos=0.999994`, `b0=0.999999`, `mid=0.999996`, `fn=0.999996`, `diff_sp=0.0`; CUDA Graph **`96/96`** (`min_logits_cos=1.00000000`) |
| `mistral_7b_gptq` | `decoder_only` | `/home/arrhat/models/mistral_7b_4bit` | **PASS** (`0` forbidden) | **PASS** | `pref_s15=0.99999945`, `dec=0.99999949`, `max_abs=0.013672`, `sync_clean=True`; CUDA Graph **`96/96`** (`ws` & `layer` eager) |
| `qwen2_5_0_5b` | `decoder_only` | `Qwen/Qwen2.5-0.5B` | **PASS** (`0` forbidden) | **PASS** | `cos=0.999998`, `b0=1.000000`, `mid=0.999998`, `fn=0.999999`, `diff_sp=0.0`; CUDA Graph **`96/96`** (`min_logits_cos=1.00000000`) |
| `gemma_2b_it` | `decoder_only` | `unsloth/gemma-2b-it` | **PASS** (`0` forbidden) | **PASS** | `cos=1.000000`, `b0=1.000000`, `mid=0.999999`, `fn=0.999997`, `diff_sp=0.0`; CUDA Graph **`96/96`** (`min_logits_cos=1.00000000`) |
| `phi3_mini_4k` | `decoder_only` | `microsoft/Phi-3-mini-4k-instruct` | **PASS** (`0` forbidden) | **PASS** | `cos=1.000000`, `b0=1.000000`, `mid=0.999999`, `fn=0.999999`, `diff_sp=0.0` (`d=96`); CUDA Graph **`96/96`** |
| `phi_1_5` | `decoder_only` | `microsoft/phi-1_5` | **PASS** (`0` forbidden) | **PASS** | `cos=0.999997`, `b0=1.000000`, `mid=0.999999`, `fn=0.999996`, `diff_sp=0.0` (`rot=32`); Eager native |
| `mixtral_8x7b_gptq` | `moe` | `/var/tmp/arrhat_models/mixtral_8x7b_4bit` | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `pref_s15=0.99999910`, `dec=0.99999981`, `max_abs=0.046875`, `sync_clean=True` |
| `deepseek_moe_3b` | `moe` | `estrogen/DeepSeekMoE-3B` | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `cos=0.999890`, `b0=1.000000`, `mid=0.999989`, `fn=0.999898`, `diff_sp=0.0` (ref: `composed_transformers Llama+DeepseekV2Moe`) |
| `qwen1_5_moe_a2_7b_gptq` | `moe` | `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `cos=0.999374` vs CPU `Qwen2MoeForCausalLM` BF16; `0.99999907` vs dequant PT; `cos_cp=0.999999` (`diff=0.024414`) |
| `vit_base_patch16_224` | `vision` | `google/vit-base-patch16-224` | **PASS** (`0` forbidden) | **PASS** | `cos=0.999999`, `last_block=0.999998`, `max_abs=0.007812`, `top1=True` |
| `siglip_base_patch16_224` | `vision` | `google/siglip-base-patch16-224` | **PASS** (`0` forbidden) | **PASS** | `enc=0.999971`, `pool=0.999999`, `max_abs=0.002930` (MAP pooling) |
| `clip_vit_base_patch32` | `vision` | `openai/clip-vit-base-patch32` | **PASS** (`0` forbidden) | **PASS** | `cos=0.999999`, `max_abs=0.004395` (`visual_projection`) |
| `whisper_tiny_seq2seq` | `audio_seq2seq` | `openai/whisper-tiny` | **PASS** (`0` forbidden) | **PASS** | `enc=0.999995544967` (`mean=0.999993`, `min=0.999627`), `dec=0.999988`; **`19/19`** greedy tokens (separate gate) |
| `speech2text_small_seq2seq` | `audio_seq2seq` | `facebook/s2t-small-librispeech-asr` | **PASS** (`0` forbidden) | **PASS** | `enc=0.999959` (`mean=0.999963`, `min=0.999850`), `dec=0.999999`; **`19/19`** greedy tokens (`ConvSubsampler pad=2`) |
| `smolvlm_256m` | `multimodal` | `HuggingFaceTB/SmolVLM-256M-Instruct` | **PASS** (`0` forbidden, `vis_dec=0`) | **PASS** | `pref=0.999994`, `dec=1.000000`, `cond_delta=6.0039`; prefill vision stages `(1, 12, 1)` -> decode **`(0, 0, 0)`** |
| `llava_1_5_7b` | `multimodal` | `llava-hf/llava-1.5-7b-hf` | **PASS** (`0` forbidden, `vis_dec=0`) | **PASS** | `pref=1.000000`, `dec=0.999999`, `cond_delta=4.0635`; prefill vision stages `(1, 23, 1)` -> decode **`(0, 0, 0)`** |
| `dit_xl_2_256` | `diffusion` | `facebook/DiT-XL-2-256` | **PASS** (`0` forbidden denoiser) | **PASS** | `native_denoiser_only`: `1-step=1.000000`, `10-step=0.999530` (host DDIM/CFG; VAE excluded) |
| `pixart_sigma_xl_2_256` | `diffusion` | `PixArt-alpha/PixArt-Sigma-XL-2-256x256` | **PASS** (`0` forbidden denoiser) | **PASS** | `native_denoiser_only`: `1-step=0.999999`, `10-step=0.998692` (host DDIM/CFG; T5/VAE excluded) |

### Multimodal Cached-Decode Stage Counter Evidence

| Checkpoint | Phase | `vision_patch_embed` | `vision_encoder_block` | `vision_post_layernorm` | `multimodal_projector` | `text_embedding` | `decoder_block` | `output_stage` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smolvlm_256m` | Prefill (`pixel_values != None`) | `1` | `12` | `1` | `1` | `1` | `30` | `1` |
| `smolvlm_256m` | Cached Decode (`pixel_values = None`) | **`0`** | **`0`** | **`0`** | **`0`** | `1` | `30` | `1` |
| `llava_1_5_7b` | Prefill (`pixel_values != None`) | `1` | `23` | `0` | `1` | `1` | `32` | `1` |
| `llava_1_5_7b` | Cached Decode (`pixel_values = None`) | **`0`** | **`0`** | **`0`** | **`0`** | `1` | `32` | `1` |

### Multi-Prefix CUDA Graph Replay vs. Eager Parity (96 Steps/Model)

Source: [`cuda_graph_vs_eager_parity.md`](cuda_graph_vs_eager_parity.md) (`len=19, 48, 64` × `32` decode steps = `96` steps each):

| Model ID | Runtime Class | Buckets Replayed | Fallbacks | Replay Forbidden ATen | Token Parity | Min Logits Cosine (FP64) | Max Logits Abs Diff |
|---|---|---|---:|---:|---|---:|---:|
| `gemma_2b_it` | `NativeFP16DecoderRuntime` | `[256]` | `0` | `0` | **`96/96`** | `0.9999999999999998` | `0.0` |
| `llama_3_2_1b` | `NativeFP16DecoderRuntime` | `[256]` | `0` | `0` | **`96/96`** | `0.9999999999999998` | `0.0` |
| `mistral_7b_gptq` | `NativeModelRuntime` | `[256]` | `0` | `0` | **`96/96`** (`ws` & `layer`) | `0.9999999999999996` | `0.0` |
| `phi3_mini_4k` | `NativeFP16DecoderRuntime` | `[256]` | `0` | `0` | **`96/96`** | `0.9999999999999997` | `0.0` |
| `qwen2_5_0_5b` | `NativeFP16DecoderRuntime` | `[256]` | `0` | `0` | **`96/96`** | `0.9999999999999997` | `0.0` |

---

## 4. Reconciled `15/15` Original Frozen `v4.0.0` Performance & Serving Gates (`8a111dc`)

Source: [`reconciled_15_frozen_gates.md`](reconciled_15_frozen_gates.md) & [`frozen_targets.json`](../v4.0.0/phase24_freeze/frozen_targets.json). In-process `C=64` baseline measured on `8a111dc`: **`3,300.04 tok/s`**.

| Gate ID | Workload Metric | v4.0.0 RC2 | Phase 26 (`8a111dc`) | Comparator | Frozen Target | Verdict |
|---|---|---:|---:|:---:|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill `S=512` (ms) | `48.03` | `53.899` | `<=` | `55.0` | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ `C=1` TTFT (ms) | `8.43` | `6.54` | `<=` | `10.5` | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill `S=512` (ms) | `5.39` | `4.151` | `<=` | `8.0` | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B `C=1` Decode (`tok/s`) | `892.75` | `828.4` | `>=` | `500.0` | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ `C=1` Decode (`tok/s`) | `241.0` | `250.74` | `>=` | `220.0` | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ `C=4` Decode (`tok/s`) | `815.9` | `919.9` | `>=` | `800.0` | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ `C=16` Decode (`tok/s`) | `2,917.4` | `3,363.49` | `>=` | `2,850.0` | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ `C=1` ITL p50 (ms) | `4.15` | `3.99` | `<=` | `4.5` | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ `C=1` Decode (`tok/s`) | `69.25` | `138.29` | `>=` | `62.0` | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral Routing Host Syncs / Step | `0.0` | `0.0` | `<=` | `0.0` | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (`H_kv=8, D=128`) | `2,056.0` | `2,056.0` | `<=` | `2,056.0` | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | `8,592.0` | `8,616.6` | `<=` | `8,800.0` | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | `3.59` | `3.821` | `<=` | `3.86` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming `C=64` Efficiency (%) | `88.77` | `88.79` | `>=` | `88.0` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming `C=64` Throughput (`tok/s`) | `2,947.99` | `2,930.15` | `>=` | `2,610.0` | **PASS** |

- **Serving Safety (3 boots):** Request isolation passed **`4/4` (`C=4`)** and **`16/16` (`C=16`)** across all 3 boots; mid-stream disconnect cleanup reported **`inflight_after=0`**, **`active_kv_slots_after=0`**, **`disconnects_delta=1`** across all 3 boots.
- **Supplementary (Non-Frozen) Telemetry:** `http_stream_c64` 3-boot median = `2,981.84 tok/s` (`90.36%` of in-proc, CV `0.32%`); `Llama-3.2-1B-Instruct` CUDA Graph `C=1` = `519.53 tok/s`, `prefill_512_ms=7.575`, `graph_fallback_count=0`.

---

## 5. Architecture Boundaries & Deferred Work

Detailed explicitly in [`unresolved_paths.md`](unresolved_paths.md):
- DeepSeek MLA (`use_mla=True`), `gemma2`/`gemma3` soft-capping + interleaved SWA, and `trust_remote_code=True` are explicitly rejected (`UnsupportedArchitectureFeatureError`).
- Diffusion host/PyTorch `DDIMScheduler` + CFG arithmetic and excluded VAE/T5 encoders remain outside the native CuTile denoiser forward.
- `Phi-1.5`, MoE, Vision, Audio Seq2Seq, Multimodal, and Diffusion denoisers run eagerly natively; CUDA Graph replay is scoped to dense pre-RMSNorm gated-MLP decoders (`Llama`, `Qwen2`, `Gemma`, `Phi-3`) and GPTQ `Mistral-7B`.
- Phase 27 distributed multi-GPU runtime remains **`BLOCKED: hardware`**; not required for single-GPU Phase 28 (`v5.0.0`).
