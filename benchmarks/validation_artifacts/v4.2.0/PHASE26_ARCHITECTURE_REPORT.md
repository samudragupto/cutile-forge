# Phase 26 Architecture & Universal Native Execution Report (`v4.2.0-candidate`)

**Campaign Target:** Phase 26 — Systematic Native Execution Across All Architecture Families (`v4.2.0-candidate`)  
**Branch / Source Revision:** `phase26-v4.2.0` (`76cf7a0`, `cutile_forge` tree `790a65d`, branched from `v4.1.0` `3479f3d`)  
**Package Version:** Remains `"4.1.0"` (`pyproject.toml`, `cutile_forge/__init__.py`) pending STOP 26 approval  
**Hardware / Software:** Single NVIDIA GeForce RTX 5090 (`sm_120`, 31.35 GB VRAM), `CUDA 13.2`, `torch 2.15+cu132`, `cuda-tile 1.8.1`, `transformers 5.23.0` (`trust_remote_code=False`, `local_files_only=True`)

---

## 1. Executive Summary & Separation of Claims

All metrics below trace directly to verified artifacts in `benchmarks/validation_artifacts/v4.2.0/` and keep **Native Dispatch Coverage**, **Numerical Parity**, **Frozen `v4.0.0` Performance Gates**, and **Unchanged Strict `regress --tier full`** strictly separate:

1. **Universal Native Execution (`18/18` Native Dispatch `PASS`):** All 18 real checkpoints across all 6 required architecture families execute natively through CuTile kernels with **`0` forbidden ATen compute ops**, **`0` fallbacks**, and **`0` metadata activation violations** ([`coverage_matrix.json`](coverage_matrix.json), `dispatch_traces/*.json`).
2. **Real-Checkpoint Numerical Parity (`18/18` Numerical Parity `PASS`):** Every checkpoint clears all frozen Phase 26 intermediate, final-output, cross-page cached decode (`page_size=16`, `diff_sp=0.0` vs single-page cache across all 5 HF decoders + `DeepSeekMoE-3B`), CUDA Graph replay (`6/6` exact tokens on Llama-3.2, Qwen2.5, Gemma, Phi-3), Audio Seq2Seq greedy generation (`19/19` tokens), Multimodal decode vision-skip (`vision_skipped_on_decode=True`), and Diffusion 1-step & 10-step DDIM CFG parity gates in [`phase26_frozen_budgets.json`](phase26_frozen_budgets.json).
3. **`v4.0.0` Non-Serving Performance Non-Regression (`13/13` `PASS` on `76cf7a0`):** Verified in [`perf_spotcheck.json`](perf_spotcheck.json) (`Mistral-7B` `53.839 ms` prefill / `251.69 tok/s` `C=1` / `918.39` `C=4` / `3,358.38` `C=16` / `8,616.6 MB` VRAM, `Qwen2.5-0.5B` `4.141 ms` / `829.29 tok/s`, `Mixtral-8x7B` `137.69 tok/s` / `0` routing host syncs, `32L 32K FP8` `3.8244 ms/step`, `2,056.0 B/tok`), plus `Llama-3.2-1B-Instruct` CUDA Graph decode (`519.36 tok/s`, `7.537 ms` prefill, `0` fallbacks).
4. **Test, Lint & Unchanged Regression Suites:**
   - Full GPU suite on `76cf7a0`: **`344 passed`** (`0 failed, 0 skipped`, `77.52 s`).
   - Full CPU suite on `76cf7a0`: **`234 passed, 110 skipped`** CUDA-only tests (`0 failed`, `14.79 s`).
   - `ruff check`, `black --check` (`161` files), and `mypy --ignore-missing-imports` (`98` source files): **all clean**.
   - Unchanged `cutile-forge regress --tier full` ([`regress_full/regress_full.md`](regress_full/regress_full.md), recorded on `a5f1ac3` prior to 5-line audio `registry.py` lookup fix and formatting): **`3 PASS / 5 FAIL`** (`0` regressions vs `v4.0.0`/`v4.1.0`: `Mistral-7B` `PASS 5/5`, `LLaVA-1.5` `PASS`, `DiT-XL/2` `PASS`; `Qwen2.5-0.5B` `4/5`, `Mixtral-8x7B` `3/5`, `Llama-2-70B` `4/5`, `SigLIP` `0.125`, `Whisper` `0.3135`).
5. **Phase 27 Hardware Block:** Multi-GPU distributed execution remains **`BLOCKED: hardware`** (single-GPU campaign scope).

---

## 2. Source & Verification Provenance

| Verification Artifact / Run | Scope / Condition | Tested Source State | Outcome |
|---|---|---|---|
| `tests/test_phase26_repros.py` (pre-fix baseline) | 6 failing repros | `a5f1ac3` | `6 failed` (`phase26_repros_before_fix.txt`) |
| `tests/test_phase26_repros.py` (post-fix) | 6 fixed repros | `76cf7a0` (re-verified in full suites) | `6 passed` |
| `tests/test_phase26_contracts_and_families.py` + `test_track_c_compatibility.py` | 22 contract/family/registry checks | `76cf7a0` | `22 passed` |
| Full CPU pytest (`tests/ benchmarks/correctness/`) | Complete offline/CPU test coverage | `76cf7a0` (`cutile_forge` `790a65d`) | **`234 passed, 110 skipped`** |
| Full GPU pytest (`tests/ benchmarks/correctness/`) | Complete RTX 5090 test coverage | `76cf7a0` (`cutile_forge` `790a65d`) | **`344 passed`** (`0 failed`) |
| `ruff check`, `black --check`, `mypy` | Style + static typing | `76cf7a0` | Clean (`161` files / `98` sources) |
| `eval_phase26_perf_spotcheck.py` ([`perf_spotcheck.json`](perf_spotcheck.json)) | 13 non-serving `v4.0.0` targets + Llama-3.2 | `76cf7a0` (`cutile_forge` `790a65d`) | **`13/13 PASS`** |
| `eval_phase26_qual.py` ([`coverage_matrix.json`](coverage_matrix.json)) | 18 checkpoints across 6 families (`audio_seq2seq` re-run on `76cf7a0`; other 16 run on identical pre-format runtime logic) | Pre-format `HEAD` / `76cf7a0` (`audio_seq2seq`) | **`18/18 PASS / PASS`** |
| `cutile-forge regress --tier full` ([`regress_full/`](regress_full/)) | Unchanged 8-model strict regression | Pre-format `HEAD` (`a5f1ac3` + edits; unchanged kernel math vs `76cf7a0`) | **`3 PASS / 5 FAIL`** (`0` regressions) |

---

## 3. Universal 18-Checkpoint Qualification Matrix (Separate Native & Parity Columns)

| ID | Family | Checkpoint | Dtype / Quant | Execution Mode | Native Dispatch | Numerical Parity | Intermediate & Cross-Page / Sequence Detail | Final Output Parity |
|---|---|---|---|---|---|---|---|---|
| `llama_3_2_1b` | `decoder_only` | `unsloth/Llama-3.2-1B-Instruct` | `float16` | Eager + CUDA Graph | **PASS** (`0` forbidden, `6/6` graph) | **PASS** | `b0=0.999999, mid=0.999996, fn=0.999996`; `cos_sp=0.999995, diff_sp=0.0` | `cos=0.999991`, `max_abs=0.019531`, `top1=True` |
| `mistral_7b_gptq` | `decoder_only` | `/home/arrhat/models/mistral_7b_4bit` | `gptq_int4` | CUDA Graph (`NativeModelRuntime`) | **PASS** (`0` forbidden, `0` fallbacks) | **PASS** | `prefill_s15_cos=1.0`, `sync_clean=True` | `cos=1.0`, `max_abs=0.020264` |
| `qwen2_5_0_5b` | `decoder_only` | `Qwen/Qwen2.5-0.5B` | `float16` | Eager + CUDA Graph | **PASS** (`0` forbidden, `6/6` graph) | **PASS** | `b0=1.0, mid=0.999998, fn=0.999999`; `cos_sp=0.999996, diff_sp=0.0` | `cos=0.999995`, `max_abs=0.025391`, `top1=True` |
| `gemma_2b_it` | `decoder_only` | `unsloth/gemma-2b-it` | `float16` | Eager + CUDA Graph | **PASS** (`0` forbidden, `6/6` graph) | **PASS** | `b0=1.0, mid=0.999998, fn=0.999997`; `cos_sp=0.999986, diff_sp=0.0` | `cos=0.999986`, `max_abs=0.064453`, `top1=True` |
| `phi3_mini_4k` | `decoder_only` | `microsoft/Phi-3-mini-4k-instruct` | `float16` | Eager + CUDA Graph | **PASS** (`0` forbidden, `6/6` graph) | **PASS** | `b0=1.0, mid=0.999999, fn=0.999999`; `cos_sp=0.999997, diff_sp=0.0` (`d=96`) | `cos=0.999997`, `max_abs=0.03125`, `top1=True` |
| `phi_1_5` | `decoder_only` | `microsoft/phi-1_5` | `float16` | Eager native (`parallel_residual`) | **PASS** (`0` forbidden) | **PASS** | `b0=1.0, mid=0.999999, fn=0.999996`; `cos_sp=0.999995, diff_sp=0.0` (`rot=32`) | `cos=0.999994`, `max_abs=0.019531`, `top1=True` |
| `mixtral_8x7b_gptq` | `moe` | `/var/tmp/arrhat_models/mixtral_8x7b_4bit` | `gptq_int4` | Eager native GPTQ | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `prefill_s15_cos=0.999982`, `sync_clean=True` (prefill & decode) | `cos=0.999974`, `max_abs=0.142578` |
| `deepseek_moe_3b` | `moe` | `estrogen/DeepSeekMoE-3B` | `float16` | Eager native (`use_mla=False`) | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `b0=1.0, mid=0.999989, fn=0.999898`; `cos_sp=0.999996, diff_sp=0.0` | `cos=0.999885`, `max_abs=0.160156`, `top1=True` |
| `qwen1_5_moe_a2_7b_gptq` | `moe` | `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | `gptq_int4` | Eager native GPTQ | **PASS** (`0` forbidden, `0` syncs) | **PASS** | `b0=0.999941`, `cos_cp=0.999993`, `cos_pt=0.999993` | `cos=0.999367` (vs CPU `Qwen2MoeForCausalLM` bf16) |
| `vit_base_patch16_224` | `vision` | `google/vit-base-patch16-224` | `float16` | Eager native | **PASS** (`0` forbidden) | **PASS** | `last_block_cos=1.0` | `cos=0.999999`, `max_abs=0.007812`, `top1=True` |
| `siglip_base_patch16_224` | `vision` | `google/siglip-base-patch16-224` | `float16` | Eager native + MAP pooling | **PASS** (`0` forbidden) | **PASS** | `encoder_last_hidden_cos=0.999967` | `cos=0.999999`, `max_abs=0.00293` |
| `clip_vit_base_patch32` | `vision` | `openai/clip-vit-base-patch32` | `float16` | Eager native + `visual_projection` | **PASS** (`0` forbidden) | **PASS** | — | `cos=0.999999`, `max_abs=0.004395` |
| `whisper_tiny_seq2seq` | `audio_seq2seq` | `openai/whisper-tiny` | `float16` | Eager native Seq2Seq | **PASS** (`0` forbidden) | **PASS** | `enc_cos=1.000025`, `dec_prefill_cos=0.999984` | **`19/19`** unconstrained greedy tokens (`1.0`) |
| `speech2text_small_seq2seq` | `audio_seq2seq` | `facebook/s2t-small-librispeech-asr` | `float16` | Eager native Seq2Seq | **PASS** (`0` forbidden) | **PASS** | `enc_cos=0.999959`, `dec_prefill_cos=0.999998` (`ConvSubsampler` `pad=2`) | **`19/19`** unconstrained greedy tokens (`1.0`) |
| `smolvlm_256m` | `multimodal` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `float16` | Eager native SigLIP + Llama3 | **PASS** (`0` forbidden, `vis_skip=True`) | **PASS** | `vision_projected=[1, 64, 576]`, `cond_delta=6.003906` | `prefill=0.999991`, `decode=0.999996` |
| `llava_1_5_7b` | `multimodal` | `llava-hf/llava-1.5-7b-hf` | `float16` | Eager native CLIP + Llama2 | **PASS** (`0` forbidden, `vis_skip=True`) | **PASS** | `vision_projected=[1, 576, 4096]`, `cond_delta=4.063477` | `prefill=0.999997`, `decode=0.999997` |
| `dit_xl_2_256` | `diffusion` | `facebook/DiT-XL-2-256` | `float16` | Native denoiser (host DDIM/CFG) | **PASS** (`0` forbidden denoiser) | **PASS** | `1-step_cos=0.999999`, `max_abs=0.003906` | `10-step_cos=0.999529`, `max_abs=0.211914` |
| `pixart_sigma_xl_2_256` | `diffusion` | `PixArt-alpha/PixArt-Sigma-XL-2-256x256` | `float16` | Native denoiser (host DDIM/CFG) | **PASS** (`0` forbidden denoiser) | **PASS** | `1-step_cos=0.999998`, `max_abs=0.010254` | `10-step_cos=0.998691`, `max_abs=0.717102` |

---

## 4. `v4.0.0` Non-Serving Performance Spot-Check (`76cf7a0`, `13/13 PASS`)

Source: [`perf_spotcheck.json`](perf_spotcheck.json) / [`perf_spotcheck.md`](perf_spotcheck.md).

| Gate | Measured (`76cf7a0`) | Frozen `v4.0.0` Target | Verdict |
|---|---:|---:|---|
| Mistral-7B Prefill `S=512` (ms) | `53.839` | `<= 55.0` | **PASS** |
| Mistral-7B `C=1` TTFT (ms) | `6.29` | `<= 10.5` | **PASS** |
| Mistral-7B `C=1` Decode (`tok/s`) | `251.69` | `>= 220.0` | **PASS** |
| Mistral-7B `C=4` Decode (`tok/s`) | `918.39` | `>= 800.0` | **PASS** |
| Mistral-7B `C=16` Decode (`tok/s`) | `3,358.38` | `>= 2,850.0` | **PASS** |
| Mistral-7B `C=1` ITL p50 (ms) | `3.97` | `<= 4.5` | **PASS** |
| Mistral-7B Peak VRAM (MB) | `8,616.6` | `<= 8,800.0` | **PASS** |
| Qwen2.5-0.5B Prefill `S=512` (ms) | `4.141` | `<= 8.0` | **PASS** |
| Qwen2.5-0.5B `C=1` Decode (`tok/s`) | `829.29` | `>= 500.0` | **PASS** |
| Mixtral-8x7B `C=1` Decode (`tok/s`) | `137.69` | `>= 62.0` | **PASS** |
| Mixtral-8x7B Routing Host Syncs / Step | `0` | `<= 0` | **PASS** |
| 32L 32K FP8 Step Latency (ms) | `3.8244` | `<= 3.86` | **PASS** |
| FP8 KV Bytes / tok / layer (`H_kv=8, D=128`) | `2,056.0` | `<= 2,056.0` | **PASS** |

Supplementary `Llama-3.2-1B-Instruct` (`NativeFP16DecoderRuntime` CUDA Graph): `prefill_512_ms=7.537`, `c1_tok_s=519.36`, `graph_fallback_count=0`.

---

## 5. Architecture Boundaries & Deferred Work

Detailed explicitly in [`unresolved_paths.md`](unresolved_paths.md):
- DeepSeek MLA (`use_mla=True`), `gemma2`/`gemma3` soft-capping + interleaved SWA, and `trust_remote_code=True` are explicitly rejected (`UnsupportedArchitectureFeatureError`).
- Diffusion host/PyTorch `DDIMScheduler` + CFG arithmetic and excluded VAE/T5 encoders are strictly separated from the 100% native denoiser forward.
- `Phi-1.5`, MoE, Vision, Audio Seq2Seq, Multimodal, and Diffusion run eagerly natively; CUDA Graph replay is scoped to dense pre-RMSNorm gated-MLP decoders (`Llama`, `Qwen2`, `Gemma`, `Phi-3`) and GPTQ `Mistral-7B`.
- Phase 27 distributed multi-GPU runtime remains **`BLOCKED: hardware`**.
