# Final Campaign Compatibility Matrix (`CuTileForge v3.6.0`)

> Auto-generated directly from `compatibility_matrix.json` via `benchmarks/production/bench_final_compatibility_matrix.py`. Do not hand-edit.

## Matrix Definition (`architecture x checkpoint_format x quantization_type x execution_path`)

- **Architectures (13):** `mistral`, `llama`, `llama3`, `qwen2`, `mixtral`, `qwen2_moe`, `deepseek_moe`, `vit`, `clip_vision`, `siglip_vision`, `whisper_encoder`, `llava`, `dit`
- **Checkpoint Formats (5):** `safetensors`, `gguf`, `hf_transformers`, `diffusers`, `synthetic_weights`
- **Quantization Types (10):** `fp16`, `gptq_int4_desc_act`, `awq_int4`, `fp8_channel`, `gguf_q4_0`, `gguf_q8_0`, `gguf_q6_k`, `gguf_q4_k_m`, `mixed_int4_5_q5_0`, `kv_fp8_e4m3fn`
- **Execution Paths (6):** `eager`, `cuda_graph`, `batched`, `speculative`, `hybrid_streamed`, `http`

**Selected Representative Cells:** `29` | `PASS`: **14** | `FAIL`: **8** | `UNSUPPORTED`: **4** | `NOT RUN`: **3**

| Architecture | Checkpoint Format | Quantization Type | Execution Path | Status | Measured Metric / Reason | Evidence Artifact | Justification |
|---|---|---|---|---|---|---|---|
| `mistral` | `safetensors` | `gptq_int4_desc_act` | `cuda_graph` | **FAIL** | decode=169.96 tok/s, cos=1.0, ppl=5.1475 vs 5.1473, greedy=4/5 | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | Primary 7B CUDA-Graph decode path; fails strict 5/5 256-tok greedy match due to 1-prompt tail flip. |
| `mistral` | `safetensors` | `gptq_int4_desc_act` | `batched` | **PASS** | c64 agg_tok_s=2964.61 [2963.92, 2964.94] | `benchmarks/validation_artifacts/v3.3.0/phase16_optimized/manifest.json` | Representative continuous-batching throughput & slot-isolated KV cell at C=64. |
| `mistral` | `safetensors` | `gptq_int4_desc_act` | `http` | **FAIL** | soak_ok=1572, soak_fail=0, itl_p50=6.1ms; http_nonstream_c64=2519.59 tok/s (84.99% vs >=85%) | `benchmarks/validation_artifacts/v3.3.0/phase16_optimized/manifest.json` | Phase 20 localhost HTTP/SSE soak passes, but Phase 16 3-run HTTP non-streaming C=64 throughput gate is FAIL (84.99% < 85%; single run0 85.02% does not override 3-run median). |
| `mistral` | `safetensors` | `gptq_int4_desc_act` | `speculative` | **PASS** | {"exact_greedy_match": true, "tokens": 32, "total_drafted": 28, "accepted_tokens": 25, "acceptance_rate": 0.8929, "decode_tok_s": 354.51} | `benchmarks/validation_artifacts/v3.6.0/final_compatibility_matrix/compatibility_matrix.json` | Representative N-gram prompt lookup + NativePagedKVCache.truncate() speculative rollback cell. |
| `mistral` | `gguf` | `gguf_q4_k_m` | `eager` | **PASS** | ppl=6.071 vs 6.0716 (0.0094%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Cross-format GGUF Q4_K_M 32L real checkpoint parity cell. |
| `mistral` | `safetensors` | `kv_fp8_e4m3fn` | `cuda_graph` | **PASS** | ctx=4096 decode=106.66 tok/s, greedy=32/32, tail_ppl=1.0114 | `benchmarks/validation_artifacts/v3.1.0/phase14c_long_context/manifest.json` | Representative FP8 E4M3 KV-cache compression cell at sliding-window boundary (4K). |
| `qwen2` | `hf_transformers` | `fp16` | `eager` | **FAIL** | cos=0.999997, ppl=12.9381 vs 12.9413, greedy=4/5 | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | UnifiedModelExecutor FP16 native eager path; fails strict 5/5 256-tok greedy gate at 4/5. |
| `qwen2` | `hf_transformers` | `fp16` | `cuda_graph` | **UNSUPPORTED** | No persistent KV-cache/CUDA-graph loop in UnifiedModelExecutor | `docs/OPERATIONAL_LIMITS.md` | Explicitly marks missing CUDA Graph KV-cache loop for HF UnifiedModelExecutor decoder path. |
| `qwen2` | `hf_transformers` | `gptq_int4_desc_act` | `eager` | **PASS** | ppl=23.362 vs 23.3692 (0.0306%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for GPTQ_Int4 on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `hf_transformers` | `awq_int4` | `eager` | **PASS** | ppl=24.0754 vs 24.0677 (0.032%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for AWQ_Int4 on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `hf_transformers` | `fp8_channel` | `eager` | **PASS** | ppl=20.5325 vs 20.5327 (0.0009%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for FP8_channel on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `gguf` | `gguf_q4_0` | `eager` | **PASS** | ppl=25.2525 vs 25.2525 (0.0001%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for GGUF_Q4_0 on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `gguf` | `gguf_q8_0` | `eager` | **PASS** | ppl=21.6398 vs 21.6381 (0.0081%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for GGUF_Q8_0 on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `gguf` | `gguf_q6_k` | `eager` | **PASS** | ppl=21.5887 vs 21.5857 (0.0141%) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for GGUF_Q6_K on Qwen2.5-0.5B-Instruct. |
| `qwen2` | `gguf` | `mixed_int4_5_q5_0` | `eager` | **UNSUPPORTED** | GGML tensor type 'Q5_0' has no native CuTile kernel (blk.0.attn_q.weight) | `benchmarks/validation_artifacts/v3.2.0/phase15_quant_real/manifest.json` | Representative quantization parity cell for GGUF_Q4_K_M on Qwen2.5-0.5B-Instruct. |
| `llama` | `safetensors` | `gptq_int4_desc_act` | `hybrid_streamed` | **FAIL** | decode=3.88 tok/s, cos=0.999998, ppl=4.8154 vs 4.8143, greedy=4/5 | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | 80L Stage -1 PCIe streaming cell (55 HBM + 25 DDR5); misses strict 5/5 256-tok greedy at 4/5. |
| `llama` | `safetensors` | `fp16` | `eager` | **UNSUPPORTED** | ~140 GB FP16 weights exceed 32 GB VRAM + 62.3 GB host RAM | `docs/OPERATIONAL_LIMITS.md` | Explicit capacity boundary for 70B unquantized FP16 on a single RTX 5090 host. |
| `llama3` | `hf_transformers` | `fp16` | `eager` | **PASS** | cos=0.999996, max_diff=0.03125, greedy=5/5 | `benchmarks/validation_artifacts/v3.5.0/phase18_coverage/compatibility_matrix.json` | All-layer scaled Llama-3 RoPE real-checkpoint cell (Llama-3.2-1B-Instruct). |
| `mixtral` | `safetensors` | `gptq_int4_desc_act` | `cuda_graph` | **FAIL** | decode=43.69 tok/s, cos=0.999994, ppl=4.3437 vs 4.3447, greedy=0/5 | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | Sparse MoE 32L GPTQ + native cutile_moe_router_topk; misses strict 256-tok greedy (0/5) due to router boundary ties. |
| `qwen2_moe` | `synthetic_weights` | `fp16` | `eager` | **NOT RUN** | synthetic_native=True, forbidden_aten=0 | `benchmarks/validation_artifacts/v3.5.0/phase18_coverage/compatibility_matrix.json` | SYNTHETIC-ONLY: no ungated <16 GB FP16 checkpoint fits side-by-side with reference in 32 GB VRAM. |
| `deepseek_moe` | `synthetic_weights` | `fp16` | `eager` | **NOT RUN** | synthetic_native=True, forbidden_aten=0 | `benchmarks/validation_artifacts/v3.5.0/phase18_coverage/compatibility_matrix.json` | SYNTHETIC-ONLY: no ungated <16 GB FP16 checkpoint fits side-by-side with reference in 32 GB VRAM. |
| `vit` | `hf_transformers` | `fp16` | `eager` | **PASS** | {"cls_logit_cos_sim": 1.0, "max_abs_diff": 0.00391} | `benchmarks/validation_artifacts/v3.5.0/phase18_coverage/compatibility_matrix.json` | 12L ViT-B/16 native patch GEMM + erf-GELU real-checkpoint cell. |
| `clip_vision` | `hf_transformers` | `fp16` | `eager` | **PASS** | {"pooler_cos_sim": 0.999989, "max_abs_diff": 0.03711} | `benchmarks/validation_artifacts/v3.5.0/phase18_coverage/compatibility_matrix.json` | 12L CLIP-ViT-B/32 native pooler + QuickGELU real-checkpoint cell. |
| `siglip_vision` | `hf_transformers` | `fp16` | `eager` | **FAIL** | {"emb_cos_sim": 0.999979, "max_abs_diff": 0.125} | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | 12L SigLIP vision encoder; max_diff=0.125 exceeds strict 0.05 gate. |
| `whisper_encoder` | `hf_transformers` | `fp16` | `eager` | **FAIL** | {"emb_cos_sim": 0.999991, "max_abs_diff": 0.52344} | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | 4L Whisper audio encoder via cutile_conv2d; max_diff=0.52344 exceeds strict 0.1 gate. |
| `llava` | `hf_transformers` | `fp16` | `eager` | **PASS** | {"logit_cos_sim": 1.0, "max_abs_diff": 0.0156, "greedy_exact_matches": 1, "greedy_total_prompts": 1, "greedy_tokens_per_prompt": 16, "greedy_tok_match_pct": 100.0} | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | 55L end-to-end CLIP + projector + Llama multimodal native cell. |
| `dit` | `diffusers` | `fp16` | `eager` | **FAIL** | {"output_cos_sim": 0.997016, "max_abs_diff": 0.05908} | `benchmarks/validation_artifacts/v3.5.0/phase18_regression/regress_full.json` | 28L DiT-XL/2-256 diffusion denoiser with d_head=72 FlashAttention; cos=0.997016 misses strict 0.9999 gate. |
| `vit` | `hf_transformers` | `fp16` | `speculative` | **UNSUPPORTED** | Non-autoregressive bidirectional encoder | `docs/OPERATIONAL_LIMITS.md` | Speculative token drafting does not apply to vision encoders. |
| `mistral` | `safetensors` | `gptq_int4_desc_act` | `hybrid_streamed` | **NOT RUN** | RTX 4060 (sm_89, 8 GB) deferred by user; UNVALIDATED | `scripts/run_laptop_4060.sh` | Laptop 4060 8 GB validation was deferred; one-command runner & importer prepared. |

---

## Phase 26 Real-Checkpoint Architecture Qualification (`v4.2.0`)

Source: [`benchmarks/validation_artifacts/v4.2.0/coverage_matrix.json`](../benchmarks/validation_artifacts/v4.2.0/coverage_matrix.json) (`8a111dc`, `NVIDIA GeForce RTX 5090 sm_120`, `trust_remote_code=False`, `local_files_only=True`, unclamped FP64 cosine). **Native Dispatch** and **Numerical Parity** are reported in strictly separate columns; all 18 audited paths emit `0` forbidden ATen compute ops and establish coverage for those named checkpoints and execution paths rather than universal support.

| Family | Model ID | Checkpoint | Execution Path | Native Dispatch | Numerical Parity | Key Parity Metric |
|---|---|---|---|---|---|---|
| `decoder_only` | `llama_3_2_1b` | `unsloth/Llama-3.2-1B-Instruct` | CUDA Graph + paged KV | **PASS** | **PASS** | `cos=0.999994`, `diff_sp=0.0`, `graph=96/96` |
| `decoder_only` | `mistral_7b_gptq` | `/home/arrhat/models/mistral_7b_4bit` | CUDA Graph (`NativeModelRuntime`) | **PASS** | **PASS** | `cos=0.999999`, `max_abs=0.013672`, `graph=96/96` |
| `decoder_only` | `qwen2_5_0_5b` | `Qwen/Qwen2.5-0.5B` | CUDA Graph + paged KV | **PASS** | **PASS** | `cos=0.999998`, `diff_sp=0.0`, `graph=96/96` |
| `decoder_only` | `gemma_2b_it` | `unsloth/gemma-2b-it` | CUDA Graph + paged KV | **PASS** | **PASS** | `cos=1.000000`, `diff_sp=0.0`, `graph=96/96` |
| `decoder_only` | `phi3_mini_4k` | `microsoft/Phi-3-mini-4k-instruct` | CUDA Graph + paged KV | **PASS** | **PASS** | `cos=1.000000`, `diff_sp=0.0`, `graph=96/96` |
| `decoder_only` | `phi_1_5` | `microsoft/phi-1_5` | Eager native + paged KV | **PASS** | **PASS** | `cos=0.999997`, `diff_sp=0.0` |
| `moe` | `mixtral_8x7b_gptq` | `/var/tmp/arrhat_models/mixtral_8x7b_4bit` | Eager native GPTQ + paged KV | **PASS** | **PASS** | `pref_cos=0.999999`, `dec_cos=1.000000`, `0` host syncs |
| `moe` | `deepseek_moe_3b` | `estrogen/DeepSeekMoE-3B` | Eager native FP16 (`use_mla=False`, composed `Llama+DeepseekV2Moe` ref) | **PASS** | **PASS** | `cos=0.999890`, `diff_sp=0.0`, `0` host syncs |
| `moe` | `qwen1_5_moe_a2_7b_gptq` | `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | Eager native GPTQ + paged KV (`Qwen2MoeForCausalLM` CPU BF16 ref) | **PASS** | **PASS** | `cos=0.999374` (vs BF16 ref), `cos_pt=0.999999` |
| `vision` | `vit_base_patch16_224` | `google/vit-base-patch16-224` | Eager native forward | **PASS** | **PASS** | `cos=0.999999`, `last_block=0.999998`, top1 match |
| `vision` | `siglip_base_patch16_224` | `google/siglip-base-patch16-224` | Eager native + MAP pooling head | **PASS** | **PASS** | `enc_cos=0.999971`, `pool_cos=0.999999` |
| `vision` | `clip_vit_base_patch32` | `openai/clip-vit-base-patch32` | Eager native + `visual_projection` | **PASS** | **PASS** | `cos=0.999999`, `max_abs=0.004395` |
| `audio_seq2seq` | `whisper_tiny_seq2seq` | `openai/whisper-tiny` | Eager native enc + cross/self-attn gen | **PASS** | **PASS** | `enc_cos=0.999996`, `dec_cos=0.999988`, `19/19` tokens |
| `audio_seq2seq` | `speech2text_small_seq2seq` | `facebook/s2t-small-librispeech-asr` | Eager native ConvSubsampler + gen | **PASS** | **PASS** | `enc_cos=0.999959`, `dec_cos=0.999999`, `19/19` tokens |
| `multimodal` | `smolvlm_256m` | `HuggingFaceTB/SmolVLM-256M-Instruct` | Eager native SigLIP + pixel shuffle + Llama3 | **PASS** | **PASS** | `pref=0.999994`, `dec=1.000000`, decode vision stages=`0` |
| `multimodal` | `llava_1_5_7b` | `llava-hf/llava-1.5-7b-hf` | Eager native CLIP + 2L MLP + Llama2 | **PASS** | **PASS** | `pref=1.000000`, `dec=0.999999`, decode vision stages=`0` |
| `diffusion` | `dit_xl_2_256` | `facebook/DiT-XL-2-256` | Native denoiser only (`host DDIM/CFG; VAE excl.`) | **PASS** | **PASS** | `1-step=1.000000`, `10-step=0.999530` |
| `diffusion` | `pixart_sigma_xl_2_256` | `PixArt-alpha/PixArt-Sigma-XL-2-256x256` | Native denoiser only (`host DDIM/CFG; T5/VAE excl.`) | **PASS** | **PASS** | `1-step=0.999999`, `10-step=0.998692` |
| `distributed` | Phase 27 | Multi-GPU TP / PP / EP / NCCL | Deferred (`BLOCKED: hardware`) | **UNRUN** | **UNRUN** | Single-GPU scope only |
