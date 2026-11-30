# Phase 26 Real-Checkpoint Architecture Qualification Matrix (18 Audited Checkpoints Across 6 Families)

- Tested Source SHA: `8a111dc5c5c2f326b7af5027211019f893be6562` | `cutile_forge` Tree SHA: `111aa0536330d9703966c8f4de45d3bc0350dcff`
- Metric: Unclamped FP64 cosine similarity (`dot(f64, f64) / (norm_f64 * norm_f64)`); greedy token match kept separate.

| ID | Family | Checkpoint | Dtype/Quant | Native Dispatch | Numerical Parity | Final Parity / Detail | Scope / Reference |
|---|---|---|---|---|---|---|---|
| `clip_vit_base_patch32` | `vision` | `openai/clip-vit-base-patch32` | `float16` | **PASS** | **PASS** | cos=0.999999 | Standard HF/GPTQ ref |
| `deepseek_moe_3b` | `moe` | `estrogen/DeepSeekMoE-3B` | `float16 (from bf16 safetensors)` | **PASS** | **PASS** | cos=0.999890 | composed_transformers (LlamaForCausalLM + DeepseekV2Moe, trust_remote_code=False) |
| `dit_xl_2_256` | `diffusion` | `facebook/DiT-XL-2-256` | `float16` | **PASS** | **PASS** | 1-step=1.000000, 10-step=0.999530 | native_denoiser_only (host/PyTorch DDIMScheduler + CFG blend; VAE excluded) |
| `gemma_2b_it` | `decoder_only` | `unsloth/gemma-2b-it` | `float16` | **PASS** | **PASS** | cos=1.000000 | Standard HF/GPTQ ref |
| `llama_3_2_1b` | `decoder_only` | `unsloth/Llama-3.2-1B-Instruct` | `float16` | **PASS** | **PASS** | cos=0.999994 | Standard HF/GPTQ ref |
| `llava_1_5_7b` | `multimodal` | `llava-hf/llava-1.5-7b-hf` | `float16` | **PASS** | **PASS** | pref=1.000000, dec=0.999999, vis_dec=0 | Standard HF/GPTQ ref |
| `mistral_7b_gptq` | `decoder_only` | `/home/arrhat/models/mistral_7b_4bit` | `gptq_int4` | **PASS** | **PASS** | cos=0.999999 | Standard HF/GPTQ ref |
| `mixtral_8x7b_gptq` | `moe` | `/var/tmp/arrhat_models/mixtral_8x7b_4bit` | `gptq_int4` | **PASS** | **PASS** | cos=1.000000 | Standard HF/GPTQ ref |
| `phi3_mini_4k` | `decoder_only` | `microsoft/Phi-3-mini-4k-instruct` | `float16` | **PASS** | **PASS** | cos=1.000000 | Standard HF/GPTQ ref |
| `phi_1_5` | `decoder_only` | `microsoft/phi-1_5` | `float16` | **PASS** | **PASS** | cos=0.999997 | Standard HF/GPTQ ref |
| `pixart_sigma_xl_2_256` | `diffusion` | `PixArt-alpha/PixArt-Sigma-XL-2-256x256` | `float16` | **PASS** | **PASS** | 1-step=0.999999, 10-step=0.998692 | native_denoiser_only (host/PyTorch DDIMScheduler + CFG blend; T5/VAE excluded) |
| `qwen1_5_moe_a2_7b_gptq` | `moe` | `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | `gptq_int4` | **PASS** | **PASS** | cos=0.999374 | dequantized_cpu_bf16_transformers (Qwen2MoeForCausalLM) |
| `qwen2_5_0_5b` | `decoder_only` | `Qwen/Qwen2.5-0.5B` | `float16` | **PASS** | **PASS** | cos=0.999998 | Standard HF/GPTQ ref |
| `siglip_base_patch16_224` | `vision` | `google/siglip-base-patch16-224` | `float16` | **PASS** | **PASS** | cos=0.999999 | Standard HF/GPTQ ref |
| `smolvlm_256m` | `multimodal` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `float16` | **PASS** | **PASS** | pref=0.999994, dec=1.000000, vis_dec=0 | Standard HF/GPTQ ref |
| `speech2text_small_seq2seq` | `audio_seq2seq` | `facebook/s2t-small-librispeech-asr` | `float16` | **PASS** | **PASS** | enc=0.999959, tok=19/19 | Standard HF/GPTQ ref |
| `vit_base_patch16_224` | `vision` | `google/vit-base-patch16-224` | `float16` | **PASS** | **PASS** | cos=0.999999 | Standard HF/GPTQ ref |
| `whisper_tiny_seq2seq` | `audio_seq2seq` | `openai/whisper-tiny` | `float16` | **PASS** | **PASS** | enc=0.999996, tok=19/19 | Standard HF/GPTQ ref |
