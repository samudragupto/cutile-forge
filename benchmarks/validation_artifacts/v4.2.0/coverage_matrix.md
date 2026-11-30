# Phase 26 Universal Native Model Coverage Matrix (`v4.2.0-candidate`)

| ID | Family | Checkpoint | Dtype/Quant | Native Dispatch | Numerical Parity | Final Parity / Detail |
|---|---|---|---|---|---|---|
| `clip_vit_base_patch32` | `vision` | `openai/clip-vit-base-patch32` | `float16` | **PASS** | **PASS** | cos=0.999999 |
| `deepseek_moe_3b` | `moe` | `estrogen/DeepSeekMoE-3B` | `float16 (from bf16 safetensors)` | **PASS** | **PASS** | cos=0.999885 |
| `dit_xl_2_256` | `diffusion` | `facebook/DiT-XL-2-256` | `float16` | **PASS** | **PASS** | 1-step=0.999999, 10-step=0.999529 |
| `gemma_2b_it` | `decoder_only` | `unsloth/gemma-2b-it` | `float16` | **PASS** | **PASS** | cos=0.999986 |
| `llama_3_2_1b` | `decoder_only` | `unsloth/Llama-3.2-1B-Instruct` | `float16` | **PASS** | **PASS** | cos=0.999991 |
| `llava_1_5_7b` | `multimodal` | `llava-hf/llava-1.5-7b-hf` | `float16` | **PASS** | **PASS** | pref=0.999997, dec=0.999997 |
| `mistral_7b_gptq` | `decoder_only` | `/home/arrhat/models/mistral_7b_4bit` | `gptq_int4` | **PASS** | **PASS** | cos=1.0 |
| `mixtral_8x7b_gptq` | `moe` | `/var/tmp/arrhat_models/mixtral_8x7b_4bit` | `gptq_int4` | **PASS** | **PASS** | cos=0.999974 |
| `phi3_mini_4k` | `decoder_only` | `microsoft/Phi-3-mini-4k-instruct` | `float16` | **PASS** | **PASS** | cos=0.999997 |
| `phi_1_5` | `decoder_only` | `microsoft/phi-1_5` | `float16` | **PASS** | **PASS** | cos=0.999994 |
| `pixart_sigma_xl_2_256` | `diffusion` | `PixArt-alpha/PixArt-Sigma-XL-2-256x256` | `float16` | **PASS** | **PASS** | 1-step=0.999998, 10-step=0.998691 |
| `qwen1_5_moe_a2_7b_gptq` | `moe` | `Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | `gptq_int4` | **PASS** | **PASS** | cos=0.999367 |
| `qwen2_5_0_5b` | `decoder_only` | `Qwen/Qwen2.5-0.5B` | `float16` | **PASS** | **PASS** | cos=0.999995 |
| `siglip_base_patch16_224` | `vision` | `google/siglip-base-patch16-224` | `float16` | **PASS** | **PASS** | cos=0.999999 |
| `smolvlm_256m` | `multimodal` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `float16` | **PASS** | **PASS** | pref=0.999991, dec=0.999996 |
| `speech2text_small_seq2seq` | `audio_seq2seq` | `facebook/s2t-small-librispeech-asr` | `float16` | **PASS** | **PASS** | tok=19/19 |
| `vit_base_patch16_224` | `vision` | `google/vit-base-patch16-224` | `float16` | **PASS** | **PASS** | cos=0.999999 |
| `whisper_tiny_seq2seq` | `audio_seq2seq` | `openai/whisper-tiny` | `float16` | **PASS** | **PASS** | tok=19/19 |
