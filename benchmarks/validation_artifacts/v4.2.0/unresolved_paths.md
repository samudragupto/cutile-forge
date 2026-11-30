# Phase 26 Unresolved Paths, Explicit Rejections, and Execution Boundaries (`v4.2.0`)

This document records every architectural feature that is explicitly rejected, excluded from the native CuTile boundary, scoped to eager native execution rather than CUDA Graph capture, or blocked on hardware in Phase 26 (`v4.2.0`).

## 1. Explicitly Rejected Architecture Features (`ArchitectureConfigContract`)

`cutile_forge/models/contracts.py` validates every config before graph lowering or weight extraction and raises `UnsupportedArchitectureFeatureError` (never silently falling back to PyTorch ATen compute ops) for:

- **DeepSeek MLA (`use_mla=True` / `kv_lora_rank` enabled without `use_mla=False`)**: Multi-head Latent Attention compressed KV projections (`kv_a_proj_with_mqa`, `kv_b_proj`, decoupled `qk_nope`/`qk_rope`) are not implemented natively in CuTile. Standard DeepSeek-MoE with GQA/MHA (`use_mla=False`, e.g., `estrogen/DeepSeekMoE-3B`) is supported natively.
- **Gemma 2 / Gemma 3 (`gemma2`, `gemma3`, soft-capping, interleaved local/global SWA)**: `attn_logit_softcapping`, `final_logit_softcapping`, pre/post-feedforward extra RMSNorm pairs (`pre_feedforward_layernorm`, `post_feedforward_layernorm`), and per-layer alternating sliding/global attention windows are rejected. Original `gemma` v1 (`unsloth/gemma-2b-it` with `GemmaRMSNorm` `1.0 + w` unit offset, $\sqrt{d}$ embedding scaling, and GeGLU) is supported natively.
- **`trust_remote_code=True`**: Custom hub Python modules are rejected across all contracts, loaders, and qualification harnesses (`local_files_only=True`, `trust_remote_code=False`).
- **Unsupported `model_type` or activation functions**: Unknown HuggingFace/Diffusers `model_type` strings or activations outside `{silu, swish, gelu, gelu_new, gelu_fast, gelu_pytorch_tanh, quick_gelu, gelu_erf, relu, geglu}` raise `UnsupportedArchitectureFeatureError`.

## 2. Native Dispatch Boundary vs. Host / External Components

- **Diffusion (`facebook/DiT-XL-2-256`, `PixArt-alpha/PixArt-Sigma-XL-2-256x256`)**:
  - **100% Native CuTile**: Complete denoiser transformer forward (`DiffusionPatchEmbedStage`, timestep + label/caption AdaLN-Zero / AdaLN-Single modulation, 28 transformer self/cross-attention + GEGLU blocks, `DiffusionOutputStage` unpatchify) dispatches zero forbidden ATen compute ops.
  - **Host / PyTorch Scheduler & Excluded Multimodal Encoders**: Classifier-free guidance (CFG) linear blending, `DDIMScheduler` multi-step noise updates, VAE latent encode/decode, and PixArt's T5 text encoder execute outside the native CuTile denoiser graph (DDIM + CFG in host/PyTorch; VAE and T5 excluded from the denoiser qualification boundary).
- **`estrogen/DeepSeekMoE-3B` Reference Config Workaround**:
  - Its `config.json` sets `"model_type": "deepseek_v2", "use_mla": false, "kv_lora_rank": null, "q_lora_rank": null`, which built-in `transformers.models.deepseek_v2.DeepseekV2Config` rejects (`StrictDataclassFieldValidationError: kv_lora_rank expected int, got NoneType`). `cutile_forge` loads the safetensors checkpoint natively via `extract_deepseek_moe_checkpoint` under `ArchitectureConfigContract.validate`, and Phase 26 qualification validates numerical parity against a built-in `transformers` `LlamaForCausalLM + DeepseekV2Moe` reference (`trust_remote_code=False`).

## 3. Eager Native Execution vs. CUDA Graph Scope

- **CUDA Graph Captured Decode**:
  - `NativeFP16DecoderRuntime`: Dense pre-RMSNorm gated-MLP FP16 decoders (`Llama`, `Qwen2`, `Gemma`, `Phi-3`). Confirmed zero-fallback bucketed CUDA Graph capture + replay across 3 prefixes × 32 steps (**`96/96`** exact tokens, `min_logits_cosine_fp64 = 1.00000000` in [`cuda_graph_vs_eager_parity.md`](cuda_graph_vs_eager_parity.md)).
  - `NativeModelRuntime`: GPTQ INT4 `Mistral-7B` (`SWA=4096`), verified **`96/96`** exact tokens against both workspace eager and layer-native eager in [`cuda_graph_vs_eager_parity.md`](cuda_graph_vs_eager_parity.md).
- **Eager Native CuTile Execution (No CUDA Graph Capture Claimed)**:
  - `Phi-1.5` (`parallel_residual=True`, `LayerNorm`, `standard` GELU MLP, partial `rotary_dim=32`).
  - All `MoE` paths (`Mixtral-8x7B-GPTQ` eager native with zero host syncs on both prefill and decode; `DeepSeekMoE-3B` eager native; `Qwen1.5-MoE-A2.7B-GPTQ` eager native).
  - All `Vision` (`ViT`, `SigLIP`, `CLIP`), `Audio Seq2Seq` (`Whisper`, `Speech2Text`), `Multimodal` (`SmolVLM`, `LLaVA`), and `Diffusion` (`DiT`, `PixArt-Sigma`) graphs execute eagerly through native CuTile kernels via `UnifiedModelExecutor` / `AudioSeq2SeqExecutor`.

## 4. Phase 27 — Blocked on Hardware

- **Distributed Multi-GPU Execution**: Tensor/pipeline/expert parallelism across GPUs, NCCL collectives, distributed KV pools, cross-GPU scheduling, and distributed failover remain **`BLOCKED: hardware`** (single NVIDIA GeForce RTX 5090 campaign scope; any multi-GPU config requests raise `UnsupportedArchitectureFeatureError`).
