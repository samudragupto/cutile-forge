# Phase 26 Multi-Prefix CUDA Graph Replay vs. Eager Parity Verification

- Tested Source SHA: `8a111dc5c5c2f326b7af5027211019f893be6562` | `cutile_forge` Tree SHA: `111aa0536330d9703966c8f4de45d3bc0350dcff` | Overall: **PASS**
- Protocol: 3 shared prefixes crossing `block_size=16` boundaries (`len=19, 48, 64`) x 32 decode steps = **96 steps/model**.

| Model ID | Runtime | Buckets Replayed | Fallbacks | Replay Forbidden ATen | Token Parity | Min Logits Cosine (FP64) | Max Logits Abs Diff |
|---|---|---|---:|---:|---|---:|---:|
| `gemma_2b_it` | `NativeFP16DecoderRuntime` | `[256]` | 0 | 0 | 96/96 | 1.00000000 | 0.000000 |
| `llama_3_2_1b` | `NativeFP16DecoderRuntime` | `[256]` | 0 | 0 | 96/96 | 1.00000000 | 0.000000 |
| `mistral_7b_gptq` | `NativeModelRuntime` | `[256]` | 0 | 0 | 96/96 | 1.00000000 | 0.000000 |
| `phi3_mini_4k` | `NativeFP16DecoderRuntime` | `[256]` | 0 | 0 | 96/96 | 1.00000000 | 0.000000 |
| `qwen2_5_0_5b` | `NativeFP16DecoderRuntime` | `[256]` | 0 | 0 | 96/96 | 1.00000000 | 0.000000 |
