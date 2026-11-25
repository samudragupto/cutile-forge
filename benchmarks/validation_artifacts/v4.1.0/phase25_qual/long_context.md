# Phase 25 Long-Context Qualification (32K / 64K / 128K on Single RTX 5090)

- Commit: `33883957b45741d1a8835375e0a171f8575f3baf`

| Model | Context | Max Pos Emb | Prefill TTFT (ms) | Decode (tok/s) | Peak VRAM (MB) | Over-Limit Reject |
|---|---:|---:|---:|---:|---:|---|
| `unsloth/Llama-3.2-1B-Instruct` | 32,768 | 131,072 | 1161.13 | 81.28 | 7903.4 | 131,088/131,073 -> ValueError (True/True) |
| `unsloth/Llama-3.2-1B-Instruct` | 65,536 | 131,072 | 2516.82 | 48.89 | 7904.4 | 131,088/131,073 -> ValueError (True/True) |
| `unsloth/Llama-3.2-1B-Instruct` | 131,072 | 131,072 | 8554.81 | 25.59 | 8016.9 | 131,088/131,073 -> ValueError (True/True) |
| `Mistral-7B-v0.1-GPTQ` | 32,768 | 32,768 | 4175.63 | 130.50 | 9022.1 | 64K/128K -> ValueError (True/True) |
| `Qwen/Qwen2.5-0.5B` | 32,768 | 32,768 | 607.47 | 60.12 | 2017.6 | 64K/128K -> ValueError (True/True) |
| `Mixtral-8x7B-GPTQ` | ceiling=32,768 | 32,768 | - | - | 24039.5 (weights) | Single-GPU 32GB bounded |
