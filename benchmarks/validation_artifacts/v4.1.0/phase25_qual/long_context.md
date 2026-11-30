# Phase 25 Long-Context Qualification (32K / 64K / 128K on Single RTX 5090)

- Commit: `e43cda76e830824fd079707644cf47bd3307db66`
- All limit & long-context checks passed: **True**

| Model | Prompt Tokens | Decode Appended | Max Abs Pos | Total KV Tokens | Prefill TTFT (ms) | Decode (tok/s) | Peak VRAM (MB) | Limit Enforcement |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `unsloth/Llama-3.2-1B-Instruct` | 32,760 | 8 (9 gen) | 32,767 | 32,768 | 1141.81 | 81.42 | 7903.4 | graph+eager decode & prefill -> ValueError (True) |
| `unsloth/Llama-3.2-1B-Instruct` | 65,528 | 8 (9 gen) | 65,535 | 65,536 | 2518.39 | 48.92 | 7904.4 | graph+eager decode & prefill -> ValueError (True) |
| `unsloth/Llama-3.2-1B-Instruct` | 131,064 | 8 (9 gen) | 131,071 | 131,072 | 8545.60 | 25.59 | 8016.9 | graph+eager decode & prefill -> ValueError (True) |
| `Mistral-7B-v0.1-GPTQ` | 32,760 | 8 (9 gen) | 32,767 | 32,768 | 4177.62 | 131.33 | 9023.0 | 32K/64K/128K -> ValueError (True/True) |
| `Qwen/Qwen2.5-0.5B` | 32,760 | 8 (9 gen) | 32,767 | 32,768 | 606.13 | 60.12 | 2017.9 | 32K/64K/128K -> ValueError (True/True) |
| `Mixtral-8x7B-GPTQ` | - | - | - | - | - | - | - | **UNVALIDATED** (single-GPU ceiling not validated) |
