# Phase 29D Audit & Baseline: GQA-Aware Attention and KV Layout

- **Worktree:** `/var/tmp/arrhat_models/cutile_forge_p29` (branch `phase29-v5.1.0`)
- **Base Commit (`v5.0.0`):** `d14ad846ba28441a384b4064a9c41a807ab99001`
- **Audited Code Commit (`HEAD` at measurement):** `6a8022db2436ef11104f9c7805943a01e875d764` (`6a8022d`)
- **Kernel Changes Made During Audit:** **NONE (`0` lines modified under `cutile_forge/`)**
- **Hardware:** `NVIDIA GeForce RTX 5090 (sm_120)`
- **Artifacts:** [audit_phase29d_gqa_baseline.py](file:///var/tmp/arrhat_models/cutile_forge_p29/benchmarks/production/audit_phase29d_gqa_baseline.py), [29d_gqa_audit_baseline.json](file:///var/tmp/arrhat_models/cutile_forge_p29/phase29/29d_eval/29d_gqa_audit_baseline.json)

---

## 1. Measurement Method (Stated Prior to Measurement)

1. **Hardware Performance Counter Probe (`ncu`):**
   - Invoked `ncu --metrics dram__bytes_read.sum --launch-count 1 ...`: returned **`ERR_NVGPUCTRPERM`** (*non-root user lacks permission to access NVIDIA GPU Performance Counters on device 0*; recorded as **BLOCKED** without any permission bypass).
2. **Analytic KV-Bytes-Read Derivation:**
   - For current CUDA-graphed paged/linear decode (`attention_gqa_decode_pos_kernel` in [attention_gqa.py](file:///var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/kernels/attention_gqa.py#L448-L613)), the launch grid is `(1, B * H_q, 1)` (`1` CTA per `(batch_slot, query_head)`).
   - Each CTA computes `bh_kv = bh_q // gqa_ratio`, `kv_h = bh_kv % h_kv` and independently executes `ct.gather` (paged) or `ct.load` (linear) on `k_ptr` and `v_ptr` across all KV tiles in `[start_tile, loop_tiles)`.
   - Therefore:
     - **Unique live KV bytes per decode step (`L` layers, effective window `S_eff = min(S_kv, W)`):**
       `unique_kv_bytes = L * B * H_kv * S_eff * 2 * D * elem_bytes` (`elem_bytes = 2` for FP16)
     - **Analytic KV bytes issued by CTAs per decode step:**
       `issued_kv_bytes = L * B * H_q * S_eff * 2 * D * elem_bytes = G * unique_kv_bytes` (`G = H_q / H_kv` redundancy factor)
     - **Query-head MMA row utilization:** `bq = 16` with 1 active query row per CTA = **`6.25%` (`1/16`)**.
3. **Empirical Real-Checkpoint Protocol (`N = 7` runs, RTX 5090):**
   - Four real GQA checkpoints covering `G in {4, 7, 8}` (`Qwen/Qwen2.5-0.5B`, `unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-2b-it`, and `/home/arrhat/models/mistral_7b_4bit`) loaded sequentially into `ModelLifecycleManager` with `DynamicBlockPool` (`kv_dtype="fp16"`, `block_size=16`, CUDA Graphs enabled).
   - At each `(B, S_kv)`:
     - Measured isolated `L`-layer `fused_attention_gqa_decode_pos` latency (`N = 7` trials × `30` repetitions after warmup via `torch.cuda.Event`), computing both `effective_unique_kv_bw_gbps = unique_kv_bytes / (attn_ms * 1e6)` and `issued_kv_bw_gbps = issued_kv_bytes / (attn_ms * 1e6)`.
     - Measured full CUDA-graphed `decode_slots_step` latency and aggregate throughput (`tok/s`, `N = 7` trials × `32` steps after warmup, Student-t `df = 6` 95% CIs) and attention's exact share of the end-to-end decode step (`attn_kernel_ms / e2e_decode_step_ms`).

---

## 2. Per-Model Kernel & KV-Load Audit (All Local Regression & Phase 26 Checkpoints)

Every serving model in both [`NativeFP16DecoderRuntime`](file:///var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/runtime/native_fp16_engine.py#L483-L499) and [`NativeModelRuntime`](file:///var/tmp/arrhat_models/cutile_forge_p29/cutile_forge/runtime/native_engine.py#L619-L635) uses **`attention_gqa_decode_pos_kernel`** (`grid = (1, B * H_q, 1)`) for CUDA-graphed decode, **`attention_gqa_paged_prefill_kernel`** (`grid = (cdiv(S_q, bq), B * H_q, 1)`) for paged prefill, and (on non-graphed eager `s_q == 1, s_kv >= 2048` paths) **`flash_decoding_split_kv_kernel`** (`grid = (eff_splits, B * H_q, 1)`). **In every kernel, K and V are indexed via `bh_q // gqa_ratio` and loaded once per query head (`G`× redundant loads for every GQA model):**

| Checkpoint (`config.json`) | `model_type` | `L` | `H_q : H_kv` | `G` | `D` | `W` | Decode Attention Kernel | KV Load Policy | Unique KV (`B=1`, `S=2048`) | Issued KV (`B=1`, `S=2048`) | Unique KV (`B=16`, `S=2048`) | Issued KV (`B=16`, `S=2048`) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B` | `qwen2` | 24 | 14 : 2 | **7** (odd) | 64 | 32768 | `attention_gqa_decode_pos_kernel` | **Once/Q-head (7×)** | 24.00 MB | **168.00 MB** | 384.00 MB | **2,688.00 MB** |
| `HuggingFaceTB/SmolVLM-256M-Instruct` | `idefics3` | 30 | 9 : 3 | **3** (odd) | 64 | — | `attention_gqa_decode_pos_kernel` | **Once/Q-head (3×)** | 45.00 MB | **135.00 MB** | 720.00 MB | **2,160.00 MB** |
| `unsloth/gemma-2b-it` | `gemma` | 18 | 8 : 1 | **8** (MQA) | 256 | — | `attention_gqa_decode_pos_kernel` | **Once/Q-head (8×)** | 36.00 MB | **288.00 MB** | 576.00 MB | **4,608.00 MB** |
| `Mistral-7B-4bit` | `mistral` | 32 | 32 : 8 | **4** | 128 | 4096 | `attention_gqa_decode_pos_kernel` | **Once/Q-head (4×)** | 256.00 MB | **1,024.00 MB** | 4,096.00 MB | **16,384.00 MB** |
| `Mixtral-8x7B-4bit` | `mixtral` | 32 | 32 : 8 | **4** | 128 | 4096 | `attention_gqa_decode_pos_kernel` | **Once/Q-head (4×)** | 256.00 MB | **1,024.00 MB** | 4,096.00 MB | **16,384.00 MB** |
| `unsloth/Llama-3.2-1B-Instruct` | `llama` | 16 | 32 : 8 | **4** | 64 | — | `attention_gqa_decode_pos_kernel` | **Once/Q-head (4×)** | 64.00 MB | **256.00 MB** | 1,024.00 MB | **4,096.00 MB** |
| `Llama-2-70B-4bit` | `llama` | 80 | 64 : 8 | **8** | 128 | — | `attention_gqa_decode_pos_kernel` | **Once/Q-head (8×)** | 640.00 MB | **5,120.00 MB** | 10,240.00 MB | **81,920.00 MB** |
| `Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` | `qwen2_moe` | 24 | 16 : 16 | **1** (MHA) | 128 | 32768 | `attention_gqa_decode_pos_kernel` | 1/KV-head (1×) | 384.00 MB | 384.00 MB | 6,144.00 MB | 6,144.00 MB |
| `estrogen/DeepSeekMoE-3B` | `deepseek_v2` | 12 | 10 : 10 | **1** (MHA) | 128 | — | `attention_gqa_decode_pos_kernel` | 1/KV-head (1×) | 120.00 MB | 120.00 MB | 1,920.00 MB | 1,920.00 MB |
| `microsoft/Phi-3-mini-4k-instruct` | `phi3` | 32 | 32 : 32 | **1** (MHA) | 96 | 2047 | `attention_gqa_decode_pos_kernel` | 1/KV-head (1×) | 768.00 MB | 768.00 MB | 12,288.00 MB | 12,288.00 MB |
| `microsoft/phi-1_5` | `phi` | 24 | 32 : 32 | **1** (MHA) | 64 | — | `attention_gqa_decode_pos_kernel` | 1/KV-head (1×) | 384.00 MB | 384.00 MB | 6,144.00 MB | 6,144.00 MB |
| `openai/clip-vit-base-patch32` | `clip` | 12 | 8 : 8 | **1** (MHA) | 64 | — | `attention_gqa_kernel` (prefill/enc) | 1/KV-head (1×) | 48.00 MB | 48.00 MB | 768.00 MB | 768.00 MB |
| `google/vit-base-patch16-224` | `vit` | 12 | 12 : 12 | **1** (MHA) | 64 | — | `attention_gqa_kernel` (prefill/enc) | 1/KV-head (1×) | 72.00 MB | 72.00 MB | 1,152.00 MB | 1,152.00 MB |

---

## 3. Measured Real-Checkpoint Decode & KV-Bytes-Read Baselines (`N = 7`, RTX 5090)

### A. `Qwen/Qwen2.5-0.5B` (`L=24, H_q=14, H_kv=2, G=7, D=64, native_fp16`)

| `B` | `S_kv` | Unique KV | Issued KV (`7x`) | Attn Kernel ms (95% CI) | Step ms | Attn Share | Unique BW | Issued BW | E2E Decode `tok/s` (95% CI) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 512 | 6.00 MB | 42.00 MB | `0.336` `[0.335, 0.337]` | `1.369` | `24.6%` | `18.7 GB/s` | `131.0 GB/s` | `730.6` `[724.1, 737.0]` |
| 1 | 2048 | 24.00 MB | 168.00 MB | `0.940` `[0.925, 0.955]` | `1.901` | `49.5%` | `26.8 GB/s` | `187.4 GB/s` | `526.2` `[521.9, 530.5]` |
| 8 | 512 | 48.00 MB | 336.00 MB | `0.340` `[0.340, 0.340]` | `1.418` | `24.0%` | `148.1 GB/s` | `1,036.5 GB/s` | `5,642.3` `[5634.4, 5650.2]` |
| 8 | 2048 | 192.00 MB | 1,344.00 MB | `0.981` `[0.972, 0.990]` | `1.958` | `50.1%` | `205.2 GB/s` | `1,436.7 GB/s` | `4,086.4` `[4028.8, 4144.1]` |
| 16 | 512 | 96.00 MB | 672.00 MB | `0.400` `[0.399, 0.401]` | `1.498` | `26.7%` | `251.6 GB/s` | `1,761.2 GB/s` | `10,683.8` `[10584.8, 10782.8]` |
| 16 | 2048 | 384.00 MB | 2,688.00 MB | `1.183` `[1.157, 1.208]` | `2.167` | `54.6%` | `340.5 GB/s` | `2,383.5 GB/s` | `7,383.3` `[7309.5, 7457.1]` |
| 32 | 512 | 192.00 MB | 1,344.00 MB | `0.632` `[0.631, 0.633]` | `2.076` | `30.4%` | `318.7 GB/s` | `2,231.1 GB/s` | `15,414.5` `[15405.1, 15423.9]` |
| 32 | 2048 | 768.00 MB | 5,376.00 MB | `2.195` `[2.099, 2.290]` | `3.584` | **`61.2%`** | `366.9 GB/s` | `2,568.7 GB/s` | `8,928.2` `[8863.9, 8992.4]` |

### B. `unsloth/Llama-3.2-1B-Instruct` (`L=16, H_q=32, H_kv=8, G=4, D=64, native_fp16`)

| `B` | `S_kv` | Unique KV | Issued KV (`4x`) | Attn Kernel ms (95% CI) | Step ms | Attn Share | Unique BW | Issued BW | E2E Decode `tok/s` (95% CI) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 512 | 16.00 MB | 64.00 MB | `0.224` `[0.223, 0.225]` | `2.146` | `10.4%` | `74.8 GB/s` | `299.4 GB/s` | `466.2` `[455.7, 476.7]` |
| 1 | 2048 | 64.00 MB | 256.00 MB | `0.621` `[0.592, 0.651]` | `2.425` | `25.6%` | `108.0 GB/s` | `432.0 GB/s` | `412.4` `[412.2, 412.7]` |
| 8 | 512 | 128.00 MB | 512.00 MB | `0.271` `[0.270, 0.271]` | `2.257` | `12.0%` | `496.1 GB/s` | `1,984.3 GB/s` | `3,557.0` `[3353.8, 3760.2]` |
| 8 | 2048 | 512.00 MB | 2,048.00 MB | `0.765` `[0.754, 0.777]` | `2.579` | `29.7%` | `701.6 GB/s` | `2,806.6 GB/s` | `3,101.8` `[3091.4, 3112.1]` |
| 16 | 512 | 256.00 MB | 1,024.00 MB | `0.487` `[0.486, 0.487]` | `2.510` | `19.4%` | `551.5 GB/s` | `2,206.1 GB/s` | `6,400.7` `[5993.7, 6807.6]` |
| 16 | 2048 | 1,024.00 MB | 4,096.00 MB | `1.426` `[1.420, 1.433]` | `3.338` | `42.7%` | `752.8 GB/s` | `3,011.2 GB/s` | `4,793.7` `[4785.4, 4802.0]` |
| 32 | 512 | 512.00 MB | 2,048.00 MB | `0.754` `[0.754, 0.754]` | `3.105` | `24.3%` | `711.8 GB/s` | `2,847.2 GB/s` | `10,329.2` `[9861.5, 10796.9]` |
| 32 | 2048 | 2,048.00 MB | 8,192.00 MB | `2.656` `[2.647, 2.665]` | `4.977` | **`53.4%`** | `808.6 GB/s` | `3,234.2 GB/s` | `6,436.0` `[6230.6, 6641.4]` |

### C. `unsloth/gemma-2b-it` (`L=18, H_q=8, H_kv=1, G=8, D=256, native_fp16`)

| `B` | `S_kv` | Unique KV | Issued KV (`8x`) | Attn Kernel ms (95% CI) | Step ms | Attn Share | Unique BW | Issued BW | E2E Decode `tok/s` (95% CI) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 512 | 9.00 MB | 72.00 MB | `0.916` `[0.887, 0.945]` | `4.373` | `20.9%` | `10.3 GB/s` | `82.4 GB/s` | `229.2` `[218.6, 239.9]` |
| 1 | 2048 | 36.00 MB | 288.00 MB | `2.790` `[2.786, 2.794]` | `6.302` | `44.3%` | `13.5 GB/s` | `108.2 GB/s` | `158.8` `[154.6, 163.0]` |
| 8 | 512 | 72.00 MB | 576.00 MB | `0.968` `[0.968, 0.969]` | `4.431` | `21.9%` | `78.0 GB/s` | `623.8 GB/s` | `1,805.8` `[1785.3, 1826.3]` |
| 8 | 2048 | 288.00 MB | 2,304.00 MB | `3.369` `[3.257, 3.481]` | `6.886` | `48.9%` | `89.6 GB/s` | `717.1 GB/s` | `1,161.9` `[1148.1, 1175.7]` |
| 16 | 512 | 144.00 MB | 1,152.00 MB | `1.071` `[1.058, 1.085]` | `4.703` | `22.8%` | `140.9 GB/s` | `1,127.6 GB/s` | `3,407.3` `[3278.1, 3536.6]` |
| 16 | 2048 | 576.00 MB | 4,608.00 MB | `3.832` `[3.825, 3.838]` | `7.557` | **`50.7%`** | `157.6 GB/s` | `1,260.9 GB/s` | `2,119.0` `[2059.9, 2178.2]` |

### D. `Mistral-7B-4bit` (`L=32, H_q=32, H_kv=8, G=4, D=128, W=4096, native_gptq`)

| `B` | `S_kv` | Unique KV | Issued KV (`4x`) | Attn Kernel ms (95% CI) | Step ms | Attn Share | Unique BW | Issued BW | E2E Decode `tok/s` (95% CI) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 512 | 64.00 MB | 256.00 MB | `0.567` `[0.563, 0.571]` | `4.456` | `12.7%` | `118.3 GB/s` | `473.2 GB/s` | `224.6` `[218.2, 231.0]` |
| 1 | 2048 | 256.00 MB | 1,024.00 MB | `1.972` `[1.919, 2.025]` | `5.680` | `34.7%` | `136.1 GB/s` | `544.5 GB/s` | `176.1` `[175.6, 176.5]` |
| 8 | 512 | 512.00 MB | 2,048.00 MB | `0.775` `[0.775, 0.775]` | `4.672` | `16.6%` | `692.8 GB/s` | `2,771.3 GB/s` | `1,712.9` `[1680.2, 1745.5]` |
| 8 | 2048 | 2,048.00 MB | 8,192.00 MB | `2.226` `[2.226, 2.226]` | `6.236` | `35.7%` | `964.7 GB/s` | `3,858.7 GB/s` | `1,284.0` `[1246.3, 1321.7]` |
| 16 | 512 | 1,024.00 MB | 4,096.00 MB | `1.376` `[1.358, 1.393]` | `5.397` | `25.5%` | `780.6 GB/s` | `3,122.3 GB/s` | `2,971.7` `[2832.0, 3111.4]` |
| 16 | 2048 | 4,096.00 MB | 16,384.00 MB | `4.405` `[4.246, 4.564]` | `8.437` | **`52.2%`** | `975.0 GB/s` | `3,900.1 GB/s` | `1,896.9` `[1868.1, 1925.8]` |

---

## 4. Audit Verdict & Recommendation

1. **Redundant KV Loads Confirmed:** Every GQA model (`G in {3, 4, 7, 8}`) currently executes `attention_gqa_decode_pos_kernel` with `1` CTA per **query head** (`grid=(1, B*H_q, 1)`), loading every KV tile `G` independent times at `6.25%` MMA row utilization. Across the four measured real checkpoints at `S_kv = 2048` and `B = 16`–`32`, decode attention accounts for **`50.7%–61.2%`** of total end-to-end decode step latency and issues `4x–8x` redundant KV gathers (`2,568.7–3,900.1 GB/s` issued vs `157.6–975.0 GB/s` effective unique KV bandwidth).
2. **Next Step (Upon Review):** Do not close 29D as "no change required." Upon your sign-off of this audit baseline, proceed with:
   1. Committing failing **head-expanded reference parity repros** (`G in {1, 3, 4, 7, 8}`, explicitly testing non-power-of-2 `9:3` and odd `14:2`),
   2. Implementing **`attention_gqa_grouped_decode_pos_kernel`** (`grid=(1, B * H_kv, 1)`, single K/V load per `(b_idx, kv_h)` shared across all `G` query heads in the CTA MMA tile),
   3. Verifying the 29D numeric-shift policy (strict `3 PASS / 5 FAIL` unchanged on `regress --tier full` with full before/after `cos`, `max_abs_diff`, `ppl`, `greedy` table) and `N = 7` measured decode throughput / bytes-read improvement on these same real checkpoints.
