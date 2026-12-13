# CuTileForge (`v5.2.0` Single-GPU Research Inference Platform)

### *Native Tile-Fusion Compiler, Universal Quantization Engine, Multimodal Model Graph & Single-GPU OpenAI Serving on NVIDIA CuTile (`sm_89` Ada & `sm_120` Blackwell)*

[![CI](https://github.com/samudragupto/cutile-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/samudragupto/cutile-forge/actions/workflows/ci.yml)
[![Validation](https://github.com/samudragupto/cutile-forge/actions/workflows/validation.yml/badge.svg)](https://github.com/samudragupto/cutile-forge/actions/workflows/validation.yml)
[![Release](https://img.shields.io/badge/release-v5.2.0-1b365d)](https://github.com/samudragupto/cutile-forge/releases/tag/v5.2.0)
[![Tests](https://img.shields.io/badge/tests-449%20GPU%20%7C%20254%20CPU-16a34a)](tests/)
[![Parity](https://img.shields.io/badge/regress%20strict-3%20PASS%20%2F%205%20FAIL-d97706)](phase30/stop4_eval/regress_full/regress_full.json)
[![mypy](https://img.shields.io/badge/mypy-clean-0ea5e9)](cutile_forge/)
[![Container](https://img.shields.io/badge/container%20runtime-UNVALIDATED-d97706)](docs/SINGLE_GPU_DEPLOYMENT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-6c757d.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![CUDA Targets](https://img.shields.io/badge/CUDA-sm__89%20%7C%20sm__120-76B900)](https://developer.nvidia.com/cuda-toolkit)

**Authors:** [Arrhat Nag](https://github.com/samudragupto) (`@samudragupto`) and Rupesh Nasre

<p align="center">
  <a href="#abstract">Abstract</a> ·
  <a href="#pillar-i--systems-architecture--compiler-internals">Pillar I: Architecture</a> ·
  <a href="#pillar-ii--research-evaluation--empirical-benchmarks">Pillar II: Research &amp; Benchmarks</a> ·
  <a href="#29-v310--v390-production-validation-strict-parity-external-engines--phases-2223-closure">v3.9.0 Validation</a> ·
  <a href="#pillar-iii--developer-guide-serving-distributed-runtime--reproducibility">Pillar III: Developer Guide</a> ·
  <a href="#37-citation--license">Citation</a>
</p>

---

## Abstract

**CuTileForge (`v5.2.0`)** is a single-GPU research inference platform, GPU compiler, and ML systems stack built natively on NVIDIA's **CuTile Python DSL (`cuda.tile`)** targeting **Blackwell (`sm_120`)** and **Ada (`sm_89`, unvalidated in v5.2.0)**. Centered around a typed **Tile-Fusion Graph (TFG)** compiler (`8 → 3` algebraic + epilogue fusion rules), CuTileForge pairs a **zero-ATen full-step native CUDA-graph runtime** (`0` forbidden ATen compute calls, `1` full-step graph replay per decode token) with **native universal quantization kernels** (GPTQ, AWQ, GGUF `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`/`Q4_K_M`, INT8, FP8, and 2D block-scaled FP8 without load-time format conversion), a **13-family unified multimodal & diffusion model graph**, **Stage -1 PCIe DMA hybrid streaming** (`Llama-2-70B-GPTQ` on a single 32 GB GPU), **shared-block paged prefix caching + opt-in chunked prefill + grouped GQA decode**, **128K single-GPU context**, and an **OpenAI-compatible FastAPI serving layer** backed by `torch.compile(backend="cutile_forge")`.

> **Phase 30 Numerical Correctness Closure & Targeted Optimization (`v5.2.0`, Single-GPU RTX 5090 · Status Dashboard: [`PHASE30_QUALIFICATION_DASHBOARD.md`](phase30/PHASE30_QUALIFICATION_DASHBOARD.md) · [`OPERATIONAL_LIMITS.md`](docs/OPERATIONAL_LIMITS.md)):** Descends from `v5.1.0` (`d44ad0b0`) and qualifies at STOP 4 on `8c8e5ac`. **Part A Closures:** [`A1`](phase30/A1_fp8_kv_parity.md) resolves the `29G` FP8 E4M3 256-token self-consistency failure via 3D per-(head, token) FP32 scaling in `DynamicBlockPool` (**`0/2,560` per format** held-out cached-vs-uncached mismatches on `fp16`, `bf16`, `fp8_e4m3fn` — `DynamicBlockPool` `2,112.0` Mistral / `272.0` Qwen B/tok vs frozen `NativePagedKVCache` `2,056.0 B/tok`; disclosing `fp8` prefill `max_diff=0.438317` in A4, `253/1280` `fp8`-cold vs `fp16`-cold mismatches on `hel_0_mid_53`, and `-25%` FP8 decode throughput for `-228.36 MB` VRAM); [`A2`](phase30/A2_mixtral_bisect.md) is **explained (`ACCIDENTAL_NUMERICAL_SHIFT` from `b759afcd`), not fixed** (inherent FP16 near-tie flip risk remains; `1,280/1,280` deterministic); [`A3`](phase30/A3_fp8_attention_margin.md) confirms `32L 32K` FP8 stability at `N=21` (`3.8242 ms` median, `0/21 > 3.86 ms`, `CV=0.13%`, `0.66%` faster than FP16). **Part B:** [`B1`](phase30/B1_chunked_prefill_sweep.md) Opt-in chunked prefill at `chunk=512`/`budget=2048` (`enable_chunked_prefill=False` default preserved) reduces the TTFT p99 regression from `+124.7%` (29C) to `+47.9%` and brings ITL p99 to `19.5 ms`, **but still FAILS the original frozen 29C thresholds (`+15%` TTFT p99, `20.0 ms` ITL); it meets only the exploratory opt-in target and was selected in-sample on the mixed trace**; [`B2`](phase30/B2_B3_gqa_fallback_and_exact_sparsity.md) adds capture-time `CUTILE_FORCE_UNGROUPED_GQA=1` (`0/64` live Qwen mismatches, `31/31` parity) and validates synthetic `G=32` across `12/12` `fp16`/`bf16`/`fp8` variants; [`B3`](phase30/B2_B3_gqa_fallback_and_exact_sparsity.md) audits shipped exact block skipping (`3.61x–8.98x` decode and `1.15x–2.25x` prefill for `SW=4096` at 16K/32K, `SIGNIFICANT_REGRESSION` `0.49x–0.54x` on causal-only & 4K prefill; the prefill `SIGNIFICANT_REGRESSION` cells describe pre-existing `attention_gqa_kernel` loop-pipelining behavior—B3 made zero kernel edits, and the shipped prefill path is unchanged, as confirmed by the non-regressing frozen Mistral `prefill_512` gate). **STOP 4 & Open Items:** `3 PASS / 5 FAIL` strict regress, `15/15` frozen gates `PASS` (A3 `3.8242 ms` stays canonical over STOP 4 `3.2862 ms` host-load/contention shift where `C=1` was flat and `C=4`/`C=16` improved), `449` GPU / `254` CPU tests passing, `black`/`ruff`/`mypy` clean; external pinned `vLLM 0.34.0`/`SGLang 0.5.23` (`-15.3%` to `-18.0%` throughput deficit, no competitive claims), Phase 21.1 encoder gate calibration `OPEN`, Phase 27 `BLOCKED: hardware`, containers `UNVALIDATED`.
>
> **Phase 29 Intelligent Memory & Scheduling Runtime (`v5.1.0`, Single-GPU RTX 5090 · Frozen `v5.1.0` Dashboard: [`29F_QUALIFICATION_DASHBOARD.md`](phase29/29F_QUALIFICATION_DASHBOARD.md) · Validation & External Comparison: [`29G_VALIDATION_AND_EXTERNAL_REPORT.md`](phase29/29G_VALIDATION_AND_EXTERNAL_REPORT.md) · [`OPERATIONAL_LIMITS.md`](docs/OPERATIONAL_LIMITS.md)):** Descends from `v5.0.0` (`d14ad846`). **Measured improvements:** `29B` shared-block prefix caching (`enable_prefix_cache` default `true`, tenant isolation enforced via `tenant_api_keys`) delivers `+48.53%` SP throughput (`95% CI [+8.17%, +88.88%]`), `+63.75%` TTFT p50 reduction (`[+15.20%, +112.30%]`), `1,984` shared blocks (`0` KV copies), `-41.02%` SP VRAM, and `0` isolation mismatches; `29D` grouped GQA decode (`1 < G <= 16`, no runtime opt-out, split-K & prefill unoptimized) improves `S_kv=2048` batched decode by `+47.11%` (`Qwen2.5-0.5B` `B=32`), `+39.41%` (`Llama-3.2-1B` `B=32`), `+22.54%` (`Mistral-7B-4bit` `B=16`), and `+19.34%` (`Gemma-2B-IT` `B=16`, CIs exclude zero) while retaining **`15/15` frozen `v4.0.0` gates `PASS`** ([`frozen_15_report.json`](phase29/29d_eval/frozen_15_check/frozen_15_report.json)) and unchanged **`3 PASS / 5 FAIL`** strict regression (`0` numerical shift). **Default-off opt-in (`29C`):** decode-first chunked prefill (`enable_chunked_prefill=False` default) reduces pooled active-decode ITL p99 `-56.39%` at TTFT p99 `+124.73%` cost. **Preserved `FAIL` & limitations:** `29B` 4 warm-path statistical `FAIL` rows (`R2`/`R7` retained), `29C` 3 `FAIL` dispositions (`R1` ITL `20.0227 ms`, TTFT p99 `+124.73%`, `R4`/`R6` `1968` blocks), `29G` `fp8_e4m3fn` `5 x 256` held-out parity **`FAIL`** (`80/1280` mismatches on `hel_0_mid_53` across cached & uncached paths; `fp16` & `bf16` `0/1280` `PASS`; `fp8` KV unverified beyond 64-token generation and FP8 throughput unmeasured), `29E` `DEFERRED`, Phase 27 `BLOCKED: hardware`, and containers `UNVALIDATED`.
>
> **External Comparison (`Qwen/Qwen2.5-0.5B` FP16, Pinned `vLLM 0.34.0` & `SGLang 0.5.23`, Zero Pin Drift):** On identical SSE traces (`N=3`), CuTileForge is faster on shared-prefix TTFT p50 (`12.46 ms` vs `14.69` / `26.52 ms`) and **slower** on aggregate throughput (`5,801` vs `6,950` / `6,849 tok/s` SP; `4,454` vs `5,267` / `5,308 tok/s` MX, `-15%` to `-18%`) and mixed-length ITL p50 (`3.03 ms` vs `1.68` / `1.60 ms`).
>
> **Phase 28 Single-GPU Production Platform (`v5.0.0`, RTX 5090 `sm_120` only · [`v5.0.0`](benchmarks/validation_artifacts/v5.0.0/PHASE28_PLATFORM_REPORT.md) · [`SINGLE_GPU_DEPLOYMENT.md`](docs/SINGLE_GPU_DEPLOYMENT.md)):** Scoped strictly to single-GPU serving and the measured checkpoints below (Phase 27 distributed GPU runtime remains deferred / `BLOCKED: hardware`; **container runtime execution remains `UNVALIDATED`** without an authorized GPU container host — wheel smoke or CI image publication does not validate live container runtime execution). Delivers `openai.OpenAI` compatibility (`24/24` reconnects over `Connection: close`, `max_completion_tokens`, `stop`, `stream_options={"include_usage": True}`, accurate `"stop"`/`"length"` `finish_reason`, `400/401/403/404/429/503/504`), `/ready`, `/v1/models/{id}`, `/metrics/prometheus`, `/v1/admin/models/{load,unload,swap}` **disabled by default** (`403 admin_disabled`, enabled only via explicit `--admin-api-key`), `VerifiedModelRegistry` + `ModelLifecycleManager` (concurrent `mistral-7b-4bit` + `qwen2.5-0.5b` in `7,938.21 MB` / `8,260.72 MB` peak VRAM, `8/8` concurrent greedy parity, `1,403.7 MB` reclaimed on live drain/unload, rollback on failed swap), bounded GPU autotuning + rollback, lazy-isolated platform SDK/CLI (`models`, `load`, `autotune`), a **`92.05s` (`3,852`-request) short-duration mixed-model loopback soak** (`0` errors, `0.0 MB` post-warmup drift — reported as measured short-duration soak evidence, **not** a long-duration reliability guarantee), clean **`5.0.0` wheel** isolated GPU smoke (`PASS`), **`15/15` frozen `v4.0.0` gates** (`2,986.09 tok/s` / `90.5%` HTTP non-streaming `C=64` loopback), **`18/18` Phase 26 real-checkpoint cases**, **`357 passed` GPU** / **`247 passed, 19 skipped` CPU** (core qualification on `741cf5a`; `5.0.0` admin-auth + wheel release checks verified on release commit).
>
> **Validation & Claim Separation (`v4.2.0` qualified @ `8a111dc` / [`v4.2.0`](benchmarks/validation_artifacts/v4.2.0/) · `v4.1.0` @ [`e43cda7`](benchmarks/validation_artifacts/v4.1.0/PHASE25_QUALIFICATION_REPORT.md) · `v4.0.0` @ [`406660f`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/final/before_after.json)):** Keep the three claims distinct: (1) **Phase 26 (`v4.2.0`) clears `18/18` audited real-checkpoint cases across six architecture families** ([`coverage_matrix.json`](benchmarks/validation_artifacts/v4.2.0/coverage_matrix.json): 6 dense decoders + 3 MoE + 3 Vision + 2 Audio Seq2Seq + 2 Multimodal + 2 native Diffusion denoisers, `0` forbidden ATen compute ops, unclamped FP64 cosines, `5×96/96` CUDA Graph replay parity in [`cuda_graph_vs_eager_parity.md`](benchmarks/validation_artifacts/v4.2.0/cuda_graph_vs_eager_parity.md), and explicit `0` vision stage calls on multimodal decode — evidence for the named checkpoints and execution paths, not universal model support), (2) **`15/15` original `frozen_targets.json` gates `PASS`** on `8a111dc` ([`reconciled_15_frozen_gates.md`](benchmarks/validation_artifacts/v4.2.0/reconciled_15_frozen_gates.md): `0` Mixtral routing host syncs/step at `138.29 tok/s`, `8,616.6 MB` Mistral peak VRAM `<= 8,800.0 MB`, `3.821 ms/step` 32L 32K FP8 `<= 3.86 ms`, **`2,930.15 tok/s`** = **`88.79%`** 3-boot `http_nonstream C=64` on `127.0.0.1` loopback vs `3,300.04 tok/s` in-proc), and (3) **strict unchanged 8-model regression remains `3 PASS / 5 FAIL`** in [`v4.2.0 regress_full.json`](benchmarks/validation_artifacts/v4.2.0/regress_full/regress_full.json). Historical Phase 16 `84.99%` stays `FAIL`, `Mixtral-8x7B` long-context ceiling stays `UNVALIDATED`, RTX 4060 (`sm_89`) remains `UNVALIDATED`, and multi-GPU / Phase 27 distributed validation remains deferred (`BLOCKED: hardware`).

<p align="center">
  <img src="docs/images_5090/fig9_v300_platform.png" alt="Figure 9: CuTileForge v3.0.0 Consolidated Platform Evaluation" width="100%"/>
</p>

### Key Verified Results (Honest Labels: `real-checkpoint`, `synthetic-only`, `simulated`, `NOT RUN`)

1. **Native Zero-ATen Runtime Performance (`sm_120` RTX 5090, `real-checkpoint` `Mistral-7B-v0.1-GPTQ`):**
   - Single-stream autoregressive decode reaches **`172.58 tok/s`** (**`6.11 ms`** TTFT, **`5.79 ms`** p50 ITL, **`6.08 ms`** p90 ITL, **`6.21 ms`** p99 ITL) with **`0` forbidden ATen compute calls**, **`1` full-step CUDA graph launch/token**, and **`5/5`** 256-token greedy prompt parity ([`phase9_native_runtime.csv`](benchmarks/results_5090/phase9_native_runtime.csv), [`phase13_production.csv`](benchmarks/results_5090/phase13_production.csv)).
   - Continuous native batching scales aggregate throughput to **`617.81 tok/s`** (concurrency `4`), **`2,337.90 tok/s`** (concurrency `16`), and **`2,377.11 tok/s`** (concurrency `64`); native speculative decoding reaches **`369.30–752.29 tok/s`**.
   - 32-layer Paged KV + FlashDecoding attention (`synthetic-weights`) runs in **`1.33 ms/step`** (`8K`), **`2.13 ms/step`** (`16K`), and **`3.86 ms/step`** (`32K`) for FP16 KV (`7.60 ms/step` for FP8 KV).
2. **Universal Quantization Engine (`v2.5.0`, `real-checkpoint`):** Native CuTile Tensor Core kernels across **`10+` formats** (`GPTQ` `gs=32/64/128/-1` & `desc_act`, `AWQ`, `GGUF Q4_0/Q8_0/Q4_K/Q6_K/Q4_K_M`, `INT8`, per-tensor `FP8`, and `128×128` `FP8_BLOCK`) achieve **`0.000e+00`** bit-exact reference dequantization error vs `gguf.quants`, **`96.24 TFLOPS`** (`INT8`) / **`91.77 TFLOPS`** (`FP8_BLOCK`) / **`81.17 TFLOPS`** (`AWQ`) at `M=128`, and **`0.0017%–0.0469%`** WikiText-2 perplexity drift (`0.6006%` on per-tensor FP8).
3. **Large-Model Execution on One 32 GB GPU (`real-checkpoint`):** `Mixtral-8x7B-Instruct-GPTQ` (`23.8 GB` resident) runs at **`41.83 tok/s`** (`PPL=7.48`, `25.26 GB` VRAM); `Llama-2-70B-Chat-GPTQ` (`35.3 GB`, 80L hybrid `55` HBM + `25` PCIe 5.0 streamed) runs at **`4.07 tok/s`** (`245.51 ms/tok`, **`27.44 GB`** peak VRAM, **`88.1%`** overlap, **`80.8%`** of the physical PCIe 5.0 bandwidth limit, zero OOM).
4. **13-Family Model Compatibility Matrix (`v2.6.0`):** **`6` families verified with `real-checkpoint parity`** (`Mistral-7B`, `Llama-2-70B`, `Mixtral-8x7B`, `Qwen2.5-0.5B`, `SigLIP-ViT-B/16`, `Whisper-Tiny-Encoder`, `cos >= 0.999963`) and **`7` families verified `synthetic-only`** (`Llama-3.1`, `DeepSeek-MoE EP=4`, `Qwen2-MoE`, `ViT-B/16`, `CLIP-ViT-L/14`, `LLaVA-1.5`, `DiT-S/2`).
5. **Distributed GPU Runtime (`v2.7.0`, `simulated` on 1 GPU):** Megatron-style Tensor (`TP=2/4`), Pipeline (`PP=2/4`), Expert (`EP=2/4` via `all_to_all`), `DistributedPagedKVCache`, and `CommTransport` validated for exact mathematical equivalence (`0.000e+00` diff on PP/EP/KV-cache); 1-GPU timings are explicitly labeled `simulated`.
6. **Zero-Code-Change `torch.compile(backend="cutile_forge")` & `302/302` GPU Verification Gate:** Lowers both transformer fusion graphs and standalone general tensor/vision/training ops (`1.88×` BMM, `2.05×` cumsum, `4.01×` `patch_embed`, `3.08×` `RMSNorm+SiLU`, `1.51×` multi-tensor AdamW) with **`302/302` passing tests on GPU** (`207 passed, 4 skipped` CUDA-only tests on CPU), clean `ruff`/`black`/`mypy` across `95` source modules, `0` forbidden ATen compute ops across 9 audited real-checkpoint paths, and separate strict 8-model parity tracking (**`2 PASS / 6 FAIL`**).

---

## Pillar I — Systems Architecture & Compiler Internals

### 1.1 End-to-End TFG Compiler & Runtime Pipeline

```mermaid
flowchart TD
    subgraph Frontends["Model & Graph Frontends"]
        direction TB
        FE1["SDK Graph<br/>cutile_forge.sdk.Graph"]
        FE2["ONNX Importer<br/>import_onnx_model"]
        FE3["torch.compile FX<br/>FXOpRegistry + ShapeGuard"]
        FE4["LLM Engine<br/>4-bit GPTQ / AWQ / GGUF"]
    end

    FE1 --> PM
    FE2 --> PM
    FE3 --> PM
    FE4 --> PM

    subgraph Compiler["TFG Compiler & Autotuning"]
        direction TB
        PM["TFG PassManager<br/>OpRegistry + 6 Fusion Passes"]
        OPT["LayoutStride / ConstantFold<br/>Profitability / MemoryLifetime"]
        VIS["CuTileTune v2 + CuTileVision v2<br/>TuningDB + cutile-forge inspect"]
        PM --> OPT --> VIS
    end

    VIS --> KRN

    subgraph RuntimeExec["CuTileKernels & CuTileRuntime"]
        direction TB
        KRN["CuTileKernels (cuda.tile 1.8.1)<br/>LLM Fusion / General Ops / Vision / Training+AdamW"]
        RT["CuTileRuntime<br/>PinnedHostPool + TensorStreamer + MemoryLifetimeAllocator"]
        EXEC["GPU Execution (sm_89 3-stage / sm_120 4-stage)<br/>CUDA Graphs / Persistent MoE / FlashDecoding Split-KV"]
        KRN --> EXEC
        RT <--> EXEC
    end

    EXEC --> SRV["OpenAI FastAPI Server<br/>DynamicBatcher + RadixPrefixCache + Bearer Auth + /metrics"]
```

### 1.2 Algebraic & Tile-Level Fusion Passes (`8 → 3` Kernels)

```mermaid
flowchart TB
    subgraph Unfused["Before Fusion: 8 Separate Kernels"]
        direction TB
        U1["QKV GEMM"] --> U2["GQA Attention"]
        U2 --> U3["O GEMM"]
        U3 --> U4["LayerNorm"]
        U4 --> U5["FFN-up GEMM"]
        U5 --> U6["SiLU"]
        U6 --> U7["FFN-down GEMM"]
        U7 --> U8["LayerNorm + Residual"]
    end

    subgraph Fused["After TFG Passes: 3 Fused CuTile Kernels"]
        direction TB
        F1["1. FUSED_QKV_ATTN (QKV + RoPE + FlashAttn-2)"]
        F2["2. FUSED_O_LAYERNORM (O-proj + Norm + Residual)"]
        F3["3. FUSED_FFN_NORM (Up + SiLU + Down + Norm)"]
        F1 --> F2 --> F3
    end

    Unfused -->|"6 TFG Fusion Passes"| Fused
```

CuTileForge's `cutile_forge/forge/fusion_rules.py` applies six deterministic graph rewrites over the typed `FusionGraph` IR:

| Rule | Pattern | Fused Output | Eliminated HBM Round-Trip |
|---|---|---|---|
| **R1: `QKVPackRule`** | `Q_proj + K_proj + V_proj` | `FUSED_QKV_PROJ` | 2 redundant input reads |
| **R2: `RoPEAttnRule`** | `QKV + RoPE + GQA_Attn` | `FUSED_QKV_ATTN` | Full `Q/K/V` + RoPE materialization |
| **R3: `EpilogueNormRule`** | `O_proj + Residual + RMSNorm` | `FUSED_O_LAYERNORM` | `D_model` post-attention write/read |
| **R4: `SwiGLURule`** | `Gate_GEMM + Up_GEMM + SiLU` | `FUSED_GEMM_SILU` | `D_ffn` intermediate activation (`14336`) |
| **R5: `FFNCollapseRule`** | `FUSED_GEMM_SILU + Down_GEMM` | `FUSED_FFN_3OP` *(or 2-Stage if `M>=128`)* | `D_ffn` intermediate buffer (when launch-bound) |
| **R6: `PostFFNNormRule`** | `FFN + Residual + RMSNorm` | `FUSED_FFN_NORM` | `D_model` post-FFN write/read |

### 1.3 Stage -1 PCIe DMA Weight Streamer & Hybrid HBM/DDR5 Budgeter

When a model's quantized weights exceed GPU VRAM (e.g., `Llama-2-70B-Chat-GPTQ` at `35.3 GB` on a `32 GB` RTX 5090), `HybridLayerBudgeter` pins the maximum safe prefix of transformer layers in HBM (`55` layers = `24.13 GB`) and stages the remaining tail (`25` layers = `9.74 GB`) in page-locked (`cudaHostAlloc`) host DDR5 ring buffers. During execution, **Stage -1** overlaps PCIe H2D DMA on a dedicated `copy_stream` with CuTile compute on `compute_stream` via double-buffered slots (`Slot A` / `Slot B`) and fine-grained `torch.cuda.Event` barriers:

```mermaid
sequenceDiagram
    participant CPU as "Pinned Host DDR5 (25 Streamed Layers)"
    participant DMA as "Copy Stream (PCIe 5.0 x16 - 49.09 GB/s)"
    participant GPU as "Compute Stream (170 SMs - CuTile Kernels)"

    Note over GPU: "Layers 0..54 execute 100% HBM-resident"
    CPU->>DMA: "Prefetch Layer 55 into Slot A (non_blocking=True)"
    GPU->>GPU: "Compute Layer 54 (HBM)"
    DMA-->>GPU: "Event sync (Slot A ready)"
    par Compute Layer 55 & Prefetch Layer 56
        GPU->>GPU: "Compute Layer 55 (Slot A)"
        CPU->>DMA: "Prefetch Layer 56 into Slot B"
    end
    DMA-->>GPU: "Event sync (Slot B ready)"
```

### 1.4 Native Runtime Execution Model (`NativeModelRuntime`)

To eliminate Python dispatch overhead, dynamic tensor allocations, and ATen compute fallbacks on latency-critical decode paths, `NativeModelRuntime` executes the entire transformer decode step along a deterministic static pipeline:

1. **Static Address Registry (`_DecodeGraphWorkspace`):** Preallocates all per-bucket scratchpads (`token_id`, device-side `pos_buf`, `step_buf`, `history_buf`, packed `qkv`, `swiglu_out`, `perm_d`, `perm_ffn`, and split-K LM head scratch buffers) per `batch_size`, freezing device pointers prior to graph capture.
2. **Pre-Baked Head-Major Paged KV Pointers (`NativePagedKVCache`):** Stores keys and values in head-major `(B, H_kv, S_total, D)` device pools (`fp16` or `fp8_e4m3fn`) so `apply_rope_qk_kv_write_pos` and `attention_gqa_decode_pos_kernel` index directly using device-resident `pos_buf` and `block_table_ptr` with **zero host-to-device copy (`kv_gather`) overhead**.
3. **Full-Step Native CUDA Graph (`torch.cuda.CUDAGraph`):** Captures all 32 layers (`cutile_embedding_lookup` → `cutile_rmsnorm` → packed QKV INT4 `(16, 32, 128)` dequant GEMM → `apply_rope_qk_kv_write_pos` → `fused_attention_gqa_decode_pos` → `o_proj` + residual → `cutile_rmsnorm` → `fused_swiglu_dequant` → `fused_gemm_dequant_add` → `cutile_lm_head_fused` argmax → `cutile_record_and_advance_step`) into a single graph per context bucket (`512/1024/2048/4096`), yielding **`0` forbidden ATen compute calls**, **`0` eager `ct.launch` calls**, and **`1` graph replay per token** (`171.60–172.58 tok/s`).
4. **Continuous Batch Buckets (`B = 1, 4, 16, 64`):** Captures dedicated static-shape CUDA graphs for concurrent request batches (`generate_batch`), scaling `Mistral-7B-v0.1-GPTQ` throughput to **`617.81 tok/s`** (`C=4`), **`2,337.90 tok/s`** (`C=16`), and **`2,377.11 tok/s`** (`C=64`), alongside chunked prefill interleaving and zero-copy `KV.truncate()` speculative verification.

### 1.5 Formal Cost Models & Analytical Bounds

**Equation 1 — HBM Traffic Elimination via Epilogue-to-Prologue Fusion:**
Collapsing the 8 unfused operators of a transformer block into 3 CuTile kernels eliminates intermediate activation materialization across QKV projections, attention output, FFN gate/up activations, and post-attention residuals:

$$\Delta B_{\mathrm{HBM}} = 2 \cdot M \cdot \left(3 D_{\mathrm{model}} + D_{\mathrm{ffn}} + 2 D_{\mathrm{model}}\right) \cdot \mathrm{sizeof}(\mathrm{FP16})$$

**Equation 2 — Occupancy-Guided FFN Split Criterion (`select_ffn_execution_strategy`):**
Let $M$ denote active tokens, $N_{\mathrm{SM}}$ the multiprocessor count, and $BW_{\mathrm{HBM}}$ the HBM bandwidth:

$$\mathrm{Strategy}(M, N_{\mathrm{SM}}, BW_{\mathrm{HBM}}) = \begin{cases} \mathrm{Fused\text{-}3Op\text{-}SingleKernel}\; (128\times 128\times 32), & M \le 64 \; (\mathrm{Launch\text{-}Bound}) \\ \mathrm{Pipelined\text{-}2Stage\text{-}HighOcc}\; (64\times 64\times 32), & M \ge 128 \land N_{\mathrm{SM}} \ge 100 \; (\mathrm{Occupancy\text{-}Bound}) \end{cases}$$

When $M \le 64$, kernel launch latency dominates and the single-kernel 3-op FFN delivers **8.04×–8.38×** speedup (`seq=1`). When $M \ge 128$ on high-SM Blackwell (`N_SM = 170`, `1,792 GB/s`), the 3-op kernel's register footprint throttles active CTAs per SM (`0.86×` regression at `seq=256`); splitting into `FUSED_GEMM_UP_SILU` → `GEMM_DOWN` with `(64, 64, 32)` tiles restores SM occupancy to `75%` and lifts `seq=256` from **`0.86×` → `1.55×`** (and full-layer `seq=256` from **`1.00×` → `4.45×`**).

**Equation 3 — Hybrid HBM/DDR5 Layer Partitioning & PCIe 5.0 Theoretical Bound:**
Given total layers $L$, per-layer quantized footprint $B_{\mathrm{layer}}$, HBM capacity $V_{\mathrm{HBM}}$, safety factor $\alpha = 0.85$, KV/activation reserves $V_{\mathrm{KV}} + V_{\mathrm{act}}$, and measured PCIe H2D bandwidth $BW_{\mathrm{PCIe}}$:

$$N_{\mathrm{resident}} = \left\lfloor \frac{\alpha \cdot V_{\mathrm{HBM}} - V_{\mathrm{KV}} - V_{\mathrm{act}}}{B_{\mathrm{layer}}} \right\rfloor, \qquad T_{\mathrm{step}} \ge \frac{(L - N_{\mathrm{resident}}) \cdot B_{\mathrm{layer}}}{BW_{\mathrm{PCIe}}} \cdot (1 - \eta_{\mathrm{overlap}}) + T_{\mathrm{compute}}$$

Plugging in **Real `Llama-2-70B-Chat-GPTQ`** on the 32 GB RTX 5090 ($L = 80$, $N_{\mathrm{resident}} = 55$ layers = `24.13 GB` HBM, $N_{\mathrm{streamed}} = 25$ layers = `9.74 GB` pinned DDR5): streaming `9.74 GB` across PCIe 5.0 x16 (`49.09 GB/s`) imposes a **physical PCIe 5.0 bus floor of `198.4 ms/tok` (`5.04 tok/s`)**. CuTileForge achieves **`245.51 ms/tok` (`4.07 tok/s`)** with **`88.1%`** compute-DMA overlap—operating at **80.8% of the physical PCIe 5.0 hardware limit** with zero OOM (`27.44 GB` peak VRAM).

### 1.6 Side-by-Side Kernel Ergonomics (`cuda.tile` Python DSL vs. CUDA C++/WMMA)

CuTileForge captures Tensor Core efficiency and fused epilogues in concise Python rather than brittle 150+ line CUDA C++ templates:

<table>
<tr>
<th>CuTileForge Python DSL (<code>cuda.tile</code>, ~18 lines)</th>
<th>Hand-Written CUDA C++ / WMMA (150+ lines)</th>
</tr>
<tr>
<td>

```python
@ct.kernel
def fused_gemm_silu_kernel(A, B, C, tm: ConstInt, tn: ConstInt, tk: ConstInt):
    pid_m, pid_n = ct.bid(0), ct.bid(1)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(0, A.shape[1], tk):
        a_tile = ct.load(A, index=(pid_m, k // tk), shape=(tm, tk))
        b_tile = ct.load(B, index=(k // tk, pid_n), shape=(tk, tn))
        acc = ct.mma(a_tile, b_tile, acc)
    # Fused SiLU epilogue in registers (zero HBM round-trip)
    x = acc.astype(ct.float16)
    out = x * (1.0 / (1.0 + ct.exp(-x)))
    ct.store(C, index=(pid_m, pid_n), tile=out)
```

</td>
<td>

```cpp
// Requires explicit cp.async ring buffers, smem bank-conflict swizzling,
// nvcuda::wmma::fragment<matrix_a/b/accumulator>, manual barrier parity,
// and separate epilogue shared-memory staging to apply SiLU before st.global:
template <int BM, int BN, int BK, int STAGES>
__global__ void wmma_gemm_silu_cp_async(...) {
    extern __shared__ half smem[];
    // ~40 lines: cp.async.cg.shared.global 3-stage prologue
    // ~50 lines: wmma::load_matrix_sync + mma_sync mainloop
    // ~45 lines: smem epilogue store + __syncthreads() + SiLU + global store
    // Breaks when porting sm_89 -> sm_120 or changing tile shapes!
}
```

</td>
</tr>
</table>

---

## Pillar II — Research Evaluation & Empirical Benchmarks

### 2.1 Dual-Hardware Experimental Testbeds

All timings use CUDA events (`torch.cuda.Event(enable_timing=True)`) with warmup (`5–10` iterations) and median (`p50`) / `p99` reporting over `50–200` iterations; raw CSVs live in [`benchmarks/results/`](benchmarks/results/) and [`benchmarks/results_5090/`](benchmarks/results_5090/).

| Specification | Testbed A: Edge Laptop (`sm_89`) | Testbed B: Workstation (`sm_120`) | Ratio |
|---|---|---|---|
| **Platform** | Lenovo LOQ 15APH8 (`82XT`) | Linux Desktop Workstation | — |
| **GPU / Die** | RTX 4060 Laptop (`AD107`, Ada Lovelace) | RTX 5090 (`GB202`, Blackwell) | — |
| **SMs / Tensor Cores** | 24 SMs / 96 (4th Gen) | 170 SMs / 680 (5th Gen) | **7.08×** |
| **VRAM & Bandwidth** | 8 GB GDDR6 · `272 GB/s` | 32 GB GDDR7 · `1,792 GB/s` | **4.0× / 6.59×** |
| **Host CPU & System RAM** | AMD Ryzen 7 7840HS (8C/16T) · 16 GB DDR5-5600 | Intel Core Ultra 9 285K (24C/24T) · 62 GB DDR5 | — |
| **PCIe Link (Measured H2D)** | PCIe 4.0 x8 (`13.30 GB/s`, `84.4%` bus util) | PCIe 5.0 x16 (`49.09 GB/s`) | **3.69×** |
| **Software Stack** | Windows 11 · CUDA 12.x · `cuda-tile` | Ubuntu Linux · CUDA 13.2 (595.58.03) · PyTorch 2.15+cu132 · `cuda-tile 1.8.1` | — |

### 2.2 Real Large-Model Checkpoint Evaluation (`Mistral-7B`, `Mixtral-8x7B`, `Llama-2-70B`)

<p align="center">
  <img src="docs/images_5090/real_models_v100.png" alt="Real 4-Bit GPTQ Checkpoint Evaluation on RTX 5090" width="100%"/>
</p>

Evaluated real trained 4-bit GPTQ checkpoints (`TheBloke/Mistral-7B-v0.1-GPTQ`, `TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ`, `TheBloke/Llama-2-70B-Chat-GPTQ`) alongside synthetic architecture-matched capacity runs ([`real_large_models.csv`](benchmarks/results_5090/real_large_models.csv), [`hybrid_70b.csv`](benchmarks/results_5090/hybrid_70b.csv)):

| Model / Mode | Placement (HBM / PCIe) | Prefill (`tok/s`) | Decode (`tok/s`) | Latency (`ms/tok`) | Peak VRAM | Host RSS | PCIe Overlap | Perplexity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mistral-7B-v0.1-GPTQ (Real, `sm_89` 4060)** | 32 / 0 | 1,476.0 | **32.43** | 30.83 | **4.30 GB** | — | 0% | WikiText-2 ≤5% |
| **Mistral-7B-v0.1-GPTQ (Real, `sm_120` Graph)** | 32 / 0 | **5,640.5** | **96.57** (`117.31` spec) | **10.36** | **4.29 GB** | — | 0% | Exact match |
| **Mixtral-8x7B (Synthetic `v0.7.0`)** | 32 / 0 | — | — (`42.13 TF` @ M=256) | `0.218 ms`/L | — | — | 0% | N/A |
| **Mixtral-8x7B-Instruct-GPTQ (Real, 23.8 GB)** | **32 / 0** | **2,786.7** | **41.83** | **23.90** | **25.26 GB** | 1.93 GB | 0% (100% HBM) | **7.48** *(ctx=44)* |
| **LLAMA3_70B_4BIT (Synthetic `v0.8.0`)** | 57 / 23 | — | 4.66 | 214.40 | 27.43 GB | — | 99.5% | N/A |
| **Llama-2-70B-Chat-GPTQ (Real, Prompt 1)** | **55 / 25** | **859.2** | **3.90** | **256.23** | **27.44 GB** | 9.07 GB | **84.4%** | — |
| **Llama-2-70B-Chat-GPTQ (Real, Prompt 2)** | **55 / 25** | 15.2 (`1,053 ms`) | **4.07** | **245.51** | **27.44 GB** | 9.08 GB | **88.1%** | — |

*Footnote: Synthetic rows = architecture-matched random weights (capacity/streaming validation); Real rows = TheBloke GPTQ checkpoints, greedy decode (`temperature=0.0`), coherent English verified. Mixtral perplexity (`7.48`) is teacher-forced cross-entropy over a 44-token GPU shared-memory technical passage (`benchmarks/e2e/bench_real_large_models.py`).*

> **Verbatim Mixtral-8x7B-Instruct-v0.1-GPTQ (`[INST] Explain how GPU shared memory bank conflicts occur and how tile swizzling fixes them. [/INST]`):**  
> *"A GPU (Graphics Processing Unit) consists of many small processing cores called CUDA cores, which can execute instructions in parallel. Each CUDA core has its own set of registers and a small amount of fast memory called shared memory. Shared memory is a user-managed cache that is physically close"*
>
> **Verbatim Llama-2-70B-Chat-GPTQ (`The capital of France is`, 80-layer Hybrid 55 HBM + 25 PCIe 5.0):**  
> *"Paris"*

### 2.3 Empirical Roofline Analysis (`sm_89` Ada vs. `sm_120` Blackwell)

<p align="center">
  <img src="docs/images_5090/roofline_ada_vs_blackwell.png" alt="Figure 2: Empirical Ada vs Blackwell Log-Log Roofline" width="95%"/>
</p>

| Kernel | Arch | Arithmetic Intensity (`FLOPs/B`) | Achieved (`TFLOPS`) | `% of CuTile FP32 Ceiling` | Bound Regime |
|---|---|---:|---:|---:|---|
| Decode INT4 GEMV (`1×14336×4096`) | `sm_120` | 2.0 | **3.22** | 90% of `1,792 GB/s` slope | Memory-Bound |
| Persistent 3D-Grid Grouped MoE (`M=256`) | `sm_120` | 37.5 | **42.13** (`68.4×` vs v0.4.0) | 63% of BW slope | Memory-Bound |
| GQA FlashAttention-2 (`seq=1024`) | `sm_120` / `sm_89` | 204.8 | **101.62** / **21.76** | 67.6% / 77.2% | Compute-Bound |
| NVFP4 (`e2m1`) Register-LUT GEMM | `sm_120` | 410.0 | **88.56** | 58.9% (LUT ALU-limited) | Instruction-Bound |
| Fused INT4 Dequant + GEMM (`256×14336`) | `sm_120` / `sm_89` | 410.0 | **132.58** / **23.37** | **88.2%** / **82.9%** | Compute-Bound |
| FP16 Prefill GEMM (`512×4096×4096`) | `sm_120` | 341.0 | **150.26** (`156.39` v0.3.0) | **100.0%** | Compute-Bound |

### 2.4 Kernel Micro-Benchmarks & Precision Trade-offs

<p align="center">
  <img src="docs/images_5090/fig3_microbenchmark_suite.png" alt="Figure 3: Micro-Benchmark Suite on RTX 5090" width="100%"/>
</p>

- **Precision Trade-off (`INT4` vs. `NVFP4 e2m1`):** `fused_gemm_nvfp4_dequant` (`88.56 TFLOPS`) trails `fused_gemm_dequant` (`132.58 TFLOPS`) because decoding 4-bit `e2m1` values in CuTile registers via `exp2`/branchless LUT arithmetic executes more ALU instructions per tile than integer bit-shift unpacking (`(qw >> 4) & 0x0F`). This gap is expected to close once `cuda.tile` exposes native Blackwell `tcgen05` FP4 MMA instructions.
- **FP32 vs. FP16 Accumulate:** CuTile GEMM (`150.26 TFLOPS`) uses FP32 accumulation for numerical stability across 32–80 layers, whereas cuBLAS (`312.68 TFLOPS`) uses FP16 accumulation (2× Blackwell Tensor Core rate). CuTile's advantage is kernel fusion (**5.15×** INT4 decode, **5.88×** full layer, **1.35×** over PyTorch SDPA at `seq=1024`).

### 2.5 Systems Ablation Studies & 30-Minute Sustained Telemetry

<p align="center">
  <img src="docs/images_5090/fig4_systems_telemetry.png" alt="Figure 4: 30-Min Sustained Telemetry and Stage -1 PCIe Overlap" width="100%"/>
</p>

### 2.6 General GPU Operators, Training & Vision (`v2.0.0`)

Beyond transformer inference, CuTileForge `v2.0.0` implements general tensor operators, vision primitives, backward kernels, and multi-tensor optimization measured directly on the RTX 5090 (`sm_120`, `cuda-tile 1.8.1`, `warmup=5`, `iters=50`, CUDA events) in [`general_ops.csv`](benchmarks/results_5090/general_ops.csv), [`phase8_training_vision.csv`](benchmarks/results_5090/phase8_training_vision.csv), and [`phase8_mlp_convergence.csv`](benchmarks/results_5090/phase8_mlp_convergence.csv):

<p align="center">
  <img src="docs/figures/fig12_general_ops_phase8.png" alt="Figure 12: Phase 8 General GPU Operators vs PyTorch Eager on RTX 5090" width="100%"/>
</p>

#### General Tensor Operators (`benchmarks/results_5090/general_ops.csv`, `float16`)

| Operator | Shape | CuTile p50 (ms) | PyTorch p50 (ms) | Speedup vs. PyTorch | Notes |
|---|---|---:|---:|---:|---|
| **`bmm`** | `16×128×2048×2048` | **0.1195** | 0.2249 | **1.88×** | L2-swizzled (`group_m=8`) 2D/3D tile kernel |
| **`bmm`** | `4×1024×1024×1024` | **0.0622** | 0.0625 | **1.01×** | Full parity with cuBLAS strided batched GEMM |
| **`bmm`** | `8×256×1024×1024` / `32×512×512×512` | 0.0335 / 0.0560 | 0.0324 / 0.0508 | 0.97× / 0.91× | Launch-bounded shapes within 9% |
| **`cumsum`** | `4096×4096` | **0.0488** | 0.1000 | **2.05×** | 2D multi-row inclusive scan |
| **`cumsum`** | `256×2048` / `16384×1024` | **0.0150 / 0.0529** | 0.0172 / 0.0631 | **1.15× / 1.19×** | Beats PyTorch across all tested regimes |
| **`reduce_max`** | `16384×1024` | **0.0172** | 0.0171 | **0.99×** | `3.31×` faster than Phase 2 baseline (`0.0570 ms`) |
| **`reduce_max`** | `256×2048` / `4096×4096` | 0.0145 / 0.0193 | 0.0111 / 0.0152 | 0.77× / 0.79× | Occupancy=4 row reduction |
| **`reduce_sum`** | `256×2048` / `4096×4096` / `16384×1024` | 0.0145 / 0.0172 / 0.0172 | 0.0083 / 0.0100 / 0.0100 | 0.57× / 0.58× / 0.58× | `3.91×` faster than Phase 2 (`0.0672 → 0.0172 ms`) |
| **`transpose`** | `256×2048` / `4096×4096` / `16384×1024` | 0.0136 / 0.0152 / 0.0151 | 0.0094 / 0.0131 / 0.0131 | 0.70× / 0.86× / 0.87× | `64×64` occupancy=4 tile transpose |
| **`gather`** / `silu` / `gelu` | `1024×4096` | 0.0189 / 0.0136 / 0.0136 | 0.0094 / 0.0078 / 0.0078 | 0.50× / 0.58× / 0.57× | Wide-tile `tile_d=128` / `tile_n=4096` |
| **`conv2d_3x3`** / `conv2d_1x1` | `16×64×56×56→128` | 0.1686 / 0.0857 | 0.0691 / 0.0262 | 0.41× / 0.31× | Zero-transpose `F.unfold + cutile_bmm` / 1×1 GEMM |

<p align="center">
  <img src="docs/figures/fig13_training_vision_parity.png" alt="Figure 13: Phase 8 Training Convergence Parity and Vision/Optimizer Latency" width="100%"/>
</p>

#### Vision Operators, Multi-Tensor AdamW & End-to-End 10-Step MLP Training (`phase8_training_vision.csv`)

| Operator / Workload | Shape (`dtype`) | CuTile p50 (ms) | PyTorch / cuDNN p50 (ms) | Speedup | Parity / Accuracy |
|---|---|---:|---:|---:|---|
| **`adamw_multi_tensor`** | `6_tensors_mlp` (`float32`) | **0.0567** | 0.0856 | **1.51×** | Single-launch CuTile decoupled AdamW |
| **`mlp_10step_train`** (`Linear→LN→GELU→Linear`) | `b=64, 32→256→16` (`float32`) | 8.4444 | 7.1308 | 0.84× | Step 1 `1.886321` → Step 10 `0.225091` vs. PyTorch `0.225090` (`max \|Δ\| = 1.08e-04`, step-10 `2.83e-07`) |
| **`conv2d_3x3`** / **`conv2d_1x1`** | `16×64×56×56→128` (`float16`) | 0.1678 / 0.0853 | 0.0692 / 0.0253 | 0.41× / 0.30× | Numerical match `atol < 1e-2` |
| **`patch_embed`** (`CuTilePatchEmbed`) | `16×3×224×224, p=16, d=768` (`float16`) | 0.5043 | 0.1266 | 0.25× | Exact ViT patch parity |
| **`max_pool2d`** / **`avg_pool2d`** | `16×64×56×56, k=2` (`float16`) | 0.2158 / 0.2222 | 0.0111 / 0.0110 | 0.05× / 0.05× | Correctness verified; cuDNN direct pooling avoids unfold |
| **`depthwise_conv2d`** | `16×64×56×56, k=3` (`float16`) | 0.4394 | 0.0121 | 0.03× | Functional BMM baseline; cuDNN direct channelwise kernel leads |

### 2.7 Kernel Engineering, Zero-ATen Native Runtime & Unified Compatibility (`v2.1.0` → `v2.3.0`)

<p align="center">
  <img src="docs/images_5090/fig6_tracks_abc_results.png" alt="Figure 6: Track A Kernel Optimization, Track B Zero-ATen Runtime, and Track C Compatibility Matrix" width="100%"/>
</p>

#### Track A (`v2.1.0`) Before vs. After Kernel Speedup (`benchmarks/results_5090/track_a_before_after.csv`)

| Operator (`float16`) | Shape | `v2.0.0` Speedup | `v2.1.0` CuTile (ms) | PyTorch / cuDNN (ms) | `v2.1.0` Speedup | Achieved BW (GB/s) | TFLOPS |
|---|---|---:|---:|---:|---:|---:|---:|
| **`patch_embed`** | `16×3×224×224,p=16,d=768` | 0.25× | **0.0316** | 0.1264 | **4.01×** | 305.33 | **117.25** |
| **`conv2d_1x1`** | `16×64×56×56→128` | 0.31× | **0.0172** | 0.0254 | **1.48×** | 1,121.25 | 47.84 |
| **`fused_rmsnorm_silu`** | `1024×4096` | — | **0.0155** | 0.0478 | **3.08×** | 1,082.12 | — |
| **`fused_add_rmsnorm_silu`** | `1024×4096` | — | **0.0193** | 0.0518 | **2.69×** | 1,306.37 | — |
| **`gemm_large_m1024`** | `1024×4096×4096` | — | 0.2282 | 0.2208 | **0.97×** | 220.52 | **150.54** |
| **`avg_pool2d`** / **`max_pool2d`** | `16×64×56×56,k=2` | 0.05× / 0.05× | 0.0145 / 0.0143 | 0.0111 / 0.0100 | **0.76× / 0.70×** | 553.82 / 563.14 | — |
| **`gather`** | `1024×4096` | 0.50× | 0.0136 | 0.0096 | **0.71×** | 1,236.53 | — |
| **`conv2d_3x3`** | `16×64×56×56→128` | 0.41× | 0.1368 | 0.0692 | **0.51×** | 141.96 | 54.10 |
| **`silu`** / **`gelu`** | `1024×4096` | 0.58× / 0.57× | 0.0142 / 0.0145 | 0.0074 / 0.0073 | 0.52× / 0.50× | 1,179.50 / 1,153.55 | — |
| **`depthwise_conv2d`** | `16×64×56×56,k=3` | 0.03× | 0.0315 | 0.0125 | **0.40×** (14× vs v2.0) | 407.52 | 1.83 |

#### Track B (`v2.2.0`) Zero-ATen `NativeModelRuntime` (`Mistral-7B-v0.1-GPTQ`)

Audited via `torch.utils._python_dispatch.TorchDispatchMode` across 32 greedy decode steps (`benchmarks/results_5090/track_b_native_runtime.csv`):
- **`v2.0.0 InferenceEngine` (CUDA Graph):** `66` forbidden ATen compute calls per decode (`aten.cat.default`, `aten.matmul.default`, `aten.embedding.default`), `87.23 tok/s` (`11.46 ms/tok`), `11.52 ms` prefill, `3.99 GB` peak VRAM.
- **`v2.2.0 NativeModelRuntime` (Zero-ATen Eager CuTile):** **`0` forbidden ATen compute calls per decode**, `66.85 tok/s` (`14.96 ms/tok`), **`11.10 ms` prefill**, `4.09 GB` peak VRAM, **`True` exact 32-token greedy parity**.

#### Track C (`v2.3.0`) Unified `UnifiedModelGraph` & Multi-Format Compatibility Matrix

| Architecture Family | `UnifiedModelGraph` + TFG | `FP16` / `BF16` | `GPTQ` (`g_idx` / `-1`) | `AWQ` | `GGUF` (`Q4_K_M`, `Q4_0`, `Q8_0`) | `FP8` & Hybrid Budgeter |
|---|---|---|---|---|---|---|
| **Mistral-7B** (Sliding-Window) | Parity `< 1e-2` | Exact | Real 7B Verified | Exact Unpack | Unpack / Exact | Auto >85% VRAM |
| **Llama-3 / 3.1** (Scaled RoPE) | Parity `< 1e-2` | `BF16` Auto | Unpack + Exec | Exact Unpack | Unpack / Exact | Real 70B Hybrid |
| **Qwen2 / 2.5** (`qkv_bias=True`) | Parity `< 1e-2` | Exact | Unpack + Exec | Exact Unpack | Unpack / Exact | Auto >85% VRAM |
| **Mixtral-8x7B** (Top-2 MoE) | Parity `< 1e-2` | Exact | Real MoE Ready | Exact Unpack | Unpack / Exact | Resident / Auto |
| **DeepSeek / Qwen2-MoE** (Shared) | Parity `< 1e-2` | Exact | Unpack + Exec | Exact Unpack | Unpack / Exact | `FP8` Block-Scale |
| **ViT / CLIP / SigLIP** | Parity `< 1e-2` | Exact | N/A | N/A | N/A | Native `PatchEmbed` |
| **LLaVA Multimodal** (ViT+LLM) | Parity `< 1e-2` | Exact | LLM Backbone | LLM Backbone | Exact | Multi-Stage TFG |

### 2.8 Consolidated `v3.0.0` Platform Evaluation (Phases 9–13 on RTX 5090)

Full platform results across Phases 9–13 (`v2.4.0` → `v3.0.0`) are archived in [`benchmarks/results_5090/`](benchmarks/results_5090/) and summarized in [`docs/RESULTS_RTX5090.md`](docs/RESULTS_RTX5090.md):

1. **Production Native Serving (`phase9_native_runtime.csv`, `phase13_production.csv`, `real-checkpoint`):**
   - Single-stream (`Mistral-7B-v0.1-GPTQ`): **`172.58 tok/s`** (`170.34–172.67 tok/s`), TTFT **`6.11 ms`**, ITL **`p50 = 5.79 ms` / `p90 = 6.08 ms` / `p99 = 6.21 ms`**, peak VRAM **`8,565.7 MB`**, host RSS **`5,394.5 MB`**.
   - Concurrent native batching (`32` new tokens/req): `C=1`: **`172.33 tok/s`**, `C=4`: **`617.81 tok/s`**, `C=16`: **`2,337.90 tok/s`**, `C=64`: **`2,377.11 tok/s`**.
   - 32-Layer Long-Context FlashDecoding (`synthetic-weights`): `8K`: **`1.33 ms/step`** (`fp16`) / `1.86 ms` (`fp8`); `16K`: **`2.13 ms/step`** (`fp16`) / `3.77 ms` (`fp8`); `32K`: **`3.86 ms/step`** (`fp16`) / `7.60 ms` (`fp8`).
2. **Universal Quantization (`phase10_universal_quant.csv`, `real-checkpoint`):**
   - Native CuTile kernels run directly on `GPTQ` (`gs=32/64/128/-1`, `desc_act`), `AWQ` (`81.17 TFLOPS` @ `M=128`), `GGUF Q4_0` (`79.60 TF`), `GGUF Q8_0` (`51.21 TF`), `GGUF Q4_K` (`62.42 TF`), `GGUF Q6_K` (`75.32 TF`), mixed `GGUF Q4_K_M`, `INT8` (**`96.24 TF`**), `FP8` (`35.39 TF`), and 2D `128×128` `FP8_BLOCK` (**`91.77 TF`**), all with **`0.000e+00`** dequantization error vs `gguf.quants` and **`0.0017%–0.0469%`** WikiText-2 PPL drift (`0.6006%` on per-tensor FP8).
3. **Architecture Compatibility Matrix (`phase11_architecture_parity.csv`, `13` Registered Families):**

| Architecture | Modality | Compatibility Status | Weight Source | Checkpoint | Cosine Sim | Latency (`ms`) |
|---|---|---|---|---|---:|---:|
| `Mistral-7B-v0.1` / `Llama-2-70B` / `Mixtral-8x7B` | Text / MoE | **`real-checkpoint parity`** | `real-checkpoint` | Local TheBloke GPTQ shards | `0.999999–1.000000` | 2.18–3.66 |
| `Qwen2.5-0.5B` (24L) | Text | **`real-checkpoint parity`** | `real-checkpoint` | `Qwen/Qwen2.5-0.5B` | `0.999992` | 12.41 |
| `SigLIP-ViT-B/16` (12L) | Vision | **`real-checkpoint parity`** | `real-checkpoint` | `google/siglip-base-patch16-224` | `0.999986` | 2.08 |
| `Whisper-Tiny-Encoder` (4L) | Audio | **`real-checkpoint parity`** | `real-checkpoint` | `openai/whisper-tiny` | `0.999963` | 1.57 |
| `Llama-3.1`, `DeepSeek-MoE (EP=4)`, `Qwen2-MoE`, `ViT-B/16`, `CLIP-ViT-L/14`, `LLaVA-1.5`, `DiT-S/2` | Text / MoE / Vision / Multimodal / Diffusion | **`synthetic-only`** | `synthetic-weights` | `synthetic:*` | `>= 0.999999` | 0.73–12.28 |

4. **Master Release Evolution (`v0.1.0` → `v3.0.0`):**

| Release | Architectural Milestone | Key Verified Metric (`sm_120` / `sm_89`) | Tests |
|---|---|---|---:|
| **`v0.1.0`–`v1.0.0`** | TFG Compiler (8→3), Stage -1 DMA, OpenAI Server, `DynamicBatcher`, Persistent MoE, FlashDecoding, `torch.compile` FX, 47B/70B real checkpoints | `Mistral-7B`: `96.57 tok/s` (`117.31` spec); `Mixtral-8x7B`: **`41.83 tok/s`** (`PPL=7.48`); `Llama-2-70B`: **`4.07 tok/s`** (`27.44 GB` VRAM) | `102/102` |
| **`v2.0.0` (Phases 1–8)** | SDK `Graph`, `CuTileTune v2`, `CuTileVision v2`, Generalized FX, Training/AdamW, `MemoryLifetimeAllocator`, ONNX, Distributed prototype | **`1.88×`** BMM, **`2.05×`** cumsum, **`1.51×`** AdamW, 10-step MLP parity (`2.83e-07`) | `214/214` |
| **`v2.1.0`–`v2.3.0`** | Tracks A/B/C: Vision kernel redesign, Zero-ATen `NativeModelRuntime`, `UnifiedModelGraph`, GGUF/AWQ/FP8 loaders | `patch_embed` **`4.01×`**, `RMSNorm+SiLU` **`3.08×`**, **`0` forbidden ATen calls**, `11` model families | `228/228` |
| **`v2.4.0`–`v2.5.0`** | Phases 9–10: Full-step CUDA Graph + Universal Quantization Engine (`10+` native formats, `GGUF Q4_K_M` mixed precision) | **`171.60 tok/s`** (`5.83 ms/tok`), `0.000e+00` GGUF dequant err, **`96.24 TF`** INT8 / **`91.77 TF`** FP8_BLOCK | `249/249` |
| **`v2.6.0`–`v2.8.0`** | Phases 11–13: `13` Model Families (+ Whisper/DiT), Distributed TP/PP/EP/KV (`simulated` on 1 GPU), Production Benchmarking Suite | `6` **`real-checkpoint parity`** + `7` **`synthetic-only`**, **`172.58 tok/s`**, **`2,377.11 tok/s`** @ `C=64` | **`259/259`** |
| **`v3.0.0`** | Consolidated Platform Release, Updated Research Docs & Figure 9, Built PyPI/GHCR Artifacts | Unified compiler + zero-ATen runtime + universal quantization + multimodal + production serving | **`259/259`** |
| **`v3.1.0`–`v3.6.0`** | Phases 14–20: Validation Harness, 15-Min Soak, `ContinuousBatchScheduler`, Split-K/Reduction Tuning, Zero-Fallback Multimodal (`Llama-3.2/ViT/CLIP`), Hardware Tooling & 29-Cell Matrix | SSE `C=64`: **`2,697.14 tok/s`** (`90.98%` PASS), `http_nonstream C=64`: `84.99%` (`FAIL`); `Mistral-7B` `512` prefill `72.94 ms`; `29`-cell matrix (`14 PASS / 8 FAIL / 4 UNSUPPORTED / 3 NOT RUN`) | `281/281` |
| **`v3.7.0`–`v3.7.1`** | Phases 21 / 21.1: `GateResult` Reporting, `DiT-XL/2` Timestep & `Whisper` `gelu_erf` Fixes, FP32 MoE Router, ULP Near-Tie & `Mixtral P2@185` Audit | 8-model strict parity **`2 PASS / 6 FAIL`** (`LLaVA-1.5` 16-tok, `DiT-XL/2` `cos=0.999999`); Mixtral `3/5` (`+14×` lower PPL diff, router `+3%`) | `291/291` |
| **`v3.8.0`** | Phase 22: `PagedKVCache` Per-Slot FP8 E4M3 Scales, Expired Sliding-Window `NaN` Pre-MMA Zeroing (`has_sw_edge`), Honest README & Figure Sync | Sliding-window & per-slot FP8 oracle parity exact; kernels **`-44.29%` to `+1.77%`** (`+128 B/page` FP8); 8-model parity unchanged **`2 PASS / 6 FAIL`**; GitHub CI **`success`** (`8890d07`) | `298/298` |
| **`v3.9.0`** | Phase 23: Native Mixtral MoE (`cutile_embedding_lookup` + `cutile_moe_router_topk` + `cutile_moe_weighted_add`) & Eager `PagedKVCache` Decode for `Qwen2.5-0.5B` & `LLaVA-1.5` | **`0` forbidden ATen compute ops** on 9 audited real-checkpoint paths; cross-page cached parity `12/12` Qwen / `16/16` LLaVA (`0` vision calls during decode); Mixtral `cos=0.999996`, `P2@185` still `SUBSTANTIVE_DIVERGENCE`; strict parity **`2 PASS / 6 FAIL`** | **`302/302`** |
| **Phase 24 RC2 (`v4.0.0`)** | Stages 24A–24G + RC2 (`406660f`): Split-K INT4 Dequant GEMMs + Fused RMSNorm-Permute, Direct FP8 KV Split-KV, Zero-Sync Indexed M=1 MoE + In-Place Packing (`25d6203`), `NativeFP16DecoderRuntime` CUDA Graphs, HTTP Keep-Alive Stall Fix (`406660f`) | **`15/15` targets `PASS`**: `Mistral-7B` **`257.27 tok/s`** (`C=1`), **`3,701.66`** (`C=16`), **`8,592.0 MB`** VRAM, **`5/5 PASS`**; `Qwen2.5-0.5B` **`892.75 tok/s`**; `Mixtral-8x7B` **`140.28 tok/s`** (`0` syncs); HTTP `C=64` **`2,947.99`** (`88.77%`); 11 paths `0` forbidden ATen compute; strict parity **`3 PASS / 5 FAIL`** | **`312/312`** |
| **Phase 25 (`v4.1.0`)** | KV-Cache Engineering (`e43cda7`): `block_tables` & `ensure_batch_capacity`, Per-Slot FP8/BF16 KV & CPU Scale Offload, `DynamicBlockPool` (`OWNED`/`SHARED`/`RECLAIMABLE`/`RETIRING`), Anti-Starvation Scheduler, Server-Enforced `tenant_api_keys` Prefix Reuse, Chunked Prefill & Cached-Decode Limits | `0.0` oracle diff (`1001..1016`); `32/32` FP16/BF16/FP8 parity; **`0.443×`** Qwen / **`0.119×`** Mistral warm TTFT; **`131,072`** Llama ctx (`8,016.9 MB`); `0` spoofed cross-tenant hits; **`15/15` frozen gates `PASS`** (`8,616.6 MB`, **`89.35%`** HTTP `C=64`); strict parity **`3 PASS / 5 FAIL`** | **`329/329`** |
| **Phase 26 (`v4.2.0`)** | Audited Native Execution Across 18 Real Checkpoints (`8a111dc`): Architecture Contracts (`UnsupportedArchitectureFeatureError`, `DispatchAuditSession`, unclamped `compute_cosine_fp64`, `stage_call_counts`), `unit_offset` & GeGLU Gemma, Non-Pow2 `d_head=96` & Partial RoPE, Zero-Sync Grouped INT4/FP16 MoE, Full `AudioSeq2SeqExecutor` (`Whisper`/`Speech2Text`), `SigLIP` MAP, `CLIP` Proj, `SmolVLM`, `DiT` / `PixArt-Sigma` Denoisers | **`18/18` Native Dispatch `PASS`** (`0` forbidden ATen) & **`18/18` Numerical Parity `PASS`** (FP64 cosine, `5×96/96` CUDA Graph parity, `19/19` audio greedy, `vis_dec=0`); **`15/15`** `v4.0.0` frozen gates `PASS` (`8,616.6 MB`, `0` Mixtral syncs, **`2,930.15 tok/s` = `88.79%`** HTTP `C=64`); strict parity **`3 PASS / 5 FAIL`** | **`346/346`** |

#### Historical `v3.0.0` Notes & External Baseline Context (Superseded by Section 2.9 on `v3.6.0–v3.9.0`)

- **External Baselines (`phase13_production.csv` → updated in [Section 2.9](#29-v310--v390-production-validation-strict-parity-external-engines--phases-2223-closure)):**
  - `HF-Transformers-4.x` (`PyTorch 2.15+cu132`, `Qwen/Qwen2.5-0.5B`, `real-checkpoint`): **`161.47 tok/s`** (`156.70–161.83 tok/s`).
  - `vLLM 0.34.0` and `SGLang 0.5.23` (`NOT RUN` in `v3.0.0` system venv due to CUDA/torch pin conflict) were **subsequently installed and benchmarked in isolated PyPI `cu13` environments** in `v3.1.0–v3.6.0` (see Section 2.9 & [`docs/EXTERNAL_ENGINE_COMPARISON.md`](docs/EXTERNAL_ENGINE_COMPARISON.md)).
  - `TensorRT-LLM 1.3.0`: **`NOT_RUN`** (`RuntimeError`: missing vendored `triton_kernels`).
- **Distributed Runtime Status (`cutile_forge.distributed`):** Validated for exact mathematical equivalence (`max_abs_diff == 0.0` for `PP=2/4`, `EP=2/4`, and `DistributedPagedKVCache`); multi-rank timings on this single-GPU (`1× RTX 5090`) workstation execute over `LoopbackCommTransport` and are explicitly labeled **`simulated`** (`BLOCKED: hardware` for physical multi-GPU).
- **Operators Where cuBLAS / cuDNN Remains Faster (`Track A`):** cuDNN leads eager latency for standalone `depthwise_conv2d` (`0.40×`), `conv2d_3x3` (`0.51×`), `max_pool2d`/`avg_pool2d` (`0.70×`/`0.76×`), `gather` (`0.71×`), and unfused `silu`/`gelu` (`0.52×`/`0.50×`), while PyTorch/cuBLAS leads standalone `m=64` GEMM (`0.28×`).
- **MoE `M=1` Decode Headroom:** Real Mixtral-8x7B decode (`41.83–43.06 tok/s`) uses per-expert gather; the persistent 3D-grid grouped kernel (`42.13 TFLOPS` at `M=256`) targets `M >= 64`.
- **Container `ncu` Telemetry Permission:** `/usr/local/bin/ncu` returns `ERR_NVGPUCTRPERM` in this non-root container; `cutile_forge.bench.profiler` falls back cleanly to CUDA-event analytical HBM bandwidth, TFLOPS, and occupancy estimation (`benchmarks/results_5090/track_a_profile.json`).

### 2.9 `v3.1.0 → v3.9.0` Production Validation, Strict Parity, External Engines & Phases 22–23 Closure

<p align="center">
  <img src="docs/figures/validation_v380/fig_v380_parity_and_kv.png" alt="Figure V380-1: 8-Model Regression Parity vs Phase 22 PagedKVCache & Sliding-Window Kernel Impact" width="100%"/>
</p>

#### 1. 8-Model Strict Regression Audit (`cutile-forge regress --tier full`, `v3.9.0` Clean Candidate, Unchanged Thresholds)

All 8 checkpoints below execute on CuTile kernels with **`0` forbidden ATen compute ops** using **`real-checkpoint`** weights, yet remain **`2 PASS / 6 FAIL`** under unchanged strict gates (verified on clean `v3.9.0` worktree in [`benchmarks/validation_artifacts/v3.9.0/phase23_regression/regress_full.json`](benchmarks/validation_artifacts/v3.9.0/phase23_regression/regress_full.json)). Decoder near-tie classifications and encoder calibration metrics are **diagnostic only** and never override strict PASS/FAIL gates:

| Category | Model (`Weight Source`) | Native Exec (`0` Forbidden Compute) | Strict Parity (`v3.9.0`) | Key Measured Metrics | Unchanged Gate Result & Qualification |
|---|---|---:|---|---|---|
| **Multimodal** | `LLaVA-1.5` (`real-checkpoint`, 55L) | Yes (`prefill + cached decode`, eager) | **`PASS`** | `cos=1.000000`, `diff=0.0156`, `greedy=1/1 (16/16 tok)` | **Single 16-token greedy continuation only** (narrower than 5-prompt × 256-tok suite). |
| **Diffusion** | `DiT-XL/2` (`real-checkpoint`, 28L) | Yes (`denoiser forward`, eager) | **`PASS`** | `cos=0.999999`, `max_diff=0.00439` | Passes `cos >= 0.9999`, `max_abs_diff < 0.05` vs `diffusers==0.43.0`. Pipeline scope is **denoiser forward only** (`CFG`/scheduler/VAE `UNRUN`). |
| **Dense decoder** | `Mistral-7B` (`real-checkpoint`, 32L GPTQ) | Yes (`CUDA Graph`) | **`FAIL`** | `cos=1.000000`, `ppl=5.1475 vs 5.1473`, `greedy=4/5 (99.84%)` | Misses strict `greedy == 5/5` (`P4 @ step 50` `ONE_SIDED_TIE`); `NativeModelRuntime` CUDA Graph (`NativePagedKVCache`). |
| **Small decoder** | `Qwen2.5-0.5B` (`real-checkpoint`, 24L FP16) | Yes (`prefill + cached decode`, eager) | **`FAIL`** | `cos=0.999997`, `ppl=12.9381 vs 12.9413`, `greedy=4/5 (99.92%)`, `10.74 ms` prefill | Misses strict `greedy == 5/5` (`P0 @ step 97` `ONE_SIDED_TIE`); regression prompt suite runs uncached `UnifiedModelExecutor`. |
| **MoE** | `Mixtral-8x7B` (`real-checkpoint`, 32L GPTQ) | Yes (`cutile_moe_router_topk` + `weighted_add`) | **`FAIL`** | `cos=0.999996`, `diff=0.0664`, `ppl=4.3418 vs 4.3427`, `greedy=3/5 (99.84%)`, `43.9 tok/s` | `P1 @ step 45` (`NUMERIC_NEAR_TIE`) & **`P2 @ step 185` (`SUBSTANTIVE_DIVERGENCE`, `6.0 ULPs`, `28725` vs `28723` — NOT claimed fixed)**. |
| **Large decoder** | `Llama-2-70B` (`real-checkpoint`, 80L GPTQ) | Yes (`Stage -1` PCIe) | **`FAIL`** | `cos=0.999998`, `ppl=4.8154 vs 4.8143`, `greedy=4/5 (99.92%)`, `3.88 tok/s` | Misses strict `greedy == 5/5` (`P2 @ step 124` `ONE_SIDED_TIE`); Stage -1 PCIe streaming (`55 HBM + 25 DDR5`). |
| **Vision** | `SigLIP ViT-B/16` (`real-checkpoint`, 12L) | Yes (`eager`) | **`FAIL`** | `emb_cos=0.999979`, `max_diff=0.125` | Exceeds strict `max_abs_diff < 0.05` gate against `transformers==5.23.0`. |
| **Audio** | `Whisper-Tiny` (`real-checkpoint`, 4L enc) | Yes (`eager`) | **`FAIL`** | `emb_cos=0.999996`, `max_diff=0.31348` | Exceeds `max_abs_diff < 0.1` vs HF FP16; vs HF SDPA **FP32**, `v3.7.1` measured `0.42506` (**`1.71×`** of `0.24896` HF FP16-vs-FP32 floor). |

#### 2. External Engine Comparison (`RTX 5090 sm_120`, Isolated Environments)

<p align="center">
  <img src="docs/figures/validation_v380/fig_v380_external_engines.png" alt="Figure V380-2: Isolated Engine Comparison — SGLang and vLLM vs CuTileForge on RTX 5090" width="100%"/>
</p>

Measured in [`docs/EXTERNAL_ENGINE_COMPARISON.md`](docs/EXTERNAL_ENGINE_COMPARISON.md) (`5` runs after `2` warmup, `OUT_TOKENS=64`, `temperature=0.0`, **`v3.6.0` historical isolated probes** in `v3.6.0/phase20_external_engines/manifest.json` — unmatched to Phase 24 RC2 kernels/runtimes and not re-run side-by-side on `406660f`):

| Engine | Model / Format | C=1 (`tok/s`) | C=4 (`tok/s`) | C=16 (`tok/s`) | Peak VRAM (MB) | Status & Honest Comparison |
|---|---|---:|---:|---:|---:|---|
| **`SGLang 0.5.23`** | `Mistral-7B-v0.1-GPTQ` (`desc_act=True`) | **265.01** | **969.40** | **3,261.84** | 18,512–18,532 | **Wins latency & throughput** (`1.59×` @ `C=1`, `1.41×` @ `C=16` vs CuTileForge). |
| CuTileForge Native | `Mistral-7B-v0.1-GPTQ` (`desc_act=True`) | 167.03 | 621.53 | 2,308.02 | 8,570–8,679 | Lower VRAM reservation; supports `desc_act=True` where `vLLM 0.34.0` fails validation. |
| `vLLM 0.34.0` | `Mistral-7B-v0.1-GPTQ` (`desc_act=True`) | — | — | — | — | **`UNSUPPORTED`** (`VllmConfig` `ValidationError` on `desc_act=True`). |
| **`SGLang 0.5.23`** | `Qwen/Qwen2.5-0.5B` (`FP16`) | **803.05** | **2,873.88** | **10,825.80** | 18,418–18,438 | **Beats CuTileForge `4.7×` @ `C=1`** and scales to `10.8K tok/s` at `C=16`. |
| **`vLLM 0.34.0`** | `Qwen/Qwen2.5-0.5B` (`FP16`) | **694.12** | **2,535.79** | **9,494.11** | 16,914 | **Beats CuTileForge `4.1×` @ `C=1`** with paged KV + CUDA graphs. |
| `HF Transformers 5.23.0` | `Qwen/Qwen2.5-0.5B` (`FP16`, eager) | 166.56 | — | — | 984 | Eager reference baseline only. |
| CuTileForge `UnifiedModelExecutor` | `Qwen/Qwen2.5-0.5B` (`FP16`) | 170.27 | — | — | 1,957 | **`DEGRADED`**: lacks persistent paged KV-cache + CUDA Graph decode loop. |
| `TensorRT-LLM 1.3.0` | Both models | — | — | — | — | **`NOT_RUN`** (`RuntimeError`: missing vendored `triton_kernels`). |

#### 3. Phase 22 `PagedKVCache` & Sliding-Window Kernel Verification (`v3.8.0`)

Phase 22 isolated `Mixtral P2 @ step 185` (`cu_kv` vs `cu_nokv`/`pt_kv`/`pt_nokv`, cascading from sub-ULP `L0` GQA tiling delta `4.8e-07` → router flip at `abs_pos=59` → first prefix divergence at `abs_pos=63`, preserved in [`benchmarks/validation_artifacts/v3.8.0/phase22_diag/`](benchmarks/validation_artifacts/v3.8.0/phase22_diag/)) and fixed two independent cache/attention defects without performance regression ([`phase22_perf_mem.json`](benchmarks/validation_artifacts/v3.8.0/phase22_perf_mem.json), `synthetic-weights`, `50` warmup, `200` CUDA events on RTX 5090):
- **Sliding-window expired-slot `NaN` pre-MMA zeroing (`attention_gqa.py`):** Zeroed expired `k_tile`/`v_tile` slots before `ct.mma` (`has_sw_edge` compile-time guard avoids inner-loop branching on aligned/unwindowed FlashDecoding).
- **Per-slot FP8 E4M3 scale isolation (`kv_cache.py`):** Added per-token `k_scales`/`v_scales` (`float32`, `+128 B/page`, `+0.39%`), cutting `early_k_err` (`0.4375 → 0.140625`) to exact single-token E4M3 oracle parity while preserving honest `KVPage.nbytes`.

| Phase 22 Microbenchmark / Metric (`synthetic-weights`) | Before | After | Delta |
|---|---:|---:|---:|
| `fused_attn_gqa` (`s_kv=128, sw=0`) | `25.504 us` | `14.208 us` | **`-44.29%`** |
| `fused_attn_gqa` (`s_kv=1024, sw=0`) | `39.232 us` | `29.824 us` | **`-23.98%`** |
| `fused_attn_gqa` (`s_kv=2047, sw=2040`) | `54.912 us` | `48.128 us` | **`-12.35%`** |
| `flash_decoding` (`s_kv=2048, sw=2040`) | `45.168 us` | `34.736 us` | **`-23.10%`** |
| `flash_decoding` (`s_kv=4096, sw=4096`) | `36.096 us` | `36.736 us` | `+1.77%` |
| `PagedKVCache` FP8 page (`page=16, H_kv=8, D=128`) | `32,768 B` (`2,048 B/tok`) | `32,896 B` (`2,056 B/tok`) | `+128 B` (`+0.39%`) |

#### 4. Phase 23 Native Dispatch & Cached KV Completion (`v3.9.0` Clean Candidate)

Verified on the clean `v3.9.0` release candidate ([`native_dispatch_report.json`](benchmarks/validation_artifacts/v3.9.0/phase23_audit/native_dispatch_report.json), [`cached_path_and_op_audit.json`](benchmarks/validation_artifacts/v3.9.0/phase23_audit/cached_path_and_op_audit.json); distinct from the prior green `v3.8.0` CI run on `8890d07`):
- **Zero Forbidden ATen Compute Ops Across Nine Audited Paths (Not Zero ATen Ops):** All `9` audited real-checkpoint paths (`Qwen2.5-0.5B` prefill + cached decode, `Mixtral-8x7B` prefill + cached decode, `SigLIP ViT-B/16`, `Whisper-Tiny`, `LLaVA-1.5` multimodal prefill + cached text decode, and `DiT-XL/2` denoiser forward) record **`0` forbidden ATen compute ops**.
- **Mixtral Non-Compute ATen Operand Classification:** Remaining ATen calls on `Mixtral-8x7B` are explicitly separated into **routing-metadata ops** (`eq`, `any`, `_local_scalar_dense`, `nonzero`, `unbind` on routing index masks; `index` on scalar gating weights) and **activation-gather ops** (`aten.index_select.default` gathering model activation rows `post_norm` for expert GEMM — not metadata-only).
- **Direct Cross-Page Cached Decode Parity (Eager Mode):**
  - **`Qwen2.5-0.5B`:** `12`-token prefix + `12`-token `PagedKVCache` decode (`pos 12..23`, crossing `page 0 -> page 1` at `page_size=16`) matches uncached full recompute **`12/12` tokens** (`min cos = 0.999997`, `max_abs_diff = 0.042969`).
  - **`LLaVA-1.5-7B`:** Multimodal prefill (`pos 0..594`, `vision_embed=1, vit_blocks=23`) + `16`-token `PagedKVCache` text decode (`pos 595..610`, crossing `page 37 -> page 38`) matches uncached full recompute **`16/16` tokens** (`min cos = 0.999999`, `max_abs_diff = 0.015625`) with **`0` vision-encoder calls during text decode**.

#### 5. Compatibility Matrix, Operational Limits, Hardware Scope & Phases 22–24 Roadmap

- **29-Cell Compatibility Matrix & Serving Gates:** [`docs/FINAL_COMPATIBILITY_MATRIX.md`](docs/FINAL_COMPATIBILITY_MATRIX.md) (`14 PASS / 8 FAIL / 4 UNSUPPORTED / 3 NOT RUN`) and [`docs/OPERATIONAL_LIMITS.md`](docs/OPERATIONAL_LIMITS.md). On `Mistral-7B-v0.1-GPTQ` at `C=64`, streaming SSE passes (`90.98%`, `2,697.14 tok/s`), whereas **Phase 16 `http_nonstream C=64` is `FAIL` (`84.99%` / `2,519.59 tok/s` 3-run median vs strict `>= 85%` gate; single run-0 `85.02%` does not override the median)**.
- **Hardware & Validation Scope ([`docs/HARDWARE_SUPPORT_MATRIX.md`](docs/HARDWARE_SUPPORT_MATRIX.md)):**
  - **RTX 5090 (`sm_120`, 1 GPU):** Primary validation host (`CUDA 13.2`, `torch 2.15+cu132`, `cuda-tile 1.8.1`). Does **not** generalize unverified claims to other GPUs.
  - **RTX 4060 Laptop (`sm_89`, 8 GB):** **`UNVALIDATED`** for `v3.1.0–v3.9.0` (deferred; [`scripts/run_laptop_4060.sh`](scripts/run_laptop_4060.sh) & `cutile-forge import-hardware-report` prepared; Section 2.1–2.2 `sm_89` numbers are historical `v0.1.0–v1.0.0`).
  - **Physical Multi-GPU (`>= 2` GPUs):** **`BLOCKED: hardware`** (`LoopbackCommTransport` results are `SIMULATED` math equivalence only).
  - **Local Docker Daemon:** **`BLOCKED`** (`docker.sock` permission denied / no `sudo`; GHCR images build via [`.github/workflows/docker.yml`](.github/workflows/docker.yml)).
  - **Clean-Room Independent Repro:** **`PENDING_INDEPENDENT_RUN`** ([`docs/REPRODUCE.md`](docs/REPRODUCE.md), [`benchmarks/repro_kit/`](benchmarks/repro_kit/)).
- **Roadmap & Phase 24 (`v4.0.0`) Summary:** Phase 22 (`v3.8.0`) closed `PagedKVCache` numerical bugs; Phase 23 (`v3.9.0`) closed Mixtral native MoE/embedding compute dispatch and added eager `PagedKVCache` decode for `Qwen2.5-0.5B` and `LLaVA-1.5`; **`v4.0.0` (Phase 24)** delivered Stages 24A–24G + RC2 (`25d6203`, `406660f`) below, preserving prior [`6f945b8`](benchmarks/validation_artifacts/v4.0.0/phase24_final/before_after.json) (`13/15`) as comparison point.

#### 6. Phase 24 Performance Engineering & Verification (`v4.0.0` — Runtime Baseline `406660f`)

All checks, tests, 11-path dispatch audit, 8-model regression, 3-boot serving reproducibility, 15 frozen targets, and pre-tag graph-parity / HTTP-reconnect checks were verified on `406660fd46ac` against authoritative [`frozen_targets.json`](benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json) (zero runtime changes after `406660f`, prior comparison point [`6f945b8`](benchmarks/validation_artifacts/v4.0.0/phase24_final/before_after.json) preserved untouched):
- **Full Test & Typecheck Gate:** `black --check` (`153` files) clean, `ruff check` clean, `mypy --ignore-missing-imports` (`99` source files + Phase 24 tests) clean, CPU pytest **`208 passed, 104 skipped`**, GPU pytest **`312 passed, 0 failed, 0 skipped`**.
- **11-Path Dispatch Audit ([`benchmarks/validation_artifacts/v4.0.0/phase24_rc2/audit/native_dispatch_report.json`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/audit/native_dispatch_report.json)):** **`0` forbidden ATen compute ops** across all `11` audited real-checkpoint paths (`9` `v3.9.0` paths + `NativeFP16DecoderRuntime` prefill and eager decode on `Qwen2.5-0.5B`; Mixtral M=1 `decode_seq1_paged_kv` runs in `1,840` total ATen calls with **`0`** routing host syncs / `aten._local_scalar_dense.default`).
- **8-Model Full Regression ([`benchmarks/validation_artifacts/v4.0.0/phase24_rc2/regression/regress_full.json`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/regression/regress_full.json)):** **`3 PASS / 5 FAIL`** under unchanged strict gates (up from `2 PASS / 6 FAIL` in `v3.9.0`, zero regression vs `v3.9.0` or `6f945b8`): `Mistral-7B` **`PASS 5/5`** (`100.0%` tok, `cos=1.000000`, `ppl=5.147 vs 5.147`), `LLaVA-1.5` **`PASS`** (`cos=1.000000`, `1/1`), `DiT-XL/2` **`PASS`** (`cos=0.999999`), `Llama-2-70B` **`4/5`** (`cos=0.999998`), `Qwen2.5-0.5B` **`4/5`** (`cos=0.999997`), and `Mixtral-8x7B` **`3/5`** (`cos=0.999996`, `0` `SUBSTANTIVE_DIVERGENCE`).
- **Qwen2.5-0.5B Runtime Qualification & Graph-Replay Parity ([`qwen_graph_vs_eager_parity.json`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/qwen_graph_vs_eager_parity.json)):** Throughput targets (`4.165 ms` `S=512` prefill, **`892.75 tok/s`** `C=1` decode) execute on **`NativeFP16DecoderRuntime`** (`NativePagedKVCache`, `use_cuda_graph=True`, `graph_strategy="bucketed"`, `graph_fallback_count=0`, `captured_graph_buckets=[512]`, `sync_interval=32`). Comparing bucketed CUDA Graph replay against eager `NativeFP16DecoderRuntime` across 3 shared prefixes (`32` steps each) verifies **`96/96` exact emitted token matches** (`min_cos = 0.99999976`, `max_logits_abs_diff = 0.0`). Strictly separate from `regress --tier full`'s `Qwen2.5-0.5B` **`4/5 FAIL`** row on uncached eager `UnifiedModelExecutor`.
- **3-Boot Serving Reproducibility & HTTP/1.1 `Connection: close` Scope ([`summary.json`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/serving/summary.json), [`http_connection_close_smoke.json`](benchmarks/validation_artifacts/v4.0.0/phase24_rc2/http_connection_close_smoke.json)):** Authoritative frozen gates in `frozen_targets.json` are **`>= 2,610.0 tok/s`** and **`>= 88.0%`** of in-process `C=64` throughput. Returning `Connection: close` on `/v1/chat/completions` (`406660f`) eliminated `127.0.0.1` loopback HTTP/1.1 keep-alive Nagle/Delayed-ACK stalls (`~190 ms -> ~3.3 ms`), raising 3-boot median `http_nonstream C=64` to **`2,947.99 tok/s` (`88.77%` of `3,321.03 tok/s` in-proc, CV `1.42%`, `PASS`)** and `http_stream C=64` to **`2,996.54 tok/s` (`90.23%`, CV `0.11%`)**, with **`C=4: 4/4`, `C=16: 16/16` isolation** and **`inflight_after=0, active_kv_slots=0, disconnects_delta=1`**. Clients reconnect on subsequent `/v1/chat/completions` requests (`/health` and `/metrics` remain keep-alive); a pooled `httpx` client (`max_connections=8`) passed `34/34` sequential + burst non-streaming and SSE requests cleanly. **Scope:** efficiency gain applies only to the tested `127.0.0.1` loopback workload and does not establish the same gain behind TLS or a reverse proxy. Historical Phase 16 `84.99%` stays `FAIL`, and fresh matched `v4.0.0` external-engine comparisons remain follow-up work.

| Workload Metric | `v3.9.0` Baseline | `6f945b8` Point | Frozen Target | RC2 (`406660f`) | Speedup / Notes *(historical `v3.6.0` refs unmatched)* | Status |
|---|---:|---:|---:|---:|---|---|
| **Mistral-7B** Prefill `S=512` (`ms`) | `72.94` | `53.758` | `<= 55.0 ms` | **`53.823`** | **`1.36×`** | `PASS` |
| **Mistral-7B** `C=1` TTFT (`ms`) | `16.70` | `6.21` | `<= 10.5 ms` | **`6.09`** | **`2.74×`** | `PASS` |
| **Mistral-7B** `C=1` Decode (`tok/s`) | `167.03` | `257.26` | `>= 220.0 tok/s` | **`257.27`** | **`1.54×`** | `PASS` |
| **Mistral-7B** `C=1` ITL `p50` (`ms`) | `5.82` | `3.89` | `<= 4.5 ms` | **`3.89`** | **`1.50×`** | `PASS` |
| **Mistral-7B** `C=4` Decode (`tok/s`) | `621.53` | `999.21` | `>= 800.0 tok/s` | **`998.26`** | **`1.61×`** *(hist. `v3.6.0` SGLang `969.4`)* | `PASS` |
| **Mistral-7B** `C=16` Decode (`tok/s`) | `2,308.02` | `3,716.81` | `>= 2,850.0 tok/s` | **`3,701.66`** | **`1.60×`** *(hist. `v3.6.0` SGLang `3,261.8`)* | `PASS` |
| **Qwen2.5-0.5B** Prefill `S=512` (`ms`) | `10.74` | `4.169` | `<= 8.0 ms` | **`4.165`** | **`2.58×`** *(`NativeFP16DecoderRuntime`)* | `PASS` |
| **Qwen2.5-0.5B** `C=1` Cached Decode (`tok/s`) | `139.91` | `888.88` | `>= 500.0 tok/s` | **`892.75`** | **`6.38×`** *(`NativeFP16DecoderRuntime` vs `v3.6.0` hist. SGLang `803.1` / vLLM `694.1`)* | `PASS` |
| **Mixtral-8x7B** `C=1` Decode (`tok/s`) | `43.90` | `139.87` | `>= 62.0 tok/s` | **`140.28`** | **`3.20×`** | `PASS` |
| **Mixtral-8x7B** Routing Host Syncs / Step | `256` | `0` | `<= 0` | **`0`** | **`256 → 0`** | `PASS` |
| **Serving** HTTP Non-Stream `C=64` (`tok/s`) | `2,519.59` | `2,797.32` | `>= 2,610.0 tok/s` | **`2,947.99`** | **`1.17×` (`+17.0%`)** *(hist. Ph16 `FAIL`)* | `PASS` |
| **Serving** HTTP Non-Stream `C=64` (`% in-proc`) | `84.99%` | `84.29%` | `>= 88.0%` | **`88.77%`** | `2,948.0 / 3,321.0 tok/s` *(SSE `2,996.54` = `90.23%`)* | `PASS` |
| **32L 32K FP8** KV Attention (`ms/step`) | `7.60` | `3.3038` | `<= 3.86 ms` | **`3.3042`** | **`2.30×`** *(faster than FP16 `3.8063 ms`)* | `PASS` |
| **`PagedKVCache`** FP8 Bytes / Token | `2,056.0` | `2,056.0` | `<= 2,056.0 B` | **`2,056.0`** | Unchanged (`2,056 B`) | `PASS` |
| **Mistral-7B** Peak Allocated VRAM (`MB`) | `8,679.0` | `10,524.1` | `<= 8,800.0 MB` | **`8,592.0`** | **`-87.0 MB` vs `v3.9.0`** *(in-place `_pack_layer`)* | `PASS` |

#### 7. Phase 25 KV-Cache Engineering (`v4.1.0` — Runtime SHA `e43cda7`)

Phase 25 closes KV-cache correctness, dynamic paged memory ownership, server-enforced isolated prefix reuse, and single-GPU long context (`v4.1.0` @ `e43cda7` / `be94efd`) while clearing all **`15/15`** original `v4.0.0` [`frozen_targets.json`](benchmarks/validation_artifacts/v4.0.0/phase24_freeze/frozen_targets.json) gates ([`reconciled_15_frozen_gates.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/reconciled_15_frozen_gates.md), [`sha_provenance_map.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/sha_provenance_map.md); `regress --tier full` remains **`3 PASS / 5 FAIL`**):

- **Mixtral `P2 @ step 185` 4-Way Replay ([`mixtral_p2_replay.md`](benchmarks/validation_artifacts/v4.1.0/phase25a/mixtral_p2_replay.md), [`mixtral_p2_replay_final.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/mixtral_p2_replay_final.md)):** Subprocess replay with strict repo CWD isolation shows `v3.9.0` (`6fca871`) reproduces the substantive step-185 divergence (`255/256`, `cu_kv=28723` vs `28725`), whereas `v4.0.0` (`ed53d3b`) and `v4.1.0` (`e43cda7` / `be94efd`) do **not** reproduce it (`256/256` own greedy rollout; all 4 replay paths `cu_kv`, `cu_nokv`, `pt_kv`, `pt_nokv` select `28725` at step 185 on the preserved `v3.9.0` 198-token prefix; `0` substantive non-tie mismatches; step 51/57/62 flips are diagnostic `0.0–0.047` near-ties). Phase 25 does not claim to have fixed that historical `v3.9.0` mismatch or attribute it to FP16 accumulation.
- **Held-Out Deterministic Q/K/V & Precision Oracle (`seeds 1001..1016`, [`oracle_and_precision.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/oracle_and_precision.md)):** `0.0` max diff across `FP16`/`BF16` storage and per-token `FP8` E4M3 quantization; **`0.000060`** (`<= 0.002`) non-linear `block_table` & shared `DynamicBlockPool` decode error; **`0.030125`** / cos **`0.999629`** E2E `FP8` attention error under `600×` single-channel outlier + `0.001×` underflow; `0` CUDA scale tensors leaked on `PagedKVCache` FP8 offload (`0` `gpu_used_bytes` drift).
- **Real-Checkpoint KV Precision & Isolated Prefix Reuse ([`memory_and_prefix.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/memory_and_prefix.md), [`serving_tenant_and_reclaim_audit.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/serving_tenant_and_reclaim_audit.md)):**
  - `Qwen2.5-0.5B` & `Mistral-7B-v0.1-GPTQ` achieve **`32/32` exact greedy token match** across `FP16`, `BF16`, and `FP8 E4M3` (`2,056.0 B/tok/layer` on Mistral vs `4,096.0 B` FP16/BF16, `791.68` & `216.80 tok/s`).
  - `RadixPrefixCache` & `BlockRadixPrefixCache` isolate by `PrefixNamespace(tenant_id, model_revision, adapter_id, kv_dtype, kv_layout, rope_config_hash, sliding_window, multimodal_hash)` with fail-closed empty identity (`0` cross-tenant hits), cutting warm TTFT from `10.72 -> 4.75 ms` (**`0.443×`** on Qwen 1024-tok) and `58.42 -> 6.94 ms` (**`0.119×`** on Mistral 528-tok) with **`100.0%`** cold-vs-warm greedy parity.
  - On HTTP serving (`create_app(..., tenant_api_keys=...)` / `--tenant-api-key TENANT=KEY`), tenant namespaces resolve solely from server-configured bearer tokens (`hmac.compare_digest`), ignoring spoofed `X-Tenant-ID`/`X-User-ID` headers (`0` cross-tenant hits on both `DynamicBatcher` and `ContinuousBatchScheduler`); unauthenticated or single shared-key HTTP endpoints disable cross-request prefix reuse by default.
- **Dynamic Paging, Anti-Starvation & Long Context ([`long_context.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/long_context.md)):** `DynamicBlockPool` (`OWNED`/`SHARED`/`RECLAIMABLE`/`RETIRING`) enforces strict `gpu_budget_bytes` (`KVCapacityError` -> HTTP `503`), stream-safe `torch.cuda.Event` retirement (verified bit-exact for surviving `SHARED` blocks during mid-flight cancellation + memory pressure), private block zeroing, mid-page sliding-window reclamation (`W=32` boundary `46 -> keep, 47 -> reclaim`), and `max_bypass_count=4` FIFO anti-starvation in `ContinuousBatchScheduler`.
  - `unsloth/Llama-3.2-1B-Instruct` (`max_position_embeddings=131,072`): executes chunked prefill + CUDA Graph decode at **32K** (`prompt=32,760`, `decode_appended=8`, `max_abs_pos=32,767`, `1,141.81 ms`, `81.42 tok/s`, `7,903.4 MB`), **64K** (`prompt=65,528`, `decode_appended=8`, `max_abs_pos=65,535`, `2,518.39 ms`, `48.92 tok/s`, `7,904.4 MB`), and **128K** (`prompt=131,064`, `decode_appended=8`, `max_abs_pos=131,071`, `8,545.60 ms`, `25.59 tok/s`, `8,016.9 MB`); enforces context limits (`ValueError`) on init, prefill, and cached decode (CUDA Graph and eager) at both `131,072` and configured `max_seq_len=4096`.
  - `Mistral-7B-v0.1-GPTQ` (`prompt=32,760`, `decode_appended=8`, `max_abs_pos=32,767`, `4,177.62 ms`, `131.33 tok/s`, `9,023.0 MB`) & `Qwen2.5-0.5B` (`prompt=32,760`, `decode_appended=8`, `max_abs_pos=32,767`, `606.13 ms`, `60.12 tok/s`, `2,017.9 MB`) pass **32K** and reject **64K/128K** (`ValueError`); `Mixtral-8x7B-GPTQ`'s single-GPU long-context ceiling remains **`UNVALIDATED`**.
- **Cached Audit & Reconciled 15/15 Non-Regression ([`cached_models_audit.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/cached_models_audit.md), [`reconciled_15_frozen_gates.md`](benchmarks/validation_artifacts/v4.1.0/phase25_qual/reconciled_15_frozen_gates.md)):** **`0` forbidden ATen compute ops** across all audited checkpoints (`Qwen2.5-0.5B` `96/96`, `Llama-3.2-1B-Instruct` `96/96`, `Mistral-7B` `32/32`, `0` fallbacks, Mixtral `0` routing host syncs/step); **`15/15` original `frozen_targets.json` gates `PASS`** on `e43cda7` (`Mistral-7B` `53.151 ms` prefill / `6.24 ms` TTFT / `251.32` `C=1` / `914.84` `C=4` / `3,341.6` `C=16` / `8,616.6 MB` VRAM, `Qwen2.5-0.5B` `4.145 ms` / `828.3 tok/s`, `Mixtral-8x7B` `138.71 tok/s` & `0` host syncs, `32L 32K FP8` `3.8204 ms/step`, `2,056 B/tok`, `http_nonstream C=64` **`2,946.19 tok/s` = `89.35%`** of `3,297.39 tok/s` in-proc; supplementary `http_stream C=64` = `2,985.39 tok/s` / `90.54%`); full pytest across `tests/ benchmarks/correctness/` **`329 passed` (GPU) / `219 passed, 110 skipped` (CPU)**, `black`/`ruff`/`mypy` clean across `96` source files.

#### 8. Phase 26 Audited Native Model Execution (`v4.2.0` — Qualified on `8a111dc`)

Phase 26 verifies native CuTile execution and unclamped FP64 numerical parity across **18 audited real-checkpoint cases in 6 architecture families (`trust_remote_code=False`, `local_files_only=True`)** while keeping **Audited Checkpoint Scope**, **Native Dispatch**, and **Numerical Parity** strictly separated ([`coverage_matrix.json`](benchmarks/validation_artifacts/v4.2.0/coverage_matrix.json), [`PHASE26_ARCHITECTURE_REPORT.md`](benchmarks/validation_artifacts/v4.2.0/PHASE26_ARCHITECTURE_REPORT.md), [`unresolved_paths.md`](benchmarks/validation_artifacts/v4.2.0/unresolved_paths.md)):

| Family | Real Checkpoints Qualified (Separate Columns: Native Dispatch / Numerical Parity) | Key Highlights & Boundaries |
|---|---|---|
| **Decoder-Only (6)** | `Llama-3.2-1B-Instruct` (**PASS** / **PASS**, `cos=0.999994`), `Mistral-7B-GPTQ` (**PASS** / **PASS**, `cos=0.999999`), `Qwen2.5-0.5B` (**PASS** / **PASS**, `cos=0.999998`), `Gemma-2B-it` (**PASS** / **PASS**, `cos=1.000000`), `Phi-3-mini-4k-instruct` (**PASS** / **PASS**, `cos=1.000000`), `Phi-1.5` (**PASS** / **PASS**, `cos=0.999997`) | All 5 HF decoders show `diff_sp=0.0` vs single-page cache (`page_size=16 -> 64`) and `sync_debug_mode("error")` clean; multi-prefix bucketed CUDA Graph replay verified **`96/96`** exact vs eager (`min_logits_cos_fp64 >= 0.9999999999999996`, `0` fallbacks in [`cuda_graph_vs_eager_parity.md`](benchmarks/validation_artifacts/v4.2.0/cuda_graph_vs_eager_parity.md)) on Llama, Mistral, Qwen2.5, Gemma (`unit_offset` + GeGLU), and Phi-3 (`d_head=96`). `Phi-1.5` (`parallel_residual`, partial RoPE `32/64`) runs eager native. |
| **MoE (3)** | `Mixtral-8x7B-GPTQ` (**PASS** / **PASS**, `cos=1.000000`), `DeepSeekMoE-3B` (**PASS** / **PASS**, `cos=0.999890`), `Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` (**PASS** / **PASS**, `cos=0.999374` vs CPU `Qwen2MoeForCausalLM` BF16 / `0.999999` vs dequant PT) | Zero host syncs on both prefill (`fused_moe_int4_swiglu_routed_native`) and decode (`cutile_moe_indexed_ffn`); `use_mla=True` & DeepSeek MLA rejected explicitly by `ArchitectureConfigContract`; `DeepSeekMoE-3B` (`use_mla=False`) evaluated against a composed Transformers ref (`LlamaForCausalLM + DeepseekV2Moe`, `trust_remote_code=False`). |
| **Vision (3)** | `ViT-B/16` (**PASS** / **PASS**, `cos=0.999999`), `SigLIP-B/16` + MAP Pooling (**PASS** / **PASS**, `cos=0.999999`), `CLIP-ViT-B/32` + `visual_projection` (**PASS** / **PASS**, `cos=0.999999`) | Full patch embed + transformer blocks + classifier / MAP attention pooling / projection head verified on native CuTile kernels (`0` forbidden ATen ops). |
| **Audio Seq2Seq (2)** | `Whisper-Tiny` (**PASS** / **PASS**, enc FP64 `0.999996`, dec `0.999988`, **`19/19`** greedy), `Speech2Text-Small` (**PASS** / **PASS**, enc FP64 `0.999959`, dec `0.999999`, **`19/19`** greedy) | Unclamped FP64 encoder cosine (`0.999995544967` flat, `0.999993` per-frame mean) evaluated separately from 18-step unconstrained autoregressive greedy generation (`AudioSeq2SeqExecutor`). |
| **Multimodal (2)** | `SmolVLM-256M-Instruct` (**PASS** / **PASS**, `pref=0.999994`, `dec=1.000000`), `LLaVA-1.5-7B` (**PASS** / **PASS**, `pref=1.000000`, `dec=0.999999`) | Verified image-conditioning delta (`6.004` / `4.063`) and explicit `stage_call_counts` proving vision/projector stages execute on prefill (`1, 12, 1` / `1, 23, 1`) and report **`0`** during cached text decode. |
| **Diffusion (2)** | `DiT-XL-2-256` (**PASS** / **PASS**, `1-step=1.000000`, `10-step=0.999530`), `PixArt-Sigma-XL-2-256` (**PASS** / **PASS**, `1-step=0.999999`, `10-step=0.998692`) | Native denoiser execution only: denoiser forward runs in CuTile, while CFG blending & `DDIMScheduler` updates run on host/PyTorch and VAE / T5 encoders are excluded. |

- **Phase 26 Non-Regression & 15/15 Reconciled Gates (`8a111dc`, [`reconciled_15_frozen_gates.md`](benchmarks/validation_artifacts/v4.2.0/reconciled_15_frozen_gates.md)):** All **`15/15`** original `frozen_targets.json` gates pass on `8a111dc`: `13/13` non-serving gates (`perf_spotcheck.json`: Mistral-7B `53.899 ms` prefill / `6.54 ms` TTFT / `250.74` `C=1` / `919.9` `C=4` / `3,363.49` `C=16` / `8,616.6 MB` VRAM, Qwen2.5-0.5B `4.151 ms` / `828.4 tok/s`, Mixtral-8x7B `138.29 tok/s` & `0` syncs, 32L 32K FP8 `3.821 ms/step`, `2,056.0 B/tok`) plus 3-boot `http_nonstream C=64` (**`2,930.15 tok/s`** >= `2,610.0` and **`88.79%`** >= `88.0%` of `3,300.04 tok/s` in-proc; isolation `4/4` & `16/16`, disconnect cleanup `0/0/1`; supplementary SSE `C=64` = `2,981.84 tok/s` / `90.36%`). Unchanged `cutile-forge regress --tier full` remains **`3 PASS / 5 FAIL`** (`0` regressions), pytest passes **`346` GPU / `236 passed, 110 skipped` CPU**, and `black --check` (`227` files) / `ruff check` / `mypy` (`98` sources) are clean. Phase 27 distributed runtime remains **`BLOCKED: hardware`**.

---

## Pillar III — Developer Guide, Serving, Distributed Runtime & Reproducibility

### 3.1 60-Second Installation & Quickstart

```sh
# Option A: Pull prebuilt CUDA 13.2 container built via CI (.github/workflows/docker.yml)
# (Note: local workstation docker daemon is BLOCKED due to docker.sock permission)
docker pull ghcr.io/samudragupto/cutile-forge:v4.2.0-cu132
docker run --rm --gpus all ghcr.io/samudragupto/cutile-forge:v4.2.0-cu132 \
    cutile-forge --help

# Option B: Editable source install (dash/bash compatible)
git clone https://github.com/samudragupto/cutile-forge.git
cd cutile-forge
python3 -m venv .venv
. .venv/bin/activate
export CUTILE_ARCH=sm_120   # or sm_89 for Ada (RTX 4060, UNVALIDATED on v3.1.0-v3.9.0)
pip install -e ".[cuda,dev,serve]" --no-build-isolation
```

### 3.2 Python SDK & `torch.compile(backend="cutile_forge")` Usage

#### 1. Zero-Code-Change `torch.compile` Backend (Transformer + General Ops)

```python
import torch
import torch.nn.functional as F
import cutile_forge  # registers backend="cutile_forge" with torch._dynamo

def model(x, w, idx, emb_w, conv_w, img):
    h = F.gelu(F.layer_norm(F.linear(x, w), (w.shape[0],)), approximate="tanh")
    s = torch.sum(h, dim=-1) + torch.cumsum(h, dim=-1)[:, -1]
    e = F.embedding(idx, emb_w)
    c = F.conv2d(img, conv_w, padding=1)
    return s, torch.bmm(e, e.transpose(-1, -2)), torch.amax(c.flatten(2), dim=-1)

compiled_model = torch.compile(model, backend="cutile_forge")
```

#### 2. Imperative Developer SDK (`Graph` + `compile`) & CLI Inspection

```python
from cutile_forge.sdk import DType, Graph, compile

g = Graph(name="mlp_block")
x = g.input("x", shape=(32, 128), dtype=DType.FP16)
w = g.input("w", shape=(128, 256), dtype=DType.FP16)
y = g.silu(g.matmul(x, w))
g.output(y)

artifact = compile(g, target="sm_120")
print(artifact.summary())
```

```sh
cutile-forge doctor                            # Verify CUDA 13.x, cuda-tile, pinned DDR5, SMs
cutile-forge inspect --seq-len 128 --target sm_120  # Print CuTileVision fusion & HBM lifetime report
```

#### 3. Autograd Training (`CuTileLinearFn`, `CuTileLayerNormFn`) & Multi-Tensor AdamW

```python
import torch
from cutile_forge.kernels import (
    cutile_gelu_autograd,
    cutile_grad_clip_norm,
    cutile_layernorm_autograd,
    cutile_linear_autograd,
    cutile_multi_tensor_adamw,
)

# Drop-in autograd forward + CuTile backward kernels + single-launch decoupled AdamW
h = cutile_linear_autograd(x, w1, b1)
h = cutile_gelu_autograd(cutile_layernorm_autograd(h, ln_w, ln_b))
pred = cutile_linear_autograd(h, w2, b2)
torch.nn.functional.mse_loss(pred, target).backward()
cutile_grad_clip_norm(params, max_norm=1.0)
cutile_multi_tensor_adamw(params, [p.grad for p in params], m_bufs, v_bufs, step=1, lr=5e-2)
```

#### 4. ONNX Graph Import (`import_onnx_model`)

```python
from cutile_forge.onnx_import import import_onnx_model
from cutile_forge.sdk import compile

sdk_graph = import_onnx_model("model.onnx")
artifact = compile(sdk_graph, target="sm_120")
```

#### 5. Unified ModelGraph & Multi-Format Checkpoints (`UnifiedModelGraph`, `load_unified_checkpoint`)

```python
from cutile_forge.models import build_model_graph, load_unified_checkpoint

# Declarative multi-architecture model IR lowered through TFG passes
mm_graph = build_model_graph("llava", num_hidden_layers=2)
tfg, report = mm_graph.compile_tfg(batch_size=1, seq_len=16)

# Auto-detects FP16/BF16/GPTQ/AWQ/GGUF(Q4_K_M,Q4_0,Q8_0)/FP8 + auto HybridLayerBudgeter
ckpt = load_unified_checkpoint("~/models/mistral_7b_4bit", device="cuda")
```

#### 6. High-Level `InferenceEngine` & `HybridLayerBudgeter` (7B / 47B / 70B)

```python
from cutile_forge.engine import InferenceEngine, HybridLayerBudgeter

engine = InferenceEngine.from_pretrained(
    "~/models/mistral_7b_4bit",
    target_arch="sm_120",
    use_cuda_graph=True,
)
print(engine.generate("The capital of France is", max_new_tokens=32))
```

#### 7. Building & Compiling a Custom `FusionGraph`

```python
from cutile_forge.forge.fusion_graph import build_mistral_layer_tfg
from cutile_forge.forge.codegen import compile_tfg

tfg = build_mistral_layer_tfg(batch_size=1, seq_len=128)
artifact = compile_tfg(tfg, target_arch="sm_120")
print(f"Fused kernels: {len(artifact.kernels)}")  # 3 fused CuTile kernels
```

### 3.3 Production OpenAI Server (`cutile-forge serve`)

CuTileForge serves an OpenAI-compatible FastAPI runtime powered by `ContinuousBatchScheduler` (`v3.3.0+`, slot-isolated continuous batching with SSE & future unification, `--max-batch-size 64`, `--batch-wait-ms 2.0`), `RadixPrefixCache`, optional Bearer token authentication (`401 Unauthorized` when missing/invalid), concurrent request backpressure (`429 Too Many Requests`), Prometheus-style `/metrics`, and Server-Sent Events (`stream=True`) streaming:

```sh
# Launch OpenAI-compatible FastAPI server with DynamicBatcher & RadixPrefixCache
cutile-forge serve --model ~/models/mistral_7b_4bit --host 127.0.0.1 --port 8000 --target sm_120

# Non-streaming request & metrics probe
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral_7b_4bit","messages":[{"role":"user","content":"Explain tile fusion."}],"max_tokens":32}'
curl http://127.0.0.1:8000/metrics

# SSE token streaming
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral_7b_4bit","messages":[{"role":"user","content":"Count from 1 to 5"}],"max_tokens":32,"stream":true}'
```

### 3.4 Distributed GPU Runtime (`cutile_forge.distributed`)

`cutile_forge.distributed` provides clean, composable distributed execution abstractions over a pluggable `CommTransport` multi-node/multi-rank collective layer (`all_reduce_sum`, `all_gather`, `reduce_scatter_sum`, `all_to_all`, `send_recv`):
- **Tensor Parallelism:** `ColumnParallelLinear`, `RowParallelLinear`, `TensorParallelSwiGLUMLP`, `TensorParallelGQAAttention`
- **Pipeline Parallelism:** `PipelineStage`, `PipelineParallelEngine` (micro-batch GPipe/1F1B schedule)
- **Expert Parallelism:** `ExpertParallelMoE` (`all_to_all` token dispatch & combine)
- **Distributed KV-Cache & Scheduler:** `DistributedPagedKVCache` (`PP × TP` head/layer sharding) and `DistributedScheduler` (`DP × PP × TP` load balancing)

*Note: Validated for exact mathematical equivalence against single-device execution (`max_abs_diff == 0.0` for PP, EP, and Distributed KV-Cache; `< 2e-3` FP16 reduction tolerance for TP); multi-rank timings on this single-GPU workstation are executed via `LoopbackCommTransport` and explicitly labeled `simulated` (`PENDING_HARDWARE` on physical multi-GPU NVLink/PCIe hosts).*

### 3.5 Phase 14–23 Production Validation, Operational Limits & Compatibility Reports

`v3.1.0 → v3.9.0` maintains permanent release-validation infrastructure (`benchmarks/production/`, `benchmarks/validation_artifacts/`, and automated CI evidence schemas) distinguishing **`MEASURED`**, **`REPRODUCED`**, **`SIMULATED`**, **`DEGRADED`**, **`UNSUPPORTED`**, **`NOT_RUN`**, and **`BLOCKED`** claims across real checkpoints and live serving:

| Area | Verified result (`MEASURED` on RTX 5090, `sm_120`) | Limitation / unverified coverage |
|---|---|---|
| **Mistral-7B-v0.1-GPTQ (`C=1/4/16`)** | `167.03 / 621.53 / 2,308.02 tok/s` (`8,570–8,679 MB` VRAM, `v3.6.0` isolated run); `cutile-forge regress` `cos=1.000000`, `4/5` greedy (`v3.9.0`) | SGLang `0.5.23` is faster (`265.01 / 969.40 / 3,261.84 tok/s`, `18,512–18,532 MB` VRAM); `vLLM 0.34.0` marks `desc_act=True` GPTQ **`UNSUPPORTED`**; `TensorRT-LLM 1.3.0` **`NOT_RUN`** (`triton_kernels` import error) |
| **Qwen2.5-0.5B (`FP16`, `C=1`)** | `HF Transformers 5.23.0`: `166.56 tok/s`; `vLLM 0.34.0`: `694.12 tok/s`; `SGLang 0.5.23`: `803.05 tok/s` (historical `v3.6.0` isolated run, unmatched); Phase 24 added `NativeFP16DecoderRuntime` (`892.75 tok/s`, CUDA Graph replay, `graph_fallback_count=0`) | External benchmark pre-dates cached KV & `NativeFP16DecoderRuntime` (`170.27 tok/s`, **`DEGRADED`** on `v3.6.0` `UnifiedModelExecutor`); strict `regress --tier full` still runs uncached `UnifiedModelExecutor` (`4/5 FAIL`) |
| **Real Long-Context (`Mistral-7B` & `Mixtral-8x7B`)** | Real 32L Mistral `4K..32K` runs (`118.64 -> 46.97 tok/s` FP16; `106.66 -> 37.46 tok/s` FP8) and real 32L Mixtral-8x7B `512..8192` (`33.03 -> 14.74 tok/s`, `27.93 GB` alloc) | Mistral `64K` **`UNSUPPORTED`** (`max_position_embeddings=32768`); quality degrades sharply `>4K` without sliding window (`PPL 602..16,606`); FP8 decode slower (`7.58 vs 3.84 ms` synthetic `32K`) |
| **Quantization Accuracy (32L real + 8L repacked)** | Real 32L GPTQ: `2/2` exact greedy match (`0.0211%` PPL diff); Phase 15 real all-layer PPL verified (`Qwen2.5-0.5B` `GPTQ/AWQ/FP8/GGUF`, `Mistral` `GGUF Q4_K_M`) | `Qwen2.5-0.5B GGUF_Q4_K_M` (`Q5_0` tensors) is **`UNSUPPORTED`**; `qwen2_moe`/`deepseek_moe` are **`SYNTHETIC-ONLY`**; 8L repacked `FP8_e4m3_tensor` (`div=7`), `GGUF_Q4_K` (`div=5`) show divergence |
| **Live Serving Soak & Continuous Batching** | **15-min sustained HTTP soak (`900.1 s`)**: `10,092/10,092` OK (`0` failures); Phase 24 RC2 (`406660f`) SSE `C=64`: **`2,996.54 tok/s`** (`90.23%` **PASS**) and `http_nonstream C=64`: **`2,947.99 tok/s`** (`88.77%` **PASS**) | Historical Phase 16 **`http_nonstream C=64`** remains recorded as **`FAIL`** (`2,519.59 tok/s`, `84.99%` 3-run median vs `>= 85%`; single run-0 `85.02%` does not override median) |
| **Multi-GPU & Hardware Matrix** | Single-GPU loopback mathematical equivalence **`SIMULATED`** (`0.0` PP/EP/KV diff, `< 2e-3` TP) | Physical multi-GPU **`BLOCKED: hardware`**; RTX 4060 (`sm_89`) **`UNVALIDATED`** (`v3.1.0–v3.9.0`); Docker daemon **`BLOCKED`**; Independent repro **`PENDING_INDEPENDENT_RUN`** |

- **Release Validation & Operational Reports:** [Final Compatibility Matrix (`29` cells)](docs/FINAL_COMPATIBILITY_MATRIX.md) · [Operational Limits](docs/OPERATIONAL_LIMITS.md) · [Hardware Support Matrix](docs/HARDWARE_SUPPORT_MATRIX.md) · [External Engine Comparison](docs/EXTERNAL_ENGINE_COMPARISON.md) · [Clean-Room Reproduction](docs/REPRODUCE.md) · [Model Compatibility](docs/MODEL_COMPATIBILITY.md) · [Quantization Accuracy](docs/QUANTIZATION_ACCURACY_REPORT.md) · [Serving Production](docs/SERVING_PRODUCTION_REPORT.md) · [Reliability Report](docs/RELIABILITY_REPORT.md) · [Kernel Regression Report](docs/KERNEL_REGRESSION_REPORT.md) · [Validation Artifacts Archive](benchmarks/validation_artifacts/)

### 3.6 Repository Architecture & Reproducibility

```text
cutile-forge/
├── cutile_forge/
│   ├── sdk/            # Imperative Graph builder, Device/DType, KernelRegistry, compile()
│   ├── forge/          # TFG IR, OpRegistry, PassManager, fusion rules, Stage -1 DMA, FX backend
│   ├── autotune/       # CuTileTune v2 (TuningDB, shape_fingerprint, quantized/BMM/reduction tuners)
│   ├── vision/         # CuTileVision v2 fusion & HBM lifetime/timeline inspector
│   ├── kernels/        # Native cuda.tile kernels (LLM, universal_quant, vision, training+AdamW)
│   ├── models/         # UnifiedModelGraph, 13-family MODEL_REGISTRY (LLM/MoE/ViT/Audio/DiT/LLaVA)
│   ├── runtime/        # CuTileTensor, NativeStreamManager, NativeModelRuntime, NativePagedKVCache
│   ├── distributed/    # TP/PP/EP, DistributedPagedKVCache, DistributedScheduler, CommTransport
│   ├── engine/         # InferenceEngine, PagedKVCache, RadixPrefixCache, HybridLayerBudgeter
│   ├── server/         # OpenAI FastAPI server, ContinuousBatchScheduler, Bearer Auth (401), 429, /metrics, SSE
│   ├── bench/          # CuTileBench v2 telemetry, Nsight profiler harness, Roofline
│   ├── onnx_import.py  # ONNX -> SDK Graph importer
│   ├── doctor.py       # Hardware & cuda.tile readiness diagnostics (`cutile-forge doctor`)
│   └── baselines/      # CUDA C++ (cp.async + WMMA) & cuBLAS pybind11 reference baselines
├── tests/              # 346 GPU tests (tests/ + benchmarks/correctness/), 236 passed / 110 skipped on CPU
├── benchmarks/         # Micro-benchmarks, E2E Phases 9–12, benchmarks/production/, validation_artifacts/
├── scripts/            # Publication & validation figure generators (docs/images_5090, docs/figures)
└── docs/               # Matrices, limits, RESULTS_RTX5090.md, ARCHITECTURE.md, TFG_COMPILER.md, preprint
```

```sh
. .venv/bin/activate
export CUTILE_ARCH=sm_120
export HF_HOME=/var/tmp/arrhat_models/hf_cache

# 1. Run full lint, type-check, GPU (346 passed) & CPU-only (236 passed, 110 skipped) verification gate
ruff check cutile_forge/ benchmarks/ tests/ examples/
black --check cutile_forge/ benchmarks/ tests/ examples/
mypy cutile_forge/ --ignore-missing-imports
python3 -m pytest -q tests/ benchmarks/correctness/
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q tests/ benchmarks/correctness/

# 2. Run 8-model regression suite (unchanged strict thresholds)
cutile-forge regress --tier full --output benchmarks/validation_artifacts/v4.2.0/regress_full
```

#### Further Documentation
- [docs/RESULTS_RTX5090.md](docs/RESULTS_RTX5090.md) — Complete RTX 5090 (`sm_120`) tables, figures, real 47B/70B logs, and Phases 9–14 telemetry
- [docs/RESULTS.md](docs/RESULTS.md) — Lenovo LOQ 15APH8 RTX 4060 Laptop (`sm_89`, 8 GB VRAM) benchmark suite
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) & [docs/TFG_COMPILER.md](docs/TFG_COMPILER.md) — TFG IR, generalized passes, runtime, and Stage -1 DMA internals
- [docs/paper/cutileforge_preprint.md](docs/paper/cutileforge_preprint.md) & [docs/blog/introducing-cutileforge.md](docs/blog/introducing-cutileforge.md) — Technical preprint & engineering writeup

### 3.7 Citation & License

```bibtex
@software{nag_nasre_2026_cutileforge,
  title   = {CuTileForge: A Tile-Fusion Graph Compiler and Hybrid PCIe-Streaming Inference Engine on NVIDIA CuTile},
  author  = {Nag, Arrhat and Nasre, Rupesh},
  year    = {2026},
  version = {4.2.0},
  url     = {https://github.com/samudragupto/cutile-forge},
  license = {MIT}
}
```

MIT — see [LICENSE](LICENSE).
