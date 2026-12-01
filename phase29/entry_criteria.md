# Phase 29 Entry Criteria & Baseline Status (`CuTileForge v5.1.0`)

- **Base Release Decision (`EC1`):** `v5.0.0` was **PROMOTED** as a validated **single-GPU wheel release** on `origin/main` at tag `v5.0.0`, commit `d14ad846ba28441a384b4064a9c41a807ab99001` (release code commit `56bc97840365e66fdd2db4b08f46ca93ce0ec4dc`, `cutile_forge/` tree `9e25fb46e15bb2325446f6f950ee28e783f8aa5d`).
- **Working Branch:** `phase29-v5.1.0` in `/var/tmp/arrhat_models/cutile_forge_p29`.
- **Inherited Non-Gating Track Status:**
  - **Container validation:** `UNVALIDATED (BLOCKED: /var/run/docker.sock permission denied)`. Not claimed as supported.
  - **Phase 27 Distributed Multi-GPU:** `DEFERRED / BLOCKED (hardware: 1 physical NVIDIA GeForce RTX 5090 sm_120)`. Prototype only until >= 2 physical GPUs validate transfers and synchronization.
  - **Strict 8-Model Regression Baseline:** `3 PASS / 5 FAIL` under unchanged strict gates.

## EC2: Inherited Phase 25 Open Items

| Open Item | Status | Evidence & Notes |
|---|---|---|
| Phase 22 root-cause status | **OPEN / UNRESOLVED** | Historical `v3.9.0` (`6fca871`) Mixtral P2 step-185 mismatch (`28723` vs `28725`) did not reproduce on `v4.0.0` (`ed53d3b`) or `v4.1.0` (`e43cda7`), where all 4 canonical replay paths match `28725`, but historical root cause was not isolated; Mixtral-8x7B strict gate remains `FAIL (3/5)`. |
| Mixtral bisect (`6fca871..ed53d3b`) | **OPEN** | Endpoint 4-way replay recorded in Phase 25A (`phase25a/mixtral_p2_replay.md`); no commit-by-commit git bisect was executed. |
| Held-out `5 x 256` gate per precision format | **OPEN** | Phase 25 ran `1 x 32` (`32/32`) on `Qwen2.5-0.5B` and `Mistral-7B-GPTQ` across `fp16`/`bf16`/`fp8_e4m3fn` plus synthetic seeds `1001..1016`, not `5 x 256` per precision format. |
| FP8 attention margin distribution | **OPEN** | Phase 25 measured synthetic worst-case `max_abs_diff`/`min_cos` (`oracle_and_precision.md`), not real-checkpoint top-1 vs top-2 logit margin distributions relative to FP8 perturbation. |

## EC3: Phase 25E Prefix-Cache Claims Reconciliation

Phase 25E (`memory_and_prefix.json`) measured TTFT speedup using `RadixPrefixCache` dense tensor cloning (zero physical KV block sharing; `hit_rate` logged `0.0`), while `ContinuousBatchScheduler`'s `DynamicBlockPool` + `BlockRadixPrefixCache` path was unwired from `runtime.kv_cache` and still recomputed full prompts from position 0. Per Phase 29 rules, prefix caching is treated as **implemented in split prototypes, UNVERIFIED until 29A/29B pass**.

## EC4: Pinned External Baseline & Runtime Environments

Recorded in [`external_baseline_env.json`](env/external_baseline_env.json) with full package freezes:
- **`vllm_env`** ([`vllm_env_pip_freeze.txt`](env/vllm_env_pip_freeze.txt)): Python `3.12.3`, `vllm==0.34.0`, `torch==2.14.0+cu130`, `transformers==5.22.2`, `flashinfer-python==0.7.3`
- **`sglang_env`** ([`sglang_env_pip_freeze.txt`](env/sglang_env_pip_freeze.txt)): Python `3.12.3`, `sglang==0.5.23`, `torch==2.14.1+cu130`, `transformers==5.19.0`, `flashinfer-python==0.7.2`
- **`cutile_env`** ([`cutile_env_pip_freeze.txt`](env/cutile_env_pip_freeze.txt)): Python `3.12.3`, `torch==2.15.0+cu132`, `cuda-tile==1.8.1`, `transformers==5.23.0` on `NVIDIA GeForce RTX 5090` (driver `595.58.03`, `32607 MiB`, `sm_120`).
