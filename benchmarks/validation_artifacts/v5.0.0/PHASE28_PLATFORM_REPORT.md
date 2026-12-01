# Phase 28 Single-GPU Production Platform Qualification Report (`v5.0.0`)

- **Branch:** `phase28-v5.0.0` (descending from verified `v4.2.0` tag `d52bffb9afce2a6962765de7b95aac878ad039bb`, CI/Release runs `46495463662`, `46495458641`, `46495458226` succeeded)
- **Release Preparation Commit (`V500_CODE_SHA`):** `56bc97840365e66fdd2db4b08f46ca93ce0ec4dc` (`cutile_forge/` tree `9e25fb46e15bb2325446f6f950ee28e783f8aa5d`, package version `5.0.0`; **hold before merge/tag/push** awaiting explicit wheel-first release decision)
- **Core Platform & Non-Regression Qualification SHA:** `741cf5a4051a675dc79a26aa4cb4a4ff7e3e8e08` (`cutile_forge/` tree `4299a64bedcabb1f157fcfc59d7801687397965d`). Diff `741cf5a..56bc978 -- cutile_forge/` touches only `__init__.py` (version `"5.0.0"`), `cli.py` (`--admin-api-key` help string), and `server/app.py` (fail-closed `_authorize_admin` hardening + admin audit log events), leaving all kernels, runtimes, scheduler, and `/v1/chat/completions` serving paths unchanged.
- **Hardware & Environment:** Single `NVIDIA GeForce RTX 5090 (sm_120)`, `CUDA 13.2`, `HF_HUB_OFFLINE=1`
- **Single-GPU Scope & Status Boundaries:** Single-GPU deployment and tested workloads only; Phase 27 distributed GPU runtime remains **`BLOCKED: hardware`**, container deployment remains **`UNVALIDATED`** (`/var/run/docker.sock` permission denied; no rootless/GPU container runtime), and the `92.05s` mixed-model soak is measured short-duration loopback soak evidence rather than a long-duration reliability guarantee.

---

## 0. `v5.0.0` Pre-Promotion Verification (`56bc978`, [`v500_pre_promotion_audit.json`](v500_pre_promotion_audit.json))

| Check | Result on `56bc978` | Status |
|---|---|---:|
| **`5.0.0` Wheel Smoke (Isolated Install)** | Built `cutile_forge-5.0.0-py3-none-any.whl` from clean commit (`Version: 5.0.0` in `METADATA`), installed via `pip install --no-deps --target`, imported outside source tree (`__version__ == "5.0.0"`), ran CLI `--help` / `models validate` / `doctor --require-gpu` / `load Qwen/Qwen2.5-0.5B` (`1,234.77 MB`) + live `cutile-forge serve` (`/health` `"version": "5.0.0"`, `/ready`, sync + SSE `openai.OpenAI` completions) | **PASS** |
| **Admin Endpoints Protection (`/v1/admin/models/{load,unload,swap}`)** | Disabled by default (`admin_api_key=None` → `403 admin_disabled` across unauth, regular `api_key`, forged headers, and default `cutile-forge serve` CLI); when `--admin-api-key` is configured: missing bearer `401`, client/tenant/wrong keys `403` with `0` state mutations, valid operator key `200` on live GPU unload/reload + inference, `0` secret/prompt leaks in audit logs | **PASS** |
| **Full CPU & GPU Suites (`56bc978`)** | CPU (`pytest_cpu_v500_rc.txt`): **`248 passed, 19 skipped` (`19.77s`)**; GPU (`pytest_gpu_v500_rc.txt`): **`358 passed` (`81.06s`)**; CI `ruff`/`black --check`/`mypy` (`cutile_forge/ benchmarks/ tests/ examples/`) clean | **PASS** |
| **Container Runtime on GPU Host** | `/usr/bin/docker` daemon socket `/var/run/docker.sock` permission denied (`uid=1010(arrhat)`), `podman`/`newuidmap`/`nvidia-ctk`/`nvidia-container-cli`/rootless socket absent | **`UNVALIDATED` (`BLOCKED`)** |

---

## 1. Stage 28A / 28B / 28C Platform Verification Summary

Artifact sources: [`phase28_platform_qual.json`](phase28_platform_qual.json), [`phase28_clean_install_and_container.json`](phase28_clean_install_and_container.json), [`phase28_repros_after_fix.txt`](phase28_repros_after_fix.txt), [`provenance_manifest.json`](provenance_manifest.json).

| Track / Gate | Measured (`741cf5a`) | Frozen / Target Budget | Verdict |
|---|---|---|---:|
| Pre-fix Repro Archive (`tests/test_phase28_repros.py`) | `6 failed` on `f016d9f` -> **`6 passed` (`0.83s`)** on `741cf5a` | 6/6 PASS | **PASS** |
| Official `openai.OpenAI` Client Conformance | `24/24` (`100%`) reconnects (`Connection: close`), `finish_reason="length"` & `"stop"`, SSE `stream_options={"include_usage": True}`, `404` unknown model, `400` (`n=2`), `401` unauth | 100% pass, exact codes | **PASS** |
| Multi-Model Concurrent Residency (`mistral-7b-4bit` + `qwen2.5-0.5b`) | `2` models resident; `7,938.21 MB` allocated (`8,260.72 MB` peak) | `>= 2` models, `<= 16,384.0 MB` | **PASS** |
| Concurrent Interleaved Serving (`C=8`, Mistral + Qwen) | `8/8` (`1.0`) greedy parity vs standalone references; `0` cross-model KV hits | `1.0` parity, `0` cross-model hits | **PASS** |
| Live Drain, Unload & Swap Rollback | `drain_inflight_dropped = 0`, **`1,403.7 MB`** VRAM reclaimed on `qwen2.5-0.5b` unload; bad-`kv_dtype` swap rejected (`400`) preserving `mistral-7b-4bit` `READY` | `0` dropped, `>= 500.0 MB` reclaim, rollback safe | **PASS** |
| Multi-Turn Prefix Reuse & Tenant/Privacy Isolation | `2` warm prefix hits (`1.0` parity vs cold), `0` cross-tenant/forged-header hits, **`0`** prompt/secret leaks in `StructuredAuditLogger` | `>= 2` hits, `1.0` parity, `0` hits/leaks | **PASS** |
| Overload, Exhaustion, Timeout & Zero-Leak Cleanup | `429` overload, `503` KV exhaustion, `504` timeout; `0` unhandled `500`s; `post_cancel_active_slots = 0`, `post_cancel_leaked_blocks = 0` | `429/503/504`, `0` `500`s/leaks | **PASS** |
| Sustained Mixed-Model Short-Duration Loopback Soak (`mistral-7b-4bit` + `qwen2.5-0.5b`, `741cf5a`) | **`92.05s`**, **`3,852`** requests, **`0`** errors (`0.0%`), **`0.0 MB`** post-warmup VRAM drift (`7,976.22 MB` stable); post-drain `0` inflight / `0` active slots / `0` used blocks; TTFT p50/p95/p99 `23.49 / 82.94 / 84.20 ms`, ITL p50/p95/p99 `4.33 / 4.36 / 4.40 ms`, E2E p50/p95/p99 `71.42 / 96.61 / 97.84 ms` (short-duration loopback soak evidence, not a long-duration reliability guarantee) | `>= 90.0s`, `0.0%` err, `<= 64.0 MB` drift, `0` leaks | **PASS** |
| Repeated Clean Server Boots (`cutile-forge serve`) | `3/3` clean boots (`10.68s`, `10.76s`, `11.24s`) serving `/ready` + `openai.OpenAI` | `3` clean boots | **PASS** |
| Real-GPU Bounded Autotuning (`quant_gemm`, `gptq`) | `3` trials, `1` NaN candidate rejected, `tile=[16, 32, 64]`, **`0.0232 ms`**, persisted under `mistral-7b-4bit` scope, clean `rollback()` | Bounded + reject + rollback | **PASS** |
| Clean Wheel Build & Isolated CLI/SDK/GPU Serve Smoke | Built `cutile_forge-5.0.0-py3-none-any.whl` on `56bc978` (`v500_pre_promotion_audit.json`), imported outside source tree (`5.0.0`), `models validate`, `doctor --require-gpu`, CLI `load Qwen/Qwen2.5-0.5B`, live `serve` + sync/stream `openai` client, default admin `403` | Clean `5.0.0` wheel + smoke | **PASS** |
| Container Daemon Execution (`Dockerfile`, `docker-compose.yml`) | Docker CLI present (`/usr/bin/docker`); daemon socket `/var/run/docker.sock` permission denied, no rootless/GPU container runtime | Label **`UNVALIDATED`** (`BLOCKED`) | **`UNVALIDATED`** |

---

## 2. Matched Non-Regression on `741cf5a4051a675dc79a26aa4cb4a4ff7e3e8e08`

### 2.1 Full Pytest, Phase 26 `18/18` Checkpoints & Strict 8-Model Regression

- **Full CPU Suite (`CUDA_VISIBLE_DEVICES="" pytest tests/ -q`):** **`247 passed, 19 skipped`** in `19.32s` (`0` failures; runtime/SDK module-isolation invariants preserved via PEP 562 lazy exports) — [`pytest_cpu_full.txt`](pytest_cpu_full.txt).
- **Full GPU Suite (`pytest tests/ benchmarks/correctness/ -q`):** **`357 passed`** in `168.73s` (`0` failures, `0` skips) — [`pytest_gpu_full.txt`](pytest_gpu_full.txt).
- **Phase 26 `18/18` Real-Checkpoint Native Qualification (`eval_phase26_qual.py --only all`):** **`18/18 PASS`** native dispatch & numerical parity across 6 families — [`phase26_18model_non_regression.json`](phase26_18model_non_regression.json).
- **Unchanged Strict 8-Model Regression (`cutile-forge regress --tier full`):** **`3 PASS / 5 FAIL`** (`0` regressions vs `v4.2.0` baseline: `Mistral-7B`, `LLaVA-1.5`, `DiT-XL/2` `PASS`; unchanged 5 misses on `Qwen2.5-0.5B`, `Mixtral-8x7B`, `SigLIP`, `Whisper-Tiny`, `Llama-2-70B`) — [`regress_full/regress_full.json`](regress_full/regress_full.json).

### 2.2 Reconciled Original `15/15` Frozen `v4.0.0` Gates (`frozen_targets.json`)

Source: [`frozen_15_gates_reconciliation.json`](frozen_15_gates_reconciliation.json), [`frozen_13_nonserving.json`](frozen_13_nonserving.json), [`phase28_serving_c64/summary.json`](phase28_serving_c64/summary.json).

| Gate ID | Description | `v4.2.0` | `v5.0.0-candidate` (`741cf5a`) | Frozen Target | Verdict |
|---|---|---:|---:|---:|---|
| `prefill_mistral7b_gptq.prefill_512_ms` | Mistral-7B-GPTQ Prefill S=512 (ms) | `53.899` | `53.923` | `<= 55.0` | **PASS** |
| `prefill_mistral7b_gptq.c1_ttft_ms` | Mistral-7B-GPTQ C=1 TTFT (ms) | `6.54` | `6.46` | `<= 10.5` | **PASS** |
| `small_lm_qwen25_05b.prefill_512_ms` | Qwen2.5-0.5B Prefill S=512 (ms) | `4.151` | `4.147` | `<= 8.0` | **PASS** |
| `small_lm_qwen25_05b.c1_decode_tok_s` | Qwen2.5-0.5B C=1 Decode (tok/s) | `828.4` | `828.01` | `>= 500.0` | **PASS** |
| `decode_mistral7b_gptq.c1_tok_s` | Mistral-7B-GPTQ C=1 Decode (tok/s) | `250.74` | `251.33` | `>= 220.0` | **PASS** |
| `decode_mistral7b_gptq.c4_tok_s` | Mistral-7B-GPTQ C=4 Decode (tok/s) | `919.9` | `919.23` | `>= 800.0` | **PASS** |
| `decode_mistral7b_gptq.c16_tok_s` | Mistral-7B-GPTQ C=16 Decode (tok/s) | `3363.49` | `3355.41` | `>= 2850.0` | **PASS** |
| `decode_mistral7b_gptq.c1_itl_p50_ms` | Mistral-7B-GPTQ C=1 ITL p50 (ms) | `3.99` | `3.98` | `<= 4.5` | **PASS** |
| `decode_mixtral_8x7b_gptq.c1_tok_s` | Mixtral-8x7B-GPTQ C=1 Decode (tok/s) | `138.29` | `138.68` | `>= 62.0` | **PASS** |
| `decode_mixtral_8x7b_gptq.routing_host_syncs_per_step` | Mixtral-8x7B-GPTQ Routing Host Syncs / Step | `0.0` | `0.0` | `<= 0.0` | **PASS** |
| `memory_and_fp8_kv.fp8_bytes_per_token` | FP8 KV Bytes/tok/layer (H_kv=8, D=128) | `2056.0` | `2056.0` | `<= 2056.0` | **PASS** |
| `memory_and_fp8_kv.mistral_vram_mb` | Mistral-7B-GPTQ Peak VRAM (MB) | `8616.6` | `8616.6` | `<= 8800.0` | **PASS** |
| `memory_and_fp8_kv.32l_32k_fp8_ms_per_step` | 32L 32K FP8 Decode Step Latency (ms) | `3.821` | `3.8255` | `<= 3.86` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_pct` | HTTP Non-Streaming C=64 Efficiency (%) | `88.79` | **`90.5`** (`2986.09 / 3299.39`) | `>= 88.0` | **PASS** |
| `http_serving_c64_nonstream.http_nonstream_c64_tok_s` | HTTP Non-Streaming C=64 Throughput (tok/s) | `2930.15` | **`2986.09`** (CV `0.11%`) | `>= 2610.0` | **PASS** |

- Supplementary SSE `http_stream C=64` (3-boot median): `2,907.76 tok/s` (`88.13%` of `3,299.39 tok/s` in-proc). Request isolation `4/4` & `16/16` and mid-stream disconnect cleanup (`inflight_after=0, active_kv_slots=0`) passed across all 3 boots.
