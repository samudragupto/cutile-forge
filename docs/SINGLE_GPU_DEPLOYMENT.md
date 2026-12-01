# Single-GPU Production Deployment Guide (`v5.0.0-candidate`)

## Scope and Hardware Boundary

CuTileForge targets **single-GPU production inference** on supported CUDA hardware (validated on NVIDIA GeForce RTX 5090 `sm_120` with CUDA 13.2).

- **Phase 27 multi-GPU features are deferred (`BLOCKED: hardware`)**: there is no tensor parallelism (TP), pipeline parallelism (PP), expert parallelism (EP), NCCL collective runtime, distributed KV cache, or cross-GPU scheduling in this release.
- **Horizontal scaling across nodes/GPUs** must be performed by deploying independent, stateless single-GPU `cutile-forge serve` replicas (one GPU per process/container) behind a standard Layer-7 HTTP load balancer (such as Envoy, NGINX, or Kubernetes Ingress). Replicas do **not** share radix KV state or coordinate GPU kernels across hosts.

## Offline Verification & Launch

1. Validate local checkpoints (contract + pinned revision + estimated VRAM) before starting:

```bash
cutile-forge models validate --model /home/arrhat/models/mistral_7b_4bit --max-seq-len 2048 --json
```

2. Launch a single-GPU OpenAI-compatible server with optional concurrent co-hosted models:

```bash
cutile-forge serve \
  --model /home/arrhat/models/mistral_7b_4bit \
  --extra-model qwen2.5-0.5b=Qwen/Qwen2.5-0.5B \
  --native-runtime \
  --vram-budget-gb 16.0 \
  --max-queue-depth 128 \
  --request-timeout-s 60.0 \
  --tenant-api-key tenant_a=sk-tenant-a \
  --admin-api-key sk-admin-secret \
  --log-json
```

## Health, Readiness, Metrics & Security

- `GET /health`: liveness check (`200 ok`).
- `GET /ready`: readiness probe (`200` only while at least one model is `READY`; `503` otherwise).
- `GET /metrics` and `GET /metrics/prometheus`: active KV slots, radix prefix hits/misses/rejections, queue wait / TTFT / ITL / E2E percentiles, current & peak CUDA VRAM, host RSS, and per-model state.
- **Prefix cache isolation**: cross-request HTTP prefix reuse is disabled unless `tenant_api_keys` is configured server-side; forged `X-Tenant-ID` / `X-User-ID` headers are ignored.
- **Privacy**: `--log-json` emits allowlisted structured metadata only (`request_id`, `model`, `revision`, `tenant_id`, `status_code`, token counts, latency metrics) — prompts, completions, and bearer secrets are never logged.

## Container Artifacts (`Dockerfile` & `docker-compose.yml`)

This repository ships pinned single-GPU `Dockerfile` and `docker-compose.yml` definitions with non-root execution, read-only model mounts, and `/ready` health checks.

> **Host Runtime Status:** On the RTX 5090 validation host without root/Docker-group permissions (`/var/run/docker.sock` permission denied), live container build/boot execution is recorded as `BLOCKED: environment/permissions`; clean wheel packaging and isolated virtual-environment CLI/SDK/GPU serving smoke tests are validated directly.
