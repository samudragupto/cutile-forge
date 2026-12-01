# Single-GPU Production Deployment Guide (`v5.0.0`)

## Scope and Hardware Boundary

CuTileForge `v5.0.0` targets **single-GPU production inference** on supported CUDA hardware (validated on NVIDIA GeForce RTX 5090 `sm_120`, CUDA 13.2).

- **Phase 27 multi-GPU features remain deferred (`BLOCKED: hardware`)**: no tensor parallelism (TP), pipeline parallelism (PP), expert parallelism (EP), NCCL collectives, distributed KV cache, or cross-GPU scheduling are supported or validated.
- **Horizontal scaling across multiple GPUs or hosts** must use independent, stateless single-GPU `cutile-forge serve` processes (one GPU per replica) behind a standard Layer-7 load balancer (ENVOY, NGINX, or Kubernetes Ingress). Replicas do **not** share radix KV state or coordinate GPU kernels.
- **Container runtime validation status (`UNVALIDATED`):** [Dockerfile](../Dockerfile) and [docker-compose.yml](../docker-compose.yml) define the single-GPU container image and compose deployment, **but live container GPU execution remains `UNVALIDATED`** (`BLOCKED` on the validation host due to `/var/run/docker.sock` permission denial and absent rootless/NVIDIA container runtime). Neither wheel smoke testing nor CI image publication establishes live container runtime support. Use the **`5.0.0` Python wheel** on validated CUDA hosts unless you independently validate the container runtime on an authorized GPU Docker host.

## Offline Verification & Launch (Wheel Deployment)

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
  --log-json
```

## Model Administration Security (`/v1/admin/models/{load,unload,swap}`)

- **Disabled by default:** When `--admin-api-key` (`admin_api_key=None` in `create_app`) is omitted, **all** requests to `/v1/admin/models/load`, `/v1/admin/models/unload`, and `/v1/admin/models/swap` fail closed with **HTTP `403`** (`code="admin_disabled"`) — even if `api_key` or `tenant_api_keys` are configured for inference clients.
- **Safe operator enablement:** Pass a distinct, high-entropy `--admin-api-key <SECRET>` reserved strictly for trusted control-plane operators (never shared with inference clients or tenant tokens). Empty/whitespace keys raise `ValueError`. When enabled:
  - Missing `Authorization: Bearer ...` → **HTTP `401`** (`missing_admin_key`)
  - Regular inference `api_key`, `tenant_api_keys`, forged headers (`X-Admin` / `X-Admin-Key`), or wrong tokens → **HTTP `403`** (`invalid_admin_key`), leaving resident model state untouched.
  - Matching operator bearer token (`hmac.compare_digest`) → authorized (`200`), logged as non-secret `admin_model_action` telemetry.

## Health, Readiness, Metrics & Privacy

- `GET /health`: liveness check (`200 ok`, `"version": "5.0.0"`).
- `GET /ready`: readiness probe (`200` while >= 1 model is `READY`; `503` otherwise).
- `GET /metrics` and `GET /metrics/prometheus`: active/free KV slots, KV blocks used/total, radix prefix hits/misses/rejections, queue wait / TTFT / ITL / E2E percentiles, current & peak CUDA VRAM, host RSS, and per-model state.
- **Prefix cache isolation:** Cross-request HTTP prefix reuse is disabled unless `tenant_api_keys` is configured server-side; forged `X-Tenant-ID` / `X-User-ID` headers are ignored.
- **Privacy:** `--log-json` emits allowlisted metadata only (`request_id`, `model`, `revision`, `tenant_id`, `status_code`, token counts, latencies) — prompts, completions, and bearer tokens are never logged.
