"""OpenAI-compatible `/v1/chat/completions` FastAPI server with SSE streaming & multi-model routing."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hmac
import inspect
import json
import logging
import resource
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from cutile_forge import __version__
from cutile_forge.models.contracts import UnsupportedArchitectureFeatureError
from cutile_forge.runtime.native_kv_cache import KVCapacityError
from cutile_forge.server.observability import (
    LatencyTracker,
    StructuredAuditLogger,
    format_prometheus_metrics,
)
from cutile_forge.server.scheduler import (
    ContinuousBatchScheduler,
    QueueOverloadError,
    SchedulerDrainingError,
)

if TYPE_CHECKING:
    from cutile_forge.server.model_manager import ManagedModelEntry, ModelLifecycleManager

logger = logging.getLogger(__name__)


class _OpenAIHTTPException(Exception):
    """OpenAI-formatted HTTP error also carrying `detail` for FastAPI compatibility."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        err_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.message = message
        self.err_type = err_type
        self.code = code
        self.param = param


@dataclass
class _PendingRequest:
    prompt_ids: Any
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    future: asyncio.Future[list[int]]
    tenant_id: str = ""
    use_prefix_cache: bool = False
    enqueued_at: float = field(default_factory=time.perf_counter)


def _supports_prefix_cache_kwargs(fn: Any) -> bool:
    """Return True if `fn` accepts both `tenant_id` and `use_prefix_cache` kwargs."""
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "tenant_id" in params and "use_prefix_cache" in params


class DynamicBatcher:
    """Async micro-batching scheduler coalescing concurrent requests onto GPU."""

    def __init__(
        self,
        engine: Any,
        max_batch_size: int = 16,
        batch_wait_ms: float = 8.0,
        telemetry: dict[str, Any] | None = None,
        gpu_executor: concurrent.futures.Executor | None = None,
    ) -> None:
        self.engine = engine
        self.max_batch_size = max(1, max_batch_size)
        self.batch_wait_s = max(0.001, batch_wait_ms / 1000.0)
        self._pending: list[_PendingRequest] = []
        self._flush_task: asyncio.Task[None] | None = None
        self._gpu_lock = asyncio.Lock()
        self._telemetry = telemetry
        self._gpu_executor = gpu_executor
        self._gen_batch_has_pc = _supports_prefix_cache_kwargs(
            getattr(engine, "generate_batch", None)
        )
        self._gen_ids_has_pc = _supports_prefix_cache_kwargs(getattr(engine, "generate_ids", None))

    async def submit(
        self,
        prompt_ids: Any,
        max_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        tenant_id: str = "",
        use_prefix_cache: bool = False,
    ) -> list[int]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[int]] = loop.create_future()
        self._pending.append(
            _PendingRequest(
                prompt_ids,
                max_tokens,
                temperature,
                top_k,
                top_p,
                fut,
                tenant_id=tenant_id,
                use_prefix_cache=bool(use_prefix_cache and tenant_id),
                enqueued_at=time.perf_counter(),
            )
        )
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._flush_after_window())
        return await fut

    async def _flush_after_window(self) -> None:
        await asyncio.sleep(self.batch_wait_s)
        while self._pending:
            batch = self._pending[: self.max_batch_size]
            del self._pending[: self.max_batch_size]
            t_start = time.perf_counter()
            if self._telemetry is not None:
                self._telemetry["batches_executed"] += 1
                self._telemetry["batch_size_sum"] += len(batch)
                self._telemetry["batch_size_max"] = max(
                    int(self._telemetry["batch_size_max"]), len(batch)
                )
                for req in batch:
                    wait_ms = (t_start - req.enqueued_at) * 1000.0
                    self._telemetry["queue_wait_ms_sum"] += wait_ms
                    self._telemetry["queue_wait_ms_max"] = max(
                        float(self._telemetry["queue_wait_ms_max"]), wait_ms
                    )
            async with self._gpu_lock:
                try:
                    loop = asyncio.get_running_loop()
                    if hasattr(self.engine, "generate_batch"):
                        groups: dict[tuple[str, bool], list[_PendingRequest]] = {}
                        for req in batch:
                            key = (
                                (req.tenant_id, req.use_prefix_cache)
                                if req.use_prefix_cache
                                else ("", False)
                            )
                            groups.setdefault(key, []).append(req)

                        def _run_gen_groups(
                            _groups: dict[tuple[str, bool], list[_PendingRequest]] = groups,
                        ) -> list[tuple[list[_PendingRequest], list[list[int]]]]:
                            paired: list[tuple[list[_PendingRequest], list[list[int]]]] = []
                            for (tid, use_pc), grp in _groups.items():
                                g_prompts = [r.prompt_ids for r in grp]
                                g_max = max(r.max_tokens for r in grp)
                                g0 = grp[0]
                                kwargs: dict[str, Any] = {
                                    "max_new_tokens": g_max,
                                    "temperature": g0.temperature,
                                    "top_k": g0.top_k,
                                    "top_p": g0.top_p,
                                }
                                if self._gen_batch_has_pc:
                                    kwargs["tenant_id"] = tid
                                    kwargs["use_prefix_cache"] = use_pc
                                g_outs = self.engine.generate_batch(g_prompts, **kwargs)
                                paired.append((grp, g_outs))
                            return paired

                        grouped_outs = await loop.run_in_executor(
                            self._gpu_executor, _run_gen_groups
                        )
                        for grp, g_outs in grouped_outs:
                            for r, out in zip(grp, g_outs, strict=True):
                                if not r.future.done():
                                    r.future.set_result(out[: r.max_tokens])
                    else:

                        def _run_seq_batch(_batch: list[Any] = batch) -> list[list[int]]:
                            res_list: list[list[int]] = []
                            for r in _batch:
                                kwargs: dict[str, Any] = {
                                    "max_new_tokens": r.max_tokens,
                                    "temperature": r.temperature,
                                    "top_k": r.top_k,
                                    "top_p": r.top_p,
                                }
                                if self._gen_ids_has_pc:
                                    kwargs["tenant_id"] = r.tenant_id
                                    kwargs["use_prefix_cache"] = r.use_prefix_cache
                                res_list.append(self.engine.generate_ids(r.prompt_ids, **kwargs))
                            return res_list

                        outs = await loop.run_in_executor(self._gpu_executor, _run_seq_batch)
                        for r, out in zip(batch, outs, strict=True):
                            if not r.future.done():
                                r.future.set_result(out[: r.max_tokens])
                except Exception as exc:
                    for r in batch:
                        if not r.future.done():
                            r.future.set_exception(exc)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "mistral-7b-4bit"
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=1)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    user: str | None = None
    n: int = Field(default=1, ge=1)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)


class _AdminModelLoadBody(BaseModel):
    model_id: str
    model_path: str
    revision: str = "main"
    runtime_kind: str = "auto"
    max_seq_len: int = 1024
    max_batch_size: int = 16
    use_cuda_graph: bool = True
    kv_dtype: str = "fp16"
    enable_prefix_cache: bool = True
    allow_remote_code: bool = False
    estimated_vram_mb: float | None = None
    enable_chunked_prefill: bool = False
    prefill_chunk_size: int = 256
    max_num_batched_tokens: int = 512


class _AdminModelUnloadBody(BaseModel):
    model_id: str
    timeout_s: float = 30.0


class _AdminModelSwapBody(BaseModel):
    old_model_id: str
    new_model: _AdminModelLoadBody
    timeout_s: float = 30.0


def _format_prompt(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"


def _host_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _vram_metrics_mb() -> tuple[float, float]:
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0),
        float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0),
    )


def _current_vram_allocated_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)


def _model_alias_set(model_id: str) -> set[str]:
    return {model_id, model_id.replace("_", "-"), model_id.replace("-", "_")}


def _normalize_stops(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and s]


def _single_token_stops(
    tokenizer: Any | None, stop_strs: list[str], eos_id: int | None
) -> set[int]:
    ids: set[int] = set()
    if eos_id is not None:
        ids.add(int(eos_id))
    if tokenizer is not None and stop_strs:
        for s in stop_strs:
            try:
                toks = tokenizer.encode(s, add_special_tokens=False)
                if len(toks) == 1:
                    ids.add(int(toks[0]))
            except Exception:
                pass
    return ids


def create_app(
    engine: Any | None = None,
    tokenizer: Any | None = None,
    model_id: str = "mistral-7b-4bit",
    max_batch_size: int = 64,
    batch_wait_ms: float = 2.0,
    api_key: str | None = None,
    tenant_api_keys: dict[str, str] | None = None,
    enable_prefix_cache: bool | None = None,
    max_concurrent_requests: int = 64,
    max_prompt_tokens: int = 2048,
    block_pool: Any | None = None,
    scheduler: ContinuousBatchScheduler | None = None,
    *,
    model_manager: ModelLifecycleManager | None = None,
    request_timeout_s: float = 60.0,
    max_queue_depth: int | None = None,
    max_queued_tokens: int | None = None,
    structured_logging: bool = False,
    admin_api_key: str | None = None,
    eos_token_id: int | None = None,
    enable_chunked_prefill: bool = False,
    prefill_chunk_size: int = 256,
    max_num_batched_tokens: int = 512,
) -> FastAPI:
    """Create FastAPI app exposing `/health`, `/ready`, `/metrics`, `/v1/models`, and `/v1/chat/completions`."""
    if engine is None and model_manager is None:
        raise ValueError("Either engine or model_manager must be provided to create_app")
    if admin_api_key is not None and not str(admin_api_key).strip():
        raise ValueError("admin_api_key must be non-empty when provided")

    normalized_tenant_keys: dict[str, str] = {}
    if tenant_api_keys:
        for tok_key, tid in tenant_api_keys.items():
            if not str(tok_key) or not str(tid):
                raise ValueError("tenant_api_keys must map non-empty keys to non-empty tenant IDs")
            normalized_tenant_keys[str(tok_key)] = str(tid)

    # Cross-request HTTP prefix reuse requires a server-side per-tenant identity (`tenant_api_keys`).
    # Unauthenticated or single shared-key HTTP endpoints disable prefix reuse by default.
    allow_http_prefix_cache = (
        bool(normalized_tenant_keys)
        if enable_prefix_cache is None
        else (bool(enable_prefix_cache) and bool(normalized_tenant_keys))
    )

    latency_tracker = LatencyTracker()
    if model_manager is not None:
        latency_tracker = model_manager.shared_latency_tracker
    audit_logger = StructuredAuditLogger(enabled=structured_logging)

    telemetry: dict[str, Any] = {
        "requests_total": 0,
        "requests_inflight": 0,
        "requests_succeeded": 0,
        "errors_total": 0,
        "errors_by_status": {},
        "client_disconnects_total": 0,
        "tokens_generated_total": 0,
        "batches_executed": 0,
        "batch_size_sum": 0,
        "batch_size_max": 0,
        "queue_wait_ms_sum": 0.0,
        "queue_wait_ms_max": 0.0,
        "active_kv_slots": 0,
        "free_kv_slots": int(max_batch_size),
        "prefix_cache_hits": 0,
        "prefix_cache_misses": 0,
        "prefix_cache_rejected": 0,
        "prefix_cache_saved_tokens": 0,
        "prefix_blocks_shared": 0,
        "prefix_cached_blocks": 0,
        "kv_copy_count": 0,
        "kv_cow_events": 0,
        "kv_cow_block_copies": 0,
        "kv_evictions_total": 0,
        "kv_evictions_by_reason": {},
        "prefix_bytes_saved": 0,
        "prefix_index_overhead_bytes": 0,
        "prefix_index_bytes_per_cached_block": 0.0,
        "prefix_cpython_index_overhead_bytes": 0,
        "prefix_cpython_index_bytes_per_cached_block": 0.0,
        "shared_page_mutation_bytes": 0,
        "double_cache_advance_count": 0,
        "prefix_reuse_enabled": allow_http_prefix_cache,
        "chunked_prefill_enabled": bool(enable_chunked_prefill),
        "prefill_chunk_size": int(prefill_chunk_size),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "prefill_chunks_executed": 0,
        "prefill_tokens_chunked": 0,
        "decode_first_interleaves": 0,
        "peak_vram_allocated_mb": 0.0,
        "peak_vram_reserved_mb": 0.0,
        "current_vram_allocated_mb": 0.0,
        "host_rss_mb": 0.0,
    }

    native_rt = getattr(engine, "runtime", None) if engine is not None else None
    gpu_executor: concurrent.futures.ThreadPoolExecutor | None = None
    batcher: DynamicBatcher | None = None
    batch_lock: asyncio.Lock | None = None
    stream_has_pc = _supports_prefix_cache_kwargs(
        getattr(engine, "stream_ids", None) if engine is not None else None
    )
    resolved_single_eos = (
        eos_token_id
        if eos_token_id is not None
        else (getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None)
    )
    single_radix_cache = getattr(engine, "radix_cache", None) if engine is not None else None

    if model_manager is not None:
        gpu_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cutile-mgr-gpu"
        )
    elif scheduler is not None:
        if scheduler._telemetry is None:
            scheduler._telemetry = telemetry
        if scheduler.latency_tracker is None:
            scheduler.latency_tracker = latency_tracker
    elif native_rt is not None and hasattr(native_rt, "prefill_into_slots"):
        block_pc = None
        if block_pool is not None and allow_http_prefix_cache:
            from cutile_forge.engine.radix_cache import BlockRadixPrefixCache

            block_pc = BlockRadixPrefixCache(block_pool)
        scheduler = ContinuousBatchScheduler(
            native_rt,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            telemetry=telemetry,
            block_pool=block_pool,
            prefix_cache=block_pc,
            radix_cache=single_radix_cache if allow_http_prefix_cache else None,
            max_queue_depth=max_queue_depth,
            max_queued_tokens=max_queued_tokens,
            eos_token_id=resolved_single_eos,
            latency_tracker=latency_tracker,
            enable_chunked_prefill=enable_chunked_prefill,
            prefill_chunk_size=prefill_chunk_size,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    else:
        assert engine is not None
        gpu_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cutile-gpu"
        )
        batcher = DynamicBatcher(
            engine,
            max_batch_size=max_batch_size,
            batch_wait_ms=batch_wait_ms,
            telemetry=telemetry,
            gpu_executor=gpu_executor,
        )
        batch_lock = batcher._gpu_lock

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.close()
            if gpu_executor is not None:
                gpu_executor.shutdown(wait=False)

    app = FastAPI(title="CuTileForge OpenAI Server", version=__version__, lifespan=_lifespan)
    app.state.telemetry = telemetry
    app.state.scheduler = scheduler
    app.state.model_manager = model_manager
    app.state.latency_tracker = latency_tracker
    app.state.audit_logger = audit_logger

    @app.exception_handler(_OpenAIHTTPException)
    async def _openai_exception_handler(
        _request: Request, exc: _OpenAIHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": exc.message,
                    "type": exc.err_type,
                    "param": exc.param,
                    "code": exc.code,
                },
                "detail": exc.message,
            },
        )

    def _record_error(status: int) -> None:
        telemetry["errors_total"] += 1
        key = str(status)
        errs = telemetry["errors_by_status"]
        errs[key] = int(errs.get(key, 0)) + 1

    def _extract_bearer(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return ""
        return auth[len("Bearer ") :]

    def _authorize(request: Request) -> tuple[str, bool]:
        """Resolve trusted server-side `(tenant_id, allow_prefix_reuse)` ignoring client headers."""
        if normalized_tenant_keys:
            token = _extract_bearer(request)
            matched_tenant = ""
            matched = False
            for candidate_key, candidate_tenant in normalized_tenant_keys.items():
                if hmac.compare_digest(token, candidate_key):
                    matched_tenant = candidate_tenant
                    matched = True
            if not matched:
                _record_error(401)
                raise _OpenAIHTTPException(
                    401,
                    "Unauthorized",
                    err_type="authentication_error",
                    code="invalid_api_key",
                )
            return matched_tenant, allow_http_prefix_cache
        if api_key is not None:
            token = _extract_bearer(request)
            if not hmac.compare_digest(token, api_key):
                _record_error(401)
                raise _OpenAIHTTPException(
                    401,
                    "Unauthorized",
                    err_type="authentication_error",
                    code="invalid_api_key",
                )
            return "", False
        return "", False

    def _authorize_admin(request: Request) -> None:
        """Fail closed unless an explicit server-configured `admin_api_key` is presented."""
        if admin_api_key is None:
            _record_error(403)
            audit_logger.emit("admin_model_action", status_code=403, error_type="admin_disabled")
            raise _OpenAIHTTPException(
                403,
                "Model administration endpoints are disabled by default; configure admin_api_key (--admin-api-key) to enable operator lifecycle actions.",
                err_type="permission_error",
                code="admin_disabled",
            )
        token = _extract_bearer(request)
        if not token:
            _record_error(401)
            audit_logger.emit("admin_model_action", status_code=401, error_type="missing_admin_key")
            raise _OpenAIHTTPException(
                401,
                "Missing admin bearer credentials",
                err_type="authentication_error",
                code="missing_admin_key",
            )
        if not hmac.compare_digest(token, admin_api_key):
            _record_error(403)
            audit_logger.emit("admin_model_action", status_code=403, error_type="invalid_admin_key")
            raise _OpenAIHTTPException(
                403,
                "Forbidden: valid admin_api_key required",
                err_type="permission_error",
                code="invalid_admin_key",
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        target = getattr(engine, "target", "sm_120") if engine is not None else "sm_120"
        if model_manager is not None:
            target = model_manager.target
        gfc = getattr(engine, "graph_fallback_count", 0) if engine is not None else 0
        if model_manager is not None:
            gfc = sum(
                getattr(
                    getattr(model_manager.get_entry(m["id"]), "runtime", None),
                    "graph_fallback_count",
                    0,
                )
                for m in model_manager.list_models()
            )
        return {
            "status": "ok",
            "version": __version__,
            "target": target,
            "graph_fallback_count": gfc,
        }

    @app.get("/ready")
    async def ready() -> Response:
        if model_manager is not None:
            ok = model_manager.is_ready()
            payload = {
                "status": "ready" if ok else "not_ready",
                "models": [m["id"] for m in model_manager.list_models() if m["state"] == "ready"],
            }
            return JSONResponse(status_code=200 if ok else 503, content=payload)
        return JSONResponse(status_code=200, content={"status": "ready", "models": [model_id]})

    def _pool_block_counts(pool: Any) -> tuple[int, int]:
        total = int(getattr(pool, "total_blocks", getattr(pool, "num_blocks", 0)))
        if hasattr(pool, "available_blocks_count") and hasattr(pool, "total_blocks"):
            used = max(0, total - int(pool.available_blocks_count()))
        else:
            used = int(getattr(pool, "used_blocks", 0))
        return used, total

    def _collect_metrics_dict() -> dict[str, Any]:
        kv_copies = 0
        blocks_shared = 0
        cached_blocks = 0
        cow_events = 0
        cow_block_copies = 0
        evictions_total = 0
        evictions_by_reason: dict[str, int] = {}
        bytes_saved = 0
        idx_bytes = 0
        cpython_idx_bytes = 0
        mut_bytes = 0
        double_adv = 0
        prefill_chunks = 0
        prefill_toks_chunked = 0
        dec_interleaves = 0
        chunked_enabled = bool(enable_chunked_prefill)
        eff_chunk_size = int(prefill_chunk_size)
        eff_max_batched = int(max_num_batched_tokens)

        def _accum_pool(pool_obj: Any, saved_toks: int) -> tuple[int, int]:
            nonlocal kv_copies, blocks_shared, cow_events, cow_block_copies, evictions_total, bytes_saved, mut_bytes
            u_b, t_b = _pool_block_counts(pool_obj)
            kv_copies += int(getattr(pool_obj, "kv_copy_count", 0))
            blocks_shared += int(getattr(pool_obj, "blocks_shared", 0))
            cow_events += int(getattr(pool_obj, "cow_events", 0))
            cow_block_copies += int(getattr(pool_obj, "cow_block_copies", 0))
            evictions_total += int(getattr(pool_obj, "evictions", 0))
            mut_bytes += int(getattr(pool_obj, "shared_page_mutation_bytes", 0))
            by_r = getattr(pool_obj, "evictions_by_reason", None)
            if isinstance(by_r, dict):
                for rk, rv in by_r.items():
                    evictions_by_reason[str(rk)] = evictions_by_reason.get(str(rk), 0) + int(rv)
            blk_sz = int(getattr(pool_obj, "block_size", 16))
            bpb = int(getattr(pool_obj, "bytes_per_block_all_layers", 0))
            if saved_toks > 0 and blk_sz > 0 and bpb > 0:
                bytes_saved += (saved_toks // blk_sz) * bpb
            return u_b, t_b

        def _accum_pc(pc_obj: Any) -> None:
            nonlocal cached_blocks, idx_bytes, cpython_idx_bytes, kv_copies
            if hasattr(pc_obj, "active_cached_blocks"):
                cached_blocks += int(pc_obj.active_cached_blocks)
            if hasattr(pc_obj, "index_overhead_bytes"):
                idx_bytes += int(pc_obj.index_overhead_bytes())
            if hasattr(pc_obj, "cpython_index_overhead_bytes"):
                cpython_idx_bytes += int(pc_obj.cpython_index_overhead_bytes())
            if hasattr(pc_obj, "kv_copy_count"):
                kv_copies += int(pc_obj.kv_copy_count)

        if model_manager is not None:
            active_slots = 0
            free_slots = 0
            pc_hits = 0
            pc_lookups = 0
            pc_rejected = 0
            pc_saved = 0
            kv_used = 0
            kv_total = 0
            for minfo in model_manager.list_models():
                entry = model_manager.get_entry(minfo["id"])
                if entry is None:
                    continue
                entry_saved = 0
                if entry.scheduler is not None:
                    active_slots += entry.scheduler.active_count
                    free_slots += entry.scheduler.free_count
                    entry_saved = int(getattr(entry.scheduler, "prefix_saved_tokens", 0))
                    pc_saved += entry_saved
                    double_adv += int(getattr(entry.scheduler, "double_cache_advance_count", 0))
                    prefill_chunks += int(getattr(entry.scheduler, "prefill_chunks_executed", 0))
                    prefill_toks_chunked += int(
                        getattr(entry.scheduler, "prefill_tokens_chunked", 0)
                    )
                    dec_interleaves += int(getattr(entry.scheduler, "decode_first_interleaves", 0))
                    chunked_enabled = bool(
                        getattr(entry.scheduler, "enable_chunked_prefill", chunked_enabled)
                    )
                    eff_chunk_size = int(
                        getattr(entry.scheduler, "prefill_chunk_size", eff_chunk_size)
                    )
                    eff_max_batched = int(
                        getattr(entry.scheduler, "max_num_batched_tokens", eff_max_batched)
                    )
                    pool = getattr(entry.scheduler, "block_pool", None)
                    if pool is not None:
                        u_b, t_b = _accum_pool(pool, entry_saved)
                        kv_used += u_b
                        kv_total += t_b
                    bpc = getattr(entry.scheduler, "prefix_cache", None)
                    if bpc is not None and bpc is not entry.radix_cache:
                        _accum_pc(bpc)
                if entry.radix_cache is not None:
                    pc_hits += int(entry.radix_cache.hits)
                    pc_lookups += int(entry.radix_cache.lookups)
                    pc_rejected += int(entry.radix_cache.rejected_lookups)
                    _accum_pc(entry.radix_cache)
            telemetry["active_kv_slots"] = active_slots
            telemetry["free_kv_slots"] = free_slots
            telemetry["prefix_cache_hits"] = pc_hits
            telemetry["prefix_cache_misses"] = max(0, pc_lookups - pc_hits)
            telemetry["prefix_cache_rejected"] = pc_rejected
            telemetry["prefix_cache_saved_tokens"] = pc_saved
            telemetry["kv_blocks_used"] = kv_used
            telemetry["kv_blocks_total"] = kv_total
            telemetry["models"] = model_manager.metrics_snapshot()["models"]
        elif scheduler is not None:
            telemetry["active_kv_slots"] = scheduler.active_count
            telemetry["free_kv_slots"] = scheduler.free_count
            saved_s = int(getattr(scheduler, "prefix_saved_tokens", 0))
            telemetry["prefix_cache_saved_tokens"] = saved_s
            double_adv += int(getattr(scheduler, "double_cache_advance_count", 0))
            prefill_chunks += int(getattr(scheduler, "prefill_chunks_executed", 0))
            prefill_toks_chunked += int(getattr(scheduler, "prefill_tokens_chunked", 0))
            dec_interleaves += int(getattr(scheduler, "decode_first_interleaves", 0))
            chunked_enabled = bool(getattr(scheduler, "enable_chunked_prefill", chunked_enabled))
            eff_chunk_size = int(getattr(scheduler, "prefill_chunk_size", eff_chunk_size))
            eff_max_batched = int(getattr(scheduler, "max_num_batched_tokens", eff_max_batched))
            pc = getattr(scheduler, "prefix_cache", None)
            if pc is not None:
                telemetry["prefix_cache_block_hits"] = int(getattr(pc, "block_hits", 0))
                telemetry["prefix_cache_hits"] = int(getattr(pc, "hits", 0))
                lookups_p = int(getattr(pc, "lookups", 0))
                telemetry["prefix_cache_misses"] = max(0, lookups_p - int(getattr(pc, "hits", 0)))
                telemetry["prefix_cache_rejected"] = int(getattr(pc, "rejected_lookups", 0))
                _accum_pc(pc)
            pool = getattr(scheduler, "block_pool", None)
            if pool is not None:
                u_b, t_b = _accum_pool(pool, saved_s)
                telemetry["kv_blocks_used"] = u_b
                telemetry["kv_blocks_total"] = t_b
            rc_sched = getattr(scheduler, "radix_cache", None)
            if rc_sched is not None:
                telemetry["prefix_cache_hits"] = int(getattr(rc_sched, "hits", 0))
                lookups = int(getattr(rc_sched, "lookups", 0))
                telemetry["prefix_cache_misses"] = max(
                    0, lookups - int(getattr(rc_sched, "hits", 0))
                )
                telemetry["prefix_cache_rejected"] = int(getattr(rc_sched, "rejected_lookups", 0))
                _accum_pc(rc_sched)
        if model_manager is None and single_radix_cache is not None:
            telemetry["prefix_cache_hits"] = int(getattr(single_radix_cache, "hits", 0))
            lookups = int(getattr(single_radix_cache, "lookups", 0))
            telemetry["prefix_cache_misses"] = max(
                0, lookups - int(getattr(single_radix_cache, "hits", 0))
            )
            telemetry["prefix_cache_rejected"] = int(
                getattr(single_radix_cache, "rejected_lookups", 0)
            )
            _accum_pc(single_radix_cache)

        telemetry["kv_copy_count"] = kv_copies
        telemetry["prefix_blocks_shared"] = blocks_shared
        telemetry["prefix_cached_blocks"] = cached_blocks
        telemetry["kv_cow_events"] = cow_events
        telemetry["kv_cow_block_copies"] = cow_block_copies
        telemetry["kv_evictions_total"] = evictions_total
        telemetry["kv_evictions_by_reason"] = evictions_by_reason
        telemetry["prefix_bytes_saved"] = bytes_saved
        telemetry["prefix_index_overhead_bytes"] = idx_bytes
        telemetry["prefix_index_bytes_per_cached_block"] = (
            round(float(idx_bytes) / float(cached_blocks), 2) if cached_blocks > 0 else 0.0
        )
        telemetry["prefix_cpython_index_overhead_bytes"] = cpython_idx_bytes
        telemetry["prefix_cpython_index_bytes_per_cached_block"] = (
            round(float(cpython_idx_bytes) / float(cached_blocks), 2) if cached_blocks > 0 else 0.0
        )
        telemetry["shared_page_mutation_bytes"] = mut_bytes
        telemetry["double_cache_advance_count"] = double_adv
        telemetry["chunked_prefill_enabled"] = chunked_enabled
        telemetry["prefill_chunk_size"] = eff_chunk_size
        telemetry["max_num_batched_tokens"] = eff_max_batched
        telemetry["prefill_chunks_executed"] = prefill_chunks
        telemetry["prefill_tokens_chunked"] = prefill_toks_chunked
        telemetry["decode_first_interleaves"] = dec_interleaves
        v_alloc, v_resv = _vram_metrics_mb()
        telemetry["peak_vram_allocated_mb"] = round(v_alloc, 2)
        telemetry["peak_vram_reserved_mb"] = round(v_resv, 2)
        telemetry["current_vram_allocated_mb"] = round(_current_vram_allocated_mb(), 2)
        telemetry["host_rss_mb"] = round(_host_rss_mb(), 2)
        telemetry["latency"] = latency_tracker.summary()
        return dict(telemetry)

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return _collect_metrics_dict()

    @app.get("/metrics/prometheus")
    async def prometheus_metrics() -> PlainTextResponse:
        text = format_prometheus_metrics(_collect_metrics_dict())
        return PlainTextResponse(
            content=text, media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        _authorize(request)
        if model_manager is not None:
            return {"object": "list", "data": model_manager.list_models()}
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "cutile-forge",
                }
            ],
        }

    @app.get("/v1/models/{target_model_id:path}")
    async def get_model(target_model_id: str, request: Request) -> dict[str, Any]:
        _authorize(request)
        if model_manager is not None:
            for item in model_manager.list_models():
                if target_model_id in _model_alias_set(item["id"]):
                    return item
            entry = model_manager.get_entry(target_model_id)
            if entry is not None:
                return {
                    "id": entry.manifest.model_id,
                    "object": "model",
                    "owned_by": "cutile-forge",
                    "state": entry.state.value,
                    "revision": entry.resolved_revision,
                }
            raise _OpenAIHTTPException(
                404,
                f"The model '{target_model_id}' does not exist",
                err_type="invalid_request_error",
                code="model_not_found",
            )
        if target_model_id in _model_alias_set(model_id):
            return {
                "id": model_id,
                "object": "model",
                "created": 1700000000,
                "owned_by": "cutile-forge",
            }
        raise _OpenAIHTTPException(
            404,
            f"The model '{target_model_id}' does not exist",
            err_type="invalid_request_error",
            code="model_not_found",
        )

    @app.post("/v1/admin/models/load")
    async def admin_load_model(body: _AdminModelLoadBody, request: Request) -> dict[str, Any]:
        _authorize_admin(request)
        if model_manager is None:
            raise _OpenAIHTTPException(
                400,
                "Lifecycle management requires ModelLifecycleManager",
                err_type="invalid_request_error",
                code="lifecycle_unavailable",
            )
        from cutile_forge.server.model_manager import ModelManifest

        manifest = ModelManifest(
            model_id=body.model_id,
            model_path=body.model_path,
            revision=body.revision,
            runtime_kind=body.runtime_kind,
            max_seq_len=body.max_seq_len,
            max_batch_size=body.max_batch_size,
            use_cuda_graph=body.use_cuda_graph,
            kv_dtype=body.kv_dtype,
            enable_prefix_cache=body.enable_prefix_cache,
            allow_remote_code=body.allow_remote_code,
            estimated_vram_mb=body.estimated_vram_mb,
            enable_chunked_prefill=body.enable_chunked_prefill,
            prefill_chunk_size=body.prefill_chunk_size,
            max_num_batched_tokens=body.max_num_batched_tokens,
        )
        try:
            entry = await asyncio.to_thread(model_manager.load_model, manifest)
            audit_logger.emit(
                "admin_model_action",
                model=entry.manifest.model_id,
                revision=entry.resolved_revision,
                status_code=200,
            )
            return {
                "status": "loaded",
                "model_id": entry.manifest.model_id,
                "state": entry.state.value,
                "revision": entry.resolved_revision,
                "loaded_vram_mb": round(entry.loaded_vram_mb, 2),
            }
        except KVCapacityError as exc:
            raise _OpenAIHTTPException(
                503, str(exc), err_type="server_error", code="insufficient_vram"
            ) from exc
        except (
            UnsupportedArchitectureFeatureError,
            FileNotFoundError,
            ValueError,
        ) as exc:
            raise _OpenAIHTTPException(
                400, str(exc), err_type="invalid_request_error", code="invalid_model"
            ) from exc

    @app.post("/v1/admin/models/unload")
    async def admin_unload_model(body: _AdminModelUnloadBody, request: Request) -> dict[str, Any]:
        _authorize_admin(request)
        if model_manager is None:
            raise _OpenAIHTTPException(
                400,
                "Lifecycle management requires ModelLifecycleManager",
                err_type="invalid_request_error",
                code="lifecycle_unavailable",
            )
        try:
            unload_res = await asyncio.to_thread(
                model_manager.drain_and_unload, body.model_id, body.timeout_s
            )
            audit_logger.emit("admin_model_action", model=body.model_id, status_code=200)
            return unload_res
        except KeyError as exc:
            raise _OpenAIHTTPException(
                404, str(exc), err_type="invalid_request_error", code="model_not_found"
            ) from exc

    @app.post("/v1/admin/models/swap")
    async def admin_swap_model(body: _AdminModelSwapBody, request: Request) -> dict[str, Any]:
        _authorize_admin(request)
        if model_manager is None:
            raise _OpenAIHTTPException(
                400,
                "Lifecycle management requires ModelLifecycleManager",
                err_type="invalid_request_error",
                code="lifecycle_unavailable",
            )
        from cutile_forge.server.model_manager import ModelManifest

        nm = body.new_model
        new_manifest = ModelManifest(
            model_id=nm.model_id,
            model_path=nm.model_path,
            revision=nm.revision,
            runtime_kind=nm.runtime_kind,
            max_seq_len=nm.max_seq_len,
            max_batch_size=nm.max_batch_size,
            use_cuda_graph=nm.use_cuda_graph,
            kv_dtype=nm.kv_dtype,
            enable_prefix_cache=nm.enable_prefix_cache,
            allow_remote_code=nm.allow_remote_code,
            estimated_vram_mb=nm.estimated_vram_mb,
            enable_chunked_prefill=nm.enable_chunked_prefill,
            prefill_chunk_size=nm.prefill_chunk_size,
            max_num_batched_tokens=nm.max_num_batched_tokens,
        )
        try:
            swap_res = await asyncio.to_thread(
                model_manager.swap_model, body.old_model_id, new_manifest, body.timeout_s
            )
            audit_logger.emit("admin_model_action", model=new_manifest.model_id, status_code=200)
            return swap_res
        except KeyError as exc:
            raise _OpenAIHTTPException(
                404, str(exc), err_type="invalid_request_error", code="model_not_found"
            ) from exc
        except KVCapacityError as exc:
            raise _OpenAIHTTPException(
                503, str(exc), err_type="server_error", code="insufficient_vram"
            ) from exc
        except (
            UnsupportedArchitectureFeatureError,
            FileNotFoundError,
            ValueError,
        ) as exc:
            raise _OpenAIHTTPException(
                400, str(exc), err_type="invalid_request_error", code="invalid_model"
            ) from exc

    def _encode_prompt_list(prompt_text: str, tok: Any | None, eng: Any) -> list[int]:
        if tok is not None:
            return [int(x) for x in tok.encode(prompt_text, add_special_tokens=True)]
        vocab_sz = int(getattr(getattr(eng, "config", None), "vocab_size", 32000))
        return [
            max(1, ord(c) % max(2, vocab_sz)) for c in prompt_text[: max_prompt_tokens + 64]
        ] or [1]

    def _encode_prompt_tensor(prompt_text: str, tok: Any | None, eng: Any) -> Any:
        import torch

        if tok is not None:
            return tok.encode(prompt_text, return_tensors="pt")
        return torch.tensor([_encode_prompt_list(prompt_text, tok, eng)], dtype=torch.long)

    def _decode_tokens(token_ids: list[int], tok: Any | None) -> str:
        if tok is not None:
            return str(tok.decode(token_ids, skip_special_tokens=True))
        return " ".join(str(t) for t in token_ids)

    def _finalize_completion(
        out_ids: list[int],
        *,
        effective_max_tokens: int,
        stop_strs: list[str],
        tok: Any | None,
        eos_id: int | None,
        sched_finish: str | None = None,
    ) -> tuple[str, int, str]:
        trimmed = list(out_ids)
        finish_reason = sched_finish if sched_finish in ("stop", "length") else ""
        if eos_id is not None and eos_id in trimmed:
            trimmed = trimmed[: trimmed.index(eos_id)]
            finish_reason = "stop"
        text = _decode_tokens(trimmed, tok)
        if stop_strs:
            earliest_idx: int | None = None
            for s in stop_strs:
                pos = text.find(s)
                if pos != -1 and (earliest_idx is None or pos < earliest_idx):
                    earliest_idx = pos
            if earliest_idx is not None:
                text = text[:earliest_idx]
                finish_reason = "stop"
        if not finish_reason:
            finish_reason = "length" if len(out_ids) >= effective_max_tokens else "stop"
        return text, len(trimmed), finish_reason

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
        t_req_start = time.perf_counter()
        tenant, allow_prefix_reuse = _authorize(request)
        if req.n > 1:
            _record_error(400)
            raise _OpenAIHTTPException(
                400,
                "Only n=1 is currently supported",
                err_type="invalid_request_error",
                code="unsupported_parameter",
                param="n",
            )
        if not req.messages:
            _record_error(400)
            raise _OpenAIHTTPException(
                400,
                "messages must be non-empty",
                err_type="invalid_request_error",
                code="empty_messages",
                param="messages",
            )

        if telemetry["requests_inflight"] >= max_concurrent_requests:
            _record_error(429)
            raise _OpenAIHTTPException(
                429,
                "Too many concurrent requests",
                err_type="rate_limit_error",
                code="rate_limit_exceeded",
            )

        effective_max_tokens = (
            int(req.max_completion_tokens)
            if req.max_completion_tokens is not None
            else (int(req.max_tokens) if req.max_tokens is not None else 64)
        )
        stop_strs = _normalize_stops(req.stop)
        include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))

        managed_entry: ManagedModelEntry | None = None
        if model_manager is not None:
            try:
                managed_entry = model_manager.begin_request(req.model)
            except KeyError as exc:
                _record_error(404)
                raise _OpenAIHTTPException(
                    404,
                    f"The model '{req.model}' does not exist",
                    err_type="invalid_request_error",
                    code="model_not_found",
                    param="model",
                ) from exc
            except SchedulerDrainingError as exc:
                _record_error(503)
                raise _OpenAIHTTPException(
                    503,
                    str(exc),
                    err_type="server_error",
                    code="model_draining",
                ) from exc
            active_engine = managed_entry.engine
            active_tok = managed_entry.tokenizer
            active_sched = managed_entry.scheduler
            active_eos = managed_entry.eos_token_id
            active_revision = managed_entry.resolved_revision
            active_batch_lock = None
        else:
            if req.model not in _model_alias_set(model_id):
                _record_error(404)
                raise _OpenAIHTTPException(
                    404,
                    f"The model '{req.model}' does not exist",
                    err_type="invalid_request_error",
                    code="model_not_found",
                    param="model",
                )
            assert engine is not None
            active_engine = engine
            active_tok = tokenizer
            active_sched = scheduler
            active_eos = resolved_single_eos
            active_revision = "default"
            active_batch_lock = batch_lock

        stop_tok_ids = _single_token_stops(active_tok, stop_strs, active_eos)
        try:
            prompt_text = _format_prompt(req.messages)
            if active_sched is not None:
                p_tok_list = _encode_prompt_list(prompt_text, active_tok, active_engine)
                prompt_ids: Any = None
                prompt_len = len(p_tok_list)
            else:
                prompt_ids = _encode_prompt_tensor(prompt_text, active_tok, active_engine)
                prompt_len = (
                    int(prompt_ids.shape[1]) if hasattr(prompt_ids, "shape") else len(prompt_ids)
                )
                p_tok_list = [int(x) for x in prompt_ids[0].tolist()]

            if prompt_len > max_prompt_tokens:
                _record_error(400)
                raise _OpenAIHTTPException(
                    400,
                    f"Prompt length {prompt_len} exceeds max_prompt_tokens={max_prompt_tokens}",
                    err_type="invalid_request_error",
                    code="context_length_exceeded",
                    param="messages",
                )
            if active_sched is not None:
                rt_max_seq = int(getattr(active_sched.runtime, "max_seq_len", 2048))
                if prompt_len + effective_max_tokens > rt_max_seq:
                    _record_error(400)
                    raise _OpenAIHTTPException(
                        400,
                        (
                            f"prompt_tokens ({prompt_len}) + max_tokens ({effective_max_tokens}) "
                            f"exceeds max_seq_len={rt_max_seq}"
                        ),
                        err_type="invalid_request_error",
                        code="context_length_exceeded",
                    )
        except Exception:
            if managed_entry is not None and model_manager is not None:
                model_manager.end_request(managed_entry)
            raise

        telemetry["requests_total"] += 1
        telemetry["requests_inflight"] += 1
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream and active_sched is not None:
            try:
                slot_req = active_sched.enqueue(
                    p_tok_list,
                    max_tokens=effective_max_tokens,
                    stream=True,
                    tenant_id=tenant,
                    allow_prefix_reuse=allow_prefix_reuse,
                    stop_token_ids=stop_tok_ids or None,
                )
            except QueueOverloadError as ov_exc:
                telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
                if managed_entry is not None and model_manager is not None:
                    model_manager.end_request(managed_entry)
                _record_error(429)
                raise _OpenAIHTTPException(
                    429, str(ov_exc), err_type="rate_limit_error", code="queue_overload"
                ) from ov_exc
            except (KVCapacityError, SchedulerDrainingError) as cap_exc:
                telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
                if managed_entry is not None and model_manager is not None:
                    model_manager.end_request(managed_entry)
                _record_error(503)
                raise _OpenAIHTTPException(
                    503, str(cap_exc), err_type="server_error", code="service_unavailable"
                ) from cap_exc
            except ValueError as val_exc:
                telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
                if managed_entry is not None and model_manager is not None:
                    model_manager.end_request(managed_entry)
                _record_error(400)
                raise _OpenAIHTTPException(
                    400, str(val_exc), err_type="invalid_request_error", code="invalid_request"
                ) from val_exc
            assert slot_req.queue is not None

            async def continuous_event_stream() -> AsyncIterator[str]:
                assert slot_req.queue is not None
                completed = False
                disconnect_recorded = False
                gen_count = 0
                acc_text = ""
                stream_finish = "stop"
                deadline = time.monotonic() + float(request_timeout_s)

                def _mark_disconnect() -> None:
                    nonlocal disconnect_recorded
                    if not disconnect_recorded:
                        disconnect_recorded = True
                        slot_req.cancel_event.set()
                        telemetry["client_disconnects_total"] += 1

                try:
                    while True:
                        if time.monotonic() > deadline:
                            slot_req.cancel_event.set()
                            _record_error(504)
                            err_chunk = {
                                "error": {
                                    "message": f"Request timed out after {request_timeout_s}s",
                                    "type": "timeout_error",
                                    "code": "request_timeout",
                                }
                            }
                            yield f"data: {json.dumps(err_chunk)}\n\n"
                            return
                        if await request.is_disconnected():
                            _mark_disconnect()
                            return
                        try:
                            item = await asyncio.wait_for(slot_req.queue.get(), timeout=0.05)
                        except TimeoutError:
                            continue
                        if item is None:
                            completed = True
                            stream_finish = slot_req.finish_reason or (
                                "length" if gen_count >= effective_max_tokens else "stop"
                            )
                            break
                        if isinstance(item, Exception):
                            raise item
                        telemetry["tokens_generated_total"] += 1
                        gen_count += 1
                        chunk_text = _decode_tokens([item], active_tok)
                        acc_text += chunk_text
                        hit_str_stop = False
                        if stop_strs:
                            for s in stop_strs:
                                if s in acc_text:
                                    hit_str_stop = True
                                    break
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": chunk_text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        if hit_str_stop:
                            slot_req.cancel_event.set()
                            completed = True
                            stream_finish = "stop"
                            break
                        await asyncio.sleep(0)
                    done_payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": stream_finish}],
                    }
                    yield f"data: {json.dumps(done_payload)}\n\n"
                    if include_usage:
                        usage_payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_len,
                                "completion_tokens": gen_count,
                                "total_tokens": prompt_len + gen_count,
                            },
                        }
                        yield f"data: {json.dumps(usage_payload)}\n\n"
                    yield "data: [DONE]\n\n"
                    telemetry["requests_succeeded"] += 1
                    e2e_ms = (time.perf_counter() - t_req_start) * 1000.0
                    audit_logger.emit(
                        "chat_completion",
                        request_id=req_id,
                        model=req.model,
                        revision=active_revision,
                        tenant_id=tenant or "anonymous",
                        status_code=200,
                        prompt_tokens=prompt_len,
                        completion_tokens=gen_count,
                        prefix_cached_tokens=slot_req.matched_prefix_tokens,
                        e2e_ms=e2e_ms,
                        finish_reason=stream_finish,
                        stream=True,
                    )
                except asyncio.CancelledError:
                    if not completed:
                        _mark_disconnect()
                    raise
                except Exception as exc:
                    _record_error(500)
                    logger.exception("Streaming generation failure for %s: %s", req_id, exc)
                finally:
                    if not completed:
                        _mark_disconnect()
                    telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
                    if managed_entry is not None and model_manager is not None:
                        model_manager.end_request(managed_entry)

            return StreamingResponse(
                continuous_event_stream(),
                media_type="text/event-stream",
                headers={"Connection": "close"},
            )

        if req.stream:
            if active_batch_lock is None:
                active_batch_lock = asyncio.Lock()
            assert gpu_executor is not None

            async def event_stream() -> AsyncIterator[str]:
                completed = False
                disconnect_recorded = False
                gen_count = 0
                stream_finish = "stop"
                try:
                    async with active_batch_lock:
                        loop = asyncio.get_running_loop()
                        stream_kwargs: dict[str, Any] = {
                            "max_new_tokens": effective_max_tokens,
                            "temperature": req.temperature,
                            "top_k": req.top_k,
                            "top_p": req.top_p,
                        }
                        if stream_has_pc:
                            stream_kwargs["tenant_id"] = tenant
                            stream_kwargs["use_prefix_cache"] = allow_prefix_reuse
                        it = iter(active_engine.stream_ids(prompt_ids, **stream_kwargs))
                        while True:
                            tok_id = await loop.run_in_executor(gpu_executor, next, it, None)
                            if tok_id is None:
                                completed = True
                                stream_finish = (
                                    "length" if gen_count >= effective_max_tokens else "stop"
                                )
                                break
                            if await request.is_disconnected():
                                if not disconnect_recorded:
                                    disconnect_recorded = True
                                    telemetry["client_disconnects_total"] += 1
                                return
                            telemetry["tokens_generated_total"] += 1
                            gen_count += 1
                            chunk_text = _decode_tokens([tok_id], active_tok)
                            payload = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": chunk_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                            await asyncio.sleep(0)
                        done_payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": stream_finish}],
                        }
                        yield f"data: {json.dumps(done_payload)}\n\n"
                        if include_usage:
                            usage_payload = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_len,
                                    "completion_tokens": gen_count,
                                    "total_tokens": prompt_len + gen_count,
                                },
                            }
                            yield f"data: {json.dumps(usage_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                        telemetry["requests_succeeded"] += 1
                        audit_logger.emit(
                            "chat_completion",
                            request_id=req_id,
                            model=req.model,
                            revision=active_revision,
                            tenant_id=tenant or "anonymous",
                            status_code=200,
                            prompt_tokens=prompt_len,
                            completion_tokens=gen_count,
                            prefix_cached_tokens=0,
                            e2e_ms=(time.perf_counter() - t_req_start) * 1000.0,
                            finish_reason=stream_finish,
                            stream=True,
                        )
                except asyncio.CancelledError:
                    if not completed and not disconnect_recorded:
                        disconnect_recorded = True
                        telemetry["client_disconnects_total"] += 1
                    raise
                except Exception as exc:
                    _record_error(500)
                    logger.exception("Streaming generation failure for %s: %s", req_id, exc)
                finally:
                    if not completed and not disconnect_recorded:
                        disconnect_recorded = True
                        telemetry["client_disconnects_total"] += 1
                    telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
                    if managed_entry is not None and model_manager is not None:
                        model_manager.end_request(managed_entry)

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Connection": "close"},
            )

        sched_finish: str | None = None
        cached_toks = 0
        try:
            if active_sched is not None:
                ns_slot_req = active_sched.enqueue(
                    p_tok_list,
                    max_tokens=effective_max_tokens,
                    stream=False,
                    tenant_id=tenant,
                    allow_prefix_reuse=allow_prefix_reuse,
                    stop_token_ids=stop_tok_ids or None,
                )
                assert ns_slot_req.future is not None
                try:
                    out_ids = await asyncio.wait_for(ns_slot_req.future, timeout=request_timeout_s)
                except TimeoutError as tout_exc:
                    ns_slot_req.cancel_event.set()
                    _record_error(504)
                    audit_logger.emit(
                        "chat_completion",
                        request_id=req_id,
                        model=req.model,
                        revision=active_revision,
                        tenant_id=tenant or "anonymous",
                        status_code=504,
                        prompt_tokens=prompt_len,
                        stream=False,
                        error_type="request_timeout",
                    )
                    raise _OpenAIHTTPException(
                        504,
                        f"Request timed out after {request_timeout_s}s",
                        err_type="timeout_error",
                        code="request_timeout",
                    ) from tout_exc
                sched_finish = ns_slot_req.finish_reason
                cached_toks = ns_slot_req.matched_prefix_tokens
            elif batcher is not None:
                out_ids = await asyncio.wait_for(
                    batcher.submit(
                        prompt_ids,
                        max_tokens=effective_max_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        tenant_id=tenant,
                        use_prefix_cache=allow_prefix_reuse,
                    ),
                    timeout=request_timeout_s,
                )
            else:
                assert gpu_executor is not None
                loop = asyncio.get_running_loop()

                def _run_direct() -> list[int]:
                    return list(
                        active_engine.generate_ids(
                            prompt_ids,
                            max_new_tokens=effective_max_tokens,
                            temperature=req.temperature,
                            top_k=req.top_k,
                            top_p=req.top_p,
                        )
                    )

                out_ids = await asyncio.wait_for(
                    loop.run_in_executor(gpu_executor, _run_direct),
                    timeout=request_timeout_s,
                )

            text, completion_count, finish_reason = _finalize_completion(
                out_ids,
                effective_max_tokens=effective_max_tokens,
                stop_strs=stop_strs,
                tok=active_tok,
                eos_id=active_eos,
                sched_finish=sched_finish,
            )
            telemetry["tokens_generated_total"] += len(out_ids)
            telemetry["requests_succeeded"] += 1
            e2e_ms = (time.perf_counter() - t_req_start) * 1000.0
            if active_sched is None:
                latency_tracker.record(e2e_ms=e2e_ms)
            audit_logger.emit(
                "chat_completion",
                request_id=req_id,
                model=req.model,
                revision=active_revision,
                tenant_id=tenant or "anonymous",
                status_code=200,
                prompt_tokens=prompt_len,
                completion_tokens=completion_count,
                prefix_cached_tokens=cached_toks,
                e2e_ms=e2e_ms,
                finish_reason=finish_reason,
                stream=False,
            )
        except TimeoutError as tout_exc:
            _record_error(504)
            raise _OpenAIHTTPException(
                504,
                f"Request timed out after {request_timeout_s}s",
                err_type="timeout_error",
                code="request_timeout",
            ) from tout_exc
        except QueueOverloadError as ov_exc:
            _record_error(429)
            raise _OpenAIHTTPException(
                429, str(ov_exc), err_type="rate_limit_error", code="queue_overload"
            ) from ov_exc
        except (KVCapacityError, SchedulerDrainingError) as cap_exc:
            _record_error(503)
            raise _OpenAIHTTPException(
                503, str(cap_exc), err_type="server_error", code="service_unavailable"
            ) from cap_exc
        except ValueError as val_exc:
            _record_error(400)
            raise _OpenAIHTTPException(
                400, str(val_exc), err_type="invalid_request_error", code="invalid_request"
            ) from val_exc
        except _OpenAIHTTPException:
            raise
        except Exception as exc:
            _record_error(500)
            logger.exception("Generation error for %s: %s", req_id, exc)
            raise _OpenAIHTTPException(
                500, f"Inference failure: {exc}", err_type="server_error", code="internal_error"
            ) from exc
        finally:
            telemetry["requests_inflight"] = max(0, telemetry["requests_inflight"] - 1)
            if managed_entry is not None and model_manager is not None:
                model_manager.end_request(managed_entry)

        payload = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_count,
                "total_tokens": prompt_len + completion_count,
            },
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Connection": "close"},
        )

    return app
