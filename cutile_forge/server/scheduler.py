"""Continuous micro-batching scheduler unifying streaming SSE & non-streaming HTTP inference."""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import inspect
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

from cutile_forge.runtime.native_kv_cache import DynamicBlockPool, KVCapacityError


class QueueOverloadError(RuntimeError):
    """Raised when scheduler queue depth or queued token budget is exceeded (`HTTP 429`)."""


class SchedulerDrainingError(RuntimeError):
    """Raised when new requests arrive while scheduler is draining (`HTTP 503`)."""


@dataclass
class ScheduledRequest:
    """Single queued/active generation request tracked across asyncio and GPU worker thread."""

    prompt_ids: list[int]
    max_tokens: int
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[int | None | Exception] | None
    future: asyncio.Future[list[int]] | None = None
    stream: bool = True
    tenant_id: str = "default"
    allow_prefix_reuse: bool = False
    req_key: str = ""
    bypass_count: int = 0
    tokens_acc: list[int] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    enqueued_at: float = field(default_factory=time.perf_counter)
    stop_token_ids: frozenset[int] = frozenset()
    finish_reason: str = "length"
    matched_prefix_tokens: int = 0
    _emitted_tokens: list[int] = field(default_factory=list)
    _base_generated: int = 0
    _prefill_ids: list[int] | None = None
    _pos_offset: int = 0
    _read_only_kv: bool = False
    _cached_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
    _first_token_at: float | None = None


@dataclass
class _ActiveSlot:
    slot_id: int
    req: ScheduledRequest
    last_tok: int
    pos: int
    generated: int


@dataclass
class _InFlightPrefill:
    slot_id: int
    req: ScheduledRequest
    ctx_ids: list[int]
    cursor: int
    total_len: int
    read_only_kv: bool
    chunks_done: int = 0
    registered_blocks: int = 0


class ContinuousBatchScheduler:
    """Continuous-batching prefill+decode scheduler over `NativeModelRuntime` / FP16 KV slots."""

    def __init__(
        self,
        runtime: Any,
        max_batch_size: int = 64,
        batch_wait_ms: float = 1.5,
        telemetry: dict[str, Any] | None = None,
        block_pool: DynamicBlockPool | None = None,
        max_bypass_count: int = 4,
        sliding_window: int = 0,
        prefix_cache: Any | None = None,
        *,
        gpu_lock: threading.RLock | None = None,
        radix_cache: Any | None = None,
        prefix_namespace_kwargs: dict[str, Any] | None = None,
        max_queue_depth: int | None = None,
        max_queued_tokens: int | None = None,
        eos_token_id: int | None = None,
        latency_tracker: Any | None = None,
        enable_chunked_prefill: bool = False,
        prefill_chunk_size: int = 256,
        max_num_batched_tokens: int = 512,
    ) -> None:
        self.runtime = runtime
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        self._telemetry = telemetry
        self.block_pool = block_pool
        self.max_bypass_count = max(1, int(max_bypass_count))
        self.sliding_window = max(0, int(sliding_window))
        self.prefix_cache = prefix_cache
        self._gpu_lock = gpu_lock
        self.radix_cache = radix_cache
        self.prefix_namespace_kwargs = dict(prefix_namespace_kwargs or {})
        self.max_queue_depth = max_queue_depth
        self.max_queued_tokens = max_queued_tokens
        self.eos_token_id = eos_token_id
        self.latency_tracker = latency_tracker
        self.enable_chunked_prefill = bool(enable_chunked_prefill)
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))
        self.max_num_batched_tokens = max(1, int(max_num_batched_tokens))
        self.block_size = int(getattr(runtime, "block_size", 16))
        self._req_counter = itertools.count(1)

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._drain_cond = threading.Condition(self._lock)
        self._pending: deque[ScheduledRequest] = deque()
        self._inflight_prefills: deque[_InFlightPrefill] = deque()
        self._free_slots: list[int] = list(range(self.max_batch_size))
        heapq.heapify(self._free_slots)
        self._active: dict[int, _ActiveSlot] = {}
        self._admitting_count: int = 0
        self._stop = False
        self._draining = False
        self._gpu_inputs_dirty = True

        self.prefix_hits: int = 0
        self.prefix_misses: int = 0
        self.prefix_saved_tokens: int = 0
        self.double_cache_advance_count: int = 0
        self.prefill_chunks_executed: int = 0
        self.prefill_tokens_chunked: int = 0
        self.decode_first_interleaves: int = 0
        self._prefill_accepts_pos_offset: bool = False
        self._prefill_accepts_read_only: bool = False
        self._prefill_accepts_emit_next_token: bool = False
        prefill_fn = getattr(self.runtime, "prefill_into_slots", None)
        if prefill_fn is not None:
            try:
                params = inspect.signature(prefill_fn).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                self._prefill_accepts_pos_offset = has_varkw or ("pos_offset" in params)
                self._prefill_accepts_read_only = has_varkw or ("read_only_kv" in params)
                self._prefill_accepts_emit_next_token = has_varkw or ("emit_next_token" in params)
            except (TypeError, ValueError):
                pass
        if (
            self.block_pool is not None
            and hasattr(self.runtime, "attach_block_pool")
            and getattr(self.runtime, "block_pool", None) is not self.block_pool
        ):
            self.runtime.attach_block_pool(self.block_pool)
        if (
            self.enable_chunked_prefill
            and getattr(self.runtime, "use_cuda_graph", False)
            and hasattr(self.runtime, "prepare_prefill_chunk_graphs")
        ):
            with self._gpu_ctx():
                self.runtime.prepare_prefill_chunk_graphs(chunk_size=self.prefill_chunk_size)

        if self._telemetry is not None:
            self._telemetry.setdefault("batches_executed", 0)
            self._telemetry.setdefault("batch_size_sum", 0)
            self._telemetry.setdefault("batch_size_max", 0)
            self._telemetry.setdefault("queue_wait_ms_sum", 0.0)
            self._telemetry.setdefault("queue_wait_ms_max", 0.0)
            self._telemetry.setdefault("active_kv_slots", 0)
            self._telemetry.setdefault("free_kv_slots", self.max_batch_size)
            self._telemetry.setdefault("prefix_cache_hits", 0)
            self._telemetry.setdefault("prefix_cache_misses", 0)
            self._telemetry.setdefault("prefix_cache_rejected", 0)
            self._telemetry.setdefault("prefix_cache_saved_tokens", 0)
            self._telemetry.setdefault("kv_copy_count", 0)
            self._telemetry.setdefault("shared_page_mutation_bytes", 0)
            self._telemetry.setdefault("double_cache_advance_count", 0)
            self._telemetry.setdefault("chunked_prefill_enabled", self.enable_chunked_prefill)
            self._telemetry.setdefault("prefill_chunk_size", self.prefill_chunk_size)
            self._telemetry.setdefault("max_num_batched_tokens", self.max_num_batched_tokens)
            self._telemetry.setdefault("prefill_chunks_executed", 0)
            self._telemetry.setdefault("prefill_tokens_chunked", 0)
            self._telemetry.setdefault("decode_first_interleaves", 0)

        self._thread = threading.Thread(
            target=self._worker_loop, name="cutile-continuous-batcher", daemon=True
        )
        self._thread.start()

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active) + len(self._inflight_prefills) + self._admitting_count

    @property
    def free_count(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def enqueue(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stream: bool = True,
        tenant_id: str = "default",
        allow_prefix_reuse: bool = False,
        stop_token_ids: set[int] | frozenset[int] | None = None,
    ) -> ScheduledRequest:
        """Enqueue a prompt onto the continuous batching GPU loop."""
        ids = [int(x) for x in prompt_ids]
        mtok = max(1, int(max_tokens))
        rt_max_seq = int(getattr(self.runtime, "max_seq_len", 131072))
        rt_max_pos = int(getattr(self.runtime, "max_position_embeddings", rt_max_seq))
        limit = min(rt_max_seq, rt_max_pos)
        if len(ids) + mtok > limit:
            raise ValueError(
                f"prompt_tokens ({len(ids)}) + max_tokens ({mtok}) exceeds context limit {limit}"
            )
        req_key = f"sched-{next(self._req_counter)}"
        if self.block_pool is not None:
            need_blocks = max(
                1, (len(ids) + self.block_pool.block_size - 1) // self.block_pool.block_size
            )
            if need_blocks > self.block_pool.total_blocks:
                self.block_pool.capacity_rejections += 1
                raise KVCapacityError(
                    f"Prompt requires {need_blocks} KV blocks exceeding pool capacity "
                    f"{self.block_pool.total_blocks}"
                )

        stops = set(int(x) for x in (stop_token_ids or ()))
        if self.eos_token_id is not None:
            stops.add(int(self.eos_token_id))
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[int | None | Exception] | None = asyncio.Queue() if stream else None
        fut: asyncio.Future[list[int]] | None = None if stream else loop.create_future()
        req = ScheduledRequest(
            prompt_ids=ids,
            max_tokens=mtok,
            loop=loop,
            queue=q,
            future=fut,
            stream=stream,
            tenant_id=tenant_id,
            allow_prefix_reuse=bool(allow_prefix_reuse and tenant_id),
            req_key=req_key,
            stop_token_ids=frozenset(stops),
        )
        with self._lock:
            if self._draining or self._stop:
                raise SchedulerDrainingError("Scheduler is draining; cannot admit new requests")
            if self.max_queue_depth is not None and len(self._pending) >= self.max_queue_depth:
                raise QueueOverloadError(
                    f"Scheduler queue depth {len(self._pending)} >= max_queue_depth={self.max_queue_depth}"
                )
            if self.max_queued_tokens is not None:
                queued_toks = sum(len(r.prompt_ids) for r in self._pending)
                if queued_toks + len(ids) > self.max_queued_tokens:
                    raise QueueOverloadError(
                        f"Queued prompt tokens {queued_toks + len(ids)} > max_queued_tokens={self.max_queued_tokens}"
                    )
            self._pending.append(req)
            self._wake.notify_all()
        return req

    def drain(self, timeout_s: float = 30.0) -> int:
        """Stop admitting new requests and wait until pending/active requests complete."""
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._lock:
            self._draining = True
            self._wake.notify_all()
            while (
                self._pending
                or self._active
                or self._inflight_prefills
                or self._admitting_count > 0
            ):
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._drain_cond.wait(timeout=min(0.05, rem))
            return len(self._pending) + len(self._active) + len(self._inflight_prefills)

    def close(self, timeout_s: float = 2.0) -> None:
        """Signal worker thread shutdown and wait briefly for drain."""
        with self._lock:
            self._stop = True
            for req in self._pending:
                req.cancel_event.set()
            for pf in self._inflight_prefills:
                pf.req.cancel_event.set()
                if self.block_pool is not None:
                    self.block_pool.free_request_blocks(pf.req.req_key, record_stream_event=False)
            self._inflight_prefills.clear()
            for slot_obj in self._active.values():
                slot_obj.req.cancel_event.set()
                if self.block_pool is not None:
                    self.block_pool.free_request_blocks(
                        slot_obj.req.req_key, record_stream_event=False
                    )
            self._active.clear()
            self._free_slots = list(range(self.max_batch_size))
            heapq.heapify(self._free_slots)
            self._wake.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    @staticmethod
    def _deliver_token(req: ScheduledRequest, tok: int) -> None:
        req._emitted_tokens.append(tok)
        if not req.stream:
            req.tokens_acc.append(tok)
            return
        q = req.queue
        assert q is not None
        try:
            if not req.loop.is_closed():
                req.loop.call_soon_threadsafe(q.put_nowait, tok)
        except RuntimeError:
            pass

    @staticmethod
    def _deliver_done(req: ScheduledRequest) -> None:
        if not req.stream:
            fut = req.future
            if fut is not None and not req.loop.is_closed():
                result = list(req.tokens_acc)

                def _resolve() -> None:
                    if not fut.done():
                        fut.set_result(result)

                try:
                    req.loop.call_soon_threadsafe(_resolve)
                except RuntimeError:
                    pass
            return
        q = req.queue
        assert q is not None
        try:
            if not req.loop.is_closed():
                req.loop.call_soon_threadsafe(q.put_nowait, None)
        except RuntimeError:
            pass

    @staticmethod
    def _deliver_error(req: ScheduledRequest, exc: Exception) -> None:
        if not req.stream:
            fut = req.future
            if fut is not None and not req.loop.is_closed():

                def _fail() -> None:
                    if not fut.done():
                        fut.set_exception(exc)

                try:
                    req.loop.call_soon_threadsafe(_fail)
                except RuntimeError:
                    pass
            return
        q = req.queue
        assert q is not None
        try:
            if not req.loop.is_closed():
                req.loop.call_soon_threadsafe(q.put_nowait, exc)
        except RuntimeError:
            pass

    def _release_slot_locked(self, slot_id: int) -> None:
        slot_obj = self._active.pop(slot_id, None)
        if hasattr(self.runtime, "clear_slot"):
            self.runtime.clear_slot(slot_id)
        if self.block_pool is not None and slot_obj is not None:
            self.block_pool.free_request_blocks(slot_obj.req.req_key)
        if slot_id not in self._free_slots:
            heapq.heappush(self._free_slots, slot_id)
        self._gpu_inputs_dirty = True
        self._sync_slot_metrics_locked()

    def _sync_slot_metrics_locked(self) -> None:
        if self._telemetry is not None:
            self._telemetry["active_kv_slots"] = (
                len(self._active) + len(self._inflight_prefills) + self._admitting_count
            )
            self._telemetry["free_kv_slots"] = len(self._free_slots)
        if (
            self._draining
            and not self._pending
            and not self._active
            and not self._inflight_prefills
            and self._admitting_count == 0
        ):
            self._drain_cond.notify_all()

    def _gpu_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return self._gpu_lock if self._gpu_lock is not None else contextlib.nullcontext()

    def _apply_cached_prefix_to_slot(
        self,
        sid: int,
        m_len: int,
        cached_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        kv_cache = self.runtime.kv_cache
        kv_cache.ensure_batch_capacity(sid + 1)
        for l_idx, (k_c, v_c) in cached_kv.items():
            if kv_cache.storage_dtype in (torch.float16, torch.bfloat16):
                kv_cache.k_pools[l_idx][sid : sid + 1, :, :m_len, :].copy_(
                    k_c.to(device=kv_cache.device, dtype=kv_cache.storage_dtype)
                )
                kv_cache.v_pools[l_idx][sid : sid + 1, :, :m_len, :].copy_(
                    v_c.to(device=kv_cache.device, dtype=kv_cache.storage_dtype)
                )
            else:
                k_f = k_c.to(device=kv_cache.device).float()
                v_f = v_c.to(device=kv_cache.device).float()
                req_k_sc64 = (k_f.abs().amax(dim=(1, 3)).double() / 448.0).clamp(min=1e-6)
                req_v_sc64 = (v_f.abs().amax(dim=(1, 3)).double() / 448.0).clamp(min=1e-6)
                inv_k = (1.0 / req_k_sc64).float().unsqueeze(1).unsqueeze(-1)
                inv_v = (1.0 / req_v_sc64).float().unsqueeze(1).unsqueeze(-1)
                kv_cache.k_scales[l_idx][sid : sid + 1, :m_len] = req_k_sc64.float()
                kv_cache.v_scales[l_idx][sid : sid + 1, :m_len] = req_v_sc64.float()
                kv_cache.k_pools[l_idx][sid : sid + 1, :, :m_len, :] = (
                    (k_f * inv_k).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
                kv_cache.v_pools[l_idx][sid : sid + 1, :, :m_len, :] = (
                    (v_f * inv_v).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )

    def _insert_prefix_from_slot(self, sid: int, req: ScheduledRequest, tok0: int) -> None:
        if self.radix_cache is None or not req.allow_prefix_reuse or not req.tenant_id:
            return
        kv_cache = getattr(self.runtime, "kv_cache", None)
        if kv_cache is None:
            return
        aligned_end = (len(req.prompt_ids) // self.block_size) * self.block_size
        if aligned_end < self.block_size or aligned_end <= req.matched_prefix_tokens:
            return
        num_layers = int(getattr(kv_cache, "num_layers", len(kv_cache.k_pools)))
        if kv_cache.storage_dtype in (torch.float16, torch.bfloat16):
            snap = {
                l_idx: (
                    kv_cache.k_pools[l_idx][sid : sid + 1, :, :aligned_end, :].clone(),
                    kv_cache.v_pools[l_idx][sid : sid + 1, :, :aligned_end, :].clone(),
                )
                for l_idx in range(num_layers)
            }
        else:
            snap = {}
            for l_idx in range(num_layers):
                ks = (
                    kv_cache.k_scales[l_idx][sid : sid + 1, :aligned_end].unsqueeze(1).unsqueeze(-1)
                )
                vs = (
                    kv_cache.v_scales[l_idx][sid : sid + 1, :aligned_end].unsqueeze(1).unsqueeze(-1)
                )
                kf = (kv_cache.k_pools[l_idx][sid : sid + 1, :, :aligned_end, :].float() * ks).to(
                    kv_cache.output_dtype
                )
                vf = (kv_cache.v_pools[l_idx][sid : sid + 1, :, :aligned_end, :].float() * vs).to(
                    kv_cache.output_dtype
                )
                snap[l_idx] = (kf, vf)
        self.radix_cache.insert(
            req.prompt_ids[:aligned_end],
            snap,
            torch.tensor([[float(tok0)]]),
            tenant_id=req.tenant_id,
            **self.prefix_namespace_kwargs,
        )

    def _release_inflight_prefill_locked(self, pf: _InFlightPrefill) -> None:
        if hasattr(self.runtime, "clear_slot"):
            self.runtime.clear_slot(pf.slot_id)
        if self.block_pool is not None:
            self.block_pool.free_request_blocks(pf.req.req_key)
        if pf.slot_id not in self._free_slots:
            heapq.heappush(self._free_slots, pf.slot_id)
        self._gpu_inputs_dirty = True
        self._sync_slot_metrics_locked()

    def _try_admit_one_chunked_locked(
        self, skipped_pending: deque[ScheduledRequest], head_blocked: bool
    ) -> tuple[_InFlightPrefill | None, bool]:
        """Try admitting the head pending request for chunked prefill; returns `(pf, head_blocked)`."""
        req = self._pending.popleft()
        if req.cancel_event.is_set():
            return None, head_blocked
        if not self._free_slots:
            skipped_pending.append(req)
            skipped_pending.extend(self._pending)
            self._pending.clear()
            return None, True
        if head_blocked:
            skipped_pending.append(req)
            return None, True

        ctx_ids = req.prompt_ids + req._emitted_tokens if req._emitted_tokens else req.prompt_ids
        p_len = len(ctx_ids)

        if self.block_pool is None:
            sid = heapq.heappop(self._free_slots)
            m_len = 0
            if (
                self.radix_cache is not None
                and req.allow_prefix_reuse
                and req.tenant_id
                and p_len > self.block_size
            ):
                m_len, cached_kv, _ = self.radix_cache.match_prefix(
                    ctx_ids,
                    tenant_id=req.tenant_id,
                    **self.prefix_namespace_kwargs,
                )
                m_len = min(m_len, ((p_len - 1) // self.block_size) * self.block_size)
                if m_len > 0 and cached_kv is not None:
                    req.matched_prefix_tokens = m_len
                    req._pos_offset = m_len
                    req._cached_kv = cached_kv
                    if self._telemetry is not None:
                        self._telemetry["prefix_cache_hits"] = (
                            int(self._telemetry.get("prefix_cache_hits", 0)) + 1
                        )
                        self._telemetry["prefix_cache_saved_tokens"] = (
                            int(self._telemetry.get("prefix_cache_saved_tokens", 0)) + m_len
                        )
                elif self._telemetry is not None:
                    self._telemetry["prefix_cache_misses"] = (
                        int(self._telemetry.get("prefix_cache_misses", 0)) + 1
                    )
            return (
                _InFlightPrefill(
                    slot_id=sid,
                    req=req,
                    ctx_ids=ctx_ids,
                    cursor=m_len,
                    total_len=p_len,
                    read_only_kv=False,
                ),
                False,
            )

        need_blks = max(
            1,
            (p_len + self.block_pool.block_size - 1) // self.block_pool.block_size,
        )
        matched_len = 0
        shared_blks: list[int] = []
        if self.prefix_cache is not None and req.allow_prefix_reuse and req.tenant_id:
            matched_len, shared_blks = self.prefix_cache.match_blocks(
                ctx_ids,
                req_id=req.req_key,
                tenant_id=req.tenant_id,
                allow_full_prompt=True,
                **self.prefix_namespace_kwargs,
            )
            if matched_len > 0:
                self.prefix_hits += 1
                self.prefix_saved_tokens += matched_len
            else:
                self.prefix_misses += 1
            if self._telemetry is not None:
                if matched_len > 0:
                    self._telemetry["prefix_cache_hits"] = (
                        int(self._telemetry.get("prefix_cache_hits", 0)) + 1
                    )
                    self._telemetry["prefix_cache_saved_tokens"] = (
                        int(self._telemetry.get("prefix_cache_saved_tokens", 0)) + matched_len
                    )
                else:
                    self._telemetry["prefix_cache_misses"] = (
                        int(self._telemetry.get("prefix_cache_misses", 0)) + 1
                    )
        rem_blks = max(0, need_blks - len(shared_blks))
        try:
            if rem_blks > 0:
                self.block_pool.alloc_blocks(req.req_key, rem_blks, zero_init=False)
        except KVCapacityError:
            if shared_blks:
                self.block_pool.free_request_blocks(req.req_key, record_stream_event=False)
            if not skipped_pending and req.bypass_count >= self.max_bypass_count:
                head_blocked = True
            skipped_pending.append(req)
            return None, head_blocked

        if req._base_generated == 0:
            req.matched_prefix_tokens = matched_len
        if (
            matched_len == p_len
            and p_len > 0
            and self._prefill_accepts_read_only
            and self._prefill_accepts_pos_offset
        ):
            start_cursor = p_len - 1
            read_only_kv = True
        elif matched_len > 0 and self._prefill_accepts_pos_offset:
            start_cursor = matched_len
            read_only_kv = False
        else:
            start_cursor = 0
            read_only_kv = False
        req._read_only_kv = read_only_kv

        for skipped_req in skipped_pending:
            skipped_req.bypass_count += 1
        sid = heapq.heappop(self._free_slots)
        if hasattr(self.runtime, "set_slot_block_table"):
            self.runtime.set_slot_block_table(
                sid, self.block_pool.get_request_block_ids(req.req_key)
            )
        return (
            _InFlightPrefill(
                slot_id=sid,
                req=req,
                ctx_ids=ctx_ids,
                cursor=start_cursor,
                total_len=p_len,
                read_only_kv=read_only_kv,
            ),
            False,
        )

    def _run_decode_batch(self, decode_list: list[_ActiveSlot], *, allow_multi: bool) -> int:
        """Execute one continuous decode iteration across `decode_list`; returns token count."""
        try:
            num_steps = 1
            if (
                allow_multi
                and len(decode_list) >= self.max_batch_size
                and not any(s.req.stream for s in decode_list)
                and not any(s.req.stop_token_ids for s in decode_list)
                and hasattr(self.runtime, "decode_slots_steps")
            ):
                rem_min = min(max(1, s.req.max_tokens - s.generated) for s in decode_list)
                num_steps = min(32, rem_min)
                if hasattr(self.runtime, "bucket_len_for_pos"):
                    max_p = max(s.pos for s in decode_list)
                    blen = int(self.runtime.bucket_len_for_pos(max_p))
                    num_steps = min(num_steps, max(1, blen - max_p))

            if self.block_pool is not None:
                with self._lock:
                    filtered_decode: list[_ActiveSlot] = []
                    can_preempt = len(decode_list) > 1
                    for s in decode_list:
                        if s.req.cancel_event.is_set():
                            self._release_slot_locked(s.slot_id)
                            continue
                        try:
                            added = self.block_pool.ensure_blocks_for_pos(
                                s.req.req_key,
                                s.pos + num_steps,
                                sliding_window=self.sliding_window,
                                zero_init=False,
                            )
                            if added and hasattr(self.runtime, "set_slot_block_table"):
                                self.runtime.set_slot_block_table(
                                    s.slot_id,
                                    self.block_pool.get_request_block_ids(s.req.req_key),
                                )
                        except KVCapacityError as cap_exc:
                            if can_preempt and (len(filtered_decode) > 0 or len(decode_list) > 1):
                                self._release_slot_locked(s.slot_id)
                                s.req._base_generated = len(s.req._emitted_tokens)
                                s.req._prefill_ids = None
                                s.req._pos_offset = 0
                                s.req._read_only_kv = False
                                s.req._cached_kv = None
                                s.req.bypass_count = 0
                                self._pending.append(s.req)
                                self._wake.notify_all()
                                continue
                            self._deliver_error(s.req, cap_exc)
                            self._release_slot_locked(s.slot_id)
                            continue
                        filtered_decode.append(s)
                    decode_list = filtered_decode
                    if not decode_list:
                        self._sync_slot_metrics_locked()
                        return 0

            active_sids = [s.slot_id for s in decode_list]
            in_toks = [s.last_tok for s in decode_list]
            in_pos = [s.pos for s in decode_list]

            if self._telemetry is not None:
                self._telemetry["batches_executed"] += num_steps
                self._telemetry["batch_size_sum"] += len(active_sids) * num_steps
                self._telemetry["batch_size_max"] = max(
                    int(self._telemetry["batch_size_max"]), len(active_sids)
                )

            sync_inputs = self._gpu_inputs_dirty
            self._gpu_inputs_dirty = False
            if num_steps > 1:
                with self._gpu_ctx():
                    multi_toks = self.runtime.decode_slots_steps(
                        active_sids,
                        in_toks,
                        in_pos,
                        num_steps=num_steps,
                        sync_inputs=sync_inputs,
                    )
                with self._lock:
                    for slot_obj, tok_seq in zip(decode_list, multi_toks, strict=True):
                        if slot_obj.req.cancel_event.is_set():
                            self._release_slot_locked(slot_obj.slot_id)
                            continue
                        for nxt_tok in tok_seq:
                            slot_obj.last_tok = int(nxt_tok)
                            slot_obj.pos += 1
                            slot_obj.generated += 1
                            hit_stop = int(nxt_tok) in slot_obj.req.stop_token_ids
                            if hit_stop:
                                slot_obj.req.finish_reason = "stop"
                            self._deliver_token(slot_obj.req, int(nxt_tok))
                            if slot_obj.generated >= slot_obj.req.max_tokens or hit_stop:
                                self._deliver_done(slot_obj.req)
                                self._release_slot_locked(slot_obj.slot_id)
                                break
                    self._sync_slot_metrics_locked()
            else:
                t_dec_step0 = time.perf_counter()
                with self._gpu_ctx():
                    try:
                        next_toks = self.runtime.decode_slots_step(
                            active_sids, in_toks, in_pos, sync_inputs=sync_inputs
                        )
                    except TypeError:
                        next_toks = self.runtime.decode_slots_step(active_sids, in_toks, in_pos)
                step_itl_ms = (time.perf_counter() - t_dec_step0) * 1000.0
                if self.latency_tracker is not None and decode_list:
                    self.latency_tracker.record(itl_ms=step_itl_ms)
                with self._lock:
                    for slot_obj, nxt_tok in zip(decode_list, next_toks, strict=True):
                        if slot_obj.req.cancel_event.is_set():
                            self._release_slot_locked(slot_obj.slot_id)
                            continue
                        slot_obj.last_tok = int(nxt_tok)
                        slot_obj.pos += 1
                        slot_obj.generated += 1
                        hit_stop = int(nxt_tok) in slot_obj.req.stop_token_ids
                        if hit_stop:
                            slot_obj.req.finish_reason = "stop"
                        self._deliver_token(slot_obj.req, int(nxt_tok))
                        if slot_obj.generated >= slot_obj.req.max_tokens or hit_stop:
                            self._deliver_done(slot_obj.req)
                            if self.latency_tracker is not None:
                                self.latency_tracker.record(
                                    e2e_ms=(time.perf_counter() - slot_obj.req.enqueued_at) * 1000.0
                                )
                            self._release_slot_locked(slot_obj.slot_id)
                    self._sync_slot_metrics_locked()
            return len(active_sids)
        except Exception as exc:
            with self._lock:
                for slot_obj in decode_list:
                    self._deliver_error(slot_obj.req, exc)
                    self._release_slot_locked(slot_obj.slot_id)
                self._sync_slot_metrics_locked()
            return 0

    def _worker_loop_chunked_iter(self) -> bool:
        """One decode-first chunked-prefill scheduler iteration; returns False to exit."""
        decode_list: list[_ActiveSlot] = []
        with self._lock:
            if (
                self._stop
                and not self._pending
                and not self._active
                and not self._inflight_prefills
            ):
                return False

            for sid in list(self._active.keys()):
                if self._active[sid].req.cancel_event.is_set():
                    self._release_slot_locked(sid)
            if self._inflight_prefills:
                kept_pf: deque[_InFlightPrefill] = deque()
                for pf in self._inflight_prefills:
                    if pf.req.cancel_event.is_set():
                        self._release_inflight_prefill_locked(pf)
                    else:
                        kept_pf.append(pf)
                self._inflight_prefills = kept_pf

            if not self._active and not self._inflight_prefills and not self._pending:
                self._sync_slot_metrics_locked()
                self._wake.wait(timeout=0.05)
                return True

            if (
                not self._active
                and not self._inflight_prefills
                and self._pending
                and self.batch_wait_s > 0.0
            ):
                deadline = time.perf_counter() + self.batch_wait_s
                max_deadline = time.perf_counter() + max(self.batch_wait_s, 0.015)
                prev_pending = len(self._pending)
                while len(self._pending) < len(self._free_slots):
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0 or self._stop:
                        break
                    self._wake.wait(timeout=rem)
                    if len(self._pending) > prev_pending:
                        prev_pending = len(self._pending)
                        deadline = min(max_deadline, time.perf_counter() + 0.002)

            decode_list = [s for s in self._active.values() if not s.req.cancel_event.is_set()]
            has_prefill_work = bool(self._inflight_prefills or self._pending)

        # Phase 1: Execute active decodes FIRST
        decoded_tokens = 0
        if decode_list:
            decoded_tokens = self._run_decode_batch(decode_list, allow_multi=not has_prefill_work)

        # Phase 2: Execute budget-bounded prefill chunk(s)
        scheduled: list[tuple[_InFlightPrefill, int, int, bool]] = []
        with self._lock:
            if (
                self._stop
                and not self._pending
                and not self._active
                and not self._inflight_prefills
            ):
                return False

            if self._inflight_prefills:
                kept_pf2: deque[_InFlightPrefill] = deque()
                for pf in self._inflight_prefills:
                    if pf.req.cancel_event.is_set():
                        self._release_inflight_prefill_locked(pf)
                    else:
                        kept_pf2.append(pf)
                self._inflight_prefills = kept_pf2

            min_floor = (
                min(self.prefill_chunk_size, 64) if decoded_tokens > 0 else self.prefill_chunk_size
            )
            rem_budget = max(min_floor, self.max_num_batched_tokens - decoded_tokens)
            max_groups = 2 if decoded_tokens > 0 else 8
            seen_shapes: set[tuple[int, int, bool, bool]] = set()
            scheduled_ids: set[int] = set()

            pos_counts: dict[tuple[int, bool], int] = {}
            for pf in self._inflight_prefills:
                if pf.total_len - pf.cursor > 0:
                    k_pos = (pf.cursor, pf.read_only_kv)
                    pos_counts[k_pos] = pos_counts.get(k_pos, 0) + 1
            group_caps: dict[tuple[int, bool], int] = {}

            # 2A. Prioritize already-admitted in-flight prefills FIFO
            for pf in self._inflight_prefills:
                if rem_budget <= 0:
                    break
                remaining = pf.total_len - pf.cursor
                if remaining <= 0:
                    continue
                k_pos = (pf.cursor, pf.read_only_kv)
                cap_for_cohort = group_caps.get(k_pos)
                if (
                    cap_for_cohort is None
                    and pos_counts.get(k_pos, 0) >= 2
                    and rem_budget < 2 * self.prefill_chunk_size
                ):
                    k_cohort = min(pos_counts[k_pos], max(2, rem_budget // 128))
                    cand_cap = ((rem_budget // k_cohort) // self.block_size) * self.block_size
                    if cand_cap >= self.block_size:
                        cap_for_cohort = min(self.prefill_chunk_size, cand_cap)
                        group_caps[k_pos] = cap_for_cohort
                eff_chunk_cap = (
                    cap_for_cohort if cap_for_cohort is not None else self.prefill_chunk_size
                )
                if remaining > rem_budget and rem_budget < self.prefill_chunk_size:
                    if rem_budget >= self.block_size:
                        aligned_rem = (rem_budget // self.block_size) * self.block_size
                        step_len = min(eff_chunk_cap, aligned_rem, remaining)
                    elif scheduled:
                        break
                    else:
                        step_len = min(eff_chunk_cap, rem_budget, remaining)
                else:
                    step_len = min(eff_chunk_cap, rem_budget, remaining)
                if step_len <= 0:
                    continue
                is_final = (pf.cursor + step_len) >= pf.total_len
                shape_k = (step_len, pf.cursor, pf.read_only_kv, is_final)
                if shape_k not in seen_shapes and len(seen_shapes) >= max_groups:
                    break
                seen_shapes.add(shape_k)
                scheduled.append((pf, pf.cursor, step_len, is_final))
                scheduled_ids.add(id(pf))
                rem_budget -= step_len

            # 2B. Admit pending requests into free slots while budget remains
            skipped_pending: deque[ScheduledRequest] = deque()
            head_blocked = False
            while rem_budget > 0 and self._pending and self._free_slots:
                if scheduled and rem_budget < self.block_size:
                    nxt_req = self._pending[0]
                    nxt_rem = len(nxt_req.prompt_ids) + len(nxt_req._emitted_tokens)
                    if nxt_rem > rem_budget:
                        break
                pf_new, head_blocked = self._try_admit_one_chunked_locked(
                    skipped_pending, head_blocked
                )
                if pf_new is None:
                    if head_blocked or not self._free_slots:
                        break
                    continue
                self._inflight_prefills.append(pf_new)
                remaining = pf_new.total_len - pf_new.cursor
                if remaining > rem_budget and rem_budget < self.prefill_chunk_size:
                    aligned_rem = (
                        (rem_budget // self.block_size) * self.block_size
                        if rem_budget >= self.block_size
                        else rem_budget
                    )
                    step_len = min(self.prefill_chunk_size, aligned_rem, remaining)
                else:
                    step_len = min(self.prefill_chunk_size, rem_budget, remaining)
                is_final = (pf_new.cursor + step_len) >= pf_new.total_len
                shape_k = (step_len, pf_new.cursor, pf_new.read_only_kv, is_final)
                seen_shapes.add(shape_k)
                scheduled.append((pf_new, pf_new.cursor, step_len, is_final))
                scheduled_ids.add(id(pf_new))
                rem_budget -= step_len
                if len(seen_shapes) >= max_groups:
                    break
            if skipped_pending:
                skipped_pending.extend(self._pending)
                self._pending = skipped_pending

            self._sync_slot_metrics_locked()

        if not scheduled:
            return True

        t_chunk_start = time.perf_counter()
        if self._telemetry is not None:
            self._telemetry["batches_executed"] += 1
            self._telemetry["batch_size_sum"] += len(scheduled)
            self._telemetry["batch_size_max"] = max(
                int(self._telemetry["batch_size_max"]), len(scheduled)
            )
        for pf, _, step_len, _ in scheduled:
            if pf.chunks_done == 0 and self._telemetry is not None:
                wait_ms = (t_chunk_start - pf.req.enqueued_at) * 1000.0
                self._telemetry["queue_wait_ms_sum"] += wait_ms
                self._telemetry["queue_wait_ms_max"] = max(
                    float(self._telemetry["queue_wait_ms_max"]), wait_ms
                )
                if self.latency_tracker is not None:
                    self.latency_tracker.record(queue_wait_ms=wait_ms)
            self.prefill_chunks_executed += 1
            self.prefill_tokens_chunked += step_len
        if decoded_tokens > 0:
            self.decode_first_interleaves += 1
        if self._telemetry is not None:
            self._telemetry["prefill_chunks_executed"] = self.prefill_chunks_executed
            self._telemetry["prefill_tokens_chunked"] = self.prefill_tokens_chunked
            self._telemetry["decode_first_interleaves"] = self.decode_first_interleaves

        by_group: dict[
            tuple[int, int, bool, bool], list[tuple[_InFlightPrefill, int, int, bool]]
        ] = {}
        for item in scheduled:
            pf, pos_off, step_len, is_final = item
            # Batch matching (step_len, pos_off, read_only_kv, is_final); len(grp)==1 still hits CUDA Graph
            g_key = (step_len, pos_off, pf.read_only_kv, is_final)
            by_group.setdefault(g_key, []).append(item)

        final_toks: list[tuple[_InFlightPrefill, int]] = []
        try:
            emit_tensors: list[
                tuple[list[tuple[_InFlightPrefill, int, int, bool]], torch.Tensor]
            ] = []
            with self._gpu_ctx():
                for pf, pos_off, _, _ in scheduled:
                    if pf.req._cached_kv is not None and pos_off > 0:
                        self._apply_cached_prefix_to_slot(pf.slot_id, pos_off, pf.req._cached_kv)
                        pf.req._cached_kv = None
                for (_, pos_off, read_only_kv, is_final), grp in by_group.items():
                    slot_ids = [pf.slot_id for pf, _, _, _ in grp]
                    inp_rows = [pf.ctx_ids[p_off : p_off + s_len] for pf, p_off, s_len, _ in grp]
                    inp_t = torch.tensor(inp_rows, dtype=torch.long, device=self.runtime.device)
                    kw: dict[str, Any] = {}
                    if self._prefill_accepts_pos_offset and pos_off > 0:
                        kw["pos_offset"] = pos_off
                    if read_only_kv and self._prefill_accepts_read_only:
                        kw["read_only_kv"] = True
                    if self._prefill_accepts_emit_next_token:
                        kw["emit_next_token"] = is_final
                    nxt = self.runtime.prefill_into_slots(slot_ids, inp_t, **kw)
                    if is_final:
                        emit_tensors.append((grp, nxt.view(len(grp))))

                if len(emit_tensors) == 1:
                    grp0, t0 = emit_tensors[0]
                    for (pf, _, _, _), t_val in zip(grp0, t0.cpu().tolist(), strict=True):
                        final_toks.append((pf, int(t_val)))
                elif emit_tensors:
                    cat_t = torch.cat([t for _, t in emit_tensors], dim=0).cpu().tolist()
                    off_i = 0
                    for grp, _ in emit_tensors:
                        for (pf, _, _, _), t_val in zip(
                            grp, cat_t[off_i : off_i + len(grp)], strict=True
                        ):
                            final_toks.append((pf, int(t_val)))
                        off_i += len(grp)

                if self.block_pool is None:
                    for pf, tok0 in final_toks:
                        if not pf.req.cancel_event.is_set():
                            self._insert_prefix_from_slot(pf.slot_id, pf.req, tok0)

            t_first_tok = time.perf_counter()
            final_map: dict[int, int] = {id(pf): tok0 for pf, tok0 in final_toks}
            completed_pfs: set[int] = set()
            released_pfs: set[int] = set()
            new_actives: list[_ActiveSlot] = []
            deferred_regs: list[tuple[str | int, list[int], str | None]] = []

            for pf, pos_off, step_len, is_final in scheduled:
                pf.chunks_done += 1
                pf.cursor = pos_off + step_len
                if pf.req.cancel_event.is_set():
                    completed_pfs.add(id(pf))
                    continue
                if not is_final:
                    if (
                        self.block_pool is not None
                        and not pf.read_only_kv
                        and not pf.req._read_only_kv
                        and self.prefix_cache is not None
                        and pf.req.allow_prefix_reuse
                        and pf.req.tenant_id
                    ):
                        completed_blks = pf.cursor // self.block_size
                        if completed_blks > pf.registered_blocks:
                            deferred_regs.append(
                                (
                                    pf.req.req_key,
                                    pf.ctx_ids[: completed_blks * self.block_size],
                                    pf.req.tenant_id,
                                )
                            )
                            pf.registered_blocks = completed_blks
                    continue
                completed_pfs.add(id(pf))
                tok0 = final_map[id(pf)]
                req = pf.req
                req._first_token_at = t_first_tok
                if self.latency_tracker is not None:
                    self.latency_tracker.record(ttft_ms=(t_first_tok - req.enqueued_at) * 1000.0)
                ctx_len = len(req.prompt_ids) + req._base_generated
                reg_ids = (
                    req.prompt_ids + req._emitted_tokens if req._emitted_tokens else req.prompt_ids
                )
                hit_stop = tok0 in req.stop_token_ids
                if hit_stop:
                    req.finish_reason = "stop"
                self._deliver_token(req, tok0)
                total_gen = req._base_generated + 1
                should_reg = (
                    self.block_pool is not None
                    and not pf.read_only_kv
                    and not req._read_only_kv
                    and self.prefix_cache is not None
                    and req.allow_prefix_reuse
                    and req.tenant_id
                )
                if total_gen >= req.max_tokens or hit_stop:
                    if should_reg:
                        assert self.prefix_cache is not None
                        with self._lock:
                            self.prefix_cache.register_completed_blocks(
                                req.req_key,
                                reg_ids,
                                tenant_id=req.tenant_id,
                                include_final_block=True,
                                **self.prefix_namespace_kwargs,
                            )
                    self._deliver_done(req)
                    if self.latency_tracker is not None:
                        self.latency_tracker.record(
                            e2e_ms=(time.perf_counter() - req.enqueued_at) * 1000.0
                        )
                    with self._lock:
                        self._release_inflight_prefill_locked(pf)
                        released_pfs.add(id(pf))
                else:
                    if should_reg:
                        deferred_regs.append((req.req_key, reg_ids, req.tenant_id))
                    new_actives.append(
                        _ActiveSlot(
                            slot_id=pf.slot_id,
                            req=req,
                            last_tok=tok0,
                            pos=ctx_len,
                            generated=total_gen,
                        )
                    )

            with self._lock:
                if completed_pfs:
                    still_pf: deque[_InFlightPrefill] = deque()
                    for pf in self._inflight_prefills:
                        if id(pf) in completed_pfs:
                            if pf.req.cancel_event.is_set() and id(pf) not in released_pfs:
                                self._release_inflight_prefill_locked(pf)
                                released_pfs.add(id(pf))
                        else:
                            still_pf.append(pf)
                    self._inflight_prefills = still_pf
                if deferred_regs and self.prefix_cache is not None:
                    for rkey, rids, tid in deferred_regs:
                        self.prefix_cache.register_completed_blocks(
                            rkey,
                            rids,
                            tenant_id=tid,
                            include_final_block=True,
                            **self.prefix_namespace_kwargs,
                        )
                for slot_obj in new_actives:
                    self._active[slot_obj.slot_id] = slot_obj
                if new_actives:
                    self._gpu_inputs_dirty = True
                self._sync_slot_metrics_locked()
        except Exception as exc:
            with self._lock:
                self._admitting_count = 0
                errored = {id(pf) for pf, _, _, _ in scheduled}
                remaining_pf: deque[_InFlightPrefill] = deque()
                for pf in self._inflight_prefills:
                    if id(pf) in errored:
                        self._deliver_error(pf.req, exc)
                        self._release_inflight_prefill_locked(pf)
                    else:
                        remaining_pf.append(pf)
                self._inflight_prefills = remaining_pf
                self._sync_slot_metrics_locked()
        return True

    def _worker_loop(self) -> None:
        if self.enable_chunked_prefill:
            while self._worker_loop_chunked_iter():
                pass
            return
        while True:
            admit: list[tuple[int, ScheduledRequest]] = []
            decode_list: list[_ActiveSlot] = []

            with self._lock:
                if self._stop and not self._pending and not self._active:
                    return

                # Retire cancelled active requests immediately before touching GPU
                for sid in list(self._active.keys()):
                    slot_obj = self._active[sid]
                    if slot_obj.req.cancel_event.is_set():
                        self._release_slot_locked(sid)

                if not self._active and not self._pending:
                    self._sync_slot_metrics_locked()
                    self._wake.wait(timeout=0.05)
                    continue

                if not self._active and self._pending and self.batch_wait_s > 0.0:
                    deadline = time.perf_counter() + self.batch_wait_s
                    max_deadline = time.perf_counter() + max(self.batch_wait_s, 0.015)
                    prev_pending = len(self._pending)
                    while len(self._pending) < len(self._free_slots):
                        rem = deadline - time.perf_counter()
                        if rem <= 0.0 or self._stop:
                            break
                        self._wake.wait(timeout=rem)
                        if len(self._pending) > prev_pending:
                            prev_pending = len(self._pending)
                            deadline = min(max_deadline, time.perf_counter() + 0.002)

                if self.block_pool is None:
                    while self._pending and self._free_slots:
                        req = self._pending.popleft()
                        if req.cancel_event.is_set():
                            continue
                        sid = heapq.heappop(self._free_slots)
                        if (
                            self.radix_cache is not None
                            and req.allow_prefix_reuse
                            and req.tenant_id
                            and len(req.prompt_ids) > self.block_size
                        ):
                            m_len, cached_kv, _ = self.radix_cache.match_prefix(
                                req.prompt_ids,
                                tenant_id=req.tenant_id,
                                **self.prefix_namespace_kwargs,
                            )
                            m_len = min(
                                m_len,
                                ((len(req.prompt_ids) - 1) // self.block_size) * self.block_size,
                            )
                            if m_len > 0 and cached_kv is not None:
                                req.matched_prefix_tokens = m_len
                                req._pos_offset = m_len
                                req._prefill_ids = req.prompt_ids[m_len:]
                                req._cached_kv = cached_kv
                                if self._telemetry is not None:
                                    self._telemetry["prefix_cache_hits"] = (
                                        int(self._telemetry.get("prefix_cache_hits", 0)) + 1
                                    )
                                    self._telemetry["prefix_cache_saved_tokens"] = (
                                        int(self._telemetry.get("prefix_cache_saved_tokens", 0))
                                        + m_len
                                    )
                            else:
                                if self._telemetry is not None:
                                    self._telemetry["prefix_cache_misses"] = (
                                        int(self._telemetry.get("prefix_cache_misses", 0)) + 1
                                    )
                        admit.append((sid, req))
                else:
                    head_blocked = False
                    new_pending: deque[ScheduledRequest] = deque()
                    while self._pending:
                        req = self._pending.popleft()
                        if req.cancel_event.is_set():
                            continue
                        if not self._free_slots:
                            new_pending.append(req)
                            new_pending.extend(self._pending)
                            self._pending.clear()
                            break
                        if head_blocked:
                            new_pending.append(req)
                            continue
                        ctx_ids = (
                            req.prompt_ids + req._emitted_tokens
                            if req._emitted_tokens
                            else req.prompt_ids
                        )
                        p_len = len(ctx_ids)
                        need_blks = max(
                            1,
                            (p_len + self.block_pool.block_size - 1) // self.block_pool.block_size,
                        )
                        matched_len = 0
                        shared_blks: list[int] = []
                        if (
                            self.prefix_cache is not None
                            and req.allow_prefix_reuse
                            and req.tenant_id
                        ):
                            matched_len, shared_blks = self.prefix_cache.match_blocks(
                                ctx_ids,
                                req_id=req.req_key,
                                tenant_id=req.tenant_id,
                                allow_full_prompt=True,
                                **self.prefix_namespace_kwargs,
                            )
                            if matched_len > 0:
                                self.prefix_hits += 1
                                self.prefix_saved_tokens += matched_len
                            else:
                                self.prefix_misses += 1
                            if self._telemetry is not None:
                                if matched_len > 0:
                                    self._telemetry["prefix_cache_hits"] = (
                                        int(self._telemetry.get("prefix_cache_hits", 0)) + 1
                                    )
                                    self._telemetry["prefix_cache_saved_tokens"] = (
                                        int(self._telemetry.get("prefix_cache_saved_tokens", 0))
                                        + matched_len
                                    )
                                else:
                                    self._telemetry["prefix_cache_misses"] = (
                                        int(self._telemetry.get("prefix_cache_misses", 0)) + 1
                                    )
                        rem_blks = max(0, need_blks - len(shared_blks))
                        try:
                            if rem_blks > 0:
                                self.block_pool.alloc_blocks(req.req_key, rem_blks, zero_init=False)
                        except KVCapacityError:
                            if shared_blks:
                                self.block_pool.free_request_blocks(
                                    req.req_key, record_stream_event=False
                                )
                            if not new_pending and req.bypass_count >= self.max_bypass_count:
                                head_blocked = True
                            new_pending.append(req)
                            continue
                        if req._base_generated == 0:
                            req.matched_prefix_tokens = matched_len
                        if (
                            matched_len == p_len
                            and p_len > 0
                            and self._prefill_accepts_read_only
                            and self._prefill_accepts_pos_offset
                        ):
                            # Fully cached identical prompt: read-only 1-token final pass (0 writes!)
                            req._pos_offset = p_len - 1
                            req._prefill_ids = ctx_ids[-1:]
                            req._read_only_kv = True
                        elif matched_len > 0 and self._prefill_accepts_pos_offset:
                            req._pos_offset = matched_len
                            req._prefill_ids = ctx_ids[matched_len:]
                            req._read_only_kv = False
                        else:
                            req._pos_offset = 0
                            req._prefill_ids = ctx_ids
                            req._read_only_kv = False
                        for skipped_req in new_pending:
                            skipped_req.bypass_count += 1
                        sid = heapq.heappop(self._free_slots)
                        if hasattr(self.runtime, "set_slot_block_table"):
                            self.runtime.set_slot_block_table(
                                sid, self.block_pool.get_request_block_ids(req.req_key)
                            )
                        admit.append((sid, req))
                    self._pending = new_pending

                self._admitting_count = len(admit)
                if admit:
                    self._sync_slot_metrics_locked()
                decode_list = list(self._active.values())

            # 1. Execute prefill for newly admitted requests grouped by (tail_len, pos_offset)
            if admit:
                t_admit = time.perf_counter()
                if self._telemetry is not None:
                    self._telemetry["batches_executed"] += 1
                    self._telemetry["batch_size_sum"] += len(admit)
                    self._telemetry["batch_size_max"] = max(
                        int(self._telemetry["batch_size_max"]), len(admit)
                    )
                    for _, req in admit:
                        wait_ms = (t_admit - req.enqueued_at) * 1000.0
                        self._telemetry["queue_wait_ms_sum"] += wait_ms
                        self._telemetry["queue_wait_ms_max"] = max(
                            float(self._telemetry["queue_wait_ms_max"]), wait_ms
                        )
                        if self.latency_tracker is not None:
                            self.latency_tracker.record(queue_wait_ms=wait_ms)

                by_len: dict[tuple[int, int, bool], list[tuple[int, ScheduledRequest]]] = {}
                for sid, req in admit:
                    p_ids = req._prefill_ids if req._prefill_ids is not None else req.prompt_ids
                    by_len.setdefault(
                        (len(p_ids), int(req._pos_offset), bool(req._read_only_kv)), []
                    ).append((sid, req))

                new_actives: list[_ActiveSlot] = []
                pending_deliver: list[tuple[int, ScheduledRequest, int]] = []
                try:
                    nxt_groups: list[tuple[list[tuple[int, ScheduledRequest]], torch.Tensor]] = []
                    with self._gpu_ctx():
                        for sid, req in admit:
                            if req._cached_kv is not None and req._pos_offset > 0:
                                self._apply_cached_prefix_to_slot(
                                    sid, req._pos_offset, req._cached_kv
                                )
                                req._cached_kv = None
                        for (_, pos_off, read_only_kv), grp in by_len.items():
                            slot_ids = [sid for sid, _ in grp]
                            inp_rows = [
                                (r._prefill_ids if r._prefill_ids is not None else r.prompt_ids)
                                for _, r in grp
                            ]
                            inp_t = torch.tensor(
                                inp_rows,
                                dtype=torch.long,
                                device=self.runtime.device,
                            )
                            if read_only_kv and self._prefill_accepts_read_only:
                                nxt = self.runtime.prefill_into_slots(
                                    slot_ids, inp_t, pos_offset=pos_off, read_only_kv=True
                                )
                            elif pos_off > 0 and self._prefill_accepts_pos_offset:
                                nxt = self.runtime.prefill_into_slots(
                                    slot_ids, inp_t, pos_offset=pos_off
                                )
                            else:
                                nxt = self.runtime.prefill_into_slots(slot_ids, inp_t)
                            nxt_groups.append((grp, nxt.view(len(grp))))
                        if len(nxt_groups) == 1:
                            grp0, t0 = nxt_groups[0]
                            for (sid, req), t_val in zip(grp0, t0.cpu().tolist(), strict=True):
                                pending_deliver.append((sid, req, int(t_val)))
                        elif nxt_groups:
                            all_toks = torch.cat([t for _, t in nxt_groups], dim=0).cpu().tolist()
                            offset = 0
                            for grp, _ in nxt_groups:
                                g_len = len(grp)
                                for (sid, req), t_val in zip(
                                    grp, all_toks[offset : offset + g_len], strict=True
                                ):
                                    pending_deliver.append((sid, req, int(t_val)))
                                offset += g_len
                        if self.block_pool is None:
                            for sid, req, tok0 in pending_deliver:
                                if not req.cancel_event.is_set():
                                    self._insert_prefix_from_slot(sid, req, tok0)

                    t_first_tok = time.perf_counter()
                    deferred_regs: list[tuple[str | int, list[int], str | None]] = []
                    for sid, req, tok0 in pending_deliver:
                        if req.cancel_event.is_set():
                            with self._lock:
                                if hasattr(self.runtime, "clear_slot"):
                                    self.runtime.clear_slot(sid)
                                if self.block_pool is not None:
                                    self.block_pool.free_request_blocks(req.req_key)
                                heapq.heappush(self._free_slots, sid)
                                self._sync_slot_metrics_locked()
                            continue
                        req._first_token_at = t_first_tok
                        if self.latency_tracker is not None:
                            self.latency_tracker.record(
                                ttft_ms=(t_first_tok - req.enqueued_at) * 1000.0
                            )
                        ctx_len = len(req.prompt_ids) + req._base_generated
                        reg_ids = (
                            req.prompt_ids + req._emitted_tokens
                            if req._emitted_tokens
                            else req.prompt_ids
                        )
                        hit_stop = tok0 in req.stop_token_ids
                        if hit_stop:
                            req.finish_reason = "stop"
                        self._deliver_token(req, tok0)
                        total_gen = req._base_generated + 1
                        should_reg = (
                            self.block_pool is not None
                            and not req._read_only_kv
                            and self.prefix_cache is not None
                            and req.allow_prefix_reuse
                            and req.tenant_id
                        )
                        if total_gen >= req.max_tokens or hit_stop:
                            if should_reg:
                                assert self.prefix_cache is not None
                                with self._lock:
                                    self.prefix_cache.register_completed_blocks(
                                        req.req_key,
                                        reg_ids,
                                        tenant_id=req.tenant_id,
                                        include_final_block=True,
                                        **self.prefix_namespace_kwargs,
                                    )
                            self._deliver_done(req)
                            if self.latency_tracker is not None:
                                self.latency_tracker.record(
                                    e2e_ms=(time.perf_counter() - req.enqueued_at) * 1000.0
                                )
                            with self._lock:
                                if hasattr(self.runtime, "clear_slot"):
                                    self.runtime.clear_slot(sid)
                                if self.block_pool is not None:
                                    self.block_pool.free_request_blocks(req.req_key)
                                heapq.heappush(self._free_slots, sid)
                                self._sync_slot_metrics_locked()
                        else:
                            if should_reg:
                                deferred_regs.append((req.req_key, reg_ids, req.tenant_id))
                            new_actives.append(
                                _ActiveSlot(
                                    slot_id=sid,
                                    req=req,
                                    last_tok=tok0,
                                    pos=ctx_len,
                                    generated=total_gen,
                                )
                            )
                    if deferred_regs and self.prefix_cache is not None:
                        with self._lock:
                            for rkey, rids, tid in deferred_regs:
                                self.prefix_cache.register_completed_blocks(
                                    rkey,
                                    rids,
                                    tenant_id=tid,
                                    include_final_block=True,
                                    **self.prefix_namespace_kwargs,
                                )
                    with self._lock:
                        self._admitting_count = 0
                        for slot_obj in new_actives:
                            self._active[slot_obj.slot_id] = slot_obj
                        if new_actives:
                            self._gpu_inputs_dirty = True
                        self._sync_slot_metrics_locked()
                except Exception as exc:
                    with self._lock:
                        self._admitting_count = 0
                        for sid, req in admit:
                            self._deliver_error(req, exc)
                            self._active.pop(sid, None)
                            if hasattr(self.runtime, "clear_slot"):
                                self.runtime.clear_slot(sid)
                            if self.block_pool is not None:
                                self.block_pool.free_request_blocks(req.req_key)
                            if sid not in self._free_slots:
                                heapq.heappush(self._free_slots, sid)
                        self._sync_slot_metrics_locked()
                    continue

            # 2. Execute continuous decode step(s) across all currently active slots
            with self._lock:
                decode_list = []
                for s in list(self._active.values()):
                    if s.req.cancel_event.is_set():
                        self._release_slot_locked(s.slot_id)
                        continue
                    decode_list.append(s)
                if not decode_list:
                    self._sync_slot_metrics_locked()
                    continue
                has_pending = bool(self._pending)

            try:
                use_multi = (
                    not has_pending
                    and len(decode_list) >= self.max_batch_size
                    and not any(s.req.stream for s in decode_list)
                    and not any(s.req.stop_token_ids for s in decode_list)
                    and hasattr(self.runtime, "decode_slots_steps")
                )
                num_steps = 1
                if use_multi:
                    rem_min = min(max(1, s.req.max_tokens - s.generated) for s in decode_list)
                    num_steps = min(32, rem_min)
                    if hasattr(self.runtime, "bucket_len_for_pos"):
                        max_p = max(s.pos for s in decode_list)
                        blen = int(self.runtime.bucket_len_for_pos(max_p))
                        num_steps = min(num_steps, max(1, blen - max_p))

                if self.block_pool is not None:
                    with self._lock:
                        filtered_decode: list[_ActiveSlot] = []
                        can_preempt = len(decode_list) > 1
                        for s in decode_list:
                            if s.req.cancel_event.is_set():
                                self._release_slot_locked(s.slot_id)
                                continue
                            try:
                                added = self.block_pool.ensure_blocks_for_pos(
                                    s.req.req_key,
                                    s.pos + num_steps,
                                    sliding_window=self.sliding_window,
                                    zero_init=False,
                                )
                                if added and hasattr(self.runtime, "set_slot_block_table"):
                                    self.runtime.set_slot_block_table(
                                        s.slot_id,
                                        self.block_pool.get_request_block_ids(s.req.req_key),
                                    )
                            except KVCapacityError as cap_exc:
                                if can_preempt and (
                                    len(filtered_decode) > 0 or len(decode_list) > 1
                                ):
                                    self._release_slot_locked(s.slot_id)
                                    s.req._base_generated = len(s.req._emitted_tokens)
                                    s.req._prefill_ids = None
                                    s.req._pos_offset = 0
                                    s.req._read_only_kv = False
                                    s.req._cached_kv = None
                                    s.req.bypass_count = 0
                                    self._pending.append(s.req)
                                    self._wake.notify_all()
                                    continue
                                self._deliver_error(s.req, cap_exc)
                                self._release_slot_locked(s.slot_id)
                                continue
                            filtered_decode.append(s)
                        decode_list = filtered_decode
                        if not decode_list:
                            self._sync_slot_metrics_locked()
                            continue

                active_sids = [s.slot_id for s in decode_list]
                in_toks = [s.last_tok for s in decode_list]
                in_pos = [s.pos for s in decode_list]

                if self._telemetry is not None:
                    self._telemetry["batches_executed"] += num_steps
                    self._telemetry["batch_size_sum"] += len(active_sids) * num_steps
                    self._telemetry["batch_size_max"] = max(
                        int(self._telemetry["batch_size_max"]), len(active_sids)
                    )

                sync_inputs = self._gpu_inputs_dirty
                self._gpu_inputs_dirty = False
                if num_steps > 1:
                    with self._gpu_ctx():
                        multi_toks = self.runtime.decode_slots_steps(
                            active_sids,
                            in_toks,
                            in_pos,
                            num_steps=num_steps,
                            sync_inputs=sync_inputs,
                        )
                    with self._lock:
                        for slot_obj, tok_seq in zip(decode_list, multi_toks, strict=True):
                            if slot_obj.req.cancel_event.is_set():
                                self._release_slot_locked(slot_obj.slot_id)
                                continue
                            for nxt_tok in tok_seq:
                                slot_obj.last_tok = int(nxt_tok)
                                slot_obj.pos += 1
                                slot_obj.generated += 1
                                hit_stop = int(nxt_tok) in slot_obj.req.stop_token_ids
                                if hit_stop:
                                    slot_obj.req.finish_reason = "stop"
                                self._deliver_token(slot_obj.req, int(nxt_tok))
                                if slot_obj.generated >= slot_obj.req.max_tokens or hit_stop:
                                    self._deliver_done(slot_obj.req)
                                    self._release_slot_locked(slot_obj.slot_id)
                                    break
                        self._sync_slot_metrics_locked()
                else:
                    t_dec_step0 = time.perf_counter()
                    with self._gpu_ctx():
                        try:
                            next_toks = self.runtime.decode_slots_step(
                                active_sids, in_toks, in_pos, sync_inputs=sync_inputs
                            )
                        except TypeError:
                            next_toks = self.runtime.decode_slots_step(active_sids, in_toks, in_pos)
                    step_itl_ms = (time.perf_counter() - t_dec_step0) * 1000.0
                    if self.latency_tracker is not None and decode_list:
                        self.latency_tracker.record(itl_ms=step_itl_ms)
                    with self._lock:
                        for slot_obj, nxt_tok in zip(decode_list, next_toks, strict=True):
                            if slot_obj.req.cancel_event.is_set():
                                self._release_slot_locked(slot_obj.slot_id)
                                continue
                            slot_obj.last_tok = int(nxt_tok)
                            slot_obj.pos += 1
                            slot_obj.generated += 1
                            hit_stop = int(nxt_tok) in slot_obj.req.stop_token_ids
                            if hit_stop:
                                slot_obj.req.finish_reason = "stop"
                            self._deliver_token(slot_obj.req, int(nxt_tok))
                            if slot_obj.generated >= slot_obj.req.max_tokens or hit_stop:
                                self._deliver_done(slot_obj.req)
                                if self.latency_tracker is not None:
                                    self.latency_tracker.record(
                                        e2e_ms=(time.perf_counter() - slot_obj.req.enqueued_at)
                                        * 1000.0
                                    )
                                self._release_slot_locked(slot_obj.slot_id)
                        self._sync_slot_metrics_locked()
            except Exception as exc:
                with self._lock:
                    for slot_obj in decode_list:
                        self._deliver_error(slot_obj.req, exc)
                        self._release_slot_locked(slot_obj.slot_id)
                    self._sync_slot_metrics_locked()
