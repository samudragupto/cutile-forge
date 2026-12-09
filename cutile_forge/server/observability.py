"""Structured privacy-safe observability, latency histograms, and Prometheus exposition."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from typing import Any

import numpy as np

logger = logging.getLogger("cutile_forge.server.audit")

_ALLOWED_AUDIT_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp_utc",
        "event",
        "request_id",
        "model",
        "revision",
        "tenant_id",
        "status_code",
        "prompt_tokens",
        "completion_tokens",
        "prefix_cached_tokens",
        "queue_wait_ms",
        "ttft_ms",
        "e2e_ms",
        "finish_reason",
        "stream",
        "error_type",
    }
)


class LatencyTracker:
    """Bounded lock-safe tracker for request wait, TTFT, and per-token latency percentiles."""

    def __init__(self, max_samples: int = 4096) -> None:
        self._lock = threading.Lock()
        self.queue_wait_ms: deque[float] = deque(maxlen=max_samples)
        self.ttft_ms: deque[float] = deque(maxlen=max_samples)
        self.itl_ms: deque[float] = deque(maxlen=max_samples)
        self.e2e_ms: deque[float] = deque(maxlen=max_samples)

    def record(
        self,
        *,
        queue_wait_ms: float | None = None,
        ttft_ms: float | None = None,
        itl_ms: float | None = None,
        e2e_ms: float | None = None,
    ) -> None:
        with self._lock:
            if queue_wait_ms is not None:
                self.queue_wait_ms.append(float(queue_wait_ms))
            if ttft_ms is not None:
                self.ttft_ms.append(float(ttft_ms))
            if itl_ms is not None:
                self.itl_ms.append(float(itl_ms))
            if e2e_ms is not None:
                self.e2e_ms.append(float(e2e_ms))

    def summary(self) -> dict[str, dict[str, float]]:
        with self._lock:
            out: dict[str, dict[str, float]] = {}
            for name, dq in (
                ("queue_wait_ms", self.queue_wait_ms),
                ("ttft_ms", self.ttft_ms),
                ("itl_ms", self.itl_ms),
                ("e2e_ms", self.e2e_ms),
            ):
                if not dq:
                    out[name] = {"count": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
                else:
                    arr = np.fromiter(dq, dtype=np.float64)
                    out[name] = {
                        "count": float(arr.size),
                        "p50": round(float(np.percentile(arr, 50)), 3),
                        "p95": round(float(np.percentile(arr, 95)), 3),
                        "p99": round(float(np.percentile(arr, 99)), 3),
                    }
            return out


class StructuredAuditLogger:
    """Structured JSON-lines audit logger storing strictly allowlisted non-PII fields."""

    def __init__(self, enabled: bool = False, max_recent: int = 512) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=max_recent)

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Emit an allowlisted audit record; drops any prompts, text, or credentials."""
        record: dict[str, Any] = {
            "timestamp_utc": round(time.time(), 6),
            "event": str(event),
        }
        for k, v in fields.items():
            if k in _ALLOWED_AUDIT_FIELDS and v is not None:
                if isinstance(v, float):
                    record[k] = round(v, 4)
                else:
                    record[k] = v
        with self._lock:
            self._recent.append(record)
        if self.enabled:
            logger.info("%s", json.dumps(record, sort_keys=True))
        return record

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        return items[-max(1, int(limit)) :]

    def dump_jsonl(self) -> str:
        with self._lock:
            return "\n".join(json.dumps(r, sort_keys=True) for r in self._recent)


def format_prometheus_metrics(metrics: dict[str, Any]) -> str:
    """Format server telemetry dict into Prometheus text exposition lines."""
    lines: list[str] = []
    gauges_or_counters = (
        ("requests_total", "counter"),
        ("requests_inflight", "gauge"),
        ("requests_succeeded", "counter"),
        ("errors_total", "counter"),
        ("client_disconnects_total", "counter"),
        ("tokens_generated_total", "counter"),
        ("batches_executed", "counter"),
        ("batch_size_sum", "counter"),
        ("batch_size_max", "gauge"),
        ("queue_wait_ms_sum", "counter"),
        ("queue_wait_ms_max", "gauge"),
        ("active_kv_slots", "gauge"),
        ("free_kv_slots", "gauge"),
        ("prefix_cache_hits", "counter"),
        ("prefix_cache_misses", "counter"),
        ("prefix_cache_rejected", "counter"),
        ("prefix_cache_saved_tokens", "counter"),
        ("prefix_blocks_shared", "counter"),
        ("prefix_cached_blocks", "gauge"),
        ("kv_copy_count", "counter"),
        ("kv_cow_events", "counter"),
        ("kv_cow_block_copies", "counter"),
        ("prefix_bytes_saved", "counter"),
        ("prefix_index_overhead_bytes", "gauge"),
        ("prefix_index_bytes_per_cached_block", "gauge"),
        ("prefix_cpython_index_overhead_bytes", "gauge"),
        ("prefix_cpython_index_bytes_per_cached_block", "gauge"),
        ("shared_page_mutation_bytes", "counter"),
        ("double_cache_advance_count", "counter"),
        ("prefill_chunk_size", "gauge"),
        ("max_num_batched_tokens", "gauge"),
        ("prefill_chunks_executed", "counter"),
        ("prefill_tokens_chunked", "counter"),
        ("decode_first_interleaves", "counter"),
        ("peak_vram_allocated_mb", "gauge"),
        ("peak_vram_reserved_mb", "gauge"),
        ("current_vram_allocated_mb", "gauge"),
        ("host_rss_mb", "gauge"),
        ("kv_blocks_used", "gauge"),
        ("kv_blocks_total", "gauge"),
        ("kv_evictions_total", "counter"),
    )
    for key, mtype in gauges_or_counters:
        if key not in metrics:
            continue
        val = metrics[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            pname = f"cutile_forge_{key}"
            lines.append(f"# TYPE {pname} {mtype}")
            lines.append(f"{pname} {val}")
    latency = metrics.get("latency")
    if isinstance(latency, dict):
        for bucket_name, stats in latency.items():
            if not isinstance(stats, dict):
                continue
            for stat_k in ("p50", "p95", "p99"):
                sval = stats.get(stat_k)
                if isinstance(sval, (int, float)) and not isinstance(sval, bool):
                    pname = f"cutile_forge_{bucket_name}_{stat_k}"
                    lines.append(f"# TYPE {pname} gauge")
                    lines.append(f"{pname} {sval}")
    return "\n".join(lines) + "\n"
