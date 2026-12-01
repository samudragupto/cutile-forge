"""Phase 29 STOP 1 baseline harness: 7 matched HTTP SSE runs on unmodified v5.0.0 (d14ad846)."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import socket
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import torch
import uvicorn

import cutile_forge
from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app
from cutile_forge.server.app import ChatMessage, _format_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = REPO_ROOT / "phase29"
WORKLOADS_DIR = PHASE29_DIR / "workloads"
BASELINE_DIR = PHASE29_DIR / "baseline_v500"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
EXPECTED_BASE_COMMIT = "d14ad846ba28441a384b4064a9c41a807ab99001"
T_CRIT_DF6 = 2.44691185  # Two-sided 95% Student-t critical value for df = 7 - 1 = 6

TENANT_API_KEYS: dict[str, str] = {
    "sk-shared": "tenant_shared_bench",
    "sk-alpha": "tenant_alpha",
    "sk-beta": "tenant_beta",
    "sk-gamma": "tenant_gamma",
}
KEYS_BY_TENANT: dict[str, str] = {tid: key for key, tid in TENANT_API_KEYS.items()}


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_7(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean_v = sum(vals) / float(n)
    sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / float(max(1, n - 1)))
    se_v = sd_v / math.sqrt(float(n))
    half_ci = T_CRIT_DF6 * se_v
    cv_pct = (sd_v / mean_v * 100.0) if abs(mean_v) > 1e-12 else 0.0
    s_vals = sorted(vals)
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "sd": round(sd_v, 4),
        "cv_pct": round(cv_pct, 4),
        "median": round(_percentile(s_vals, 50.0), 4),
        "min": round(s_vals[0], 4),
        "max": round(s_vals[-1], 4),
        "ci95_low": round(mean_v - half_ci, 4),
        "ci95_high": round(mean_v + half_ci, 4),
    }


@dataclass
class _EnqueuedMeta:
    request_id: str
    bucket: str
    enqueued_at: float
    prompt_len: int
    tail_key: tuple[int, ...]


class _BaselineTraceObserver:
    """Non-intrusive host-side instrumentation wrapper on live scheduler + runtime."""

    def __init__(self, entry: Any) -> None:
        self.entry = entry
        self.sched = entry.scheduler
        self.runtime = entry.runtime
        assert self.sched is not None
        self._trace_t0: float = time.perf_counter()
        self._pending_by_tail: dict[tuple[int, ...], deque[_EnqueuedMeta]] = {}
        self.expected_meta_by_tail: dict[tuple[int, ...], deque[tuple[str, str]]] = {}
        self.queue_waits_ms: dict[str, float] = {}
        self.prefill_windows: list[dict[str, Any]] = []
        self._orig_enqueue = self.sched.enqueue
        self._orig_prefill_into_slots = self.runtime.prefill_into_slots
        self._install()

    def _install(self) -> None:
        orig_enqueue = self._orig_enqueue
        orig_prefill = self._orig_prefill_into_slots
        observer = self

        def _wrapped_enqueue(prompt_ids: list[int], *args: Any, **kwargs: Any) -> Any:
            req = orig_enqueue(prompt_ids, *args, **kwargs)
            t_key = tuple(int(x) for x in prompt_ids[-16:])
            meta_q = observer.expected_meta_by_tail.get(t_key)
            if meta_q:
                req_id, bucket = meta_q.popleft()
            else:
                req_id, bucket = req.req_key, "warmup"
            observer._pending_by_tail.setdefault(t_key, deque()).append(
                _EnqueuedMeta(
                    request_id=req_id,
                    bucket=bucket,
                    enqueued_at=req.enqueued_at,
                    prompt_len=len(prompt_ids),
                    tail_key=t_key,
                )
            )
            return req

        def _wrapped_prefill(
            slot_indices: list[int],
            input_ids: torch.Tensor,
            *args: Any,
            pos_offset: int = 0,
            **kwargs: Any,
        ) -> torch.Tensor:
            t_pre_start = time.perf_counter()
            active_decodes = len(observer.sched._active)
            matched_reqs: list[_EnqueuedMeta] = []
            rows = input_ids.detach().cpu().tolist()
            for row in rows:
                t_key = tuple(int(x) for x in row[-min(16, len(row)) :])
                # Fallback full scan if pos_offset trimmed tail shorter than 16
                q = observer._pending_by_tail.get(t_key)
                if not q:
                    for cand_key, cand_q in observer._pending_by_tail.items():
                        if cand_q and cand_key[-len(t_key) :] == t_key:
                            q = cand_q
                            break
                if q:
                    em = q.popleft()
                    matched_reqs.append(em)
                    observer.queue_waits_ms[em.request_id] = (t_pre_start - em.enqueued_at) * 1000.0

            out = orig_prefill(slot_indices, input_ids, *args, pos_offset=pos_offset, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_pre_end = time.perf_counter()
            for em in matched_reqs:
                observer.prefill_windows.append(
                    {
                        "request_id": em.request_id,
                        "bucket": em.bucket,
                        "prompt_len": em.prompt_len,
                        "pos_offset": int(pos_offset),
                        "prefill_len": int(input_ids.shape[1]),
                        "start_rel_ms": (t_pre_start - observer._trace_t0) * 1000.0,
                        "end_rel_ms": (t_pre_end - observer._trace_t0) * 1000.0,
                        "active_decode_slots_at_start": active_decodes,
                    }
                )
            return out

        self.sched.enqueue = _wrapped_enqueue
        self.runtime.prefill_into_slots = _wrapped_prefill

    def reset_for_run(
        self, workload_reqs: list[dict[str, Any]], eff_tails: dict[str, list[int]]
    ) -> None:
        self._pending_by_tail.clear()
        self.expected_meta_by_tail.clear()
        self.queue_waits_ms.clear()
        self.prefill_windows.clear()
        for r in workload_reqs:
            rid = str(r["request_id"])
            bucket = str(r.get("bucket", "shared"))
            eff_ids = eff_tails[rid]
            t_key = tuple(int(x) for x in eff_ids[-16:])
            self.expected_meta_by_tail.setdefault(t_key, deque()).append((rid, bucket))
        self._trace_t0 = time.perf_counter()


def _verify_unmodified_v500() -> str:
    pkg_file = str(Path(cutile_forge.__file__).resolve())
    expected_prefix = str((REPO_ROOT / "cutile_forge").resolve())
    if not pkg_file.startswith(expected_prefix):
        raise RuntimeError(
            f"Wrong cutile_forge imported: {pkg_file} (expected inside {expected_prefix})"
        )
    diff_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", EXPECTED_BASE_COMMIT, "--", "cutile_forge/"],
        text=True,
    )
    if diff_out.strip():
        raise RuntimeError("cutile_forge/ has uncommitted or post-v5.0.0 modifications!")
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _build_effective_manifest(tok: Any, sp: dict[str, Any], mx: dict[str, Any]) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "model": MODEL_ID,
        "format_prompt_rule": "user: <content>\\nassistant:",
        "shared_prefix_workload": [],
        "mixed_length_trace": [],
    }
    for key, src in (("shared_prefix_workload", sp), ("mixed_length_trace", mx)):
        for r in src["requests"]:
            content = tok.decode(r["prompt_token_ids"], skip_special_tokens=True)
            formatted = _format_prompt([ChatMessage(role="user", content=content)])
            eff_ids = [int(x) for x in tok.encode(formatted, add_special_tokens=True)]
            manifest[key].append(
                {
                    "request_id": r["request_id"],
                    "bucket": r.get("bucket", "shared"),
                    "tenant_id": r["tenant_id"],
                    "arrival_time_ms": r["arrival_time_ms"],
                    "orig_prompt_length": r["prompt_length"],
                    "effective_prompt_length": len(eff_ids),
                    "max_tokens": r["max_tokens"],
                    "content": content,
                    "effective_token_ids": eff_ids,
                }
            )
    return manifest


async def _run_http_sse_trace(
    base_url: str,
    reqs_manifest: list[dict[str, Any]],
    observer: _BaselineTraceObserver,
    *,
    is_warmup: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    eff_map = {r["request_id"]: r["effective_token_ids"] for r in reqs_manifest}
    observer.reset_for_run([] if is_warmup else reqs_manifest, eff_map)
    t0 = observer._trace_t0
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=0)

    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=60.0) as client:

        async def _one(r: dict[str, Any]) -> dict[str, Any]:
            target_s = float(r["arrival_time_ms"]) / 1000.0
            now_rel = time.perf_counter() - t0
            if target_s > now_rel:
                await asyncio.sleep(target_s - now_rel)
            api_key = KEYS_BY_TENANT[r["tenant_id"]]
            t_send = time.perf_counter()
            ttft_ms: float | None = None
            chunk_times_abs: list[float] = []
            comp_tokens = 0
            prompt_tokens = 0
            finish_reason = ""
            err_text = ""
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Connection": "close"},
                json={
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": r["content"]}],
                    "max_tokens": int(r["max_tokens"]),
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as resp:
                status = resp.status_code
                if status != 200:
                    err_text = (await resp.aread()).decode("utf-8", "ignore")
                else:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        obj = json.loads(data_str)
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if delta.get("content") is not None:
                                t_now = time.perf_counter()
                                if ttft_ms is None:
                                    ttft_ms = (t_now - t_send) * 1000.0
                                chunk_times_abs.append(t_now)
                            if choices[0].get("finish_reason"):
                                finish_reason = str(choices[0]["finish_reason"])
                        if obj.get("usage"):
                            comp_tokens = int(obj["usage"]["completion_tokens"])
                            prompt_tokens = int(obj["usage"]["prompt_tokens"])
            t_done = time.perf_counter()
            e2e_ms = (t_done - t_send) * 1000.0
            intervals = [
                (
                    (chunk_times_abs[i - 1] - t0) * 1000.0,
                    (chunk_times_abs[i] - t0) * 1000.0,
                    (chunk_times_abs[i] - chunk_times_abs[i - 1]) * 1000.0,
                )
                for i in range(1, len(chunk_times_abs))
            ]
            return {
                "request_id": r["request_id"],
                "bucket": r["bucket"],
                "tenant_id": r["tenant_id"],
                "status_code": status,
                "error": err_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens or len(chunk_times_abs),
                "send_rel_ms": (t_send - t0) * 1000.0,
                "first_tok_rel_ms": (t_send - t0) * 1000.0 + (ttft_ms or 0.0),
                "done_rel_ms": (t_done - t0) * 1000.0,
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
                "itl_intervals": intervals,
            }

        results = list(await asyncio.gather(*(_one(req) for req in reqs_manifest)))
    wall_s = time.perf_counter() - t0
    return results, wall_s


def _analyze_run(
    run_idx: int,
    workload_name: str,
    res_list: list[dict[str, Any]],
    wall_s: float,
    observer: _BaselineTraceObserver,
    metrics_snap: dict[str, Any],
    peak_alloc_mb: float,
    peak_resv_mb: float,
) -> dict[str, Any]:
    offered = len(res_list)
    completed = [r for r in res_list if r["status_code"] == 200 and r["ttft_ms"] is not None]
    rejected = offered - len(completed)
    total_comp_tokens = sum(int(r["completion_tokens"]) for r in completed)

    ttfts = sorted(float(r["ttft_ms"]) for r in completed)
    all_itls = sorted(iv[2] for r in completed for iv in r["itl_intervals"])

    long_prefills = [w for w in observer.prefill_windows if w["bucket"] == "long"]
    overlapping_itls: list[float] = []
    for r in completed:
        for t_a, t_b, dt in r["itl_intervals"]:
            if any(
                not (t_b < lp["start_rel_ms"] or t_a > lp["end_rel_ms"]) for lp in long_prefills
            ):
                overlapping_itls.append(dt)
    overlapping_itls.sort()

    req_by_id = {r["request_id"]: r for r in completed}
    long_overlap_detail: list[dict[str, Any]] = []
    for lp in long_prefills:
        rid = lp["request_id"]
        lr = req_by_id.get(rid)
        if lr is None:
            continue
        req_level_decoders = [
            sr["request_id"]
            for sr in completed
            if sr["request_id"] != rid
            and sr["first_tok_rel_ms"] < lp["end_rel_ms"]
            and sr["done_rel_ms"] > lp["start_rel_ms"]
        ]
        long_overlap_detail.append(
            {
                "request_id": rid,
                "send_rel_ms": round(lr["send_rel_ms"], 3),
                "prefill_start_rel_ms": round(lp["start_rel_ms"], 3),
                "prefill_end_rel_ms": round(lp["end_rel_ms"], 3),
                "prefill_dur_ms": round(lp["end_rel_ms"] - lp["start_rel_ms"], 3),
                "active_decode_slots_at_prefill_start": int(lp["active_decode_slots_at_start"]),
                "client_overlapping_decoders": len(req_level_decoders),
            }
        )

    # Queue wait overall & by prompt-length group
    all_qwaits = sorted(observer.queue_waits_ms.get(r["request_id"], 0.0) for r in completed)
    qwait_by_bucket: dict[str, dict[str, float]] = {}
    for bkt in sorted({r["bucket"] for r in completed}):
        b_vals = sorted(
            observer.queue_waits_ms.get(r["request_id"], 0.0)
            for r in completed
            if r["bucket"] == bkt
        )
        qwait_by_bucket[bkt] = {
            "count": len(b_vals),
            "p50_ms": round(_percentile(b_vals, 50.0), 4),
            "p99_ms": round(_percentile(b_vals, 99.0), 4),
            "max_ms": round(max(b_vals) if b_vals else 0.0, 4),
        }

    return {
        "run_idx": run_idx,
        "workload": workload_name,
        "offered_requests": offered,
        "completed_requests": len(completed),
        "rejected_or_failed_requests": rejected,
        "success_rate": round(len(completed) / float(max(1, offered)), 6),
        "total_completion_tokens": total_comp_tokens,
        "wall_time_s": round(wall_s, 6),
        "aggregate_throughput_tok_s": round(total_comp_tokens / wall_s, 4),
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 4),
        "ttft_p99_ms": round(_percentile(ttfts, 99.0), 4),
        "active_decode_itl_p50_ms": round(_percentile(all_itls, 50.0), 4),
        "active_decode_itl_p99_ms": round(_percentile(all_itls, 99.0), 4),
        "active_decode_itl_max_ms": round(all_itls[-1] if all_itls else 0.0, 4),
        "overlapping_itl_count": len(overlapping_itls),
        "overlapping_itl_p99_ms": round(_percentile(overlapping_itls, 99.0), 4),
        "queue_wait_overall": {
            "p50_ms": round(_percentile(all_qwaits, 50.0), 4),
            "p99_ms": round(_percentile(all_qwaits, 99.0), 4),
            "max_ms": round(max(all_qwaits) if all_qwaits else 0.0, 4),
        },
        "queue_wait_by_group": qwait_by_bucket,
        "long_prefill_overlaps": long_overlap_detail,
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_resv_mb, 2),
        "prefix_cache_metrics": {
            "hits": int(metrics_snap.get("prefix_cache_hits", 0)),
            "misses": int(metrics_snap.get("prefix_cache_misses", 0)),
            "rejected": int(metrics_snap.get("prefix_cache_rejected", 0)),
            "saved_tokens": int(metrics_snap.get("prefix_cache_saved_tokens", 0)),
            "reuse_enabled": bool(metrics_snap.get("prefix_reuse_enabled", False)),
        },
        "graph_fallback_count": int(getattr(observer.runtime, "graph_fallback_count", 0)),
    }


def _aggregate_mode(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_runs": len(runs),
        "offered_requests_per_run": runs[0]["offered_requests"],
        "completed_requests_total": sum(r["completed_requests"] for r in runs),
        "rejected_requests_total": sum(r["rejected_or_failed_requests"] for r in runs),
        "metrics": {},
    }
    for key in (
        "aggregate_throughput_tok_s",
        "wall_time_s",
        "ttft_p50_ms",
        "ttft_p99_ms",
        "active_decode_itl_p50_ms",
        "active_decode_itl_p99_ms",
        "active_decode_itl_max_ms",
        "overlapping_itl_p99_ms",
        "peak_vram_allocated_mb",
        "peak_vram_reserved_mb",
    ):
        out["metrics"][key] = _summarize_7([float(r[key]) for r in runs])

    out["metrics"]["queue_wait_overall_p50_ms"] = _summarize_7(
        [float(r["queue_wait_overall"]["p50_ms"]) for r in runs]
    )
    out["metrics"]["queue_wait_overall_p99_ms"] = _summarize_7(
        [float(r["queue_wait_overall"]["p99_ms"]) for r in runs]
    )
    out["metrics"]["queue_wait_overall_max_ms"] = _summarize_7(
        [float(r["queue_wait_overall"]["max_ms"]) for r in runs]
    )
    groups = sorted(runs[0]["queue_wait_by_group"].keys())
    out["queue_wait_by_group_summary"] = {
        g: {
            "p50_ms": _summarize_7([float(r["queue_wait_by_group"][g]["p50_ms"]) for r in runs]),
            "p99_ms": _summarize_7([float(r["queue_wait_by_group"][g]["p99_ms"]) for r in runs]),
            "max_ms": _summarize_7([float(r["queue_wait_by_group"][g]["max_ms"]) for r in runs]),
        }
        for g in groups
    }
    return out


def _paired_comparison(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Mode A (`enable_prefix_cache=True`) relative to Mode B (`enable_prefix_cache=False`)."""
    comp: dict[str, Any] = {}
    for metric, higher_is_better in (
        ("aggregate_throughput_tok_s", True),
        ("ttft_p50_ms", False),
        ("ttft_p99_ms", False),
        ("active_decode_itl_p99_ms", False),
        ("peak_vram_allocated_mb", False),
    ):
        pct_deltas = []
        for ra, rb in zip(runs_a, runs_b, strict=True):
            va, vb = float(ra[metric]), float(rb[metric])
            pct_deltas.append((va - vb) / vb * 100.0)
        comp[f"{metric}_pct_delta_pcTrue_vs_pcFalse"] = {
            "higher_is_better": higher_is_better,
            **_summarize_7(pct_deltas),
        }
    return comp


def _run_mode(
    enable_prefix_cache: bool,
    sp_manifest: list[dict[str, Any]],
    mx_manifest: list[dict[str, Any]],
    n_runs: int = 7,
) -> dict[str, Any]:
    _clear_cuda()
    torch.cuda.reset_peak_memory_stats()
    mgr = ModelLifecycleManager(vram_budget_mb=24576.0, target="sm_120", batch_wait_ms=1.5)
    entry = mgr.load_model(
        ModelManifest(
            model_id=MODEL_ID,
            model_path=MODEL_ID,
            runtime_kind="native_fp16",
            max_seq_len=4096,
            max_batch_size=32,
            use_cuda_graph=True,
            kv_dtype="fp16",
            enable_prefix_cache=enable_prefix_cache,
            radix_cache_entries=64,
        )
    )
    app = create_app(
        engine=None,
        model_id=MODEL_ID,
        model_manager=mgr,
        tenant_api_keys=TENANT_API_KEYS,
        enable_prefix_cache=enable_prefix_cache,
        max_batch_size=32,
        max_concurrent_requests=64,
        max_prompt_tokens=4096,
        request_timeout_s=60.0,
    )
    observer = _BaselineTraceObserver(entry)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.01)
    base_url = f"http://127.0.0.1:{port}"

    sp_runs: list[dict[str, Any]] = []
    mx_runs: list[dict[str, Any]] = []
    try:
        # Warmup 1 full pass of both workloads so all CUDA Graphs are captured
        _ = asyncio.run(_run_http_sse_trace(base_url, sp_manifest, observer, is_warmup=True))
        _ = asyncio.run(_run_http_sse_trace(base_url, mx_manifest, observer, is_warmup=True))

        # 7 matched runs for shared_prefix_workload
        for k in range(1, n_runs + 1):
            if entry.radix_cache is not None:
                entry.radix_cache.clear()
            m_before = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            _clear_cuda()
            torch.cuda.reset_peak_memory_stats()
            res_sp, wall_sp = asyncio.run(
                _run_http_sse_trace(base_url, sp_manifest, observer, is_warmup=False)
            )
            m_after = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            delta_m = {
                "prefix_cache_hits": m_after["prefix_cache_hits"] - m_before["prefix_cache_hits"],
                "prefix_cache_misses": m_after["prefix_cache_misses"]
                - m_before["prefix_cache_misses"],
                "prefix_cache_rejected": m_after["prefix_cache_rejected"]
                - m_before["prefix_cache_rejected"],
                "prefix_cache_saved_tokens": m_after["prefix_cache_saved_tokens"]
                - m_before["prefix_cache_saved_tokens"],
                "prefix_reuse_enabled": m_after["prefix_reuse_enabled"],
            }
            peak_alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            peak_resv = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            sp_runs.append(
                _analyze_run(
                    k,
                    "shared_prefix_workload",
                    res_sp,
                    wall_sp,
                    observer,
                    delta_m,
                    peak_alloc,
                    peak_resv,
                )
            )

        # 7 matched runs for mixed_length_trace
        for k in range(1, n_runs + 1):
            if entry.radix_cache is not None:
                entry.radix_cache.clear()
            m_before = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            _clear_cuda()
            torch.cuda.reset_peak_memory_stats()
            res_mx, wall_mx = asyncio.run(
                _run_http_sse_trace(base_url, mx_manifest, observer, is_warmup=False)
            )
            m_after = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            delta_m = {
                "prefix_cache_hits": m_after["prefix_cache_hits"] - m_before["prefix_cache_hits"],
                "prefix_cache_misses": m_after["prefix_cache_misses"]
                - m_before["prefix_cache_misses"],
                "prefix_cache_rejected": m_after["prefix_cache_rejected"]
                - m_before["prefix_cache_rejected"],
                "prefix_cache_saved_tokens": m_after["prefix_cache_saved_tokens"]
                - m_before["prefix_cache_saved_tokens"],
                "prefix_reuse_enabled": m_after["prefix_reuse_enabled"],
            }
            peak_alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            peak_resv = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            mx_runs.append(
                _analyze_run(
                    k,
                    "mixed_length_trace",
                    res_mx,
                    wall_mx,
                    observer,
                    delta_m,
                    peak_alloc,
                    peak_resv,
                )
            )
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    return {
        "enable_prefix_cache": enable_prefix_cache,
        "shared_prefix_workload": {
            "runs": sp_runs,
            "summary": _aggregate_mode(sp_runs),
        },
        "mixed_length_trace": {
            "runs": mx_runs,
            "summary": _aggregate_mode(mx_runs),
        },
    }


def main() -> None:
    import threading

    globals()["threading"] = threading
    head_sha = _verify_unmodified_v500()
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    sp = json.loads((WORKLOADS_DIR / "shared_prefix_workload.json").read_text(encoding="utf-8"))
    mx = json.loads((WORKLOADS_DIR / "mixed_length_trace.json").read_text(encoding="utf-8"))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eff_manifest = _build_effective_manifest(tok, sp, mx)
    (BASELINE_DIR / "effective_http_workloads_manifest.json").write_text(
        json.dumps(eff_manifest, indent=2), encoding="utf-8"
    )

    sp_manifest = eff_manifest["shared_prefix_workload"]
    mx_manifest = eff_manifest["mixed_length_trace"]

    main_baseline = _run_mode(True, sp_manifest, mx_manifest, n_runs=7)
    control_disabled = _run_mode(False, sp_manifest, mx_manifest, n_runs=7)

    report = {
        "phase": "phase29_stop1_v500_baseline",
        "base_commit_sha": EXPECTED_BASE_COMMIT,
        "head_commit_sha": head_sha,
        "cutile_forge_diff_lines": 0,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": MODEL_ID,
        "serving_config": {
            "runtime_kind": "native_fp16",
            "kv_dtype": "fp16",
            "max_seq_len": 4096,
            "max_batch_size": 32,
            "batch_wait_ms": 1.5,
            "use_cuda_graph": True,
            "tenant_api_keys_configured": sorted(TENANT_API_KEYS.values()),
            "http_stream": True,
            "http_connection_policy": "Connection: close (max_keepalive_connections=0)",
        },
        "main_baseline_prefix_enabled": main_baseline,
        "control_prefix_disabled": control_disabled,
        "paired_delta_pcTrue_vs_pcFalse": {
            "shared_prefix_workload": _paired_comparison(
                main_baseline["shared_prefix_workload"]["runs"],
                control_disabled["shared_prefix_workload"]["runs"],
            ),
            "mixed_length_trace": _paired_comparison(
                main_baseline["mixed_length_trace"]["runs"],
                control_disabled["mixed_length_trace"]["runs"],
            ),
        },
    }
    out_path = BASELINE_DIR / "v500_http_baseline_7runs.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote:", out_path)
    print(
        "Main baseline SP summary:",
        json.dumps(main_baseline["shared_prefix_workload"]["summary"]["metrics"], indent=2),
    )
    print(
        "Main baseline MX summary:",
        json.dumps(main_baseline["mixed_length_trace"]["summary"]["metrics"], indent=2),
    )
    print(
        "Control SP summary:",
        json.dumps(control_disabled["shared_prefix_workload"]["summary"]["metrics"], indent=2),
    )
    print(
        "Control MX summary:",
        json.dumps(control_disabled["mixed_length_trace"]["summary"]["metrics"], indent=2),
    )


if __name__ == "__main__":
    import threading

    main()
