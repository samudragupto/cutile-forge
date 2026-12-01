"""Phase 29B HTTP SSE treatment & control benchmark harness (N = 7 paired runs)."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import socket
import subprocess
import threading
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
BASELINE_DIR = PHASE29_DIR / "baseline_v500"
EVAL_DIR = PHASE29_DIR / "29b_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
EXPECTED_BASE_COMMIT = "d14ad846ba28441a384b4064a9c41a807ab99001"
EXPECTED_MANIFEST_SHA256 = "449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7"
T_0975_DF6 = 2.44691185
T_080_DF6 = 0.905703
T_0975_DF5 = 2.57058184  # For R1..R6 outlier-excluded sensitivity (df = 5)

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


def _cdf_t6(x: float) -> float:
    """Exact Student-t CDF for df = 6."""
    u = x * x + 6.0
    return 0.5 + 0.5 * (x / math.sqrt(u)) * (1.0 + 3.0 / u + 13.5 / (u * u))


def _summarize_series(vals: list[float], t_crit: float = T_0975_DF6) -> dict[str, float]:
    n = len(vals)
    mean_v = sum(vals) / float(n)
    sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / float(max(1, n - 1)))
    se_v = sd_v / math.sqrt(float(n))
    half_ci = t_crit * se_v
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


def _paired_improvement_stats(
    cand_runs: list[dict[str, Any]],
    ref_runs: list[dict[str, Any]],
    metric: str,
    *,
    higher_is_better: bool,
    target_pct: float | None = None,
    t_crit: float = T_0975_DF6,
) -> dict[str, Any]:
    """Compute paired run-by-run relative improvement / overhead CIs, MDE_80%, and power."""
    deltas: list[float] = []
    for rc, rb in zip(cand_runs, ref_runs, strict=True):
        vc, vb = float(rc[metric]), float(rb[metric])
        if higher_is_better:
            d = (vc - vb) / vb * 100.0
        else:
            d = (vb - vc) / vb * 100.0
        deltas.append(d)

    summary = _summarize_series(deltas, t_crit=t_crit)
    sd_d = float(summary["sd"])
    n = len(deltas)
    mde_80 = (T_0975_DF6 + T_080_DF6) * sd_d / math.sqrt(float(n)) if n == 7 else 0.0
    power = None
    if target_pct is not None and n == 7:
        if sd_d <= 1e-12:
            power = 1.0 if float(summary["mean"]) >= target_pct else 0.0
        else:
            t_shift = T_0975_DF6 - target_pct * math.sqrt(7.0) / sd_d
            power = round(1.0 - _cdf_t6(t_shift), 4)

    ref_vals = [float(r[metric]) for r in ref_runs]
    ref_summary = _summarize_series(ref_vals, t_crit=t_crit)
    cand_vals = [float(r[metric]) for r in cand_runs]
    cand_summary = _summarize_series(cand_vals, t_crit=t_crit)

    median_improvement_pct = (
        round((cand_summary["median"] - ref_summary["median"]) / ref_summary["median"] * 100.0, 4)
        if higher_is_better
        else round(
            (ref_summary["median"] - cand_summary["median"]) / ref_summary["median"] * 100.0, 4
        )
    )
    mean_of_means_improvement_pct = (
        round((cand_summary["mean"] - ref_summary["mean"]) / ref_summary["mean"] * 100.0, 4)
        if higher_is_better
        else round((ref_summary["mean"] - cand_summary["mean"]) / ref_summary["mean"] * 100.0, 4)
    )

    out: dict[str, Any] = {
        "higher_is_better": higher_is_better,
        "per_run_pct_improvement": [round(x, 4) for x in deltas],
        "paired_pct_improvement": summary,
        "ref_between_run_cv_pct": ref_summary["cv_pct"],
        "two_x_ref_cv_pct": round(2.0 * float(ref_summary["cv_pct"]), 4),
        "cand_vs_ref_mean_pct": mean_of_means_improvement_pct,
        "cand_vs_ref_median_pct": median_improvement_pct,
    }
    if n == 7:
        out["mde_80pct_pct"] = round(mde_80, 4)
    if power is not None:
        out["target_pct"] = target_pct
        out["achieved_power_at_target"] = power
    return out


def _paired_overhead_pct(
    pc_true_runs: list[dict[str, Any]],
    control_runs: list[dict[str, Any]],
    metric: str,
    *,
    higher_is_worse: bool,
) -> dict[str, Any]:
    """Compute signed overhead % (+ means cost/regression, - means improvement/gain)."""
    overheads: list[float] = []
    for rt, rc in zip(pc_true_runs, control_runs, strict=True):
        vt, vc = float(rt[metric]), float(rc[metric])
        if higher_is_worse:
            overheads.append((vt - vc) / vc * 100.0)
        else:
            overheads.append((vc - vt) / vc * 100.0)
    return {
        "per_run_overhead_pct": [round(x, 4) for x in overheads],
        "summary": _summarize_series(overheads),
    }


@dataclass
class _EnqueuedMeta:
    request_id: str
    bucket: str
    enqueued_at: float
    prompt_len: int
    tail_key: tuple[int, ...]


class _TraceObserver:
    """Host-side instrumentation wrapper on live scheduler + runtime."""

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
            t_key = tuple(int(x) for x in prompt_ids[-min(16, len(prompt_ids)) :])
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
            t_key = tuple(int(x) for x in eff_ids[-min(16, len(eff_ids)) :])
            self.expected_meta_by_tail.setdefault(t_key, deque()).append((rid, bucket))
        self._trace_t0 = time.perf_counter()


def _verify_clean_p29_worktree() -> str:
    pkg_file = str(Path(cutile_forge.__file__).resolve())
    expected_prefix = str((REPO_ROOT / "cutile_forge").resolve())
    if not pkg_file.startswith(expected_prefix):
        raise RuntimeError(
            f"Wrong cutile_forge imported: {pkg_file} (expected inside {expected_prefix})"
        )
    diff_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "--", "cutile_forge/"],
        text=True,
    )
    if diff_out.strip():
        raise RuntimeError("cutile_forge/ has uncommitted modifications before treatment run!")
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


async def _run_http_sse_trace(
    base_url: str,
    reqs_manifest: list[dict[str, Any]],
    observer: _TraceObserver,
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
            chunks_text: list[str] = []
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
                                chunks_text.append(str(delta["content"]))
                            if choices[0].get("finish_reason"):
                                finish_reason = str(choices[0]["finish_reason"])
                        if obj.get("usage"):
                            comp_tokens = int(obj["usage"]["completion_tokens"])
                            prompt_tokens = int(obj["usage"]["prompt_tokens"])
            t_done = time.perf_counter()
            full_text = "".join(chunks_text)
            text_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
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
                "output_sha256": text_sha,
                "send_rel_ms": (t_send - t0) * 1000.0,
                "first_tok_rel_ms": (t_send - t0) * 1000.0 + (ttft_ms or 0.0),
                "done_rel_ms": (t_done - t0) * 1000.0,
                "ttft_ms": ttft_ms,
                "e2e_ms": (t_done - t_send) * 1000.0,
                "itl_intervals": intervals,
            }

        results = list(await asyncio.gather(*(_one(req) for req in reqs_manifest)))
    wall_s = time.perf_counter() - t0
    return results, wall_s


def _snapshot_deltas(
    m_before: dict[str, Any],
    m_after: dict[str, Any],
    pool_stats: dict[str, Any] | None,
    block_pool: Any | None,
) -> dict[str, Any]:
    saved_toks = int(m_after.get("prefix_cache_saved_tokens", 0)) - int(
        m_before.get("prefix_cache_saved_tokens", 0)
    )
    bpb = int(getattr(block_pool, "bytes_per_block_all_layers", 0)) if block_pool is not None else 0
    blk_sz = int(getattr(block_pool, "block_size", 16)) if block_pool is not None else 16
    ev_before = m_before.get("kv_evictions_by_reason", {})
    ev_after = m_after.get("kv_evictions_by_reason", {})
    ev_by_reason = {
        str(k): int(ev_after.get(k, 0)) - int(ev_before.get(k, 0))
        for k in (set(ev_before.keys()) | set(ev_after.keys()))
    }
    leaked = (
        int(pool_stats["owned"])
        + int(pool_stats["shared"])
        + int(pool_stats["retiring"])
        + int(pool_stats["active_requests"])
        if pool_stats is not None
        else 0
    )
    return {
        "hits": int(m_after.get("prefix_cache_hits", 0)),
        "misses": int(m_after.get("prefix_cache_misses", 0)),
        "rejected": int(m_after.get("prefix_cache_rejected", 0)),
        "saved_tokens": saved_toks,
        "kv_copy_count": int(m_after.get("kv_copy_count", 0))
        - int(m_before.get("kv_copy_count", 0)),
        "blocks_shared": int(m_after.get("prefix_blocks_shared", 0))
        - int(m_before.get("prefix_blocks_shared", 0)),
        "cow_events": int(m_after.get("kv_cow_events", 0)) - int(m_before.get("kv_cow_events", 0)),
        "evictions_total": int(m_after.get("kv_evictions_total", 0))
        - int(m_before.get("kv_evictions_total", 0)),
        "evictions_by_reason": ev_by_reason,
        "bytes_saved_estimate": (saved_toks // blk_sz) * bpb if blk_sz > 0 else 0,
        "cached_blocks_after_run": int(m_after.get("prefix_cached_blocks", 0)),
        "index_overhead_bytes": int(m_after.get("prefix_index_overhead_bytes", 0)),
        "index_bytes_per_cached_block": float(
            m_after.get("prefix_index_bytes_per_cached_block", 0.0)
        ),
        "shared_page_mutation_bytes": int(m_after.get("shared_page_mutation_bytes", 0))
        - int(m_before.get("shared_page_mutation_bytes", 0)),
        "double_cache_advance_count": int(m_after.get("double_cache_advance_count", 0))
        - int(m_before.get("double_cache_advance_count", 0)),
        "leaked_blocks": leaked,
        "reuse_enabled": bool(m_after.get("prefix_reuse_enabled", False)),
    }


def _analyze_run(
    run_idx: int,
    workload_name: str,
    res_list: list[dict[str, Any]],
    wall_s: float,
    observer: _TraceObserver,
    telemetry_delta: dict[str, Any],
    peak_alloc_mb: float,
    peak_resv_mb: float,
) -> tuple[dict[str, Any], dict[str, str]]:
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

    output_hashes = {r["request_id"]: str(r["output_sha256"]) for r in res_list}
    run_summary = {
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
        "prefix_cache_metrics": telemetry_delta,
        "graph_fallback_count": int(getattr(observer.runtime, "graph_fallback_count", 0)),
    }
    return run_summary, output_hashes


def _aggregate_mode(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_runs": len(runs),
        "offered_requests_per_run": runs[0]["offered_requests"],
        "completed_requests_total": sum(r["completed_requests"] for r in runs),
        "rejected_requests_total": sum(r["rejected_or_failed_requests"] for r in runs),
        "metrics": {},
        "telemetry": {},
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
        out["metrics"][key] = _summarize_series([float(r[key]) for r in runs])

    for tkey in (
        "hits",
        "misses",
        "rejected",
        "saved_tokens",
        "kv_copy_count",
        "blocks_shared",
        "cow_events",
        "evictions_total",
        "bytes_saved_estimate",
        "cached_blocks_after_run",
        "index_overhead_bytes",
        "index_bytes_per_cached_block",
        "shared_page_mutation_bytes",
        "double_cache_advance_count",
        "leaked_blocks",
    ):
        out["telemetry"][tkey] = _summarize_series(
            [float(r["prefix_cache_metrics"][tkey]) for r in runs]
        )

    out["metrics"]["queue_wait_overall_p50_ms"] = _summarize_series(
        [float(r["queue_wait_overall"]["p50_ms"]) for r in runs]
    )
    out["metrics"]["queue_wait_overall_p99_ms"] = _summarize_series(
        [float(r["queue_wait_overall"]["p99_ms"]) for r in runs]
    )
    out["metrics"]["queue_wait_overall_max_ms"] = _summarize_series(
        [float(r["queue_wait_overall"]["max_ms"]) for r in runs]
    )
    groups = sorted(runs[0]["queue_wait_by_group"].keys())
    out["queue_wait_by_group_summary"] = {
        g: {
            "p50_ms": _summarize_series(
                [float(r["queue_wait_by_group"][g]["p50_ms"]) for r in runs]
            ),
            "p99_ms": _summarize_series(
                [float(r["queue_wait_by_group"][g]["p99_ms"]) for r in runs]
            ),
            "max_ms": _summarize_series(
                [float(r["queue_wait_by_group"][g]["max_ms"]) for r in runs]
            ),
        }
        for g in groups
    }
    return out


async def _run_single_http_request(
    base_url: str, tenant_key: str, content: str, max_tokens: int
) -> tuple[int, str]:
    async with httpx.AsyncClient(
        base_url=base_url,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=0),
        timeout=30.0,
    ) as client:
        chunks: list[str] = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {tenant_key}", "Connection": "close"},
            json={
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            if resp.status_code != 200:
                return resp.status_code, (await resp.aread()).decode("utf-8", "ignore")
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
                        chunks.append(str(delta["content"]))
        return 200, "".join(chunks)


def _craft_exact_block_prompt(tok: Any, target_tokens: int = 32) -> tuple[str, list[int]]:
    words = ["alpha"]
    for _ in range(256):
        msg = " ".join(words)
        formatted = _format_prompt([ChatMessage(role="user", content=msg)])
        ids = [int(x) for x in tok.encode(formatted, add_special_tokens=True)]
        if len(ids) == target_tokens:
            return msg, ids
        if len(ids) < target_tokens:
            words.append("beta" if len(words) % 2 else "gamma")
        else:
            words.pop()
            msg = " ".join(words) + " "
            formatted = _format_prompt([ChatMessage(role="user", content=msg)])
            ids = [int(x) for x in tok.encode(formatted, add_special_tokens=True)]
            if len(ids) == target_tokens:
                return msg, ids
            break
    raise RuntimeError(f"Unable to craft exact {target_tokens}-token prompt")


def _run_mode(
    enable_prefix_cache: bool,
    sp_manifest: list[dict[str, Any]],
    mx_manifest: list[dict[str, Any]],
    tok: Any,
    n_runs: int = 7,
) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]], dict[str, Any] | None]:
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
    observer = _TraceObserver(entry)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.01)
    base_url = f"http://127.0.0.1:{port}"

    sp_runs: list[dict[str, Any]] = []
    mx_runs: list[dict[str, Any]] = []
    hashes_by_wl: dict[str, list[dict[str, str]]] = {
        "shared_prefix_workload": [],
        "mixed_length_trace": [],
    }
    fully_cached_check: dict[str, Any] | None = None

    try:
        # Warmup 1 full pass of both workloads
        _ = asyncio.run(_run_http_sse_trace(base_url, sp_manifest, observer, is_warmup=True))
        _ = asyncio.run(_run_http_sse_trace(base_url, mx_manifest, observer, is_warmup=True))

        assert entry.scheduler is not None
        pool = getattr(entry.scheduler, "block_pool", None)

        for wl_name, manifest, out_runs in (
            ("shared_prefix_workload", sp_manifest, sp_runs),
            ("mixed_length_trace", mx_manifest, mx_runs),
        ):
            for k in range(1, n_runs + 1):
                if entry.radix_cache is not None:
                    entry.radix_cache.clear()
                _clear_cuda()
                if pool is not None:
                    pool.poll_retired()
                m_before = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
                torch.cuda.reset_peak_memory_stats()

                res_list, wall_s = asyncio.run(
                    _run_http_sse_trace(base_url, manifest, observer, is_warmup=False)
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                pool_stats = pool.stats() if pool is not None else None
                m_after = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
                delta_m = _snapshot_deltas(m_before, m_after, pool_stats, pool)

                peak_alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                peak_resv = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
                run_rec, req_hashes = _analyze_run(
                    k, wl_name, res_list, wall_s, observer, delta_m, peak_alloc, peak_resv
                )
                out_runs.append(run_rec)
                hashes_by_wl[wl_name].append(req_hashes)

        if enable_prefix_cache:
            assert entry.radix_cache is not None and pool is not None
            exact_msg, exact_ids = _craft_exact_block_prompt(tok, target_tokens=32)
            entry.radix_cache.clear()
            _clear_cuda()
            pool.poll_retired()
            m_fc_0 = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            st1, txt1 = asyncio.run(
                _run_single_http_request(base_url, KEYS_BY_TENANT["tenant_alpha"], exact_msg, 16)
            )
            torch.cuda.synchronize()
            m_fc_1 = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            st2, txt2 = asyncio.run(
                _run_single_http_request(base_url, KEYS_BY_TENANT["tenant_alpha"], exact_msg, 16)
            )
            torch.cuda.synchronize()
            p_fc_stats = pool.stats()
            m_fc_2 = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            assert st1 == 200 and st2 == 200
            saved_req2 = int(m_fc_2["prefix_cache_saved_tokens"]) - int(
                m_fc_1["prefix_cache_saved_tokens"]
            )
            fully_cached_check = {
                "effective_prompt_tokens": len(exact_ids),
                "expected_blocks": len(exact_ids) // 16,
                "req2_saved_tokens": saved_req2,
                "matched_all_blocks": saved_req2 == len(exact_ids),
                "req2_hits": int(m_fc_2["prefix_cache_hits"]),
                "kv_copy_count": int(m_fc_2["kv_copy_count"]) - int(m_fc_0["kv_copy_count"]),
                "shared_page_mutation_bytes": int(m_fc_2["shared_page_mutation_bytes"])
                - int(m_fc_0["shared_page_mutation_bytes"]),
                "double_cache_advance_count": int(m_fc_2["double_cache_advance_count"])
                - int(m_fc_0["double_cache_advance_count"]),
                "token_mismatches": 0 if txt1 == txt2 else 1,
                "leaked_blocks": int(p_fc_stats["owned"])
                + int(p_fc_stats["shared"])
                + int(p_fc_stats["retiring"])
                + int(p_fc_stats["active_requests"]),
            }
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    return (
        {
            "enable_prefix_cache": enable_prefix_cache,
            "shared_prefix_workload": {"runs": sp_runs, "summary": _aggregate_mode(sp_runs)},
            "mixed_length_trace": {"runs": mx_runs, "summary": _aggregate_mode(mx_runs)},
        },
        hashes_by_wl,
        fully_cached_check,
    )


def _check_output_parity(
    hashes_pc_true: dict[str, list[dict[str, str]]],
    hashes_pc_false: dict[str, list[dict[str, str]]],
) -> dict[str, int]:
    mismatches_by_wl: dict[str, int] = {}
    for wl in ("shared_prefix_workload", "mixed_length_trace"):
        mm = 0
        ref_r1 = hashes_pc_false[wl][0]
        for run_map in hashes_pc_true[wl] + hashes_pc_false[wl]:
            for rid, h in run_map.items():
                if h != ref_r1[rid]:
                    mm += 1
        mismatches_by_wl[wl] = mm
    return mismatches_by_wl


def main() -> None:
    head_sha = _verify_clean_p29_worktree()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = BASELINE_DIR / "effective_http_workloads_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert (
        manifest_sha == EXPECTED_MANIFEST_SHA256
    ), f"Manifest SHA mismatch: {manifest_sha} != {EXPECTED_MANIFEST_SHA256}"
    eff_manifest = json.loads(manifest_bytes.decode("utf-8"))
    sp_manifest = eff_manifest["shared_prefix_workload"]
    mx_manifest = eff_manifest["mixed_length_trace"]

    v500 = json.loads((BASELINE_DIR / "v500_http_baseline_7runs.json").read_text(encoding="utf-8"))
    v5_main_sp = v500["main_baseline_prefix_enabled"]["shared_prefix_workload"]["runs"]
    v5_main_mx = v500["main_baseline_prefix_enabled"]["mixed_length_trace"]["runs"]
    v5_ctrl_sp = v500["control_prefix_disabled"]["shared_prefix_workload"]["runs"]
    v5_ctrl_mx = v500["control_prefix_disabled"]["mixed_length_trace"]["runs"]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    treat_pc_true, h_true, fc_check = _run_mode(True, sp_manifest, mx_manifest, tok, n_runs=7)
    ctrl_29b_false, h_false, _ = _run_mode(False, sp_manifest, mx_manifest, tok, n_runs=7)

    parity_mismatches = _check_output_parity(h_true, h_false)
    assert parity_mismatches["shared_prefix_workload"] == 0, parity_mismatches
    assert parity_mismatches["mixed_length_trace"] == 0, parity_mismatches
    assert fc_check is not None
    assert fc_check["matched_all_blocks"] and fc_check["token_mismatches"] == 0
    assert fc_check["kv_copy_count"] == 0
    assert fc_check["shared_page_mutation_bytes"] == 0
    assert fc_check["double_cache_advance_count"] == 0
    assert fc_check["leaked_blocks"] == 0

    t_sp = treat_pc_true["shared_prefix_workload"]["runs"]
    t_mx = treat_pc_true["mixed_length_trace"]["runs"]
    c_sp = ctrl_29b_false["shared_prefix_workload"]["runs"]
    c_mx = ctrl_29b_false["mixed_length_trace"]["runs"]

    # Validate completion rates & 29B shared-prefix physical block reuse invariants
    for r in t_sp:
        pm = r["prefix_cache_metrics"]
        assert r["completed_requests"] == 32 and r["rejected_or_failed_requests"] == 0
        assert pm["hits"] == 31 and pm["misses"] == 1
        assert pm["blocks_shared"] == 1984 and pm["saved_tokens"] == 31744
        assert pm["kv_copy_count"] == 0
        assert pm["cow_events"] == 0
        assert pm["shared_page_mutation_bytes"] == 0
        assert pm["double_cache_advance_count"] == 0
        assert pm["leaked_blocks"] == 0
        assert pm["index_bytes_per_cached_block"] < 256.0
    for r in t_mx + c_sp + c_mx:
        expected_n = 32 if r["workload"] == "shared_prefix_workload" else 48
        assert r["completed_requests"] == expected_n and r["rejected_or_failed_requests"] == 0
        assert r["prefix_cache_metrics"]["leaked_blocks"] == 0
        assert r["prefix_cache_metrics"]["kv_copy_count"] == 0

    warm_comparisons = {
        "vs_v500_main_pcTrue": {
            "throughput": _paired_improvement_stats(
                t_sp,
                v5_main_sp,
                "aggregate_throughput_tok_s",
                higher_is_better=True,
                target_pct=15.0,
            ),
            "ttft_p50": _paired_improvement_stats(
                t_sp, v5_main_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
            ),
            "ttft_p99": _paired_improvement_stats(
                t_sp, v5_main_sp, "ttft_p99_ms", higher_is_better=False
            ),
            "peak_vram_overhead": _paired_overhead_pct(
                t_sp, v5_main_sp, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
        "vs_v500_control_pcFalse_full7": {
            "throughput": _paired_improvement_stats(
                t_sp,
                v5_ctrl_sp,
                "aggregate_throughput_tok_s",
                higher_is_better=True,
                target_pct=15.0,
            ),
            "ttft_p50": _paired_improvement_stats(
                t_sp, v5_ctrl_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
            ),
            "ttft_p99": _paired_improvement_stats(
                t_sp, v5_ctrl_sp, "ttft_p99_ms", higher_is_better=False
            ),
            "peak_vram_overhead": _paired_overhead_pct(
                t_sp, v5_ctrl_sp, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
        "vs_v500_control_pcFalse_r1_to_r6_sensitivity": {
            "throughput": _paired_improvement_stats(
                t_sp[:6],
                v5_ctrl_sp[:6],
                "aggregate_throughput_tok_s",
                higher_is_better=True,
                t_crit=T_0975_DF5,
            ),
            "ttft_p50": _paired_improvement_stats(
                t_sp[:6], v5_ctrl_sp[:6], "ttft_p50_ms", higher_is_better=False, t_crit=T_0975_DF5
            ),
        },
        "vs_29b_control_pcFalse": {
            "throughput": _paired_improvement_stats(
                t_sp, c_sp, "aggregate_throughput_tok_s", higher_is_better=True, target_pct=15.0
            ),
            "ttft_p50": _paired_improvement_stats(
                t_sp, c_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
            ),
            "ttft_p99": _paired_improvement_stats(
                t_sp, c_sp, "ttft_p99_ms", higher_is_better=False
            ),
            "peak_vram_overhead": _paired_overhead_pct(
                t_sp, c_sp, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
    }

    cold_comparisons = {
        "vs_29b_control_pcFalse": {
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, c_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "ttft_p50_overhead_pct": _paired_overhead_pct(
                t_mx, c_mx, "ttft_p50_ms", higher_is_worse=True
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, c_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
            "active_decode_itl_p99": _paired_improvement_stats(
                t_mx, c_mx, "active_decode_itl_p99_ms", higher_is_better=False
            ),
        },
        "vs_v500_main_pcTrue": {
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, v5_main_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "ttft_p50_overhead_pct": _paired_overhead_pct(
                t_mx, v5_main_mx, "ttft_p50_ms", higher_is_worse=True
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, v5_main_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
            "active_decode_itl_p99": _paired_improvement_stats(
                t_mx, v5_main_mx, "active_decode_itl_p99_ms", higher_is_better=False
            ),
        },
        "vs_v500_control_pcFalse": {
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, v5_ctrl_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "ttft_p50_overhead_pct": _paired_overhead_pct(
                t_mx, v5_ctrl_mx, "ttft_p50_ms", higher_is_worse=True
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, v5_ctrl_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
    }

    # Gate checks
    gates = {
        "warm_ttft_p50_vs_v500_main_ge_25pct": warm_comparisons["vs_v500_main_pcTrue"]["ttft_p50"][
            "paired_pct_improvement"
        ]["mean"]
        >= 25.0,
        "warm_tp_vs_v500_main_ge_15pct": warm_comparisons["vs_v500_main_pcTrue"]["throughput"][
            "paired_pct_improvement"
        ]["mean"]
        >= 15.0,
        "warm_ttft_p50_vs_v500_ctrl_mean_and_med_ge_25pct": (
            warm_comparisons["vs_v500_control_pcFalse_full7"]["ttft_p50"]["cand_vs_ref_mean_pct"]
            >= 25.0
            and warm_comparisons["vs_v500_control_pcFalse_full7"]["ttft_p50"][
                "cand_vs_ref_median_pct"
            ]
            >= 25.0
        ),
        "warm_tp_vs_v500_ctrl_mean_and_med_ge_15pct": (
            warm_comparisons["vs_v500_control_pcFalse_full7"]["throughput"]["cand_vs_ref_mean_pct"]
            >= 15.0
            and warm_comparisons["vs_v500_control_pcFalse_full7"]["throughput"][
                "cand_vs_ref_median_pct"
            ]
            >= 15.0
        ),
        "warm_ttft_p50_vs_29b_ctrl_ge_25pct": warm_comparisons["vs_29b_control_pcFalse"][
            "ttft_p50"
        ]["paired_pct_improvement"]["mean"]
        >= 25.0,
        "warm_tp_vs_29b_ctrl_ge_15pct": warm_comparisons["vs_29b_control_pcFalse"]["throughput"][
            "paired_pct_improvement"
        ]["mean"]
        >= 15.0,
        "cold_tp_loss_vs_29b_ctrl_le_3pct": cold_comparisons["vs_29b_control_pcFalse"][
            "throughput_loss_pct"
        ]["summary"]["mean"]
        <= 3.0,
        "cold_ttft_p50_overhead_vs_29b_ctrl_le_5pct": cold_comparisons["vs_29b_control_pcFalse"][
            "ttft_p50_overhead_pct"
        ]["summary"]["mean"]
        <= 5.0,
        "cold_vram_overhead_vs_29b_ctrl_le_5pct": cold_comparisons["vs_29b_control_pcFalse"][
            "peak_vram_overhead_pct"
        ]["summary"]["mean"]
        <= 5.0,
        "sp_vram_vs_v500_main_le_5pct": warm_comparisons["vs_v500_main_pcTrue"][
            "peak_vram_overhead"
        ]["summary"]["mean"]
        <= 5.0,
        "mx_vram_vs_v500_main_le_5pct": cold_comparisons["vs_v500_main_pcTrue"][
            "peak_vram_overhead_pct"
        ]["summary"]["mean"]
        <= 5.0,
    }

    report = {
        "phase": "phase29b_http_prefix_cache_evaluation",
        "base_commit_sha": EXPECTED_BASE_COMMIT,
        "head_commit_sha": head_sha,
        "effective_manifest_sha256": manifest_sha,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": MODEL_ID,
        "serving_config": v500["serving_config"],
        "treatment_29b_prefix_enabled": treat_pc_true,
        "control_29b_prefix_disabled": ctrl_29b_false,
        "greedy_output_parity_mismatches": parity_mismatches,
        "fully_cached_exact_block_check": fc_check,
        "warm_path_comparisons": warm_comparisons,
        "cold_path_comparisons": cold_comparisons,
        "gate_results": gates,
    }

    out_path = EVAL_DIR / "phase29b_http_7runs.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote:", out_path)
    print("Gate results:", json.dumps(gates, indent=2))
    print(
        "Warm SP summary (29B pc=True):",
        json.dumps(treat_pc_true["shared_prefix_workload"]["summary"]["metrics"], indent=2),
    )
    print(
        "Cold MX summary (29B pc=True):",
        json.dumps(treat_pc_true["mixed_length_trace"]["summary"]["metrics"], indent=2),
    )
    print(
        "Warm vs v5.0.0 main & 29B ctrl:",
        json.dumps(
            {
                k: {
                    "tp_gain_pct": v["throughput"]["paired_pct_improvement"]["mean"],
                    "tp_ci95": [
                        v["throughput"]["paired_pct_improvement"]["ci95_low"],
                        v["throughput"]["paired_pct_improvement"]["ci95_high"],
                    ],
                    "ttft50_red_pct": v["ttft_p50"]["paired_pct_improvement"]["mean"],
                    "ttft50_ci95": [
                        v["ttft_p50"]["paired_pct_improvement"]["ci95_low"],
                        v["ttft_p50"]["paired_pct_improvement"]["ci95_high"],
                    ],
                }
                for k, v in warm_comparisons.items()
                if "vram_overhead" in str(v) or "throughput" in v
            },
            indent=2,
        ),
    )
    assert all(gates.values()), f"29B gate assertion(s) failed: {gates}"


if __name__ == "__main__":
    main()
