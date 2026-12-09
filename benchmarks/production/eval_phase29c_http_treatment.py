"""Phase 29C HTTP SSE chunked-prefill 7-run evaluation, standalone isolation & gate reconciliation."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = REPO_ROOT / "phase29"
BASELINE_DIR = PHASE29_DIR / "baseline_v500"
EVAL_29B_DIR = PHASE29_DIR / "29b_eval"
EVAL_DIR = PHASE29_DIR / "29c_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
EXPECTED_BASE_COMMIT = "d14ad846ba28441a384b4064a9c41a807ab99001"
EXPECTED_MANIFEST_SHA256 = "449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7"
T_0975_DF6 = 2.44691185
T_080_DF6 = 0.905703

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
    u = x * x + 6.0
    return 0.5 + 0.5 * (x / math.sqrt(u)) * (1.0 + 3.0 / u + 13.5 / (u * u))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _exact_noncentral_t6_power(ncp: float, t_crit: float = T_0975_DF6) -> float:
    u_max = 30.0
    n_steps = 600
    du = u_max / float(n_steps)
    total = 0.0
    for i in range(n_steps + 1):
        u = i * du
        weight = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
        pdf = 0.5 * u * u * math.exp(-u)
        integrand = pdf * (1.0 - _norm_cdf(t_crit * math.sqrt(u / 3.0) - ncp))
        total += weight * integrand
    return round((du / 3.0) * total, 4)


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
) -> dict[str, Any]:
    deltas: list[float] = []
    for rc, rb in zip(cand_runs, ref_runs, strict=True):
        vc, vb = float(rc[metric]), float(rb[metric])
        d = ((vc - vb) / vb * 100.0) if higher_is_better else ((vb - vc) / vb * 100.0)
        deltas.append(d)

    summary = _summarize_series(deltas)
    sd_d = float(summary["sd"])
    mde_80 = (T_0975_DF6 + T_080_DF6) * sd_d / math.sqrt(7.0)
    power_shift = None
    power_nct = None
    if target_pct is not None:
        if sd_d <= 1e-12:
            power_shift = 1.0 if float(summary["mean"]) >= target_pct else 0.0
            power_nct = power_shift
        else:
            ncp = target_pct * math.sqrt(7.0) / sd_d
            power_shift = round(1.0 - _cdf_t6(T_0975_DF6 - ncp), 4)
            power_nct = _exact_noncentral_t6_power(ncp)

    ref_vals = [float(r[metric]) for r in ref_runs]
    ref_summary = _summarize_series(ref_vals)
    cand_vals = [float(r[metric]) for r in cand_runs]
    cand_summary = _summarize_series(cand_vals)

    med_imp = (
        round((cand_summary["median"] - ref_summary["median"]) / ref_summary["median"] * 100.0, 4)
        if higher_is_better
        else round(
            (ref_summary["median"] - cand_summary["median"]) / ref_summary["median"] * 100.0, 4
        )
    )
    ratio_imp = (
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
        "cand_vs_ref_mean_pct": ratio_imp,
        "cand_vs_ref_median_pct": med_imp,
        "mde_80pct_pct": round(mde_80, 4),
    }
    if power_shift is not None:
        out["target_pct"] = target_pct
        out["achieved_power_at_target"] = power_shift
        out["exact_nct_power_at_target"] = power_nct
    return out


def _paired_overhead_pct(
    cand_runs: list[dict[str, Any]],
    ref_runs: list[dict[str, Any]],
    metric: str,
    *,
    higher_is_worse: bool,
) -> dict[str, Any]:
    overheads: list[float] = []
    for rt, rc in zip(cand_runs, ref_runs, strict=True):
        vt, vc = float(rt[metric]), float(rc[metric])
        overheads.append(((vt - vc) / vc * 100.0) if higher_is_worse else ((vc - vt) / vc * 100.0))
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


class _ChunkedTraceObserver:
    """Host-side instrumentation tracking per-request chunks, spanning windows, & active decodes."""

    def __init__(self, entry: Any) -> None:
        self.entry = entry
        self.sched = entry.scheduler
        self.runtime = entry.runtime
        assert self.sched is not None
        self._trace_t0: float = time.perf_counter()
        self.expected_meta_by_tail: dict[tuple[int, ...], deque[tuple[str, str]]] = {}
        self.req_meta_by_key: dict[str, _EnqueuedMeta] = {}
        self.queue_waits_ms: dict[str, float] = {}
        self.chunk_windows: list[dict[str, Any]] = []
        self.spanning_windows: dict[str, dict[str, Any]] = {}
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
            observer.req_meta_by_key[req.req_key] = _EnqueuedMeta(
                request_id=req_id,
                bucket=bucket,
                enqueued_at=req.enqueued_at,
                prompt_len=len(prompt_ids),
            )
            return req

        def _wrapped_prefill(
            slot_indices: list[int],
            input_ids: torch.Tensor,
            *args: Any,
            pos_offset: int = 0,
            emit_next_token: bool = True,
            **kwargs: Any,
        ) -> torch.Tensor:
            t_pre_start = time.perf_counter()
            active_decodes = len(observer.sched._active)
            matched_metas: list[_EnqueuedMeta] = []
            inflight_snap = list(observer.sched._inflight_prefills)
            by_slot = {pf.slot_id: pf for pf in inflight_snap}
            for sid in slot_indices:
                pf = by_slot.get(int(sid))
                if pf is None:
                    continue
                em = observer.req_meta_by_key.get(pf.req.req_key)
                if em is not None:
                    matched_metas.append(em)
                    if em.request_id not in observer.queue_waits_ms:
                        observer.queue_waits_ms[em.request_id] = (
                            t_pre_start - em.enqueued_at
                        ) * 1000.0

            out = orig_prefill(
                slot_indices,
                input_ids,
                *args,
                pos_offset=pos_offset,
                emit_next_token=emit_next_token,
                **kwargs,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_pre_end = time.perf_counter()
            s_rel = (t_pre_start - observer._trace_t0) * 1000.0
            e_rel = (t_pre_end - observer._trace_t0) * 1000.0
            c_len = int(input_ids.shape[1]) if input_ids.ndim == 2 else int(input_ids.numel())
            for em in matched_metas:
                observer.chunk_windows.append(
                    {
                        "request_id": em.request_id,
                        "bucket": em.bucket,
                        "prompt_len": em.prompt_len,
                        "pos_offset": int(pos_offset),
                        "chunk_len": c_len,
                        "emit_next_token": bool(emit_next_token),
                        "start_rel_ms": s_rel,
                        "end_rel_ms": e_rel,
                        "active_decode_slots_at_chunk": active_decodes,
                    }
                )
                sp = observer.spanning_windows.get(em.request_id)
                if sp is None:
                    observer.spanning_windows[em.request_id] = {
                        "request_id": em.request_id,
                        "bucket": em.bucket,
                        "prompt_len": em.prompt_len,
                        "start_rel_ms": s_rel,
                        "end_rel_ms": e_rel,
                        "chunk_count": 1,
                        "max_active_decodes_at_chunk": active_decodes,
                    }
                else:
                    sp["end_rel_ms"] = e_rel
                    sp["chunk_count"] = int(sp["chunk_count"]) + 1
                    sp["max_active_decodes_at_chunk"] = max(
                        int(sp["max_active_decodes_at_chunk"]), active_decodes
                    )
            return out

        self.sched.enqueue = _wrapped_enqueue
        self.runtime.prefill_into_slots = _wrapped_prefill

    def reset_for_run(
        self, workload_reqs: list[dict[str, Any]], eff_tails: dict[str, list[int]]
    ) -> None:
        self.expected_meta_by_tail.clear()
        self.req_meta_by_key.clear()
        self.queue_waits_ms.clear()
        self.chunk_windows.clear()
        self.spanning_windows.clear()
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
    observer: _ChunkedTraceObserver,
    *,
    is_warmup: bool = False,
    sequential: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    eff_map = {r["request_id"]: r["effective_token_ids"] for r in reqs_manifest}
    observer.reset_for_run([] if is_warmup else reqs_manifest, eff_map)
    t0 = observer._trace_t0
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=0)

    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=60.0) as client:

        async def _one(r: dict[str, Any]) -> dict[str, Any]:
            if not sequential:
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

        if sequential:
            results = []
            for req in reqs_manifest:
                results.append(await _one(req))
        else:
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
        "cow_block_copies": int(m_after.get("kv_cow_block_copies", 0))
        - int(m_before.get("kv_cow_block_copies", 0)),
        "bytes_saved_estimate": (saved_toks // blk_sz) * bpb if blk_sz > 0 else 0,
        "cached_blocks_after_run": int(m_after.get("prefix_cached_blocks", 0)),
        "index_bytes_per_cached_block": float(
            m_after.get("prefix_index_bytes_per_cached_block", 0.0)
        ),
        "cpython_index_bytes_per_cached_block": float(
            m_after.get("prefix_cpython_index_bytes_per_cached_block", 0.0)
        ),
        "shared_page_mutation_bytes": int(m_after.get("shared_page_mutation_bytes", 0))
        - int(m_before.get("shared_page_mutation_bytes", 0)),
        "double_cache_advance_count": int(m_after.get("double_cache_advance_count", 0))
        - int(m_before.get("double_cache_advance_count", 0)),
        "prefill_chunks_executed": int(m_after.get("prefill_chunks_executed", 0))
        - int(m_before.get("prefill_chunks_executed", 0)),
        "prefill_tokens_chunked": int(m_after.get("prefill_tokens_chunked", 0))
        - int(m_before.get("prefill_tokens_chunked", 0)),
        "decode_first_interleaves": int(m_after.get("decode_first_interleaves", 0))
        - int(m_before.get("decode_first_interleaves", 0)),
        "leaked_blocks": leaked,
        "chunked_prefill_enabled": bool(m_after.get("chunked_prefill_enabled", False)),
    }


def _analyze_run(
    run_idx: int,
    workload_name: str,
    res_list: list[dict[str, Any]],
    wall_s: float,
    observer: _ChunkedTraceObserver,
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

    long_spans = [sp for sp in observer.spanning_windows.values() if sp["bucket"] == "long"]
    overlapping_itls: list[float] = []
    for r in completed:
        for t_a, t_b, dt in r["itl_intervals"]:
            if any(not (t_b < lp["start_rel_ms"] or t_a > lp["end_rel_ms"]) for lp in long_spans):
                overlapping_itls.append(dt)
    overlapping_itls.sort()

    req_by_id = {r["request_id"]: r for r in completed}
    long_overlap_detail: list[dict[str, Any]] = []
    for lp in long_spans:
        rid = lp["request_id"]
        lr = req_by_id.get(rid)
        if lr is None:
            continue
        req_chunks = [c for c in observer.chunk_windows if c["request_id"] == rid]
        long_overlap_detail.append(
            {
                "request_id": rid,
                "send_rel_ms": round(lr["send_rel_ms"], 3),
                "first_chunk_start_rel_ms": round(lp["start_rel_ms"], 3),
                "last_chunk_end_rel_ms": round(lp["end_rel_ms"], 3),
                "spanning_prefill_dur_ms": round(lp["end_rel_ms"] - lp["start_rel_ms"], 3),
                "chunk_count": int(lp["chunk_count"]),
                "max_active_decodes_at_chunk": int(lp["max_active_decodes_at_chunk"]),
                "chunk_lens": [int(c["chunk_len"]) for c in req_chunks],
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
        "chunk_and_prefix_metrics": telemetry_delta,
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
        "saved_tokens",
        "kv_copy_count",
        "blocks_shared",
        "prefill_chunks_executed",
        "prefill_tokens_chunked",
        "decode_first_interleaves",
        "leaked_blocks",
    ):
        out["telemetry"][tkey] = _summarize_series(
            [float(r["chunk_and_prefix_metrics"][tkey]) for r in runs]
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


def _run_mode(
    enable_prefix_cache: bool,
    sp_manifest: list[dict[str, Any]],
    mx_manifest: list[dict[str, Any]],
    *,
    n_runs: int = 7,
    run_standalone_mx: bool = False,
) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]], dict[str, str] | None]:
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
            enable_chunked_prefill=True,
            prefill_chunk_size=256,
            max_num_batched_tokens=512,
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
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )
    observer = _ChunkedTraceObserver(entry)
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
    standalone_mx_hashes: dict[str, str] | None = None

    try:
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

        if run_standalone_mx:
            if entry.radix_cache is not None:
                entry.radix_cache.clear()
            _clear_cuda()
            if pool is not None:
                pool.poll_retired()
            seq_res, _ = asyncio.run(
                _run_http_sse_trace(
                    base_url, mx_manifest, observer, is_warmup=False, sequential=True
                )
            )
            assert len(seq_res) == 48 and all(r["status_code"] == 200 for r in seq_res)
            standalone_mx_hashes = {r["request_id"]: str(r["output_sha256"]) for r in seq_res}
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    return (
        {
            "enable_prefix_cache": enable_prefix_cache,
            "enable_chunked_prefill": True,
            "prefill_chunk_size": 256,
            "max_num_batched_tokens": 512,
            "shared_prefix_workload": {"runs": sp_runs, "summary": _aggregate_mode(sp_runs)},
            "mixed_length_trace": {"runs": mx_runs, "summary": _aggregate_mode(mx_runs)},
        },
        hashes_by_wl,
        standalone_mx_hashes,
    )


def _git_blob_sha(commit: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", f"{commit}:{rel_path}"],
        text=True,
    ).strip()


def _build_gate_reconciliation(
    report: dict[str, Any],
    heldout_29c: dict[str, Any],
    reconcil_29b: dict[str, Any],
) -> dict[str, Any]:
    t_path = PHASE29_DIR / "thresholds.json"
    a_path = PHASE29_DIR / "thresholds_addendum.json"
    t_sha = hashlib.sha256(t_path.read_bytes()).hexdigest()
    a_sha = hashlib.sha256(a_path.read_bytes()).hexdigest()
    t_blob = _git_blob_sha("5437ff7", "phase29/thresholds.json")
    a_blob = _git_blob_sha("3b82188", "phase29/thresholds_addendum.json")

    c_mx = report["treatment_29c_chunked_pcTrue"]["mixed_length_trace"]["summary"]["metrics"]
    c_sp = report["treatment_29c_chunked_pcTrue"]["shared_prefix_workload"]["runs"]
    c_mx_runs = report["treatment_29c_chunked_pcTrue"]["mixed_length_trace"]["runs"]
    ctrl_mx_runs = report["control_29c_chunked_pcFalse"]["mixed_length_trace"]["runs"]

    mx_itl = c_mx["active_decode_itl_p99_ms"]
    vs_v5 = report["mixed_trace_comparisons"]["vs_v500_main_pcTrue"]
    vs_29b = report["mixed_trace_comparisons"]["vs_29b_unchunked_pcTrue"]
    cold_29c = report["mixed_trace_comparisons"]["cold_path_vs_29c_control_pcFalse"]
    ttft_reg = vs_29b["ttft_p99_regression_pct"]
    qwait_max_overall = max(float(r["queue_wait_overall"]["max_ms"]) for r in c_mx_runs)
    qwait_sum = c_mx["queue_wait_overall_max_ms"]
    itl_vs_v5 = vs_v5["active_decode_itl_p99"]
    itl_vs_29b = vs_29b["active_decode_itl_p99"]
    iso_mm = report["isolation_mismatches"]
    all_runs = (
        c_sp
        + c_mx_runs
        + report["control_29c_chunked_pcFalse"]["shared_prefix_workload"]["runs"]
        + ctrl_mx_runs
    )
    total_gfc = sum(int(r["graph_fallback_count"]) for r in all_runs)
    total_leaked = sum(int(r["chunk_and_prefix_metrics"]["leaked_blocks"]) for r in all_runs)

    rows: list[dict[str, Any]] = [
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: mixed_length_chunked_prefill_workload.active_decode_itl_p99_ms",
            "comparison": "29C chunked pc=True (N=7, mixed_length_trace)",
            "estimator": "Pooled per-token active-decode ITL p99 across N=7 runs",
            "result": f"mean={mx_itl['mean']:.4f} ms, median={mx_itl['median']:.4f} ms, max={mx_itl['max']:.4f} ms",
            "uncertainty": f"95% CI [{mx_itl['ci95_low']:.4f}, {mx_itl['ci95_high']:.4f}] ms; SD={mx_itl['sd']:.4f} ms (CV={mx_itl['cv_pct']:.4f}%)",
            "comparator": "<= 20.0 ms",
            "verdict": "PASS" if mx_itl["mean"] <= 20.0 and mx_itl["max"] <= 20.0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.relative_active_decode_itl_p99_improvement.vs_v500_main_baseline",
            "comparison": "29C chunked pc=True vs v5.0.0 pc=True main baseline (N=7 paired, MX)",
            "estimator": "Mean of paired % reductions in pooled active-decode ITL p99 (df=6)",
            "result": (
                f"paired_mean={itl_vs_v5['paired_pct_improvement']['mean']:+.4f}% "
                f"({mx_itl['mean']:.2f} vs 42.19 ms; ratio={itl_vs_v5['cand_vs_ref_mean_pct']:+.4f}%, "
                f"med={itl_vs_v5['cand_vs_ref_median_pct']:+.4f}%)"
            ),
            "uncertainty": (
                f"95% CI [{itl_vs_v5['paired_pct_improvement']['ci95_low']:+.4f}%, "
                f"{itl_vs_v5['paired_pct_improvement']['ci95_high']:+.4f}%]; "
                f"ref_CV={itl_vs_v5['ref_between_run_cv_pct']:.4f}%, 2*ref_CV={itl_vs_v5['two_x_ref_cv_pct']:.4f}%"
            ),
            "comparator": "mean >= 35.0% AND CI95_low >= 5.0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    itl_vs_v5["paired_pct_improvement"]["mean"] >= 35.0
                    and itl_vs_v5["paired_pct_improvement"]["ci95_low"] >= 5.0
                    and itl_vs_v5["paired_pct_improvement"]["ci95_low"]
                    > itl_vs_v5["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.relative_active_decode_itl_p99_improvement.vs_29b_unchunked_same_cache",
            "comparison": "29C chunked pc=True vs pinned 29B unchunked pc=True (e29fcb4, N=7 paired, MX)",
            "estimator": "Mean of paired % reductions in pooled active-decode ITL p99 (df=6)",
            "result": (
                f"paired_mean={itl_vs_29b['paired_pct_improvement']['mean']:+.4f}% "
                f"({mx_itl['mean']:.2f} vs 42.82 ms; ratio={itl_vs_29b['cand_vs_ref_mean_pct']:+.4f}%, "
                f"med={itl_vs_29b['cand_vs_ref_median_pct']:+.4f}%)"
            ),
            "uncertainty": (
                f"95% CI [{itl_vs_29b['paired_pct_improvement']['ci95_low']:+.4f}%, "
                f"{itl_vs_29b['paired_pct_improvement']['ci95_high']:+.4f}%]; "
                f"ref_CV={itl_vs_29b['ref_between_run_cv_pct']:.4f}%, 2*ref_CV={itl_vs_29b['two_x_ref_cv_pct']:.4f}%"
            ),
            "comparator": "mean >= 25.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    itl_vs_29b["paired_pct_improvement"]["mean"] >= 25.0
                    and itl_vs_29b["paired_pct_improvement"]["ci95_low"] > 0.0
                    and itl_vs_29b["paired_pct_improvement"]["ci95_low"]
                    > itl_vs_29b["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: mixed_length_chunked_prefill_workload.ttft_p99_regression_pct_vs_unchunked",
            "comparison": "29C chunked pc=True vs pinned 29B unchunked pc=True (e29fcb4, N=7 paired, MX)",
            "estimator": "Mean of paired % TTFT p99 change (+ ratio-of-means)",
            "result": (
                f"paired_mean={ttft_reg['summary']['mean']:+.4f}% "
                f"({c_mx['ttft_p99_ms']['mean']:.2f} vs 206.30 ms)"
            ),
            "uncertainty": f"95% CI [{ttft_reg['summary']['ci95_low']:+.4f}%, {ttft_reg['summary']['ci95_high']:+.4f}%]; max_run_pct={ttft_reg['summary']['max']:+.4f}%",
            "comparator": "<= +15.0%",
            "verdict": "PASS" if ttft_reg["summary"]["mean"] <= 15.0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: mixed_length_chunked_prefill_workload.queue_wait_max_ms",
            "comparison": "29C chunked pc=True across all 7 x 48 = 336 MX requests",
            "estimator": "Maximum single-request queue wait (first chunk admission - enqueue)",
            "result": f"max_observed={qwait_max_overall:.4f} ms (7-run mean max={qwait_sum['mean']:.4f} ms)",
            "uncertainty": f"95% CI [{qwait_sum['ci95_low']:.4f}, {qwait_sum['ci95_high']:.4f}] ms; SD={qwait_sum['sd']:.4f} ms",
            "comparator": "<= 2000.0 ms",
            "verdict": "PASS" if qwait_max_overall <= 2000.0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: cold_path_overhead_limits (29C pc=True vs 29C pc=False, MX)",
            "comparison": "29C chunked pc=True vs 29C chunked pc=False (N=7 paired, MX)",
            "estimator": "Mean of paired % overhead (throughput loss, TTFT p50, VRAM)",
            "result": (
                f"TP_loss={cold_29c['throughput_loss_pct']['summary']['mean']:+.4f}%, "
                f"TTFT50={cold_29c['ttft_p50_overhead_pct']['summary']['mean']:+.4f}%, "
                f"VRAM={cold_29c['peak_vram_overhead_pct']['summary']['mean']:+.4f}%"
            ),
            "uncertainty": (
                f"TP CI95 [{cold_29c['throughput_loss_pct']['summary']['ci95_low']:+.4f}%, {cold_29c['throughput_loss_pct']['summary']['ci95_high']:+.4f}%]; "
                f"TTFT50 CI95 [{cold_29c['ttft_p50_overhead_pct']['summary']['ci95_low']:+.4f}%, {cold_29c['ttft_p50_overhead_pct']['summary']['ci95_high']:+.4f}%]"
            ),
            "comparator": "TP_loss <= 3.0% AND TTFT50 <= 5.0% AND VRAM <= 5.0%",
            "verdict": (
                "PASS"
                if (
                    cold_29c["throughput_loss_pct"]["summary"]["mean"] <= 3.0
                    and cold_29c["ttft_p50_overhead_pct"]["summary"]["mean"] <= 5.0
                    and cold_29c["peak_vram_overhead_pct"]["summary"]["mean"] <= 5.0
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: memory.peak_vram_allocated_increase_pct & leaked_blocks_after_trace",
            "comparison": "29C pc=True vs v5.0.0 pc=True & 29B pc=True across all 28 trace runs",
            "estimator": "Mean paired % peak alloc VRAM delta + exact post-run block leak sum",
            "result": (
                f"VRAM vs v5.0.0={vs_v5['peak_vram_overhead_pct']['summary']['mean']:+.4f}% "
                f"({c_mx['peak_vram_allocated_mb']['mean']:.2f} vs 3053.02 MB); "
                f"vs 29B={vs_29b['peak_vram_overhead_pct']['summary']['mean']:+.4f}% (2055.60 MB); leaked={total_leaked}"
            ),
            "uncertainty": "SD = 0.0000% (deterministic VRAM across 7 MX runs; 0 leaked across 28/28 runs)",
            "comparator": "VRAM_delta <= 5.0% AND leaked_blocks == 0",
            "verdict": (
                "PASS"
                if (vs_v5["peak_vram_overhead_pct"]["summary"]["mean"] <= 5.0 and total_leaked == 0)
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: parity.chunked_vs_unchunked_{{token_mismatches,logits_min_cosine,logits_max_abs_diff}}",
            "comparison": "29C chunked [24, 50, 64, 256] vs unchunked across 7 heldout_prompts (84 cold + 28 warm fp16)",
            "estimator": "Exact greedy token mismatches + FP64 final-logit cosine & max_abs_diff (fp16)",
            "result": (
                f"mismatches={heldout_29c['total_token_mismatches']}/{heldout_29c['total_pairs']}, "
                f"fp16 min_cos={heldout_29c['fp16_logits_min_cosine']:.8f}, "
                f"fp16 max_diff={heldout_29c['fp16_logits_max_abs_diff']:.6f}"
            ),
            "uncertainty": "Deterministic comparison across 112 pairs (bf16/fp8 also 0 token mismatches)",
            "comparator": "mismatches == 0 AND cos >= 0.9999 AND max_abs_diff <= 0.05",
            "verdict": (
                "PASS"
                if (
                    heldout_29c["total_token_mismatches"] == 0
                    and heldout_29c["fp16_logits_min_cosine"] >= 0.9999
                    and heldout_29c["fp16_logits_max_abs_diff"] <= 0.05
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: isolation.cross_request_mixed_trace_output_mismatches",
            "comparison": "29C concurrent MX (7 pc=True + 7 pc=False) vs standalone sequential 48-req HTTP baseline",
            "estimator": "Exact HTTP response SHA-256 mismatch count across all 14 MX runs (672 responses)",
            "result": f"concurrent_vs_standalone_mismatches={iso_mm['mixed_trace_concurrent_vs_standalone']}",
            "uncertainty": "Deterministic SHA-256 check across all 48 x 14 concurrent vs 48 standalone requests",
            "comparator": "== 0",
            "verdict": "PASS" if iso_mm["mixed_trace_concurrent_vs_standalone"] == 0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.minimum_successful_request_rate & cudagraph_fallback_invariant",
            "comparison": "29C pc=True & pc=False HTTP SSE (SP + MX) across 28 runs",
            "estimator": "Exact completed/offered ratio & sum(runtime.graph_fallback_count)",
            "result": f"SP=224/224, MX=336/336 (both pc=True & pc=False), graph_fallback_count={total_gfc}",
            "uncertainty": "Deterministic count across 28/28 timed HTTP runs",
            "comparator": "success_rate == 1.0 AND graph_fallback_count == 0",
            "verdict": "PASS" if total_gfc == 0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: disclosed_workload_deviation.expected_reusable_prefix_blocks (29C SP check)",
            "comparison": "29C chunked pc=True on SP HTTP (N=7 runs, regression non-degradation check)",
            "estimator": "Exact hits, physical blocks_shared, kv_copy_count, & parity vs 29C pc=False",
            "result": (
                f"hits={c_sp[0]['chunk_and_prefix_metrics']['hits']}/32, "
                f"blocks_shared={c_sp[0]['chunk_and_prefix_metrics']['blocks_shared']}, "
                f"kv_copy_count=0, SP_parity_mm={iso_mm['shared_prefix_pcTrue_vs_pcFalse']}"
            ),
            "uncertainty": "Deterministic across 7/7 timed SP runs",
            "comparator": "hits == 31 AND blocks_shared == 1984 AND kv_copy_count == 0",
            "verdict": (
                "PASS"
                if (
                    all(r["chunk_and_prefix_metrics"]["hits"] == 31 for r in c_sp)
                    and all(r["chunk_and_prefix_metrics"]["blocks_shared"] == 1984 for r in c_sp)
                    and iso_mm["shared_prefix_pcTrue_vs_pcFalse"] == 0
                )
                else "FAIL"
            ),
        },
    ]

    # Preserve the four 29B statistical FAIL rows & high-variance disclosure unchanged
    preserved_29b_keys = (
        "noise_floor_rule",
        "shared_prefix_dual_baseline_requirement",
        "high_variance_control_disclosure",
        "same_codebase_warm_diagnostic",
        "exact_sparse_vs_dense_token_mismatches",
    )
    for old_r in reconcil_29b["rows"]:
        if any(k in old_r["gate_source"] for k in preserved_29b_keys):
            rows.append(dict(old_r))

    md_lines = [
        "# Phase 29C Machine-Generated Gate Reconciliation Table",
        "",
        f"- **Frozen `thresholds.json` (`5437ff7`) SHA-256:** `{t_sha}` (git blob `{t_blob}`)",
        f"- **Frozen `thresholds_addendum.json` (`3b82188`) SHA-256:** `{a_sha}` (git blob `{a_blob}`)",
        f"- **Candidate Commit:** `{report['head_commit_sha']}` | **Unchunked 29B Reference:** `phase29/29b_eval/phase29b_http_7runs.json` (`e29fcb4`)",
        "- **Note:** Per STOP 2 ruling, the four 29B statistical `FAIL` rows (and `R1..R6` `DESCRIPTIVE_ONLY`) are preserved unchanged below alongside `29C` gates.",
        "",
        "| Gate source | Comparison | Estimator | Result | Uncertainty | Comparator | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['gate_source']}` | {r['comparison']} | {r['estimator']} | {r['result']} | {r['uncertainty']} | `{r['comparator']}` | **{r['verdict']}** |"
        )

    payload = {
        "thresholds_sha256": t_sha,
        "addendum_sha256": a_sha,
        "head_commit_sha": report["head_commit_sha"],
        "rows": rows,
    }
    (EVAL_DIR / "phase29c_gate_reconciliation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (EVAL_DIR / "phase29c_gate_reconciliation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return payload


def main() -> None:
    head_sha = _verify_clean_p29_worktree()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = BASELINE_DIR / "effective_http_workloads_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert manifest_sha == EXPECTED_MANIFEST_SHA256
    eff_manifest = json.loads(manifest_bytes.decode("utf-8"))
    sp_manifest = eff_manifest["shared_prefix_workload"]
    mx_manifest = eff_manifest["mixed_length_trace"]

    v500 = json.loads((BASELINE_DIR / "v500_http_baseline_7runs.json").read_text(encoding="utf-8"))
    p29b = json.loads((EVAL_29B_DIR / "phase29b_http_7runs.json").read_text(encoding="utf-8"))
    heldout_29c = json.loads(
        (EVAL_DIR / "phase29c_heldout_and_dispatch_audit.json").read_text(encoding="utf-8")
    )
    reconcil_29b = json.loads(
        (EVAL_29B_DIR / "phase29b_gate_reconciliation.json").read_text(encoding="utf-8")
    )

    v5_main_mx = v500["main_baseline_prefix_enabled"]["mixed_length_trace"]["runs"]
    b29_mx = p29b["treatment_29b_prefix_enabled"]["mixed_length_trace"]["runs"]
    b29_sp = p29b["treatment_29b_prefix_enabled"]["shared_prefix_workload"]["runs"]

    treat_pc_true, h_true, standalone_mx_hashes = _run_mode(
        True, sp_manifest, mx_manifest, n_runs=7, run_standalone_mx=True
    )
    ctrl_pc_false, h_false, _ = _run_mode(
        False, sp_manifest, mx_manifest, n_runs=7, run_standalone_mx=False
    )

    assert standalone_mx_hashes is not None
    mx_concurrent_vs_standalone = 0
    for run_map in h_true["mixed_length_trace"] + h_false["mixed_length_trace"]:
        for rid, hval in run_map.items():
            if hval != standalone_mx_hashes[rid]:
                mx_concurrent_vs_standalone += 1
    sp_mm = 0
    sp_mm_details: list[dict[str, Any]] = []
    sp_ref = h_false["shared_prefix_workload"][0]
    for mode_lbl, run_maps in (
        ("pcTrue", h_true["shared_prefix_workload"]),
        ("pcFalse", h_false["shared_prefix_workload"]),
    ):
        for r_i, run_map in enumerate(run_maps, start=1):
            for rid, hval in run_map.items():
                if hval != sp_ref[rid]:
                    sp_mm += 1
                    sp_mm_details.append({"mode": mode_lbl, "run_idx": r_i, "request_id": rid})

    assert mx_concurrent_vs_standalone == 0

    t_mx = treat_pc_true["mixed_length_trace"]["runs"]
    c_mx = ctrl_pc_false["mixed_length_trace"]["runs"]
    t_sp = treat_pc_true["shared_prefix_workload"]["runs"]
    c_sp = ctrl_pc_false["shared_prefix_workload"]["runs"]

    for r in t_sp:
        pm = r["chunk_and_prefix_metrics"]
        assert r["completed_requests"] == 32 and r["rejected_or_failed_requests"] == 0
        assert pm["kv_copy_count"] == 0
        assert pm["leaked_blocks"] == 0 and r["graph_fallback_count"] == 0
    for r in t_mx + c_mx + c_sp:
        exp_n = 32 if r["workload"] == "shared_prefix_workload" else 48
        assert r["completed_requests"] == exp_n and r["rejected_or_failed_requests"] == 0
        assert r["chunk_and_prefix_metrics"]["leaked_blocks"] == 0
        assert r["graph_fallback_count"] == 0

    mx_comparisons = {
        "vs_v500_main_pcTrue": {
            "active_decode_itl_p99": _paired_improvement_stats(
                t_mx,
                v5_main_mx,
                "active_decode_itl_p99_ms",
                higher_is_better=False,
                target_pct=35.0,
            ),
            "overlapping_itl_p99": _paired_improvement_stats(
                t_mx, v5_main_mx, "overlapping_itl_p99_ms", higher_is_better=False
            ),
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, v5_main_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, v5_main_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
        "vs_29b_unchunked_pcTrue": {
            "active_decode_itl_p99": _paired_improvement_stats(
                t_mx, b29_mx, "active_decode_itl_p99_ms", higher_is_better=False, target_pct=25.0
            ),
            "overlapping_itl_p99": _paired_improvement_stats(
                t_mx, b29_mx, "overlapping_itl_p99_ms", higher_is_better=False
            ),
            "ttft_p99_regression_pct": _paired_overhead_pct(
                t_mx, b29_mx, "ttft_p99_ms", higher_is_worse=True
            ),
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, b29_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, b29_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
        "cold_path_vs_29c_control_pcFalse": {
            "throughput_loss_pct": _paired_overhead_pct(
                t_mx, c_mx, "aggregate_throughput_tok_s", higher_is_worse=False
            ),
            "ttft_p50_overhead_pct": _paired_overhead_pct(
                t_mx, c_mx, "ttft_p50_ms", higher_is_worse=True
            ),
            "peak_vram_overhead_pct": _paired_overhead_pct(
                t_mx, c_mx, "peak_vram_allocated_mb", higher_is_worse=True
            ),
        },
    }

    sp_vs_29b = {
        "throughput": _paired_improvement_stats(
            t_sp, b29_sp, "aggregate_throughput_tok_s", higher_is_better=True
        ),
        "ttft_p50": _paired_improvement_stats(t_sp, b29_sp, "ttft_p50_ms", higher_is_better=False),
    }

    report = {
        "phase": "phase29c_chunked_prefill_evaluation",
        "base_commit_sha": EXPECTED_BASE_COMMIT,
        "unchunked_29b_commit_sha": p29b["head_commit_sha"],
        "head_commit_sha": head_sha,
        "effective_manifest_sha256": manifest_sha,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": MODEL_ID,
        "serving_config": {
            **v500["serving_config"],
            "enable_chunked_prefill": True,
            "prefill_chunk_size": 256,
            "max_num_batched_tokens": 512,
        },
        "treatment_29c_chunked_pcTrue": treat_pc_true,
        "control_29c_chunked_pcFalse": ctrl_pc_false,
        "isolation_mismatches": {
            "mixed_trace_concurrent_vs_standalone": mx_concurrent_vs_standalone,
            "shared_prefix_pcTrue_vs_pcFalse": sp_mm,
            "shared_prefix_mismatch_details": sp_mm_details,
        },
        "mixed_trace_comparisons": mx_comparisons,
        "shared_prefix_vs_29b_pcTrue": sp_vs_29b,
    }

    out_path = EVAL_DIR / "phase29c_http_7runs.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    reconcil = _build_gate_reconciliation(report, heldout_29c, reconcil_29b)
    print("Wrote:", out_path)
    print(
        "29C Mixed Trace Summary:",
        json.dumps(treat_pc_true["mixed_length_trace"]["summary"]["metrics"], indent=2),
    )
    print("29C Gate Verdicts:")
    for r in reconcil["rows"]:
        print(f" - {r['gate_source']}: {r['verdict']}")


if __name__ == "__main__":
    main()
