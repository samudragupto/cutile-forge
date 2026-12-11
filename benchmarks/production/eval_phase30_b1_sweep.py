"""Phase 30 B1 (Stage 1): Mechanism profile of long prefill + N=3 chunk/budget sweep & Pareto frontier."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import torch
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = ROOT / "phase29"
BASELINE_DIR = PHASE29_DIR / "baseline_v500"
OUT_DIR = ROOT / "phase30" / "b1_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
EXPECTED_MANIFEST_SHA256 = "449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7"


def _isolate_and_verify() -> str:
    blocked = Path("/home/arrhat/cutile-forge").resolve()
    sys.path = [p for p in sys.path if not p or Path(p).resolve() != blocked]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import cutile_forge

    imported_pkg = Path(cutile_forge.__file__).resolve()
    if not imported_pkg.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"Import isolation violation: {imported_pkg}")
    return str(imported_pkg)


def _boot_server(
    *,
    enable_chunked_prefill: bool,
    prefill_chunk_size: int,
    max_num_batched_tokens: int,
) -> tuple[Any, Any, Any, Any, Any, str]:
    from benchmarks.production.eval_phase29c_http_treatment import (
        TENANT_API_KEYS,
        _ChunkedTraceObserver,
        _clear_cuda,
        _free_port,
    )
    from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app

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
            enable_prefix_cache=True,
            radix_cache_entries=64,
            enable_chunked_prefill=enable_chunked_prefill,
            prefill_chunk_size=prefill_chunk_size,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    )
    app = create_app(
        engine=None,
        model_id=MODEL_ID,
        model_manager=mgr,
        tenant_api_keys=TENANT_API_KEYS,
        enable_prefix_cache=True,
        max_batch_size=32,
        max_concurrent_requests=64,
        max_prompt_tokens=4096,
        request_timeout_s=60.0,
        enable_chunked_prefill=enable_chunked_prefill,
        prefill_chunk_size=prefill_chunk_size,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    observer = _ChunkedTraceObserver(entry)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.01)
    base_url = f"http://127.0.0.1:{port}"
    return mgr, entry, observer, srv, th, base_url


def _extract_request_mechanism(
    rid: str,
    res_list: list[dict[str, Any]],
    observer: Any,
) -> dict[str, Any]:
    req_res = next(r for r in res_list if r["request_id"] == rid)
    em = next(v for v in observer.req_meta_by_key.values() if v.request_id == rid)
    chunks = [c for c in observer.chunk_windows if c["request_id"] == rid]
    enq_rel_ms = (em.enqueued_at - observer._trace_t0) * 1000.0

    per_chunk: list[dict[str, Any]] = []
    prev_end_ms = enq_rel_ms
    for idx, ch in enumerate(chunks):
        s_ms = float(ch["start_rel_ms"])
        e_ms = float(ch["end_rel_ms"])
        per_chunk.append(
            {
                "chunk_idx": idx,
                "pos_offset": int(ch["pos_offset"]),
                "chunk_len": int(ch["chunk_len"]),
                "start_rel_ms": round(s_ms, 3),
                "end_rel_ms": round(e_ms, 3),
                "chunk_exec_ms": round(e_ms - s_ms, 3),
                "gap_before_ms": round(s_ms - prev_end_ms, 3),
                "active_decode_slots_at_chunk": int(ch["active_decode_slots_at_chunk"]),
                "emit_next_token": bool(ch["emit_next_token"]),
            }
        )
        prev_end_ms = e_ms

    first_start = float(per_chunk[0]["start_rel_ms"])
    last_end = float(per_chunk[-1]["end_rel_ms"])
    first_tok_ms = float(req_res["first_tok_rel_ms"])
    sum_exec = sum(float(c["chunk_exec_ms"]) for c in per_chunk)
    sum_inter_gap = sum(float(c["gap_before_ms"]) for c in per_chunk[1:])
    init_qwait = float(observer.queue_waits_ms[rid])
    return {
        "request_id": rid,
        "prompt_tokens": int(req_res["prompt_tokens"]),
        "completion_tokens": int(req_res["completion_tokens"]),
        "num_chunks": len(per_chunk),
        "send_rel_ms": round(float(req_res["send_rel_ms"]), 3),
        "enqueue_rel_ms": round(enq_rel_ms, 3),
        "first_chunk_start_rel_ms": round(first_start, 3),
        "last_chunk_end_rel_ms": round(last_end, 3),
        "first_tok_rel_ms": round(first_tok_ms, 3),
        "measured_http_ttft_ms": round(float(req_res["ttft_ms"]), 3),
        "ttft_breakdown": {
            "http_enqueue_overhead_ms": round(enq_rel_ms - float(req_res["send_rel_ms"]), 3),
            "initial_queue_wait_ms": round(init_qwait, 3),
            "sum_chunk_exec_ms": round(sum_exec, 3),
            "sum_inter_chunk_wait_ms": round(sum_inter_gap, 3),
            "post_last_chunk_to_first_sse_ms": round(first_tok_ms - last_end, 3),
        },
        "mean_chunk_exec_ms": round(sum_exec / max(1, len(per_chunk)), 3),
        "mean_inter_chunk_wait_ms": round(sum_inter_gap / max(1, len(per_chunk) - 1), 3),
        "max_active_decode_slots": max(int(c["active_decode_slots_at_chunk"]) for c in per_chunk),
        "per_chunk": per_chunk,
    }


def _run_worker(
    label: str,
    enable_chunked: int,
    chunk_size: int,
    budget: int,
    n_runs: int,
    profile_mode: int,
    out_json: Path,
) -> None:
    imported_pkg = _isolate_and_verify()

    from benchmarks.production.eval_phase29c_http_treatment import (
        _aggregate_mode,
        _analyze_run,
        _clear_cuda,
        _run_http_sse_trace,
        _snapshot_deltas,
    )

    manifest_path = BASELINE_DIR / "effective_http_workloads_manifest.json"
    eff_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sp_manifest = eff_manifest["shared_prefix_workload"]
    mx_manifest = eff_manifest["mixed_length_trace"]

    mgr, entry, observer, srv, th, base_url = _boot_server(
        enable_chunked_prefill=bool(enable_chunked),
        prefill_chunk_size=chunk_size,
        max_num_batched_tokens=budget,
    )
    mx_runs: list[dict[str, Any]] = []
    mechanism_profile: dict[str, Any] | None = None
    try:
        # Warmup both workloads (captures CUDA Graphs + decode/prefill chunk graphs cleanly)
        _ = asyncio.run(_run_http_sse_trace(base_url, sp_manifest, observer, is_warmup=True))
        _ = asyncio.run(_run_http_sse_trace(base_url, mx_manifest, observer, is_warmup=True))

        assert entry.scheduler is not None
        pool = getattr(entry.scheduler, "block_pool", None)
        for k in range(1, n_runs + 1):
            if entry.radix_cache is not None:
                entry.radix_cache.clear()
            _clear_cuda()
            if pool is not None:
                pool.poll_retired()
            m_before = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            torch.cuda.reset_peak_memory_stats()

            res_list, wall_s = asyncio.run(
                _run_http_sse_trace(base_url, mx_manifest, observer, is_warmup=False)
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            pool_stats = pool.stats() if pool is not None else None
            m_after = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
            delta_m = _snapshot_deltas(m_before, m_after, pool_stats, pool)

            peak_alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            peak_resv = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            run_rec, _ = _analyze_run(
                k, "mixed_length_trace", res_list, wall_s, observer, delta_m, peak_alloc, peak_resv
            )
            mx_runs.append(run_rec)

            if profile_mode == 1 and k == 1:
                long_completed = [
                    r for r in res_list if r["bucket"] == "long" and r["ttft_ms"] is not None
                ]
                worst_long = max(long_completed, key=lambda x: float(x["ttft_ms"]))
                mechanism_profile = {
                    "config": f"chunk={chunk_size}, budget={budget}",
                    "mx_08_profile": _extract_request_mechanism("mx_08", res_list, observer),
                    "worst_ttft_long_profile": (
                        _extract_request_mechanism(
                            str(worst_long["request_id"]), res_list, observer
                        )
                        if worst_long["request_id"] != "mx_08"
                        else "same_as_mx_08"
                    ),
                }
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    agg = _aggregate_mode(mx_runs)
    long_chunk_counts = [
        int(lp["chunk_count"]) for r in mx_runs for lp in r.get("long_prefill_overlaps", [])
    ]
    graph_fb_max = max(int(r.get("graph_fallback_count", 0)) for r in mx_runs)
    payload = {
        "label": label,
        "enable_chunked_prefill": bool(enable_chunked),
        "prefill_chunk_size": chunk_size if enable_chunked else None,
        "max_num_batched_tokens": budget if enable_chunked else None,
        "imported_cutile_forge_path": imported_pkg,
        "n_runs": n_runs,
        "completed_requests_total": agg["completed_requests_total"],
        "rejected_requests_total": agg["rejected_requests_total"],
        "graph_fallback_count_max": graph_fb_max,
        "chunks_per_long_prompt_mean": round(
            float(statistics.mean(long_chunk_counts)) if long_chunk_counts else 0.0, 2
        ),
        "chunks_per_long_prompt_max": max(long_chunk_counts) if long_chunk_counts else 0,
        "metrics": agg["metrics"],
        "queue_wait_by_group_summary": agg["queue_wait_by_group_summary"],
        "telemetry": agg["telemetry"],
        "runs": mx_runs,
    }
    if mechanism_profile is not None:
        payload["mechanism_profile"] = mechanism_profile
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_driver() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (BASELINE_DIR / "effective_http_workloads_manifest.json").read_bytes()
    m_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert m_sha == EXPECTED_MANIFEST_SHA256
    commit_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    configs: list[tuple[str, int, int, int, int]] = [
        ("unchunked", 0, 2048, 2048, 0),
    ]
    for csz in (128, 256, 512, 1024, 2048):
        for bgt in (256, 512, 1024, 2048):
            if bgt >= csz:
                prof = 1 if (csz == 256 and bgt == 512) else 0
                configs.append((f"c{csz}_b{bgt}", 1, csz, bgt, prof))

    results: list[dict[str, Any]] = []
    mechanism_profile: dict[str, Any] | None = None
    for idx, (lbl, en, csz, bgt, prof) in enumerate(configs):
        out_f = OUT_DIR / f"worker_{idx:02d}_{lbl}.json"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HOME"] = env.get("HF_HOME", "/var/tmp/arrhat_models/hf_cache")
        subprocess.run(
            [
                sys.executable,
                "-B",
                __file__,
                "--worker",
                lbl,
                str(en),
                str(csz),
                str(bgt),
                "3",
                str(prof),
                str(out_f),
            ],
            cwd=str(ROOT),
            env=env,
            check=True,
        )
        data = dict(json.loads(out_f.read_text(encoding="utf-8")))
        if "mechanism_profile" in data:
            mechanism_profile = data.pop("mechanism_profile")
        results.append(data)
        m = data["metrics"]
        print(
            f"[{lbl:10s}] TTFT50={m['ttft_p50_ms']['mean']:6.2f} "
            f"TTFT99={m['ttft_p99_ms']['mean']:6.2f} "
            f"ITL50={m['active_decode_itl_p50_ms']['mean']:5.2f} "
            f"ITL99={m['active_decode_itl_p99_ms']['mean']:5.2f} "
            f"TP={m['aggregate_throughput_tok_s']['mean']:7.2f} "
            f"chunks={data['chunks_per_long_prompt_mean']} "
            f"ok={data['completed_requests_total']}/144 fb={data['graph_fallback_count_max']}",
            flush=True,
        )

    base_ttft99 = float(results[0]["metrics"]["ttft_p99_ms"]["mean"])
    base_itl99 = float(results[0]["metrics"]["active_decode_itl_p99_ms"]["mean"])

    # Compute Pareto frontier minimizing (ttft_p99_ms.mean, active_decode_itl_p99_ms.mean)
    for r in results:
        t99 = float(r["metrics"]["ttft_p99_ms"]["mean"])
        i99 = float(r["metrics"]["active_decode_itl_p99_ms"]["mean"])
        dt_pct = (t99 - base_ttft99) / base_ttft99 * 100.0
        di_pct = (i99 - base_itl99) / base_itl99 * 100.0
        r["ttft_p99_delta_pct_vs_unchunked"] = round(dt_pct, 2)
        r["itl_p99_delta_pct_vs_unchunked"] = round(di_pct, 2)
        r["meets_b1_target"] = bool(r["enable_chunked_prefill"] and dt_pct <= 50.0 and i99 <= 25.0)

    for r in results:
        t99 = float(r["metrics"]["ttft_p99_ms"]["mean"])
        i99 = float(r["metrics"]["active_decode_itl_p99_ms"]["mean"])
        dominated = any(
            (o["label"] != r["label"])
            and float(o["metrics"]["ttft_p99_ms"]["mean"]) <= t99
            and float(o["metrics"]["active_decode_itl_p99_ms"]["mean"]) <= i99
            and (
                float(o["metrics"]["ttft_p99_ms"]["mean"]) < t99
                or float(o["metrics"]["active_decode_itl_p99_ms"]["mean"]) < i99
            )
            for o in results
        )
        r["is_pareto_optimal"] = not dominated

    summary = {
        "task": "Phase 30 B1 (Stage 1): Mechanism Profile & Chunked-Prefill Sweep",
        "commit": commit_sha,
        "manifest_sha256": m_sha,
        "hardware": "NVIDIA GeForce RTX 5090 (sm_120, single-GPU)",
        "model": MODEL_ID,
        "n_runs_per_config": 3,
        "unchunked_baseline_ttft_p99_ms_mean": round(base_ttft99, 4),
        "unchunked_baseline_itl_p99_ms_mean": round(base_itl99, 4),
        "b1_acceptance_target": "TTFT p99 <= +50% vs unchunked AND ITL p99 <= 25.0 ms",
        "any_config_meets_b1_target": any(r["meets_b1_target"] for r in results),
        "mechanism_profile": mechanism_profile,
        "pareto_frontier_labels": [r["label"] for r in results if r["is_pareto_optimal"]],
        "configs": results,
    }
    (OUT_DIR / "b1_sweep_raw.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"B1 SWEEP DONE: any_meets_target={summary['any_config_meets_b1_target']} | "
        f"pareto={summary['pareto_frontier_labels']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker",
        nargs=7,
        metavar=("LABEL", "EN", "CHUNK", "BUDGET", "N_RUNS", "PROF", "OUT_JSON"),
    )
    args = parser.parse_args()
    if args.worker:
        _run_worker(
            args.worker[0],
            int(args.worker[1]),
            int(args.worker[2]),
            int(args.worker[3]),
            int(args.worker[4]),
            int(args.worker[5]),
            Path(args.worker[6]),
        )
    else:
        _run_driver()


if __name__ == "__main__":
    main()
