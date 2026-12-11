"""Phase 30 B1 (Stage 2): N=7 paired HTTP validation of c512_b2048 vs unchunked + heldout parity."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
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
HELDOUT_CHUNK_SIZES = (24, 50, 64, 256, 512)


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


def _boot_server_with_pc(
    *,
    enable_prefix_cache: bool,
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
            enable_prefix_cache=enable_prefix_cache,
            radix_cache_entries=64 if enable_prefix_cache else 0,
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
        enable_prefix_cache=enable_prefix_cache,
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


def _run_http_worker(
    label: str,
    enable_pc: int,
    enable_chunked: int,
    chunk_size: int,
    budget: int,
    n_runs: int,
    run_standalone: int,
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
    mx_manifest = eff_manifest["mixed_length_trace"]

    mgr, entry, observer, srv, th, base_url = _boot_server_with_pc(
        enable_prefix_cache=bool(enable_pc),
        enable_chunked_prefill=bool(enable_chunked),
        prefill_chunk_size=chunk_size,
        max_num_batched_tokens=budget,
    )
    mx_runs: list[dict[str, Any]] = []
    hashes_per_run: list[dict[str, str]] = []
    standalone_hashes: dict[str, str] | None = None
    try:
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
            run_rec, req_hashes = _analyze_run(
                k, "mixed_length_trace", res_list, wall_s, observer, delta_m, peak_alloc, peak_resv
            )
            assert run_rec["completed_requests"] == 48
            assert run_rec["rejected_or_failed_requests"] == 0
            assert run_rec["chunk_and_prefix_metrics"]["leaked_blocks"] == 0
            assert run_rec["graph_fallback_count"] == 0
            mx_runs.append(run_rec)
            hashes_per_run.append(req_hashes)

        if run_standalone == 1:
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
            standalone_hashes = {r["request_id"]: str(r["output_sha256"]) for r in seq_res}
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "label": label,
                "enable_prefix_cache": bool(enable_pc),
                "enable_chunked_prefill": bool(enable_chunked),
                "prefill_chunk_size": chunk_size,
                "max_num_batched_tokens": budget,
                "imported_cutile_forge_path": imported_pkg,
                "runs": mx_runs,
                "summary": _aggregate_mode(mx_runs),
                "hashes_per_run": hashes_per_run,
                "standalone_hashes": standalone_hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _run_heldout_worker(out_json: Path) -> None:
    imported_pkg = _isolate_and_verify()

    from transformers import AutoModelForCausalLM

    import benchmarks.production.eval_phase29c_heldout_and_dispatch_audit as ep29c_ho
    from benchmarks.production.eval_phase29c_http_treatment import _clear_cuda
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    ep29c_ho.CHUNK_SIZES = HELDOUT_CHUNK_SIZES

    hp_path = PHASE29_DIR / "workloads" / "heldout_prompts.json"
    hp_bytes = hp_path.read_bytes()
    hp_sha = hashlib.sha256(hp_bytes).hexdigest()
    prompts = json.loads(hp_bytes.decode("utf-8"))["prompts"]

    _clear_cuda()
    mdl_cls: Any = AutoModelForCausalLM
    hf_m = mdl_cls.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.float16).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()

    cfg: Any = graph.blocks[0]
    formats = ("fp16", "bf16", "fp8_e4m3fn")
    cold_all: list[dict[str, Any]] = []
    warm_all: list[dict[str, Any]] = []
    total_mm = 0
    for fmt in formats:
        c_res, w_res, mm = ep29c_ho._run_heldout_format(fmt, graph, weights, cfg, prompts)
        cold_all.extend(c_res)
        warm_all.extend(w_res)
        total_mm += mm

    fp16_rows = [r for r in cold_all if r["kv_dtype"] == "fp16"]
    bf16_rows = [r for r in cold_all if r["kv_dtype"] == "bf16"]
    fp8_rows = [r for r in cold_all if r["kv_dtype"] == "fp8_e4m3fn"]
    cold_29c = [r for r in cold_all if int(r["chunk_size"]) in (24, 50, 64, 256)]
    warm_29c = [r for r in warm_all if int(r["chunk_size"]) in (24, 50, 64, 256)]
    cold_512 = [r for r in cold_all if int(r["chunk_size"]) == 512]
    warm_512 = [r for r in warm_all if int(r["chunk_size"]) == 512]

    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    out_payload = {
        "schema_version": "phase30_b1_heldout_parity_v1",
        "code_commit_sha": head_sha,
        "imported_cutile_forge_path": imported_pkg,
        "model": MODEL_ID,
        "heldout_prompts_file": "phase29/workloads/heldout_prompts.json",
        "heldout_prompts_sha256": hp_sha,
        "chunk_sizes": list(HELDOUT_CHUNK_SIZES),
        "formats_tested": list(formats),
        "total_pairs_all": len(cold_all) + len(warm_all),
        "total_mismatches_all": total_mm,
        "base_29c_subset": {
            "chunk_sizes": [24, 50, 64, 256],
            "cold_pairs": len(cold_29c),
            "warm_pairs": len(warm_29c),
            "total_pairs": len(cold_29c) + len(warm_29c),
            "mismatches": sum(int(r["token_mismatches"]) for r in cold_29c + warm_29c),
        },
        "chunk_512_subset": {
            "chunk_sizes": [512],
            "cold_pairs": len(cold_512),
            "warm_pairs": len(warm_512),
            "total_pairs": len(cold_512) + len(warm_512),
            "mismatches": sum(int(r["token_mismatches"]) for r in cold_512 + warm_512),
        },
        "fp16_logits_min_cosine": min(r["logits_fp64_cosine"] for r in fp16_rows),
        "fp16_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in fp16_rows),
        "bf16_logits_min_cosine": min(r["logits_fp64_cosine"] for r in bf16_rows),
        "bf16_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in bf16_rows),
        "fp8_logits_min_cosine": min(r["logits_fp64_cosine"] for r in fp8_rows),
        "fp8_logits_max_abs_diff": max(r["logits_max_abs_diff"] for r in fp8_rows),
        "cold_chunked_results": cold_all,
        "warm_prefix_chunked_results": warm_all,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


def _spawn_worker(args_list: list[str], desc: str) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list]
    print(f"[run] {desc}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({desc}) exit={proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-http", action="store_true")
    parser.add_argument("--worker-heldout", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--enable-pc", type=int, default=1)
    parser.add_argument("--enable-chunked", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--n-runs", type=int, default=7)
    parser.add_argument("--run-standalone", type=int, default=0)
    parser.add_argument("--out-json", default="")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.worker_http:
        _run_http_worker(
            args.label,
            args.enable_pc,
            args.enable_chunked,
            args.chunk_size,
            args.budget,
            args.n_runs,
            args.run_standalone,
            Path(args.out_json),
        )
        return

    if args.worker_heldout:
        _run_heldout_worker(Path(args.out_json))
        return

    imported_pkg = _isolate_and_verify()
    manifest_path = BASELINE_DIR / "effective_http_workloads_manifest.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert manifest_sha == EXPECTED_MANIFEST_SHA256, f"Manifest SHA mismatch: {manifest_sha}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unchunked_json = OUT_DIR / "n7_unchunked_pcTrue.json"
    winner_pc_true_json = OUT_DIR / "n7_c512_b2048_pcTrue.json"
    winner_pc_false_json = OUT_DIR / "n7_c512_b2048_pcFalse.json"
    heldout_json = OUT_DIR / "heldout_parity_b1.json"

    if not args.aggregate_only:
        _spawn_worker(
            [
                "--worker-http",
                "--label",
                "unchunked_pcTrue",
                "--enable-pc",
                "1",
                "--enable-chunked",
                "0",
                "--chunk-size",
                "0",
                "--budget",
                "0",
                "--n-runs",
                "7",
                "--run-standalone",
                "0",
                "--out-json",
                str(unchunked_json),
            ],
            "N=7 unchunked pc=True",
        )
        _spawn_worker(
            [
                "--worker-http",
                "--label",
                "c512_b2048_pcTrue",
                "--enable-pc",
                "1",
                "--enable-chunked",
                "1",
                "--chunk-size",
                "512",
                "--budget",
                "2048",
                "--n-runs",
                "7",
                "--run-standalone",
                "1",
                "--out-json",
                str(winner_pc_true_json),
            ],
            "N=7 c512_b2048 pc=True + standalone",
        )
        _spawn_worker(
            [
                "--worker-http",
                "--label",
                "c512_b2048_pcFalse",
                "--enable-pc",
                "0",
                "--enable-chunked",
                "1",
                "--chunk-size",
                "512",
                "--budget",
                "2048",
                "--n-runs",
                "7",
                "--run-standalone",
                "0",
                "--out-json",
                str(winner_pc_false_json),
            ],
            "N=7 c512_b2048 pc=False",
        )
        _spawn_worker(
            ["--worker-heldout", "--out-json", str(heldout_json)],
            "Held-out chunked parity [24,50,64,256,512]",
        )

    from benchmarks.production.eval_phase29c_http_treatment import (
        _paired_improvement_stats,
        _paired_overhead_pct,
    )

    d_unch = json.loads(unchunked_json.read_text(encoding="utf-8"))
    d_win_t = json.loads(winner_pc_true_json.read_text(encoding="utf-8"))
    d_win_f = json.loads(winner_pc_false_json.read_text(encoding="utf-8"))
    d_ho = json.loads(heldout_json.read_text(encoding="utf-8"))

    standalone = d_win_t["standalone_hashes"]
    assert standalone is not None and len(standalone) == 48

    def _count_mm(hashes_list: list[dict[str, str]]) -> tuple[int, int]:
        mm = 0
        tot = 0
        for run_h in hashes_list:
            for rid, h in run_h.items():
                tot += 1
                if h != standalone[rid]:
                    mm += 1
        return mm, tot

    mm_wt, tot_wt = _count_mm(d_win_t["hashes_per_run"])
    mm_wf, tot_wf = _count_mm(d_win_f["hashes_per_run"])
    mm_un, tot_un = _count_mm(d_unch["hashes_per_run"])
    assert tot_wt + tot_wf == 672
    assert mm_wt + mm_wf == 0, f"Isolation mismatches in chunked runs: {mm_wt + mm_wf}"
    assert mm_un == 0, f"Isolation mismatches in unchunked runs: {mm_un}"

    runs_un = d_unch["runs"]
    runs_wt = d_win_t["runs"]
    runs_wf = d_win_f["runs"]

    paired_vs_unchunked = {
        "active_decode_itl_p99": _paired_improvement_stats(
            runs_wt, runs_un, "active_decode_itl_p99_ms", higher_is_better=False, target_pct=25.0
        ),
        "overlapping_itl_p99": (
            _paired_improvement_stats(
                runs_wt, runs_un, "overlapping_itl_p99_ms", higher_is_better=False
            )
            if all(float(r["overlapping_itl_p99_ms"]) > 0.0 for r in runs_un)
            else {
                "note": "unchunked overlapping_itl_p99_ms == 0.0 (zero chunk windows)",
                "c512_b2048_overlapping_itl_p99_ms": d_win_t["summary"]["metrics"][
                    "overlapping_itl_p99_ms"
                ],
            }
        ),
        "ttft_p99_change_pct": _paired_overhead_pct(
            runs_wt, runs_un, "ttft_p99_ms", higher_is_worse=True
        ),
        "ttft_p50_change_pct": _paired_overhead_pct(
            runs_wt, runs_un, "ttft_p50_ms", higher_is_worse=True
        ),
        "throughput_loss_pct": _paired_overhead_pct(
            runs_wt, runs_un, "aggregate_throughput_tok_s", higher_is_worse=False
        ),
        "peak_vram_overhead_pct": _paired_overhead_pct(
            runs_wt, runs_un, "peak_vram_allocated_mb", higher_is_worse=True
        ),
    }
    paired_vs_pc_false = {
        "throughput_loss_pct": _paired_overhead_pct(
            runs_wt, runs_wf, "aggregate_throughput_tok_s", higher_is_worse=False
        ),
        "ttft_p50_overhead_pct": _paired_overhead_pct(
            runs_wt, runs_wf, "ttft_p50_ms", higher_is_worse=True
        ),
        "ttft_p99_change_pct": _paired_overhead_pct(
            runs_wt, runs_wf, "ttft_p99_ms", higher_is_worse=True
        ),
        "peak_vram_overhead_pct": _paired_overhead_pct(
            runs_wt, runs_wf, "peak_vram_allocated_mb", higher_is_worse=True
        ),
    }

    b1_ttft_p99_mean_pct = float(paired_vs_unchunked["ttft_p99_change_pct"]["summary"]["mean"])
    b1_ttft_p99_ratio_pct = round(
        (
            float(d_win_t["summary"]["metrics"]["ttft_p99_ms"]["mean"])
            - float(d_unch["summary"]["metrics"]["ttft_p99_ms"]["mean"])
        )
        / float(d_unch["summary"]["metrics"]["ttft_p99_ms"]["mean"])
        * 100.0,
        4,
    )
    b1_itl_p99_mean = float(d_win_t["summary"]["metrics"]["active_decode_itl_p99_ms"]["mean"])
    b1_itl_p99_max = float(d_win_t["summary"]["metrics"]["active_decode_itl_p99_ms"]["max"])

    gates = {
        "b1_ttft_p99_vs_unchunked_le_50pct": {
            "paired_mean_pct": round(b1_ttft_p99_mean_pct, 4),
            "ratio_of_means_pct": b1_ttft_p99_ratio_pct,
            "threshold_pct": 50.0,
            "pass": b1_ttft_p99_mean_pct <= 50.0 and b1_ttft_p99_ratio_pct <= 50.0,
        },
        "b1_itl_p99_le_25ms": {
            "mean_ms": b1_itl_p99_mean,
            "max_ms": b1_itl_p99_max,
            "threshold_ms": 25.0,
            "pass": b1_itl_p99_mean <= 25.0 and b1_itl_p99_max <= 25.0,
        },
        "isolation_0_of_672": {
            "chunked_mismatches": mm_wt + mm_wf,
            "chunked_total": tot_wt + tot_wf,
            "unchunked_mismatches": mm_un,
            "unchunked_total": tot_un,
            "pass": (mm_wt + mm_wf) == 0 and mm_un == 0,
        },
        "heldout_parity": {
            "base_29c_0_of_112": d_ho["base_29c_subset"],
            "chunk_512_subset": d_ho["chunk_512_subset"],
            "total_mismatches_all": d_ho["total_mismatches_all"],
            "pass": d_ho["total_mismatches_all"] == 0,
        },
    }

    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    combined = {
        "schema_version": "phase30_b1_c512_b2048_n7_v1",
        "code_commit_sha": head_sha,
        "imported_cutile_forge_path": imported_pkg,
        "effective_manifest_sha256": manifest_sha,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": MODEL_ID,
        "unchunked_pcTrue": {k: v for k, v in d_unch.items() if k != "hashes_per_run"},
        "c512_b2048_pcTrue": {
            k: v for k, v in d_win_t.items() if k not in ("hashes_per_run", "standalone_hashes")
        },
        "c512_b2048_pcFalse": {k: v for k, v in d_win_f.items() if k != "hashes_per_run"},
        "paired_vs_unchunked_pcTrue": paired_vs_unchunked,
        "paired_vs_c512_b2048_pcFalse": paired_vs_pc_false,
        "heldout_parity_summary": {
            k: v
            for k, v in d_ho.items()
            if k not in ("cold_chunked_results", "warm_prefix_chunked_results")
        },
        "gates": gates,
    }
    combined_path = OUT_DIR / "b1_c512_b2048_n7.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    for p in (unchunked_json, winner_pc_true_json, winner_pc_false_json):
        if p.exists():
            p.unlink()

    print(json.dumps({"gates": gates, "paired_vs_unchunked": paired_vs_unchunked}, indent=2))
    assert all(bool(g["pass"]) for g in gates.values()), f"Gate failure: {gates}"


if __name__ == "__main__":
    main()
