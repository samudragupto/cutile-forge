"""Phase 29G Item 5: External comparison vs pinned vLLM 0.34.0 & SGLang 0.5.23 on Qwen/Qwen2.5-0.5B FP16."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = ROOT / "phase29"
ENV_JSON_PATH = PHASE29_DIR / "env" / "external_baseline_env.json"
MANIFEST_PATH = PHASE29_DIR / "baseline_v500" / "effective_http_workloads_manifest.json"
EXPECTED_MANIFEST_SHA256 = "449a42bb2c3af104241c4491485fa93149a770e935a07657e496370abd38dcd7"
OUT_DIR = PHASE29_DIR / "29g_eval" / "external_comparison"
RAW_LOG_DIR = OUT_DIR / "raw_logs"
EVALUATED_KERNEL_COMMIT = "76df6560e64db8909a913fef3c96683684d06a10"

CUTILE_PY = Path("/home/arrhat/cutile-forge/.venv/bin/python")
VLLM_PY = Path("/var/tmp/arrhat_models/venvs/vllm_env/bin/python")
SGLANG_PY = Path("/var/tmp/arrhat_models/venvs/sglang_env/bin/python")
QWEN_SNAPSHOT = Path(
    "/var/tmp/arrhat_models/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
)
MODEL_ID = "Qwen/Qwen2.5-0.5B"
HF_CACHE = "/var/tmp/arrhat_models/hf_cache"

TENANT_API_KEYS: dict[str, str] = {
    "sk-shared": "tenant_shared_bench",
    "sk-alpha": "tenant_alpha",
    "sk-beta": "tenant_beta",
    "sk-gamma": "tenant_gamma",
}
KEYS_BY_TENANT: dict[str, str] = {tid: key for key, tid in TENANT_API_KEYS.items()}

T_0975_DF2 = 4.302653  # t_{0.975, df=2} for N=3


def _git_rev(spec: str) -> str:
    return subprocess.check_output(["git", "rev-parse", spec], cwd=ROOT, text=True).strip()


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


def _summarize_n3(vals: list[float], decimals: int = 4) -> dict[str, Any]:
    n = len(vals)
    assert n >= 1
    mean_v = sum(vals) / float(n)
    sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / float(max(1, n - 1)))
    half = T_0975_DF2 * sd_v / math.sqrt(float(n)) if n == 3 else 0.0
    s_vals = sorted(vals)
    return {
        "n": n,
        "raw_runs": [round(v, decimals) for v in vals],
        "mean": round(mean_v, decimals),
        "median": round(_percentile(s_vals, 50.0), decimals),
        "std": round(sd_v, decimals),
        "min": round(s_vals[0], decimals),
        "max": round(s_vals[-1], decimals),
        "ci95_low": round(mean_v - half, decimals),
        "ci95_high": round(mean_v + half, decimals),
    }


def _probe_env_drift() -> dict[str, Any]:
    pinned = json.loads(ENV_JSON_PATH.read_text(encoding="utf-8"))
    probe_code = (
        "import importlib.metadata as m, json, sys, torch; "
        "pkgs = ['vllm','sglang','torch','transformers','flashinfer-python','triton','cuda-tile','pytest','fastapi','uvicorn']; "
        "out = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda_build': torch.version.cuda, "
        "'cuda_available': bool(torch.cuda.is_available()), 'packages': {}}; "
        "\nfor p in pkgs:\n"
        "  try:\n"
        "    out['packages'][p] = m.version(p)\n"
        "  except m.PackageNotFoundError:\n"
        "    pass\n"
        "print(json.dumps(out))"
    )
    current: dict[str, Any] = {}
    diffs: list[dict[str, Any]] = []
    for env_key, py_bin in (
        ("vllm_env", VLLM_PY),
        ("sglang_env", SGLANG_PY),
        ("cutile_env", CUTILE_PY),
    ):
        raw = subprocess.check_output([str(py_bin), "-c", probe_code], text=True).strip()
        cur = json.loads(raw)
        current[env_key] = cur
        pin_sec = pinned[env_key]
        if cur["torch"] != pin_sec["torch"]:
            diffs.append(
                {
                    "env": env_key,
                    "field": "torch",
                    "pinned": pin_sec["torch"],
                    "current": cur["torch"],
                }
            )
        for pkg_name, pkg_meta in pin_sec["packages"].items():
            if "version" not in pkg_meta or pkg_name == "cutile_forge":
                continue
            cur_v = cur["packages"].get(pkg_name)
            if cur_v != pkg_meta["version"]:
                diffs.append(
                    {
                        "env": env_key,
                        "package": pkg_name,
                        "pinned": pkg_meta["version"],
                        "current": cur_v,
                    }
                )
    payload = {
        "pinned_env_file": str(ENV_JSON_PATH.relative_to(ROOT)),
        "drift_detected": len(diffs) > 0,
        "diffs": diffs,
        "current": current,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "version_pin_drift_check.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _serve_cutile_internal(port: int, chunked: int) -> None:
    import uvicorn

    from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app

    enable_chunked = bool(chunked)
    mgr = ModelLifecycleManager(vram_budget_mb=24576.0, target="sm_120", batch_wait_ms=1.5)
    mgr.load_model(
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
            enable_chunked_prefill=enable_chunked,
            prefill_chunk_size=256,
            max_num_batched_tokens=512,
        )
    )
    app = create_app(
        engine=None,
        model_id=MODEL_ID,
        model_manager=mgr,
        tenant_api_keys=TENANT_API_KEYS,
        enable_prefix_cache=True,
        max_batch_size=32,
        batch_wait_ms=1.5,
        max_concurrent_requests=64,
        max_prompt_tokens=4096,
        request_timeout_s=120.0,
        enable_chunked_prefill=enable_chunked,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="info", access_log=False)
    finally:
        mgr.close_all()


def _wait_gpu_clear(timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            return
        time.sleep(0.5)


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
    _wait_gpu_clear()


def _wait_server_ready(
    base_url: str,
    proc: subprocess.Popen[str],
    *,
    use_auth: bool = False,
    timeout_s: float = 180.0,
) -> str:
    headers = {"Authorization": "Bearer sk-shared"} if use_auth else {}
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            r = httpx.get(f"{base_url}/v1/models", headers=headers, timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                models = data.get("data") or []
                if models:
                    return str(models[0].get("id", MODEL_ID))
                return MODEL_ID
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


async def _replay_trace(
    base_url: str,
    model_name: str,
    reqs: list[dict[str, Any]],
    *,
    use_auth: bool,
) -> tuple[list[dict[str, Any]], float]:
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=0)
    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=120.0) as client:

        async def _one(r: dict[str, Any]) -> dict[str, Any]:
            target_s = float(r["arrival_time_ms"]) / 1000.0
            rel_s = time.perf_counter() - t0
            if target_s > rel_s:
                await asyncio.sleep(target_s - rel_s)

            headers: dict[str, str] = {"Connection": "close"}
            if use_auth:
                headers["Authorization"] = f"Bearer {KEYS_BY_TENANT[r['tenant_id']]}"

            t_send = time.perf_counter()
            ttft_ms: float | None = None
            chunk_times: list[float] = []
            chunks_text: list[str] = []
            comp_tokens = 0
            prompt_tokens = 0
            finish_reason = ""
            err_text = ""

            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": model_name,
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
                            content = delta.get("content")
                            if content is not None and content != "":
                                t_now = time.perf_counter()
                                if ttft_ms is None:
                                    ttft_ms = (t_now - t_send) * 1000.0
                                chunk_times.append(t_now)
                                chunks_text.append(str(content))
                            if choices[0].get("finish_reason"):
                                finish_reason = str(choices[0]["finish_reason"])
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                            comp_tokens = int(usage["completion_tokens"])
                            prompt_tokens = int(usage.get("prompt_tokens") or 0)

            t_done = time.perf_counter()
            intervals = [
                (chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))
            ]
            return {
                "request_id": r["request_id"],
                "bucket": r["bucket"],
                "status_code": status,
                "error": err_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens or len(chunk_times),
                "ttft_ms": ttft_ms,
                "e2e_ms": (t_done - t_send) * 1000.0,
                "itl_ms_list": intervals,
            }

        results = list(await asyncio.gather(*(_one(req) for req in reqs)))
    wall_s = time.perf_counter() - t0
    return results, wall_s


def _analyze_run(run_idx: int, res_list: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    offered = len(res_list)
    completed = [r for r in res_list if r["status_code"] == 200 and r["ttft_ms"] is not None]
    total_tokens = sum(int(r["completion_tokens"]) for r in completed)
    ttfts = sorted(float(r["ttft_ms"]) for r in completed)
    itls = sorted(float(dt) for r in completed for dt in r["itl_ms_list"])
    return {
        "run_idx": run_idx,
        "offered_requests": offered,
        "completed_requests": len(completed),
        "failed_requests": offered - len(completed),
        "total_completion_tokens": total_tokens,
        "wall_time_s": round(wall_s, 6),
        "aggregate_throughput_tok_s": round(total_tokens / max(1e-9, wall_s), 4),
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 4),
        "ttft_p99_ms": round(_percentile(ttfts, 99.0), 4),
        "active_decode_itl_p50_ms": round(_percentile(itls, 50.0), 4),
        "active_decode_itl_p99_ms": round(_percentile(itls, 99.0), 4),
        "itl_samples_count": len(itls),
    }


def _benchmark_engine(
    engine_id: str,
    label: str,
    cmd_builder: Any,
    use_auth: bool,
    workloads: dict[str, list[dict[str, Any]]],
    n_runs: int = 3,
) -> dict[str, Any]:
    _wait_gpu_clear()
    port = _free_port()
    cmd, env_extra = cmd_builder(port)
    env = dict(os.environ)
    env["HF_HOME"] = HF_CACHE
    env["HF_HUB_OFFLINE"] = "1"
    env.update(env_extra)

    RAW_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stdout_log = RAW_LOG_DIR / f"{engine_id}_server.stdout.log"
    stderr_log = RAW_LOG_DIR / f"{engine_id}_server.stderr.log"

    with (
        stdout_log.open("w", encoding="utf-8") as f_out,
        stderr_log.open("w", encoding="utf-8") as f_err,
    ):
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=f_out,
            stderr=f_err,
            text=True,
            start_new_session=True,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            served_model = _wait_server_ready(base_url, proc, use_auth=use_auth, timeout_s=180.0)
            wl_results: dict[str, Any] = {}
            for wl_name, reqs in workloads.items():
                # 1 warmup run (not recorded in timed aggregates)
                _, _ = asyncio.run(_replay_trace(base_url, served_model, reqs, use_auth=use_auth))
                time.sleep(1.0)

                raw_path = RAW_LOG_DIR / f"{engine_id}_{wl_name}_runs.jsonl"
                runs_summary: list[dict[str, Any]] = []
                with raw_path.open("w", encoding="utf-8") as f_raw:
                    for r_idx in range(1, n_runs + 1):
                        res_list, wall_s = asyncio.run(
                            _replay_trace(base_url, served_model, reqs, use_auth=use_auth)
                        )
                        summary = _analyze_run(r_idx, res_list, wall_s)
                        assert summary["failed_requests"] == 0, (
                            f"{engine_id} {wl_name} run {r_idx} had failures: "
                            f"{[r['error'] for r in res_list if r['status_code'] != 200][:2]}"
                        )
                        runs_summary.append(summary)
                        f_raw.write(
                            json.dumps(
                                {
                                    "engine": engine_id,
                                    "workload": wl_name,
                                    "run_idx": r_idx,
                                    "summary": summary,
                                    "requests": [
                                        {k: v for k, v in r.items() if k != "itl_ms_list"}
                                        for r in res_list
                                    ],
                                }
                            )
                            + "\n"
                        )
                        time.sleep(0.5)

                wl_results[wl_name] = {
                    "n_runs": n_runs,
                    "offered_per_run": len(reqs),
                    "completed_total": sum(r["completed_requests"] for r in runs_summary),
                    "offered_total": sum(r["offered_requests"] for r in runs_summary),
                    "throughput_tok_s": _summarize_n3(
                        [r["aggregate_throughput_tok_s"] for r in runs_summary], decimals=2
                    ),
                    "ttft_p50_ms": _summarize_n3(
                        [r["ttft_p50_ms"] for r in runs_summary], decimals=2
                    ),
                    "ttft_p99_ms": _summarize_n3(
                        [r["ttft_p99_ms"] for r in runs_summary], decimals=2
                    ),
                    "itl_p50_ms": _summarize_n3(
                        [r["active_decode_itl_p50_ms"] for r in runs_summary], decimals=2
                    ),
                    "itl_p99_ms": _summarize_n3(
                        [r["active_decode_itl_p99_ms"] for r in runs_summary], decimals=2
                    ),
                    "raw_runs": runs_summary,
                    "raw_jsonl": str(raw_path.relative_to(ROOT)),
                }
        finally:
            _stop_server(proc)

    return {
        "engine_id": engine_id,
        "label": label,
        "served_model": served_model,
        "server_stdout_log": str(stdout_log.relative_to(ROOT)),
        "server_stderr_log": str(stderr_log.relative_to(ROOT)),
        "workloads": wl_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve-cutile-internal", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--chunked", type=int, default=0)
    args = parser.parse_args()

    if args.serve_cutile_internal:
        _serve_cutile_internal(args.port, args.chunked)
        return

    if args.probe_only:
        drift = _probe_env_drift()
        print(json.dumps({"drift_detected": drift["drift_detected"], "diffs": drift["diffs"]}))
        return

    import hashlib

    import cutile_forge

    mod_path = Path(cutile_forge.__file__).resolve()
    expected_prefix = (ROOT / "cutile_forge").resolve()
    if not str(mod_path).startswith(str(expected_prefix)):
        raise RuntimeError(f"Wrong cutile_forge imported: {mod_path}")

    head_sha = _git_rev("HEAD")
    tree_sha = _git_rev("HEAD:cutile_forge")
    expected_tree_sha = _git_rev(f"{EVALUATED_KERNEL_COMMIT}:cutile_forge")
    if tree_sha != expected_tree_sha:
        raise RuntimeError(f"cutile_forge tree SHA {tree_sha} != {expected_tree_sha}")

    manifest_bytes = MANIFEST_PATH.read_text(encoding="utf-8")
    m_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    assert m_sha == EXPECTED_MANIFEST_SHA256, f"Manifest SHA mismatch: {m_sha}"
    eff = json.loads(manifest_bytes)
    workloads = {
        "shared_prefix_workload": eff["shared_prefix_workload"],
        "mixed_length_trace": eff["mixed_length_trace"],
    }

    drift = _probe_env_drift()

    configs = [
        (
            "cutile_default",
            "CuTileForge v5.1.0 (`pc=True`, `chunked=False` default)",
            lambda p: (
                [
                    str(CUTILE_PY),
                    str(Path(__file__).resolve()),
                    "--serve-cutile-internal",
                    "--port",
                    str(p),
                    "--chunked",
                    "0",
                ],
                {"PYTHONPATH": str(ROOT)},
            ),
            True,
        ),
        (
            "cutile_chunked",
            "CuTileForge v5.1.0 (`pc=True`, `chunked=True` opt-in)",
            lambda p: (
                [
                    str(CUTILE_PY),
                    str(Path(__file__).resolve()),
                    "--serve-cutile-internal",
                    "--port",
                    str(p),
                    "--chunked",
                    "1",
                ],
                {"PYTHONPATH": str(ROOT)},
            ),
            True,
        ),
        (
            "vllm_0_34_0",
            "vLLM 0.34.0 (`enable-prefix-caching`, `enable-chunked-prefill`)",
            lambda p: (
                [
                    str(VLLM_PY),
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    str(QWEN_SNAPSHOT),
                    "--served-model-name",
                    MODEL_ID,
                    "--dtype",
                    "float16",
                    "--enable-prefix-caching",
                    "--enable-chunked-prefill",
                    "--gpu-memory-utilization",
                    "0.4",
                    "--max-model-len",
                    "4096",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(p),
                ],
                {},
            ),
            False,
        ),
        (
            "sglang_0_5_23",
            "SGLang 0.5.23 (`RadixAttention` + `chunked-prefill` default)",
            lambda p: (
                [
                    str(SGLANG_PY),
                    "-m",
                    "sglang.launch_server",
                    "--model-path",
                    str(QWEN_SNAPSHOT),
                    "--served-model-name",
                    MODEL_ID,
                    "--dtype",
                    "float16",
                    "--mem-fraction-static",
                    "0.4",
                    "--context-length",
                    "4096",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(p),
                ],
                {},
            ),
            False,
        ),
    ]

    engines_out: list[dict[str, Any]] = []
    for eid, lbl, cb, auth in configs:
        engines_out.append(_benchmark_engine(eid, lbl, cb, auth, workloads, n_runs=3))

    payload = {
        "schema_version": "phase29g_external_comparison_v1",
        "imported_cutile_forge_file": str(mod_path),
        "commit": head_sha,
        "cutile_forge_tree": tree_sha,
        "evaluated_kernel_commit": EVALUATED_KERNEL_COMMIT,
        "model": MODEL_ID,
        "qwen_snapshot": str(QWEN_SNAPSHOT),
        "workloads_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "workloads_manifest_sha256": m_sha,
        "n_runs": 3,
        "version_pin_drift_detected": drift["drift_detected"],
        "version_pin_drift_file": "phase29/29g_eval/external_comparison/version_pin_drift_check.json",
        "engines": engines_out,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "external_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Phase 29G External Engine Comparison (`Qwen/Qwen2.5-0.5B` FP16)",
        "",
        f"- **Imported `cutile_forge`:** `{payload['imported_cutile_forge_file']}`",
        f"- **Commit / Tree:** `{head_sha}` / `{tree_sha}` (`== 76df656`)",
        f"- **Pinned Version Drift (`external_baseline_env.json`):** `drift_detected={drift['drift_detected']}` ([version_pin_drift_check.json](version_pin_drift_check.json))",
        f"- **Workloads Manifest:** `{payload['workloads_manifest']}` (`sha256:{m_sha}`; `N = 3` timed runs + `1` warmup per engine/workload via `/v1/chat/completions` SSE)",
        "",
    ]

    for wl_name, wl_title in (
        ("shared_prefix_workload", "Shared-Prefix Workload (32 reqs/run, `max_tokens=32`)"),
        ("mixed_length_trace", "Mixed-Length Trace (48 reqs/run, `max_tokens in {32,48,64}`)"),
    ):
        md.extend(
            [
                f"## {wl_title}",
                "",
                "| Engine | Completed | Throughput tok/s Mean `[95% CI]` (Med) | TTFT p50 ms Mean `[95% CI]` | TTFT p99 ms Mean `[95% CI]` | ITL p50 ms Mean `[95% CI]` | ITL p99 ms Mean `[95% CI]` |",
                "|---|---:|---|---|---|---|---|",
            ]
        )
        for eng in engines_out:
            w = eng["workloads"][wl_name]
            tp = w["throughput_tok_s"]
            t50 = w["ttft_p50_ms"]
            t99 = w["ttft_p99_ms"]
            i50 = w["itl_p50_ms"]
            i99 = w["itl_p99_ms"]
            md.append(
                f"| {eng['label']} | {w['completed_total']}/{w['offered_total']} | "
                f"**{tp['mean']:.2f}** `[{tp['ci95_low']:.2f}, {tp['ci95_high']:.2f}]` ({tp['median']:.2f}) | "
                f"{t50['mean']:.2f} `[{t50['ci95_low']:.2f}, {t50['ci95_high']:.2f}]` | "
                f"{t99['mean']:.2f} `[{t99['ci95_low']:.2f}, {t99['ci95_high']:.2f}]` | "
                f"{i50['mean']:.2f} `[{i50['ci95_low']:.2f}, {i50['ci95_high']:.2f}]` | "
                f"{i99['mean']:.2f} `[{i99['ci95_low']:.2f}, {i99['ci95_high']:.2f}]` |"
            )
        md.append("")

    md.extend(["## Raw Server & Request Logs", ""])
    for eng in engines_out:
        md.append(
            f"- **{eng['engine_id']}**: `{eng['server_stdout_log']}`, `{eng['server_stderr_log']}`, "
            + ", ".join(f"`{w['raw_jsonl']}`" for w in eng["workloads"].values())
        )

    md_path = OUT_DIR / "external_comparison.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        json.dumps({"drift_detected": drift["drift_detected"], "report": str(json_path)}, indent=2)
    )


if __name__ == "__main__":
    main()
