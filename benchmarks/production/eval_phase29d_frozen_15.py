"""Canonical Phase 29D (`76df656`) Frozen 15/15 Performance Gate Re-Verification on RTX 5090."""

from __future__ import annotations

import gc
import json
import math
import os
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "phase29" / "29d_eval" / "frozen_15_check"
SERVING_OUT_DIR = OUT_DIR / "serving_c64"
FROZEN_V4_PATH = (
    ROOT
    / "benchmarks"
    / "validation_artifacts"
    / "v4.0.0"
    / "phase24_freeze"
    / "frozen_targets.json"
)
V500_RECON_PATH = (
    ROOT / "benchmarks" / "validation_artifacts" / "v5.0.0" / "frozen_15_gates_reconciliation.json"
)
PYTHON_BIN = Path("/home/arrhat/cutile-forge/.venv/bin/python")
EVALUATED_KERNEL_COMMIT = "76df6560e64db8909a913fef3c96683684d06a10"
MISTRAL_DIR = Path("/home/arrhat/models/mistral_7b_4bit")
MIXTRAL_DIR = Path("/var/tmp/arrhat_models/mixtral_8x7b_4bit")

T_CRIT_95 = {
    3: 4.302653,  # t_{0.975, df=2}
    5: 2.776445,  # t_{0.975, df=4}
}


class _HostSyncAudit(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.host_syncs: Counter[str] = Counter()

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        if name == "aten._local_scalar_dense.default":
            self.host_syncs[name] += 1
        return func(*args, **(kwargs or {}))


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _git_rev(spec: str) -> str:
    return subprocess.check_output(["git", "rev-parse", spec], cwd=ROOT, text=True).strip()


def _summarize_metric(values: list[float], *, decimals: int = 4) -> dict[str, Any]:
    n = len(values)
    assert n >= 1
    med = float(statistics.median(values))
    mean = float(statistics.mean(values))
    if n == 1:
        std = 0.0
        ci_low = mean
        ci_high = mean
    else:
        std = float(statistics.stdev(values))
        t_crit = T_CRIT_95[n]
        half_width = t_crit * std / math.sqrt(n)
        ci_low = mean - half_width
        ci_high = mean + half_width
    return {
        "raw_runs": [round(v, decimals) for v in values],
        "run_count": n,
        "after_median": round(med, decimals),
        "after_mean": round(mean, decimals),
        "after_std": round(std, decimals),
        "ci95_low": round(ci_low, decimals),
        "ci95_high": round(ci_high, decimals),
    }


def _check_gate(value: float, comparator: str, target: float) -> bool:
    if comparator == "<=":
        return value <= target
    if comparator == ">=":
        return value >= target
    raise ValueError(f"Unsupported comparator: {comparator}")


def _run_13_nonserving(frozen: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.inference import InferenceEngine
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.kernels.attention_gqa import flash_decoding_split_kv
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime import (
        NativeFP16DecoderRuntime,
        NativeModelRuntime,
        NativePagedKVCache,
    )

    p16 = [1, 415, 5565, 302, 4843, 349, 1280, 315, 2296, 396, 17204, 15262, 369, 1047, 368, 2563]
    p512 = (p16 * 32)[:512]
    p64 = [((i * 7 + 3) % 1000) + 10 for i in range(64)]
    p512_q = (p64 * 8)[:512]

    # 1. Mistral-7B-4bit
    _clear_cuda()
    torch.cuda.reset_peak_memory_stats()
    weights_m = load_gptq_weights(MISTRAL_DIR, device="cuda", pin_ddr5=False)
    model_m = Mistral7B(weights=weights_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    rt_m = NativeModelRuntime(
        model_m, max_seq_len=2048, kv_dtype="fp16", use_cuda_graph=True, max_batch_size=16
    )
    _ = rt_m.generate(p16, max_new_tokens=64)
    _ = rt_m.prefill(torch.tensor([p512], device="cuda", dtype=torch.long))
    torch.cuda.synchronize()
    mistral_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    pref512_runs: list[float] = []
    for _ in range(5):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        _ = rt_m.prefill(torch.tensor([p512], device="cuda", dtype=torch.long))
        e_ev.record()
        torch.cuda.synchronize()
        pref512_runs.append(float(s_ev.elapsed_time(e_ev)))

    ttft_runs: list[float] = []
    c1_runs: list[float] = []
    itl_p50_runs: list[float] = []
    for _ in range(5):
        _, st = rt_m.generate(p16, max_new_tokens=64, sync_interval=32)
        ttft_runs.append(float(st["prefill_ms"]))
        tok_s = float(st["decode_tok_s"])
        c1_runs.append(tok_s)
        itl_p50_runs.append(1000.0 / tok_s)

    batch_runs: dict[int, list[float]] = {}
    for c in (4, 16):
        bp = [p16 for _ in range(c)]
        _ = rt_m.generate_batch(bp, max_new_tokens=8)
        runs_c: list[float] = []
        for _ in range(5):
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            _ = rt_m.generate_batch(bp, max_new_tokens=64, sync_interval=32)
            e_ev.record()
            torch.cuda.synchronize()
            runs_c.append((c * 64) / (float(s_ev.elapsed_time(e_ev)) / 1000.0))
        batch_runs[c] = runs_c

    del rt_m, model_m, weights_m
    _clear_cuda()

    # 2. Qwen2.5-0.5B
    hf_q = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_q.eval()
    gq, wq = extract_hf_decoder_weights(hf_q, num_layers=None, device="cuda", dtype=torch.float16)
    del hf_q
    _clear_cuda()
    rt_q = NativeFP16DecoderRuntime(gq, wq, max_seq_len=512, kv_dtype="fp16", use_cuda_graph=True)
    _ = rt_q.generate(p64, max_new_tokens=64, sync_interval=32)
    q_pref_runs, q_dec_runs = [], []
    for _ in range(5):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        _ = rt_q.prefill(torch.tensor([p512_q], device="cuda", dtype=torch.long))
        e_ev.record()
        torch.cuda.synchronize()
        q_pref_runs.append(float(s_ev.elapsed_time(e_ev)))
        _, stq = rt_q.generate(p64, max_new_tokens=64, sync_interval=32)
        q_dec_runs.append(float(stq["decode_tok_s"]))
    q_fallback = int(rt_q.graph_fallback_count)
    del rt_q, wq, gq
    _clear_cuda()

    # 3. Mixtral-8x7B-GPTQ (N=5 runs)
    weights_mx = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=False)
    model_mx = Mistral7B(
        weights=weights_mx, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False)
    )
    eng_mx = InferenceEngine(model_mx, use_cuda_graph=False)
    mx_runs: list[float] = []
    _ = eng_mx.generate_ids(torch.tensor([p16], device="cuda"), max_new_tokens=8, temperature=0.0)
    for _ in range(5):
        t0 = time.perf_counter()
        _ = eng_mx.generate_ids(
            torch.tensor([p16], device="cuda"), max_new_tokens=64, temperature=0.0
        )
        torch.cuda.synchronize()
        mx_runs.append(64.0 / (time.perf_counter() - t0))

    _ = eng_mx.prefill(torch.tensor([p16], device="cuda"))
    step_tok = torch.tensor([[28725]], device="cuda")
    _ = eng_mx.decode_step(step_tok, pos=len(p16))
    with _HostSyncAudit() as aud_mx:
        _ = eng_mx.decode_step(step_tok, pos=len(p16) + 1)
    mx_syncs = int(aud_mx.host_syncs.get("aten._local_scalar_dense.default", 0))
    mx_sync_clean = False
    try:
        torch.cuda.set_sync_debug_mode("error")
        _ = eng_mx.decode_step(step_tok, pos=len(p16) + 2)
        mx_sync_clean = True
    except RuntimeError:
        mx_sync_clean = False
    finally:
        torch.cuda.set_sync_debug_mode("default")

    del eng_mx, model_mx, weights_mx
    _clear_cuda()

    # 4. 32L 32K FP8 FlashDecoding + bytes/token
    q_long = torch.randn((1, 32, 1, 128), device="cuda", dtype=torch.float16) * 0.1
    o_part = torch.empty((32, 32, 16, 128), device="cuda", dtype=torch.float32)
    lse_part = torch.empty((32, 32, 16, 1), device="cuda", dtype=torch.float32)
    out_l = torch.empty((1, 32, 1, 128), device="cuda", dtype=torch.float16)
    kv8 = NativePagedKVCache(
        32, 8, 128, block_size=16, max_seq_len=32768, kv_dtype="fp8_e4m3fn", device="cuda"
    )
    kv8.seq_lens = [32768] * 32
    for _ in range(3):
        for l_idx in range(32):
            k_v, v_v = kv8.get_kv(l_idx, end_pos=32768, allow_native_dtype=True)
            flash_decoding_split_kv(
                q_long,
                k_v,
                v_v,
                num_splits=32,
                causal=False,
                o_part_buf=o_part,
                lse_part_buf=lse_part,
                out=out_l,
                k_scales=kv8.k_scales[l_idx],
                v_scales=kv8.v_scales[l_idx],
            )
    torch.cuda.synchronize()
    step_ms_runs: list[float] = []
    for _ in range(5):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for l_idx in range(32):
            k_v, v_v = kv8.get_kv(l_idx, end_pos=32768, allow_native_dtype=True)
            flash_decoding_split_kv(
                q_long,
                k_v,
                v_v,
                num_splits=32,
                causal=False,
                o_part_buf=o_part,
                lse_part_buf=lse_part,
                out=out_l,
                k_scales=kv8.k_scales[l_idx],
                v_scales=kv8.v_scales[l_idx],
            )
        e_ev.record()
        torch.cuda.synchronize()
        step_ms_runs.append(float(s_ev.elapsed_time(e_ev)))
    fp8_bpt = float(kv8.bytes_per_token())
    del kv8, q_long, o_part, lse_part, out_l
    _clear_cuda()

    return {
        "prefill_mistral7b_gptq.prefill_512_ms": _summarize_metric(pref512_runs, decimals=3),
        "prefill_mistral7b_gptq.c1_ttft_ms": _summarize_metric(ttft_runs, decimals=3),
        "small_lm_qwen25_05b.prefill_512_ms": _summarize_metric(q_pref_runs, decimals=3),
        "small_lm_qwen25_05b.c1_decode_tok_s": _summarize_metric(q_dec_runs, decimals=2),
        "decode_mistral7b_gptq.c1_tok_s": _summarize_metric(c1_runs, decimals=2),
        "decode_mistral7b_gptq.c4_tok_s": _summarize_metric(batch_runs[4], decimals=2),
        "decode_mistral7b_gptq.c16_tok_s": _summarize_metric(batch_runs[16], decimals=2),
        "decode_mistral7b_gptq.c1_itl_p50_ms": _summarize_metric(itl_p50_runs, decimals=3),
        "decode_mixtral_8x7b_gptq.c1_tok_s": _summarize_metric(mx_runs, decimals=2),
        "decode_mixtral_8x7b_gptq.routing_host_syncs_per_step": _summarize_metric(
            [float(mx_syncs)], decimals=1
        ),
        "memory_and_fp8_kv.fp8_bytes_per_token": _summarize_metric([fp8_bpt], decimals=1),
        "memory_and_fp8_kv.mistral_vram_mb": _summarize_metric([mistral_vram_mb], decimals=1),
        "memory_and_fp8_kv.32l_32k_fp8_ms_per_step": _summarize_metric(step_ms_runs, decimals=4),
        "_extra": {
            "qwen_graph_fallback_count": q_fallback,
            "mixtral_cuda_sync_debug_error_clean": mx_sync_clean,
            "frozen_keys_checked": sorted(list(frozen.keys())),
        },
    }


def _run_http_c64_serving() -> dict[str, Any]:
    SERVING_OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["HF_HOME"] = "/var/tmp/arrhat_models/hf_cache"
    cmd = [
        str(PYTHON_BIN),
        str(ROOT / "benchmarks" / "production" / "bench_phase16_serving.py"),
        "--model-dir",
        str(MISTRAL_DIR),
        "--output",
        str(SERVING_OUT_DIR),
        "--repro-runs",
        "3",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"bench_phase16_serving.py failed with exit code {proc.returncode}")

    manifest = json.loads((SERVING_OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((SERVING_OUT_DIR / "summary.json").read_text(encoding="utf-8"))

    nonstream_tok_s_runs: list[float] = []
    nonstream_pct_runs: list[float] = []
    stream_tok_s_runs: list[float] = []
    stream_pct_runs: list[float] = []
    isolation_records: list[dict[str, Any]] = []

    records = manifest.get("records", [])
    by_stage = {r.get("stage"): r for r in records if isinstance(r, dict) and "stage" in r}
    for r_idx in range(3):
        ns = by_stage[f"run{r_idx}_http_nonstream_c64"]
        st = by_stage[f"run{r_idx}_http_stream_c64"]
        nonstream_tok_s_runs.append(float(ns["agg_tok_s_med"]))
        nonstream_pct_runs.append(float(ns["vs_inproc_pct"]))
        stream_tok_s_runs.append(float(st["agg_tok_s_med"]))
        stream_pct_runs.append(float(st["vs_inproc_pct"]))
        iso = by_stage.get(f"run{r_idx}_request_isolation")
        if iso is not None:
            isolation_records.append(iso)

    return {
        "inproc_c64_tok_s": round(float(summary["inproc_c64_agg_tok_s"]["median"]), 2),
        "http_serving_c64_nonstream.http_nonstream_pct": _summarize_metric(
            nonstream_pct_runs, decimals=2
        ),
        "http_serving_c64_nonstream.http_nonstream_c64_tok_s": _summarize_metric(
            nonstream_tok_s_runs, decimals=2
        ),
        "supplementary_http_stream_c64": {
            "http_stream_c64_tok_s": _summarize_metric(stream_tok_s_runs, decimals=2),
            "http_stream_c64_pct": _summarize_metric(stream_pct_runs, decimals=2),
            "reproducibility_summary": by_stage.get("reproducibility_summary_3runs", {}),
            "isolation_records": isolation_records,
        },
    }


def main() -> None:
    import cutile_forge

    mod_path = Path(cutile_forge.__file__).resolve()
    expected_prefix = (ROOT / "cutile_forge").resolve()
    if not str(mod_path).startswith(str(expected_prefix)):
        raise RuntimeError(
            f"Wrong cutile_forge imported: {mod_path} (expected under {expected_prefix})"
        )

    head_sha = _git_rev("HEAD")
    tree_sha = _git_rev("HEAD:cutile_forge")
    expected_tree_sha = _git_rev(f"{EVALUATED_KERNEL_COMMIT}:cutile_forge")
    if tree_sha != expected_tree_sha:
        raise RuntimeError(
            f"cutile_forge tree SHA {tree_sha} != {EVALUATED_KERNEL_COMMIT} tree SHA {expected_tree_sha}"
        )

    frozen_targets = json.loads(FROZEN_V4_PATH.read_text(encoding="utf-8"))["workloads_and_targets"]
    v500_recon = json.loads(V500_RECON_PATH.read_text(encoding="utf-8"))

    nonserving = _run_13_nonserving(frozen_targets)
    serving = _run_http_c64_serving()

    measured_map: dict[str, dict[str, Any]] = {}
    for k, v in nonserving.items():
        if not k.startswith("_"):
            measured_map[k] = v
    measured_map["http_serving_c64_nonstream.http_nonstream_pct"] = serving[
        "http_serving_c64_nonstream.http_nonstream_pct"
    ]
    measured_map["http_serving_c64_nonstream.http_nonstream_c64_tok_s"] = serving[
        "http_serving_c64_nonstream.http_nonstream_c64_tok_s"
    ]

    gate_rows: list[dict[str, Any]] = []
    for base_gate in v500_recon["gates"]:
        gid = base_gate["gate_id"]
        m = measured_map[gid]
        comp = str(base_gate["comparator"])
        target = float(base_gate["frozen_target"])
        passed = _check_gate(float(m["after_median"]), comp, target)
        gate_rows.append(
            {
                "gate_id": gid,
                "description": base_gate["description"],
                "v5_0_0_before": float(base_gate["v5_0_0_candidate_measured"]),
                "after_median": m["after_median"],
                "after_mean": m["after_mean"],
                "after_std": m["after_std"],
                "run_count": m["run_count"],
                "ci95_low": m["ci95_low"],
                "ci95_high": m["ci95_high"],
                "raw_runs": m["raw_runs"],
                "comparator": comp,
                "frozen_target": target,
                "passed": passed,
            }
        )

    passed_count = sum(1 for r in gate_rows if r["passed"])
    report = {
        "imported_cutile_forge_file": str(mod_path),
        "commit": head_sha,
        "cutile_forge_tree": tree_sha,
        "evaluated_kernel_commit": EVALUATED_KERNEL_COMMIT,
        "v5_0_0_baseline_artifact": str(V500_RECON_PATH.relative_to(ROOT)),
        "frozen_manifest": str(FROZEN_V4_PATH.relative_to(ROOT)),
        "inproc_c64_tok_s": serving["inproc_c64_tok_s"],
        "gates_passed_count": passed_count,
        "gates_total": len(gate_rows),
        "all_passed": passed_count == len(gate_rows),
        "gates": gate_rows,
        "supplementary_serving": serving["supplementary_http_stream_c64"],
        "extra_checks": nonserving["_extra"],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "frozen_15_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Phase 29D Canonical Frozen 15/15 Verification (`76df656`)",
        "",
        f"- **Imported module:** `{report['imported_cutile_forge_file']}`",
        f"- **Commit / `cutile_forge` tree:** `{head_sha}` / `{tree_sha}` (matches `{EVALUATED_KERNEL_COMMIT}`)",
        f"- **v5.0.0 Baseline Artifact:** `{report['v5_0_0_baseline_artifact']}` (`741cf5a` / `v5.0.0` `15/15`)",
        f"- **Frozen Manifest:** `{report['frozen_manifest']}`",
        f"- **Result:** **{passed_count}/{len(gate_rows)} PASS** (`all_passed={report['all_passed']}`)",
        "",
        "| Gate ID | Description | `v5.0.0` Before | `76df656` After (Med) | Mean | N | 95% CI | Target | Verdict |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in gate_rows:
        ci_str = f"[{r['ci95_low']}, {r['ci95_high']}]"
        verdict = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| `{r['gate_id']}` | {r['description']} | {r['v5_0_0_before']} | "
            f"**{r['after_median']}** | {r['after_mean']} | {r['run_count']} | {ci_str} | "
            f"`{r['comparator']} {r['frozen_target']}` | **{verdict}** |"
        )
    lines.append("")
    lines.append(
        f"In-process C=64 median: `{report['inproc_c64_tok_s']} tok/s`. "
        f"Supplementary SSE C=64 median: `{serving['supplementary_http_stream_c64']['http_stream_c64_tok_s']['after_median']} tok/s` "
        f"(`{serving['supplementary_http_stream_c64']['http_stream_c64_pct']['after_median']}%` of in-process)."
    )
    (OUT_DIR / "frozen_15_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gates_passed": f"{passed_count}/{len(gate_rows)}",
                "all_passed": report["all_passed"],
                "report": str(json_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
