"""Phase 30 A3: 32L 32K FP8 vs FP16 attention latency distribution (N=21: 7 runs x 3 sessions)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "phase30"
FROZEN_GATE_MS = 3.86
T_0975_DF20 = 2.085963  # Student-t critical value for N=21 (df=20, 95% two-sided)
PREREGISTERED_REVISION_RULE = {
    "formula": "ceil((p99_empirical * 1.10) * 100) / 100",
    "rationale": (
        "Pre-registered before data collection: if any run among N=21 (7 runs x 3 fresh CUDA sessions) "
        "exceeds the frozen 3.86 ms ceiling or CI95_high exceeds 3.86 ms, record FAIL on the frozen gate "
        "and propose a revised ceiling equal to the empirical 99th percentile plus a 10% headroom margin "
        "to accommodate GPU clock/thermal and process-restart tail variance."
    ),
}


def _sha256_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile on pre-sorted floats."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _skewness(vals: list[float]) -> dict[str, float]:
    """Compute sample-adjusted Fisher-Pearson G1 and unadjusted g1 skewness."""
    n = len(vals)
    mean_v = statistics.mean(vals)
    m2 = sum((x - mean_v) ** 2 for x in vals) / n
    m3 = sum((x - mean_v) ** 3 for x in vals) / n
    if m2 <= 0.0:
        return {"g1_unadjusted": 0.0, "G1_sample_adjusted": 0.0}
    g1 = m3 / (m2**1.5)
    adj = math.sqrt(n * (n - 1)) / (n - 2) if n > 2 else 1.0
    return {"g1_unadjusted": round(g1, 6), "G1_sample_adjusted": round(g1 * adj, 6)}


def _summarize_21(sessions: list[dict[str, Any]], bpt: float) -> dict[str, Any]:
    raw_21: list[float] = []
    for s in sessions:
        raw_21.extend(float(x) for x in s["runs_ms"])
    n = len(raw_21)
    assert n == 21
    sorted_v = sorted(raw_21)
    mean_v = float(statistics.mean(raw_21))
    med_v = float(statistics.median(raw_21))
    sd_v = float(statistics.stdev(raw_21))
    half = T_0975_DF20 * sd_v / math.sqrt(n)
    skew = _skewness(raw_21)
    return {
        "n": n,
        "sessions": 3,
        "runs_per_session": 7,
        "bytes_per_token": bpt,
        "raw_sessions": sessions,
        "raw_21": [round(x, 4) for x in raw_21],
        "median_ms": round(med_v, 4),
        "mean_ms": round(mean_v, 4),
        "std_ms": round(sd_v, 4),
        "min_ms": round(sorted_v[0], 4),
        "max_ms": round(sorted_v[-1], 4),
        "ci95_low_ms": round(mean_v - half, 4),
        "ci95_high_ms": round(mean_v + half, 4),
        "p95_ms": round(_percentile(sorted_v, 95.0), 4),
        "p99_ms": round(_percentile(sorted_v, 99.0), 4),
        "skewness": skew,
    }


def _run_worker(kv_dtype: str, session_idx: int) -> None:
    """Fresh CUDA process simulating a server restart for 1 session (3 warmup + 7 timed runs)."""
    blocked_root = Path("/home/arrhat/cutile-forge").resolve()
    sys.path = [p for p in sys.path if not p or Path(p).resolve() != blocked_root]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import torch

    import cutile_forge
    from cutile_forge.kernels.attention_gqa import flash_decoding_split_kv
    from cutile_forge.runtime.native_kv_cache import NativePagedKVCache

    imported_pkg = Path(cutile_forge.__file__).resolve()
    if not imported_pkg.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"Unexpected import path: {imported_pkg}")

    torch.manual_seed(3000 + session_idx)
    q_long = torch.randn((1, 32, 1, 128), device="cuda", dtype=torch.float16) * 0.1
    o_part = torch.empty((32, 32, 16, 128), device="cuda", dtype=torch.float32)
    lse_part = torch.empty((32, 32, 16, 1), device="cuda", dtype=torch.float32)
    out_l = torch.empty((1, 32, 1, 128), device="cuda", dtype=torch.float16)

    kv = NativePagedKVCache(
        32, 8, 128, block_size=16, max_seq_len=32768, kv_dtype=kv_dtype, device="cuda"
    )
    kv.seq_lens = [32768] * 32

    for _ in range(3):
        for l_idx in range(32):
            k_v, v_v = kv.get_kv(l_idx, end_pos=32768, allow_native_dtype=True)
            flash_decoding_split_kv(
                q_long,
                k_v,
                v_v,
                num_splits=32,
                causal=False,
                o_part_buf=o_part,
                lse_part_buf=lse_part,
                out=out_l,
                k_scales=kv.k_scales[l_idx] if kv.k_scales else None,
                v_scales=kv.v_scales[l_idx] if kv.v_scales else None,
            )
    torch.cuda.synchronize()

    runs_ms: list[float] = []
    for _ in range(7):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for l_idx in range(32):
            k_v, v_v = kv.get_kv(l_idx, end_pos=32768, allow_native_dtype=True)
            flash_decoding_split_kv(
                q_long,
                k_v,
                v_v,
                num_splits=32,
                causal=False,
                o_part_buf=o_part,
                lse_part_buf=lse_part,
                out=out_l,
                k_scales=kv.k_scales[l_idx] if kv.k_scales else None,
                v_scales=kv.v_scales[l_idx] if kv.v_scales else None,
            )
        e_ev.record()
        torch.cuda.synchronize()
        runs_ms.append(round(float(s_ev.elapsed_time(e_ev)), 4))

    print(
        json.dumps(
            {
                "kv_dtype": kv_dtype,
                "session_idx": session_idx,
                "imported_cutile_forge_path": str(imported_pkg),
                "bytes_per_token": float(kv.bytes_per_token()),
                "runs_ms": runs_ms,
            }
        )
    )


def _run_session(kv_dtype: str, session_idx: int) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", __file__, "--worker", kv_dtype, str(session_idx)],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    return dict(json.loads(last_line))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("KV_DTYPE", "SESSION_IDX"))
    args = parser.parse_args()
    if args.worker:
        _run_worker(args.worker[0], int(args.worker[1]))
        return

    commit_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    fp8_sessions = [_run_session("fp8_e4m3fn", s) for s in range(1, 4)]
    fp16_sessions = [_run_session("fp16", s) for s in range(1, 4)]

    fp8_dist = _summarize_21(fp8_sessions, fp8_sessions[0]["bytes_per_token"])
    fp16_dist = _summarize_21(fp16_sessions, fp16_sessions[0]["bytes_per_token"])

    raw_fp8 = fp8_dist["raw_21"]
    exceeding = [
        {"run_index": idx, "value_ms": v, "excess_ms": round(v - FROZEN_GATE_MS, 4)}
        for idx, v in enumerate(raw_fp8)
        if v > FROZEN_GATE_MS
    ]
    all_runs_pass = len(exceeding) == 0
    verdict = "PASS" if all_runs_pass else "FAIL"
    proposed_ceiling = math.ceil((fp8_dist["p99_ms"] * 1.10) * 100.0) / 100.0

    delta_mean = fp8_dist["mean_ms"] - fp16_dist["mean_ms"]
    delta_med = fp8_dist["median_ms"] - fp16_dist["median_ms"]

    out = {
        "task": "Phase 30 A3: 32L 32K FP8 vs FP16 attention margin distribution",
        "commit": commit_sha,
        "hardware": "NVIDIA GeForce RTX 5090 (sm_120, single-GPU)",
        "workload": {
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "num_q_heads": 32,
            "seq_len": 32768,
            "num_splits": 32,
            "block_size": 16,
            "causal": False,
            "sessions_per_dtype": 3,
            "warmup_iters_per_session": 3,
            "timed_runs_per_session": 7,
            "total_runs_per_dtype": 21,
        },
        "imported_paths_verified": sorted(
            {s["imported_cutile_forge_path"] for s in fp8_sessions + fp16_sessions}
        ),
        "watched_file_sha256": {
            "cutile_forge/kernels/attention_gqa.py": _sha256_file(
                ROOT / "cutile_forge/kernels/attention_gqa.py"
            ),
            "cutile_forge/runtime/native_kv_cache.py": _sha256_file(
                ROOT / "cutile_forge/runtime/native_kv_cache.py"
            ),
        },
        "fp8_e4m3fn": fp8_dist,
        "fp16": fp16_dist,
        "fp8_vs_fp16_comparison": {
            "mean_delta_ms": round(delta_mean, 4),
            "median_delta_ms": round(delta_med, 4),
            "mean_overhead_pct": round(100.0 * delta_mean / fp16_dist["mean_ms"], 2),
            "median_overhead_pct": round(100.0 * delta_med / fp16_dist["median_ms"], 2),
            "fp16_over_fp8_mean_ratio": round(fp16_dist["mean_ms"] / fp8_dist["mean_ms"], 4),
        },
        "frozen_gate_evaluation": {
            "frozen_gate_ms": FROZEN_GATE_MS,
            "rule": "Strict per-run check: if any run > 3.86 ms -> FAIL",
            "runs_exceeding_3_86_ms": exceeding,
            "exceed_count": len(exceeding),
            "median_le_3_86": fp8_dist["median_ms"] <= FROZEN_GATE_MS,
            "ci95_high_le_3_86": fp8_dist["ci95_high_ms"] <= FROZEN_GATE_MS,
            "headroom_median_ms": round(FROZEN_GATE_MS - fp8_dist["median_ms"], 4),
            "headroom_max_ms": round(FROZEN_GATE_MS - fp8_dist["max_ms"], 4),
            "verdict": verdict,
        },
        "preregistered_revision_proposal": {
            **PREREGISTERED_REVISION_RULE,
            "applied": False,
            "proposed_revised_gate_ms": proposed_ceiling,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "A3_fp8_attention_margin.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"A3 COMPLETE: FP8 mean={fp8_dist['mean_ms']} med={fp8_dist['median_ms']} "
        f"[{fp8_dist['min_ms']}, {fp8_dist['max_ms']}] CI95=[{fp8_dist['ci95_low_ms']}, "
        f"{fp8_dist['ci95_high_ms']}] exceed={len(exceeding)}/21 verdict={verdict} | "
        f"FP16 mean={fp16_dist['mean_ms']} med={fp16_dist['median_ms']}"
    )


if __name__ == "__main__":
    main()
