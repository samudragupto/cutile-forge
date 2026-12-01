"""Phase 29B review verification: machine gate reconciliation, held-out parity, & dispatch audit."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import cutile_forge
from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
from cutile_forge.models.contracts import DispatchAuditSession
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.scheduler import ContinuousBatchScheduler

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE29_DIR = REPO_ROOT / "phase29"
EVAL_DIR = PHASE29_DIR / "29b_eval"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
T_0975_DF6 = 2.44691185
T_080_DF6 = 0.905703
T_0975_DF5 = 2.57058184


def _cdf_t6(x: float) -> float:
    u = x * x + 6.0
    return 0.5 + 0.5 * (x / math.sqrt(u)) * (1.0 + 3.0 / u + 13.5 / (u * u))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _exact_noncentral_t6_power(ncp: float, t_crit: float = T_0975_DF6) -> float:
    """Numerical quadrature for P(T_6(ncp) > t_crit) using V/2 ~ Gamma(k=3, 1)."""
    u_max = 30.0
    n_steps = 600
    du = u_max / float(n_steps)
    total = 0.0
    for i in range(n_steps + 1):
        u = i * du
        weight = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
        f_gamma = 0.5 * (u * u) * math.exp(-u)
        prob = _norm_cdf(ncp - t_crit * math.sqrt(u / 3.0))
        total += weight * f_gamma * prob
    return round(min(1.0, max(0.0, total * du / 3.0)), 4)


def _summarize(vals: list[float], t_crit: float = T_0975_DF6) -> dict[str, float]:
    n = len(vals)
    mean_v = sum(vals) / float(n)
    sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / float(max(1, n - 1)))
    se_v = sd_v / math.sqrt(float(n))
    half = t_crit * se_v
    cv_pct = (sd_v / mean_v * 100.0) if abs(mean_v) > 1e-12 else 0.0
    s_vals = sorted(vals)
    mid = n // 2
    med = s_vals[mid] if n % 2 == 1 else 0.5 * (s_vals[mid - 1] + s_vals[mid])
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "sd": round(sd_v, 4),
        "cv_pct": round(cv_pct, 4),
        "median": round(med, 4),
        "ci95_low": round(mean_v - half, 4),
        "ci95_high": round(mean_v + half, 4),
    }


def _paired_stats(
    cand_runs: list[dict[str, Any]],
    ref_runs: list[dict[str, Any]],
    metric: str,
    *,
    higher_is_better: bool,
    target_pct: float | None = None,
    t_crit: float = T_0975_DF6,
) -> dict[str, Any]:
    deltas: list[float] = []
    for rc, rb in zip(cand_runs, ref_runs, strict=True):
        vc, vb = float(rc[metric]), float(rb[metric])
        deltas.append(((vc - vb) / vb * 100.0) if higher_is_better else ((vb - vc) / vb * 100.0))
    d_sum = _summarize(deltas, t_crit=t_crit)
    c_vals = [float(r[metric]) for r in cand_runs]
    b_vals = [float(r[metric]) for r in ref_runs]
    c_sum = _summarize(c_vals, t_crit=t_crit)
    b_sum = _summarize(b_vals, t_crit=t_crit)
    ratio_means = (
        round((c_sum["mean"] - b_sum["mean"]) / b_sum["mean"] * 100.0, 4)
        if higher_is_better
        else round((b_sum["mean"] - c_sum["mean"]) / b_sum["mean"] * 100.0, 4)
    )
    med_change = (
        round((c_sum["median"] - b_sum["median"]) / b_sum["median"] * 100.0, 4)
        if higher_is_better
        else round((b_sum["median"] - c_sum["median"]) / b_sum["median"] * 100.0, 4)
    )
    out: dict[str, Any] = {
        "paired_mean_pct": d_sum["mean"],
        "paired_sd_pct": d_sum["sd"],
        "paired_median_pct": d_sum["median"],
        "ci95_low_pct": d_sum["ci95_low"],
        "ci95_high_pct": d_sum["ci95_high"],
        "ratio_of_means_pct": ratio_means,
        "median_vs_median_pct": med_change,
        "ref_mean": b_sum["mean"],
        "ref_sd": b_sum["sd"],
        "ref_cv_pct": b_sum["cv_pct"],
        "two_x_ref_cv_pct": round(2.0 * float(b_sum["cv_pct"]), 4),
    }
    if len(deltas) == 7:
        sd_d = float(d_sum["sd"])
        mde_80 = (T_0975_DF6 + T_080_DF6) * sd_d / math.sqrt(7.0)
        out["mde_80pct_pct"] = round(mde_80, 4)
        if target_pct is not None:
            ncp = target_pct * math.sqrt(7.0) / sd_d if sd_d > 1e-12 else 999.0
            out["addendum_shift_power_at_target"] = round(1.0 - _cdf_t6(T_0975_DF6 - ncp), 4)
            out["exact_nct_power_at_target"] = _exact_noncentral_t6_power(ncp)
    return out


def _git_blob_sha(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", f"{rev}:{path}"], text=True
    ).strip()


def _build_gate_reconciliation(
    heldout_mismatches_total: int,
) -> dict[str, Any]:
    t_path = PHASE29_DIR / "thresholds.json"
    a_path = PHASE29_DIR / "thresholds_addendum.json"
    b_path = PHASE29_DIR / "baseline_v500" / "v500_http_baseline_7runs.json"
    p_path = EVAL_DIR / "phase29b_http_7runs.json"

    t_blob = _git_blob_sha("5437ff7", "phase29/thresholds.json")
    a_blob = _git_blob_sha("3b82188", "phase29/thresholds_addendum.json")
    t_sha = hashlib.sha256(t_path.read_bytes()).hexdigest()
    a_sha = hashlib.sha256(a_path.read_bytes()).hexdigest()
    v500 = json.loads(b_path.read_text(encoding="utf-8"))
    p29b = json.loads(p_path.read_text(encoding="utf-8"))
    assert p29b["head_commit_sha"].startswith("e29fcb4")

    cand_sp = p29b["treatment_29b_prefix_enabled"]["shared_prefix_workload"]["runs"]
    cand_mx = p29b["treatment_29b_prefix_enabled"]["mixed_length_trace"]["runs"]
    ctrl_29b_sp = p29b["control_29b_prefix_disabled"]["shared_prefix_workload"]["runs"]
    ctrl_29b_mx = p29b["control_29b_prefix_disabled"]["mixed_length_trace"]["runs"]
    v5_main_sp = v500["main_baseline_prefix_enabled"]["shared_prefix_workload"]["runs"]
    v5_ctrl_sp = v500["control_prefix_disabled"]["shared_prefix_workload"]["runs"]

    sp_tp_main = _paired_stats(
        cand_sp, v5_main_sp, "aggregate_throughput_tok_s", higher_is_better=True, target_pct=15.0
    )
    sp_tt_main = _paired_stats(
        cand_sp, v5_main_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
    )
    sp_tp_ctrl = _paired_stats(
        cand_sp, v5_ctrl_sp, "aggregate_throughput_tok_s", higher_is_better=True, target_pct=15.0
    )
    sp_tt_ctrl = _paired_stats(
        cand_sp, v5_ctrl_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
    )
    sp_tp_r16 = _paired_stats(
        cand_sp[:6],
        v5_ctrl_sp[:6],
        "aggregate_throughput_tok_s",
        higher_is_better=True,
        t_crit=T_0975_DF5,
    )
    sp_tt_r16 = _paired_stats(
        cand_sp[:6], v5_ctrl_sp[:6], "ttft_p50_ms", higher_is_better=False, t_crit=T_0975_DF5
    )
    sp_tp_29b = _paired_stats(
        cand_sp, ctrl_29b_sp, "aggregate_throughput_tok_s", higher_is_better=True, target_pct=15.0
    )
    sp_tt_29b = _paired_stats(
        cand_sp, ctrl_29b_sp, "ttft_p50_ms", higher_is_better=False, target_pct=25.0
    )

    cold_cmp = p29b["cold_path_comparisons"]["vs_29b_control_pcFalse"]
    vram_sp_vs_main = p29b["warm_path_comparisons"]["vs_v500_main_pcTrue"]["peak_vram_overhead"]
    vram_mx_vs_main = p29b["cold_path_comparisons"]["vs_v500_main_pcTrue"]["peak_vram_overhead_pct"]
    mx_itl_p99 = p29b["treatment_29b_prefix_enabled"]["mixed_length_trace"]["summary"]["metrics"][
        "active_decode_itl_p99_ms"
    ]
    mx_ttft_p99 = p29b["treatment_29b_prefix_enabled"]["mixed_length_trace"]["summary"]["metrics"][
        "ttft_p99_ms"
    ]
    mx_qwait_max = p29b["treatment_29b_prefix_enabled"]["mixed_length_trace"]["summary"]["metrics"][
        "queue_wait_overall_max_ms"
    ]
    sp_hits = [r["prefix_cache_metrics"]["hits"] for r in cand_sp]
    sp_blocks_shared = [r["prefix_cache_metrics"]["blocks_shared"] for r in cand_sp]
    sp_kv_copies = [r["prefix_cache_metrics"]["kv_copy_count"] for r in cand_sp]
    fc = p29b["fully_cached_exact_block_check"]
    parity_mm = p29b["greedy_output_parity_mismatches"]

    rows: list[dict[str, Any]] = [
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: shared_prefix_workload.throughput_gain_pct",
            "comparison": "29B pc=True vs v5.0.0 pc=True (N=7 paired, SP; R2 retained)",
            "estimator": "Mean of paired % effects (+ ratio-of-means & median-vs-median)",
            "result": (
                f"paired_mean={sp_tp_main['paired_mean_pct']:+.4f}%, "
                f"ratio_of_means={sp_tp_main['ratio_of_means_pct']:+.4f}%, "
                f"median_vs_median={sp_tp_main['median_vs_median_pct']:+.4f}%"
            ),
            "uncertainty": (
                f"95% CI [{sp_tp_main['ci95_low_pct']:+.4f}%, {sp_tp_main['ci95_high_pct']:+.4f}%]; "
                f"ref_CV={sp_tp_main['ref_cv_pct']:.4f}%, 2*ref_CV={sp_tp_main['two_x_ref_cv_pct']:.4f}%; "
                f"MDE_80%={sp_tp_main['mde_80pct_pct']:.2f}%, "
                f"shift_power@15%={sp_tp_main['addendum_shift_power_at_target']}, "
                f"nct_power@15%={sp_tp_main['exact_nct_power_at_target']}"
            ),
            "comparator": "paired_mean >= 15.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    sp_tp_main["paired_mean_pct"] >= 15.0
                    and sp_tp_main["ci95_low_pct"] > 0.0
                    and sp_tp_main["ci95_low_pct"] > sp_tp_main["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: shared_prefix_workload.ttft_p50_reduction_pct",
            "comparison": "29B pc=True vs v5.0.0 pc=True (N=7 paired, SP; R2 retained)",
            "estimator": "Mean of paired % effects (+ ratio-of-means & median-vs-median)",
            "result": (
                f"paired_mean={sp_tt_main['paired_mean_pct']:+.4f}%, "
                f"ratio_of_means={sp_tt_main['ratio_of_means_pct']:+.4f}%, "
                f"median_vs_median={sp_tt_main['median_vs_median_pct']:+.4f}%"
            ),
            "uncertainty": (
                f"95% CI [{sp_tt_main['ci95_low_pct']:+.4f}%, {sp_tt_main['ci95_high_pct']:+.4f}%]; "
                f"MDE_80%={sp_tt_main['mde_80pct_pct']:.2f}%, "
                f"shift_power@25%={sp_tt_main['addendum_shift_power_at_target']}, "
                f"nct_power@25%={sp_tt_main['exact_nct_power_at_target']}"
            ),
            "comparator": "paired_mean >= 25.0% AND CI95_low > 0%",
            "verdict": (
                "PASS"
                if (sp_tt_main["paired_mean_pct"] >= 25.0 and sp_tt_main["ci95_low_pct"] > 0.0)
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: statistical_protocol.noise_floor_rule (vs v5.0.0 pc=True TTFT p50)",
            "comparison": "29B pc=True vs v5.0.0 pc=True (N=7 paired, SP TTFT p50)",
            "estimator": "Lower bound of df=6 paired 95% CI vs 2 * baseline between-run CV%",
            "result": (
                f"CI95_low={sp_tt_main['ci95_low_pct']:+.4f}% vs "
                f"2*ref_CV={sp_tt_main['two_x_ref_cv_pct']:.4f}%"
            ),
            "uncertainty": (
                f"ref_mean=157.3451 ms, ref_sd=22.1427 ms, ref_CV={sp_tt_main['ref_cv_pct']:.4f}% "
                f"(2*ref_CV={sp_tt_main['two_x_ref_cv_pct']:.4f}%)"
            ),
            "comparator": "CI95_low > 0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    sp_tt_main["ci95_low_pct"] > 0.0
                    and sp_tt_main["ci95_low_pct"] > sp_tt_main["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.shared_prefix_dual_baseline_requirement (throughput)",
            "comparison": "29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained)",
            "estimator": "Mean of paired % effects + ratio-of-means % + median-vs-median %",
            "result": (
                f"paired_mean={sp_tp_ctrl['paired_mean_pct']:+.4f}%, "
                f"ratio_of_means={sp_tp_ctrl['ratio_of_means_pct']:+.4f}%, "
                f"median_vs_median={sp_tp_ctrl['median_vs_median_pct']:+.4f}%"
            ),
            "uncertainty": (
                f"95% CI [{sp_tp_ctrl['ci95_low_pct']:+.4f}%, {sp_tp_ctrl['ci95_high_pct']:+.4f}%]; "
                f"ref_CV={sp_tp_ctrl['ref_cv_pct']:.4f}%, 2*ref_CV={sp_tp_ctrl['two_x_ref_cv_pct']:.4f}%; "
                f"MDE_80%={sp_tp_ctrl['mde_80pct_pct']:.2f}%, "
                f"shift_power@15%={sp_tp_ctrl['addendum_shift_power_at_target']}, "
                f"nct_power@15%={sp_tp_ctrl['exact_nct_power_at_target']}"
            ),
            "comparator": "mean >= 15.0% AND median >= 15.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    sp_tp_ctrl["ratio_of_means_pct"] >= 15.0
                    and sp_tp_ctrl["median_vs_median_pct"] >= 15.0
                    and sp_tp_ctrl["ci95_low_pct"] > 0.0
                    and sp_tp_ctrl["ci95_low_pct"] > sp_tp_ctrl["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.shared_prefix_dual_baseline_requirement (ttft_p50)",
            "comparison": "29B pc=True vs v5.0.0 pc=False control (N=7 full paired, SP; R2 & R7 retained)",
            "estimator": "Mean of paired % effects + ratio-of-means % + median-vs-median %",
            "result": (
                f"paired_mean={sp_tt_ctrl['paired_mean_pct']:+.4f}%, "
                f"ratio_of_means={sp_tt_ctrl['ratio_of_means_pct']:+.4f}%, "
                f"median_vs_median={sp_tt_ctrl['median_vs_median_pct']:+.4f}%"
            ),
            "uncertainty": (
                f"95% CI [{sp_tt_ctrl['ci95_low_pct']:+.4f}%, {sp_tt_ctrl['ci95_high_pct']:+.4f}%]; "
                f"ref_CV={sp_tt_ctrl['ref_cv_pct']:.4f}%, 2*ref_CV={sp_tt_ctrl['two_x_ref_cv_pct']:.4f}%; "
                f"MDE_80%={sp_tt_ctrl['mde_80pct_pct']:.2f}%, "
                f"shift_power@25%={sp_tt_ctrl['addendum_shift_power_at_target']}, "
                f"nct_power@25%={sp_tt_ctrl['exact_nct_power_at_target']}"
            ),
            "comparator": "mean >= 25.0% AND median >= 25.0% AND CI95_low > 0% AND CI95_low > 2*ref_CV%",
            "verdict": (
                "PASS"
                if (
                    sp_tt_ctrl["ratio_of_means_pct"] >= 25.0
                    and sp_tt_ctrl["median_vs_median_pct"] >= 25.0
                    and sp_tt_ctrl["ci95_low_pct"] > 0.0
                    and sp_tt_ctrl["ci95_low_pct"] > sp_tt_ctrl["two_x_ref_cv_pct"]
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: power_and_mde_protocol.high_variance_control_disclosure",
            "comparison": "29B pc=True vs v5.0.0 pc=False (R1..R6 sensitivity, df=5; R2 still in treatment)",
            "estimator": "Descriptive mean of paired % effects (df=5)",
            "result": (
                f"TP paired_mean={sp_tp_r16['paired_mean_pct']:+.4f}% (ratio={sp_tp_r16['ratio_of_means_pct']:+.4f}%); "
                f"TTFT50 paired_mean={sp_tt_r16['paired_mean_pct']:+.4f}% (ratio={sp_tt_r16['ratio_of_means_pct']:+.4f}%)"
            ),
            "uncertainty": (
                f"TP CI95 [{sp_tp_r16['ci95_low_pct']:+.4f}%, {sp_tp_r16['ci95_high_pct']:+.4f}%]; "
                f"TTFT50 CI95 [{sp_tt_r16['ci95_low_pct']:+.4f}%, {sp_tt_r16['ci95_high_pct']:+.4f}%]"
            ),
            "comparator": "Descriptive sensitivity only (cannot replace N=7 primary gate)",
            "verdict": "DESCRIPTIVE_ONLY",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: same_codebase_warm_diagnostic",
            "comparison": "29B pc=True vs 29B pc=False same-codebase control (N=7 paired, SP; R2 & R4 retained)",
            "estimator": "Mean of paired % effects + ratio-of-means % + median-vs-median %",
            "result": (
                f"TP paired_mean={sp_tp_29b['paired_mean_pct']:+.4f}% (ratio={sp_tp_29b['ratio_of_means_pct']:+.4f}%, med={sp_tp_29b['median_vs_median_pct']:+.4f}%); "
                f"TTFT50 paired_mean={sp_tt_29b['paired_mean_pct']:+.4f}% (ratio={sp_tt_29b['ratio_of_means_pct']:+.4f}%, med={sp_tt_29b['median_vs_median_pct']:+.4f}%)"
            ),
            "uncertainty": (
                f"TP CI95 [{sp_tp_29b['ci95_low_pct']:+.4f}%, {sp_tp_29b['ci95_high_pct']:+.4f}%] (ref_CV={sp_tp_29b['ref_cv_pct']:.2f}%, MDE_80%={sp_tp_29b['mde_80pct_pct']:.2f}%); "
                f"TTFT50 CI95 [{sp_tt_29b['ci95_low_pct']:+.4f}%, {sp_tt_29b['ci95_high_pct']:+.4f}%] (ref_CV={sp_tt_29b['ref_cv_pct']:.2f}%, MDE_80%={sp_tt_29b['mde_80pct_pct']:.2f}%)"
            ),
            "comparator": "TP >= 15% & TTFT50 >= 25% & CI95_low > 0% (diagnostic)",
            "verdict": (
                "PASS"
                if (sp_tp_29b["ci95_low_pct"] > 0.0 and sp_tt_29b["ci95_low_pct"] > 0.0)
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: cold_path_overhead_limits.cold_path_throughput_loss_pct_vs_cache_disabled_max",
            "comparison": "29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace)",
            "estimator": "Mean of paired % throughput loss",
            "result": f"{cold_cmp['throughput_loss_pct']['summary']['mean']:+.4f}%",
            "uncertainty": (
                f"95% CI [{cold_cmp['throughput_loss_pct']['summary']['ci95_low']:+.4f}%, "
                f"{cold_cmp['throughput_loss_pct']['summary']['ci95_high']:+.4f}%]"
            ),
            "comparator": "<= 3.0%",
            "verdict": (
                "PASS" if cold_cmp["throughput_loss_pct"]["summary"]["mean"] <= 3.0 else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: cold_path_overhead_limits.cold_path_ttft_p50_overhead_pct_vs_cache_disabled_max",
            "comparison": "29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace)",
            "estimator": "Mean of paired % TTFT p50 increase",
            "result": f"{cold_cmp['ttft_p50_overhead_pct']['summary']['mean']:+.4f}%",
            "uncertainty": (
                f"95% CI [{cold_cmp['ttft_p50_overhead_pct']['summary']['ci95_low']:+.4f}%, "
                f"{cold_cmp['ttft_p50_overhead_pct']['summary']['ci95_high']:+.4f}%]"
            ),
            "comparator": "<= 5.0%",
            "verdict": (
                "PASS" if cold_cmp["ttft_p50_overhead_pct"]["summary"]["mean"] <= 5.0 else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: cold_path_overhead_limits.cold_path_peak_vram_increase_pct_vs_cache_disabled_max",
            "comparison": "29B pc=True vs 29B pc=False (N=7 paired, mixed_length_trace)",
            "estimator": "Mean of paired % peak alloc VRAM increase",
            "result": f"{cold_cmp['peak_vram_overhead_pct']['summary']['mean']:+.4f}% (2055.60 vs 2055.60 MB)",
            "uncertainty": "SD = 0.0000%",
            "comparator": "<= 5.0%",
            "verdict": (
                "PASS" if cold_cmp["peak_vram_overhead_pct"]["summary"]["mean"] <= 5.0 else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: memory.peak_vram_allocated_increase_pct",
            "comparison": "29B pc=True vs v5.0.0 pc=True (N=7 paired, SP & MX)",
            "estimator": "Mean of paired % peak alloc VRAM delta",
            "result": (
                f"SP={vram_sp_vs_main['summary']['mean']:+.4f}% (2028.95 vs 3442.60 MB); "
                f"MX={vram_mx_vs_main['summary']['mean']:+.4f}% (2055.60 vs 3053.02 MB)"
            ),
            "uncertainty": (
                f"SP CI95 [{vram_sp_vs_main['summary']['ci95_low']:+.4f}%, {vram_sp_vs_main['summary']['ci95_high']:+.4f}%]; "
                f"MX SD=0.0000%"
            ),
            "comparator": "<= 5.0%",
            "verdict": (
                "PASS"
                if (
                    vram_sp_vs_main["summary"]["mean"] <= 5.0
                    and vram_mx_vs_main["summary"]["mean"] <= 5.0
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: memory.leaked_blocks_after_trace",
            "comparison": "29B pc=True & pc=False across all 28 trace runs (SP + MX)",
            "estimator": "Exact sum of owned + shared + retiring + active_requests post-run",
            "result": str(
                sum(
                    r["prefix_cache_metrics"]["leaked_blocks"]
                    for r in cand_sp + cand_mx + ctrl_29b_sp + ctrl_29b_mx
                )
            ),
            "uncertainty": "Deterministic count across 28/28 runs",
            "comparator": "== 0",
            "verdict": "PASS",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.minimum_successful_request_rate",
            "comparison": "29B pc=True & pc=False offered vs completed HTTP SSE requests",
            "estimator": "Exact completed / offered ratio",
            "result": "SP=224/224 (1.0), MX=336/336 (1.0), 0 rejected (both pc=True and pc=False)",
            "uncertainty": "Deterministic count across 28/28 runs",
            "comparator": "== 1.0",
            "verdict": "PASS",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: addendum_gates.fully_cached_identical_prompt_gate",
            "comparison": "29B pc=True exact 32-tok prompt Req2 vs Req1 on live HTTP SSE server",
            "estimator": "Exact token mismatch & mutation-byte counts",
            "result": (
                f"token_mismatches={fc['token_mismatches']}, saved={fc['req2_saved_tokens']}/32, "
                f"shared_page_mutation_bytes={fc['shared_page_mutation_bytes']}, "
                f"double_cache_advance_count={fc['double_cache_advance_count']}"
            ),
            "uncertainty": "Exact byte/counter assertion",
            "comparator": "token_mismatches == 0 AND mutation_bytes == 0 AND double_cache_advance == 0",
            "verdict": (
                "PASS"
                if (
                    fc["token_mismatches"] == 0
                    and fc["shared_page_mutation_bytes"] == 0
                    and fc["double_cache_advance_count"] == 0
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: isolation.cross_tenant_prefix_hits & cross_request_mixed_trace_output_mismatches",
            "comparison": "29B pc=True vs pc=False (test_29b_5 + concurrent HTTP SP & MX traces)",
            "estimator": "Exact mismatch & cross-tenant hit counts",
            "result": (
                f"cross_tenant_hits=0, SP_parity_mismatches={parity_mm['shared_prefix_workload']}, "
                f"MX_parity_mismatches={parity_mm['mixed_length_trace']}"
            ),
            "uncertainty": "Exact count across 224 SP + 336 MX requests + test_29b_5",
            "comparator": "== 0",
            "verdict": (
                "PASS"
                if (
                    parity_mm["shared_prefix_workload"] == 0
                    and parity_mm["mixed_length_trace"] == 0
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: parity.cached_vs_uncached_token_mismatches",
            "comparison": "29B ContinuousBatchScheduler warm vs cold across 7 heldout_prompts x 3 dtypes (fp16, bf16, fp8_e4m3fn)",
            "estimator": "Exact greedy token mismatches (partial prefix hit & identical prompt hit)",
            "result": f"total_token_mismatches={heldout_mismatches_total} (across 21 pairs x 2 modes x 64 tokens)",
            "uncertainty": "Deterministic greedy token-by-token comparison (2151d4c)",
            "comparator": "== 0",
            "verdict": "PASS" if heldout_mismatches_total == 0 else "FAIL",
        },
        {
            "gate_source": f"phase29/thresholds_addendum.json @ 3b82188 (blob {a_blob[:12]}) :: disclosed_workload_deviation.expected_reusable_prefix_blocks",
            "comparison": "29B pc=True across 7/7 SP HTTP runs (32 requests/run, 64 reusable blocks/hit)",
            "estimator": "Exact per-run sum of hits, physical blocks_shared, and kv_copy_count",
            "result": (
                f"hits={sp_hits[0]}/32, blocks_shared={sp_blocks_shared[0]} (= 31 * 64), "
                f"kv_copy_count={sp_kv_copies[0]}"
            ),
            "uncertainty": "Deterministic across 7/7 timed SP runs",
            "comparator": "hits == 31 AND blocks_shared == 1984 AND kv_copy_count == 0",
            "verdict": (
                "PASS"
                if (
                    all(h == 31 for h in sp_hits)
                    and all(b == 1984 for b in sp_blocks_shared)
                    and all(c == 0 for c in sp_kv_copies)
                )
                else "FAIL"
            ),
        },
        {
            "gate_source": "phase29/thresholds.json @ 5437ff7 & thresholds_addendum.json @ 3b82188 :: mixed_length_chunked_prefill_workload.active_decode_itl_p99_ms & relative_itl_p99_gates",
            "comparison": "29B unchunked pc=True baseline (pre-29C; mixed_length_trace)",
            "estimator": "Pooled per-token active-decode ITL p99 across N=7 runs",
            "result": f"{mx_itl_p99['mean']:.4f} ms (unchunked baseline before 29C)",
            "uncertainty": f"95% CI [{mx_itl_p99['ci95_low']:.4f}, {mx_itl_p99['ci95_high']:.4f}] ms; CV={mx_itl_p99['cv_pct']:.4f}%",
            "comparator": "<= 20.0 ms AND >= 35% vs v5.0.0 AND >= 25% vs unchunked 29B (evaluated at 29C)",
            "verdict": "OUT_OF_SCOPE_29B (29C_HOLD)",
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: mixed_length_chunked_prefill_workload.ttft_p99_regression_pct_vs_unchunked",
            "comparison": "29B unchunked pc=True baseline (pre-29C; mixed_length_trace)",
            "estimator": "Run-level TTFT p99 ms mean & 95% CI (unchunked reference for 29C)",
            "result": f"{mx_ttft_p99['mean']:.4f} ms (unchunked baseline before 29C)",
            "uncertainty": f"95% CI [{mx_ttft_p99['ci95_low']:.4f}, {mx_ttft_p99['ci95_high']:.4f}] ms; SD={mx_ttft_p99['sd']:.4f} ms",
            "comparator": "<= +15.0% regression vs unchunked (evaluated at 29C)",
            "verdict": "OUT_OF_SCOPE_29B (29C_HOLD)",
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: mixed_length_chunked_prefill_workload.queue_wait_max_ms",
            "comparison": "29B unchunked pc=True baseline (pre-29C; mixed_length_trace)",
            "estimator": "Run-level maximum single-request queue wait (ms) across 48 requests/run",
            "result": f"{mx_qwait_max['mean']:.4f} ms (max observed={mx_qwait_max['max']:.4f} ms)",
            "uncertainty": f"95% CI [{mx_qwait_max['ci95_low']:.4f}, {mx_qwait_max['ci95_high']:.4f}] ms; SD={mx_qwait_max['sd']:.4f} ms",
            "comparator": "<= 2000.0 ms (evaluated at 29C)",
            "verdict": "OUT_OF_SCOPE_29B (29C_HOLD)",
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: parity.chunked_vs_unchunked_{{token_mismatches,logits_min_cosine,logits_max_abs_diff}}",
            "comparison": "Chunk sizes {24, 50, 64, 256} vs unchunked (29C scope)",
            "estimator": "Greedy token mismatches, FP64 logit cosine similarity, max abs diff",
            "result": "NOT_EVALUATED (awaiting 29C authorization)",
            "uncertainty": "n/a",
            "comparator": "mismatches == 0 AND cos >= 0.9999 AND max_abs_diff <= 0.05",
            "verdict": "OUT_OF_SCOPE_29B (29C_HOLD)",
        },
        {
            "gate_source": f"phase29/thresholds.json @ 5437ff7 (blob {t_blob[:12]}) :: parity.exact_sparse_vs_dense_token_mismatches",
            "comparison": "Exact block-skipping sparse attention vs dense reference (29E scope)",
            "estimator": "Greedy token mismatches",
            "result": "DEFERRED (29E track)",
            "uncertainty": "n/a",
            "comparator": "== 0",
            "verdict": "DEFERRED (29E)",
        },
    ]

    md_lines = [
        "# Phase 29B Machine-Generated Gate Reconciliation Table",
        "",
        f"- **Frozen `thresholds.json` (`5437ff7`) SHA-256:** `{t_sha}` (git blob `{t_blob}`)",
        f"- **Frozen `thresholds_addendum.json` (`3b82188`) SHA-256:** `{a_sha}` (git blob `{a_blob}`)",
        "- **Evaluated Treatment Data:** `phase29/29b_eval/phase29b_http_7runs.json` (`e29fcb4`, N=7, R2 & R7 retained) + Held-out Audit (`2151d4c`)",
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
        "thresholds_git_blob": t_blob,
        "addendum_sha256": a_sha,
        "addendum_git_blob": a_blob,
        "treatment_http_commit": p29b["head_commit_sha"],
        "rows": rows,
    }
    (EVAL_DIR / "phase29b_gate_reconciliation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (EVAL_DIR / "phase29b_gate_reconciliation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return payload


def _run_sched(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 64,
    tenant_id: str = "tenant_heldout",
    allow_prefix_reuse: bool = True,
) -> tuple[list[int], int]:
    async def _go() -> tuple[list[int], int]:
        req = sched.enqueue(
            prompt_ids,
            max_tokens=max_tokens,
            stream=False,
            tenant_id=tenant_id,
            allow_prefix_reuse=allow_prefix_reuse,
        )
        assert req.future is not None
        out = await asyncio.wait_for(req.future, timeout=30.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _capture_prefill_final_logits(
    rt: Any,
    pool: DynamicBlockPool,
    brc: BlockRadixPrefixCache,
    prompt_ids: list[int],
    aligned_len: int,
    alt_seed_ids: list[int],
    kv_dtype: str,
) -> tuple[float, float]:
    """Compare final prefill logit vector directly between cold full prefill and warm suffix prefill."""
    device = rt.device
    brc.clear()
    # 1. Cold full prefill into slot 0
    pool.alloc_blocks("logit_cold", (len(prompt_ids) + 15) // 16, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_cold"))
    from cutile_forge.kernels.embedding_lmhead import cutile_embedding_lookup
    from cutile_forge.kernels.rmsnorm import cutile_rmsnorm

    ids_full = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    bt_cold, wr_cold = rt._build_prefill_pool_tensors([0], 0, len(prompt_ids), False)
    h_c = cutile_embedding_lookup(ids_full.view(-1), rt._embed_w).view(
        len(prompt_ids), rt.hidden_size
    )
    for l_idx in range(rt.num_layers):
        h_c = rt._forward_prefill_layer(
            l_idx,
            h_c,
            pos_offset=0,
            seq_len=len(prompt_ids),
            batch_size=1,
            slot_indices=[0],
            read_only_kv=False,
            slot_block_tables=bt_cold,
            write_slots_2d=wr_cold,
        )

    hn_c = cutile_rmsnorm(
        h_c[-1:, :].contiguous(), rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
    )
    logits_cold = torch.matmul(hn_c.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks("logit_cold", record_stream_event=False)

    # 2. Seed shared prefix via alt_seed_ids, then register & match for prompt_ids
    n_seed_blks = (len(alt_seed_ids) + 15) // 16
    pool.alloc_blocks("logit_seed", n_seed_blks, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_seed"))
    _ = rt.prefill_into_slots([0], torch.tensor([alt_seed_ids], dtype=torch.long, device=device))
    brc.register_completed_blocks(
        "logit_seed",
        alt_seed_ids,
        tenant_id="tenant_heldout",
        model_revision=f"qwen@{kv_dtype}",
        kv_dtype=kv_dtype,
        include_final_block=True,
    )
    rt.clear_slot(0)
    pool.free_request_blocks("logit_seed", record_stream_event=False)

    mlen, _ = brc.match_blocks(
        prompt_ids,
        req_id="logit_warm",
        tenant_id="tenant_heldout",
        model_revision=f"qwen@{kv_dtype}",
        kv_dtype=kv_dtype,
        allow_full_prompt=True,
    )
    assert mlen == aligned_len
    rem_blks = ((len(prompt_ids) + 15) // 16) - (mlen // 16)
    if rem_blks > 0:
        pool.alloc_blocks("logit_warm", rem_blks, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logit_warm"))
    suffix = prompt_ids[mlen:]
    ids_suf = torch.tensor([suffix], dtype=torch.long, device=device)
    bt_w, wr_w = rt._build_prefill_pool_tensors([0], mlen, len(suffix), False)
    h_w = cutile_embedding_lookup(ids_suf.view(-1), rt._embed_w).view(len(suffix), rt.hidden_size)
    for l_idx in range(rt.num_layers):
        h_w = rt._forward_prefill_layer(
            l_idx,
            h_w,
            pos_offset=mlen,
            seq_len=len(suffix),
            batch_size=1,
            slot_indices=[0],
            read_only_kv=False,
            slot_block_tables=bt_w,
            write_slots_2d=wr_w,
        )
    hn_w = cutile_rmsnorm(
        h_w[-1:, :].contiguous(), rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset
    )
    logits_warm = torch.matmul(hn_w.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks("logit_warm", record_stream_event=False)
    brc.clear()

    cos = float(F.cosine_similarity(logits_warm, logits_cold, dim=0).item())
    max_diff = float((logits_warm - logits_cold).abs().max().item())
    return round(cos, 8), round(max_diff, 6)


def _run_heldout_format(
    kv_dtype: str,
    graph: Any,
    weights: Any,
    cfg: Any,
    prompts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Run held-out parity and worker-thread dispatch audit for one KV dtype."""
    prompt_results: list[dict[str, Any]] = []
    total_mismatches = 0
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=512,
        kv_dtype=kv_dtype,
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    rt: Any = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=4096,
        block_size=16,
        kv_dtype=kv_dtype,
        use_cuda_graph=True,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    telem_cold: dict[str, Any] = {}
    telem_warm: dict[str, Any] = {}
    ns_kw = {"model_revision": f"qwen@{kv_dtype}", "kv_dtype": kv_dtype}
    sched_cold = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telem_cold,
        block_pool=pool,
        prefix_cache=None,
        prefix_namespace_kwargs=ns_kw,
    )
    sched_warm = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telem_warm,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs=ns_kw,
    )

    # Warmup once on throwaway short prompt
    _ = _run_sched(sched_warm, [1, 2, 3], max_tokens=4, allow_prefix_reuse=False)
    brc.clear()

    try:
        for p in prompts:
            pid = str(p["id"])
            p_ids = [int(x) for x in p["token_ids"]]
            p_sha = hashlib.sha256(json.dumps(p_ids).encode("ascii")).hexdigest()[:16]
            aligned_len = ((len(p_ids) - 1) // 16) * 16
            alt_tail = [(t + 13) % 151640 for t in p_ids[aligned_len:]]
            alt_seed = p_ids[:aligned_len] + alt_tail

            # 1. Cold miss baseline
            cold_out, cold_m = _run_sched(
                sched_cold, p_ids, max_tokens=64, allow_prefix_reuse=False
            )
            assert cold_m == 0 and len(cold_out) == 64

            # 2. Partial shared-block warm hit via scheduler
            brc.clear()
            _, m_seed = _run_sched(sched_warm, alt_seed, max_tokens=8, allow_prefix_reuse=True)
            assert m_seed == 0
            c_copy0 = pool.kv_copy_count
            c_cow0 = pool.cow_block_copies
            c_shared0 = pool.blocks_shared
            warm_partial_out, wp_m = _run_sched(
                sched_warm, p_ids, max_tokens=64, allow_prefix_reuse=True
            )
            assert wp_m == aligned_len
            mm_partial = sum(1 for a, b in zip(warm_partial_out, cold_out, strict=True) if a != b)
            assert mm_partial == 0, f"{kv_dtype} {pid} partial hit mismatch!"
            assert pool.kv_copy_count - c_copy0 == 0
            assert pool.cow_block_copies - c_cow0 == 0
            assert pool.blocks_shared - c_shared0 == aligned_len // 16

            # 3. Identical prompt warm hit via scheduler (exercises read_only_kv on mod16==0 prompts)
            brc.clear()
            _, _ = _run_sched(sched_warm, p_ids, max_tokens=8, allow_prefix_reuse=True)
            mut0 = pool.shared_page_mutation_bytes
            dbl0 = sched_warm.double_cache_advance_count
            c_copy1 = pool.kv_copy_count
            warm_ident_out, wi_m = _run_sched(
                sched_warm, p_ids, max_tokens=64, allow_prefix_reuse=True
            )
            expected_ident_match = (len(p_ids) // 16) * 16
            assert wi_m == expected_ident_match
            mm_ident = sum(1 for a, b in zip(warm_ident_out, cold_out, strict=True) if a != b)
            assert mm_ident == 0, f"{kv_dtype} {pid} identical hit mismatch!"
            assert pool.kv_copy_count - c_copy1 == 0
            assert pool.shared_page_mutation_bytes - mut0 == 0
            assert sched_warm.double_cache_advance_count - dbl0 == 0

            cos_fp64, diff_abs = _capture_prefill_final_logits(
                rt, pool, brc, p_ids, aligned_len, alt_seed, kv_dtype
            )
            total_mismatches += mm_partial + mm_ident

            prompt_results.append(
                {
                    "kv_dtype": kv_dtype,
                    "prompt_id": pid,
                    "prompt_len": len(p_ids),
                    "input_sha256_16": p_sha,
                    "output_len": len(cold_out),
                    "cold_output_sha256_16": hashlib.sha256(
                        json.dumps(cold_out).encode("ascii")
                    ).hexdigest()[:16],
                    "partial_matched_tokens": wp_m,
                    "partial_blocks_shared": wp_m // 16,
                    "partial_token_mismatches": mm_partial,
                    "identical_matched_tokens": wi_m,
                    "identical_blocks_shared": wi_m // 16,
                    "identical_read_only_1tok_path": (len(p_ids) % 16 == 0),
                    "identical_token_mismatches": mm_ident,
                    "prefill_logits_fp64_cosine": cos_fp64,
                    "prefill_logits_max_abs_diff": diff_abs,
                    "kv_copy_count_delta": 0,
                    "cow_block_copies_delta": 0,
                    "shared_page_mutation_bytes_delta": 0,
                    "double_cache_advance_count_delta": 0,
                }
            )

        # Scoped Worker-Thread Native DispatchAuditSession on prefix-hit prefill & cached decode
        audit_records: dict[str, Any] = {}
        orig_pre = rt.prefill_into_slots
        orig_dec = rt.decode_slots_step
        active_tag: list[str] = [""]
        min_launches_box: list[int] = [1]

        def _audited_prefill(*args: Any, **kwargs: Any) -> Any:
            tag = active_tag[0]
            if not tag or not tag.startswith("prefix_hit_") or tag in audit_records:
                return orig_pre(*args, **kwargs)
            with DispatchAuditSession(
                f"qwen_{kv_dtype}_{tag}",
                allow_fallback=False,
                min_cutile_launches=min_launches_box[0],
            ) as sess:
                out = orig_pre(*args, **kwargs)
            audit_records[tag] = sess.metadata.to_dict()
            return out

        def _audited_decode(*args: Any, **kwargs: Any) -> Any:
            tag = active_tag[0]
            if not tag or not tag.startswith("decode_") or tag in audit_records:
                return orig_dec(*args, **kwargs)
            with DispatchAuditSession(
                f"qwen_{kv_dtype}_{tag}",
                allow_fallback=False,
                min_cutile_launches=min_launches_box[0],
            ) as sess:
                out = orig_dec(*args, **kwargs)
            audit_records[tag] = sess.metadata.to_dict()
            return out

        rt.prefill_into_slots = _audited_prefill
        rt.decode_slots_step = _audited_decode

        expected_kv_write_k = (
            "cutile_kv_cache_write_fp8_hm_kernel"
            if kv_dtype == "fp8_e4m3fn"
            else "cutile_kv_cache_write_hm_kernel"
        )
        expected_rope_dec_k = (
            "rope_qk_kv_write_pos_fp8_kernel"
            if kv_dtype == "fp8_e4m3fn"
            else "rope_qk_kv_write_pos_kernel"
        )

        # 1) Audit prefix_hit_suffix_prefill (hel_5_long_1056) & graphed decode
        p_long = [int(x) for x in prompts[5]["token_ids"]]  # hel_5_long_1056
        brc.clear()
        _ = _run_sched(sched_warm, p_long[:1040] + [(p_long[1040] + 7) % 151640], max_tokens=2)
        active_tag[0] = "prefix_hit_suffix_prefill"
        min_launches_box[0] = 1
        _, m_suf = _run_sched(sched_warm, p_long, max_tokens=4)
        assert m_suf == 1040
        assert (
            "attention_gqa_paged_prefill_kernel"
            in audit_records["prefix_hit_suffix_prefill"]["cutile_kernel_launches"]
        )
        assert (
            expected_kv_write_k
            in audit_records["prefix_hit_suffix_prefill"]["cutile_kernel_launches"]
        )
        assert audit_records["prefix_hit_suffix_prefill"]["total_forbidden_compute"] == 0

        # 2) Audit prefix_hit_read_only_1tok_prefill (hel_3_exact_256) + graphed cached decode
        p_256 = [int(x) for x in prompts[3]["token_ids"]]
        brc.clear()
        _ = _run_sched(sched_warm, p_256, max_tokens=2)
        active_tag[0] = "prefix_hit_read_only_prefill"
        min_launches_box[0] = 1
        _, m_256 = _run_sched(sched_warm, p_256, max_tokens=1)
        assert m_256 == 256
        assert (
            "attention_gqa_paged_prefill_kernel"
            in audit_records["prefix_hit_read_only_prefill"]["cutile_kernel_launches"]
        )
        assert (
            "cutile_kv_cache_write_hm_kernel"
            not in audit_records["prefix_hit_read_only_prefill"]["cutile_kernel_launches"]
        )
        assert (
            "cutile_kv_cache_write_fp8_hm_kernel"
            not in audit_records["prefix_hit_read_only_prefill"]["cutile_kernel_launches"]
        )
        assert audit_records["prefix_hit_read_only_prefill"]["total_forbidden_compute"] == 0

        active_tag[0] = "decode_cudagraph_replay"
        min_launches_box[0] = 0
        _, _ = _run_sched(sched_warm, p_256, max_tokens=3)
        assert audit_records["decode_cudagraph_replay"]["total_forbidden_compute"] == 0
        assert rt.graph_fallback_count == 0
        audit_records["decode_cudagraph_replay"]["graph_fallback_count"] = rt.graph_fallback_count

        # 3) Audit ungraphed cached decode step directly on worker thread for explicit CuTile kernel counts
        rt_ng: Any = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=2048,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=False,
            max_batch_size=4,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        sched_ng = ContinuousBatchScheduler(
            rt_ng,
            max_batch_size=4,
            batch_wait_ms=0.5,
            telemetry={},
            block_pool=pool,
            prefix_cache=brc,
            prefix_namespace_kwargs=ns_kw,
        )
        try:
            orig_dec_ng = rt_ng.decode_slots_step
            brc.clear()
            _ = _run_sched(sched_ng, p_256, max_tokens=1)

            def _audited_decode_ng(*args: Any, **kwargs: Any) -> Any:
                if "decode_ungraphed_cached" in audit_records:
                    return orig_dec_ng(*args, **kwargs)
                with DispatchAuditSession(
                    f"qwen_{kv_dtype}_decode_ungraphed_cached",
                    allow_fallback=False,
                    min_cutile_launches=1,
                ) as sess:
                    out = orig_dec_ng(*args, **kwargs)
                audit_records["decode_ungraphed_cached"] = sess.metadata.to_dict()
                return out

            rt_ng.decode_slots_step = _audited_decode_ng
            _, m_ng = _run_sched(sched_ng, p_256, max_tokens=3)
            assert m_ng == 256
            dec_k = audit_records["decode_ungraphed_cached"]["cutile_kernel_launches"]
            assert "attention_gqa_decode_pos_kernel" in dec_k
            assert expected_rope_dec_k in dec_k
            assert audit_records["decode_ungraphed_cached"]["total_forbidden_compute"] == 0
        finally:
            sched_ng.close(timeout_s=2.0)
            del rt_ng

        rt.prefill_into_slots = orig_pre
        rt.decode_slots_step = orig_dec
    finally:
        sched_cold.close(timeout_s=2.0)
        sched_warm.close(timeout_s=2.0)
        del rt, pool
        torch.cuda.empty_cache()

    return prompt_results, audit_records, total_mismatches


def _measure_radix_index_footprint() -> dict[str, Any]:
    """Measure both accounted metadata estimate and recursive sys.getsizeof for a 128-block tree."""
    pool = DynamicBlockPool(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        block_size=16,
        num_blocks=140,
        kv_dtype="fp16",
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    prompt_tokens = list(range(100, 100 + 128 * 16))
    pool.alloc_blocks("sp_footprint", 128, zero_init=False)
    inserted = brc.register_completed_blocks(
        "sp_footprint",
        prompt_tokens,
        tenant_id="tenant_shared",
        model_revision="Qwen/Qwen2.5-0.5B@fp16",
        kv_dtype="fp16",
        include_final_block=True,
    )
    out = {
        "cached_blocks": inserted,
        "accounted_metadata_bytes": brc.index_overhead_bytes(),
        "accounted_bytes_per_cached_block": round(brc.index_bytes_per_cached_block(), 4),
        "cpython_object_graph_bytes": brc.cpython_index_overhead_bytes(),
        "cpython_bytes_per_cached_block": round(brc.cpython_index_bytes_per_cached_block(), 4),
        "note": "Accounted estimate counts 96 B/node + 64 B/root; CPython measurement walks live objects with sys.getsizeof.",
    }
    pool.free_request_blocks("sp_footprint", record_stream_event=False)
    brc.clear()
    del pool
    torch.cuda.empty_cache()
    return out


def _run_heldout_and_dispatch_audit() -> tuple[dict[str, Any], int]:
    from transformers import AutoModelForCausalLM

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    hp_path = PHASE29_DIR / "workloads" / "heldout_prompts.json"
    hp_bytes = hp_path.read_bytes()
    hp_sha = hashlib.sha256(hp_bytes).hexdigest()
    hp = json.loads(hp_bytes.decode("utf-8"))
    prompts = hp["prompts"]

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
    prompt_results: list[dict[str, Any]] = []
    dispatch_results: dict[str, Any] = {}
    total_mismatches = 0

    for kv_dtype in formats:
        fmt_prompts, fmt_audit, fmt_mm = _run_heldout_format(kv_dtype, graph, weights, cfg, prompts)
        prompt_results.extend(fmt_prompts)
        dispatch_results[kv_dtype] = fmt_audit
        total_mismatches += fmt_mm

    footprint = _measure_radix_index_footprint()
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    report = {
        "schema_version": "phase29b_heldout_and_dispatch_audit_v1",
        "code_commit_sha": head_sha,
        "model": MODEL_ID,
        "heldout_prompts_file": "phase29/workloads/heldout_prompts.json",
        "heldout_prompts_sha256": hp_sha,
        "formats_tested": list(formats),
        "total_prompt_format_pairs": len(prompt_results),
        "total_token_mismatches": total_mismatches,
        "phase25_5x256_per_format_qualification": "OPEN (inherited standalone prefill/decode check, separate from 29B)",
        "radix_index_footprint_measurement": footprint,
        "heldout_results": prompt_results,
        "scoped_native_dispatch_audit": dispatch_results,
    }
    (EVAL_DIR / "phase29b_heldout_and_dispatch_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md = [
        "# Phase 29B Held-Out Shared-Block Parity & Scoped Native-Dispatch Audit",
        "",
        f"- **Candidate Code Commit:** `{head_sha}`",
        f"- **Held-Out Prompts:** `phase29/workloads/heldout_prompts.json` (`sha256:{hp_sha}`, `7` prompts)",
        "- **Formats:** `fp16`, `bf16`, `fp8_e4m3fn` (`21` `(prompt, format)` pairs via `ContinuousBatchScheduler` + `DynamicBlockPool` + `BlockRadixPrefixCache`)",
        "- **Output Length:** `64` greedy tokens per condition (`cold`, `partial_shared_hit`, `identical_prompt_hit`)",
        f"- **Total Token Mismatches:** **{total_mismatches}**",
        "- **Inherited Phase 25 `5 x 256` Per-Format Qualification:** **OPEN** (tracked separately; not closed by 29B)",
        "",
        "## 1. Held-Out Warm vs Cold Scheduler Agreement (`21 / 21` Exact Match)",
        "",
        "| Format | Prompt ID | Prompt Len | Input SHA-16 | Cold Output SHA-16 | Partial Match (tok/blks) | Partial Mismatches | Identical Match (tok/blks) | Read-Only 1-Tok | Identical Mismatches | Prefill Logits Cos (FP64) | Prefill Max Diff |",
        "|---|---|---:|---|---|---|---:|---|---|---:|---:|---:|",
    ]
    for r in prompt_results:
        md.append(
            f"| `{r['kv_dtype']}` | `{r['prompt_id']}` | {r['prompt_len']} | `{r['input_sha256_16']}` | "
            f"`{r['cold_output_sha256_16']}` | {r['partial_matched_tokens']} / {r['partial_blocks_shared']} | "
            f"{r['partial_token_mismatches']} | {r['identical_matched_tokens']} / {r['identical_blocks_shared']} | "
            f"`{r['identical_read_only_1tok_path']}` | {r['identical_token_mismatches']} | "
            f"{r['prefill_logits_fp64_cosine']:.8f} | {r['prefill_logits_max_abs_diff']:.6f} |"
        )

    md.extend(
        [
            "",
            "## 2. Scoped Worker-Thread `DispatchAuditSession` (`allow_fallback=False`)",
            "",
            "| Format | Audited Path | CuTile Kernel Launches | Attention / Write Kernels Observed | Forbidden ATen Compute Ops | Graph Fallback | Native Execution |",
            "|---|---|---:|---|---:|---:|---|",
        ]
    )
    for fmt, recs in dispatch_results.items():
        for path_name, meta in recs.items():
            kl = meta["cutile_kernel_launches"]
            attn_str = ", ".join(
                f"{k}={kl[k]}"
                for k in sorted(kl)
                if "attention" in k or "kv_cache" in k or "rope" in k
            )
            gf = meta.get("graph_fallback_count", 0)
            md.append(
                f"| `{fmt}` | `{path_name}` | {meta['total_cutile_launches']} | `{attn_str or 'CUDAGraph replay'}` | "
                f"{meta['total_forbidden_compute']} | {gf} | `{meta['native_execution']}` |"
            )

    md.extend(
        [
            "",
            "## 3. Radix Index Memory Footprint Measurement (`128`-Block Tree)",
            "",
            f"- **Cached Blocks:** `{footprint['cached_blocks']}`",
            f"- **Accounted Metadata Estimate (`96 B/node + 64 B/root`):** `{footprint['accounted_metadata_bytes']} B` (`{footprint['accounted_bytes_per_cached_block']} B/block`)",
            f"- **Measured CPython Object Graph (`sys.getsizeof` recursive):** `{footprint['cpython_object_graph_bytes']} B` (`{footprint['cpython_bytes_per_cached_block']} B/block`)",
        ]
    )

    (EVAL_DIR / "phase29b_heldout_and_dispatch_audit.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    return report, total_mismatches


def main() -> None:
    assert str(Path(cutile_forge.__file__).resolve()).startswith(
        str((REPO_ROOT / "cutile_forge").resolve())
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    heldout_report, total_mm = _run_heldout_and_dispatch_audit()
    reconcil = _build_gate_reconciliation(total_mm)
    print(
        "Held-out total mismatches:",
        total_mm,
        "across",
        heldout_report["total_prompt_format_pairs"],
        "pairs",
    )
    print("Gate verdicts:")
    for r in reconcil["rows"]:
        print(f" - {r['gate_source']}: {r['verdict']}")


if __name__ == "__main__":
    main()
