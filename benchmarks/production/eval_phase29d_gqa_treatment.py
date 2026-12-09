"""Phase 29D N=7 Real-Checkpoint Evaluation for Grouped GQA Decode vs Baseline Audit."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

PROD_DIR = Path(__file__).resolve().parent
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

from audit_phase29d_gqa_baseline import (  # noqa: E402
    OUT_DIR,
    REPO_ROOT,
    T_0975_DF6,
    _measure_checkpoint_baseline,
)


def _independent_pct_change(
    treat_mean: float,
    treat_sd: float,
    base_mean: float,
    base_sd: float,
    *,
    higher_is_better: bool,
    n_runs: int = 7,
) -> dict[str, float]:
    """Delta-method / Welch two-sample Student-t (df = n-1) 95% CI for % change."""
    pct = (
        ((treat_mean - base_mean) / base_mean * 100.0)
        if higher_is_better
        else ((base_mean - treat_mean) / base_mean * 100.0)
    )
    # Propagated SE of (treat - base) / base * 100
    se_diff = math.sqrt((treat_sd**2) / float(n_runs) + (base_sd**2) / float(n_runs))
    se_pct = (se_diff / base_mean) * 100.0 if abs(base_mean) > 1e-12 else 0.0
    half_ci = T_0975_DF6 * se_pct
    return {
        "pct_change": round(pct, 4),
        "ci95_low": round(pct - half_ci, 4),
        "ci95_high": round(pct + half_ci, 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    diff_cutile = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "--", "cutile_forge/"], text=True
    ).strip()
    if diff_cutile:
        raise RuntimeError("cutile_forge/ has uncommitted edits before 29D evaluation!")

    baseline = json.loads((OUT_DIR / "29d_gqa_audit_baseline.json").read_text(encoding="utf-8"))
    base_by_model: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    for b in baseline["empirical_decode_baselines"]:
        base_by_model[b["model_id"]] = {
            (int(m["batch_size"]), int(m["s_kv"])): m for m in b.get("measurements", [])
        }

    specs = [
        {
            "model_id": "Qwen/Qwen2.5-0.5B",
            "model_path": "Qwen/Qwen2.5-0.5B",
            "runtime_kind": "native_fp16",
            "batch_sizes": [1, 8, 16, 32],
            "kv_lens": [512, 2048],
        },
        {
            "model_id": "unsloth/Llama-3.2-1B-Instruct",
            "model_path": "unsloth/Llama-3.2-1B-Instruct",
            "runtime_kind": "native_fp16",
            "batch_sizes": [1, 8, 16, 32],
            "kv_lens": [512, 2048],
        },
        {
            "model_id": "unsloth/gemma-2b-it",
            "model_path": "unsloth/gemma-2b-it",
            "runtime_kind": "native_fp16",
            "batch_sizes": [1, 8, 16],
            "kv_lens": [512, 2048],
        },
        {
            "model_id": "Mistral-7B-4bit",
            "model_path": "/home/arrhat/models/mistral_7b_4bit",
            "runtime_kind": "native_gptq",
            "batch_sizes": [1, 8, 16],
            "kv_lens": [512, 2048],
        },
    ]

    treatments: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    md_lines = [
        "# Phase 29D Grouped GQA Decode Evaluation vs Baseline",
        "",
        f"- **Baseline Commit:** `{baseline['head_commit_sha']}` | **Grouped GQA Commit:** `{head_sha}`",
        "- **Note:** KV load volumes below are **analytically estimated kernel load volumes** (1 CTA per `H_kv` group instead of 1 CTA per `H_q` head -> `G`× reduction in issued KV loads), **not measured physical DRAM traffic**.",
        "",
        "| Checkpoint (`G`) | `B` | `S_kv` | Analytic Issued KV (Before -> After) | Attn ms (Before -> After) | Attn Delta (95% CI) | E2E `tok/s` (Before -> After) | E2E Delta (95% CI) |",
        "|---|---:|---:|---|---|---|---|---|",
    ]

    for sp in specs:
        print(f"Measuring 29D grouped GQA treatment for {sp['model_id']}...")
        rec = _measure_checkpoint_baseline(sp, sp["batch_sizes"], sp["kv_lens"], n_runs=7)
        rec["status"] = "MEASURED"
        g_ratio = int(rec["gqa_ratio"])
        b_map = base_by_model[sp["model_id"]]

        for m in rec["measurements"]:
            bsz = int(m["batch_size"])
            s_kv = int(m["s_kv"])
            mb = b_map[(bsz, s_kv)]
            # With grouped GQA kernel (grid = (1, B*H_kv, 1)), issued kernel KV loads equal unique KV
            issued_after_bytes = int(m["analytic_unique_kv_bytes"])
            m["analytic_issued_kv_bytes_grouped"] = issued_after_bytes
            m["analytic_issued_kv_mb_grouped"] = m["analytic_unique_kv_mb"]
            m["analytic_issued_kv_reduction_factor"] = g_ratio

            attn_delta = _independent_pct_change(
                float(m["attn_kernel_ms"]["mean"]),
                float(m["attn_kernel_ms"]["sd"]),
                float(mb["attn_kernel_ms"]["mean"]),
                float(mb["attn_kernel_ms"]["sd"]),
                higher_is_better=False,
            )
            e2e_delta = _independent_pct_change(
                float(m["e2e_decode_tok_s"]["mean"]),
                float(m["e2e_decode_tok_s"]["sd"]),
                float(mb["e2e_decode_tok_s"]["mean"]),
                float(mb["e2e_decode_tok_s"]["sd"]),
                higher_is_better=True,
            )
            comp = {
                "model_id": sp["model_id"],
                "gqa_ratio": g_ratio,
                "batch_size": bsz,
                "s_kv": s_kv,
                "analytic_issued_kv_mb_before": mb["analytic_issued_kv_mb"],
                "analytic_issued_kv_mb_after": m["analytic_issued_kv_mb_grouped"],
                "analytic_load_reduction_pct": round((1.0 - 1.0 / g_ratio) * 100.0, 2),
                "attn_ms_before": mb["attn_kernel_ms"],
                "attn_ms_after": m["attn_kernel_ms"],
                "attn_latency_reduction": attn_delta,
                "e2e_tok_s_before": mb["e2e_decode_tok_s"],
                "e2e_tok_s_after": m["e2e_decode_tok_s"],
                "e2e_throughput_gain": e2e_delta,
            }
            comparisons.append(comp)
            md_lines.append(
                f"| `{sp['model_id']}` (`{g_ratio}x`) | {bsz} | {s_kv} | "
                f"{mb['analytic_issued_kv_mb']:.2f} -> {m['analytic_issued_kv_mb_grouped']:.2f} MB (`-{100*(1-1/g_ratio):.1f}%`) | "
                f"{mb['attn_kernel_ms']['mean']:.3f} -> {m['attn_kernel_ms']['mean']:.3f} | "
                f"**{attn_delta['pct_change']:+.2f}%** `[{attn_delta['ci95_low']:+.2f}%, {attn_delta['ci95_high']:+.2f}%]` | "
                f"{mb['e2e_decode_tok_s']['mean']:.1f} -> {m['e2e_decode_tok_s']['mean']:.1f} | "
                f"**{e2e_delta['pct_change']:+.2f}%** `[{e2e_delta['ci95_low']:+.2f}%, {e2e_delta['ci95_high']:+.2f}%]` |"
            )

        treatments.append(rec)

    payload = {
        "phase": "phase29d_grouped_gqa_evaluation",
        "baseline_commit_sha": baseline["head_commit_sha"],
        "head_commit_sha": head_sha,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "analytic_load_note": (
            "Analytic KV load volumes represent logical ct.load/ct.gather bytes issued by CTAs; "
            "hardware DRAM counters remain unavailable (ERR_NVGPUCTRPERM)."
        ),
        "treatment_decode_runs": treatments,
        "comparisons": comparisons,
    }
    (OUT_DIR / "29d_gqa_treatment_7runs.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "29d_comparison_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines[6:]))


if __name__ == "__main__":
    main()
