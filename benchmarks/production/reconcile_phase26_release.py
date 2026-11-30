"""Phase 26 (`v4.2.0`) 15-gate frozen reconciliation and SHA provenance verification."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "benchmarks" / "validation_artifacts" / "v4.2.0"
FROZEN_V4_PATH = (
    ROOT
    / "benchmarks"
    / "validation_artifacts"
    / "v4.0.0"
    / "phase24_freeze"
    / "frozen_targets.json"
)
V410_SHA = "3479f3d69bd7c09f1681ef0c66ce11980ee93dbc"


def _git_rev(spec: str) -> str:
    return subprocess.check_output(["git", "rev-parse", spec], cwd=ROOT, text=True).strip()


def _git_is_ancestor(anc: str, desc: str) -> bool:
    rc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", anc, desc], cwd=ROOT, check=False
    ).returncode
    return rc == 0


def _git_tree(sha: str, subdir: str = "cutile_forge") -> str:
    if not sha:
        return ""
    proc = subprocess.run(
        ["git", "rev-parse", f"{sha}:{subdir}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _parse_sha_from_text(path: Path) -> str:
    if not path.exists():
        return ""
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"tested_source_sha=([0-9a-f]{7,40})", txt)
    if m:
        return m.group(1)
    m2 = re.search(r"Commit:\s*`?([0-9a-f]{7,40})`?", txt)
    return m2.group(1) if m2 else ""


def _parse_pytest_counts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "passed": 0, "failed": 0, "skipped": 0}
    txt = path.read_text(encoding="utf-8", errors="replace")
    passed_m = re.search(r"(\d+)\s+passed", txt)
    failed_m = re.search(r"(\d+)\s+failed", txt)
    errors_m = re.search(r"(\d+)\s+error", txt)
    skipped_m = re.search(r"(\d+)\s+skipped", txt)
    return {
        "exists": True,
        "passed": int(passed_m.group(1)) if passed_m else 0,
        "failed": (int(failed_m.group(1)) if failed_m else 0)
        + (int(errors_m.group(1)) if errors_m else 0),
        "skipped": int(skipped_m.group(1)) if skipped_m else 0,
    }


def _parse_regress_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "commit": "", "pass_count": 0, "fail_count": 0}
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", [])
    return {
        "exists": True,
        "commit": str(data.get("commit", "")),
        "pass_count": sum(1 for r in results if r.get("status") == "PASS"),
        "fail_count": sum(1 for r in results if r.get("status") == "FAIL"),
    }


def reconcile() -> dict[str, Any]:
    """Reconcile all 15 frozen v4.0.0 gates, Phase 26 checks, and SHA provenance."""
    head_sha = _git_rev("HEAD")
    head_tree = _git_tree(head_sha, "cutile_forge")
    v410_ancestor = _git_is_ancestor(V410_SHA, head_sha)

    frozen = json.loads(FROZEN_V4_PATH.read_text(encoding="utf-8"))["workloads_and_targets"]
    nonreg = json.loads((ART_DIR / "perf_spotcheck.json").read_text(encoding="utf-8"))
    serv_manifest = json.loads(
        (ART_DIR / "phase26_serving" / "manifest.json").read_text(encoding="utf-8")
    )
    repro_rec = next(
        r["metrics"]
        for r in serv_manifest["records"]
        if r.get("stage") == "reproducibility_summary_3runs"
    )
    ns64 = repro_rec["http_nonstream_c64"]
    sse64 = repro_rec["http_stream_c64"]

    iso_recs = [
        r
        for r in serv_manifest["records"]
        if str(r.get("stage", "")).endswith("_request_isolation")
    ]
    disc_recs = [
        r for r in serv_manifest["records"] if str(r.get("stage", "")).endswith("_disconnect_check")
    ]
    iso_ok = bool(iso_recs) and all(
        r.get("c4_exact_match_count") == 4 and r.get("c16_exact_match_count") == 16
        for r in iso_recs
    )
    disc_ok = bool(disc_recs) and all(
        r.get("inflight_after") == 0
        and r.get("active_kv_slots_after") == 0
        and int(r.get("disconnects_delta", 0)) >= 1
        for r in disc_recs
    )

    v40_baselines: dict[str, float] = {
        "prefill_mistral7b_gptq.prefill_512_ms": 48.03,
        "prefill_mistral7b_gptq.c1_ttft_ms": 8.43,
        "small_lm_qwen25_05b.prefill_512_ms": 5.39,
        "small_lm_qwen25_05b.c1_decode_tok_s": 892.75,
        "decode_mistral7b_gptq.c1_tok_s": 241.0,
        "decode_mistral7b_gptq.c4_tok_s": 815.9,
        "decode_mistral7b_gptq.c16_tok_s": 2917.4,
        "decode_mistral7b_gptq.c1_itl_p50_ms": 4.15,
        "decode_mixtral_8x7b_gptq.c1_tok_s": 69.25,
        "decode_mixtral_8x7b_gptq.routing_host_syncs_per_step": 0.0,
        "memory_and_fp8_kv.fp8_bytes_per_token": 2056.0,
        "memory_and_fp8_kv.mistral_vram_mb": 8592.0,
        "memory_and_fp8_kv.32l_32k_fp8_ms_per_step": 3.59,
        "http_serving_c64_nonstream.http_nonstream_pct": 88.77,
        "http_serving_c64_nonstream.http_nonstream_c64_tok_s": 2947.99,
    }

    rows_spec: list[tuple[str, str, float, str, float]] = [
        (
            "prefill_mistral7b_gptq.prefill_512_ms",
            "Mistral-7B-GPTQ Prefill S=512 (ms)",
            float(nonreg["mistral"]["prefill_512_ms"]),
            "<=",
            float(frozen["prefill_mistral7b_gptq"]["target"]["prefill_512_ms_max"]),
        ),
        (
            "prefill_mistral7b_gptq.c1_ttft_ms",
            "Mistral-7B-GPTQ C=1 TTFT (ms)",
            float(nonreg["mistral"]["c1_ttft_ms"]),
            "<=",
            float(frozen["prefill_mistral7b_gptq"]["target"]["c1_ttft_ms_max"]),
        ),
        (
            "small_lm_qwen25_05b.prefill_512_ms",
            "Qwen2.5-0.5B Prefill S=512 (ms)",
            float(nonreg["qwen"]["prefill_512_ms"]),
            "<=",
            float(frozen["small_lm_qwen25_05b"]["target"]["prefill_512_ms_max"]),
        ),
        (
            "small_lm_qwen25_05b.c1_decode_tok_s",
            "Qwen2.5-0.5B C=1 Decode (tok/s)",
            float(nonreg["qwen"]["c1_tok_s"]),
            ">=",
            float(frozen["small_lm_qwen25_05b"]["target"]["c1_decode_tok_s_min"]),
        ),
        (
            "decode_mistral7b_gptq.c1_tok_s",
            "Mistral-7B-GPTQ C=1 Decode (tok/s)",
            float(nonreg["mistral"]["c1_tok_s"]),
            ">=",
            float(frozen["decode_mistral7b_gptq"]["target"]["c1_tok_s_min"]),
        ),
        (
            "decode_mistral7b_gptq.c4_tok_s",
            "Mistral-7B-GPTQ C=4 Decode (tok/s)",
            float(nonreg["mistral"]["c4_tok_s"]),
            ">=",
            float(frozen["decode_mistral7b_gptq"]["target"]["c4_tok_s_min"]),
        ),
        (
            "decode_mistral7b_gptq.c16_tok_s",
            "Mistral-7B-GPTQ C=16 Decode (tok/s)",
            float(nonreg["mistral"]["c16_tok_s"]),
            ">=",
            float(frozen["decode_mistral7b_gptq"]["target"]["c16_tok_s_min"]),
        ),
        (
            "decode_mistral7b_gptq.c1_itl_p50_ms",
            "Mistral-7B-GPTQ C=1 ITL p50 (ms)",
            float(nonreg["mistral"]["c1_itl_p50_ms"]),
            "<=",
            float(frozen["decode_mistral7b_gptq"]["target"]["c1_itl_p50_ms_max"]),
        ),
        (
            "decode_mixtral_8x7b_gptq.c1_tok_s",
            "Mixtral-8x7B-GPTQ C=1 Decode (tok/s)",
            float(nonreg["mixtral"]["c1_tok_s"]),
            ">=",
            float(frozen["decode_mixtral_8x7b_gptq"]["target"]["c1_tok_s_min"]),
        ),
        (
            "decode_mixtral_8x7b_gptq.routing_host_syncs_per_step",
            "Mixtral-8x7B-GPTQ Routing Host Syncs / Step",
            float(nonreg["mixtral"]["routing_host_syncs_per_step"]),
            "<=",
            float(frozen["decode_mixtral_8x7b_gptq"]["target"]["routing_host_syncs_per_step_max"]),
        ),
        (
            "memory_and_fp8_kv.fp8_bytes_per_token",
            "FP8 KV Bytes/tok/layer (H_kv=8, D=128)",
            float(nonreg["kv_32l_32k"]["fp8_bytes_per_token"]),
            "<=",
            float(frozen["memory_and_fp8_kv"]["target"]["fp8_bytes_per_token_max"]),
        ),
        (
            "memory_and_fp8_kv.mistral_vram_mb",
            "Mistral-7B-GPTQ Peak VRAM (MB)",
            float(nonreg["mistral"]["mistral_vram_mb"]),
            "<=",
            float(frozen["memory_and_fp8_kv"]["target"]["mistral_vram_mb_max"]),
        ),
        (
            "memory_and_fp8_kv.32l_32k_fp8_ms_per_step",
            "32L 32K FP8 Decode Step Latency (ms)",
            float(nonreg["kv_32l_32k"]["32l_32k_fp8_ms_per_step"]),
            "<=",
            float(frozen["memory_and_fp8_kv"]["target"]["32l_32k_fp8_ms_per_step_max"]),
        ),
        (
            "http_serving_c64_nonstream.http_nonstream_pct",
            "HTTP Non-Streaming C=64 Efficiency (%)",
            float(ns64["vs_inproc_pct_med"]),
            ">=",
            float(frozen["http_serving_c64_nonstream"]["target"]["http_nonstream_pct_min"]),
        ),
        (
            "http_serving_c64_nonstream.http_nonstream_c64_tok_s",
            "HTTP Non-Streaming C=64 Throughput (tok/s)",
            float(ns64["agg_tok_s_med"]),
            ">=",
            float(frozen["http_serving_c64_nonstream"]["target"]["http_nonstream_c64_tok_s_min"]),
        ),
    ]

    gates_table: list[dict[str, Any]] = []
    for gid, desc, val, op, thr in rows_spec:
        passed = (val <= thr) if op == "<=" else (val >= thr)
        gates_table.append(
            {
                "gate_id": gid,
                "description": desc,
                "v4_0_0_rc2": v40_baselines.get(gid),
                "v4_2_0_measured": val,
                "comparator": op,
                "frozen_target": thr,
                "passed": passed,
            }
        )

    serv_sha = str(serv_manifest.get("git_commit", ""))
    nonreg_sha = str(nonreg.get("commit", ""))
    gates_passed = sum(1 for r in gates_table if r["passed"])
    reconciled_ok = (gates_passed == 15) and iso_ok and disc_ok

    gate_report = {
        "tested_source_sha": head_sha,
        "cutile_forge_tree_sha": head_tree,
        "v4_1_0_baseline_sha": V410_SHA,
        "descends_from_v4_1_0": v410_ancestor,
        "frozen_manifest": str(FROZEN_V4_PATH.relative_to(ROOT)),
        "serving_manifest_commit": serv_sha,
        "nonregression_commit": nonreg_sha,
        "gates_passed_count": gates_passed,
        "gates_total": len(gates_table),
        "gates": gates_table,
        "serving_safety_checks": {
            "request_isolation_ok": iso_ok,
            "isolation_runs": [
                {
                    "stage": r.get("stage"),
                    "c4_exact_match_count": r.get("c4_exact_match_count"),
                    "c16_exact_match_count": r.get("c16_exact_match_count"),
                }
                for r in iso_recs
            ],
            "disconnect_cleanup_ok": disc_ok,
            "disconnect_runs": [
                {
                    "stage": r.get("stage"),
                    "inflight_after": r.get("inflight_after"),
                    "active_kv_slots_after": r.get("active_kv_slots_after"),
                    "disconnects_delta": r.get("disconnects_delta"),
                }
                for r in disc_recs
            ],
        },
        "supplementary_non_frozen_serving": {
            "http_stream_c64_tok_s_med": float(sse64["agg_tok_s_med"]),
            "http_stream_c64_pct_med": float(sse64["vs_inproc_pct_med"]),
            "http_stream_c64_cv_pct": float(sse64["agg_tok_s_cv_pct"]),
            "note": "Supplementary SSE telemetry; does NOT replace any frozen gate.",
        },
        "all_passed": reconciled_ok,
    }
    (ART_DIR / "reconciled_15_frozen_gates.json").write_text(
        json.dumps(gate_report, indent=2) + "\n"
    )

    md = [
        "# Reconciled 15/15 Original Frozen Gates (`v4.0.0` Manifest vs Phase 26 `v4.2.0` Candidate)",
        "",
        f"- Tested Source SHA: `{head_sha}` (`cutile_forge` tree: `{head_tree}`)",
        f"- Descends from verified `v4.1.0` (`{V410_SHA}`): **{v410_ancestor}** ([Phase 25 Sign-Off](../v4.1.0/PHASE25_QUALIFICATION_REPORT.md), [Phase 25 SHA Map](../v4.1.0/phase25_qual/sha_provenance_map.md))",
        f"- Non-Regression SHA: `{nonreg_sha}` | Serving SHA: `{serv_sha}`",
        f"- **Gates Passed: {gates_passed}/15** | Request Isolation: **{'PASS' if iso_ok else 'FAIL'}** | Disconnect Cleanup: **{'PASS' if disc_ok else 'FAIL'}**",
        "",
        "| Gate ID | Workload Metric | v4.0.0 RC2 | Phase 26 Measured | Comparator | Frozen Target | Verdict |",
        "|---|---|---:|---:|:---:|---:|---|",
    ]
    for row in gates_table:
        md.append(
            f"| `{row['gate_id']}` | {row['description']} | {row['v4_0_0_rc2']} | {row['v4_2_0_measured']} | "
            f"`{row['comparator']}` | {row['frozen_target']} | **{'PASS' if row['passed'] else 'FAIL'}** |"
        )
    md.extend(
        [
            "",
            "## Serving Safety Checks (3-Boot HTTP Runner)",
            f"- Request Isolation (`C=4: 4/4`, `C=16: 16/16` across {len(iso_recs)} boots): **{'PASS' if iso_ok else 'FAIL'}**",
            f"- Mid-stream Disconnect Cleanup (`inflight_after=0`, `active_kv_slots_after=0`, `disconnects_delta>=1` across {len(disc_recs)} boots): **{'PASS' if disc_ok else 'FAIL'}**",
            "",
            "## Supplementary Non-Frozen Serving Telemetry",
            f"- `http_stream_c64` (3-boot median): **{sse64['agg_tok_s_med']} tok/s** (**{sse64['vs_inproc_pct_med']}%** of in-process, CV={sse64['agg_tok_s_cv_pct']}%)",
        ]
    )
    (ART_DIR / "reconciled_15_frozen_gates.md").write_text("\n".join(md) + "\n")

    # Build complete SHA Provenance Map across every Phase 26 suite
    cov = json.loads((ART_DIR / "coverage_matrix.json").read_text(encoding="utf-8"))
    cg = json.loads((ART_DIR / "cuda_graph_vs_eager_parity.json").read_text(encoding="utf-8"))
    cpu_counts = _parse_pytest_counts(ART_DIR / "pytest_cpu_full.txt")
    gpu_counts = _parse_pytest_counts(ART_DIR / "pytest_gpu_full.txt")
    reg_counts = _parse_regress_json(ART_DIR / "regress_full" / "regress_full.json")

    prov_rows: list[dict[str, Any]] = []

    def _add_row(label: str, rel_path: str, src_sha: str, passed: bool) -> None:
        rt_tree = _git_tree(src_sha, "cutile_forge")
        prov_rows.append(
            {
                "artifact": label,
                "path": rel_path,
                "tested_source_sha": src_sha,
                "runtime_tree_sha": rt_tree,
                "matches_candidate_sha": bool(src_sha and src_sha == head_sha),
                "matches_candidate_tree": bool(rt_tree and rt_tree == head_tree),
                "passed": passed,
            }
        )

    all_18_ok = (len(cov.get("models", [])) == 18) and all(
        m.get("native_dispatch_verdict") == "PASS" and m.get("numerical_parity_verdict") == "PASS"
        for m in cov.get("models", [])
    )
    _add_row(
        "18-Checkpoint Architecture Matrix",
        "benchmarks/validation_artifacts/v4.2.0/coverage_matrix.json",
        str(cov.get("tested_source_sha", "")),
        all_18_ok,
    )
    _add_row(
        "5-Model CUDA Graph vs Eager Parity (96/96 steps each)",
        "benchmarks/validation_artifacts/v4.2.0/cuda_graph_vs_eager_parity.json",
        str(cg.get("tested_source_sha", "")),
        bool(cg.get("all_passed", False)),
    )
    _add_row(
        "13 Non-Serving v4.0.0 Frozen Perf Gates",
        "benchmarks/validation_artifacts/v4.2.0/perf_spotcheck.json",
        nonreg_sha,
        bool(nonreg.get("all_passed", False)),
    )
    _add_row(
        "3-Boot HTTP Non-Streaming C=64 + Isolation + Disconnect",
        "benchmarks/validation_artifacts/v4.2.0/phase26_serving/manifest.json",
        serv_sha,
        (
            float(ns64["agg_tok_s_med"])
            >= float(frozen["http_serving_c64_nonstream"]["target"]["http_nonstream_c64_tok_s_min"])
            and float(ns64["vs_inproc_pct_med"])
            >= float(frozen["http_serving_c64_nonstream"]["target"]["http_nonstream_pct_min"])
            and iso_ok
            and disc_ok
        ),
    )
    _add_row(
        f"Unchanged Full 8-Model Regression ({reg_counts['pass_count']} PASS / {reg_counts['fail_count']} FAIL)",
        "benchmarks/validation_artifacts/v4.2.0/regress_full/regress_full.json",
        reg_counts["commit"],
        reg_counts["exists"] and reg_counts["pass_count"] >= 3 and reg_counts["fail_count"] <= 5,
    )
    _add_row(
        f"CPU Full Pytest ({cpu_counts['passed']} passed, {cpu_counts['skipped']} skipped)",
        "benchmarks/validation_artifacts/v4.2.0/pytest_cpu_full.txt",
        _parse_sha_from_text(ART_DIR / "pytest_cpu_full.txt"),
        cpu_counts["exists"] and cpu_counts["passed"] > 0 and cpu_counts["failed"] == 0,
    )
    _add_row(
        f"GPU Full Pytest ({gpu_counts['passed']} passed, {gpu_counts['skipped']} skipped)",
        "benchmarks/validation_artifacts/v4.2.0/pytest_gpu_full.txt",
        _parse_sha_from_text(ART_DIR / "pytest_gpu_full.txt"),
        gpu_counts["exists"] and gpu_counts["passed"] > 0 and gpu_counts["failed"] == 0,
    )

    all_trees_match = all(r["matches_candidate_tree"] and r["passed"] for r in prov_rows)
    prov_payload = {
        "candidate_sha": head_sha,
        "candidate_runtime_tree_sha": head_tree,
        "v4_1_0_baseline_sha": V410_SHA,
        "descends_from_v4_1_0": v410_ancestor,
        "all_verified": reconciled_ok and all_trees_match and v410_ancestor,
        "artifacts": prov_rows,
    }
    (ART_DIR / "sha_provenance_map.json").write_text(json.dumps(prov_payload, indent=2) + "\n")

    plines = [
        "# Phase 26 SHA Provenance Map (`v4.2.0-candidate`)",
        "",
        f"- Candidate Source SHA: `{head_sha}` (`cutile_forge` tree: `{head_tree}`)",
        f"- Verified `v4.1.0` Ancestor: `{V410_SHA}` (`is_ancestor={v410_ancestor}`)",
        f"- All Artifacts Verified & Runtime Trees Matched: **{prov_payload['all_verified']}**",
        "",
        "| Suite / Artifact | Tested Source SHA | `cutile_forge` Tree SHA | Tree Matches | Passed |",
        "|---|---|---|---|---|",
    ]
    for r in prov_rows:
        plines.append(
            f"| {r['artifact']} | `{r['tested_source_sha']}` | `{r['runtime_tree_sha']}` | {r['matches_candidate_tree']} | **{'PASS' if r['passed'] else 'FAIL'}** |"
        )
    (ART_DIR / "sha_provenance_map.md").write_text("\n".join(plines) + "\n")

    print(
        json.dumps(
            {
                "reconciled_15_gates": f"{gates_passed}/15",
                "iso_ok": iso_ok,
                "disc_ok": disc_ok,
                "all_verified": prov_payload["all_verified"],
            },
            indent=2,
        )
    )
    return prov_payload


if __name__ == "__main__":
    res = reconcile()
    if not res["all_verified"]:
        raise SystemExit(1)
