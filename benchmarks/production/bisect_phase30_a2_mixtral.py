"""Phase 30 A2: Isolated Mixtral-8x7B P2 @ step 185 4-way bisect (v3.9.0 6fca871 -> v4.0.0 ed53d3b)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BISECT_WT = Path("/var/tmp/arrhat_models/p30_a2_bisect_wt")
MIXTRAL_DIR = Path("/var/tmp/arrhat_models/mixtral_8x7b_4bit")
CANON_198_PATH = (
    ROOT
    / "benchmarks"
    / "validation_artifacts"
    / "v4.1.0"
    / "phase25a"
    / "canonical_mixtral_p2_prefix_198.json"
)
OUT_DIR = ROOT / "phase30" / "a2_eval"
START_COMMIT = "6fca8719a42bf43d02cfffdb16fda00258984713"
END_COMMIT = "ed53d3b7264cca6c4ffc617ec5617c978cd1b75d"

WATCHED_FILES = [
    "cutile_forge/__init__.py",
    "cutile_forge/engine/model.py",
    "cutile_forge/engine/kv_cache.py",
    "cutile_forge/engine/weight_loader.py",
    "cutile_forge/kernels/moe_fused.py",
    "cutile_forge/kernels/gemm_dequant.py",
    "cutile_forge/kernels/attention_gqa.py",
]


def _sha256_file(p: Path) -> str | None:
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _run_worker(worktree_path: Path, commit_sha: str, out_json: Path) -> None:
    """Run canonical 198-token 4-way Mixtral P2 replay inside strictly isolated `worktree_path`."""
    wt_res = worktree_path.resolve()
    blocked_roots = {Path("/home/arrhat/cutile-forge").resolve(), ROOT.resolve()}
    sys.path = [p for p in sys.path if not p or Path(p).resolve() not in blocked_roots]
    sys.path.insert(0, str(wt_res))

    import torch

    import cutile_forge

    imported_pkg = Path(cutile_forge.__file__).resolve()
    if not imported_pkg.is_relative_to(wt_res):
        raise RuntimeError(
            f"Import isolation violation: imported {imported_pkg}, expected under {wt_res}"
        )

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights

    file_hashes = {rel: _sha256_file(wt_res / rel) for rel in WATCHED_FILES}
    canon_data = json.loads(CANON_198_PATH.read_text(encoding="utf-8"))
    canon_198 = [int(x) for x in canon_data["token_ids"]]
    prompt_len = int(canon_data["prompt_len_with_bos"])
    n_steps = len(canon_198) - prompt_len + 1  # 198 - 13 + 1 = 186 -> idx 185 is abs_pos=197
    assert prompt_len == 13 and n_steps == 186

    weights = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=True, max_gpu_layers=32)
    model = Mistral7B(weights=weights, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    kv = PagedKVCache(
        num_layers=32,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        page_size=16,
        gpu_budget_bytes=2 * 1024 * 1024 * 1024,
        device="cuda",
    )

    def _competing_info(logits_1d: torch.Tensor) -> dict[str, Any]:
        vals, idxs = torch.topk(logits_1d.float(), k=2)
        v1, v2 = float(vals[0].item()), float(vals[1].item())
        return {
            "argmax": int(logits_1d.argmax().item()),
            "top1_topk": int(idxs[0].item()),
            "top2_topk": int(idxs[1].item()),
            "top1_logit": round(v1, 5),
            "top2_logit": round(v2, 5),
            "margin": round(v1 - v2, 6),
            "logit_28723": round(float(logits_1d[28723].float().item()), 5),
            "logit_28725": round(float(logits_1d[28725].float().item()), 5),
        }

    def _replay_cached(backend: str) -> list[torch.Tensor]:
        kv.reset()
        logits_out: list[torch.Tensor] = []
        with torch.no_grad():
            p0 = torch.tensor([canon_198[:prompt_len]], device="cuda", dtype=torch.long)
            o = model.forward(p0, kv_cache=kv, pos_offset=0, backend=backend, last_token_only=True)
            logits_out.append(o[0, -1].detach().cpu())
            for st_i in range(1, n_steps):
                tok_in = torch.tensor(
                    [[canon_198[prompt_len + st_i - 1]]], device="cuda", dtype=torch.long
                )
                o = model.forward(
                    tok_in,
                    kv_cache=kv,
                    pos_offset=prompt_len + st_i - 1,
                    backend=backend,
                    last_token_only=True,
                )
                logits_out.append(o[0, -1].detach().cpu())
        return logits_out

    cu_kv_l = _replay_cached("cutile")
    pt_kv_l = _replay_cached("pytorch")
    prefix_t = torch.tensor([canon_198], device="cuda", dtype=torch.long)
    with torch.no_grad():
        cu_nk_full = model.forward(prefix_t, kv_cache=None, pos_offset=0, backend="cutile")[0].cpu()
        pt_nk_full = model.forward(prefix_t, kv_cache=None, pos_offset=0, backend="pytorch")[
            0
        ].cpu()
    cu_nokv_l = [cu_nk_full[prompt_len - 1 + s] for s in range(n_steps)]
    pt_nokv_l = [pt_nk_full[prompt_len - 1 + s] for s in range(n_steps)]

    logits_map = {
        "cu_kv": cu_kv_l,
        "cu_nokv": cu_nokv_l,
        "pt_kv": pt_kv_l,
        "pt_nokv": pt_nokv_l,
    }
    preds = {k: [int(x.argmax().item()) for x in v] for k, v in logits_map.items()}
    pair_details: dict[str, Any] = {}
    substantive_non_tie_mismatches = 0
    for a, b in (
        ("cu_kv", "cu_nokv"),
        ("cu_kv", "pt_kv"),
        ("cu_kv", "pt_nokv"),
        ("cu_nokv", "pt_nokv"),
        ("pt_kv", "pt_nokv"),
    ):
        steps_diff = [i for i, (x, y) in enumerate(zip(preds[a], preds[b], strict=True)) if x != y]
        step_breakdown: list[dict[str, Any]] = []
        for s in steps_diff:
            ia = _competing_info(logits_map[a][s])
            ib = _competing_info(logits_map[b][s])
            tok_a, tok_b = ia["argmax"], ib["argmax"]
            gap_a = abs(float(logits_map[a][s][tok_a].item() - logits_map[a][s][tok_b].item()))
            gap_b = abs(float(logits_map[b][s][tok_a].item() - logits_map[b][s][tok_b].item()))
            max_abs_d = float(
                (logits_map[a][s].float() - logits_map[b][s].float()).abs().max().item()
            )
            near_tie = min(ia["margin"], ib["margin"]) <= 0.0625 and max(gap_a, gap_b) <= 0.125
            if not near_tie:
                substantive_non_tie_mismatches += 1
            step_breakdown.append(
                {
                    "step": s,
                    "abs_pos": prompt_len + s - 1,
                    f"{a}_argmax": tok_a,
                    f"{b}_argmax": tok_b,
                    f"{a}_margin": ia["margin"],
                    f"{b}_margin": ib["margin"],
                    "competing_gap_a": round(gap_a, 6),
                    "competing_gap_b": round(gap_b, 6),
                    "max_abs_logit_diff": round(max_abs_d, 6),
                    "diagnostic_near_tie": near_tie,
                }
            )
        pair_details[f"{a}_vs_{b}"] = {
            "mismatch_steps": steps_diff,
            "details": step_breakdown,
        }

    s185 = {k: _competing_info(v[185]) for k, v in logits_map.items()}
    s185_toks = {k: info["argmax"] for k, info in s185.items()}
    agree_28725 = len(set(s185_toks.values())) == 1 and s185_toks["pt_nokv"] == 28725
    cu_kv_selects_28725 = s185_toks["cu_kv"] == 28725

    res = {
        "commit": commit_sha,
        "imported_cutile_forge_path": str(imported_pkg),
        "worktree_path": str(wt_res),
        "version": str(getattr(cutile_forge, "__version__", "unknown")),
        "watched_file_sha256": file_hashes,
        "step_185": s185,
        "step_185_4way_agree_on_28725": agree_28725,
        "cu_kv_selects_28725": cu_kv_selects_28725,
        "reproduces_step185_divergence": not cu_kv_selects_28725,
        "substantive_non_tie_mismatches": substantive_non_tie_mismatches,
        "pair_details": pair_details,
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def _eval_commit(commit_sha: str, idx: int) -> dict[str, Any]:
    subprocess.run(
        ["git", "-C", str(BISECT_WT), "checkout", "--force", "--detach", commit_sha],
        check=True,
        capture_output=True,
        text=True,
    )
    subject = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-1", "--format=%s", commit_sha],
        text=True,
    ).strip()
    out_file = OUT_DIR / f"worker_{idx:02d}_{commit_sha[:8]}.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(BISECT_WT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HOME"] = env.get("HF_HOME", "/var/tmp/arrhat_models/hf_cache")
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            str(BISECT_WT),
            commit_sha,
            str(out_file),
        ],
        cwd=str(BISECT_WT),
        env=env,
        check=True,
    )
    data = dict(json.loads(out_file.read_text(encoding="utf-8")))
    data["commit_index"] = idx
    data["subject"] = subject
    return data


def _run_driver() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if BISECT_WT.exists():
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(BISECT_WT)],
            capture_output=True,
        )
        shutil.rmtree(BISECT_WT, ignore_errors=True)
    subprocess.run(
        ["git", "-C", str(ROOT), "worktree", "add", "--detach", str(BISECT_WT), START_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )

    try:
        rev_tail = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-list", "--reverse", f"{START_COMMIT}..{END_COMMIT}"],
            text=True,
        ).splitlines()
        commits = [START_COMMIT] + [c.strip() for c in rev_tail if c.strip()]

        evaluated: dict[int, dict[str, Any]] = {}

        def _get(i: int) -> dict[str, Any]:
            if i not in evaluated:
                evaluated[i] = _eval_commit(commits[i], i)
                r = evaluated[i]
                print(
                    f"[bisect idx={i:2d}/{len(commits)-1}] {r['commit'][:8]} ({r['subject']}) -> "
                    f"cu_kv={r['step_185']['cu_kv']['argmax']} "
                    f"(margin={r['step_185']['cu_kv']['margin']}, 28725={r['step_185']['cu_kv']['logit_28725']}, "
                    f"28723={r['step_185']['cu_kv']['logit_28723']}), "
                    f"agree28725={r['step_185_4way_agree_on_28725']}, "
                    f"reproduces={r['reproduces_step185_divergence']}",
                    flush=True,
                )
            return evaluated[i]

        lo = 0
        hi = len(commits) - 1
        r_lo = _get(lo)
        r_hi = _get(hi)
        if not r_lo["reproduces_step185_divergence"]:
            raise RuntimeError(f"Start commit {START_COMMIT} did not reproduce divergence!")
        if r_hi["reproduces_step185_divergence"]:
            raise RuntimeError(f"End commit {END_COMMIT} still reproduces divergence!")

        while hi - lo > 1:
            mid = (lo + hi) // 2
            r_mid = _get(mid)
            if r_mid["reproduces_step185_divergence"]:
                lo = mid
            else:
                hi = mid

        ordered = [evaluated[k] for k in sorted(evaluated)]
        summary = {
            "bisect_range": f"{START_COMMIT}..{END_COMMIT}",
            "total_commits_in_range": len(commits),
            "evaluated_count": len(ordered),
            "last_reproducing_commit": evaluated[lo]["commit"],
            "last_reproducing_subject": evaluated[lo]["subject"],
            "first_fixed_commit": evaluated[hi]["commit"],
            "first_fixed_subject": evaluated[hi]["subject"],
            "evaluated_commits": ordered,
        }
        (OUT_DIR / "bisect_raw.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"BISECT COMPLETE: last_repro={evaluated[lo]['commit'][:8]} -> first_fixed={evaluated[hi]['commit'][:8]}",
            flush=True,
        )
    finally:
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(BISECT_WT)],
            capture_output=True,
        )
        shutil.rmtree(BISECT_WT, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("WORKTREE", "COMMIT", "OUT_JSON"))
    args = parser.parse_args()
    if args.worker:
        _run_worker(Path(args.worker[0]), args.worker[1], Path(args.worker[2]))
    else:
        _run_driver()


if __name__ == "__main__":
    main()
