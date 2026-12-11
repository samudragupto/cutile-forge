"""Phase 30 A2: Mixtral-8x7B 5x256 back-to-back determinism check on phase30-v5.2.0 HEAD."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MIXTRAL_DIR = Path("/var/tmp/arrhat_models/mixtral_8x7b_4bit")
OUT_PATH = ROOT / "phase30" / "A2_determinism.json"


def _sha256_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main() -> None:
    blocked_root = Path("/home/arrhat/cutile-forge").resolve()
    sys.path = [p for p in sys.path if not p or Path(p).resolve() != blocked_root]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import torch
    from transformers import AutoTokenizer

    import cutile_forge
    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.regress import REGRESSION_PROMPTS

    imported_pkg = Path(cutile_forge.__file__).resolve()
    assert imported_pkg.is_relative_to(ROOT.resolve()), f"Unexpected import: {imported_pkg}"

    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    watched = [
        "cutile_forge/__init__.py",
        "cutile_forge/engine/model.py",
        "cutile_forge/engine/kv_cache.py",
        "cutile_forge/kernels/moe_fused.py",
        "cutile_forge/kernels/gemm_dequant.py",
        "cutile_forge/regress.py",
    ]
    file_hashes = {rel: _sha256_file(ROOT / rel) for rel in watched}

    tok = AutoTokenizer.from_pretrained(str(MIXTRAL_DIR), local_files_only=True)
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

    def _run_5x256() -> list[dict[str, Any]]:
        out_prompts: list[dict[str, Any]] = []
        for p_idx, p_text in enumerate(REGRESSION_PROMPTS[:5]):
            p_ids = [1] + tok.encode(p_text, add_special_tokens=False)
            kv.reset()
            gen: list[int] = []
            with torch.no_grad():
                p_t = torch.tensor([p_ids], device="cuda", dtype=torch.long)
                out0 = model.forward(
                    p_t, kv_cache=kv, pos_offset=0, backend="cutile", last_token_only=True
                )
                cur = int(out0[0, -1].argmax().item())
                gen.append(cur)
                pos = len(p_ids)
                for _ in range(255):
                    step_t = torch.tensor([[cur]], device="cuda", dtype=torch.long)
                    st_l = model.forward(
                        step_t, kv_cache=kv, pos_offset=pos, backend="cutile", last_token_only=True
                    )
                    cur = int(st_l[0, -1].argmax().item())
                    gen.append(cur)
                    pos += 1
            torch.cuda.synchronize()
            out_prompts.append(
                {
                    "prompt_idx": p_idx,
                    "prompt_len": len(p_ids),
                    "token_ids": gen,
                }
            )
        return out_prompts

    run1 = _run_5x256()
    run2 = _run_5x256()

    per_prompt: list[dict[str, Any]] = []
    all_identical = True
    for r1, r2 in zip(run1, run2, strict=True):
        t1 = r1["token_ids"]
        t2 = r2["token_ids"]
        mismatches = [i for i, (a, b) in enumerate(zip(t1, t2, strict=True)) if a != b]
        identical = len(mismatches) == 0
        if not identical:
            all_identical = False
        per_prompt.append(
            {
                "prompt_idx": r1["prompt_idx"],
                "prompt_len": r1["prompt_len"],
                "tokens_generated": len(t1),
                "exact_identical": identical,
                "mismatch_steps": mismatches,
                "run1_token_ids": t1,
                "run2_token_ids": t2,
            }
        )

    out = {
        "model": "Mixtral-8x7B-GPTQ",
        "checkpoint": str(MIXTRAL_DIR),
        "commit": head_sha,
        "imported_cutile_forge_path": str(imported_pkg),
        "watched_file_sha256": file_hashes,
        "deterministic_5x256": all_identical,
        "prompts_matched": sum(1 for p in per_prompt if p["exact_identical"]),
        "total_prompts": len(per_prompt),
        "total_tokens_per_run": sum(p["tokens_generated"] for p in per_prompt),
        "per_prompt": per_prompt,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"DETERMINISM: {out['prompts_matched']}/{out['total_prompts']} prompts identical "
        f"(deterministic_5x256={all_identical})"
    )


if __name__ == "__main__":
    main()
