"""Capture live cuda.tile.launch traces & import provenance for Phase 29D (before vs after 76df656)."""

from __future__ import annotations

import contextlib
import gc
import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cuda.tile as ct
import torch

import cutile_forge
from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from cutile_forge.server import ModelLifecycleManager, ModelManifest

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "phase29" / "29d_eval"


def _kernel_name(kernel: Any) -> str:
    pyf = getattr(kernel, "_pyfunc", None)
    if pyf is not None and hasattr(pyf, "__name__"):
        return str(pyf.__name__)
    return str(getattr(kernel, "__name__", kernel))


@contextlib.contextmanager
def _capture_ct_launches() -> Iterator[Counter[tuple[str, tuple[int, ...]]]]:
    counts: Counter[tuple[str, tuple[int, ...]]] = Counter()
    orig_launch = ct.launch

    def _wrapped(stream: Any, grid: Any, kernel: Any, args: Any) -> Any:
        k_name = _kernel_name(kernel)
        g_tuple = tuple(int(x) for x in grid)
        counts[(k_name, g_tuple)] += 1
        return orig_launch(stream, grid, kernel, args)

    ct.launch = _wrapped  # type: ignore[assignment]
    try:
        yield counts
    finally:
        ct.launch = orig_launch  # type: ignore[assignment]


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _trace_runtime_checkpoint(
    *,
    model_id: str,
    model_path: str,
    runtime_kind: str,
    batch_size: int,
    s_kv: int = 2048,
) -> dict[str, Any]:
    with _capture_ct_launches() as load_counts:
        mgr = ModelLifecycleManager(vram_budget_mb=28000.0)
        manifest = ModelManifest(
            model_id=model_id,
            model_path=model_path,
            runtime_kind=runtime_kind,
            max_batch_size=batch_size,
            max_seq_len=s_kv,
            kv_dtype="fp16",
            use_cuda_graph=True,
            enable_prefix_cache=False,
            enable_chunked_prefill=False,
            extra={"num_kv_blocks": batch_size * 130},
        )
        entry = mgr.load_model(manifest)
    rt = entry.scheduler.runtime
    pool = entry.scheduler.block_pool
    assert pool is not None

    cfg = getattr(rt, "config", None)
    num_layers = int(getattr(rt, "num_layers", getattr(cfg, "num_hidden_layers", 0)))
    h_q = int(getattr(rt, "num_attention_heads", getattr(cfg, "num_attention_heads", 0)))
    h_kv = int(getattr(rt, "num_key_value_heads", getattr(cfg, "num_key_value_heads", 0)))
    head_dim = int(getattr(rt, "head_dim", getattr(cfg, "head_dim", 0)))
    sliding_window = int(getattr(rt, "sliding_window", getattr(cfg, "sliding_window", 0) or 0))
    block_size = int(getattr(rt, "block_size", 16))

    try:
        bt_rows = []
        for s in range(batch_size):
            bids = pool.alloc_blocks(f"trace_slot_{s}", 130, zero_init=False)
            rt.set_slot_block_table(s, bids)
            bt_rows.append(torch.tensor(bids, dtype=torch.int32, device=rt.device))
        bt = torch.stack(bt_rows, dim=0)
        q_dummy = torch.randn((batch_size, h_q, 1, head_dim), dtype=torch.float16, device=rt.device)
        o_dummy = torch.empty_like(q_dummy)
        pos_buf = torch.full((batch_size,), s_kv - 1, dtype=torch.int32, device=rt.device)

        with _capture_ct_launches() as iso_counts:
            for l_idx in range(num_layers):
                fused_attention_gqa_decode_pos(
                    q_dummy,
                    pool.k_pools[l_idx],
                    pool.v_pools[l_idx],
                    pos_buf,
                    max_kv_len=s_kv,
                    out=o_dummy,
                    dynamic_loop=True,
                    sliding_window=sliding_window,
                    block_table=bt,
                    block_size=block_size,
                    shared_pool=True,
                )
        torch.cuda.synchronize()
        for s in range(batch_size):
            pool.free_request_blocks(f"trace_slot_{s}", record_stream_event=False)
    finally:
        mgr.close_all()
        del entry, rt, mgr
        _clear_cuda()

    graph_attn = [
        {"kernel": k, "grid": list(g), "launches": int(c)}
        for (k, g), c in sorted(load_counts.items())
        if "attention_gqa" in k and ("decode" in k or "grouped" in k)
    ]
    iso_attn = [
        {"kernel": k, "grid": list(g), "launches": int(c)}
        for (k, g), c in sorted(iso_counts.items())
        if "attention_gqa" in k
    ]
    return {
        "model_id": model_id,
        "runtime_kind": runtime_kind,
        "batch_size": batch_size,
        "s_kv": s_kv,
        "h_q": h_q,
        "h_kv": h_kv,
        "gqa_ratio": h_q // h_kv,
        "graph_capture_decode_attention_launches": graph_attn,
        "isolated_decode_pos_launches": iso_attn,
    }


def _trace_mistral_regression_native() -> dict[str, Any]:
    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.runtime import NativeModelRuntime

    ckpt_dir = Path("/home/arrhat/models/mistral_7b_4bit")
    weights = load_gptq_weights(ckpt_dir, device="cuda", pin_ddr5=False)
    model = Mistral7B(
        weights=weights, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False), device="cuda"
    )
    with _capture_ct_launches() as init_counts:
        rt = NativeModelRuntime(model, max_seq_len=2048, kv_dtype="fp16", use_cuda_graph=True)
    with _capture_ct_launches() as gen_counts:
        _gen, _ = rt.generate([1, 415, 29892], max_new_tokens=4, sync_interval=2)
    torch.cuda.synchronize()
    del rt, model, weights
    _clear_cuda()
    return {
        "model": "Mistral-7B (regress._eval_mistral_native path)",
        "batch_size": 1,
        "h_q": 32,
        "h_kv": 8,
        "gqa_ratio": 4,
        "cuda_graph_capture_attention_launches": [
            {"kernel": k, "grid": list(g), "launches": int(c)}
            for (k, g), c in sorted(init_counts.items())
            if "attention" in k
        ],
        "generate_non_graphed_attention_launches": [
            {"kernel": k, "grid": list(g), "launches": int(c)}
            for (k, g), c in sorted(gen_counts.items())
            if "attention" in k
        ],
    }


def _trace_pre_76df656_worktree(tmp_wt: Path, commit: str) -> dict[str, Any]:
    if tmp_wt.exists():
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(tmp_wt)],
            check=False,
        )
        shutil.rmtree(tmp_wt, ignore_errors=True)
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(tmp_wt), commit],
        check=True,
    )
    script = """
import contextlib, json
from collections import Counter
import cuda.tile as ct, torch
import cutile_forge
from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos

@contextlib.contextmanager
def cap():
    c = Counter()
    orig = ct.launch
    def w(s, g, k, a):
        pyf = getattr(k, "_pyfunc", None)
        k_name = pyf.__name__ if pyf is not None and hasattr(pyf, "__name__") else getattr(k, "__name__", str(k))
        c[(k_name, tuple(int(x) for x in g))] += 1
        return orig(s, g, k, a)
    ct.launch = w
    try:
        yield c
    finally:
        ct.launch = orig

cases = [
    ("Qwen/Qwen2.5-0.5B", 32, 14, 2, 64),
    ("unsloth/Llama-3.2-1B-Instruct", 32, 32, 8, 64),
    ("unsloth/gemma-2b-it", 16, 8, 1, 256),
    ("Mistral-7B-4bit", 16, 32, 8, 128),
    ("Mistral-7B (regress B=1)", 1, 32, 8, 128),
]
rows = []
for name, bsz, hq, hkv, hd in cases:
    q = torch.randn((bsz, hq, 1, hd), dtype=torch.float16, device="cuda")
    kp = torch.randn((1, hkv, 130*16*bsz, hd), dtype=torch.float16, device="cuda")
    vp = torch.empty_like(kp)
    bt = torch.arange(bsz*130, dtype=torch.int32, device="cuda").view(bsz, 130)
    pos = torch.full((bsz,), 2047, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    with cap() as c:
        fused_attention_gqa_decode_pos(q, kp, vp, pos, max_kv_len=2048, out=out, block_table=bt, block_size=16, shared_pool=True)
    torch.cuda.synchronize()
    rows.append({"case": name, "launches": [{"kernel": k, "grid": list(g), "launches": n} for (k, g), n in sorted(c.items())]})
print(json.dumps({"cutile_forge_file": str(cutile_forge.__file__), "cases": rows}))
"""
    try:
        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(tmp_wt),
            "HF_HOME": "/var/tmp/arrhat_models/hf_cache",
        }
        out = subprocess.check_output(
            [sys.executable, "-c", script],
            cwd=str(tmp_wt),
            env=env,
            text=True,
        )
        return json.loads(out.strip().splitlines()[-1])
    finally:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(tmp_wt)],
            check=False,
        )
        shutil.rmtree(tmp_wt, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    reg_before = json.loads(
        (REPO_ROOT / "phase29" / "29b_eval" / "regress_check" / "regress_full.json").read_text(
            encoding="utf-8"
        )
    )
    reg_after = json.loads(
        (OUT_DIR / "regress_check" / "regress_full.json").read_text(encoding="utf-8")
    )
    base_bench = json.loads((OUT_DIR / "29d_gqa_audit_baseline.json").read_text(encoding="utf-8"))
    treat_bench = json.loads((OUT_DIR / "29d_gqa_treatment_7runs.json").read_text(encoding="utf-8"))

    after_traces = [
        _trace_runtime_checkpoint(
            model_id="Qwen/Qwen2.5-0.5B",
            model_path="Qwen/Qwen2.5-0.5B",
            runtime_kind="native_fp16",
            batch_size=32,
        ),
        _trace_runtime_checkpoint(
            model_id="unsloth/Llama-3.2-1B-Instruct",
            model_path="unsloth/Llama-3.2-1B-Instruct",
            runtime_kind="native_fp16",
            batch_size=32,
        ),
        _trace_runtime_checkpoint(
            model_id="unsloth/gemma-2b-it",
            model_path="unsloth/gemma-2b-it",
            runtime_kind="native_fp16",
            batch_size=16,
        ),
        _trace_runtime_checkpoint(
            model_id="Mistral-7B-4bit",
            model_path="/home/arrhat/models/mistral_7b_4bit",
            runtime_kind="native_gptq",
            batch_size=16,
        ),
    ]
    mistral_regress_trace = _trace_mistral_regression_native()
    before_trace = _trace_pre_76df656_worktree(
        Path("/tmp/cutile_p29_cf6f144"), base_bench["head_commit_sha"]
    )

    regress_path_matrix = [
        {
            "model": "Mistral-7B",
            "status": "PASS",
            "execution_path": "NativeModelRuntime -> fused_attention_gqa_decode_pos -> attention_gqa_grouped_decode_pos_kernel (grid=(1, 8, 1) at B=1)",
            "reaches_grouped_decode_kernel": True,
            "role": "Exercises grouped decode kernel in CUDA-graphed full 5x256 generation",
        },
        {
            "model": "Qwen2.5-0.5B",
            "status": "FAIL",
            "execution_path": "UnifiedModelExecutor -> model_graph.fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "Mixtral-8x7B",
            "status": "FAIL",
            "execution_path": "Mistral7B.forward(backend='cutile') -> fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "Llama-2-70B",
            "status": "FAIL",
            "execution_path": "Mistral7B.forward(backend='cutile') -> fused_attention_gqa -> attention_gqa_kernel / flash_decoding_split_kv_kernel",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "SigLIP ViT-B/16",
            "status": "FAIL",
            "execution_path": "UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA encoder)",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "Whisper-Tiny",
            "status": "FAIL",
            "execution_path": "UnifiedModelExecutor -> audio_seq2seq.fused_attention_gqa -> attention_gqa_kernel (MHA encoder)",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "LLaVA-1.5",
            "status": "PASS",
            "execution_path": "UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA)",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
        {
            "model": "DiT-XL/2",
            "status": "PASS",
            "execution_path": "UnifiedModelExecutor -> fused_attention_gqa -> attention_gqa_kernel (MHA)",
            "reaches_grouped_decode_kernel": False,
            "role": "Non-regression check only (unchanged path)",
        },
    ]

    imported_cf = str(Path(cutile_forge.__file__).resolve())
    assert imported_cf.startswith(str(REPO_ROOT.resolve())), f"Wrong cutile_forge: {imported_cf}"
    payload = {
        "provenance": {
            "repo_root": str(REPO_ROOT),
            "trace_script_head_sha": head_sha,
            "imported_cutile_forge_file": imported_cf,
            "regress_before_artifact": "phase29/29b_eval/regress_check/regress_full.json",
            "regress_before_commit_sha": reg_before["commit"],
            "regress_after_artifact": "phase29/29d_eval/regress_check/regress_full.json",
            "regress_after_commit_sha": reg_after["commit"],
            "benchmark_before_artifact": "phase29/29d_eval/29d_gqa_audit_baseline.json",
            "benchmark_before_commit_sha": base_bench["head_commit_sha"],
            "benchmark_after_artifact": "phase29/29d_eval/29d_gqa_treatment_7runs.json",
            "benchmark_after_commit_sha": treat_bench["head_commit_sha"],
        },
        "pre_76df656_live_trace": before_trace,
        "post_76df656_real_checkpoint_traces": after_traces,
        "post_76df656_mistral_regression_trace": mistral_regress_trace,
        "regression_model_dispatch_classification": regress_path_matrix,
    }
    out_path = OUT_DIR / "29d_launch_traces.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote:", out_path)
    print("Imported cutile_forge:", payload["provenance"]["imported_cutile_forge_file"])
    print("Pre-76df656 import:", before_trace["cutile_forge_file"])
    for c in before_trace["cases"]:
        print("  BEFORE", c["case"], c["launches"])
    for r in after_traces:
        print(
            "  AFTER ",
            r["model_id"],
            f"B={r['batch_size']}",
            "iso=",
            r["isolated_decode_pos_launches"],
            "graph=",
            r["graph_capture_decode_attention_launches"],
        )
    print(
        "  REGRESS Mistral-7B:",
        "graph=",
        mistral_regress_trace["cuda_graph_capture_attention_launches"],
    )


if __name__ == "__main__":
    main()
