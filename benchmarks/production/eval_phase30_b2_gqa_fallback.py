"""Phase 30 B2: Live launch-trace proof of CUTILE_FORCE_UNGROUPED_GQA=1 and G=32 validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "phase30" / "b2_eval" / "b2_gqa_fallback.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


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


def _trace_qwen_decode(
    graph: Any, weights: Any, ids_batch: torch.Tensor, *, force_flag: str, steps: int = 16
) -> dict[str, Any]:
    import cuda.tile as ct

    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime

    if force_flag == "1":
        os.environ["CUTILE_FORCE_UNGROUPED_GQA"] = "1"
    else:
        os.environ.pop("CUTILE_FORCE_UNGROUPED_GQA", None)

    rt = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=1024,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=True,
        max_batch_size=4,
        enable_prefix_cache=False,
    )

    orig_launch = ct.launch
    launch_counts: Counter[str] = Counter()
    launch_grids: dict[str, set[tuple[int, ...]]] = {}

    def _wrapped(stream: Any, grid: Any, kernel: Any, args: Any) -> Any:
        fn = getattr(kernel, "_pyfunc", kernel)
        kname = getattr(fn, "__name__", str(kernel))
        launch_counts[kname] += 1
        launch_grids.setdefault(kname, set()).add(tuple(int(x) for x in grid))
        return orig_launch(stream, grid, kernel, args)

    ct.launch = _wrapped
    generated: list[list[int]] = [[] for _ in range(int(ids_batch.shape[0]))]
    try:
        rt.reset()
        tok = rt.prefill(ids_batch, use_prefix_cache=False)
        for b in range(int(ids_batch.shape[0])):
            generated[b].append(int(tok[b, 0].item()))
        for _ in range(steps - 1):
            tok = rt.decode_step(tok, use_graph=True)
            for b in range(int(ids_batch.shape[0])):
                generated[b].append(int(tok[b, 0].item()))
        torch.cuda.synchronize()
    finally:
        ct.launch = orig_launch
        os.environ.pop("CUTILE_FORCE_UNGROUPED_GQA", None)
        del rt
        torch.cuda.empty_cache()

    attn_kernels = {
        k: {"count": int(v), "grids": [list(g) for g in sorted(launch_grids[k])]}
        for k, v in sorted(launch_counts.items())
        if "attention" in k
    }
    return {
        "cutile_force_ungrouped_gqa": force_flag,
        "batch_size": int(ids_batch.shape[0]),
        "decode_steps": steps,
        "attention_kernels": attn_kernels,
        "all_kernel_counts": {k: int(v) for k, v in sorted(launch_counts.items())},
        "generated_tokens": generated,
    }


def _check_g32_synthetic() -> list[dict[str, Any]]:
    import cuda.tile as ct

    from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
    from tests.test_phase29d_gqa_parity import _head_expanded_ref_fp64

    os.environ.pop("CUTILE_FORCE_UNGROUPED_GQA", None)
    orig_launch = ct.launch
    records: list[dict[str, Any]] = []

    for dtype_mode in ("fp16", "bf16", "fp8_e4m3fn"):
        q_dtype = torch.bfloat16 if dtype_mode == "bf16" else torch.float16
        for d_head in (64, 128):
            for paged in (False, True):
                torch.manual_seed(3029 + d_head + int(paged) * 7 + len(dtype_mode))
                bsz, h_q, h_kv = 2, 64, 2
                q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=q_dtype) * 0.4
                out = torch.empty_like(q)
                block_size = 16
                if paged:
                    max_blocks = 16
                    total_slots = 48 * block_size
                    k_fp = (
                        torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=q_dtype)
                        * 0.4
                    )
                    v_fp = (
                        torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=q_dtype)
                        * 0.4
                    )
                    perm = torch.randperm(48, device="cuda", dtype=torch.int32)
                    bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
                    max_kv_len = max_blocks * block_size
                    sw = 64
                else:
                    max_kv_len = 256
                    k_fp = (
                        torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=q_dtype)
                        * 0.4
                    )
                    v_fp = (
                        torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=q_dtype)
                        * 0.4
                    )
                    bt = None
                    sw = 0

                if dtype_mode == "fp8_e4m3fn":
                    slots_dim = k_fp.shape[2]
                    rows_dim = k_fp.shape[0]
                    k_abs = k_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
                    v_abs = v_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
                    k_sc = k_abs / 224.0
                    v_sc = v_abs / 224.0
                    k_pool = (k_fp.float() / k_sc.view(rows_dim, 1, slots_dim, 1)).to(
                        torch.float8_e4m3fn
                    )
                    v_pool = (v_fp.float() / v_sc.view(rows_dim, 1, slots_dim, 1)).to(
                        torch.float8_e4m3fn
                    )
                else:
                    k_pool, v_pool = k_fp, v_fp
                    k_sc = v_sc = None
                pos_ptr = torch.tensor([115, 211], device="cuda", dtype=torch.int32)

                launched: list[tuple[str, list[int]]] = []

                def _wrapped(
                    stream: Any,
                    grid: Any,
                    kernel: Any,
                    args: Any,
                    out_log: list[tuple[str, list[int]]] = launched,
                ) -> Any:
                    fn = getattr(kernel, "_pyfunc", kernel)
                    out_log.append((getattr(fn, "__name__", str(kernel)), [int(x) for x in grid]))
                    return orig_launch(stream, grid, kernel, args)

                ct.launch = _wrapped
                try:
                    fused_attention_gqa_decode_pos(
                        q,
                        k_pool,
                        v_pool,
                        pos_ptr,
                        max_kv_len=max_kv_len,
                        out=out,
                        dynamic_loop=True,
                        sliding_window=sw,
                        block_table=bt,
                        block_size=block_size,
                        k_scales=k_sc,
                        v_scales=v_sc,
                        shared_pool=paged,
                    )
                    torch.cuda.synchronize()
                finally:
                    ct.launch = orig_launch

                ref = _head_expanded_ref_fp64(
                    q,
                    k_pool,
                    v_pool,
                    pos_ptr,
                    sliding_window=sw,
                    block_table=bt,
                    block_size=block_size,
                    k_scales=k_sc,
                    v_scales=v_sc,
                    shared_pool=paged,
                )
                got_f64 = out.to(torch.float64).reshape(-1)
                ref_flat = ref.reshape(-1)
                cos = float(F.cosine_similarity(got_f64.unsqueeze(0), ref_flat.unsqueeze(0)).item())
                diff = float((got_f64 - ref_flat).abs().max().item())
                min_cos = 0.9995 if dtype_mode == "fp8_e4m3fn" else 0.99999
                max_diff = (
                    0.15
                    if dtype_mode == "fp8_e4m3fn"
                    else (0.04 if dtype_mode == "bf16" else 0.015)
                )
                assert launched == [
                    ("attention_gqa_decode_pos_kernel", [1, bsz * h_q, 1])
                ], launched
                assert cos >= min_cos and diff <= max_diff
                records.append(
                    {
                        "dtype_mode": dtype_mode,
                        "h_q": h_q,
                        "h_kv": h_kv,
                        "gqa_ratio": h_q // h_kv,
                        "d_head": d_head,
                        "paged": paged,
                        "sliding_window": sw,
                        "kernel_launched": launched[0][0],
                        "grid": launched[0][1],
                        "cosine": round(cos, 8),
                        "max_abs_diff": round(diff, 6),
                        "pass": True,
                    }
                )
    return records


def main() -> None:
    imported_pkg = _isolate_and_verify()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    mdl_cls: Any = AutoModelForCausalLM
    hf_m = mdl_cls.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.float16).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()

    prompts = [
        "Explain how paged key-value caching avoids fragmentation in LLM serving:",
        "Write a short mathematical proof that the sum of two even integers is even:",
        "List three differences between prefill and decode phases of transformer inference:",
        "Summarize why deterministic kernel selection matters for regression testing:",
    ]
    enc = [tok.encode(p, add_special_tokens=True)[:24] for p in prompts]
    min_len = min(len(x) for x in enc)
    ids_batch = torch.tensor([x[:min_len] for x in enc], dtype=torch.long, device="cuda")

    trace_default = _trace_qwen_decode(graph, weights, ids_batch, force_flag="0", steps=16)
    trace_forced = _trace_qwen_decode(graph, weights, ids_batch, force_flag="1", steps=16)

    assert "attention_gqa_grouped_decode_pos_kernel" in trace_default["attention_kernels"]
    assert "attention_gqa_decode_pos_kernel" not in trace_default["attention_kernels"]
    assert "attention_gqa_decode_pos_kernel" in trace_forced["attention_kernels"]
    assert "attention_gqa_grouped_decode_pos_kernel" not in trace_forced["attention_kernels"]

    mismatches = sum(
        1
        for a_seq, b_seq in zip(
            trace_default["generated_tokens"], trace_forced["generated_tokens"], strict=True
        )
        for a, b in zip(a_seq, b_seq, strict=True)
        if a != b
    )
    total_toks = sum(len(s) for s in trace_default["generated_tokens"])
    assert mismatches == 0, f"Token mismatches under fallback flag: {mismatches}/{total_toks}"

    g32_records = _check_g32_synthetic()
    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    report = {
        "schema_version": "phase30_b2_gqa_fallback_v1",
        "code_commit_sha": head_sha,
        "imported_cutile_forge_path": imported_pkg,
        "model": MODEL_ID,
        "dispatch_semantics": {
            "evaluation_timing": "Evaluated in Python at dispatch / CUDA Graph capture time; toggling CUTILE_FORCE_UNGROUPED_GQA requires a fresh runtime or graph recapture to take effect.",
            "launch_count_explanation": "48 decode kernel launches = 24 Qwen layers x 2 (1 initial eager/capture warmup in _capture_full_step_graph + 1 capture pass across 15 decode steps before graph replay).",
        },
        "live_qwen_trace_default": trace_default,
        "live_qwen_trace_forced": trace_forced,
        "live_qwen_token_mismatches": mismatches,
        "live_qwen_total_tokens": total_toks,
        "synthetic_g32_validation": g32_records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "default_attn": trace_default["attention_kernels"],
                "forced_attn": trace_forced["attention_kernels"],
                "live_qwen_token_mismatches": f"{mismatches}/{total_toks}",
                "g32_cases": len(g32_records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
