"""Phase 30 B3 (29E Scope): Exact-only causal & sliding-window block-skipping benchmark (4K/16K/32K)."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cuda.tile as ct
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "phase30" / "b3_eval" / "b3_exact_sparsity.json"
T_0975_DF6 = 2.44691185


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


def _stats_n(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = float(statistics.mean(vals))
    sd = float(statistics.stdev(vals)) if n >= 2 else 0.0
    t_val = T_0975_DF6 if n == 7 else 2.77644511
    half = t_val * sd / math.sqrt(n) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(m, 4),
        "median": round(float(statistics.median(vals)), 4),
        "sd": round(sd, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "ci95_low": round(m - half, 4),
        "ci95_high": round(m + half, 4),
    }


def _time_cuda_op(fn: Callable[[], None], *, warmup: int = 2, n_runs: int = 7) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(n_runs):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        fn()
        e_ev.record()
        torch.cuda.synchronize()
        times.append(float(s_ev.elapsed_time(e_ev)))
    return times


def _paired_speedup(dense_ms: list[float], sparse_ms: list[float]) -> dict[str, Any]:
    ratios = [d / s for d, s in zip(dense_ms, sparse_ms, strict=True)]
    pct_red = [(d - s) / d * 100.0 for d, s in zip(dense_ms, sparse_ms, strict=True)]
    r_stat = _stats_n(ratios)
    p_stat = _stats_n(pct_red)
    sig_gain = r_stat["ci95_low"] > 1.0
    sig_reg = r_stat["ci95_high"] < 1.0
    disp = (
        "SIGNIFICANT_GAIN"
        if sig_gain
        else ("SIGNIFICANT_REGRESSION" if sig_reg else "NO_SIGNIFICANT_GAIN")
    )
    return {
        "dense_ms": _stats_n(dense_ms),
        "sparse_ms": _stats_n(sparse_ms),
        "speedup_ratio": r_stat,
        "latency_reduction_pct": p_stat,
        "statistically_significant_gain": sig_gain,
        "statistically_significant_regression": sig_reg,
        "disposition": disp,
    }


def _bench_prefill_seq(
    s_len: int, *, h_q: int, h_kv: int, d_head: int, sw_mistral: int
) -> list[dict[str, Any]]:
    from cutile_forge.kernels.attention_gqa import attention_gqa_kernel
    from tests.test_phase30b3_exact_sparsity import _attention_gqa_unskipped_dense_kernel

    gqa_ratio = h_q // h_kv
    scale = 1.0 / math.sqrt(d_head)
    bq, bk = 64, 64
    torch.manual_seed(3080 + s_len)
    qf = torch.randn((h_q, s_len, d_head), device="cuda", dtype=torch.float16) * 0.2
    kf = torch.randn((h_kv, s_len, d_head), device="cuda", dtype=torch.float16) * 0.2
    vf = torch.randn((h_kv, s_len, d_head), device="cuda", dtype=torch.float16) * 0.2
    o_sparse = torch.empty_like(qf)
    o_dense = torch.empty_like(qf)
    grid = (ct.cdiv(s_len, bq), h_q, 1)

    rows: list[dict[str, Any]] = []
    for mode_name, sw in (("causal_only_sw0", 0), ("causal_plus_sw4096", sw_mistral)):
        args = (
            float(scale),
            int(s_len),
            int(s_len),
            0,
            int(sw),
            gqa_ratio,
            bq,
            bk,
            d_head,
            1,
        )

        def _run_sp(a: tuple[Any, ...] = args) -> None:
            ct.launch(
                torch.cuda.current_stream(), grid, attention_gqa_kernel, (qf, kf, vf, o_sparse, *a)
            )

        def _run_dn(a: tuple[Any, ...] = args) -> None:
            ct.launch(
                torch.cuda.current_stream(),
                grid,
                _attention_gqa_unskipped_dense_kernel,
                (qf, kf, vf, o_dense, *a),
            )

        _run_sp()
        _run_dn()
        torch.cuda.synchronize()
        bitwise_eq = bool(torch.equal(o_sparse, o_dense))
        max_diff = float((o_sparse.float() - o_dense.float()).abs().max().item())
        cos = float(
            F.cosine_similarity(
                o_sparse.float().reshape(1, -1), o_dense.float().reshape(1, -1)
            ).item()
        )
        assert cos >= 0.999999 and max_diff <= 1e-3, f"{mode_name} S={s_len}: diff={max_diff}"

        sp_t = _time_cuda_op(_run_sp, warmup=2, n_runs=7)
        dn_t = _time_cuda_op(_run_dn, warmup=2, n_runs=7)
        cmp = _paired_speedup(dn_t, sp_t)
        rows.append(
            {
                "kernel": "attention_gqa_kernel",
                "mode": mode_name,
                "batch_size": 1,
                "seq_len": s_len,
                "sliding_window": sw,
                "bitwise_identical": bitwise_eq,
                "max_abs_diff": round(max_diff, 6),
                "cosine": round(cos, 8),
                **cmp,
            }
        )
    return rows


def _bench_decode_case(
    bsz: int, s_kv: int, *, h_q: int, h_kv: int, d_head: int, sw_mistral: int
) -> dict[str, Any]:
    from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos

    block_size = 16
    torch.manual_seed(3090 + bsz * 100 + s_kv)
    max_blocks = s_kv // block_size
    num_pool_blocks = max_blocks * bsz
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.2
    k_pool = (
        torch.randn(
            (1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=torch.float16
        )
        * 0.2
    )
    v_pool = (
        torch.randn(
            (1, h_kv, num_pool_blocks * block_size, d_head), device="cuda", dtype=torch.float16
        )
        * 0.2
    )
    bt = torch.arange(num_pool_blocks, device="cuda", dtype=torch.int32).view(bsz, max_blocks)
    pos_ptr = torch.full((bsz,), s_kv - 1, device="cuda", dtype=torch.int32)
    o_sp = torch.empty_like(q)
    o_dn = torch.empty_like(q)

    def _dec_sp() -> None:
        fused_attention_gqa_decode_pos(
            q,
            k_pool,
            v_pool,
            pos_ptr,
            max_kv_len=s_kv,
            out=o_sp,
            dynamic_loop=True,
            sliding_window=sw_mistral,
            block_table=bt,
            block_size=block_size,
            shared_pool=True,
        )

    def _dec_dn() -> None:
        fused_attention_gqa_decode_pos(
            q,
            k_pool,
            v_pool,
            pos_ptr,
            max_kv_len=s_kv,
            out=o_dn,
            dynamic_loop=False,
            sliding_window=sw_mistral,
            block_table=bt,
            block_size=block_size,
            shared_pool=True,
        )

    _dec_sp()
    _dec_dn()
    torch.cuda.synchronize()
    bitwise_eq = bool(torch.equal(o_sp, o_dn))
    max_diff = float((o_sp.float() - o_dn.float()).abs().max().item())
    assert bitwise_eq, f"Decode mismatch B={bsz} S={s_kv}: diff={max_diff}"

    sp_t = _time_cuda_op(_dec_sp, warmup=3, n_runs=7)
    dn_t = _time_cuda_op(_dec_dn, warmup=3, n_runs=7)
    cmp = _paired_speedup(dn_t, sp_t)
    return {
        "kernel": "attention_gqa_grouped_decode_pos_kernel",
        "comparison": "dynamic_loop=True (SW skip) vs dynamic_loop=False (full scan), sw=4096",
        "batch_size": bsz,
        "s_kv": s_kv,
        "sliding_window": sw_mistral,
        "bitwise_identical": bitwise_eq,
        "max_abs_diff": round(max_diff, 6),
        **cmp,
    }


def _bench_split_kv_case(
    s_kv: int, *, h_q: int, h_kv: int, d_head: int, sw_mistral: int
) -> dict[str, Any]:
    from cutile_forge.kernels.attention_gqa import flash_decoding_split_kv

    torch.manual_seed(3099 + s_kv)
    q = torch.randn((1, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.2
    k_c = torch.randn((1, h_kv, s_kv, d_head), device="cuda", dtype=torch.float16) * 0.2
    v_c = torch.randn((1, h_kv, s_kv, d_head), device="cuda", dtype=torch.float16) * 0.2
    o_part = torch.empty((h_q, 16, 16, d_head), device="cuda", dtype=torch.float32)
    lse_part = torch.empty((h_q, 16, 16, 1), device="cuda", dtype=torch.float32)
    out_sw = torch.empty_like(q)
    out_full = torch.empty_like(q)

    def _skv_sw() -> None:
        flash_decoding_split_kv(
            q,
            k_c,
            v_c,
            num_splits=16,
            causal=True,
            o_part_buf=o_part,
            lse_part_buf=lse_part,
            out=out_sw,
            sliding_window=sw_mistral,
        )

    def _skv_full() -> None:
        flash_decoding_split_kv(
            q,
            k_c,
            v_c,
            num_splits=16,
            causal=True,
            o_part_buf=o_part,
            lse_part_buf=lse_part,
            out=out_full,
            sliding_window=0,
        )

    sp_t = _time_cuda_op(_skv_sw, warmup=3, n_runs=7)
    dn_t = _time_cuda_op(_skv_full, warmup=3, n_runs=7)
    cmp = _paired_speedup(dn_t, sp_t)
    return {
        "kernel": "flash_decoding_split_kv_kernel",
        "comparison": "sw=4096 (base_tile skip) vs sw=0 (full causal scan)",
        "comparison_type": "latency_only_different_math_above_4k",
        "batch_size": 1,
        "s_kv": s_kv,
        "sliding_window": sw_mistral,
        "at_4k_same_semantics": s_kv == 4096,
        **cmp,
    }


def main() -> None:
    imported_pkg = _isolate_and_verify()
    h_q, h_kv, d_head, sw_mistral = 32, 8, 128, 4096
    gqa_ratio = h_q // h_kv

    prefill_results: list[dict[str, Any]] = []
    for s_len in (4096, 16384, 32768):
        prefill_results.extend(
            _bench_prefill_seq(s_len, h_q=h_q, h_kv=h_kv, d_head=d_head, sw_mistral=sw_mistral)
        )
        torch.cuda.empty_cache()

    decode_pos_results: list[dict[str, Any]] = []
    for bsz in (1, 16):
        for s_kv in (4096, 16384, 32768):
            decode_pos_results.append(
                _bench_decode_case(
                    bsz, s_kv, h_q=h_q, h_kv=h_kv, d_head=d_head, sw_mistral=sw_mistral
                )
            )
            torch.cuda.empty_cache()

    split_kv_results: list[dict[str, Any]] = []
    for s_kv in (4096, 16384, 32768):
        split_kv_results.append(
            _bench_split_kv_case(s_kv, h_q=h_q, h_kv=h_kv, d_head=d_head, sw_mistral=sw_mistral)
        )
        torch.cuda.empty_cache()

    from cutile_forge.kernels.attention_gqa import flash_decoding_split_kv
    from tests.test_phase30b3_exact_sparsity import _run_split_kv_unskipped_sw

    q_id = torch.randn((1, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.25
    k_id = torch.randn((1, h_kv, 8192, d_head), device="cuda", dtype=torch.float16) * 0.25
    v_id = torch.randn((1, h_kv, 8192, d_head), device="cuda", dtype=torch.float16) * 0.25
    out_sw_id = flash_decoding_split_kv(
        q_id, k_id, v_id, num_splits=16, causal=True, sliding_window=sw_mistral
    )
    out_unsk_id = _run_split_kv_unskipped_sw(q_id, k_id, v_id, sliding_window=sw_mistral)
    split_kv_sw_identity = {
        "s_kv": 8192,
        "sliding_window": sw_mistral,
        "cosine": round(
            float(
                F.cosine_similarity(
                    out_sw_id.float().reshape(1, -1), out_unsk_id.float().reshape(1, -1)
                ).item()
            ),
            8,
        ),
        "max_abs_diff": round(
            float((out_sw_id.float() - out_unsk_id.float()).abs().max().item()), 6
        ),
        "bitwise_identical": bool(torch.equal(out_sw_id, out_unsk_id)),
    }

    head_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    report = {
        "schema_version": "phase30_b3_exact_sparsity_v1",
        "code_commit_sha": head_sha,
        "imported_cutile_forge_path": imported_pkg,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "audit_metadata": {
            "b3_modified_attention_gqa_py": False,
            "tensor_source": "synthetic_shape_matched_fp16",
            "dtypes_benchmarked": ["fp16"],
            "bf16_fp8_throughput_measured": False,
            "bf16_fp8_identity_tested_in_pytest": True,
            "dynamic_loop_default_on_serving": "True when graph_strategy=='bucketed' (default in NativeModelRuntime & NativeFP16DecoderRuntime; CUDA-Graph-compatible)",
        },
        "geometry": {
            "h_q": h_q,
            "h_kv": h_kv,
            "gqa_ratio": gqa_ratio,
            "d_head": d_head,
            "sliding_window_mistral": sw_mistral,
        },
        "split_kv_sw4096_vs_unskipped_masked_identity": split_kv_sw_identity,
        "prefill_block_skipping_n7": prefill_results,
        "decode_pos_block_skipping_n7": decode_pos_results,
        "split_kv_decode_skipping_n7": split_kv_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "prefill": [
                    {
                        "mode": r["mode"],
                        "S": r["seq_len"],
                        "dense_ms": r["dense_ms"]["median"],
                        "sparse_ms": r["sparse_ms"]["median"],
                        "speedup": r["speedup_ratio"]["median"],
                        "ci95": [r["speedup_ratio"]["ci95_low"], r["speedup_ratio"]["ci95_high"]],
                        "bitwise": r["bitwise_identical"],
                        "max_diff": r["max_abs_diff"],
                        "disp": r["disposition"],
                    }
                    for r in prefill_results
                ],
                "decode_pos": [
                    {
                        "B": r["batch_size"],
                        "S": r["s_kv"],
                        "dense_ms": r["dense_ms"]["median"],
                        "sparse_ms": r["sparse_ms"]["median"],
                        "speedup": r["speedup_ratio"]["median"],
                        "ci95": [r["speedup_ratio"]["ci95_low"], r["speedup_ratio"]["ci95_high"]],
                        "bitwise": r["bitwise_identical"],
                        "disp": r["disposition"],
                    }
                    for r in decode_pos_results
                ],
                "split_kv": [
                    {
                        "S": r["s_kv"],
                        "full_ms": r["dense_ms"]["median"],
                        "sw_ms": r["sparse_ms"]["median"],
                        "speedup": r["speedup_ratio"]["median"],
                        "ci95": [r["speedup_ratio"]["ci95_low"], r["speedup_ratio"]["ci95_high"]],
                        "disp": r["disposition"],
                    }
                    for r in split_kv_results
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
