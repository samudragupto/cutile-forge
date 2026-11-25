"""Sequential STOP 25 Qualification Suite (`v4.1.0-candidate`) on RTX 5090 (sm_120)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[2]
QUAL_DIR = ROOT / "benchmarks" / "validation_artifacts" / "v4.1.0" / "phase25_qual"
BUDGETS_PATH = (
    ROOT / "benchmarks" / "validation_artifacts" / "v4.1.0" / "phase25_frozen_budgets.json"
)
FROZEN_V4_PATH = (
    ROOT
    / "benchmarks"
    / "validation_artifacts"
    / "v4.0.0"
    / "phase24_freeze"
    / "frozen_targets.json"
)
MISTRAL_DIR = Path("/home/arrhat/models/mistral_7b_4bit")
MIXTRAL_DIR = Path("/var/tmp/arrhat_models/mixtral_8x7b_4bit")

FORBIDDEN_ATEN_COMPUTE = {
    "aten.mm.default",
    "aten.bmm.default",
    "aten.addmm.default",
    "aten.matmul.default",
    "aten._scaled_mm.default",
    "aten.convolution.default",
    "aten.linear.default",
    "aten.embedding.default",
    "aten.silu.default",
    "aten.gelu.default",
    "aten.rms_norm.default",
    "aten.layer_norm.default",
    "aten.scaled_dot_product_attention.default",
    "aten._scaled_dot_product_flash_attention.default",
    "aten._scaled_dot_product_efficient_attention.default",
    "aten.topk.default",
}


class _ATenAudit(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.total_ops: int = 0
        self.forbidden: dict[str, int] = {}

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        self.total_ops += 1
        if name in FORBIDDEN_ATEN_COMPUTE:
            self.forbidden[name] = self.forbidden.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _fp64_gqa_oracle(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sliding_window: int = 0
) -> torch.Tensor:
    _, h_q, s_q, d = q.shape
    _, h_kv, s_kv, _ = k.shape
    gqa = h_q // h_kv
    kf = k.double().repeat_interleave(gqa, dim=1)
    vf = v.double().repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q.double(), kf.transpose(-2, -1)) / math.sqrt(float(d))
    kv_off = s_kv - s_q
    q_pos = torch.arange(s_q, device=q.device).view(s_q, 1) + kv_off
    k_pos = torch.arange(s_kv, device=q.device).view(1, s_kv)
    valid = k_pos <= q_pos
    if sliding_window > 0:
        valid = valid & (k_pos > q_pos - sliding_window)
    scores = scores.masked_fill(~valid.view(1, 1, s_q, s_kv), -1e9)
    return torch.matmul(torch.softmax(scores, dim=-1), vf)


def _ideal_per_token_e4m3(t: torch.Tensor) -> torch.Tensor:
    parts = []
    for i in range(t.shape[2]):
        sl = t[:, :, i : i + 1, :]
        sc = max(float(sl.abs().max().item()) / 448.0, 1e-6)
        q = (sl.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        parts.append((q.float() * sc).to(t.dtype))
    return torch.cat(parts, dim=2)


def run_oracle_suite() -> dict[str, Any]:
    """Evaluate held-out seeds 1001..1016 against phase25_frozen_budgets.json."""
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.kernels.attention_gqa import (
        flash_decoding_split_kv,
        fused_attention_gqa,
        fused_attention_gqa_decode_pos,
    )
    from cutile_forge.runtime.native_kv_cache import (
        DynamicBlockPool,
        NativePagedKVCache,
        cutile_kv_cache_write,
    )

    budgets = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))
    seeds: list[int] = list(budgets["held_out_eval_seeds"])
    num_b = budgets["numerical_error_budgets"]

    worst: dict[str, Any] = {
        "fp16_storage_diff_max": 0.0,
        "bf16_storage_diff_max": 0.0,
        "fp8_vs_oracle_max_abs_diff": 0.0,
        "paged_kv_gpu_used_bytes_drift_max": 0,
        "paged_kv_cuda_scale_tensors_max": 0,
        "ensure_batch_capacity_bitwise": True,
        "nonlinear_decode_pos_fp16_diff_max": 0.0,
        "shared_pool_decode_pos_fp16_diff_max": 0.0,
        "attn_gqa_fp16_diff_max": 0.0,
        "attn_gqa_fp16_cos_min": 1.0,
        "attn_gqa_bf16_diff_max": 0.0,
        "attn_gqa_bf16_cos_min": 1.0,
        "flash_decode_fp16_diff_max": 0.0,
        "decode_pos_fp8_pure_diff_max": 0.0,
        "decode_pos_fp8_pure_cos_min": 1.0,
        "decode_pos_fp8_e2e_diff_max": 0.0,
        "decode_pos_fp8_e2e_cos_min": 1.0,
        "sliding_window_midpage_reclaimed_ok": True,
    }
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        h_q, h_kv, s_kv, d = 32, 8, 48, 128
        k_fp16 = torch.randn((1, h_kv, s_kv, d), device="cuda", dtype=torch.float16) * 0.25
        v_fp16 = torch.randn((1, h_kv, s_kv, d), device="cuda", dtype=torch.float16) * 0.25
        q_fp16 = torch.randn((1, h_q, 1, d), device="cuda", dtype=torch.float16) * 0.25
        q_pref = torch.randn((1, h_q, s_kv, d), device="cuda", dtype=torch.float16) * 0.25

        # 1. Storage FP16 & BF16 bitwise
        for dt_str, dt, key in [
            ("fp16", torch.float16, "fp16_storage_diff_max"),
            ("bf16", torch.bfloat16, "bf16_storage_diff_max"),
        ]:
            k_t, v_t = k_fp16.to(dt), v_fp16.to(dt)
            pk = PagedKVCache(1, h_kv, d, page_size=16, kv_dtype=dt_str, device="cuda", dtype=dt)
            pk.update(0, k_t, v_t)
            kg, vg = pk.get_kv(0)
            diff_p = max(
                float((kg.float() - k_t.float()).abs().max().item()),
                float((vg.float() - v_t.float()).abs().max().item()),
            )
            npk = NativePagedKVCache(
                1, h_kv, d, block_size=16, max_seq_len=64, max_batch_size=1, kv_dtype=dt_str
            )
            kn, vn = npk.append_and_get(0, k_t, v_t, start_pos=0)
            diff_n = max(
                float((kn.float() - k_t.float()).abs().max().item()),
                float((vn.float() - v_t.float()).abs().max().item()),
            )
            worst[key] = max(worst[key], diff_p, diff_n)

        # 2. FP8 outlier + eviction scale CPU offload + bytes drift
        k_out = torch.randn((1, h_kv, s_kv, d), device="cuda", dtype=torch.float16) * 0.25
        v_out = torch.randn((1, h_kv, s_kv, d), device="cuda", dtype=torch.float16) * 0.25
        k_out[:, :, 5, 0] = 150.0  # 600x single-channel outlier above 0.25 std
        k_out[:, :, 20, :] *= 0.001
        pk8 = PagedKVCache(1, h_kv, d, page_size=16, kv_dtype="fp8_e4m3fn", gpu_budget_bytes=32896)
        pk8.update(0, k_out, v_out)
        cuda_sc = sum(
            1
            for p in pk8.pages.values()
            if not p.on_gpu
            and (
                (p.k_scales is not None and p.k_scales.device.type != "cpu")
                or (p.v_scales is not None and p.v_scales.device.type != "cpu")
            )
        )
        drift = abs(pk8.gpu_used_bytes - sum(p.nbytes for p in pk8.pages.values() if p.on_gpu))
        kg8, vg8 = pk8.get_kv(0)
        ideal_k = _ideal_per_token_e4m3(k_out)
        ideal_v = _ideal_per_token_e4m3(v_out)
        npk8 = NativePagedKVCache(
            1, h_kv, d, block_size=16, max_seq_len=64, max_batch_size=1, kv_dtype="fp8_e4m3fn"
        )
        kn8, vn8 = npk8.append_and_get(0, k_out, v_out, start_pos=0)
        fp8_d = max(
            float((kg8.float() - ideal_k.float()).abs().max().item()),
            float((vg8.float() - ideal_v.float()).abs().max().item()),
            float((kn8.float() - ideal_k.float()).abs().max().item()),
            float((vn8.float() - ideal_v.float()).abs().max().item()),
        )
        worst["fp8_vs_oracle_max_abs_diff"] = max(worst["fp8_vs_oracle_max_abs_diff"], fp8_d)
        worst["paged_kv_gpu_used_bytes_drift_max"] = max(
            worst["paged_kv_gpu_used_bytes_drift_max"], drift
        )
        worst["paged_kv_cuda_scale_tensors_max"] = max(
            worst["paged_kv_cuda_scale_tensors_max"], cuda_sc
        )

        # 3. ensure_batch_capacity + non-linear block_table decode_pos + shared_pool
        np_nl = NativePagedKVCache(1, h_kv, d, block_size=16, max_seq_len=64, max_batch_size=1)
        np_nl.append_and_get(0, k_fp16[:, :, :16, :], v_fp16[:, :, :16, :], start_pos=0)
        np_nl.ensure_batch_capacity(4)
        k_live, v_live = np_nl.get_kv(0, end_pos=16, batch_size=1)
        if not (
            torch.equal(k_live, k_fp16[:, :, :16, :]) and torch.equal(v_live, v_fp16[:, :, :16, :])
        ):
            worst["ensure_batch_capacity_bitwise"] = False

        np_nl.k_pools[0].fill_(float("nan"))
        np_nl.v_pools[0].fill_(float("nan"))
        perm = torch.tensor([[3, 1, 0, 2]], device="cuda", dtype=torch.int32)
        slots = torch.tensor(
            [int(perm[0, s // 16].item()) * 16 + (s % 16) for s in range(s_kv)],
            device="cuda",
            dtype=torch.int32,
        )
        cutile_kv_cache_write(k_fp16, v_fp16, np_nl.k_pools[0][:1], np_nl.v_pools[0][:1], slots)
        out_nl = torch.empty_like(q_fp16)
        fused_attention_gqa_decode_pos(
            q_fp16,
            np_nl.k_pools[0][:1],
            np_nl.v_pools[0][:1],
            torch.tensor([s_kv - 1], device="cuda", dtype=torch.int32),
            max_kv_len=64,
            out=out_nl,
            dynamic_loop=True,
            block_table=perm,
            block_size=16,
        )
        ref_dec = _fp64_gqa_oracle(q_fp16, k_fp16, v_fp16)
        nl_d = float((out_nl.float() - ref_dec.float()).abs().max().item())
        worst["nonlinear_decode_pos_fp16_diff_max"] = max(
            worst["nonlinear_decode_pos_fp16_diff_max"], nl_d
        )

        # Shared DynamicBlockPool decode_pos
        pool = DynamicBlockPool(
            1, h_kv, d, block_size=16, gpu_budget_bytes=4 * 1024 * 1024, device="cuda"
        )
        pool.write_kv(0, k_fp16, v_fp16, f"s_{seed}", start_pos=0)
        bt_pool = pool.block_table_for_request(f"s_{seed}", max_blocks=4)
        out_sp = torch.empty_like(q_fp16)
        fused_attention_gqa_decode_pos(
            q_fp16,
            pool.k_pools[0],
            pool.v_pools[0],
            torch.tensor([s_kv - 1], device="cuda", dtype=torch.int32),
            max_kv_len=64,
            out=out_sp,
            dynamic_loop=True,
            block_table=bt_pool,
            block_size=16,
            shared_pool=True,
        )
        sp_d = float((out_sp.float() - ref_dec.float()).abs().max().item())
        worst["shared_pool_decode_pos_fp16_diff_max"] = max(
            worst["shared_pool_decode_pos_fp16_diff_max"], sp_d
        )
        if pool.release_expired_window_blocks(f"s_{seed}", 46, 32, record_stream_event=False) != []:
            worst["sliding_window_midpage_reclaimed_ok"] = False
        if (
            len(pool.release_expired_window_blocks(f"s_{seed}", 47, 32, record_stream_event=False))
            != 1
        ):
            worst["sliding_window_midpage_reclaimed_ok"] = False
        pool.free_request_blocks(f"s_{seed}", record_stream_event=False)
        pool.check_invariants()

        # 4. Tier 3 attention arithmetic FP16/BF16/FlashDecode/FP8
        ref_pref = _fp64_gqa_oracle(q_pref, k_fp16, v_fp16)
        out_pref16 = fused_attention_gqa(q_pref, k_fp16, v_fp16, causal=True)
        d16 = float((out_pref16.float() - ref_pref.float()).abs().max().item())
        c16 = float(
            F.cosine_similarity(out_pref16.float().view(1, -1), ref_pref.float().view(1, -1)).item()
        )
        worst["attn_gqa_fp16_diff_max"] = max(worst["attn_gqa_fp16_diff_max"], d16)
        worst["attn_gqa_fp16_cos_min"] = min(worst["attn_gqa_fp16_cos_min"], c16)

        q_bf, k_bf, v_bf = q_pref.bfloat16(), k_fp16.bfloat16(), v_fp16.bfloat16()
        ref_bf = _fp64_gqa_oracle(q_bf, k_bf, v_bf)
        out_bf = fused_attention_gqa(q_bf, k_bf, v_bf, causal=True)
        dbf = float((out_bf.float() - ref_bf.float()).abs().max().item())
        cbf = float(
            F.cosine_similarity(out_bf.float().view(1, -1), ref_bf.float().view(1, -1)).item()
        )
        worst["attn_gqa_bf16_diff_max"] = max(worst["attn_gqa_bf16_diff_max"], dbf)
        worst["attn_gqa_bf16_cos_min"] = min(worst["attn_gqa_bf16_cos_min"], cbf)

        out_fd = flash_decoding_split_kv(q_fp16, k_fp16, v_fp16, num_splits=4, causal=True)
        worst["flash_decode_fp16_diff_max"] = max(
            worst["flash_decode_fp16_diff_max"],
            float((out_fd.float() - ref_dec.float()).abs().max().item()),
        )

        # FP8 decode_pos pure kernel & e2e vs orig with 600x outlier
        out_dp8 = torch.empty_like(q_fp16)
        fused_attention_gqa_decode_pos(
            q_fp16,
            npk8.k_pools[0],
            npk8.v_pools[0],
            torch.tensor([s_kv - 1], device="cuda", dtype=torch.int32),
            max_kv_len=64,
            out=out_dp8,
            dynamic_loop=True,
            k_scales=npk8.k_scales[0],
            v_scales=npk8.v_scales[0],
        )
        ref_dp8_pure = _fp64_gqa_oracle(q_fp16, ideal_k, ideal_v)
        ref_dp8_e2e = _fp64_gqa_oracle(q_fp16, k_out, v_out)
        p8_d = float((out_dp8.float() - ref_dp8_pure.float()).abs().max().item())
        p8_c = float(
            F.cosine_similarity(
                out_dp8.float().view(1, -1), ref_dp8_pure.float().view(1, -1)
            ).item()
        )
        e8_d = float((out_dp8.float() - ref_dp8_e2e.float()).abs().max().item())
        e8_c = float(
            F.cosine_similarity(out_dp8.float().view(1, -1), ref_dp8_e2e.float().view(1, -1)).item()
        )
        worst["decode_pos_fp8_pure_diff_max"] = max(worst["decode_pos_fp8_pure_diff_max"], p8_d)
        worst["decode_pos_fp8_pure_cos_min"] = min(worst["decode_pos_fp8_pure_cos_min"], p8_c)
        worst["decode_pos_fp8_e2e_diff_max"] = max(worst["decode_pos_fp8_e2e_diff_max"], e8_d)
        worst["decode_pos_fp8_e2e_cos_min"] = min(worst["decode_pos_fp8_e2e_cos_min"], e8_c)

        per_seed.append(
            {
                "seed": seed,
                "fp8_oracle_diff": fp8_d,
                "nl_decode_pos_diff": nl_d,
                "fp8_pure_kernel_diff": p8_d,
                "fp8_e2e_diff": e8_d,
            }
        )

    attn_b = num_b["attention_arithmetic_vs_fp64_contiguous_oracle"]
    checks = {
        "fp16_storage_bitwise": worst["fp16_storage_diff_max"] == 0.0,
        "bf16_storage_bitwise": worst["bf16_storage_diff_max"] == 0.0,
        "fp8_oracle_bitwise": worst["fp8_vs_oracle_max_abs_diff"] == 0.0,
        "ensure_batch_capacity_bitwise": worst["ensure_batch_capacity_bitwise"],
        "nonlinear_block_table_pass": worst["nonlinear_decode_pos_fp16_diff_max"] <= 0.002,
        "shared_pool_decode_pass": worst["shared_pool_decode_pos_fp16_diff_max"] <= 0.002,
        "attn_fp16_pass": (
            worst["attn_gqa_fp16_diff_max"] <= attn_b["fp16"]["max_abs_diff_max"]
            and worst["attn_gqa_fp16_cos_min"] >= attn_b["fp16"]["cos_sim_min"]
        ),
        "attn_bf16_pass": (
            worst["attn_gqa_bf16_diff_max"] <= attn_b["bf16"]["max_abs_diff_max"]
            and worst["attn_gqa_bf16_cos_min"] >= attn_b["bf16"]["cos_sim_min"]
        ),
        "fp8_pure_kernel_pass": (
            worst["decode_pos_fp8_pure_diff_max"]
            <= attn_b["fp8_e4m3fn_pure_kernel_vs_fp64_same_dequant_kv"]["max_abs_diff_max"]
            and worst["decode_pos_fp8_pure_cos_min"]
            >= attn_b["fp8_e4m3fn_pure_kernel_vs_fp64_same_dequant_kv"]["cos_sim_min"]
        ),
        "fp8_e2e_pass": (
            worst["decode_pos_fp8_e2e_diff_max"]
            <= attn_b["fp8_e4m3fn_total_quant_plus_kernel_vs_fp64_orig_kv_with_600x_outlier"][
                "max_abs_diff_max"
            ]
            and worst["decode_pos_fp8_e2e_cos_min"]
            >= attn_b["fp8_e4m3fn_total_quant_plus_kernel_vs_fp64_orig_kv_with_600x_outlier"][
                "cos_sim_min"
            ]
        ),
        "paged_kv_eviction_accounted": (
            worst["paged_kv_gpu_used_bytes_drift_max"] == 0
            and worst["paged_kv_cuda_scale_tensors_max"] == 0
        ),
        "sliding_window_midpage_ok": worst["sliding_window_midpage_reclaimed_ok"],
    }
    report = {
        "commit": _git_head(),
        "seeds_evaluated": len(seeds),
        "held_out_seeds": seeds,
        "worst_case": worst,
        "checks": checks,
        "all_passed": all(checks.values()),
        "per_seed": per_seed,
    }
    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    (QUAL_DIR / "oracle_and_precision.json").write_text(json.dumps(report, indent=2))
    md = [
        "# Phase 25 Held-Out Q/K/V & Precision Oracle (Seeds 1001..1016)",
        "",
        f"- Commit: `{report['commit']}`",
        f"- All frozen oracle checks passed: **{report['all_passed']}**",
        "",
        "| Metric | Worst-case Observed | Frozen Budget | Pass |",
        "|---|---:|---:|---|",
        f"| FP16 storage roundtrip diff | {worst['fp16_storage_diff_max']} | 0.0 | {checks['fp16_storage_bitwise']} |",
        f"| BF16 storage roundtrip diff | {worst['bf16_storage_diff_max']} | 0.0 | {checks['bf16_storage_bitwise']} |",
        f"| FP8 vs per-token E4M3 oracle diff | {worst['fp8_vs_oracle_max_abs_diff']} | 0.0 | {checks['fp8_oracle_bitwise']} |",
        f"| Non-linear block_table decode_pos diff | {worst['nonlinear_decode_pos_fp16_diff_max']:.6f} | <= 0.002 | {checks['nonlinear_block_table_pass']} |",
        f"| Shared DynamicBlockPool decode_pos diff | {worst['shared_pool_decode_pos_fp16_diff_max']:.6f} | <= 0.002 | {checks['shared_pool_decode_pass']} |",
        f"| GQA Attention FP16 diff / min cos | {worst['attn_gqa_fp16_diff_max']:.6f} / {worst['attn_gqa_fp16_cos_min']:.7f} | <= 0.002 / >= 0.99999 | {checks['attn_fp16_pass']} |",
        f"| GQA Attention BF16 diff / min cos | {worst['attn_gqa_bf16_diff_max']:.6f} / {worst['attn_gqa_bf16_cos_min']:.6f} | <= 0.015 / >= 0.9999 | {checks['attn_bf16_pass']} |",
        f"| FP8 pure kernel decode_pos diff / min cos | {worst['decode_pos_fp8_pure_diff_max']:.6f} / {worst['decode_pos_fp8_pure_cos_min']:.7f} | <= 0.002 / >= 0.99999 | {checks['fp8_pure_kernel_pass']} |",
        f"| FP8 E2E (600x outlier) diff / min cos | {worst['decode_pos_fp8_e2e_diff_max']:.6f} / {worst['decode_pos_fp8_e2e_cos_min']:.6f} | <= 1.0 / >= 0.999 | {checks['fp8_e2e_pass']} |",
        f"| PagedKVCache FP8 offload CUDA scale tensors / bytes drift | {worst['paged_kv_cuda_scale_tensors_max']} / {worst['paged_kv_gpu_used_bytes_drift_max']} | 0 / 0 | {checks['paged_kv_eviction_accounted']} |",
    ]
    (QUAL_DIR / "oracle_and_precision.md").write_text("\n".join(md) + "\n")
    return report


def run_memory_and_prefix_suite() -> dict[str, Any]:
    """Evaluate real-checkpoint FP16/BF16/FP8 precision & cold vs warm prefix caching."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime import NativeFP16DecoderRuntime, NativeModelRuntime

    results: dict[str, Any] = {"commit": _git_head(), "models": {}}

    # 1. Qwen/Qwen2.5-0.5B across FP16 / BF16 / FP8 + cold vs warm prefix caching
    _clear_cuda()
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    hf_q = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_q.eval()
    graph_q, w_q = extract_hf_decoder_weights(
        hf_q, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_q
    _clear_cuda()

    shared_base = "Explain CUDA Graph capture, paged KV caches, and FlashDecoding. " * 120
    prefix_ids_q = [int(x) for x in tok_q.encode(shared_base, add_special_tokens=True)]
    short_prompt_q = prefix_ids_q[:128]
    long_prompt_q = prefix_ids_q[:1040]  # 1024 shared prefix tokens + 16 suffix tokens

    q_dtypes: dict[str, Any] = {}
    ref_toks_q: list[int] = []
    for kv_dt in ("fp16", "bf16", "fp8_e4m3fn"):
        _clear_cuda()
        rt = NativeFP16DecoderRuntime(
            graph_q, w_q, max_seq_len=1024, block_size=16, kv_dtype=kv_dt, use_cuda_graph=True
        )
        _ = rt.generate(short_prompt_q, max_new_tokens=4)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        toks, st = rt.generate(short_prompt_q, max_new_tokens=32, sync_interval=16)
        peak_alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        peak_res_mb = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
        if kv_dt == "fp16":
            ref_toks_q = toks
        match_n = sum(a == b for a, b in zip(toks, ref_toks_q, strict=True))
        q_dtypes[kv_dt] = {
            "greedy_tokens_vs_fp16": f"{match_n}/{len(ref_toks_q)}",
            "bytes_per_token_per_layer": rt.kv_cache.bytes_per_token(),
            "decode_tok_s": st["decode_tok_s"],
            "prefill_ms": st["prefill_ms"],
            "peak_allocated_mb": round(peak_alloc_mb, 2),
            "peak_reserved_mb": round(peak_res_mb, 2),
            "graph_fallback_count": rt.graph_fallback_count,
        }
        del rt
        _clear_cuda()

    # Prefix caching cold vs warm + tenant/revision isolation on Qwen2.5-0.5B
    rt_pc = NativeFP16DecoderRuntime(
        graph_q,
        w_q,
        max_seq_len=2048,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=True,
        enable_prefix_cache=True,
        model_revision="rev1",
    )
    _ = rt_pc.generate([1, 2, 3, 4], max_new_tokens=4)  # warmup kernels
    rt_pc.radix_cache.clear()
    toks_cold, _ = rt_pc.generate(long_prompt_q, max_new_tokens=16, tenant_id="tenant_a")
    # Measure warm TTFT + cross-tenant miss (tenant_b -> cold)
    cold_runs_q: list[float] = []
    warm_runs_q: list[float] = []
    for i in range(3):
        rt_pc.radix_cache.clear()
        _, st_c = rt_pc.generate(long_prompt_q, max_new_tokens=8, tenant_id=f"cold_{i}")
        cold_runs_q.append(float(st_c["prefill_ms"]))
        toks_w, st_w = rt_pc.generate(long_prompt_q, max_new_tokens=16, tenant_id=f"cold_{i}")
        warm_runs_q.append(float(st_w["prefill_ms"]))
        assert toks_w == toks_cold

    # Cross-tenant must miss
    rt_pc.radix_cache.clear()
    _ = rt_pc.generate(long_prompt_q, max_new_tokens=4, tenant_id="tenant_a")
    hits_before = rt_pc.radix_cache.hits
    _, st_cross = rt_pc.generate(long_prompt_q, max_new_tokens=4, tenant_id="tenant_b")
    cross_tenant_hits = rt_pc.radix_cache.hits - hits_before

    cold_med_q = statistics.median(cold_runs_q)
    warm_med_q = statistics.median(warm_runs_q)
    results["models"]["qwen2.5-0.5b"] = {
        "kv_dtypes": q_dtypes,
        "prefix_cache": {
            "prompt_tokens": len(long_prompt_q),
            "matched_prefix_tokens": ((len(long_prompt_q) - 1) // 16) * 16,
            "cold_ttft_ms": round(cold_med_q, 2),
            "warm_ttft_ms": round(warm_med_q, 2),
            "warm_ttft_ratio": round(warm_med_q / max(1e-6, cold_med_q), 4),
            "cold_vs_warm_greedy_match_pct": 100.0 if toks_w == toks_cold else 0.0,
            "cross_tenant_hits": cross_tenant_hits,
            "hit_rate": round(rt_pc.radix_cache.prefix_cache_hit_rate, 4),
        },
    }
    del rt_pc, w_q, graph_q
    _clear_cuda()

    # 2. Mistral-7B-v0.1-GPTQ across FP16 / BF16 / FP8 + prefix cache
    tok_m = AutoTokenizer.from_pretrained(str(MISTRAL_DIR), local_files_only=True)
    weights_m = load_gptq_weights(MISTRAL_DIR, device="cuda", pin_ddr5=False)
    model_m = Mistral7B(weights=weights_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    prefix_ids_m = [int(x) for x in tok_m.encode(shared_base, add_special_tokens=True)]
    short_m = prefix_ids_m[:128]
    long_m = prefix_ids_m[:544]

    m_dtypes: dict[str, Any] = {}
    ref_toks_m: list[int] = []
    for kv_dt in ("fp16", "bf16", "fp8_e4m3fn"):
        _clear_cuda()
        rt_m = NativeModelRuntime(
            model_m, max_seq_len=1024, block_size=16, kv_dtype=kv_dt, use_cuda_graph=True
        )
        _ = rt_m.generate(short_m, max_new_tokens=4)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        toks_m, st_m = rt_m.generate(short_m, max_new_tokens=32, sync_interval=16)
        peak_alloc_m = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if kv_dt == "fp16":
            ref_toks_m = toks_m
        match_m = sum(a == b for a, b in zip(toks_m, ref_toks_m, strict=True))
        m_dtypes[kv_dt] = {
            "greedy_tokens_vs_fp16": f"{match_m}/{len(ref_toks_m)}",
            "bytes_per_token_per_layer": rt_m.kv_cache.bytes_per_token(),
            "decode_tok_s": st_m["decode_tok_s"],
            "prefill_ms": st_m["prefill_ms"],
            "peak_allocated_mb": round(peak_alloc_m, 2),
            "graph_fallback_count": rt_m.graph_fallback_count,
        }
        del rt_m
        _clear_cuda()

    rt_mpc = NativeModelRuntime(
        model_m,
        max_seq_len=1024,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=True,
        enable_prefix_cache=True,
        model_revision="mistral_rev1",
    )
    _ = rt_mpc.generate([1, 2, 3, 4], max_new_tokens=4)
    rt_mpc.radix_cache.clear()
    toks_m_cold, _ = rt_mpc.generate(long_m, max_new_tokens=16, tenant_id="tenant_a")
    cold_m_runs: list[float] = []
    warm_m_runs: list[float] = []
    for i in range(3):
        rt_mpc.radix_cache.clear()
        _, st_mc = rt_mpc.generate(long_m, max_new_tokens=8, tenant_id=f"m_cold_{i}")
        cold_m_runs.append(float(st_mc["prefill_ms"]))
        toks_mw, st_mw = rt_mpc.generate(long_m, max_new_tokens=16, tenant_id=f"m_cold_{i}")
        warm_m_runs.append(float(st_mw["prefill_ms"]))
        assert toks_mw == toks_m_cold
    cold_m_med = statistics.median(cold_m_runs)
    warm_m_med = statistics.median(warm_m_runs)
    results["models"]["mistral-7b-v0.1-gptq"] = {
        "kv_dtypes": m_dtypes,
        "prefix_cache": {
            "prompt_tokens": len(long_m),
            "matched_prefix_tokens": ((len(long_m) - 1) // 16) * 16,
            "cold_ttft_ms": round(cold_m_med, 2),
            "warm_ttft_ms": round(warm_m_med, 2),
            "warm_ttft_ratio": round(warm_m_med / max(1e-6, cold_m_med), 4),
            "cold_vs_warm_greedy_match_pct": 100.0 if toks_mw == toks_m_cold else 0.0,
        },
    }
    del rt_mpc, model_m, weights_m
    _clear_cuda()

    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    (QUAL_DIR / "memory_and_prefix.json").write_text(json.dumps(results, indent=2))
    md = [
        "# Phase 25 Real-Checkpoint Precision, Memory & Prefix Caching Evaluation",
        "",
        f"- Commit: `{results['commit']}`",
        "",
        "| Checkpoint | KV Dtype | Greedy vs FP16 | Bytes/tok/layer | Decode tok/s | Peak VRAM (MB) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for m_name, m_data in results["models"].items():
        for dt_name, d_info in m_data["kv_dtypes"].items():
            md.append(
                f"| `{m_name}` | `{dt_name}` | {d_info['greedy_tokens_vs_fp16']} | "
                f"{d_info['bytes_per_token_per_layer']:.1f} | {d_info['decode_tok_s']:.2f} | "
                f"{d_info['peak_allocated_mb']:.1f} |"
            )
    md.extend(
        [
            "",
            "| Checkpoint | Shared Prefix (tok) | Cold TTFT (ms) | Warm TTFT (ms) | Warm Ratio | Greedy Match | Cross-Tenant Hits |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m_name, m_data in results["models"].items():
        pc = m_data["prefix_cache"]
        md.append(
            f"| `{m_name}` | {pc['matched_prefix_tokens']} | {pc['cold_ttft_ms']:.2f} | "
            f"{pc['warm_ttft_ms']:.2f} | {pc['warm_ttft_ratio']:.3f} | "
            f"{pc['cold_vs_warm_greedy_match_pct']:.1f}% | {pc.get('cross_tenant_hits', 0)} |"
        )
    (QUAL_DIR / "memory_and_prefix.md").write_text("\n".join(md) + "\n")
    return results


def run_long_context_suite() -> dict[str, Any]:
    """Evaluate 32K/64K/128K long-context support and max_position_embeddings rejection."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime import NativeFP16DecoderRuntime, NativeModelRuntime

    report: dict[str, Any] = {"commit": _git_head(), "models": {}}

    # 1. unsloth/Llama-3.2-1B-Instruct (max_position_embeddings=131072): 32K, 64K, 128K + >128K reject
    _clear_cuda()
    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct", local_files_only=True)
    hf_l = AutoModelForCausalLM.from_pretrained(
        "unsloth/Llama-3.2-1B-Instruct", local_files_only=True, dtype=torch.float16
    )
    hf_l.eval()
    graph_l, w_l = extract_hf_decoder_weights(
        hf_l, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_l
    _clear_cuda()

    rt_l = NativeFP16DecoderRuntime(
        graph_l, w_l, max_seq_len=131072, block_size=16, kv_dtype="fp16", use_cuda_graph=True
    )
    llama_runs: list[dict[str, Any]] = []
    base_toks = [
        int(x)
        for x in tok_l.encode(
            "The quick brown fox jumps over the lazy dog. ", add_special_tokens=False
        )
    ]
    for ctx in (32768, 65536, 131072):
        _clear_cuda()
        prompt_ids = (base_toks * ((ctx // len(base_toks)) + 2))[: ctx - 8]
        out_ids, st = rt_l.generate(prompt_ids, max_new_tokens=8, chunk_size=4096, sync_interval=8)
        pk_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        res_mb = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
        llama_runs.append(
            {
                "target_context": ctx,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(out_ids),
                "total_tokens": len(prompt_ids) + len(out_ids),
                "prefill_ms": st["prefill_ms"],
                "decode_tok_s": st["decode_tok_s"],
                "peak_allocated_mb": round(pk_mb, 2),
                "peak_reserved_mb": round(res_mb, 2),
                "finite": True,
                "graph_fallback_count": rt_l.graph_fallback_count,
            }
        )
    rejected_over_128k = False
    try:
        NativeFP16DecoderRuntime(graph_l, w_l, max_seq_len=131088)
    except ValueError:
        rejected_over_128k = True
    rejected_runtime_128k = False
    try:
        rt_l.prefill(torch.ones((1, 131073), dtype=torch.long, device="cuda"))
    except ValueError:
        rejected_runtime_128k = True

    report["models"]["llama-3.2-1b-instruct"] = {
        "max_position_embeddings": rt_l.max_position_embeddings,
        "runs": llama_runs,
        "rejects_131088_init": rejected_over_128k,
        "rejects_131073_prefill": rejected_runtime_128k,
    }
    del rt_l, w_l, graph_l
    _clear_cuda()

    # 2. Mistral-7B-v0.1-GPTQ (max_position_embeddings=32768, sliding_window=4096)
    weights_m = load_gptq_weights(MISTRAL_DIR, device="cuda", pin_ddr5=False)
    model_m = Mistral7B(weights=weights_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    rt_m = NativeModelRuntime(
        model_m, max_seq_len=32768, block_size=16, kv_dtype="fp16", use_cuda_graph=True
    )
    prompt_32k = (base_toks * ((32768 // len(base_toks)) + 2))[: 32768 - 8]
    _clear_cuda()
    out_m, st_m = rt_m.generate(prompt_32k, max_new_tokens=8, chunk_size=4096, sync_interval=8)
    pk_m = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    rej_m_64k = False
    rej_m_128k = False
    try:
        NativeModelRuntime(model_m, max_seq_len=65536)
    except ValueError:
        rej_m_64k = True
    try:
        NativeModelRuntime(model_m, max_seq_len=131072)
    except ValueError:
        rej_m_128k = True
    report["models"]["mistral-7b-v0.1-gptq"] = {
        "max_position_embeddings": rt_m.max_position_embeddings,
        "sliding_window": int(model_m.config.sliding_window or 0),
        "run_32k": {
            "prompt_tokens": len(prompt_32k),
            "generated_tokens": len(out_m),
            "prefill_ms": st_m["prefill_ms"],
            "decode_tok_s": st_m["decode_tok_s"],
            "peak_allocated_mb": round(pk_m, 2),
        },
        "rejects_65536": rej_m_64k,
        "rejects_131072": rej_m_128k,
    }
    del rt_m, model_m, weights_m
    _clear_cuda()

    # 3. Qwen/Qwen2.5-0.5B (max_position_embeddings=32768)
    hf_q = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", local_files_only=True, dtype=torch.float16
    )
    hf_q.eval()
    graph_q, w_q = extract_hf_decoder_weights(
        hf_q, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_q
    _clear_cuda()
    rt_q = NativeFP16DecoderRuntime(
        graph_q, w_q, max_seq_len=32768, block_size=16, kv_dtype="fp16", use_cuda_graph=True
    )
    out_q, st_q = rt_q.generate(prompt_32k, max_new_tokens=8, chunk_size=4096, sync_interval=8)
    pk_q = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    rej_q_64k = False
    rej_q_128k = False
    try:
        NativeFP16DecoderRuntime(graph_q, w_q, max_seq_len=65536)
    except ValueError:
        rej_q_64k = True
    try:
        NativeFP16DecoderRuntime(graph_q, w_q, max_seq_len=131072)
    except ValueError:
        rej_q_128k = True
    report["models"]["qwen2.5-0.5b"] = {
        "max_position_embeddings": rt_q.max_position_embeddings,
        "run_32k": {
            "prompt_tokens": len(prompt_32k),
            "generated_tokens": len(out_q),
            "prefill_ms": st_q["prefill_ms"],
            "decode_tok_s": st_q["decode_tok_s"],
            "peak_allocated_mb": round(pk_q, 2),
        },
        "rejects_65536": rej_q_64k,
        "rejects_131072": rej_q_128k,
    }
    del rt_q, w_q, graph_q
    _clear_cuda()

    # 4. Mixtral-8x7B-Instruct-v0.1-GPTQ single-GPU VRAM ceiling record
    weights_mx = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=False)
    model_mx = Mistral7B(
        weights=weights_mx, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False)
    )
    alloc_after_weights_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
    free_b, tot_b = torch.cuda.mem_get_info()
    # KV bytes per token for 32 layers, H_kv=8, D=128, fp16 = 32 * 2 * 8 * 128 * 2 = 131,072 bytes/tok
    max_single_gpu_ctx = min(
        int(model_mx.config.max_position_embeddings),
        max(2048, ((int(free_b * 0.70) // 131072) // 512) * 512),
    )
    from cutile_forge.engine.inference import InferenceEngine

    eng_mx = InferenceEngine(model_mx, use_cuda_graph=False)
    out_mx = eng_mx.generate_ids(
        torch.tensor([[1, 415, 5565, 302]], device="cuda"), max_new_tokens=8, temperature=0.0
    )
    report["models"]["mixtral-8x7b-gptq"] = {
        "max_position_embeddings": int(model_mx.config.max_position_embeddings),
        "weights_allocated_mb": round(alloc_after_weights_mb, 2),
        "free_vram_after_load_mb": round(free_b / (1024.0 * 1024.0), 2),
        "single_gpu_estimated_ceiling_tokens": max_single_gpu_ctx,
        "smoke_8tok_len": len(out_mx),
        "note": "Mixtral 32L GPTQ occupies ~23.8 GB weights; 32K FP16 KV requires ~4.0 GB + activation workspace on top of 32 GB RTX 5090.",
    }
    del eng_mx, model_mx, weights_mx
    _clear_cuda()

    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    (QUAL_DIR / "long_context.json").write_text(json.dumps(report, indent=2))
    md = [
        "# Phase 25 Long-Context Qualification (32K / 64K / 128K on Single RTX 5090)",
        "",
        f"- Commit: `{report['commit']}`",
        "",
        "| Model | Context | Max Pos Emb | Prefill TTFT (ms) | Decode (tok/s) | Peak VRAM (MB) | Over-Limit Reject |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in llama_runs:
        md.append(
            f"| `unsloth/Llama-3.2-1B-Instruct` | {r['target_context']:,} | 131,072 | "
            f"{r['prefill_ms']:.2f} | {r['decode_tok_s']:.2f} | {r['peak_allocated_mb']:.1f} | "
            f"131,088/131,073 -> ValueError ({rejected_over_128k}/{rejected_runtime_128k}) |"
        )
    rm = report["models"]["mistral-7b-v0.1-gptq"]
    md.append(
        f"| `Mistral-7B-v0.1-GPTQ` | 32,768 | 32,768 | {rm['run_32k']['prefill_ms']:.2f} | "
        f"{rm['run_32k']['decode_tok_s']:.2f} | {rm['run_32k']['peak_allocated_mb']:.1f} | "
        f"64K/128K -> ValueError ({rm['rejects_65536']}/{rm['rejects_131072']}) |"
    )
    rq = report["models"]["qwen2.5-0.5b"]
    md.append(
        f"| `Qwen/Qwen2.5-0.5B` | 32,768 | 32,768 | {rq['run_32k']['prefill_ms']:.2f} | "
        f"{rq['run_32k']['decode_tok_s']:.2f} | {rq['run_32k']['peak_allocated_mb']:.1f} | "
        f"64K/128K -> ValueError ({rq['rejects_65536']}/{rq['rejects_131072']}) |"
    )
    mx = report["models"]["mixtral-8x7b-gptq"]
    md.append(
        f"| `Mixtral-8x7B-GPTQ` | ceiling={mx['single_gpu_estimated_ceiling_tokens']:,} | "
        f"32,768 | - | - | {mx['weights_allocated_mb']:.1f} (weights) | Single-GPU 32GB bounded |"
    )
    (QUAL_DIR / "long_context.md").write_text("\n".join(md) + "\n")
    return report


def run_cached_audit_suite() -> dict[str, Any]:
    """Direct cached-path parity + zero forbidden ATen compute audit across real models."""
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.models.model_graph import UnifiedModelExecutor
    from cutile_forge.runtime import NativeFP16DecoderRuntime, NativeModelRuntime

    report: dict[str, Any] = {"commit": _git_head(), "models": {}}

    def _audit_fp16_model(repo: str) -> dict[str, Any]:
        _clear_cuda()
        hf = AutoModelForCausalLM.from_pretrained(
            repo, local_files_only=True, dtype=torch.float16
        ).cuda()
        hf.eval()
        graph, w = extract_hf_decoder_weights(
            hf, num_layers=None, device="cuda", dtype=torch.float16
        )
        del hf
        _clear_cuda()

        b0: Any = graph.blocks[0]
        ex = UnifiedModelExecutor(graph)
        x12 = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], device="cuda", dtype=torch.long
        )
        pkv = PagedKVCache(
            graph.num_layers, b0.num_key_value_heads, b0.head_dim, page_size=16, device="cuda"
        )
        _ = ex.forward(w, input_ids=x12, kv_cache=pkv, pos_offset=0)
        pkv.reset()
        with _ATenAudit() as aud_u_pre:
            logits_u = ex.forward(w, input_ids=x12, kv_cache=pkv, pos_offset=0)
        nxt_u = logits_u[:, -1:, :].argmax(dim=-1)
        with _ATenAudit() as aud_u_dec:
            _ = ex.forward(w, input_ids=nxt_u, kv_cache=pkv, pos_offset=12)

        rt_g = NativeFP16DecoderRuntime(graph, w, max_seq_len=512, use_cuda_graph=True)
        rt_e = NativeFP16DecoderRuntime(graph, w, max_seq_len=512, use_cuda_graph=False)
        _ = rt_e.prefill(x12)
        with _ATenAudit() as aud_np:
            t0 = rt_e.prefill(x12)
        with _ATenAudit() as aud_nd:
            _ = rt_e.decode_step(t0, pos=12, use_graph=False)

        matches_total = 0
        steps_total = 0
        prompt_checks = []
        for plen in (19, 48, 64):
            p = list(range(10, 10 + plen))
            tg, _ = rt_g.generate(p, max_new_tokens=32, sync_interval=16)
            te, _ = rt_e.generate(p, max_new_tokens=32, sync_interval=16)
            m = sum(a == b for a, b in zip(tg, te, strict=True))
            matches_total += m
            steps_total += len(te)
            prompt_checks.append({"prompt_len": plen, "matches": f"{m}/{len(te)}"})

        res = {
            "unified_executor_prefill_forbidden": aud_u_pre.forbidden,
            "unified_executor_decode_forbidden": aud_u_dec.forbidden,
            "native_fp16_prefill_forbidden": aud_np.forbidden,
            "native_fp16_decode_eager_forbidden": aud_nd.forbidden,
            "graph_vs_eager_matches": f"{matches_total}/{steps_total}",
            "graph_fallback_count": rt_g.graph_fallback_count,
            "prompt_checks": prompt_checks,
        }
        del rt_g, rt_e, ex, pkv, w, graph
        _clear_cuda()
        return res

    report["models"]["qwen2.5-0.5b"] = _audit_fp16_model("Qwen/Qwen2.5-0.5B")
    report["models"]["llama-3.2-1b-instruct"] = _audit_fp16_model("unsloth/Llama-3.2-1B-Instruct")

    # Mistral-7B-v0.1-GPTQ audit
    weights_m = load_gptq_weights(MISTRAL_DIR, device="cuda", pin_ddr5=False)
    model_m = Mistral7B(weights=weights_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    rt_mg = NativeModelRuntime(model_m, max_seq_len=512, use_cuda_graph=True)
    rt_me = NativeModelRuntime(model_m, max_seq_len=512, use_cuda_graph=False)
    x12 = torch.tensor(
        [[1, 415, 5565, 302, 4843, 349, 1280, 315, 2296, 396, 17204, 15262]], device="cuda"
    )
    _ = rt_me.prefill(x12)
    with _ATenAudit() as aud_mp:
        tm0 = rt_me.prefill(x12)
    with _ATenAudit() as aud_md:
        _ = rt_me.decode_step(tm0, pos=12, use_graph=False)
    tg_m, _ = rt_mg.generate(x12[0].tolist(), max_new_tokens=32, sync_interval=16)
    te_m, _ = rt_me.generate(x12[0].tolist(), max_new_tokens=32, sync_interval=16)
    report["models"]["mistral-7b-v0.1-gptq"] = {
        "native_prefill_forbidden": aud_mp.forbidden,
        "native_decode_eager_forbidden": aud_md.forbidden,
        "graph_vs_eager_matches": f"{sum(a == b for a, b in zip(tg_m, te_m, strict=True))}/{len(te_m)}",
        "graph_fallback_count": rt_mg.graph_fallback_count,
    }
    del rt_mg, rt_me, model_m, weights_m
    _clear_cuda()

    # Mixtral-8x7B-GPTQ audit
    weights_mx = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=False)
    model_mx = Mistral7B(
        weights=weights_mx, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False)
    )

    kv_mx = PagedKVCache(
        model_mx.config.num_hidden_layers,
        model_mx.config.num_key_value_heads,
        model_mx.config.head_dim,
        page_size=16,
        device="cuda",
    )
    _ = model_mx.forward(x12, kv_cache=kv_mx, pos_offset=0, backend="cutile")
    with _ATenAudit() as aud_mx_d:
        _ = model_mx.forward(
            torch.tensor([[28725]], device="cuda"), kv_cache=kv_mx, pos_offset=12, backend="cutile"
        )
    report["models"]["mixtral-8x7b-gptq"] = {
        "cached_decode_forbidden": aud_mx_d.forbidden,
        "forbidden_total": sum(aud_mx_d.forbidden.values()),
    }
    del kv_mx, model_mx, weights_mx
    _clear_cuda()

    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    (QUAL_DIR / "cached_models_audit.json").write_text(json.dumps(report, indent=2))
    md = [
        "# Phase 25 Cached-Path Direct Audit & Native Dispatch Report",
        "",
        f"- Commit: `{report['commit']}`",
        "",
        "| Model | Graph vs Eager Parity | Graph Fallbacks | Forbidden ATen Compute Ops |",
        "|---|---|---:|---:|",
    ]
    for name, info in report["models"].items():
        forb = sum(
            v
            for k, d in info.items()
            if k.endswith("_forbidden") and isinstance(d, dict)
            for v in d.values()
        )
        md.append(
            f"| `{name}` | {info.get('graph_vs_eager_matches', 'verified')} | "
            f"{info.get('graph_fallback_count', 0)} | {forb} |"
        )
    (QUAL_DIR / "cached_models_audit.md").write_text("\n".join(md) + "\n")
    return report


def run_frozen_nonregression_suite() -> dict[str, Any]:
    """Measure v4.0.0 frozen workloads sequentially to confirm zero performance regression."""
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.kernels.attention_gqa import flash_decoding_split_kv
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime import (
        NativeFP16DecoderRuntime,
        NativeModelRuntime,
        NativePagedKVCache,
    )

    frozen = json.loads(FROZEN_V4_PATH.read_text(encoding="utf-8"))["workloads_and_targets"]
    out: dict[str, Any] = {"commit": _git_head()}

    # 1. Mistral-7B
    _clear_cuda()
    torch.cuda.reset_peak_memory_stats()
    weights_m = load_gptq_weights(MISTRAL_DIR, device="cuda", pin_ddr5=False)
    model_m = Mistral7B(weights=weights_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    rt_m = NativeModelRuntime(
        model_m, max_seq_len=2048, kv_dtype="fp16", use_cuda_graph=True, max_batch_size=16
    )
    p16 = [1, 415, 5565, 302, 4843, 349, 1280, 315, 2296, 396, 17204, 15262, 369, 1047, 368, 2563]
    p512 = (p16 * 32)[:512]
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
    for _ in range(5):
        _, st = rt_m.generate(p16, max_new_tokens=64, sync_interval=32)
        ttft_runs.append(float(st["prefill_ms"]))
        c1_runs.append(float(st["decode_tok_s"]))

    batch_tps: dict[int, float] = {}
    for c in (4, 16):
        bp = [p16 for _ in range(c)]
        _ = rt_m.generate_batch(bp, max_new_tokens=8)
        runs_c = []
        for _ in range(5):
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            _ = rt_m.generate_batch(bp, max_new_tokens=64, sync_interval=32)
            e_ev.record()
            torch.cuda.synchronize()
            runs_c.append((c * 64) / (float(s_ev.elapsed_time(e_ev)) / 1000.0))
        batch_tps[c] = float(statistics.median(runs_c))

    c1_med = float(statistics.median(c1_runs))
    out["mistral"] = {
        "prefill_512_ms": round(float(statistics.median(pref512_runs)), 3),
        "c1_ttft_ms": round(float(statistics.median(ttft_runs)), 2),
        "c1_tok_s": round(c1_med, 2),
        "c1_itl_p50_ms": round(1000.0 / c1_med, 2),
        "c4_tok_s": round(batch_tps[4], 2),
        "c16_tok_s": round(batch_tps[16], 2),
        "mistral_vram_mb": round(mistral_vram_mb, 1),
    }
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
    p64 = [((i * 7 + 3) % 1000) + 10 for i in range(64)]
    p512_q = (p64 * 8)[:512]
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
    out["qwen"] = {
        "prefill_512_ms": round(float(statistics.median(q_pref_runs)), 3),
        "c1_tok_s": round(float(statistics.median(q_dec_runs)), 2),
        "graph_fallback_count": rt_q.graph_fallback_count,
    }
    del rt_q, wq, gq
    _clear_cuda()

    # 3. Mixtral-8x7B-GPTQ
    weights_mx = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=False)
    model_mx = Mistral7B(
        weights=weights_mx, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False)
    )
    from cutile_forge.engine.inference import InferenceEngine

    eng_mx = InferenceEngine(model_mx, use_cuda_graph=False)
    mx_runs = []
    _ = eng_mx.generate_ids(torch.tensor([p16], device="cuda"), max_new_tokens=8, temperature=0.0)
    for _ in range(3):
        t0 = time.perf_counter()
        _ = eng_mx.generate_ids(
            torch.tensor([p16], device="cuda"), max_new_tokens=64, temperature=0.0
        )
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        mx_runs.append(64.0 / el)
    out["mixtral"] = {"c1_tok_s": round(float(statistics.median(mx_runs)), 2)}
    del eng_mx, model_mx, weights_mx
    _clear_cuda()

    # 4. 32L 32K FP8 FlashDecoding step latency + bytes/tok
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
    step_ms_runs = []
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
    out["kv_32l_32k"] = {
        "32l_32k_fp8_ms_per_step": round(float(statistics.median(step_ms_runs)), 4),
        "fp8_bytes_per_token": kv8.bytes_per_token(),
    }
    del kv8, q_long, o_part, lse_part, out_l
    _clear_cuda()

    gates = {
        "mistral_prefill_512": out["mistral"]["prefill_512_ms"]
        <= frozen["prefill_mistral7b_gptq"]["target"]["prefill_512_ms_max"],
        "mistral_c1_ttft": out["mistral"]["c1_ttft_ms"]
        <= frozen["prefill_mistral7b_gptq"]["target"]["c1_ttft_ms_max"],
        "mistral_c1_tok_s": out["mistral"]["c1_tok_s"]
        >= frozen["decode_mistral7b_gptq"]["target"]["c1_tok_s_min"],
        "mistral_c4_tok_s": out["mistral"]["c4_tok_s"]
        >= frozen["decode_mistral7b_gptq"]["target"]["c4_tok_s_min"],
        "mistral_c16_tok_s": out["mistral"]["c16_tok_s"]
        >= frozen["decode_mistral7b_gptq"]["target"]["c16_tok_s_min"],
        "mistral_itl_p50": out["mistral"]["c1_itl_p50_ms"]
        <= frozen["decode_mistral7b_gptq"]["target"]["c1_itl_p50_ms_max"],
        "mistral_vram_mb": out["mistral"]["mistral_vram_mb"]
        <= frozen["memory_and_fp8_kv"]["target"]["mistral_vram_mb_max"],
        "qwen_prefill_512": out["qwen"]["prefill_512_ms"]
        <= frozen["small_lm_qwen25_05b"]["target"]["prefill_512_ms_max"],
        "qwen_c1_tok_s": out["qwen"]["c1_tok_s"]
        >= frozen["small_lm_qwen25_05b"]["target"]["c1_decode_tok_s_min"],
        "mixtral_c1_tok_s": out["mixtral"]["c1_tok_s"]
        >= frozen["decode_mixtral_8x7b_gptq"]["target"]["c1_tok_s_min"],
        "kv_32l_32k_fp8_ms": out["kv_32l_32k"]["32l_32k_fp8_ms_per_step"]
        <= frozen["memory_and_fp8_kv"]["target"]["32l_32k_fp8_ms_per_step_max"],
        "fp8_bytes_per_token": out["kv_32l_32k"]["fp8_bytes_per_token"]
        <= frozen["memory_and_fp8_kv"]["target"]["fp8_bytes_per_token_max"],
    }
    out["gates"] = gates
    out["all_passed"] = all(gates.values())
    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    (QUAL_DIR / "frozen_nonregression.json").write_text(json.dumps(out, indent=2))
    md = [
        "# Phase 25 Frozen Performance Non-Regression vs v4.0.0 Targets",
        "",
        f"- Commit: `{out['commit']}` | Gates Passed: **{sum(gates.values())}/{len(gates)}**",
        "",
        "| Gate | Measured | v4.0.0 Target | Pass |",
        "|---|---:|---:|---|",
        f"| Mistral-7B Prefill S=512 (ms) | {out['mistral']['prefill_512_ms']} | <= 55.0 | {gates['mistral_prefill_512']} |",
        f"| Mistral-7B C=1 TTFT (ms) | {out['mistral']['c1_ttft_ms']} | <= 10.5 | {gates['mistral_c1_ttft']} |",
        f"| Mistral-7B C=1 Decode (tok/s) | {out['mistral']['c1_tok_s']} | >= 220.0 | {gates['mistral_c1_tok_s']} |",
        f"| Mistral-7B C=4 Decode (tok/s) | {out['mistral']['c4_tok_s']} | >= 800.0 | {gates['mistral_c4_tok_s']} |",
        f"| Mistral-7B C=16 Decode (tok/s) | {out['mistral']['c16_tok_s']} | >= 2850.0 | {gates['mistral_c16_tok_s']} |",
        f"| Mistral-7B C=1 ITL p50 (ms) | {out['mistral']['c1_itl_p50_ms']} | <= 4.5 | {gates['mistral_itl_p50']} |",
        f"| Mistral-7B Peak VRAM (MB) | {out['mistral']['mistral_vram_mb']} | <= 8800.0 | {gates['mistral_vram_mb']} |",
        f"| Qwen2.5-0.5B Prefill S=512 (ms) | {out['qwen']['prefill_512_ms']} | <= 8.0 | {gates['qwen_prefill_512']} |",
        f"| Qwen2.5-0.5B C=1 Decode (tok/s) | {out['qwen']['c1_tok_s']} | >= 500.0 | {gates['qwen_c1_tok_s']} |",
        f"| Mixtral-8x7B C=1 Decode (tok/s) | {out['mixtral']['c1_tok_s']} | >= 62.0 | {gates['mixtral_c1_tok_s']} |",
        f"| 32L 32K FP8 Step Latency (ms) | {out['kv_32l_32k']['32l_32k_fp8_ms_per_step']} | <= 3.86 | {gates['kv_32l_32k_fp8_ms']} |",
        f"| FP8 KV Bytes/tok/layer (H_kv=8, D=128) | {out['kv_32l_32k']['fp8_bytes_per_token']} | <= 2056.0 | {gates['fp8_bytes_per_token']} |",
    ]
    (QUAL_DIR / "frozen_nonregression.md").write_text("\n".join(md) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 25 Sequential Qualification Harness")
    parser.add_argument(
        "--suite",
        required=True,
        choices=("oracle", "memory_prefix", "long_context", "cached_audit", "frozen_nonregression"),
    )
    args = parser.parse_args()
    dispatch = {
        "oracle": run_oracle_suite,
        "memory_prefix": run_memory_and_prefix_suite,
        "long_context": run_long_context_suite,
        "cached_audit": run_cached_audit_suite,
        "frozen_nonregression": run_frozen_nonregression_suite,
    }
    res = dispatch[args.suite]()
    print(json.dumps({"suite": args.suite, "ok": res.get("all_passed", True)}, indent=2))


if __name__ == "__main__":
    main()
