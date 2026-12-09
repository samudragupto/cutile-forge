"""Phase 29D Audit & Baseline: GQA decode attention audit and KV-bytes-read baseline (zero kernel edits)."""

from __future__ import annotations

import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from cutile_forge.server import ModelLifecycleManager, ModelManifest

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "phase29" / "29d_eval"
T_0975_DF6 = 2.44691185


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _summarize(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean_v = sum(vals) / float(n)
    sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / float(max(1, n - 1)))
    se_v = sd_v / math.sqrt(float(n))
    half = T_0975_DF6 * se_v
    cv_pct = (sd_v / mean_v * 100.0) if abs(mean_v) > 1e-12 else 0.0
    s_vals = sorted(vals)
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "sd": round(sd_v, 4),
        "cv_pct": round(cv_pct, 4),
        "median": round(s_vals[n // 2], 4),
        "min": round(s_vals[0], 4),
        "max": round(s_vals[-1], 4),
        "ci95_low": round(mean_v - half, 4),
        "ci95_high": round(mean_v + half, 4),
    }


def _check_ncu_status() -> dict[str, str]:
    try:
        proc = subprocess.run(
            [
                "ncu",
                "--metrics",
                "dram__bytes_read.sum",
                "--launch-count",
                "1",
                "/home/arrhat/cutile-forge/.venv/bin/python",
                "-c",
                "import torch; a=torch.randn(16,16,device='cuda'); (a@a).sum().item()",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "ERR_NVGPUCTRPERM" in combined:
            return {
                "status": "BLOCKED_ERR_NVGPUCTRPERM",
                "detail": "Non-root user lacks NVIDIA GPU Performance Counter permission (ERR_NVGPUCTRPERM); hardware DRAM profiler counters unavailable.",
            }
        if proc.returncode == 0:
            return {"status": "AVAILABLE", "detail": combined.strip()[-400:]}
        return {"status": f"UNAVAILABLE_RC_{proc.returncode}", "detail": combined.strip()[-400:]}
    except Exception as exc:
        return {"status": "UNAVAILABLE_EXCEPTION", "detail": str(exc)}


def _scan_local_checkpoints() -> list[dict[str, Any]]:
    bases = [
        Path("/home/arrhat/models"),
        Path("/var/tmp/arrhat_models/hf_cache/hub"),
        Path("/var/tmp/arrhat_models"),
    ]
    cfgs: list[Path] = []
    for base in bases:
        if not base.exists():
            continue
        for p in sorted(base.rglob("config.json")):
            if "cutile_forge" in str(p):
                continue
            if "snapshots" in str(p) or p.parent.parent in (
                Path("/home/arrhat/models"),
                Path("/var/tmp/arrhat_models"),
            ):
                cfgs.append(p)

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for cfg_p in cfgs:
        try:
            c = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        tc = c.get("text_config", c)
        hq = tc.get("num_attention_heads")
        hkv = tc.get("num_key_value_heads") or hq
        hs = tc.get("hidden_size")
        hd = tc.get("head_dim") or ((hs // hq) if (hs and hq) else None)
        nl = tc.get("num_hidden_layers")
        sw = tc.get("sliding_window")
        mt = c.get("model_type")
        if not hq or not nl or not hd:
            continue
        name = cfg_p.parent.name if "snapshots" not in str(cfg_p) else cfg_p.parents[2].name
        if name in seen:
            continue
        seen.add(name)
        g = int(hq) // int(hkv)
        # Analytic KV bytes per decode step at S_kv=2048, FP16 (2B/elem), 2 tensors (K & V)
        unique_b1_2048 = int(nl) * 1 * int(hkv) * 2048 * 2 * int(hd) * 2
        issued_b1_2048 = unique_b1_2048 * g
        unique_b16_2048 = unique_b1_2048 * 16
        issued_b16_2048 = issued_b1_2048 * 16
        rows.append(
            {
                "checkpoint_name": name,
                "config_path": str(cfg_p),
                "model_type": mt,
                "num_layers": int(nl),
                "num_attention_heads": int(hq),
                "num_key_value_heads": int(hkv),
                "gqa_ratio": g,
                "head_dim": int(hd),
                "sliding_window": int(sw) if sw else None,
                "decode_kernel": "attention_gqa_decode_pos_kernel (grid=(1, B*H_q, 1))",
                "kv_load_policy": (
                    "1 load/KV head (MHA G=1)"
                    if g == 1
                    else f"ONCE PER QUERY HEAD ({g}x redundant KV loads)"
                ),
                "mma_q_row_utilization_pct": 6.25,
                "analytic_unique_kv_mb_b1_s2048": round(unique_b1_2048 / (1024.0 * 1024.0), 3),
                "analytic_issued_kv_mb_b1_s2048": round(issued_b1_2048 / (1024.0 * 1024.0), 3),
                "analytic_unique_kv_mb_b16_s2048": round(unique_b16_2048 / (1024.0 * 1024.0), 3),
                "analytic_issued_kv_mb_b16_s2048": round(issued_b16_2048 / (1024.0 * 1024.0), 3),
            }
        )
    return rows


def _measure_checkpoint_baseline(
    spec: dict[str, Any],
    batch_sizes: list[int],
    kv_lens: list[int],
    n_runs: int = 7,
) -> dict[str, Any]:
    mgr = ModelLifecycleManager(vram_budget_mb=28000.0)
    max_b = max(batch_sizes)
    manifest = ModelManifest(
        model_id=spec["model_id"],
        model_path=spec["model_path"],
        runtime_kind=spec["runtime_kind"],
        max_batch_size=max_b,
        max_seq_len=2048,
        kv_dtype="fp16",
        use_cuda_graph=True,
        enable_prefix_cache=False,
        enable_chunked_prefill=False,
        extra={"num_kv_blocks": max_b * 130},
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
    gqa_ratio = h_q // h_kv

    results: list[dict[str, Any]] = []
    try:
        # Allocate paged KV blocks cleanly for `max_b` slots up to `2048` tokens
        blks_per_slot = 130
        bt_rows: list[torch.Tensor] = []
        for s in range(max_b):
            rk = f"audit_slot_{s}"
            bids = pool.alloc_blocks(rk, blks_per_slot, zero_init=False)
            rt.set_slot_block_table(s, bids)
            bt_rows.append(torch.tensor(bids, dtype=torch.int32, device=rt.device))
        bt_all = torch.stack(bt_rows, dim=0)

        for bsz in batch_sizes:
            sids = list(range(bsz))
            toks = [100 + i for i in range(bsz)]
            q_dummy = torch.randn((bsz, h_q, 1, head_dim), dtype=torch.float16, device=rt.device)
            o_dummy = torch.empty_like(q_dummy)
            bt_sub = bt_all[:bsz]

            for s_kv in kv_lens:
                cur_pos = s_kv - 1
                pos_buf = torch.full((bsz,), cur_pos, dtype=torch.int32, device=rt.device)
                bucket_len = 1024 if s_kv <= 1024 else 2048
                if s_kv > 2048:
                    bucket_len = 4096

                # 1. Isolated fused_attention_gqa_decode_pos microbenchmark across all L layers
                for l_idx in range(num_layers):
                    fused_attention_gqa_decode_pos(
                        q_dummy,
                        pool.k_pools[l_idx],
                        pool.v_pools[l_idx],
                        pos_buf,
                        max_kv_len=bucket_len,
                        out=o_dummy,
                        dynamic_loop=True,
                        sliding_window=sliding_window,
                        block_table=bt_sub,
                        block_size=block_size,
                        shared_pool=True,
                    )
                torch.cuda.synchronize()

                attn_ms_runs: list[float] = []
                n_reps = 30
                for _ in range(n_runs):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(n_reps):
                        for l_idx in range(num_layers):
                            fused_attention_gqa_decode_pos(
                                q_dummy,
                                pool.k_pools[l_idx],
                                pool.v_pools[l_idx],
                                pos_buf,
                                max_kv_len=bucket_len,
                                out=o_dummy,
                                dynamic_loop=True,
                                sliding_window=sliding_window,
                                block_table=bt_sub,
                                block_size=block_size,
                                shared_pool=True,
                            )
                    ev1.record()
                    torch.cuda.synchronize()
                    attn_ms_runs.append(float(ev0.elapsed_time(ev1)) / float(n_reps))

                eff_s_kv = min(s_kv, sliding_window) if sliding_window > 0 else s_kv
                unique_kv_bytes = num_layers * bsz * h_kv * eff_s_kv * 2 * head_dim * 2
                issued_kv_bytes = unique_kv_bytes * gqa_ratio
                mean_attn_s = (sum(attn_ms_runs) / len(attn_ms_runs)) / 1000.0
                unique_bw_gbps = (unique_kv_bytes / 1e9) / mean_attn_s
                issued_bw_gbps = (issued_kv_bytes / 1e9) / mean_attn_s

                # 2. End-to-end CUDA-graphed decode_slots_step throughput (32 steps x N=7 runs)
                e2e_tps_runs: list[float] = []
                e2e_ms_runs: list[float] = []
                n_steps = 32
                for step_i in range(4):
                    _ = rt.decode_slots_step(sids, toks, [cur_pos] * bsz, sync_inputs=(step_i == 0))
                torch.cuda.synchronize()
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    for step_i in range(n_steps):
                        _ = rt.decode_slots_step(
                            sids, toks, [cur_pos] * bsz, sync_inputs=(step_i == 0)
                        )
                    torch.cuda.synchronize()
                    dt_s = time.perf_counter() - t0
                    e2e_ms_runs.append((dt_s * 1000.0) / float(n_steps))
                    e2e_tps_runs.append((bsz * n_steps) / dt_s)

                attn_sum = _summarize(attn_ms_runs)
                tps_sum = _summarize(e2e_tps_runs)
                step_sum = _summarize(e2e_ms_runs)
                attn_share_pct = round(attn_sum["mean"] / step_sum["mean"] * 100.0, 2)
                results.append(
                    {
                        "batch_size": bsz,
                        "s_kv": s_kv,
                        "effective_window_kv_len": eff_s_kv,
                        "analytic_unique_kv_bytes": unique_kv_bytes,
                        "analytic_issued_kv_bytes": issued_kv_bytes,
                        "analytic_unique_kv_mb": round(unique_kv_bytes / (1024.0 * 1024.0), 4),
                        "analytic_issued_kv_mb": round(issued_kv_bytes / (1024.0 * 1024.0), 4),
                        "kv_redundancy_factor": gqa_ratio,
                        "attn_kernel_ms": attn_sum,
                        "effective_unique_kv_bw_gbps": round(unique_bw_gbps, 2),
                        "issued_kv_bw_gbps": round(issued_bw_gbps, 2),
                        "e2e_decode_step_ms": step_sum,
                        "e2e_decode_tok_s": tps_sum,
                        "attn_share_of_decode_step_pct": attn_share_pct,
                    }
                )
        for s in range(max_b):
            pool.free_request_blocks(f"audit_slot_{s}", record_stream_event=False)
    finally:
        mgr.close_all()
        del entry, rt, mgr
        _clear_cuda()

    return {
        "model_id": spec["model_id"],
        "runtime_kind": spec["runtime_kind"],
        "num_layers": num_layers,
        "num_attention_heads": h_q,
        "num_key_value_heads": h_kv,
        "gqa_ratio": gqa_ratio,
        "head_dim": head_dim,
        "sliding_window": sliding_window,
        "measurements": results,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ncu_status = _check_ncu_status()
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    method = {
        "ncu_hardware_counter": ncu_status,
        "analytic_derivation": (
            "Per decode step across L layers, attention_gqa_decode_pos_kernel launches grid=(1, B*H_q, 1) "
            "where each CTA indexes bh_kv = bh_q // gqa_ratio and independently issues ct.load/ct.gather "
            "for all K and V tiles in [start_tile, loop_tiles). Thus logical KV bytes requested by CTAs "
            "equal L * B * H_q * S_kv * 2 * D * elem_bytes (gqa_ratio x unique KV size L * B * H_kv * S_kv * 2 * D * elem_bytes), "
            "and each bq=16 MMA tile holds 1 active query vector (6.25% row utilization)."
        ),
        "empirical_protocol": (
            "Real checkpoints loaded sequentially on RTX 5090; N=7 independent trials after CUDA Graph "
            "warmup reporting Student-t (df=6) 95% CIs for both isolated L-layer fused_attention_gqa_decode_pos "
            "and full CUDA-graphed decode_slots_step throughput at B in [1, 8, 16, 32] and S_kv in [512, 2048]."
        ),
    }

    inventory = _scan_local_checkpoints()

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

    baselines: list[dict[str, Any]] = []
    for sp in specs:
        print(f"Measuring baseline for {sp['model_id']}...")
        try:
            rec = _measure_checkpoint_baseline(sp, sp["batch_sizes"], sp["kv_lens"], n_runs=7)
            rec["status"] = "MEASURED"
            baselines.append(rec)
        except Exception as exc:
            baselines.append(
                {
                    "model_id": sp["model_id"],
                    "status": f"ERROR: {type(exc).__name__}: {exc}",
                }
            )

    payload = {
        "phase": "phase29d_audit_and_baseline",
        "head_commit_sha": head_sha,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "measurement_method": method,
        "checkpoint_inventory": inventory,
        "empirical_decode_baselines": baselines,
    }
    out_path = OUT_DIR / "29d_gqa_audit_baseline.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote:", out_path)
    for b in baselines:
        print(f"=== {b['model_id']} ({b['status']}) ===")
        for m in b.get("measurements", []):
            print(
                f"  B={m['batch_size']:2d} S={m['s_kv']:4d} | uniq={m['analytic_unique_kv_mb']:6.2f}MB "
                f"issued={m['analytic_issued_kv_mb']:7.2f}MB ({m['kv_redundancy_factor']}x) | "
                f"attn={m['attn_kernel_ms']['mean']:6.3f}ms ({m['attn_share_of_decode_step_pct']:5.1f}% of step) | "
                f"uniqBW={m['effective_unique_kv_bw_gbps']:6.1f}GB/s issuedBW={m['issued_kv_bw_gbps']:7.1f}GB/s | "
                f"e2e={m['e2e_decode_tok_s']['mean']:7.1f} tok/s"
            )


if __name__ == "__main__":
    main()
