"""Phase 26 (`v4.2.0-candidate`) v4.0.0 Frozen Non-Regression Performance Spot-Check on RTX 5090."""

from __future__ import annotations

import gc
import json
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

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
MISTRAL_DIR = Path("/home/arrhat/models/mistral_7b_4bit")
MIXTRAL_DIR = Path("/var/tmp/arrhat_models/mixtral_8x7b_4bit")


class _HostSyncAudit(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.host_syncs: Counter[str] = Counter()

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        if name == "aten._local_scalar_dense.default":
            self.host_syncs[name] += 1
        return func(*args, **(kwargs or {}))


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _git_rev(spec: str) -> str:
    return subprocess.check_output(["git", "rev-parse", spec], cwd=ROOT, text=True).strip()


def run_spotcheck() -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.inference import InferenceEngine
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
    out: dict[str, Any] = {
        "commit": _git_rev("HEAD"),
        "cutile_forge_tree": _git_rev("HEAD:cutile_forge"),
    }

    # 1. Mistral-7B-4bit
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

    # 3. Llama-3.2-1B-Instruct sanity spot-check
    hf_l = AutoModelForCausalLM.from_pretrained(
        "unsloth/Llama-3.2-1B-Instruct", local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_l.eval()
    gl, wl = extract_hf_decoder_weights(hf_l, num_layers=None, device="cuda", dtype=torch.float16)
    del hf_l
    _clear_cuda()
    rt_l = NativeFP16DecoderRuntime(gl, wl, max_seq_len=512, kv_dtype="fp16", use_cuda_graph=True)
    _ = rt_l.generate(p64, max_new_tokens=64, sync_interval=32)
    l_pref_runs, l_dec_runs = [], []
    for _ in range(5):
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        _ = rt_l.prefill(torch.tensor([p512_q], device="cuda", dtype=torch.long))
        e_ev.record()
        torch.cuda.synchronize()
        l_pref_runs.append(float(s_ev.elapsed_time(e_ev)))
        _, stl = rt_l.generate(p64, max_new_tokens=64, sync_interval=32)
        l_dec_runs.append(float(stl["decode_tok_s"]))
    out["llama_3_2_1b"] = {
        "prefill_512_ms": round(float(statistics.median(l_pref_runs)), 3),
        "c1_tok_s": round(float(statistics.median(l_dec_runs)), 2),
        "graph_fallback_count": rt_l.graph_fallback_count,
    }
    del rt_l, wl, gl
    _clear_cuda()

    # 4. Mixtral-8x7B-GPTQ
    weights_mx = load_gptq_weights(MIXTRAL_DIR, device="cuda", pin_ddr5=False)
    model_mx = Mistral7B(
        weights=weights_mx, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False)
    )
    eng_mx = InferenceEngine(model_mx, use_cuda_graph=False)
    mx_runs = []
    _ = eng_mx.generate_ids(torch.tensor([p16], device="cuda"), max_new_tokens=8, temperature=0.0)
    for _ in range(3):
        t0 = time.perf_counter()
        _ = eng_mx.generate_ids(
            torch.tensor([p16], device="cuda"), max_new_tokens=64, temperature=0.0
        )
        torch.cuda.synchronize()
        mx_runs.append(64.0 / (time.perf_counter() - t0))

    _ = eng_mx.prefill(torch.tensor([p16], device="cuda"))
    step_tok = torch.tensor([[28725]], device="cuda")
    _ = eng_mx.decode_step(step_tok, pos=len(p16))
    with _HostSyncAudit() as aud_mx:
        _ = eng_mx.decode_step(step_tok, pos=len(p16) + 1)
    mx_syncs = int(aud_mx.host_syncs.get("aten._local_scalar_dense.default", 0))
    mx_sync_clean = False
    try:
        torch.cuda.set_sync_debug_mode("error")
        _ = eng_mx.decode_step(step_tok, pos=len(p16) + 2)
        mx_sync_clean = True
    except RuntimeError:
        mx_sync_clean = False
    finally:
        torch.cuda.set_sync_debug_mode("default")

    out["mixtral"] = {
        "c1_tok_s": round(float(statistics.median(mx_runs)), 2),
        "routing_host_syncs_per_step": mx_syncs,
        "cuda_sync_debug_error_clean": mx_sync_clean,
    }
    del eng_mx, model_mx, weights_mx
    _clear_cuda()

    # 5. 32L 32K FP8 FlashDecoding + bytes/token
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
        "mixtral_routing_host_syncs_per_step": out["mixtral"]["routing_host_syncs_per_step"]
        <= frozen["decode_mixtral_8x7b_gptq"]["target"]["routing_host_syncs_per_step_max"],
        "kv_32l_32k_fp8_ms": out["kv_32l_32k"]["32l_32k_fp8_ms_per_step"]
        <= frozen["memory_and_fp8_kv"]["target"]["32l_32k_fp8_ms_per_step_max"],
        "fp8_bytes_per_token": out["kv_32l_32k"]["fp8_bytes_per_token"]
        <= frozen["memory_and_fp8_kv"]["target"]["fp8_bytes_per_token_max"],
    }
    out["gates"] = gates
    out["all_passed"] = all(gates.values())
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "perf_spotcheck.json").write_text(json.dumps(out, indent=2) + "\n")
    md = [
        "# Phase 26 Performance Spot-Check vs v4.0.0 Frozen Targets (`v4.2.0-candidate`)",
        "",
        f"- Commit: `{out['commit']}` | `cutile_forge` tree: `{out['cutile_forge_tree']}` | Gates Passed: **{sum(gates.values())}/{len(gates)}**",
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
        f"| Mixtral-8x7B Routing Host Syncs / Step | {out['mixtral']['routing_host_syncs_per_step']} | <= 0 | {gates['mixtral_routing_host_syncs_per_step']} |",
        f"| 32L 32K FP8 Step Latency (ms) | {out['kv_32l_32k']['32l_32k_fp8_ms_per_step']} | <= 3.86 | {gates['kv_32l_32k_fp8_ms']} |",
        f"| FP8 KV Bytes/tok/layer (H_kv=8, D=128) | {out['kv_32l_32k']['fp8_bytes_per_token']} | <= 2056.0 | {gates['fp8_bytes_per_token']} |",
        "",
        f"Supplementary (`Llama-3.2-1B-Instruct` CUDA Graph C=1): `prefill_512_ms={out['llama_3_2_1b']['prefill_512_ms']}`, `c1_tok_s={out['llama_3_2_1b']['c1_tok_s']}`, `graph_fallback_count={out['llama_3_2_1b']['graph_fallback_count']}`.",
    ]
    (ART_DIR / "perf_spotcheck.md").write_text("\n".join(md) + "\n")
    print(
        json.dumps(
            {
                "all_passed": out["all_passed"],
                "gates_passed": f"{sum(gates.values())}/{len(gates)}",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run_spotcheck()
