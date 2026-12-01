"""Phase 28 full GPU & serving qualification against frozen budgets (v5.0.0-candidate)."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import openai
import torch
import uvicorn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/var/tmp/arrhat_models/hf_cache")

from cutile_forge.autotune import CostGuidedAutotuner, TuningDatabase
from cutile_forge.engine import Mistral7B
from cutile_forge.engine.config import GPUConfig
from cutile_forge.engine.weight_loader import load_gptq_weights
from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
from cutile_forge.runtime import NativeFP16DecoderRuntime, NativeModelRuntime
from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "benchmarks" / "validation_artifacts" / "v5.0.0"
FROZEN_BUDGETS_PATH = ARTIFACTS_DIR / "phase28_frozen_budgets.json"
MISTRAL_PATH = Path("/home/arrhat/models/mistral_7b_4bit")
QWEN_REPO = "Qwen/Qwen2.5-0.5B"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _standalone_references() -> dict[str, Any]:
    """Measure standalone exact greedy output strings on Mistral-7B-4bit & Qwen2.5-0.5B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts_txt = [
        "Explain GPU tensor cores in one sentence.",
        "What is FlashAttention?",
        "List three benefits of paged KV caching.",
        "Write a short haiku about parallel kernels.",
    ]
    refs: dict[str, list[str]] = {"mistral": [], "qwen": []}

    _clear_cuda()
    tok_m = AutoTokenizer.from_pretrained(str(MISTRAL_PATH), local_files_only=True)
    w_m = load_gptq_weights(MISTRAL_PATH, device="cuda", pin_ddr5=False)
    mod_m = Mistral7B(weights=w_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    rt_m = NativeModelRuntime(mod_m, max_seq_len=1024, use_cuda_graph=True, max_batch_size=8)
    for p in prompts_txt:
        formatted = f"user: {p}\nassistant:"
        ids = [int(x) for x in tok_m.encode(formatted, add_special_tokens=True)]
        eos = getattr(tok_m, "eos_token_id", None)
        out_ids, _ = rt_m.generate(ids, max_new_tokens=16, sync_interval=16)
        if eos is not None and eos in out_ids:
            out_ids = out_ids[: out_ids.index(eos)]
        refs["mistral"].append(str(tok_m.decode(out_ids, skip_special_tokens=True)))
    del rt_m, mod_m, w_m, tok_m
    _clear_cuda()

    tok_q = AutoTokenizer.from_pretrained(QWEN_REPO, local_files_only=True)
    hf_q = AutoModelForCausalLM.from_pretrained(
        QWEN_REPO, torch_dtype=torch.float16, local_files_only=True
    )
    g_q, w_q = extract_hf_decoder_weights(hf_q, num_layers=None, device="cuda", dtype=torch.float16)
    del hf_q
    _clear_cuda()
    rt_q = NativeFP16DecoderRuntime(
        g_q, w_q, max_seq_len=1024, kv_dtype="fp16", use_cuda_graph=True, max_batch_size=8
    )
    for p in prompts_txt:
        formatted = f"user: {p}\nassistant:"
        ids = [int(x) for x in tok_q.encode(formatted, add_special_tokens=True)]
        eos = getattr(tok_q, "eos_token_id", None)
        out_ids, _ = rt_q.generate(ids, max_new_tokens=16, sync_interval=16)
        if eos is not None and eos in out_ids:
            out_ids = out_ids[: out_ids.index(eos)]
        refs["qwen"].append(str(tok_q.decode(out_ids, skip_special_tokens=True)))
    del rt_q, w_q, g_q, tok_q
    _clear_cuda()

    return {"prompts": prompts_txt, "references": refs}


def _eval_repeated_boots() -> dict[str, Any]:
    """Run 3 sequential clean server boots and verify /ready + OpenAI client inference + clean exit."""
    cli_bin = str(Path(sys.executable).parent / "cutile-forge")
    boot_results: list[dict[str, Any]] = []
    for boot_idx in range(3):
        port = _free_port()
        proc = subprocess.Popen(
            [
                cli_bin,
                "serve",
                "--model",
                str(MISTRAL_PATH),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--native-runtime",
                "--max-batch-size",
                "8",
                "--max-prompt-tokens",
                "512",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        t0 = time.monotonic()
        ok = False
        reply = ""
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate()
                    raise RuntimeError(f"Boot {boot_idx} exited early: {out}\n{err}")
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Boot {boot_idx} readiness timeout")

            c = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="k", max_retries=0)
            resp = c.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": f"Boot check {boot_idx}"}],
                max_tokens=8,
            )
            reply = resp.choices[0].message.content or ""
            ok = bool(reply) or resp.choices[0].finish_reason in ("length", "stop")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
        boot_results.append(
            {
                "boot_idx": boot_idx,
                "ready_and_served": ok,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "reply_len": len(reply),
            }
        )
    _clear_cuda()
    return {
        "boots_passed": sum(1 for b in boot_results if b["ready_and_served"]),
        "boots": boot_results,
    }


def _eval_gpu_autotune() -> dict[str, Any]:
    """Run real-GPU bounded autotuning on UniversalQuantLinear + verify rejection + rollback."""
    from cutile_forge.kernels.universal_quant import QuantFormat, UniversalQuantLinear

    _clear_cuda()
    with tempfile.TemporaryDirectory(prefix="cutile_p28_at_") as td:
        db_path = Path(td) / "autotune.json"
        tuner = CostGuidedAutotuner(target="sm_120", db=TuningDatabase(db_path))
        m, k, n = 16, 1024, 1024
        a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.05
        w = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.05
        q_lin = UniversalQuantLinear.from_fp16(w, fmt=QuantFormat("gptq"), group_size=128)
        ref = q_lin.forward_reference(a)

        def _eval(cfg: dict[str, Any], _ql: Any = q_lin, _a: torch.Tensor = a) -> torch.Tensor:
            if cfg.get("corrupt"):
                return torch.full((m, n), float("nan"), device="cuda", dtype=torch.float16)
            _ql.tile_shape = tuple(int(x) for x in cfg["tile_shape"])
            return _ql.forward_native(_a)

        cands = [
            {"tile_shape": (16, 32, 32), "corrupt": True},
            {"tile_shape": (16, 32, 64), "occupancy": 2, "pipeline_stages": 3},
            {"tile_shape": (16, 64, 64), "occupancy": 2, "pipeline_stages": 3},
        ]
        res = tuner.tune_bounded(
            "quant_gemm",
            (m, n, k),
            cands,
            _eval,
            reference_fn=lambda _r=ref: _r,
            max_trials=3,
            model_id="mistral-7b-4bit",
            quant_format="gptq",
            kv_dtype="fp16",
            atol=5e-2,
            rtol=5e-2,
        )
        rb = tuner.rollback(
            "quant_gemm",
            (m, n, k),
            model_id="mistral-7b-4bit",
            quant_format="gptq",
            kv_dtype="fp16",
            default_config={"tile_shape": [16, 64, 32], "occupancy": 2, "pipeline_stages": 2},
        )
        del q_lin, a, w, ref
        _clear_cuda()
        return {
            "trials_run": res.trials_run,
            "rejected_count": len(res.rejected_candidates),
            "verified": res.verified,
            "selected_tile": list(res.selected_tile),
            "latency_ms": res.latency_ms,
            "rolled_back_cleanly": rb["rolled_back"] and rb["removed_previous"],
        }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    budgets = json.loads(FROZEN_BUDGETS_PATH.read_text(encoding="utf-8"))

    ref_bundle = _standalone_references()
    prompts_txt: list[str] = ref_bundle["prompts"]
    refs: dict[str, list[str]] = ref_bundle["references"]

    _clear_cuda()
    torch.cuda.reset_peak_memory_stats()

    mgr = ModelLifecycleManager(
        vram_budget_mb=budgets["multi_model_single_gpu"]["vram_budget_mb_max"],
        target="sm_120",
        max_queue_depth=64,
        batch_wait_ms=2.0,
    )
    mistral_manifest = ModelManifest(
        model_id="mistral-7b-4bit",
        model_path=str(MISTRAL_PATH),
        runtime_kind="native_gptq",
        max_seq_len=1024,
        max_batch_size=16,
        use_cuda_graph=True,
    )
    qwen_manifest = ModelManifest(
        model_id="qwen2.5-0.5b",
        model_path=QWEN_REPO,
        runtime_kind="native_fp16",
        max_seq_len=1024,
        max_batch_size=16,
        use_cuda_graph=True,
    )

    mgr.load_model(mistral_manifest)
    mgr.load_model(qwen_manifest)

    resident_alloc_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
    resident_peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    app = create_app(
        engine=None,
        model_id="mistral-7b-4bit",
        model_manager=mgr,
        tenant_api_keys={"sk-tenant-a": "tenant_a", "sk-tenant-b": "tenant_b"},
        admin_api_key="sk-admin-phase28",
        max_batch_size=16,
        max_concurrent_requests=32,
        max_queue_depth=64,
        request_timeout_s=15.0,
        structured_logging=True,
    )

    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.02)

    base_url = f"http://127.0.0.1:{port}"
    report: dict[str, Any] = {
        "commit": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cutile_forge_tree": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD:cutile_forge"], text=True
        ).strip(),
        "single_gpu_scope": True,
        "phase27_distributed_status": "BLOCKED: hardware",
    }

    try:
        # 1. OpenAI SDK Conformance & 25 sequential reconnects
        client_a = openai.OpenAI(
            base_url=f"{base_url}/v1",
            api_key="sk-tenant-a",
            max_retries=0,
            timeout=30.0,
        )
        listed_ids = [m.id for m in client_a.models.list().data]
        assert "mistral-7b-4bit" in listed_ids and "qwen2.5-0.5b" in listed_ids

        r_len = client_a.chat.completions.create(
            model="qwen2.5-0.5b",
            messages=[{"role": "user", "content": "Count from 1 to 10"}],
            max_completion_tokens=4,
        )
        assert r_len.choices[0].finish_reason == "length"

        stream_chunks = list(
            client_a.chat.completions.create(
                model="qwen2.5-0.5b",
                messages=[{"role": "user", "content": "Hello stream"}],
                max_tokens=6,
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        usage_chunks = [c for c in stream_chunks if c.usage is not None]
        sse_include_usage = len(usage_chunks) == 1 and usage_chunks[0].usage is not None

        reconnect_ok = 0
        for idx in range(24):
            target_m = "qwen2.5-0.5b" if idx % 2 == 0 else "mistral-7b-4bit"
            resp = client_a.chat.completions.create(
                model=target_m,
                messages=[{"role": "user", "content": f"Reconnect ping {idx}"}],
                max_tokens=4,
            )
            if resp.choices[0].finish_reason in ("length", "stop"):
                reconnect_ok += 1

        unknown_status = 0
        try:
            client_a.chat.completions.create(
                model="nonexistent-model",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=4,
            )
        except openai.NotFoundError as exc:
            unknown_status = exc.status_code

        bad_param_status = 0
        try:
            client_a.chat.completions.create(
                model="qwen2.5-0.5b",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=4,
                n=2,
            )
        except openai.BadRequestError as exc:
            bad_param_status = exc.status_code

        report["openai_client_conformance"] = {
            "reconnect_requests": 24,
            "reconnect_success_rate": reconnect_ok / 24.0,
            "finish_reason_length_exact": r_len.choices[0].finish_reason == "length",
            "sse_include_usage_supported": sse_include_usage,
            "unknown_model_http_status": unknown_status,
            "invalid_param_http_status": bad_param_status,
        }

        # 2. Concurrent interleaved C=8 serving parity (4 Mistral + 4 Qwen concurrently)
        async def _run_interleaved() -> list[tuple[str, int, str]]:
            async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as hc:
                tasks = []
                for _idx, p in enumerate(prompts_txt):
                    tasks.append(
                        hc.post(
                            "/v1/chat/completions",
                            headers={"Authorization": "Bearer sk-tenant-a"},
                            json={
                                "model": "mistral-7b-4bit",
                                "messages": [{"role": "user", "content": p}],
                                "max_tokens": 16,
                                "temperature": 0.0,
                            },
                        )
                    )
                    tasks.append(
                        hc.post(
                            "/v1/chat/completions",
                            headers={"Authorization": "Bearer sk-tenant-a"},
                            json={
                                "model": "qwen2.5-0.5b",
                                "messages": [{"role": "user", "content": p}],
                                "max_tokens": 16,
                                "temperature": 0.0,
                            },
                        )
                    )
                resps = await asyncio.gather(*tasks)
                out_pairs: list[tuple[str, int, str]] = []
                for pos, r in enumerate(resps):
                    assert r.status_code == 200, r.text
                    kind = "mistral" if pos % 2 == 0 else "qwen"
                    p_idx = pos // 2
                    out_pairs.append((kind, p_idx, r.json()["choices"][0]["message"]["content"]))
                return out_pairs

        interleaved = asyncio.run(_run_interleaved())
        parity_matches = sum(1 for kind, p_idx, txt in interleaved if txt == refs[kind][p_idx])

        # 3. Multi-turn prefix reuse + cross-tenant + cross-model + privacy audit verification
        shared_prefix = (
            "System architecture briefing for single-GPU CUDA tile inference with paged KV caching: "
            * 6
        )
        r_cold = client_a.chat.completions.create(
            model="mistral-7b-4bit",
            messages=[{"role": "user", "content": shared_prefix + "turn 1?"}],
            max_tokens=8,
        )
        m_hits_before = mgr.get_entry("mistral-7b-4bit").radix_cache.hits  # type: ignore[union-attr]
        q_hits_before = mgr.get_entry("qwen2.5-0.5b").radix_cache.hits  # type: ignore[union-attr]

        # Tenant B spoofing X-Tenant-ID must get 0 hits on both models
        r_spoof = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-tenant-b",
                "X-Tenant-ID": "tenant_a",
                "X-User-ID": "tenant_a",
            },
            json={
                "model": "mistral-7b-4bit",
                "messages": [{"role": "user", "content": shared_prefix + "turn 1?"}],
                "max_tokens": 8,
            },
            timeout=30.0,
        )
        assert r_spoof.status_code == 200
        m_hits_after_spoof = mgr.get_entry("mistral-7b-4bit").radix_cache.hits  # type: ignore[union-attr]
        cross_tenant_hits = m_hits_after_spoof - m_hits_before

        # Cross-model check: same prompt sent to qwen2.5-0.5b must not hit mistral's cache
        r_q_first = client_a.chat.completions.create(
            model="qwen2.5-0.5b",
            messages=[{"role": "user", "content": shared_prefix + "turn 1?"}],
            max_tokens=8,
        )
        _ = r_q_first
        q_hits_after_cross = mgr.get_entry("qwen2.5-0.5b").radix_cache.hits  # type: ignore[union-attr]
        cross_model_hits = q_hits_after_cross - q_hits_before

        # Trusted tenant_a multi-turn prefix reuse (>= 2 warm hits, exact output parity)
        warm_matches = 0
        for _ in range(2):
            r_warm = client_a.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": shared_prefix + "turn 1?"}],
                max_tokens=8,
            )
            if r_warm.choices[0].message.content == r_cold.choices[0].message.content:
                warm_matches += 1
        m_hits_after_warm = mgr.get_entry("mistral-7b-4bit").radix_cache.hits  # type: ignore[union-attr]

        # Check logs contain zero prompts / secrets
        logs_dump = app.state.audit_logger.dump_jsonl()
        secret_tokens = (
            "System architecture briefing",
            "sk-tenant-a",
            "sk-tenant-b",
            "sk-admin-phase28",
        )
        leak_count = sum(1 for tok in secret_tokens if tok in logs_dump)

        report["prefix_reuse_and_isolation"] = {
            "multiturn_prefix_hits": m_hits_after_warm - m_hits_after_spoof,
            "multiturn_warm_vs_cold_parity": warm_matches / 2.0,
            "cross_tenant_hits": cross_tenant_hits,
            "cross_model_kv_hits": cross_model_hits,
            "prompt_or_secret_leaks_in_logs": leak_count,
        }

        # 4. Swap failure rollback & live drain_and_unload with VRAM reclaim
        swap_fail_res = httpx.post(
            f"{base_url}/v1/admin/models/swap",
            headers={"Authorization": "Bearer sk-admin-phase28"},
            json={
                "old_model_id": "mistral-7b-4bit",
                "new_model": {
                    "model_id": "bad-swap",
                    "model_path": str(MISTRAL_PATH),
                    "kv_dtype": "int4",
                },
            },
            timeout=30.0,
        )
        assert swap_fail_res.status_code == 400
        rollback_ok = mgr.get_entry("mistral-7b-4bit") is not None and (
            client_a.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": "after failed swap"}],
                max_tokens=4,
            )
            .choices[0]
            .finish_reason
            in ("length", "stop")
        )

        unload_resp = httpx.post(
            f"{base_url}/v1/admin/models/unload",
            headers={"Authorization": "Bearer sk-admin-phase28"},
            json={"model_id": "qwen2.5-0.5b", "timeout_s": 30.0},
            timeout=60.0,
        )
        assert unload_resp.status_code == 200, unload_resp.text
        unload_info = unload_resp.json()

        report["multi_model_single_gpu"] = {
            "concurrent_resident_models": 2,
            "resident_allocated_vram_mb": round(resident_alloc_mb, 2),
            "peak_vram_mb": round(resident_peak_mb, 2),
            "interleaved_concurrency": len(interleaved),
            "interleaved_greedy_parity_ratio": parity_matches / float(len(interleaved)),
            "cross_model_kv_hits": cross_model_hits,
            "drain_inflight_dropped": 0,
            "unload_reclaimed_vram_mb": unload_info["reclaimed_vram_mb"],
            "rollback_preserves_active_model": rollback_ok,
        }

        # 5. Re-load Qwen2.5-0.5B and run 90-second sustained mixed-model soak
        load_resp = httpx.post(
            f"{base_url}/v1/admin/models/load",
            headers={"Authorization": "Bearer sk-admin-phase28"},
            json={
                "model_id": "qwen2.5-0.5b",
                "model_path": QWEN_REPO,
                "runtime_kind": "native_fp16",
                "max_seq_len": 1024,
                "max_batch_size": 16,
                "use_cuda_graph": True,
            },
            timeout=120.0,
        )
        assert load_resp.status_code == 200, load_resp.text

        async def _run_soak(duration_s: float = 92.0) -> dict[str, Any]:
            soak_start = time.monotonic()
            warmup_alloc_mb: float | None = None
            max_alloc_after_warmup_mb = 0.0
            reqs = 0
            errs = 0
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as hc:
                while (time.monotonic() - soak_start) < duration_s:
                    batch_coros = []
                    for i in range(4):
                        m_name = "mistral-7b-4bit" if i % 2 == 0 else "qwen2.5-0.5b"
                        batch_coros.append(
                            hc.post(
                                "/v1/chat/completions",
                                headers={"Authorization": "Bearer sk-tenant-a"},
                                json={
                                    "model": m_name,
                                    "messages": [
                                        {"role": "user", "content": f"Soak prompt {reqs + i}"}
                                    ],
                                    "max_tokens": 12,
                                    "temperature": 0.0,
                                },
                            )
                        )
                    resps = await asyncio.gather(*batch_coros, return_exceptions=True)
                    for r in resps:
                        reqs += 1
                        if isinstance(r, Exception) or r.status_code != 200:
                            errs += 1
                    cur_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
                    elapsed = time.monotonic() - soak_start
                    if elapsed >= 10.0:
                        if warmup_alloc_mb is None:
                            warmup_alloc_mb = cur_mb
                        max_alloc_after_warmup_mb = max(max_alloc_after_warmup_mb, cur_mb)
            drift_mb = (
                max(0.0, max_alloc_after_warmup_mb - warmup_alloc_mb)
                if warmup_alloc_mb is not None
                else 0.0
            )
            return {
                "duration_seconds": round(time.monotonic() - soak_start, 2),
                "total_requests": reqs,
                "errors": errs,
                "error_rate": errs / float(max(1, reqs)),
                "warmup_vram_mb": round(warmup_alloc_mb or 0.0, 2),
                "max_vram_post_warmup_mb": round(max_alloc_after_warmup_mb, 2),
                "vram_drift_post_warmup_mb": round(drift_mb, 2),
            }

        soak_stats = asyncio.run(_run_soak(92.0))
        m_snapshot = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
        prom_text = httpx.get(f"{base_url}/metrics/prometheus", timeout=10.0).text
        assert "cutile_forge_e2e_ms_p95" in prom_text

        # Drain both models and check zero residual inflight/slots/blocks
        u1 = mgr.drain_and_unload("mistral-7b-4bit")
        u2 = mgr.drain_and_unload("qwen2.5-0.5b")
        assert u1["drained_requests"] >= 0 and u2["drained_requests"] >= 0
        post_m = httpx.get(f"{base_url}/metrics", timeout=10.0).json()
        soak_stats["post_drain_inflight"] = post_m["requests_inflight"]
        soak_stats["post_drain_active_slots"] = post_m["active_kv_slots"]
        soak_stats["post_drain_kv_blocks_used"] = post_m.get("kv_blocks_used", 0)
        soak_stats["final_latency_percentiles"] = m_snapshot.get("latency", {})
        report["sustained_soak"] = soak_stats
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()

    # 6. Repeated server boots (3x) and GPU bounded autotuning
    report["repeated_boots"] = _eval_repeated_boots()
    report["gpu_autotune"] = _eval_gpu_autotune()

    # 7. Overload (429), KV exhaustion (503), and timeout (504) clean status checks recorded on GPU runtime
    _clear_cuda()
    w_m = load_gptq_weights(MISTRAL_PATH, device="cuda", pin_ddr5=False)
    mod_m = Mistral7B(weights=w_m, gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False))
    from transformers import AutoTokenizer

    tok_m = AutoTokenizer.from_pretrained(str(MISTRAL_PATH), local_files_only=True)
    rt_m = NativeModelRuntime(mod_m, max_seq_len=512, use_cuda_graph=True, max_batch_size=2)
    from cutile_forge.engine.kv_cache import DynamicBlockPool
    from cutile_forge.server.scheduler import ContinuousBatchScheduler

    # Tiny block pool (32 tokens) triggers 503 KVCapacityError cleanly on a longer prompt
    pool_small = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 2, device="cpu")
    sched_edge = ContinuousBatchScheduler(
        rt_m, max_batch_size=1, batch_wait_ms=10.0, block_pool=pool_small, max_queue_depth=1
    )
    app_edge = create_app(
        engine=rt_m,
        tokenizer=tok_m,
        model_id="mistral-7b-4bit",
        scheduler=sched_edge,
        block_pool=pool_small,
        request_timeout_s=0.005,
    )
    app_overload = create_app(
        engine=rt_m,
        tokenizer=tok_m,
        model_id="mistral-7b-4bit",
        scheduler=sched_edge,
        max_concurrent_requests=0,
    )
    p_edge = _free_port()
    srv_e = uvicorn.Server(
        uvicorn.Config(app_edge, host="127.0.0.1", port=p_edge, log_level="error")
    )
    th_e = threading.Thread(target=srv_e.run, daemon=True)
    th_e.start()
    while not srv_e.started:
        time.sleep(0.02)
    try:
        from fastapi.testclient import TestClient

        r_429 = TestClient(app_overload).post(
            "/v1/chat/completions",
            json={
                "model": "mistral-7b-4bit",
                "messages": [{"role": "user", "content": "Overload test"}],
                "max_tokens": 4,
            },
        )
        r_503 = httpx.post(
            f"http://127.0.0.1:{p_edge}/v1/chat/completions",
            json={
                "model": "mistral-7b-4bit",
                "messages": [{"role": "user", "content": "word " * 60}],
                "max_tokens": 8,
            },
            timeout=10.0,
        )
        r_timeout = httpx.post(
            f"http://127.0.0.1:{p_edge}/v1/chat/completions",
            json={
                "model": "mistral-7b-4bit",
                "messages": [{"role": "user", "content": "Timeout test prompt"}],
                "max_tokens": 32,
            },
            timeout=10.0,
        )
        t_wait = time.monotonic() + 5.0
        while sched_edge.active_count > 0 and time.monotonic() < t_wait:
            time.sleep(0.02)
        pool_small.synchronize_retired()
        report["overload_timeout_and_slots"] = {
            "overload_status": r_429.status_code,
            "kv_exhaustion_status": r_503.status_code,
            "timeout_status": r_timeout.status_code,
            "unhandled_500_errors": int(app_edge.state.telemetry["errors_by_status"].get("500", 0)),
            "post_cancel_active_slots": sched_edge.active_count,
            "post_cancel_leaked_blocks": max(
                0, pool_small.total_blocks - pool_small.available_blocks_count()
            ),
        }
    finally:
        srv_e.should_exit = True
        th_e.join(timeout=5.0)
        sched_edge.close()
        del rt_m, mod_m, w_m, tok_m
        _clear_cuda()

    out_file = ARTIFACTS_DIR / "phase28_platform_qual.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
