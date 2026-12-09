"""Phase 29C failing repro suite for chunked prefill & decode-aware ContinuousBatchScheduler."""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/var/tmp/arrhat_models/hf_cache")

import httpx
import pytest
import torch
import torch.nn.functional as F
import uvicorn

from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
from cutile_forge.models.model_graph import (
    DenseTransformerBlock,
    LMHeadStage,
    TextEmbeddingStage,
    UnifiedModelGraph,
)
from cutile_forge.runtime.native_fp16_engine import (
    NativeFP16DecoderRuntime,
    cutile_embedding_lookup,
    cutile_rmsnorm,
)
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.app import create_app
from cutile_forge.server.model_manager import ModelLifecycleManager, ModelManifest
from cutile_forge.server.scheduler import ContinuousBatchScheduler

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT_PATH = REPO_ROOT / "phase29" / "workloads" / "heldout_prompts.json"
QWEN_REPO = "Qwen/Qwen2.5-0.5B"


def _make_small_fp16_graph(
    *, max_position_embeddings: int = 512, num_layers: int = 2
) -> tuple[UnifiedModelGraph, dict[str, Any]]:
    torch.manual_seed(29)
    d, inter, h_q, h_kv, head_dim, vocab = 128, 256, 4, 2, 32, 128
    blk = DenseTransformerBlock(
        hidden_size=d,
        intermediate_size=inter,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=head_dim,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        qkv_bias=False,
    )
    graph = UnifiedModelGraph(
        name="phase29c_small_fp16",
        family="llama3",
        modality="text",
        input_stage=TextEmbeddingStage(vocab_size=vocab, hidden_size=d),
        blocks=[blk for _ in range(num_layers)],
        output_stage=LMHeadStage(hidden_size=d, vocab_size=vocab, rms_norm_eps=1e-5),
        metadata={"hf_config": {"max_position_embeddings": max_position_embeddings}},
    )
    weights: dict[str, Any] = {
        "embed_tokens": torch.randn((vocab, d), device="cuda", dtype=torch.float16) * 0.05,
        "norm_w": torch.ones((d,), device="cuda", dtype=torch.float16),
        "lm_head": torch.randn((d, vocab), device="cuda", dtype=torch.float16) * 0.05,
        "blocks": [
            {
                "in_norm_w": torch.ones((d,), device="cuda", dtype=torch.float16),
                "post_norm_w": torch.ones((d,), device="cuda", dtype=torch.float16),
                "wq": torch.randn((d, h_q * head_dim), device="cuda", dtype=torch.float16) * 0.05,
                "wk": torch.randn((d, h_kv * head_dim), device="cuda", dtype=torch.float16) * 0.05,
                "wv": torch.randn((d, h_kv * head_dim), device="cuda", dtype=torch.float16) * 0.05,
                "wo": torch.randn((h_q * head_dim, d), device="cuda", dtype=torch.float16) * 0.05,
                "w_gate": torch.randn((d, inter), device="cuda", dtype=torch.float16) * 0.05,
                "w_up": torch.randn((d, inter), device="cuda", dtype=torch.float16) * 0.05,
                "w_down": torch.randn((inter, d), device="cuda", dtype=torch.float16) * 0.05,
            }
            for _ in range(num_layers)
        ],
    }
    return graph, weights


@pytest.fixture(scope="module")
def qwen25_components() -> tuple[Any, UnifiedModelGraph, dict[str, Any]]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Qwen2.5-0.5B Phase 29C tests")
    from transformers import AutoModelForCausalLM

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    mdl_cls: Any = AutoModelForCausalLM
    hf_m = mdl_cls.from_pretrained(QWEN_REPO, local_files_only=True, dtype=torch.float16).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()
    prompts = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))["prompts"]
    return prompts, graph, weights


def _run_sched(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 16,
    tenant_id: str = "tenant_29c",
    allow_prefix_reuse: bool = False,
) -> tuple[list[int], int]:
    async def _go() -> tuple[list[int], int]:
        req = sched.enqueue(
            prompt_ids,
            max_tokens=max_tokens,
            stream=False,
            tenant_id=tenant_id,
            allow_prefix_reuse=allow_prefix_reuse,
        )
        assert req.future is not None
        out = await asyncio.wait_for(req.future, timeout=30.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _capture_fp16_chunked_logits(
    rt: NativeFP16DecoderRuntime,
    pool: DynamicBlockPool,
    prompt_ids: list[int],
    chunk_size: int,
) -> torch.Tensor:
    pool.alloc_blocks("logits_chk", (len(prompt_ids) + 15) // 16, zero_init=False)
    rt.set_slot_block_table(0, pool.get_request_block_ids("logits_chk"))
    chunks = (
        [(0, prompt_ids)]
        if chunk_size <= 0
        else [(i, prompt_ids[i : i + chunk_size]) for i in range(0, len(prompt_ids), chunk_size)]
    )
    h_last: torch.Tensor | None = None
    slot_t = torch.tensor([0], device=rt.device, dtype=torch.long)
    for off, c_ids in chunks:
        inp = torch.tensor([c_ids], dtype=torch.long, device=rt.device)
        bt, wr = rt._build_prefill_pool_tensors([0], off, len(c_ids), False)
        h = cutile_embedding_lookup(inp.view(-1), rt._embed_w).view(len(c_ids), rt.hidden_size)
        for l_idx in range(rt.num_layers):
            h = rt._forward_prefill_layer(
                l_idx,
                h,
                pos_offset=off,
                seq_len=len(c_ids),
                batch_size=1,
                slot_indices=[0],
                slot_tensor=slot_t,
                read_only_kv=False,
                slot_block_tables=bt,
                write_slots_2d=wr,
            )
        h_last = h[-1:, :].contiguous()
    assert h_last is not None
    hn = cutile_rmsnorm(h_last, rt._norm_w, eps=rt.rms_norm_eps, unit_offset=rt.norm_unit_offset)
    logits = torch.matmul(hn.float(), rt._lm_head_rows.t().float()).view(-1).double().cpu()
    rt.clear_slot(0)
    pool.free_request_blocks("logits_chk", record_stream_event=False)
    return logits


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29c_1_scheduler_chunked_prefill_parity_24_50_64_256(
    qwen25_components: tuple[list[dict[str, Any]], UnifiedModelGraph, dict[str, Any]],
) -> None:
    """29C Repro 1: Chunked prefill [24, 50, 64, 256] matches unchunked across FP16/BF16/FP8."""
    all_prompts, graph, weights = qwen25_components
    cfg: Any = graph.blocks[0]
    subset = [all_prompts[0], all_prompts[2], all_prompts[3], all_prompts[4], all_prompts[5]]

    for kv_dtype in ("fp16", "bf16", "fp8_e4m3fn"):
        pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim),
            block_size=16,
            num_blocks=256,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        brc = BlockRadixPrefixCache(pool)
        rt: Any = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=2048,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=4,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        sched_base_cls: Any = ContinuousBatchScheduler
        sched_unchunked = sched_base_cls(
            rt,
            max_batch_size=4,
            batch_wait_ms=0.2,
            block_pool=pool,
            prefix_cache=None,
            enable_chunked_prefill=False,
        )
        try:
            baseline_outs: dict[str, list[int]] = {}
            fp16_ref_logits: dict[str, torch.Tensor] = {}
            for p in subset:
                pid = str(p["id"])
                p_ids = [int(x) for x in p["token_ids"]]
                out_u, _ = _run_sched(sched_unchunked, p_ids, max_tokens=16)
                baseline_outs[pid] = out_u
                if kv_dtype == "fp16":
                    fp16_ref_logits[pid] = _capture_fp16_chunked_logits(rt, pool, p_ids, 0)

            for cs in (24, 50, 64, 256):
                sched_chunked = sched_base_cls(
                    rt,
                    max_batch_size=4,
                    batch_wait_ms=0.2,
                    block_pool=pool,
                    prefix_cache=brc,
                    prefix_namespace_kwargs={"kv_dtype": kv_dtype},
                    enable_chunked_prefill=True,
                    prefill_chunk_size=cs,
                    max_num_batched_tokens=max(cs * 2, 128),
                )
                try:
                    for p in subset:
                        pid = str(p["id"])
                        p_ids = [int(x) for x in p["token_ids"]]
                        brc.clear()
                        before_chunks = int(sched_chunked.prefill_chunks_executed)
                        out_c, m_c = _run_sched(
                            sched_chunked,
                            p_ids,
                            max_tokens=16,
                            allow_prefix_reuse=False,
                        )
                        assert m_c == 0
                        exp_chunks = (len(p_ids) + cs - 1) // cs
                        assert (
                            int(sched_chunked.prefill_chunks_executed) - before_chunks == exp_chunks
                        )
                        assert (
                            out_c == baseline_outs[pid]
                        ), f"{kv_dtype} {pid} chunk_size={cs} mismatched unchunked"
                        if kv_dtype == "fp16":
                            l_c = _capture_fp16_chunked_logits(rt, pool, p_ids, cs)
                            cos = float(
                                F.cosine_similarity(l_c, fp16_ref_logits[pid], dim=0).item()
                            )
                            max_diff = float((l_c - fp16_ref_logits[pid]).abs().max().item())
                            assert cos >= 0.9999 and max_diff <= 0.05

                    # Verify warm prefix hit + chunked suffix AND read-only exact-block hit on cs=24, 256
                    if kv_dtype == "fp16" and cs in (24, 256):
                        p_1056 = [int(x) for x in subset[-1]["token_ids"]]
                        brc.clear()
                        _ = _run_sched(
                            sched_chunked,
                            p_1056[:1040] + [(p_1056[1040] + 7) % 151640],
                            max_tokens=4,
                            allow_prefix_reuse=True,
                        )
                        c0 = pool.kv_copy_count
                        out_w, m_w = _run_sched(
                            sched_chunked,
                            p_1056,
                            max_tokens=16,
                            allow_prefix_reuse=True,
                        )
                        assert m_w == 1040
                        assert out_w == baseline_outs[str(subset[-1]["id"])]
                        assert pool.kv_copy_count - c0 == 0

                        p_256 = [int(x) for x in subset[2]["token_ids"]]
                        brc.clear()
                        _ = _run_sched(sched_chunked, p_256, max_tokens=4, allow_prefix_reuse=True)
                        out_ro, m_ro = _run_sched(
                            sched_chunked, p_256, max_tokens=16, allow_prefix_reuse=True
                        )
                        assert m_ro == 256
                        assert out_ro == baseline_outs[str(subset[2]["id"])]
                finally:
                    sched_chunked.close(timeout_s=2.0)
            assert pool.available_blocks_count() == pool.total_blocks
        finally:
            sched_unchunked.close(timeout_s=2.0)
            del rt, pool
            torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29c_2_decode_first_interleaving_and_zero_cudagraph_fallback(
    qwen25_components: tuple[list[dict[str, Any]], UnifiedModelGraph, dict[str, Any]],
) -> None:
    """29C Repro 2: Active decodes step between chunks of 2048-tok prefill with 0 graph fallbacks."""
    all_prompts, graph, weights = qwen25_components
    cfg: Any = graph.blocks[0]
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=512,
        kv_dtype="fp16",
        device="cuda",
    )
    rt: Any = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=4096,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=True,
        max_batch_size=8,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    ws = rt._get_or_create_workspace(8)
    for cb in rt.context_buckets:
        if cb <= 4096:
            rt._capture_full_step_graph(ws, cb)

    sched_cls: Any = ContinuousBatchScheduler
    sched = sched_cls(
        rt,
        max_batch_size=8,
        batch_wait_ms=0.5,
        block_pool=pool,
        prefix_cache=None,
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )
    try:
        p_short = [int(x) for x in all_prompts[0]["token_ids"]]
        p_long = [int(x) for x in all_prompts[6]["token_ids"]]  # 2048 tokens

        async def _concurrent() -> None:
            dec_reqs = [
                sched.enqueue(p_short, max_tokens=48, stream=True, allow_prefix_reuse=False)
                for _ in range(3)
            ]
            # Wait until all 3 decodes have finished prefill and entered active decode
            for dr in dec_reqs:
                assert dr.queue is not None
                first = await asyncio.wait_for(dr.queue.get(), timeout=15.0)
                assert isinstance(first, int)
            long_req = sched.enqueue(p_long, max_tokens=8, stream=False, allow_prefix_reuse=False)
            assert long_req.future is not None
            long_out = await asyncio.wait_for(long_req.future, timeout=30.0)
            assert len(long_out) == 8
            for dr in dec_reqs:
                assert dr.queue is not None
                cnt = 1
                while True:
                    tok = await asyncio.wait_for(dr.queue.get(), timeout=15.0)
                    if tok is None:
                        break
                    assert isinstance(tok, int)
                    cnt += 1
                assert cnt == 48

        asyncio.run(_concurrent())
        assert sched.prefill_chunks_executed >= 8
        assert sched.decode_first_interleaves >= 4
        assert rt.graph_fallback_count == 0
        assert pool.available_blocks_count() == pool.total_blocks
    finally:
        sched.close(timeout_s=2.0)
        del rt, pool
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29c_3_http_serving_decode_itl_non_starvation_and_telemetry() -> None:
    """29C Repro 3: HTTP SSE active-decode ITL p99 <= 20 ms under 2048-tok prefill + metrics."""
    mgr = ModelLifecycleManager(vram_budget_mb=24576.0, target="sm_120", batch_wait_ms=1.0)
    manifest_cls: Any = ModelManifest
    manifest = manifest_cls(
        model_id="qwen25-05b-p29c",
        model_path=QWEN_REPO,
        revision="main",
        runtime_kind="native_fp16",
        max_seq_len=4096,
        max_batch_size=16,
        use_cuda_graph=True,
        kv_dtype="fp16",
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )
    entry = mgr.load_model(manifest)
    create_app_fn: Any = create_app
    app = create_app_fn(
        model_manager=mgr,
        model_id=manifest.model_id,
        tenant_api_keys={"sk-29c": "tenant_29c"},
        enable_chunked_prefill=True,
        prefill_chunk_size=256,
        max_num_batched_tokens=512,
    )
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.01)
    base_url = f"http://127.0.0.1:{port}"

    try:
        short_prompt = "Summarize GPU scheduling in one concise paragraph."
        long_prompt = "Repeat carefully: " + ("memory bandwidth latency kernel " * 490)

        async def _drive() -> tuple[list[float], dict[str, Any], str]:
            async with httpx.AsyncClient(
                base_url=base_url,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=0),
                timeout=60.0,
            ) as cli:

                async def _stream_req(prompt: str, max_tok: int) -> list[float]:
                    tok_times: list[float] = []
                    async with cli.stream(
                        "POST",
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer sk-29c", "Connection": "close"},
                        json={
                            "model": "qwen25-05b-p29c",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tok,
                            "temperature": 0.0,
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            s = line[6:].strip()
                            if s == "[DONE]":
                                break
                            obj = json.loads(s)
                            ch = obj.get("choices") or []
                            if ch and (ch[0].get("delta") or {}).get("content") is not None:
                                tok_times.append(time.perf_counter())
                    return tok_times

                # Warmup once
                _ = await _stream_req("Warmup prompt one two three.", 8)

                short_tasks = [asyncio.create_task(_stream_req(short_prompt, 64)) for _ in range(4)]
                await asyncio.sleep(0.025)
                long_tasks = [asyncio.create_task(_stream_req(long_prompt, 12)) for _ in range(2)]
                short_times = await asyncio.gather(*short_tasks)
                _ = await asyncio.gather(*long_tasks)

                metrics = (await cli.get("/metrics")).json()
                prom = (await cli.get("/metrics/prometheus")).text
            itls = sorted(
                (ts[i] - ts[i - 1]) * 1000.0 for ts in short_times for i in range(1, len(ts))
            )
            return itls, metrics, prom

        itls, metrics, prom = asyncio.run(_drive())
        itl_p99 = _percentile(itls, 99.0)
        assert itl_p99 <= 20.0, f"Pooled active-decode ITL p99={itl_p99:.2f} ms > 20.0 ms"
        assert entry.runtime.graph_fallback_count == 0
        assert metrics["chunked_prefill_enabled"] is True
        assert metrics["prefill_chunks_executed"] >= 8
        assert metrics["decode_first_interleaves"] > 0
        assert "cutile_forge_prefill_chunks_executed" in prom
    finally:
        srv.should_exit = True
        th.join(timeout=3.0)
        mgr.drain_and_unload("qwen25-05b-p29c", timeout_s=5.0)
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29c_4_fairness_forward_progress_and_mid_chunk_cancel_cleanup() -> None:
    """29C Repro 4: Budget forward-progress floor & mid-prefill cancel leave 0 leaked/polluted blocks."""
    graph, weights = _make_small_fp16_graph(max_position_embeddings=512, num_layers=2)
    cfg: Any = graph.blocks[0]
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=64,
        kv_dtype="fp16",
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    rt: Any = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=512,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=False,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )

    # Part A: Forward-progress floor when active decode slots >= max_num_batched_tokens
    sched_cls: Any = ContinuousBatchScheduler
    sched_a = sched_cls(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=None,
        enable_chunked_prefill=True,
        prefill_chunk_size=64,
        max_num_batched_tokens=2,
    )
    try:

        async def _part_a() -> float:
            d1 = sched_a.enqueue([1, 2, 3, 4], max_tokens=40, stream=True)
            d2 = sched_a.enqueue([5, 6, 7, 8], max_tokens=40, stream=True)
            assert d1.queue is not None and d2.queue is not None
            await asyncio.wait_for(d1.queue.get(), timeout=5.0)
            await asyncio.wait_for(d2.queue.get(), timeout=5.0)

            long_p = [(i % 100) + 10 for i in range(192)]
            r_queued = sched_a.enqueue(long_p, max_tokens=4, stream=False)
            assert r_queued.future is not None
            out = await asyncio.wait_for(r_queued.future, timeout=10.0)
            assert len(out) == 4
            assert r_queued._first_token_at is not None
            q_wait_ms = (r_queued._first_token_at - r_queued.enqueued_at) * 1000.0
            for d in (d1, d2):
                assert d.queue is not None
                while (await asyncio.wait_for(d.queue.get(), timeout=10.0)) is not None:
                    pass
            return q_wait_ms

        qwait = asyncio.run(_part_a())
        assert qwait <= 2000.0
        assert pool.available_blocks_count() == pool.total_blocks
    finally:
        sched_a.close(timeout_s=2.0)

    # Part B: Cancellation right after chunk 1 must release blocks cleanly & never cache partial blocks
    sched_b = sched_cls(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"kv_dtype": "fp16"},
        enable_chunked_prefill=True,
        prefill_chunk_size=32,
        max_num_batched_tokens=64,
    )
    orig_prefill = rt.prefill_into_slots
    cancel_target: list[Any] = [None]
    enqueued_evt = threading.Event()
    chunks_seen = [0]

    def _cancel_after_chunk1(*args: Any, **kwargs: Any) -> Any:
        out = orig_prefill(*args, **kwargs)
        chunks_seen[0] += 1
        if chunks_seen[0] == 1:
            enqueued_evt.wait(timeout=2.0)
            if cancel_target[0] is not None:
                cancel_target[0].cancel_event.set()
        return out

    rt.prefill_into_slots = _cancel_after_chunk1
    pool_ref = pool
    try:

        async def _part_b() -> None:
            p_cancel = [(i % 90) + 5 for i in range(128)]
            req = sched_b.enqueue(
                p_cancel,
                max_tokens=8,
                stream=False,
                tenant_id="tenant_cancel",
                allow_prefix_reuse=True,
            )
            cancel_target[0] = req
            enqueued_evt.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if (
                    chunks_seen[0] >= 1
                    and sched_b.active_count == 0
                    and pool_ref.available_blocks_count() == pool_ref.total_blocks
                ):
                    break
                await asyncio.sleep(0.01)

        asyncio.run(_part_b())
        assert chunks_seen[0] == 1
        assert pool_ref.available_blocks_count() == pool_ref.total_blocks
        assert brc.active_cached_blocks == 0
        assert sched_b.active_count == 0
        assert sched_b.free_count == sched_b.max_batch_size
    finally:
        rt.prefill_into_slots = orig_prefill
        sched_b.close(timeout_s=2.0)
        torch.cuda.empty_cache()
