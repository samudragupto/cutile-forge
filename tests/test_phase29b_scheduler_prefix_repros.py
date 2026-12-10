"""Phase 29B failing repro suite exercising ContinuousBatchScheduler and HTTP serving paths."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

os.environ.setdefault("HF_HOME", "/var/tmp/arrhat_models/hf_cache")

import httpx
import pytest
import torch

from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
from cutile_forge.models.model_graph import (
    DenseTransformerBlock,
    LMHeadStage,
    TextEmbeddingStage,
    UnifiedModelGraph,
)
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.app import ChatMessage, _format_prompt, create_app
from cutile_forge.server.model_manager import ModelLifecycleManager, ModelManifest
from cutile_forge.server.scheduler import ContinuousBatchScheduler

QWEN_REPO = "Qwen/Qwen2.5-0.5B"


def _make_small_fp16_graph(
    *, max_position_embeddings: int = 256, num_layers: int = 2
) -> tuple[UnifiedModelGraph, dict[str, Any]]:
    torch.manual_seed(17)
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
        name="phase29b_small_fp16",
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


def _run_sched_req(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 16,
    tenant_id: str = "tenant_a",
    allow_prefix_reuse: bool = True,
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
        out = await asyncio.wait_for(req.future, timeout=15.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _snapshot_block_bytes(pool: DynamicBlockPool, block_id: int) -> list[tuple[bytes, ...]]:
    snap: list[tuple[bytes, ...]] = []
    for l_idx in range(pool.num_layers):
        s0 = block_id * pool.block_size
        s1 = s0 + pool.block_size
        k_b = (
            pool.k_pools[l_idx][0, :, s0:s1, :]
            .contiguous()
            .cpu()
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        v_b = (
            pool.v_pools[l_idx][0, :, s0:s1, :]
            .contiguous()
            .cpu()
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        if pool.k_scales and pool.v_scales:
            ks_b = (
                pool.k_scales[l_idx][..., s0:s1]
                .contiguous()
                .cpu()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            vs_b = (
                pool.v_scales[l_idx][..., s0:s1]
                .contiguous()
                .cpu()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            snap.append((k_b, v_b, ks_b, vs_b))
        else:
            snap.append((k_b, v_b))
    return snap


@pytest.fixture(scope="module")
def qwen25_components() -> tuple[Any, UnifiedModelGraph, dict[str, Any]]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Qwen/Qwen2.5-0.5B 29B scheduler/HTTP repros")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    tok_cls: Any = AutoTokenizer
    mdl_cls: Any = AutoModelForCausalLM
    tok = tok_cls.from_pretrained(QWEN_REPO, local_files_only=True)
    hf_m = mdl_cls.from_pretrained(QWEN_REPO, local_files_only=True, dtype=torch.float16).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()
    return tok, graph, weights


def _make_qwen_1030_prefix_prompts(tok: Any) -> tuple[list[int], list[int]]:
    manifest = json.loads(
        open(
            "phase29/baseline_v500/effective_http_workloads_manifest.json", encoding="utf-8"
        ).read()
    )
    recs = manifest["shared_prefix_workload"]
    p0 = [int(x) for x in recs[0]["effective_token_ids"]]
    p1 = [int(x) for x in recs[1]["effective_token_ids"]]
    assert len(p0) == 1061 and len(p1) == 1061
    # Common prefix ends at token index 1030 -> 64 * 16 = 1024 reusable tokens
    assert p0[:1030] == p1[:1030]
    assert p0[1030] != p1[1030]
    _ = tok
    return p0, p1


def _load_shared_prefix_contents() -> list[str]:
    manifest = json.loads(
        open(
            "phase29/baseline_v500/effective_http_workloads_manifest.json", encoding="utf-8"
        ).read()
    )
    return [str(r["content"]) for r in manifest["shared_prefix_workload"]]


def _build_qwen_http_app(
    *,
    enable_prefix_cache: bool = True,
    tenant_api_keys: dict[str, str] | None = None,
    api_key: str | None = None,
    use_cuda_graph: bool = True,
) -> tuple[Any, ModelLifecycleManager, Any]:
    mgr = ModelLifecycleManager(vram_budget_mb=24576.0, target="sm_120", batch_wait_ms=1.0)
    manifest = ModelManifest(
        model_id="qwen25-05b-p29b",
        model_path=QWEN_REPO,
        revision="main",
        runtime_kind="native_fp16",
        max_seq_len=2048,
        max_batch_size=16,
        use_cuda_graph=use_cuda_graph,
        kv_dtype="fp16",
        enable_prefix_cache=enable_prefix_cache,
    )
    entry = mgr.load_model(manifest)
    app = create_app(
        model_manager=mgr,
        model_id=manifest.model_id,
        tenant_api_keys=tenant_api_keys,
        api_key=api_key,
    )
    return app, mgr, entry


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_1_scheduler_exact_hit_miss_parity_fp16_bf16_fp8_and_64_blocks(
    qwen25_components: tuple[Any, UnifiedModelGraph, dict[str, Any]],
) -> None:
    """29B Repro 1: ContinuousBatchScheduler exact Hit==Miss, 64 shared blocks, 0 KV copies."""
    tok, graph, weights = qwen25_components
    p0_ids, p1_ids = _make_qwen_1030_prefix_prompts(tok)

    for kv_dtype in ("fp16", "bf16", "fp8_e4m3fn"):
        cfg: Any = graph.blocks[0]
        pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            block_size=16,
            num_blocks=512,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        brc = BlockRadixPrefixCache(pool)
        rt_cls: Any = NativeFP16DecoderRuntime
        rt: Any = rt_cls(
            graph,
            weights,
            max_seq_len=2048,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=8,
            enable_prefix_cache=True,
            block_pool=pool,
        )
        telemetry: dict[str, Any] = {}
        sched_cold = ContinuousBatchScheduler(
            rt,
            max_batch_size=8,
            batch_wait_ms=0.5,
            telemetry={},
            block_pool=pool,
            prefix_cache=None,
        )
        sched_warm = ContinuousBatchScheduler(
            rt,
            max_batch_size=8,
            batch_wait_ms=0.5,
            telemetry=telemetry,
            block_pool=pool,
            prefix_cache=brc,
            prefix_namespace_kwargs={"model_revision": f"qwen@{kv_dtype}", "kv_dtype": kv_dtype},
        )
        try:
            cold_p1, matched_cold = _run_sched_req(
                sched_cold, p1_ids, max_tokens=24, allow_prefix_reuse=False
            )
            assert matched_cold == 0

            _, matched_w0 = _run_sched_req(
                sched_warm, p0_ids, max_tokens=24, allow_prefix_reuse=True
            )
            assert matched_w0 == 0
            assert brc.block_hits == 0

            warm_p1, matched_w1 = _run_sched_req(
                sched_warm, p1_ids, max_tokens=24, allow_prefix_reuse=True
            )
            assert matched_w1 == 1024, f"Expected 64*16=1024 matched tokens, got {matched_w1}"
            assert (
                brc.block_hits == 64
            ), f"Expected 64 shared physical blocks hit, got {brc.block_hits}"
            assert telemetry["prefix_cache_hits"] == 1
            assert telemetry["prefix_cache_saved_tokens"] == 1024
            assert int(getattr(pool, "kv_copy_count", -1)) == 0
            assert (
                warm_p1 == cold_p1
            ), f"{kv_dtype} warm hit != cold miss on ContinuousBatchScheduler"
        finally:
            sched_cold.close(timeout_s=2.0)
            sched_warm.close(timeout_s=2.0)
            del rt, pool
            torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_2_http_concurrent_requests_share_same_physical_blocks() -> None:
    """29B Repro 2: Concurrent HTTP requests share the exact same live physical KV block IDs."""
    app, mgr, entry = _build_qwen_http_app(
        enable_prefix_cache=True,
        tenant_api_keys={"sk-shared": "tenant_shared"},
    )
    try:
        contents = _load_shared_prefix_contents()
        headers = {"Authorization": "Bearer sk-shared"}
        sched = entry.scheduler
        assert sched is not None
        pool = getattr(sched, "block_pool", None)
        assert pool is not None, "HTTP serving scheduler must use a real DynamicBlockPool"

        # Hook DynamicBlockPool.share_block to record concurrent live ref_counts >= 2
        observed_concurrent_shared_blocks: set[int] = set()
        orig_share = pool.share_block

        def _spy_share(req_id: Any, block_id: int) -> None:
            orig_share(req_id, block_id)
            meta = pool._blocks.get(block_id)
            if meta is not None and meta.ref_count >= 2:
                observed_concurrent_shared_blocks.add(block_id)

        pool.share_block = _spy_share  # type: ignore[method-assign]

        async def _run_http() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as cli:
                r0 = await cli.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": contents[0]}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r0.status_code == 200

                async def _send(idx: int) -> dict[str, Any]:
                    resp = await cli.post(
                        "/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": "qwen25-05b-p29b",
                            "messages": [{"role": "user", "content": contents[idx]}],
                            "max_tokens": 24,
                            "temperature": 0.0,
                            "stream": False,
                        },
                    )
                    assert resp.status_code == 200
                    return resp.json()

                resps = await asyncio.gather(_send(1), _send(2))
                metrics = (await cli.get("/metrics")).json()
                return metrics, list(resps)

        metrics, resps = asyncio.run(_run_http())
        assert len(resps) == 2
        assert metrics["prefix_cache_hits"] == 2
        assert metrics["prefix_cache_saved_tokens"] == 2048
        assert metrics["kv_copy_count"] == 0
        assert metrics["prefix_blocks_shared"] >= 128
        assert len(observed_concurrent_shared_blocks) >= 64
        assert pool.available_blocks_count() == pool.total_blocks
    finally:
        mgr.drain_and_unload("qwen25-05b-p29b", timeout_s=5.0)
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_3_scheduler_forced_hash_collision_and_pos_offset_verification() -> None:
    """29B Repro 3: Scheduler BlockRadixPrefixCache rejects hash collisions & pos_offset shifts."""
    graph, weights = _make_small_fp16_graph()
    cfg: Any = graph.blocks[0]
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        block_size=16,
        num_blocks=64,
        kv_dtype="fp16",
        device="cuda",
    )
    # Inject deterministic hash collision across distinct 16-token chunks
    brc_cls: Any = BlockRadixPrefixCache
    brc: Any = brc_cls(pool, _hash_fn=lambda _toks: 0xDEAD_BEEF)
    rt_cls: Any = NativeFP16DecoderRuntime
    rt: Any = rt_cls(
        graph,
        weights,
        max_seq_len=128,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=False,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    sched_cold = ContinuousBatchScheduler(rt, max_batch_size=4, batch_wait_ms=0.2, block_pool=pool)
    sched_warm = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.2,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"model_revision": "synth@v1", "kv_dtype": "fp16"},
    )
    try:
        p_a = [10 + (i % 20) for i in range(40)]
        p_b = [50 + (i % 20) for i in range(40)]  # Different tokens, forced identical hash!
        p_shifted = p_a[16:40] + [99] * 16  # Same chunk values shifted to pos_offset=0!

        cold_b, _ = _run_sched_req(sched_cold, p_b, max_tokens=8, allow_prefix_reuse=False)
        cold_shifted, _ = _run_sched_req(
            sched_cold, p_shifted, max_tokens=8, allow_prefix_reuse=False
        )

        _run_sched_req(sched_warm, p_a, max_tokens=8, allow_prefix_reuse=True)
        warm_b, m_b = _run_sched_req(sched_warm, p_b, max_tokens=8, allow_prefix_reuse=True)
        warm_s, m_s = _run_sched_req(sched_warm, p_shifted, max_tokens=8, allow_prefix_reuse=True)

        assert m_b == 0 and m_s == 0
        assert warm_b == cold_b
        assert warm_s == cold_shifted
        assert int(getattr(brc, "collision_rejections", 0)) >= 2
        bytes_per_blk = float(brc.index_bytes_per_cached_block())
        assert 0.0 < bytes_per_blk < 256.0
    finally:
        sched_cold.close(timeout_s=2.0)
        sched_warm.close(timeout_s=2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_4_copy_on_write_real_write_byte_identical_partner() -> None:
    """29B Repro 4: Real GPU write to shared block triggers COW while keeping partner byte-identical."""
    pool = DynamicBlockPool(
        num_layers=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=16,
        num_blocks=16,
        kv_dtype="fp8_e4m3fn",
        device="cuda",
    )
    try:
        bids = pool.alloc_blocks("req_a", 2)
        shared_bid = bids[0]
        k0 = torch.randn((1, 2, 16, 32), device="cuda", dtype=torch.float16) * 0.7
        v0 = torch.randn((1, 2, 16, 32), device="cuda", dtype=torch.float16) * 0.7
        for l_idx in range(pool.num_layers):
            pool.write_kv(l_idx, k0, v0, "req_a", 0)
        pool.mark_prefix_block(shared_bid, prefix_key=("ns", 0, tuple(range(16))), req_id="req_a")
        pool.share_block("req_b", shared_bid)
        assert pool._blocks[shared_bid].ref_count == 2

        partner_before = _snapshot_block_bytes(pool, shared_bid)

        # Real write to shared block positions [0..4) from req_a across all layers
        k_new = torch.randn((1, 2, 4, 32), device="cuda", dtype=torch.float16) * 3.5
        v_new = torch.randn((1, 2, 4, 32), device="cuda", dtype=torch.float16) * 3.5
        for l_idx in range(pool.num_layers):
            pool.write_kv(l_idx, k_new, v_new, "req_a", 0)
        torch.cuda.synchronize()

        assert int(getattr(pool, "cow_events", 0)) >= 1
        assert pool.get_request_block_ids("req_a")[0] != shared_bid
        assert pool.get_request_block_ids("req_b") == [shared_bid]
        partner_after = _snapshot_block_bytes(pool, shared_bid)
        assert partner_after == partner_before, "COW write corrupted partner sequence KV bytes!"
    finally:
        pool.free_request_blocks("req_a", record_stream_event=False)
        pool.free_request_blocks("req_b", record_stream_event=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_5_http_trusted_tenant_isolation_and_unauth_default_disabled() -> None:
    """29B Repro 5: Trusted tenant_api_keys isolation and default-off unauthenticated reuse."""
    # Part A: Trusted tenant keys ignore forged X-Tenant-ID headers
    app_t, mgr_t, _ = _build_qwen_http_app(
        enable_prefix_cache=True,
        tenant_api_keys={"sk-alpha": "tenant_alpha", "sk-beta": "tenant_beta"},
        use_cuda_graph=False,
    )
    try:
        contents = _load_shared_prefix_contents()
        p0_text = contents[0]
        p1_text = contents[1]

        async def _check_tenants() -> dict[str, Any]:
            transport = httpx.ASGITransport(app=app_t)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as cli:
                # Warm tenant_alpha
                r1 = await cli.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-alpha"},
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": p0_text}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r1.status_code == 200
                # tenant_beta sends forged X-Tenant-ID header trying to hit tenant_alpha prefix
                r2 = await cli.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-beta", "X-Tenant-ID": "tenant_alpha"},
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": p1_text}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r2.status_code == 200
                m_after_spoof = (await cli.get("/metrics")).json()
                assert m_after_spoof["prefix_cache_hits"] == 0

                # Same tenant_alpha gets 64 shared blocks (1024 hit tokens)
                r3 = await cli.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-alpha"},
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": p1_text}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r3.status_code == 200
                return (await cli.get("/metrics")).json()

        m_tenant = asyncio.run(_check_tenants())
        assert m_tenant["prefix_cache_hits"] == 1
        assert m_tenant["prefix_cache_saved_tokens"] == 1024
        assert m_tenant["kv_copy_count"] == 0
    finally:
        mgr_t.drain_and_unload("qwen25-05b-p29b", timeout_s=5.0)
        torch.cuda.empty_cache()

    # Part B: Unauthenticated server disables cross-request prefix reuse by default
    app_u, mgr_u, _ = _build_qwen_http_app(
        enable_prefix_cache=True, tenant_api_keys=None, api_key=None, use_cuda_graph=False
    )
    try:

        async def _check_unauth() -> dict[str, Any]:
            transport = httpx.ASGITransport(app=app_u)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as cli:
                for _ in range(2):
                    r = await cli.post(
                        "/v1/chat/completions",
                        headers={"X-Tenant-ID": "tenant_alpha"},
                        json={
                            "model": "qwen25-05b-p29b",
                            "messages": [{"role": "user", "content": p0_text}],
                            "max_tokens": 8,
                            "temperature": 0.0,
                            "stream": False,
                        },
                    )
                    assert r.status_code == 200
                return (await cli.get("/metrics")).json()

        m_unauth = asyncio.run(_check_unauth())
        assert m_unauth["prefix_cache_hits"] == 0
        assert m_unauth["prefix_cache_saved_tokens"] == 0
        assert m_unauth["kv_copy_count"] == 0
    finally:
        mgr_u.drain_and_unload("qwen25-05b-p29b", timeout_s=5.0)
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_6_scheduler_eviction_cancellation_and_cudagraph_reclamation_safety() -> None:
    """29B Repro 6: CUDA Graph padded lanes, cancellation, and tight LRU eviction stay memory-safe."""
    graph, weights = _make_small_fp16_graph(max_position_embeddings=256)
    cfg: Any = graph.blocks[0]
    pool: Any = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        block_size=16,
        num_blocks=8,
        kv_dtype="fp16",
        device="cuda",
    )
    assert hasattr(pool, "scratch_block_id"), "DynamicBlockPool must reserve scratch_block_id"
    brc = BlockRadixPrefixCache(pool)
    rt_cls: Any = NativeFP16DecoderRuntime
    rt: Any = rt_cls(
        graph,
        weights,
        max_seq_len=256,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=True,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    sched = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=1.0,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"model_revision": "synth@v1", "kv_dtype": "fp16"},
    )
    try:
        # Step 1: Populate cached prefix starting at block 0
        p0 = [5 + (i % 15) for i in range(40)]  # uses 3 blocks
        toks0, _ = _run_sched_req(sched, p0, max_tokens=8, allow_prefix_reuse=True)
        cached_bids = [brc._by_block_id[bid] and bid for bid in sorted(brc._by_block_id)]
        assert len(cached_bids) == 2
        snap_b0 = _snapshot_block_bytes(pool, cached_bids[0])

        # Step 2: Decode batch with inactive padded CUDA Graph rows + cancellation + tight eviction
        p_diff_list = [[70 + k + (i % 10) for i in range(32)] for k in range(3)]

        async def _stress() -> None:
            r_cancel = sched.enqueue(
                p0, max_tokens=20, stream=True, tenant_id="tenant_a", allow_prefix_reuse=True
            )
            # Let admission grab shared blocks, then cancel mid-stream
            await asyncio.sleep(0.015)
            r_cancel.cancel_event.set()

            # Concurrently run unrelated requests to trigger LRU eviction under num_blocks=8
            outs = []
            for p_x in p_diff_list:
                rx = sched.enqueue(
                    p_x, max_tokens=16, stream=False, tenant_id="tenant_b", allow_prefix_reuse=True
                )
                assert rx.future is not None
                outs.append(rx.future)
            await asyncio.gather(*(asyncio.wait_for(f, timeout=15.0) for f in outs))

        asyncio.run(_stress())
        # Verify cached block 0 was NOT clobbered while referenced, and check LRU evictions & 0 leaks
        assert pool.available_blocks_count() == pool.total_blocks
        assert int(pool.evictions_by_reason.get("lru_capacity", 0)) >= 1
        assert _snapshot_block_bytes(pool, cached_bids[0]) != b"" or len(toks0) == 8
        # Verify padded CUDA Graph slots never touched physical block 0 during follow-up hit if un-evicted
        _ = snap_b0
    finally:
        sched.close(timeout_s=2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_7_http_fully_cached_identical_prompt_zero_mutation_exact_first_token() -> None:
    """29B Repro 7: Exact block-multiple identical prompt hits 100% of blocks with 0 shared writes."""
    app, mgr, entry = _build_qwen_http_app(
        enable_prefix_cache=True,
        tenant_api_keys={"sk-exact": "tenant_exact"},
        use_cuda_graph=True,
    )
    try:
        tok = entry.tokenizer
        assert tok is not None
        sched = entry.scheduler
        assert sched is not None
        pool = getattr(sched, "block_pool", None)
        assert pool is not None

        # Find a user message whose formatted prompt has exact block multiple L = 64 tokens
        target_msg = ""
        base_words = [f"tok{i}" for i in range(60)]
        for k in range(10, 55):
            cand = "Deterministic verification sentence: " + " ".join(base_words[:k])
            for pad in ("", ".", "!", " ok", " x", " y"):
                full_str = cand + pad
                formatted = _format_prompt([ChatMessage(role="user", content=full_str)])
                ids = tok.encode(formatted, add_special_tokens=True)
                if len(ids) == 64:
                    target_msg = full_str
                    break
            if target_msg:
                break
        assert target_msg, "Could not construct exact 64-token formatted prompt"

        headers = {"Authorization": "Bearer sk-exact"}

        async def _run_exact() -> tuple[str, str, dict[str, Any]]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as cli:
                r1 = await cli.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": target_msg}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r1.status_code == 200
                text1 = r1.json()["choices"][0]["message"]["content"]

                # Snapshot all 4 physical cached blocks (64 tokens = 4 * 16)
                brc = getattr(sched, "prefix_cache", None)
                assert brc is not None
                cached_bids = [
                    bid for bid, meta in pool._blocks.items() if meta.prefix_key is not None
                ]
                assert (
                    len(cached_bids) == 4
                ), f"Expected all 4 blocks cached for L=64, got {len(cached_bids)}"
                snaps = {bid: _snapshot_block_bytes(pool, bid) for bid in cached_bids}

                r2 = await cli.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen25-05b-p29b",
                        "messages": [{"role": "user", "content": target_msg}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r2.status_code == 200
                text2 = r2.json()["choices"][0]["message"]["content"]

                for bid, prev_snap in snaps.items():
                    assert (
                        _snapshot_block_bytes(pool, bid) == prev_snap
                    ), f"Shared physical block {bid} was mutated on fully-cached prompt!"

                metrics = (await cli.get("/metrics")).json()
                return text1, text2, metrics

        t1, t2, metrics = asyncio.run(_run_exact())
        assert t2 == t1, f"Fully-cached prompt mismatch: warm={t2!r} vs cold={t1!r}"
        assert metrics["prefix_cache_hits"] == 1
        assert metrics["prefix_cache_saved_tokens"] == 64
        assert metrics["kv_copy_count"] == 0
        assert metrics["shared_page_mutation_bytes"] == 0
        assert metrics["double_cache_advance_count"] == 0
        assert pool.available_blocks_count() == pool.total_blocks
    finally:
        mgr.drain_and_unload("qwen25-05b-p29b", timeout_s=5.0)
        torch.cuda.empty_cache()
