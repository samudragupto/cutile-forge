"""Comprehensive tests for Phase 25 dynamic block pool, scheduling, long-context, and prefix cache."""

from __future__ import annotations

import time
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from cutile_forge.engine.radix_cache import BlockRadixPrefixCache, RadixPrefixCache
from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from cutile_forge.models.model_graph import (
    DenseTransformerBlock,
    LMHeadStage,
    TextEmbeddingStage,
    UnifiedModelGraph,
)
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
from cutile_forge.runtime.native_kv_cache import BlockState, DynamicBlockPool, KVCapacityError
from cutile_forge.server.app import create_app
from cutile_forge.server.scheduler import ContinuousBatchScheduler


def test_dynamic_block_pool_conservation_zeroing_and_capacity_error() -> None:
    """Verify strict budget enforcement, conservation invariants, and private block zeroing."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 2 layers, 2 kv heads, head_dim 32, block_size 16, fp16:
    # bytes per block across 2 layers = 2 * (2 * 2 * 16 * 32 * 2) = 8192 bytes
    bpb = 8192
    with pytest.raises(KVCapacityError):
        DynamicBlockPool(2, 2, 32, block_size=16, gpu_budget_bytes=4096, device=dev)

    pool = DynamicBlockPool(2, 2, 32, block_size=16, gpu_budget_bytes=bpb * 4, device=dev)
    assert pool.total_blocks == 4
    assert pool.check_invariants() == {
        "free": 4,
        "owned": 0,
        "shared": 0,
        "reclaimable": 0,
        "retiring": 0,
    }

    blks = pool.alloc_blocks("r1", 2)
    assert len(blks) == 2
    assert pool.check_invariants()["owned"] == 2
    assert pool.check_invariants()["free"] == 2

    # Write non-zero sentinel into allocated blocks
    k_dirty = torch.full((1, 2, 32, 32), 77.0, device=dev, dtype=torch.float16)
    v_dirty = torch.full_like(k_dirty, -55.0)
    pool.write_kv(0, k_dirty, v_dirty, "r1", start_pos=0)

    # Atomic failure leaves remaining free blocks intact
    with pytest.raises(KVCapacityError):
        pool.alloc_blocks("r2", 3)
    assert pool.check_invariants()["free"] == 2

    pool.free_request_blocks("r1", record_stream_event=False)
    assert pool.check_invariants()["free"] == 4

    # Re-allocated private blocks must be cleanly zeroed before use
    blks2 = pool.alloc_blocks("r2", 2, zero_init=True)
    for b in blks2:
        s, e = b * 16, (b + 1) * 16
        assert torch.all(pool.k_pools[0][:, :, s:e, :] == 0)
        assert torch.all(pool.v_pools[0][:, :, s:e, :] == 0)
    pool.free_request_blocks("r2", record_stream_event=False)
    assert pool.check_invariants()["free"] == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_block_pool_stream_safe_retirement() -> None:
    """Blocks freed on an active CUDA stream stay RETIRING until stream work completes."""
    pool = DynamicBlockPool(
        1, 2, 64, block_size=16, gpu_budget_bytes=2 * 2 * 16 * 64 * 2 * 4, device="cuda"
    )
    blks = pool.alloc_blocks("r_gpu", 2)
    # Queue a GPU matrix operation on the current stream before retiring
    a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    _ = a @ a
    pool.free_request_blocks("r_gpu", record_stream_event=True)
    # Must conserve total blocks regardless of whether event finished fast or is pending
    counts = pool.check_invariants()
    assert counts["free"] + counts["retiring"] == 4
    pool.synchronize_retired()
    assert pool.check_invariants()["free"] == 4
    assert len(blks) == 2


def test_dynamic_block_pool_offload_and_restore_fp8_bf16() -> None:
    """Verify pinned-host offload & restore preserve FP8 per-token scales and BF16 values."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for kv_dtype in ("fp8_e4m3fn", "bf16"):
        pool = DynamicBlockPool(
            1, 4, 64, block_size=16, gpu_budget_bytes=1024 * 1024, kv_dtype=kv_dtype, device=dev
        )
        dt = torch.bfloat16 if kv_dtype == "bf16" else torch.float16
        torch.manual_seed(99)
        k = torch.randn((1, 4, 24, 64), device=dev, dtype=dt)
        v = torch.randn((1, 4, 24, 64), device=dev, dtype=dt)
        if kv_dtype == "fp8_e4m3fn":
            k[:, :, 3, :] *= 300.0
        pool.write_kv(0, k, v, "r_off", start_pos=0)
        k_before, v_before = pool.get_kv(0, "r_off", 24)

        for bid in pool.get_request_block_ids("r_off"):
            assert bid is not None
            pool.offload_block(bid)
            s, e = bid * 16, (bid + 1) * 16
            pool.k_pools[0][:, :, s:e, :].zero_()
            pool.v_pools[0][:, :, s:e, :].zero_()

        k_after, v_after = pool.get_kv(0, "r_off", 24)
        assert torch.equal(k_after, k_before)
        assert torch.equal(v_after, v_before)
        assert pool.offloads == 2
        assert pool.restores == 2
        pool.free_request_blocks("r_off", record_stream_event=False)
        assert pool.check_invariants()["free"] == pool.total_blocks


def test_sliding_window_reclamation_mid_page_boundaries() -> None:
    """Reclaim leading private blocks strictly outside sliding_window without corrupting history."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16
    pool = DynamicBlockPool(
        1, 2, 64, block_size=16, gpu_budget_bytes=1024 * 1024, kv_dtype="fp16", device=dev
    )
    torch.manual_seed(77)
    k = torch.randn((1, 2, 48, 64), device=dev, dtype=dt)
    v = torch.randn((1, 2, 48, 64), device=dev, dtype=dt)
    pool.write_kv(0, k, v, "r_sw", start_pos=0)

    # sliding_window=32: at pos=46, k_pos > 14 => token 15 (in block 0) is STILL needed
    assert pool.release_expired_window_blocks("r_sw", current_pos=46, sliding_window=32) == []
    # At pos=47, k_pos > 15 => block 0 [0..15] is strictly outside window and safe to reclaim
    reclaimed = pool.release_expired_window_blocks(
        "r_sw", current_pos=47, sliding_window=32, record_stream_event=False
    )
    assert len(reclaimed) == 1
    assert pool.get_request_block_ids("r_sw")[0] is None

    # Live blocks [16..47] remain intact and match original KV slice
    k_g, v_g = pool.get_kv(0, "r_sw", 48)
    assert torch.equal(k_g[:, :, 16:48, :], k[:, :, 16:48, :])
    assert torch.equal(v_g[:, :, 16:48, :], v[:, :, 16:48, :])

    if dev == "cuda":
        # Verify attention kernel with released logical block 0 matches live window [16..47] oracle
        q = torch.randn((1, 4, 1, 64), device="cuda", dtype=torch.float16)
        bt = pool.block_table_for_request("r_sw")
        pos_buf = torch.tensor([47], device="cuda", dtype=torch.int32)
        out = torch.empty_like(q)
        # Re-read live causal tokens [16..46] (k_pos > 47 - 32 = 15, excluding self 47 which is 0)
        pool.write_kv(0, k[:, :, 47:48, :], v[:, :, 47:48, :], "r_sw", start_pos=47)
        fused_attention_gqa_decode_pos(
            q,
            pool.k_pools[0],
            pool.v_pools[0],
            pos_buf,
            max_kv_len=64,
            out=out,
            dynamic_loop=True,
            sliding_window=32,
            block_table=bt,
            block_size=16,
            shared_pool=True,
        )
        # Oracle over [16..47]
        kf = k[:, :, 16:48, :].double().repeat_interleave(2, dim=1)
        vf = v[:, :, 16:48, :].double().repeat_interleave(2, dim=1)
        scores = torch.matmul(q.double(), kf.transpose(-2, -1)) / (64**0.5)
        ref = torch.matmul(torch.softmax(scores, dim=-1), vf)
        assert float((out.float() - ref.float()).abs().max().item()) < 2e-3

    pool.free_request_blocks("r_sw", record_stream_event=False)
    assert pool.check_invariants()["free"] == pool.total_blocks


class _DummySchedRuntime:
    def __init__(self, delay_s: float = 0.01) -> None:
        self.device = torch.device("cpu")
        self.max_seq_len = 256
        self.max_position_embeddings = 256
        self.delay_s = delay_s
        self.admitted_lengths: list[int] = []

    def clear_slot(self, slot_id: int) -> None:
        _ = slot_id

    def prefill_into_slots(self, slot_indices: list[int], input_ids: torch.Tensor) -> torch.Tensor:
        time.sleep(self.delay_s)
        for _ in slot_indices:
            self.admitted_lengths.append(int(input_ids.shape[1]))
        return torch.full((len(slot_indices), 1), 42, dtype=torch.long)

    def decode_slots_step(
        self,
        active_slots: list[int],
        token_ids: list[int],
        positions: list[int],
        sync_inputs: bool = True,
    ) -> list[int]:
        _ = (token_ids, positions, sync_inputs)
        time.sleep(self.delay_s)
        return [43 for _ in active_slots]


@pytest.mark.anyio
async def test_scheduler_burst_cancel_and_fifo_antistarvation() -> None:
    """Verify anti-starvation bound, OOM capacity rejection, and zero leaks on cancel/drain."""
    import asyncio

    # Pool with 6 blocks * 16 tokens = 96 token capacity
    # bytes/blk = 1 * (2 * 2 * 16 * 32 * 2) = 4096 bytes -> budget = 4096 * 6
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 6, device="cpu")
    rt = _DummySchedRuntime(delay_s=0.015)
    sched = ContinuousBatchScheduler(
        rt, max_batch_size=8, batch_wait_ms=1.0, block_pool=pool, max_bypass_count=4
    )
    try:
        # Request exceeding total pool capacity fails fast
        with pytest.raises(KVCapacityError):
            sched.enqueue([1] * (16 * 7), max_tokens=2, stream=False)

        # Occupy 2 blocks with active holder, then enqueue large (5 blocks) + small (1 block) burst
        r_hold = sched.enqueue([1] * 24, max_tokens=4, stream=False)  # 2 blocks
        await asyncio.sleep(0.025)  # allow holder to be admitted
        r_large = sched.enqueue([2] * 70, max_tokens=2, stream=False)  # 5 blocks (> 4 remaining)
        smalls = [sched.enqueue([3] * 8, max_tokens=2, stream=False) for _ in range(7)]

        assert r_hold.future is not None and r_large.future is not None
        out_hold = await r_hold.future
        out_large = await r_large.future
        out_smalls = await asyncio.gather(*(s.future for s in smalls if s.future is not None))
        assert len(out_hold) == 4 and len(out_large) == 2
        assert all(len(o) == 2 for o in out_smalls)
        # Anti-starvation cap prevented indefinite bypasses of the head large request
        assert r_large.bypass_count <= 4

        # Cancellation mid-flight leaves 0 leaked blocks
        r_cancel = sched.enqueue([4] * 10, max_tokens=8, stream=True)
        await asyncio.sleep(0.01)
        r_cancel.cancel_event.set()
        await asyncio.sleep(0.08)
        assert pool.check_invariants()["free"] == pool.total_blocks
        assert pool.check_invariants()["owned"] == 0
    finally:
        sched.close()


def test_app_capacity_503_and_context_400_isolation() -> None:
    """FastAPI server maps KVCapacityError -> 503 and oversized context -> 400 cleanly."""

    class _MockCfg:
        vocab_size = 256
        sliding_window = 0

    class _MockEngine:
        config = _MockCfg()
        device = torch.device("cpu")

    # 3 blocks max = 48 tokens
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 3, device="cpu")
    rt = _DummySchedRuntime(delay_s=0.002)
    sched = ContinuousBatchScheduler(rt, max_batch_size=4, batch_wait_ms=0.5, block_pool=pool)
    app = create_app(_MockEngine(), model_id="m", max_prompt_tokens=2048, scheduler=sched)
    try:
        with TestClient(app) as client:
            # 1) Valid short prompt succeeds with 200
            r_ok = client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                },
                headers={"Authorization": "Bearer secret", "X-Tenant-ID": "t1"},
            )
            assert r_ok.status_code == 200

            # 2) Prompt requiring > pool blocks -> HTTP 503 without poisoning engine
            r_503 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "x" * 100}],
                    "max_tokens": 2,
                },
                headers={"X-Tenant-ID": "t1"},
            )
            assert r_503.status_code == 503

            # 3) Prompt + max_tokens exceeding runtime context limit -> HTTP 400
            r_400 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 300,
                },
                headers={"X-Tenant-ID": "t1"},
            )
            assert r_400.status_code == 400

            # 4) Subsequent healthy request still succeeds cleanly
            r_ok2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": "ok"}],
                    "max_tokens": 2,
                },
                headers={"X-Tenant-ID": "t2"},
            )
            assert r_ok2.status_code == 200
    finally:
        sched.close()


def test_block_radix_prefix_cache_isolation_sharing_eviction_and_invalidation() -> None:
    """Verify full metadata isolation, completed-block sharing, branching, LRU eviction, invalidation."""
    rc = RadixPrefixCache(max_entries=16)
    kv = {0: (torch.ones((1, 2, 16, 32)), torch.ones((1, 2, 16, 32)))}
    lg = torch.zeros((1, 1, 10))
    toks = list(range(1, 17))
    base_kw: dict[str, Any] = {
        "tenant_id": "t1",
        "model_revision": "r1",
        "adapter_id": "a1",
        "kv_dtype": "fp16",
        "kv_layout": "paged_bh_sd",
        "rope_config_hash": "h1",
        "sliding_window": 4096,
        "multimodal_hash": "mm1",
    }
    rc.insert(toks, kv, lg, **base_kw)
    assert rc.match_prefix(toks, **base_kw)[0] == 16
    for diff_key, diff_val in [
        ("tenant_id", "t2"),
        ("model_revision", "r2"),
        ("adapter_id", "a2"),
        ("kv_dtype", "bf16"),
        ("kv_layout", "seq_major"),
        ("rope_config_hash", "h2"),
        ("sliding_window", 1024),
        ("multimodal_hash", "mm2"),
        ("tenant_id", ""),
        ("model_revision", None),
    ]:
        probe = {**base_kw, diff_key: diff_val}
        assert rc.match_prefix(toks, **probe)[0] == 0

    # BlockRadixPrefixCache completed-block sharing + private tail + branching + LRU eviction
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 4, device="cpu")
    brc = BlockRadixPrefixCache(pool)
    prompt_exact_32 = list(range(100, 132))
    k_data = torch.randn((1, 2, 32, 32), dtype=torch.float16)
    v_data = torch.randn((1, 2, 32, 32), dtype=torch.float16)
    pool.write_kv(0, k_data, v_data, "seed_req", start_pos=0)
    reg = brc.register_completed_blocks("seed_req", prompt_exact_32, **base_kw)
    # 32 tokens with block_size=16 keeps last block private => registers only block 0 (16 tokens)
    assert reg == 1

    m_toks, shared_blks = brc.match_blocks(prompt_exact_32, req_id="child_a", **base_kw)
    assert m_toks == 16 and len(shared_blks) == 1
    assert pool._blocks[shared_blks[0]].state == BlockState.SHARED
    assert pool._blocks[shared_blks[0]].ref_count == 2  # seed_req + child_a

    # Sibling fork B shares same prefix block while writing different tail
    m_b, shared_b = brc.match_blocks(
        list(range(100, 116)) + [999] * 16, req_id="child_b", **base_kw
    )
    assert m_b == 16 and shared_b == shared_blks
    assert pool._blocks[shared_blks[0]].ref_count == 3

    pool.free_request_blocks("seed_req", record_stream_event=False)
    pool.free_request_blocks("child_a", record_stream_event=False)
    pool.free_request_blocks("child_b", record_stream_event=False)
    # Completed prefix block transitions cleanly to RECLAIMABLE, tail blocks to FREE
    assert pool.check_invariants()["reclaimable"] == 1
    assert pool.check_invariants()["free"] == 3

    # Allocate all 4 blocks for an unrelated request -> evicts reclaimable block cleanly
    pool.alloc_blocks("fill", 4)
    assert pool.evictions >= 1
    assert brc.match_blocks(prompt_exact_32, **base_kw)[0] == 0
    pool.free_request_blocks("fill", record_stream_event=False)

    # Test adapter/model invalidation
    pool.write_kv(0, k_data, v_data, "seed2", start_pos=0)
    assert brc.register_completed_blocks("seed2", prompt_exact_32, **base_kw) == 1
    pool.free_request_blocks("seed2", record_stream_event=False)
    assert brc.invalidate_namespace(adapter_id="a1") == 1
    assert brc.match_blocks(prompt_exact_32, **base_kw)[0] == 0
    assert pool.check_invariants()["free"] == 4


def _make_small_fp16_graph_and_weights(
    max_position_embeddings: int = 256, dev: str = "cpu"
) -> tuple[UnifiedModelGraph, dict[str, Any]]:
    dt = torch.float16 if dev == "cuda" else torch.float32
    d, inter, h_q, h_kv, head_dim, vocab = 128, 256, 4, 2, 32, 64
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
        name="test_small_fp16",
        family="llama3",
        modality="text",
        input_stage=TextEmbeddingStage(hidden_size=d, vocab_size=vocab),
        blocks=[blk, blk],
        output_stage=LMHeadStage(hidden_size=d, vocab_size=vocab, rms_norm_eps=1e-5),
        metadata={"hf_config": {"max_position_embeddings": max_position_embeddings}},
    )
    torch.manual_seed(2025)
    weights: dict[str, Any] = {
        "embed_tokens": torch.randn((vocab, d), device=dev, dtype=dt) * 0.05,
        "norm_w": torch.ones((d,), device=dev, dtype=dt),
        "lm_head": torch.randn((d, vocab), device=dev, dtype=dt) * 0.05,
        "blocks": [
            {
                "in_norm_w": torch.ones((d,), device=dev, dtype=dt),
                "post_norm_w": torch.ones((d,), device=dev, dtype=dt),
                "wq": torch.randn((d, h_q * head_dim), device=dev, dtype=dt) * 0.05,
                "wk": torch.randn((d, h_kv * head_dim), device=dev, dtype=dt) * 0.05,
                "wv": torch.randn((d, h_kv * head_dim), device=dev, dtype=dt) * 0.05,
                "wo": torch.randn((h_q * head_dim, d), device=dev, dtype=dt) * 0.05,
                "w_gate": torch.randn((d, inter), device=dev, dtype=dt) * 0.05,
                "w_up": torch.randn((d, inter), device=dev, dtype=dt) * 0.05,
                "w_down": torch.randn((inter, d), device=dev, dtype=dt) * 0.05,
            }
            for _ in range(2)
        ],
    }
    return graph, weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_fp16_runtime_prefix_chunked_and_max_pos() -> None:
    """Verify chunked prefill parity, prefix cache parity & isolation, FP8/BF16 graphs, max_pos."""
    graph, weights = _make_small_fp16_graph_and_weights(max_position_embeddings=256, dev="cuda")

    # Exceeding max_position_embeddings must fail explicitly
    with pytest.raises(ValueError, match="max_position_embeddings"):
        NativeFP16DecoderRuntime(graph, weights, max_seq_len=512)

    rt = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=256,
        block_size=16,
        use_cuda_graph=True,
        enable_prefix_cache=True,
        model_revision="rev1",
    )
    prompt = [((i * 7 + 3) % 64) for i in range(44)]
    tok_full, _ = rt.generate(prompt, max_new_tokens=6, use_prefix_cache=False, chunk_size=0)
    tok_chunk, _ = rt.generate(prompt, max_new_tokens=6, use_prefix_cache=False, chunk_size=16)
    assert tok_chunk == tok_full

    # Cold vs warm shared-prefix cache for tenant_a + zero hits for tenant_b
    tok_cold, st_cold = rt.generate(prompt, max_new_tokens=6, tenant_id="tenant_a")
    assert st_cold["prefix_matched_tokens"] == 0
    tok_warm, st_warm = rt.generate(prompt, max_new_tokens=6, tenant_id="tenant_a")
    assert st_warm["prefix_matched_tokens"] == 32
    assert tok_warm == tok_cold

    tok_b, st_b = rt.generate(prompt, max_new_tokens=6, tenant_id="tenant_b")
    assert st_b["prefix_matched_tokens"] == 0
    assert tok_b == tok_cold

    # Prompt longer than max_position_embeddings=256 is rejected explicitly
    with pytest.raises(ValueError, match="max_position_embeddings"):
        rt.prefill(torch.ones((1, 257), dtype=torch.long, device="cuda"))

    # FP8 and BF16 KV cache modes both run chunked prefill & graph decode cleanly
    for kv_dt in ("fp8_e4m3fn", "bf16"):
        rt_kv = NativeFP16DecoderRuntime(
            graph, weights, max_seq_len=128, block_size=16, kv_dtype=kv_dt, use_cuda_graph=True
        )
        out_kv, _ = rt_kv.generate(prompt[:24], max_new_tokens=4)
        assert len(out_kv) == 4
        assert rt_kv.graph_fallback_count == 0


def test_http_serving_trusted_tenant_isolation_and_spoof_resistance() -> None:
    """Verify HTTP prefix isolation relies only on trusted server-side tenant_api_keys."""
    from cutile_forge.engine.config import ModelConfig
    from cutile_forge.engine.inference import InferenceEngine
    from cutile_forge.engine.model import Mistral7B

    class _DummyTokenizer:
        def encode(
            self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True
        ) -> Any:
            _ = add_special_tokens
            toks = [(sum(ord(c) for c in w) % 60) + 10 for w in text.split()] or [1]
            if return_tensors == "pt":
                return torch.tensor([toks], dtype=torch.long)
            return toks

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return " ".join(str(t) for t in token_ids)

    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
    )
    tok = _DummyTokenizer()
    shared_prompt = "Explain paged KV isolation across mutually untrusted HTTP tenants " * 6

    # 1. InferenceEngine + DynamicBatcher with trusted per-tenant API keys
    eng_trusted = InferenceEngine(
        Mistral7B.from_random(cfg, device="cpu", seed=123),
        use_cuda_graph=False,
        enable_radix_cache=True,
    )
    app_trusted = create_app(
        eng_trusted,
        tokenizer=tok,
        model_id="m",
        tenant_api_keys={"sk-tenant-a": "tenant_a", "sk-tenant-b": "tenant_b"},
        max_batch_size=4,
        batch_wait_ms=1.0,
    )
    with TestClient(app_trusted) as client:
        assert (
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": shared_prompt}],
                    "max_tokens": 3,
                },
            ).status_code
            == 401
        )

        r_a1 = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-tenant-a"},
            json={
                "model": "m",
                "messages": [{"role": "user", "content": shared_prompt}],
                "max_tokens": 3,
            },
        )
        assert r_a1.status_code == 200
        assert eng_trusted.radix_cache.hits == 0

        # Tenant B forging X-Tenant-ID / X-User-ID: tenant_a must get 0 hits on Tenant A's cache
        r_b_spoof = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-tenant-b",
                "X-Tenant-ID": "tenant_a",
                "X-User-ID": "tenant_a",
            },
            json={
                "model": "m",
                "messages": [{"role": "user", "content": shared_prompt}],
                "max_tokens": 3,
            },
        )
        assert r_b_spoof.status_code == 200
        assert eng_trusted.radix_cache.hits == 0

        # Tenant A repeating the same request gets a warm hit inside Tenant A's own namespace
        r_a2 = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-tenant-a"},
            json={
                "model": "m",
                "messages": [{"role": "user", "content": shared_prompt}],
                "max_tokens": 3,
            },
        )
        assert r_a2.status_code == 200
        assert eng_trusted.radix_cache.hits == 1
        assert (
            r_a2.json()["choices"][0]["message"]["content"]
            == r_a1.json()["choices"][0]["message"]["content"]
        )

    # 2. Unauthenticated HTTP (api_key=None) & shared single api_key disable cross-request prefix reuse by default
    for shared_key in (None, "shared-secret"):
        eng_noshare = InferenceEngine(
            Mistral7B.from_random(cfg, device="cpu", seed=123),
            use_cuda_graph=False,
            enable_radix_cache=True,
        )
        app_noshare = create_app(
            eng_noshare, tokenizer=tok, model_id="m", api_key=shared_key, batch_wait_ms=1.0
        )
        hdrs_base = {"Authorization": f"Bearer {shared_key}"} if shared_key else {}
        with TestClient(app_noshare) as client:
            for forged in ("tenant_a", "tenant_a", "tenant_b"):
                resp = client.post(
                    "/v1/chat/completions",
                    headers={**hdrs_base, "X-Tenant-ID": forged, "X-User-ID": forged},
                    json={
                        "model": "m",
                        "messages": [{"role": "user", "content": shared_prompt}],
                        "max_tokens": 3,
                    },
                )
                assert resp.status_code == 200
            m = client.get("/metrics").json()
            assert m["prefix_reuse_enabled"] is False
            assert m["prefix_cache_hits"] == 0
            assert len(eng_noshare.radix_cache._entries) == 0

    # 3. ContinuousBatchScheduler + BlockRadixPrefixCache with trusted tenant_api_keys vs header spoof
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 8, device="cpu")
    rt = _DummySchedRuntime(delay_s=0.002)
    brc = BlockRadixPrefixCache(pool)
    sched = ContinuousBatchScheduler(
        rt, max_batch_size=4, batch_wait_ms=0.5, block_pool=pool, prefix_cache=brc
    )
    app_sched = create_app(
        InferenceEngine(Mistral7B.from_random(cfg, device="cpu", seed=7), use_cuda_graph=False),
        tokenizer=tok,
        model_id="m",
        scheduler=sched,
        block_pool=pool,
        tenant_api_keys={"sk-alpha": "alpha", "sk-beta": "beta"},
    )
    try:
        with TestClient(app_sched) as client:
            assert (
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-alpha"},
                    json={
                        "model": "m",
                        "messages": [{"role": "user", "content": shared_prompt}],
                        "max_tokens": 2,
                    },
                ).status_code
                == 200
            )
            assert brc.block_hits == 0
            # Beta forging X-Tenant-ID: alpha gets 0 shared block hits
            assert (
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-beta", "X-Tenant-ID": "alpha"},
                    json={
                        "model": "m",
                        "messages": [{"role": "user", "content": shared_prompt}],
                        "max_tokens": 2,
                    },
                ).status_code
                == 200
            )
            assert brc.block_hits == 0
            # Alpha repeating gets physical block sharing hits
            assert (
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-alpha"},
                    json={
                        "model": "m",
                        "messages": [{"role": "user", "content": shared_prompt}],
                        "max_tokens": 2,
                    },
                ).status_code
                == 200
            )
            assert brc.block_hits >= 1
    finally:
        sched.close()


def test_midflight_cancellation_and_pressure_reclaim_preserve_shared_and_inflight_blocks() -> None:
    """Verify SHARED ref_count>=1 and in-flight RETIRING blocks are never recycled under pressure."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1 layer, 2 kv heads, head_dim 32, block_size 16, fp16 -> 4096 bytes/block, 4 blocks total
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=4096 * 4, device=dev)
    brc = BlockRadixPrefixCache(pool)
    prompt = list(range(100, 124))  # 24 tokens -> blk 0 (shared 0..15) + blk 1 (private 16..23)

    torch.manual_seed(314)
    k_shared = torch.randn((1, 2, 24, 32), device=dev, dtype=torch.float16)
    v_shared = torch.randn((1, 2, 24, 32), device=dev, dtype=torch.float16)
    pool.write_kv(0, k_shared, v_shared, "req_a", start_pos=0)
    assert brc.register_completed_blocks("req_a", prompt, tenant_id="t1") == 1

    m_b, shared_ids = brc.match_blocks(prompt, req_id="req_b", tenant_id="t1")
    assert m_b == 16 and len(shared_ids) == 1
    shared_bid = shared_ids[0]
    pool.write_kv(0, k_shared[:, :, 16:24, :], v_shared[:, :, 16:24, :], "req_b", start_pos=16)

    assert pool._blocks[shared_bid].state == BlockState.SHARED
    assert pool._blocks[shared_bid].ref_count == 2  # req_a + req_b

    # Cancel req_a while req_b is still active, then pressure-allocate remaining free blocks for req_c
    pool.free_request_blocks("req_a", record_stream_event=torch.cuda.is_available())
    if dev == "cuda":
        pool.synchronize_retired()
    assert pool._blocks[shared_bid].state == BlockState.SHARED
    assert pool._blocks[shared_bid].ref_count == 1
    assert pool.check_invariants()["free"] == 2

    # req_c consumes all remaining free blocks; shared_bid for req_b MUST remain untouched
    pool.alloc_blocks("req_c", 2)
    with pytest.raises(KVCapacityError):
        pool.alloc_blocks("req_overflow", 1)

    kb, vb = pool.get_kv(0, "req_b", 24)
    assert torch.equal(kb, k_shared)
    assert torch.equal(vb, v_shared)
    pool.free_request_blocks("req_b", record_stream_event=False)
    pool.free_request_blocks("req_c", record_stream_event=False)
    pool.alloc_blocks("clean_reclaim", 4)
    pool.free_request_blocks("clean_reclaim", record_stream_event=False)
    assert pool.check_invariants()["free"] == 4

    # In-flight RETIRING CUDA event protection: poll_retired does not free until stream completes
    if dev == "cuda":
        pool.alloc_blocks("req_inflight", 2)
        pool.alloc_blocks("req_room", 2)
        mat = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        for _ in range(12):
            mat = mat @ mat
        pool.free_request_blocks("req_inflight", record_stream_event=True)
        inv = pool.check_invariants()
        assert inv["retiring"] + inv["free"] == 2
        assert inv["owned"] == 2
        pool.synchronize_retired()
        pool.free_request_blocks("req_room", record_stream_event=False)
        assert pool.check_invariants()["free"] == 4


def test_cached_decode_enforces_context_limit_eager_and_cudagraph() -> None:
    """Verify cached decode enforces max_seq_len/max_position_embeddings on both eager & graph."""
    from cutile_forge.engine.config import ModelConfig
    from cutile_forge.engine.inference import InferenceEngine
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.models.model_graph import UnifiedModelExecutor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    graph, weights = _make_small_fp16_graph_and_weights(max_position_embeddings=32, dev=dev)

    # 1. UnifiedModelExecutor rejects over-limit decode
    ex = UnifiedModelExecutor(graph)
    pkv = PagedKVCache(2, 2, 32, page_size=16, device=dev)
    p31 = torch.arange(1, 32, device=dev, dtype=torch.long).view(1, 31)
    _ = ex.forward(weights, input_ids=p31, kv_cache=pkv, pos_offset=0)
    _ = ex.forward(
        weights,
        input_ids=torch.tensor([[5]], device=dev),
        kv_cache=pkv,
        pos_offset=31,
    )
    with pytest.raises(ValueError, match="max_position_embeddings"):
        ex.forward(
            weights,
            input_ids=torch.tensor([[5]], device=dev),
            kv_cache=pkv,
            pos_offset=32,
        )

    # 2. InferenceEngine rejects over-limit decode_step
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=32,
    )
    eng = InferenceEngine(Mistral7B.from_random(cfg, device=dev, seed=5), use_cuda_graph=False)
    eng.prefill(p31)
    _ = eng.decode_step(torch.tensor([[5]], device=dev), pos=31)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        eng.decode_step(torch.tensor([[5]], device=dev), pos=32)

    # 3. NativeFP16DecoderRuntime enforces cached decode limits in eager & CUDA Graph modes
    if dev == "cuda":
        for use_g in (False, True):
            rt = NativeFP16DecoderRuntime(
                graph, weights, max_seq_len=32, block_size=16, use_cuda_graph=use_g
            )
            prompt28 = [((i * 3 + 1) % 64) for i in range(28)]
            # 28 prompt + 5 generated tokens => prefill writes 0..27, 4 decode steps write 28..31 (max_abs_pos=31)
            out_exact, _ = rt.generate(prompt28, max_new_tokens=5, sync_interval=16)
            assert len(out_exact) == 5
            assert rt.kv_cache.seq_lens[0] == 32
            with pytest.raises(ValueError, match="exceeds"):
                rt.decode_step(torch.tensor([[1]], device="cuda"), pos=32, use_graph=use_g)
            # 28 prompt + 6 generated tokens would attempt decode at pos=32 -> must raise ValueError
            with pytest.raises(ValueError, match="exceeds"):
                rt.generate(prompt28, max_new_tokens=6, sync_interval=16)
