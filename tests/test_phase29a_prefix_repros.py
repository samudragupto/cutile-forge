"""Phase 29A pre-fix repro tests for all 8 prefix-cache invariants on v5.0.0."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
import torch

from cutile_forge.engine.radix_cache import BlockRadixPrefixCache, RadixPrefixCache
from cutile_forge.models.model_graph import (
    DenseTransformerBlock,
    LMHeadStage,
    TextEmbeddingStage,
    UnifiedModelGraph,
)
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
from cutile_forge.runtime.native_kv_cache import BlockState, DynamicBlockPool
from cutile_forge.server.scheduler import ContinuousBatchScheduler


class _CollidingToken(int):
    """Integer subclass forcing identical Python hash across distinct token IDs."""

    def __hash__(self) -> int:
        return 0xC0111DE


def _run_sched_req(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 8,
    tenant_id: str = "default",
    allow_prefix_reuse: bool = False,
) -> list[int]:
    async def _go() -> list[int]:
        req = sched.enqueue(
            prompt_ids,
            max_tokens=max_tokens,
            stream=False,
            tenant_id=tenant_id,
            allow_prefix_reuse=allow_prefix_reuse,
        )
        assert req.future is not None
        return await asyncio.wait_for(req.future, timeout=10.0)

    return asyncio.run(_go())


def _make_synthetic_fp16_graph(
    max_position_embeddings: int = 256,
    dev: str = "cuda",
) -> tuple[UnifiedModelGraph, dict[str, Any]]:
    torch.manual_seed(42)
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
        name="phase29a_small_fp16",
        family="llama3",
        modality="text",
        input_stage=TextEmbeddingStage(vocab_size=vocab, hidden_size=d),
        blocks=[blk, blk],
        output_stage=LMHeadStage(hidden_size=d, vocab_size=vocab, rms_norm_eps=1e-5),
        metadata={"hf_config": {"max_position_embeddings": max_position_embeddings}},
    )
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


@pytest.fixture(scope="module")
def qwen25_fp16_model() -> tuple[Any, UnifiedModelGraph, dict[str, Any]]:
    """Load real Qwen/Qwen2.5-0.5B offline once for held-out real-checkpoint 29A repros."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for real Qwen/Qwen2.5-0.5B repro")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights

    tok_cls: Any = AutoTokenizer
    mdl_cls: Any = AutoModelForCausalLM
    tok = tok_cls.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    hf_m = mdl_cls.from_pretrained(
        "Qwen/Qwen2.5-0.5B", local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    torch.cuda.empty_cache()
    return tok, graph, weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29a_1_hit_equals_miss_and_real_block_sharing_fp16_bf16_fp8(
    qwen25_fp16_model: tuple[Any, UnifiedModelGraph, dict[str, Any]],
) -> None:
    """Invariant 1: Warm hit == cold miss across FP16/BF16/FP8 AND uses real shared KV blocks.

    On v5.0.0:
    - NativeFP16DecoderRuntime FP8 prefix hit re-quantizes via FP8->FP16->FP8 (scales/bytes drift).
    - ContinuousBatchScheduler(block_pool=pool, prefix_cache=brc) increments block_hits without
      ever writing K/V into DynamicBlockPool or skipping prefix prefill computation.
    """
    tok, graph, weights = qwen25_fp16_model
    prefix_text = (
        "Invariant verification prompt: deterministic transformer inference preserves "
        "exact KV states across paged blocks regardless of tenant multiplexing. "
    ) * 6
    prompt_ids = [int(x) for x in tok.encode(prefix_text, add_special_tokens=True)]
    if len(prompt_ids) < 64:
        prompt_ids = (prompt_ids * 4)[:70]
    else:
        prompt_ids = prompt_ids[:70]  # 4 full 16-token blocks + 6 tail tokens

    for kv_dtype in ("fp16", "bf16", "fp8_e4m3fn"):
        rt = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=256,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            enable_prefix_cache=True,
        )
        cold_toks, st_cold = rt.generate(prompt_ids, max_new_tokens=16, use_prefix_cache=False)
        assert st_cold["prefix_matched_tokens"] == 0

        tok_ins, _ = rt.generate(
            prompt_ids, max_new_tokens=16, tenant_id="t_inv1", use_prefix_cache=True
        )
        assert tok_ins == cold_toks
        tok_hit, st_hit = rt.generate(
            prompt_ids, max_new_tokens=16, tenant_id="t_inv1", use_prefix_cache=True
        )
        assert tok_hit == cold_toks
        assert st_hit["prefix_matched_tokens"] == 64

        if kv_dtype == "fp8_e4m3fn":
            # Raw stored FP8 KV & scales after hit must equal cold FP8 storage bit-for-bit
            rt.prefill(torch.tensor([prompt_ids], device="cuda"), use_prefix_cache=False)
            cold_k0 = rt.kv_cache.k_pools[0][0, :, :64, :].clone()
            cold_ks0 = rt.kv_cache.k_scales[0][0, :64].clone()
            rt.prefill(
                torch.tensor([prompt_ids], device="cuda"), tenant_id="t_inv1", use_prefix_cache=True
            )
            hit_k0 = rt.kv_cache.k_pools[0][0, :, :64, :]
            hit_ks0 = rt.kv_cache.k_scales[0][0, :64]
            assert torch.equal(
                hit_ks0, cold_ks0
            ), "FP8 prefix hit drifted k_scales via FP8->FP16->FP8 re-quantization"
            assert torch.equal(hit_k0, cold_k0), "FP8 prefix hit altered raw quantized k_pools"

        del rt
        torch.cuda.empty_cache()

    # Verify ContinuousBatchScheduler with DynamicBlockPool + BlockRadixPrefixCache skips prefix prefill & stores KV
    rt_sched = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=256,
        block_size=16,
        kv_dtype="fp16",
        use_cuda_graph=False,
        max_batch_size=4,
    )
    bpb = rt_sched.num_layers * 2 * rt_sched.num_key_value_heads * 16 * rt_sched.head_dim * 2
    pool = DynamicBlockPool(
        num_layers=rt_sched.num_layers,
        num_kv_heads=rt_sched.num_key_value_heads,
        head_dim=rt_sched.head_dim,
        block_size=16,
        gpu_budget_bytes=bpb * 64,
        kv_dtype="fp16",
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    telemetry: dict[str, Any] = {
        "batches_executed": 0,
        "batch_size_sum": 0,
        "batch_size_max": 0,
        "queue_wait_ms_sum": 0.0,
        "queue_wait_ms_max": 0.0,
    }
    sched = ContinuousBatchScheduler(
        rt_sched,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telemetry,
        block_pool=pool,
        prefix_cache=brc,
    )
    try:
        out_1 = _run_sched_req(
            sched, prompt_ids, max_tokens=8, tenant_id="t_sched", allow_prefix_reuse=True
        )
        out_2 = _run_sched_req(
            sched, prompt_ids, max_tokens=8, tenant_id="t_sched", allow_prefix_reuse=True
        )
        assert out_1 == out_2
        assert brc.block_hits >= 4
        assert (
            telemetry.get("prefix_cache_saved_tokens", 0) >= 64
        ), "ContinuousBatchScheduler + BlockRadixPrefixCache hit did not skip prefix prefill tokens!"
        assert (
            pool.k_pools[0].abs().sum().item() > 0
        ), "DynamicBlockPool storage stayed all zeros; scheduler ignores block_pool during prefill!"
    finally:
        sched.close()
        del rt_sched
        torch.cuda.empty_cache()


def test_29a_2_forced_hash_collision_and_canonical_metadata_verification() -> None:
    """Invariant 2: Distinct sequences with identical hash never share; metadata validates tokens & offset."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=1024 * 64, device=dev)
    brc = BlockRadixPrefixCache(pool)

    seq_a = [_CollidingToken(10 + i) for i in range(16)] + [_CollidingToken(500)]
    seq_b = [_CollidingToken(200 + i) for i in range(16)] + [_CollidingToken(500)]
    assert hash(tuple(int(x) for x in seq_a[:16])) != hash(tuple(int(x) for x in seq_b[:16]))
    assert hash(tuple(seq_a[:16])) == hash(tuple(seq_b[:16]))  # forced Python hash collision

    blks_a = pool.alloc_blocks("req_a", 2)
    brc.register_completed_blocks("req_a", seq_a, tenant_id="t1")  # type: ignore[arg-type]

    matched_toks, matched_blks = brc.match_blocks(seq_b, req_id="req_b", tenant_id="t1")  # type: ignore[arg-type]
    assert matched_toks == 0
    assert matched_blks == []

    # Verify BlockMeta explicitly stores & exposes canonical token_ids and pos_offset
    meta_a0: Any = pool._blocks[blks_a[0]]
    assert hasattr(meta_a0, "token_ids") and meta_a0.token_ids == tuple(
        int(x) for x in seq_a[:16]
    ), "BlockMeta does not store canonical block token_ids for collision verification"
    assert (
        hasattr(meta_a0, "pos_offset") and meta_a0.pos_offset == 0
    ), "BlockMeta does not store canonical pos_offset for verification"


def test_29a_3_position_offset_correctness() -> None:
    """Invariant 3: A prefix cached at pos_offset=0 must NEVER be reused at pos_offset=16."""
    rc = RadixPrefixCache(max_entries=16)
    toks = list(range(100, 116))
    kv = {0: (torch.ones((1, 2, 16, 32)), torch.ones((1, 2, 16, 32)))}
    logits = torch.zeros((1, 1))

    # Cache prefix starting at position 0 (RoPE positions 0..15)
    rc.insert(toks, kv, logits, tenant_id="t1")

    # Query same token subsequence starting at pos_offset=16 (RoPE positions 16..31) -> MUST MISS!
    m_len, m_kv, _ = rc.match_prefix(toks, tenant_id="t1", pos_offset=16)  # type: ignore[call-arg]
    assert m_len == 0 and m_kv is None, "Reused pos_offset=0 KV at pos_offset=16!"


def test_29a_4_reference_counting_live_sequences() -> None:
    """Invariant 4: Block/prefix shared by N=3 live sequences is never reclaimed until last ref releases.

    Sub-evidence:
    - DynamicBlockPool standalone tracks N=3 owners -> ref_count 3 -> 2 -> 1 -> 0 (RECLAIMABLE).
    - Active runtime RadixPrefixCache lacks live-sequence pinning / reference counting.
    """
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=1024 * 64, device="cpu")
    brc = BlockRadixPrefixCache(pool)
    blks = pool.alloc_blocks("r1", 2)
    b0 = blks[0]
    p1 = list(range(10, 42))
    brc.register_completed_blocks("r1", p1, tenant_id="t1")
    _, m2 = brc.match_blocks(p1, req_id="r2", tenant_id="t1")
    _, m3 = brc.match_blocks(p1, req_id="r3", tenant_id="t1")
    assert m2 == [b0] and m3 == [b0]
    assert pool._blocks[b0].ref_count == 3

    pool.free_request_blocks("r1", record_stream_event=False)
    assert pool._blocks[b0].ref_count == 2 and pool._blocks[b0].state == BlockState.SHARED
    pool.free_request_blocks("r2", record_stream_event=False)
    assert pool._blocks[b0].ref_count == 1 and pool._blocks[b0].state == BlockState.SHARED
    pool.free_request_blocks("r3", record_stream_event=False)
    assert pool._blocks[b0].ref_count == 0 and pool._blocks[b0].state == BlockState.RECLAIMABLE

    rc = RadixPrefixCache(max_entries=1)
    assert hasattr(rc, "pin") or hasattr(
        rc, "acquire_ref"
    ), "RadixPrefixCache lacks live-sequence reference counting / pinning API"


def test_29a_5_copy_on_write_shared_block() -> None:
    """Invariant 5: Writing to a shared block in sequence A must never mutate sequence B's KV."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool = DynamicBlockPool(1, 2, 32, block_size=16, gpu_budget_bytes=1024 * 64, device=dev)
    brc = BlockRadixPrefixCache(pool)

    k_orig = torch.full((1, 2, 16, 32), 3.0, device=dev, dtype=torch.float16)
    v_orig = torch.full((1, 2, 16, 32), -2.0, device=dev, dtype=torch.float16)
    pool.write_kv(0, k_orig, v_orig, "seq_a", start_pos=0)
    pool.ensure_blocks_for_pos("seq_a", 17)
    prompt = list(range(100, 120))
    brc.register_completed_blocks("seq_a", prompt, tenant_id="t1")

    m_len, shared = brc.match_blocks(prompt, req_id="seq_b", tenant_id="t1")
    assert m_len == 16 and len(shared) == 1
    assert pool._blocks[shared[0]].ref_count == 2

    k_b_before, v_b_before = pool.get_kv(0, "seq_b", 16)

    # Sequence A writes mutated KV into positions [8..12) inside logical block 0 (shared with B!)
    k_mut = torch.full((1, 2, 4, 32), 99.0, device=dev, dtype=torch.float16)
    v_mut = torch.full((1, 2, 4, 32), -99.0, device=dev, dtype=torch.float16)
    pool.write_kv(0, k_mut, v_mut, "seq_a", start_pos=8)

    # Sequence B's KV must remain unchanged AND physical block IDs must diverge via COW
    k_b_after, v_b_after = pool.get_kv(0, "seq_b", 16)
    assert torch.equal(
        k_b_after, k_b_before
    ), "Write to shared block by seq_a corrupted seq_b's Key cache!"
    assert torch.equal(
        v_b_after, v_b_before
    ), "Write to shared block by seq_a corrupted seq_b's Value cache!"
    assert pool.get_request_block_ids("seq_a")[0] != pool.get_request_block_ids("seq_b")[0]


def test_29a_6_eviction_under_pressure_preserves_live_and_lru() -> None:
    """Invariant 6: Live blocks never evicted; unreferenced blocks evicted in strict LRU order after hits."""
    pool = DynamicBlockPool(
        1, 2, 32, block_size=16, gpu_budget_bytes=4 * (1 * 2 * 2 * 16 * 32 * 2), device="cpu"
    )
    assert pool.total_blocks == 4
    brc = BlockRadixPrefixCache(pool)

    p_u1 = list(range(100, 120))
    p_u2 = list(range(200, 220))

    pool.alloc_blocks("u1", 2)
    brc.register_completed_blocks("u1", p_u1, tenant_id="t1")
    u1_bid = pool.get_request_block_ids("u1")[0]
    pool.free_request_blocks(
        "u1", record_stream_event=False
    )  # u1_bid is now RECLAIMABLE (oldest LRU)

    pool.alloc_blocks("u2", 2)
    brc.register_completed_blocks("u2", p_u2, tenant_id="t1")
    pool.free_request_blocks("u2", record_stream_event=False)  # u2_bid is newer in RECLAIMABLE

    # Cache hit/probe on U1 refreshes U1 to MRU, leaving U2 as the true LRU victim
    m_len, m_blks = brc.match_blocks(p_u1, req_id=None, tenant_id="t1")
    assert m_len == 16 and m_blks == [u1_bid]

    pool.alloc_blocks("pressure_req", 3, zero_init=False)
    assert (
        brc.match_blocks(p_u1, req_id=None, tenant_id="t1")[0] == 16
    ), "Eviction under pressure evicted MRU-hit block U1 instead of LRU block U2!"
    assert brc.match_blocks(p_u2, req_id=None, tenant_id="t1")[0] == 0


def test_29a_7_tenant_and_namespace_isolation_concurrent() -> None:
    """Invariant 7: No cross-tenant OR cross-namespace hits under concurrency on scheduler/cache paths."""
    from types import SimpleNamespace

    class _DummyBlockRuntime:
        device = torch.device("cpu")
        block_size = 16
        max_seq_len = 128
        max_position_embeddings = 128
        config = SimpleNamespace(num_hidden_layers=2)
        kv_cache = None

        def prefill_into_slots(
            self, slot_indices: list[int], input_ids: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            _ = input_ids, kwargs
            return torch.full((len(slot_indices), 1), 7, dtype=torch.long)

        def decode_slots_step(
            self,
            active_slots: list[int],
            token_ids: list[int],
            positions: list[int],
            **kwargs: Any,
        ) -> list[int]:
            _ = token_ids, positions, kwargs
            return [8 for _ in active_slots]

        def clear_slot(self, slot_id: int) -> None:
            _ = slot_id

    pool = DynamicBlockPool(2, 2, 32, block_size=16, gpu_budget_bytes=1024 * 256, device="cpu")
    brc = BlockRadixPrefixCache(pool)
    sched_rev_a = ContinuousBatchScheduler(
        _DummyBlockRuntime(),
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"model_revision": "rev_a"},
    )
    sched_rev_b = ContinuousBatchScheduler(
        _DummyBlockRuntime(),
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"model_revision": "rev_b"},
    )
    prompt = list(range(10, 46))
    try:
        _run_sched_req(
            sched_rev_a, prompt, max_tokens=2, tenant_id="tenant_a", allow_prefix_reuse=True
        )
        hits_before = brc.block_hits
        # 1. Cross-tenant miss check
        _run_sched_req(
            sched_rev_a, prompt, max_tokens=2, tenant_id="tenant_b", allow_prefix_reuse=True
        )
        assert brc.block_hits == hits_before
        # 2. Cross-revision check within same tenant on ContinuousBatchScheduler block_pool path
        _run_sched_req(
            sched_rev_b, prompt, max_tokens=2, tenant_id="tenant_a", allow_prefix_reuse=True
        )
        assert (
            brc.block_hits == hits_before
        ), "ContinuousBatchScheduler dropped prefix_namespace_kwargs on block_pool path, leaking rev_a blocks into rev_b!"
    finally:
        sched_rev_a.close()
        sched_rev_b.close()

    # Concurrent multi-tenant access must also have explicit thread synchronization
    rc = RadixPrefixCache(max_entries=32)
    assert hasattr(
        rc, "_lock"
    ), "RadixPrefixCache lacks internal RLock synchronization for concurrent tenant access"
    assert hasattr(
        brc, "_lock"
    ), "BlockRadixPrefixCache lacks internal RLock synchronization for concurrent tenant access"
    errors: list[Exception] = []

    def _worker(tid: str) -> None:
        try:
            for k in range(25):
                p = list(range(1, 20)) + [k % 4]
                rc.insert(
                    p,
                    {0: (torch.ones((1, 2, 20, 8)), torch.ones((1, 2, 20, 8)))},
                    torch.zeros((1, 1)),
                    tenant_id=tid,
                )
                rc.match_prefix(p, tenant_id=tid)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(f"tenant_{t}",)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29a_8_block_boundary_alignment_exact_full_blocks() -> None:
    """Invariant 8: Mid-block (len=23->16) & exact-boundary (len=32->32) full-block caching rule."""
    graph, weights = _make_synthetic_fp16_graph(max_position_embeddings=128, dev="cuda")
    rt = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=128,
        block_size=16,
        use_cuda_graph=False,
        enable_prefix_cache=True,
    )
    # Exact block-aligned prompt (len=32 = 2 full blocks of 16) must cache ALL 32 tokens (2 full blocks)
    p32 = [((i * 5 + 1) % 64) for i in range(32)]
    p40 = p32 + [11, 12, 13, 14, 15, 16, 17, 18]
    tok32, _ = rt.generate(p32, max_new_tokens=4, tenant_id="t8")
    assert len(tok32) == 4
    _, st40 = rt.generate(p40, max_new_tokens=4, tenant_id="t8")
    assert (
        st40["prefix_matched_tokens"] == 32
    ), f"Exact-boundary 32-token prompt only cached {st40['prefix_matched_tokens']} tokens instead of 32!"
