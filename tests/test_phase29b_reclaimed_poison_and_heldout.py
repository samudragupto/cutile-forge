"""Phase 29B targeted correctness tests for poisoned zero_init=False pages & COW telemetry."""

from __future__ import annotations

import asyncio
import os
from typing import Any

os.environ.setdefault("HF_HOME", "/var/tmp/arrhat_models/hf_cache")

import pytest
import torch
from fastapi.testclient import TestClient

from cutile_forge.engine.radix_cache import BlockRadixPrefixCache, RadixPrefixCache
from cutile_forge.models.model_graph import (
    DenseTransformerBlock,
    LMHeadStage,
    TextEmbeddingStage,
    UnifiedModelGraph,
)
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.app import create_app
from cutile_forge.server.scheduler import ContinuousBatchScheduler

QWEN_REPO = "Qwen/Qwen2.5-0.5B"


def _run_sched(
    sched: ContinuousBatchScheduler,
    prompt_ids: list[int],
    *,
    max_tokens: int = 24,
    tenant_id: str = "tenant_poison",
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
        out = await asyncio.wait_for(req.future, timeout=20.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def _poison_entire_pool(pool: DynamicBlockPool, kv_dtype: str) -> None:
    """Fill every block's KV tensors (and FP8 scales) with NaN/Inf/extreme sentinels then free."""
    n_blk = pool.total_blocks
    all_bids = pool.alloc_blocks("poison_seeder", n_blk, zero_init=False)
    assert len(all_bids) == n_blk
    for l_idx in range(pool.num_layers):
        if kv_dtype == "fp8_e4m3fn":
            k_u8 = pool.k_pools[l_idx].view(torch.uint8)
            v_u8 = pool.v_pools[l_idx].view(torch.uint8)
            # Alternating 0x7f (FP8 NaN) and max finite +/-448.0 patterns
            k_u8.fill_(0x7F)
            v_u8[:, :, 0::2, :].fill_(0x7E)
            v_u8[:, :, 1::2, :].fill_(0xFE)
            if pool.k_scales and pool.v_scales:
                pool.k_scales[l_idx][:, 0::3].fill_(float("nan"))
                pool.k_scales[l_idx][:, 1::3].fill_(float("inf"))
                pool.k_scales[l_idx][:, 2::3].fill_(1e12)
                pool.v_scales[l_idx][:, 0::3].fill_(1e12)
                pool.v_scales[l_idx][:, 1::3].fill_(float("nan"))
                pool.v_scales[l_idx][:, 2::3].fill_(float("inf"))
        else:
            dt = torch.bfloat16 if kv_dtype == "bf16" else torch.float16
            k_p = pool.k_pools[l_idx].view(dt)
            v_p = pool.v_pools[l_idx].view(dt)
            k_p[:, :, 0::3, :].fill_(float("nan"))
            k_p[:, :, 1::3, :].fill_(float("inf"))
            k_p[:, :, 2::3, :].fill_(-65504.0)
            v_p[:, :, 0::3, :].fill_(-65504.0)
            v_p[:, :, 1::3, :].fill_(float("nan"))
            v_p[:, :, 2::3, :].fill_(float("inf"))
    torch.cuda.synchronize()
    pool.free_request_blocks("poison_seeder", record_stream_event=False)
    assert pool.available_blocks_count() == n_blk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_reclaimed_poisoned_pages_zero_init_false_fp16_bf16_fp8() -> None:
    """Scheduler `zero_init=False` reclaims must match clean zeroed pools even after NaN/Inf poison."""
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

    base_ids = [
        int(x)
        for x in tok.encode(
            "Quantum error correction relies on surface codes arranged across a two-dimensional "
            "lattice of physical qubits with stabilizer syndrome measurements repeated every cycle "
            "to suppress logical errors under threshold.",
            add_special_tokens=False,
        )
    ]
    while len(base_ids) < 60:
        base_ids.extend(base_ids)
    # 53 tokens = 3 full blocks (48) + 5 tail tokens -> 11 poisoned tail slots [53..63], plus
    # 24 generated tokens crossing pos 64 into another reclaimed poisoned block.
    prompt_a = base_ids[:53]
    tail_b = [int(t) + 17 for t in base_ids[48:53]]
    prompt_b = prompt_a[:48] + tail_b
    assert prompt_a[48] != prompt_b[48]

    cfg: Any = graph.blocks[0]
    for kv_dtype in ("fp16", "bf16", "fp8_e4m3fn"):
        clean_pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            block_size=16,
            num_blocks=128,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        poison_pool = DynamicBlockPool(
            num_layers=len(graph.blocks),
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            block_size=16,
            num_blocks=128,
            kv_dtype=kv_dtype,
            device="cuda",
        )
        _poison_entire_pool(poison_pool, kv_dtype)

        rt_clean: Any = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=512,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=4,
            enable_prefix_cache=True,
            block_pool=clean_pool,
        )
        rt_poison: Any = NativeFP16DecoderRuntime(
            graph,
            weights,
            max_seq_len=512,
            block_size=16,
            kv_dtype=kv_dtype,
            use_cuda_graph=True,
            max_batch_size=4,
            enable_prefix_cache=True,
            block_pool=poison_pool,
        )
        brc_clean = BlockRadixPrefixCache(clean_pool)
        brc_poison = BlockRadixPrefixCache(poison_pool)
        sched_clean = ContinuousBatchScheduler(
            rt_clean,
            max_batch_size=4,
            batch_wait_ms=0.5,
            telemetry={},
            block_pool=clean_pool,
            prefix_cache=brc_clean,
            prefix_namespace_kwargs={"model_revision": f"poison@{kv_dtype}", "kv_dtype": kv_dtype},
        )
        sched_poison = ContinuousBatchScheduler(
            rt_poison,
            max_batch_size=4,
            batch_wait_ms=0.5,
            telemetry={},
            block_pool=poison_pool,
            prefix_cache=brc_poison,
            prefix_namespace_kwargs={"model_revision": f"poison@{kv_dtype}", "kv_dtype": kv_dtype},
        )
        try:
            clean_a, ma_c = _run_sched(sched_clean, prompt_a, max_tokens=24)
            poison_a, ma_p = _run_sched(sched_poison, prompt_a, max_tokens=24)
            assert ma_c == 0 and ma_p == 0
            assert poison_a == clean_a, f"{kv_dtype} cold poisoned reclaim diverged from clean pool"

            clean_b, mb_c = _run_sched(sched_clean, prompt_b, max_tokens=24)
            poison_b, mb_p = _run_sched(sched_poison, prompt_b, max_tokens=24)
            assert mb_c == 48 and mb_p == 48
            assert poison_b == clean_b, f"{kv_dtype} shared+poisoned tail diverged from clean pool"
        finally:
            sched_clean.close(timeout_s=2.0)
            sched_poison.close(timeout_s=2.0)
            del rt_clean, rt_poison, clean_pool, poison_pool
            torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_29b_cow_telemetry_separated_from_avoided_cloning() -> None:
    """Verify avoided cloning (`kv_copy_count == 0`) is separated from `kv_cow_block_copies`."""
    torch.manual_seed(7)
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
        name="p29b_cow_telem",
        family="llama3",
        modality="text",
        input_stage=TextEmbeddingStage(vocab_size=vocab, hidden_size=d),
        blocks=[blk, blk],
        output_stage=LMHeadStage(hidden_size=d, vocab_size=vocab, rms_norm_eps=1e-5),
        metadata={"hf_config": {"max_position_embeddings": 256}},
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
            for _ in range(2)
        ],
    }

    pool = DynamicBlockPool(
        num_layers=2,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        block_size=16,
        num_blocks=32,
        kv_dtype="fp16",
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    rt = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=256,
        block_size=16,
        use_cuda_graph=False,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    telem: dict[str, Any] = {}
    sched = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        telemetry=telem,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs={"model_revision": "cow-telem@v1", "kv_dtype": "fp16"},
    )

    class _SimpleTok:
        eos_token_id = None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            _ = add_special_tokens
            return [int(x) for x in text.strip().split()]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return " ".join(str(x) for x in ids)

    app = create_app(
        engine=rt,
        model_id="cow-telem",
        tokenizer=_SimpleTok(),
        scheduler=sched,
        enable_prefix_cache=True,
        tenant_api_keys={"sk-cow": "tenant_cow"},
    )
    try:
        with TestClient(app) as client:
            p0 = list(range(10, 46))
            p1 = p0[:32] + [99, 100, 101, 102]
            _, m0 = _run_sched(sched, p0, max_tokens=4, tenant_id="tenant_cow")
            _, m1 = _run_sched(sched, p1, max_tokens=4, tenant_id="tenant_cow")
            assert m0 == 0 and m1 == 32

            m_warm = client.get("/metrics").json()
            assert m_warm["kv_copy_count"] == 0
            assert m_warm["kv_cow_events"] == 0
            assert m_warm["kv_cow_block_copies"] == 0
            assert (
                m_warm["prefix_cpython_index_overhead_bytes"]
                > m_warm["prefix_index_overhead_bytes"]
            )
            assert m_warm["prefix_cpython_index_bytes_per_cached_block"] > 0.0

            # Deliberate COW write on a SHARED block increments cow metrics, not kv_copy_count
            pool.alloc_blocks("cow_writer", 1)
            shared_bids = [b for b in pool._blocks if pool._blocks[b].prefix_key is not None]
            assert shared_bids
            target_bid = shared_bids[0]
            pool._req_blocks["cow_writer"] = [target_bid]
            pool._blocks[target_bid].owners.add("cow_writer")
            pool._blocks[target_bid].ref_count = len(pool._blocks[target_bid].owners)
            k_w = torch.randn((1, h_kv, 4, head_dim), device="cuda", dtype=torch.float16)
            v_w = torch.randn_like(k_w)
            pool.write_kv(0, k_w, v_w, "cow_writer", start_pos=0)
            pool.free_request_blocks("cow_writer", record_stream_event=False)

            m_cow = client.get("/metrics").json()
            assert m_cow["kv_cow_events"] >= 1
            assert m_cow["kv_cow_block_copies"] >= 1
            assert m_cow["kv_copy_count"] == 0

        # Standalone RadixPrefixCache clone fallback still tracks dense kv_copy_count > 0
        dense_rc = RadixPrefixCache(max_entries=8)
        k_d = torch.zeros((1, 2, 16, 32))
        v_d = torch.zeros((1, 2, 16, 32))
        dense_rc.insert(list(range(16)), {0: (k_d, v_d)}, torch.zeros((1, 1)), tenant_id="t1")
        mlen, cloned, _ = dense_rc.match_prefix(list(range(20)), tenant_id="t1")
        assert mlen == 16 and cloned is not None and dense_rc.kv_copy_count == 1
    finally:
        sched.close(timeout_s=2.0)
        del rt, pool
        torch.cuda.empty_cache()
