"""Phase 30 A1 repro test: FP8 E4M3 KV 256-token held-out parity on hel_0_mid_53."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Phase 30 A1 FP8 KV repro"
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT_PATH = REPO_ROOT / "phase29" / "workloads" / "heldout_prompts.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def _run_sched(
    sched: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    tenant_id: str = "tenant_heldout",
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
        out = await asyncio.wait_for(req.future, timeout=120.0)
        return list(out), int(req.matched_prefix_tokens)

    return asyncio.run(_go())


def test_phase30_a1_fp8_kv_256tok_hel_0_mid_53_parity() -> None:
    """Reproduces the 29G FP8 E4M3 KV 256-token cached vs uncached mismatch on hel_0_mid_53."""
    from transformers import AutoModelForCausalLM

    from cutile_forge.engine.radix_cache import BlockRadixPrefixCache
    from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime
    from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
    from cutile_forge.server.scheduler import ContinuousBatchScheduler

    hp = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))
    prompt = next(p for p in hp["prompts"] if p["id"] == "hel_0_mid_53")
    p_ids = [int(x) for x in prompt["token_ids"]]
    aligned_len = ((len(p_ids) - 1) // 16) * 16
    alt_seed = p_ids[:aligned_len] + [(t + 13) % 151640 for t in p_ids[aligned_len:]]

    hf_m = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16
    ).cuda()
    hf_m.eval()
    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=None, device="cuda", dtype=torch.float16
    )
    del hf_m
    gc.collect()
    torch.cuda.empty_cache()

    cfg = graph.blocks[0]
    pool = DynamicBlockPool(
        num_layers=len(graph.blocks),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        block_size=16,
        num_blocks=512,
        kv_dtype="fp8_e4m3fn",
        device="cuda",
    )
    brc = BlockRadixPrefixCache(pool)
    rt = NativeFP16DecoderRuntime(
        graph,
        weights,
        max_seq_len=4096,
        block_size=16,
        kv_dtype="fp8_e4m3fn",
        use_cuda_graph=True,
        max_batch_size=4,
        enable_prefix_cache=True,
        block_pool=pool,
    )
    ns_kw = {"model_revision": "qwen@fp8_e4m3fn", "kv_dtype": "fp8_e4m3fn"}
    sched_cold = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool,
        prefix_cache=None,
        prefix_namespace_kwargs=ns_kw,
    )
    sched_warm = ContinuousBatchScheduler(
        rt,
        max_batch_size=4,
        batch_wait_ms=0.5,
        block_pool=pool,
        prefix_cache=brc,
        prefix_namespace_kwargs=ns_kw,
    )

    try:
        _ = _run_sched(sched_warm, [1, 2, 3], max_tokens=4, allow_prefix_reuse=False)
        brc.clear()

        cold_out, cold_m = _run_sched(sched_cold, p_ids, max_tokens=256, allow_prefix_reuse=False)
        assert cold_m == 0 and len(cold_out) == 256

        brc.clear()
        _, m_seed = _run_sched(sched_warm, alt_seed, max_tokens=8, allow_prefix_reuse=True)
        assert m_seed == 0
        warm_partial_out, wp_m = _run_sched(
            sched_warm, p_ids, max_tokens=256, allow_prefix_reuse=True
        )
        assert wp_m == aligned_len and len(warm_partial_out) == 256
        partial_mm = sum(1 for a, b in zip(warm_partial_out, cold_out, strict=True) if a != b)

        brc.clear()
        _, _ = _run_sched(sched_warm, p_ids, max_tokens=8, allow_prefix_reuse=True)
        warm_ident_out, wi_m = _run_sched(
            sched_warm, p_ids, max_tokens=256, allow_prefix_reuse=True
        )
        assert wi_m == (len(p_ids) // 16) * 16 and len(warm_ident_out) == 256
        ident_mm = sum(1 for a, b in zip(warm_ident_out, cold_out, strict=True) if a != b)

        assert partial_mm == 0 and ident_mm == 0, (
            f"FP8 E4M3 KV 256-tok mismatch on hel_0_mid_53: "
            f"partial_mm={partial_mm}, ident_mm={ident_mm}"
        )
    finally:
        del sched_cold, sched_warm, rt, brc, pool, weights, graph
        gc.collect()
        torch.cuda.empty_cache()
