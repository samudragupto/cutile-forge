"""Phase 25 failing repros committed BEFORE fixes (Rule 4)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from cutile_forge.engine.kv_cache import PagedKVCache
from cutile_forge.engine.radix_cache import RadixPrefixCache
from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from cutile_forge.runtime.native_kv_cache import NativePagedKVCache, cutile_kv_cache_write


def _fp64_gqa_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    _, h_q, _, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    kf = k.double().repeat_interleave(gqa, dim=1)
    vf = v.double().repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q.double(), kf.transpose(-2, -1)) / math.sqrt(float(d))
    return torch.matmul(torch.softmax(scores, dim=-1), vf)


def _per_token_e4m3_oracle(t: torch.Tensor) -> torch.Tensor:
    parts = []
    for i in range(t.shape[2]):
        sl = t[:, :, i : i + 1, :]
        sc = max(float(sl.abs().max().item()) / 448.0, 1e-6)
        q = (sl.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        parts.append((q.float() * sc).to(t.dtype))
    return torch.cat(parts, dim=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_repro_decode_pos_nonlinear_block_table() -> None:
    """Repro #1: attention_gqa_decode_pos_kernel must honor non-linear block_table."""
    torch.manual_seed(11)
    h_q, h_kv, d = 32, 8, 128
    k_src = torch.randn((1, h_kv, 33, d), device="cuda", dtype=torch.float16) * 0.25
    v_src = torch.randn((1, h_kv, 33, d), device="cuda", dtype=torch.float16) * 0.25
    q1 = torch.randn((1, h_q, 1, d), device="cuda", dtype=torch.float16) * 0.25

    npkv = NativePagedKVCache(
        1, h_kv, d, block_size=16, max_seq_len=64, max_batch_size=1, device="cuda"
    )
    npkv.k_pools[0].fill_(float("nan"))
    npkv.v_pools[0].fill_(float("nan"))
    perm = torch.tensor([[3, 1, 0, 2]], device="cuda", dtype=torch.int32)
    npkv.block_tables[0].copy_(perm)
    npkv._is_linear_mapping = False
    slots = torch.tensor(
        [int(perm[0, s // 16].item()) * 16 + (s % 16) for s in range(33)],
        device="cuda",
        dtype=torch.int32,
    )
    cutile_kv_cache_write(k_src, v_src, npkv.k_pools[0], npkv.v_pools[0], slots)
    pos_buf = torch.tensor([32], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q1)
    kwargs: dict[str, Any] = {
        "block_table": npkv.block_tables[0],
        "block_size": 16,
    }
    fused_attention_gqa_decode_pos(
        q1,
        npkv.k_pools[0],
        npkv.v_pools[0],
        pos_buf,
        max_kv_len=64,
        out=out,
        dynamic_loop=True,
        **kwargs,
    )
    ref = _fp64_gqa_oracle(q1, k_src, v_src)
    assert torch.isfinite(out).all()
    assert float((out.float() - ref.float()).abs().max().item()) < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_repro_native_kv_ensure_batch_capacity_preserves_live() -> None:
    """Repro #2: ensure_batch_capacity must preserve existing live KV slots."""
    torch.manual_seed(12)
    npkv = NativePagedKVCache(
        1, 8, 128, block_size=16, max_seq_len=32, max_batch_size=1, device="cuda"
    )
    k0 = torch.randn((1, 8, 8, 128), device="cuda", dtype=torch.float16)
    v0 = torch.randn((1, 8, 8, 128), device="cuda", dtype=torch.float16)
    npkv.append_and_get(0, k0, v0, start_pos=0)
    npkv.ensure_batch_capacity(4)
    k_after, v_after = npkv.get_kv(0, end_pos=8, batch_size=1)
    assert torch.equal(k_after, k0)
    assert torch.equal(v_after, v0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_repro_native_kv_fp8_per_token_scale_outliers() -> None:
    """Repro #3: NativePagedKVCache FP8 must preserve dynamic range with per-token scales."""
    torch.manual_seed(13)
    k_seq = torch.randn((1, 8, 48, 128), device="cuda", dtype=torch.float16)
    v_seq = torch.randn((1, 8, 48, 128), device="cuda", dtype=torch.float16)
    k_seq[:, :, 5, :] *= 600.0
    k_seq[:, :, 20, :] *= 0.001

    npkv = NativePagedKVCache(
        1,
        8,
        128,
        block_size=16,
        max_seq_len=64,
        max_batch_size=1,
        kv_dtype="fp8_e4m3fn",
        device="cuda",
    )
    kg, vg = npkv.append_and_get(0, k_seq, v_seq, start_pos=0)
    ideal_k = _per_token_e4m3_oracle(k_seq)
    ideal_v = _per_token_e4m3_oracle(v_seq)
    assert torch.equal(kg, ideal_k)
    assert torch.equal(vg, ideal_v)
    cos = float(F.cosine_similarity(kg.float().reshape(1, -1), k_seq.float().reshape(1, -1)).item())
    assert cos >= 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_repro_paged_kv_fp8_eviction_moves_scales_and_tracks_bytes() -> None:
    """Repro #4: PagedKVCache FP8 eviction must offload k_scales/v_scales off GPU and track bytes."""
    torch.manual_seed(14)
    k_seq = torch.randn((1, 8, 48, 128), device="cuda", dtype=torch.float16)
    v_seq = torch.randn((1, 8, 48, 128), device="cuda", dtype=torch.float16)
    pkv = PagedKVCache(
        1, 8, 128, page_size=16, kv_dtype="fp8_e4m3fn", gpu_budget_bytes=32896, device="cuda"
    )
    pkv.update(0, k_seq, v_seq)
    assert pkv.evictions > 0
    for page in pkv.pages.values():
        if not page.on_gpu:
            assert page.k_scales is not None and page.k_scales.device.type == "cpu"
            assert page.v_scales is not None and page.v_scales.device.type == "cpu"
    expected_gpu = sum(p.nbytes for p in pkv.pages.values() if p.on_gpu)
    assert pkv.gpu_used_bytes == expected_gpu
    kg, vg = pkv.get_kv(0)
    assert torch.equal(kg, _per_token_e4m3_oracle(k_seq))
    assert torch.equal(vg, _per_token_e4m3_oracle(v_seq))


def test_repro_bf16_kv_storage_roundtrip() -> None:
    """Repro #5: PagedKVCache and NativePagedKVCache must support BF16 KV storage."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(15)
    k = torch.randn((1, 4, 20, 64), device=dev, dtype=torch.bfloat16)
    v = torch.randn((1, 4, 20, 64), device=dev, dtype=torch.bfloat16)

    pkv = PagedKVCache(1, 4, 64, page_size=16, kv_dtype="bf16", device=dev, dtype=torch.bfloat16)
    pkv.update(0, k, v)
    kg, vg = pkv.get_kv(0)
    assert pkv.storage_dtype == torch.bfloat16
    assert torch.equal(kg, k) and torch.equal(vg, v)

    npkv = NativePagedKVCache(
        1, 4, 64, block_size=16, max_seq_len=32, max_batch_size=1, kv_dtype="bf16", device=dev
    )
    kng, vng = npkv.append_and_get(0, k, v, start_pos=0)
    assert npkv.storage_dtype == torch.bfloat16
    assert torch.equal(kng, k) and torch.equal(vng, v)


def test_repro_radix_prefix_isolation_by_tenant_and_config() -> None:
    """Repro #6: RadixPrefixCache must isolate entries by tenant, revision, dtype, and window."""
    rc: Any = RadixPrefixCache(max_entries=16)
    toks = list(range(10, 42))
    kv = {0: (torch.ones((1, 2, 32, 64)), torch.ones((1, 2, 32, 64)))}
    logits = torch.zeros((1, 1, 100))

    rc.insert(
        toks,
        kv,
        logits,
        tenant_id="tenant_a",
        model_revision="rev1",
        kv_dtype="fp16",
        sliding_window=4096,
    )
    hit_a, _, _ = rc.match_prefix(
        toks, tenant_id="tenant_a", model_revision="rev1", kv_dtype="fp16", sliding_window=4096
    )
    hit_b, _, _ = rc.match_prefix(
        toks, tenant_id="tenant_b", model_revision="rev1", kv_dtype="fp16", sliding_window=4096
    )
    hit_r2, _, _ = rc.match_prefix(
        toks, tenant_id="tenant_a", model_revision="rev2", kv_dtype="fp16", sliding_window=4096
    )
    hit_fp8, _, _ = rc.match_prefix(
        toks,
        tenant_id="tenant_a",
        model_revision="rev1",
        kv_dtype="fp8_e4m3fn",
        sliding_window=4096,
    )
    hit_sw, _, _ = rc.match_prefix(
        toks, tenant_id="tenant_a", model_revision="rev1", kv_dtype="fp16", sliding_window=0
    )
    # Fail closed if tenant/revision identity is empty
    rc.insert(
        toks, kv, logits, tenant_id="", model_revision="rev1", kv_dtype="fp16", sliding_window=4096
    )
    hit_empty, _, _ = rc.match_prefix(
        toks, tenant_id="", model_revision="rev1", kv_dtype="fp16", sliding_window=4096
    )

    assert hit_a == len(toks)
    assert (hit_b, hit_r2, hit_fp8, hit_sw, hit_empty) == (0, 0, 0, 0, 0)
