"""Phase 29D parity and layout tests for GQA-aware decode attention against head-expanded reference."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from cutile_forge.models import DispatchAuditSession

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for CuTile GQA"
)


def _head_expanded_ref_fp64(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    pos_ptr: torch.Tensor,
    *,
    sliding_window: int = 0,
    block_table: torch.Tensor | None = None,
    block_size: int = 16,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    shared_pool: bool = False,
) -> torch.Tensor:
    """Exact FP64 reference replicating K/V heads `G = H_q // H_kv` times."""
    bsz, h_q, _, d_head = q.shape
    h_kv = k_pool.shape[1]
    gqa_ratio = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(d_head)
    outs: list[torch.Tensor] = []

    for b in range(bsz):
        cur_pos = int(pos_ptr[b].item())
        s_kv = cur_pos + 1
        min_k = max(0, cur_pos - sliding_window + 1) if sliding_window > 0 else 0
        pos_range = torch.arange(min_k, s_kv, device=q.device, dtype=torch.long)

        if block_table is not None or shared_pool:
            assert block_table is not None
            blk_idx = pos_range // block_size
            blk_off = pos_range % block_size
            slots = block_table[b, blk_idx].to(torch.long) * block_size + blk_off
            pool_row = 0 if shared_pool else b
            k_b = k_pool[pool_row, :, slots, :].to(torch.float64)
            v_b = v_pool[pool_row, :, slots, :].to(torch.float64)
            if k_scales is not None and v_scales is not None:
                k_sc = k_scales[pool_row, slots].to(torch.float64).view(1, -1, 1)
                v_sc = v_scales[pool_row, slots].to(torch.float64).view(1, -1, 1)
                k_b = k_b * k_sc
                v_b = v_b * v_sc
        else:
            k_b = k_pool[b, :, min_k:s_kv, :].to(torch.float64)
            v_b = v_pool[b, :, min_k:s_kv, :].to(torch.float64)
            if k_scales is not None and v_scales is not None:
                k_sc = k_scales[b, min_k:s_kv].to(torch.float64).view(1, -1, 1)
                v_sc = v_scales[b, min_k:s_kv].to(torch.float64).view(1, -1, 1)
                k_b = k_b * k_sc
                v_b = v_b * v_sc

        # Explicit head expansion from H_kv -> H_q (= H_kv * G)
        k_exp = k_b.repeat_interleave(gqa_ratio, dim=0)
        v_exp = v_b.repeat_interleave(gqa_ratio, dim=0)
        q_b = q[b, :, 0, :].to(torch.float64)

        scores = torch.einsum("hd,hsd->hs", q_b, k_exp) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hs,hsd->hd", probs, v_exp)
        outs.append(out_b.unsqueeze(1))

    return torch.stack(outs, dim=0)


def _assert_parity(
    got: torch.Tensor, ref_f64: torch.Tensor, *, min_cos: float, max_diff: float
) -> None:
    got_f64 = got.to(torch.float64).reshape(-1)
    ref_flat = ref_f64.reshape(-1)
    cos = float(F.cosine_similarity(got_f64.unsqueeze(0), ref_flat.unsqueeze(0)).item())
    diff = float((got_f64 - ref_flat).abs().max().item())
    assert cos >= min_cos, f"cosine {cos:.8f} < {min_cos}"
    assert diff <= max_diff, f"max_abs_diff {diff:.6f} > {max_diff}"


@pytest.mark.parametrize(
    "h_q,h_kv",
    [
        (4, 4),  # 1:1 MHA
        (9, 3),  # 3:1 non-power-of-two (SmolVLM-256M)
        (32, 8),  # 4:1 GQA (Mistral / Mixtral / Llama-3.2)
        (14, 2),  # 7:1 odd non-power-of-two (Qwen2.5-0.5B)
        (8, 1),  # 8:1 MQA/GQA (gemma-2b / Llama-2-70B)
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_29d_head_expanded_parity_all_group_sizes(h_q: int, h_kv: int, dtype: torch.dtype) -> None:
    """Decode attention matches head-expanded FP64 reference across G in {1, 3, 4, 7, 8}."""
    torch.manual_seed(2900 + h_q * 10 + h_kv)
    bsz, s_kv, d_head, max_kv_len = 2, 195, 64, 256
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=dtype) * 0.5
    k_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=dtype) * 0.5
    v_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=dtype) * 0.5
    pos_ptr = torch.tensor([s_kv - 1, s_kv - 33], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=out,
        dynamic_loop=True,
    )
    torch.cuda.synchronize()
    ref = _head_expanded_ref_fp64(q, k_pool, v_pool, pos_ptr)
    _assert_parity(out, ref, min_cos=0.99999, max_diff=(0.015 if dtype == torch.float16 else 0.04))


@pytest.mark.parametrize("h_q,h_kv", [(9, 3), (14, 2), (8, 1)])
@pytest.mark.parametrize("d_head", [64, 96, 128, 256])
def test_29d_padded_head_dim_and_odd_groups(h_q: int, h_kv: int, d_head: int) -> None:
    """Handles odd/non-pow2 G padded inside bq=16 and non-pow2 D=96 (d_pad=128) up to D=256."""
    torch.manual_seed(2910 + h_q + d_head)
    bsz, max_kv_len = 2, 192
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.4
    k_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=torch.float16) * 0.4
    v_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=torch.float16) * 0.4
    pos_ptr = torch.tensor([71, 145], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=out,
        dynamic_loop=True,
    )
    torch.cuda.synchronize()
    ref = _head_expanded_ref_fp64(q, k_pool, v_pool, pos_ptr)
    _assert_parity(out, ref, min_cos=0.99999, max_diff=0.015)


@pytest.mark.parametrize("h_q,h_kv", [(9, 3), (32, 8), (14, 2), (8, 1)])
def test_29d_non_contiguous_shuffled_page_tables_and_ragged_pos(h_q: int, h_kv: int) -> None:
    """Shared paged KV pool with non-contiguous per-request block permutations matches head-expanded ref."""
    torch.manual_seed(2920 + h_q)
    bsz, block_size, max_blocks, d_head = 4, 16, 20, 64
    num_pool_blocks = 128
    total_slots = num_pool_blocks * block_size

    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.5
    k_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.5
    v_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.5

    perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
    bt = torch.stack(
        [
            perm[0:max_blocks],
            perm[max_blocks : 2 * max_blocks],
            perm[2 * max_blocks : 3 * max_blocks],
            perm[3 * max_blocks : 4 * max_blocks],
        ],
        dim=0,
    )
    pos_ptr = torch.tensor([17, 63, 129, 255], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_blocks * block_size,
        out=out,
        dynamic_loop=True,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    torch.cuda.synchronize()
    ref = _head_expanded_ref_fp64(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    _assert_parity(out, ref, min_cos=0.99999, max_diff=0.015)


@pytest.mark.parametrize("h_q,h_kv", [(14, 2), (32, 8)])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_29d_sliding_window_and_fp8_scales(h_q: int, h_kv: int, use_fp8: bool) -> None:
    """Sliding window clipping + FP8 KV scales match head-expanded reference cleanly."""
    torch.manual_seed(2930 + h_q + int(use_fp8))
    bsz, block_size, max_blocks, d_head, sw = 2, 16, 24, 64, 128
    num_pool_blocks = 64
    total_slots = num_pool_blocks * block_size

    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.4
    k_fp = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.5
    v_fp = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.5

    if use_fp8:
        k_abs = k_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
        v_abs = v_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
        k_sc = k_abs / 224.0
        v_sc = v_abs / 224.0
        k_pool = (k_fp.float() / k_sc.view(1, 1, total_slots, 1)).to(torch.float8_e4m3fn)
        v_pool = (v_fp.float() / v_sc.view(1, 1, total_slots, 1)).to(torch.float8_e4m3fn)
    else:
        k_pool, v_pool = k_fp, v_fp
        k_sc = v_sc = None

    perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
    bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
    pos_ptr = torch.tensor([299, 130], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_blocks * block_size,
        out=out,
        dynamic_loop=True,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        k_scales=k_sc,
        v_scales=v_sc,
        shared_pool=True,
    )
    torch.cuda.synchronize()
    ref = _head_expanded_ref_fp64(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        k_scales=k_sc,
        v_scales=v_sc,
        shared_pool=True,
    )
    _assert_parity(
        out,
        ref,
        min_cos=(0.9995 if use_fp8 else 0.99999),
        max_diff=(0.15 if use_fp8 else 0.015),
    )


def test_29d_native_dispatch_zero_forbidden_aten_ops() -> None:
    """DispatchAuditSession confirms zero forbidden ATen fallbacks for grouped decode."""
    bsz, h_q, h_kv, d_head, max_blocks, block_size = 2, 14, 2, 64, 16, 16
    total_slots = 48 * block_size
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16)
    k_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16)
    v_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16)
    bt = torch.arange(bsz * max_blocks, device="cuda", dtype=torch.int32).view(bsz, max_blocks)
    pos_ptr = torch.tensor([111, 200], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    # Warmup compile before strict audit
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_blocks * block_size,
        out=out,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    torch.cuda.synchronize()

    with DispatchAuditSession("phase29d_gqa_decode", allow_fallback=False, enforce=True) as sess:
        fused_attention_gqa_decode_pos(
            q,
            k_pool,
            v_pool,
            pos_ptr,
            max_kv_len=max_blocks * block_size,
            out=out,
            block_table=bt,
            block_size=block_size,
            shared_pool=True,
        )
        torch.cuda.synchronize()
    assert int(sess.metadata.total_forbidden_compute) == 0, sess.metadata.forbidden_compute_ops
    assert int(sess.metadata.total_cutile_launches) == 1


@pytest.mark.parametrize(
    "h_q,h_kv",
    [
        (9, 3),  # 3:1
        (32, 8),  # 4:1
        (14, 2),  # 7:1
        (8, 1),  # 8:1
    ],
)
def test_29d_grouped_kernel_dispatch_assertion(
    monkeypatch: pytest.MonkeyPatch, h_q: int, h_kv: int
) -> None:
    """CI guard: G in {3, 4, 7, 8} must dispatch to grouped decode, never legacy per-Q-head."""
    import cuda.tile as ct

    launched: list[str] = []
    orig_launch = ct.launch

    def _wrapped_launch(stream, grid, kernel, args):  # type: ignore[no-untyped-def]
        fn = getattr(kernel, "_pyfunc", kernel)
        launched.append(getattr(fn, "__name__", str(kernel)))
        return orig_launch(stream, grid, kernel, args)

    monkeypatch.setattr(ct, "launch", _wrapped_launch)

    bsz, d_head, max_kv_len = 2, 64, 128
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16)
    k_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=torch.float16)
    v_pool = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=torch.float16)
    pos_ptr = torch.tensor([63, 95], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=out,
        dynamic_loop=True,
    )
    torch.cuda.synchronize()

    assert "attention_gqa_grouped_decode_pos_kernel" in launched, launched
    assert "attention_gqa_decode_pos_kernel" not in launched, launched
