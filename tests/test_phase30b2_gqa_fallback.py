"""Phase 30 B2 tests for CUTILE_FORCE_UNGROUPED_GQA=1 fallback and G > 16 dispatch/parity."""

from __future__ import annotations

import pytest
import torch

from cutile_forge.kernels.attention_gqa import fused_attention_gqa_decode_pos
from tests.test_phase29d_gqa_parity import _assert_parity, _head_expanded_ref_fp64

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for CuTile GQA"
)


@pytest.mark.parametrize(
    "h_q,h_kv",
    [
        (9, 3),  # 3:1
        (32, 8),  # 4:1
        (14, 2),  # 7:1
        (8, 1),  # 8:1
    ],
)
def test_30b2_force_ungrouped_gqa_flag_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, h_q: int, h_kv: int
) -> None:
    """CUTILE_FORCE_UNGROUPED_GQA=1 must bypass grouped decode and match head-expanded & grouped outputs."""
    import cuda.tile as ct

    launched: list[tuple[str, tuple[int, ...]]] = []
    orig_launch = ct.launch

    def _wrapped_launch(stream, grid, kernel, args):  # type: ignore[no-untyped-def]
        fn = getattr(kernel, "_pyfunc", kernel)
        launched.append((getattr(fn, "__name__", str(kernel)), tuple(grid)))
        return orig_launch(stream, grid, kernel, args)

    monkeypatch.setattr(ct, "launch", _wrapped_launch)

    torch.manual_seed(3020 + h_q * 10 + h_kv)
    bsz, block_size, max_blocks, d_head = 2, 16, 16, 128
    num_pool_blocks = 48
    total_slots = num_pool_blocks * block_size

    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=torch.float16) * 0.4
    k_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.4
    v_pool = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=torch.float16) * 0.4
    perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
    bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
    pos_ptr = torch.tensor([111, 207], device="cuda", dtype=torch.int32)

    # Default (flag unset): grouped decode launches (1, bsz * h_kv, 1)
    monkeypatch.delenv("CUTILE_FORCE_UNGROUPED_GQA", raising=False)
    out_grouped = torch.empty_like(q)
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_blocks * block_size,
        out=out_grouped,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    torch.cuda.synchronize()
    assert launched[-1] == ("attention_gqa_grouped_decode_pos_kernel", (1, bsz * h_kv, 1))

    # Flag enabled: ungrouped decode launches (1, bsz * h_q, 1)
    launched.clear()
    monkeypatch.setenv("CUTILE_FORCE_UNGROUPED_GQA", "1")
    out_forced = torch.empty_like(q)
    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_blocks * block_size,
        out=out_forced,
        block_table=bt,
        block_size=block_size,
        shared_pool=True,
    )
    torch.cuda.synchronize()

    names = [name for name, _ in launched]
    assert "attention_gqa_decode_pos_kernel" in names, launched
    assert "attention_gqa_grouped_decode_pos_kernel" not in names, launched
    assert launched[-1] == ("attention_gqa_decode_pos_kernel", (1, bsz * h_q, 1))

    ref = _head_expanded_ref_fp64(
        q, k_pool, v_pool, pos_ptr, block_table=bt, block_size=block_size, shared_pool=True
    )
    _assert_parity(out_forced, ref, min_cos=0.99999, max_diff=0.015)
    _assert_parity(out_forced, out_grouped.to(torch.float64), min_cos=0.999999, max_diff=0.005)


@pytest.mark.parametrize("d_head", [64, 128])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("dtype_mode", ["fp16", "bf16", "fp8_e4m3fn"])
def test_30b2_g_gt_16_automatic_ungrouped_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, d_head: int, paged: bool, dtype_mode: str
) -> None:
    """Synthetic G=32 (H_q=64, H_kv=2) must auto-dispatch to attention_gqa_decode_pos_kernel & match FP64 ref."""
    import cuda.tile as ct

    monkeypatch.delenv("CUTILE_FORCE_UNGROUPED_GQA", raising=False)
    launched: list[tuple[str, tuple[int, ...]]] = []
    orig_launch = ct.launch

    def _wrapped_launch(stream, grid, kernel, args):  # type: ignore[no-untyped-def]
        fn = getattr(kernel, "_pyfunc", kernel)
        launched.append((getattr(fn, "__name__", str(kernel)), tuple(grid)))
        return orig_launch(stream, grid, kernel, args)

    monkeypatch.setattr(ct, "launch", _wrapped_launch)

    torch.manual_seed(3029 + d_head + int(paged) * 7 + len(dtype_mode))
    bsz, h_q, h_kv = 2, 64, 2
    q_dtype = torch.bfloat16 if dtype_mode == "bf16" else torch.float16
    q = torch.randn((bsz, h_q, 1, d_head), device="cuda", dtype=q_dtype) * 0.4
    out = torch.empty_like(q)

    block_size = 16
    if paged:
        max_blocks = 16
        num_pool_blocks = 48
        total_slots = num_pool_blocks * block_size
        k_fp = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=q_dtype) * 0.4
        v_fp = torch.randn((1, h_kv, total_slots, d_head), device="cuda", dtype=q_dtype) * 0.4
        perm = torch.randperm(num_pool_blocks, device="cuda", dtype=torch.int32)
        bt = torch.stack([perm[:max_blocks], perm[max_blocks : 2 * max_blocks]], dim=0)
        pos_ptr = torch.tensor([115, 211], device="cuda", dtype=torch.int32)
        max_kv_len = max_blocks * block_size
        sw = 64
    else:
        max_kv_len = 256
        k_fp = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=q_dtype) * 0.4
        v_fp = torch.randn((bsz, h_kv, max_kv_len, d_head), device="cuda", dtype=q_dtype) * 0.4
        bt = None
        pos_ptr = torch.tensor([115, 211], device="cuda", dtype=torch.int32)
        sw = 0

    if dtype_mode == "fp8_e4m3fn":
        slots_dim = k_fp.shape[2]
        rows_dim = k_fp.shape[0]
        k_abs = k_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
        v_abs = v_fp.float().abs().amax(dim=(1, 3)).clamp(min=1e-4)
        k_sc = k_abs / 224.0
        v_sc = v_abs / 224.0
        k_pool = (k_fp.float() / k_sc.view(rows_dim, 1, slots_dim, 1)).to(torch.float8_e4m3fn)
        v_pool = (v_fp.float() / v_sc.view(rows_dim, 1, slots_dim, 1)).to(torch.float8_e4m3fn)
    else:
        k_pool, v_pool = k_fp, v_fp
        k_sc = v_sc = None

    fused_attention_gqa_decode_pos(
        q,
        k_pool,
        v_pool,
        pos_ptr,
        max_kv_len=max_kv_len,
        out=out,
        dynamic_loop=True,
        sliding_window=sw,
        block_table=bt,
        block_size=block_size,
        k_scales=k_sc,
        v_scales=v_sc,
        shared_pool=paged,
    )
    torch.cuda.synchronize()

    names = [name for name, _ in launched]
    assert names == ["attention_gqa_decode_pos_kernel"], launched
    assert launched[0][1] == (1, bsz * h_q, 1)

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
        shared_pool=paged,
    )
    min_cos = 0.9995 if dtype_mode == "fp8_e4m3fn" else 0.99999
    max_diff = 0.15 if dtype_mode == "fp8_e4m3fn" else (0.04 if dtype_mode == "bf16" else 0.015)
    _assert_parity(out, ref, min_cos=min_cos, max_diff=max_diff)
