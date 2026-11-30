"""Phase 26 failing repro tests committed before fixes (Stage 26A/26B)."""

from __future__ import annotations

import pytest
import torch

from cutile_forge.kernels.moe_fused import cutile_moe_router_topk
from cutile_forge.kernels.rmsnorm import cutile_rmsnorm
from cutile_forge.kernels.rope import apply_rope, precompute_rope_freqs
from cutile_forge.models import build_model_graph, get_model_spec
from cutile_forge.models.model_graph import SparseMoEBlock


def test_repro_rope_non_pow2_and_partial_rotary() -> None:
    """Repro 1: CuTile apply_rope fails on d_head=96 (half_d=48) and lacks rotary_dim/rotary_style."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    cos, sin = precompute_rope_freqs(16, 96, device=dev)
    x = torch.randn((1, 4, 4, 96), device=dev, dtype=dt)
    if dev == "cuda":
        out = apply_rope(x, cos, sin, rotary_style="half")
        assert out.shape == x.shape and torch.isfinite(out).all()
    else:
        import inspect

        sig = inspect.signature(apply_rope)
        assert "rotary_style" in sig.parameters and "rotary_dim" in sig.parameters


def test_repro_gemma_spec_and_unit_offset_rmsnorm() -> None:
    """Repro 2: Gemma architecture spec and unit_offset RMSNorm are missing."""
    spec = get_model_spec("gemma")
    assert spec.key == "gemma"
    import inspect

    assert "unit_offset" in inspect.signature(cutile_rmsnorm).parameters


def test_repro_moe_router_unnormalized_and_qwen_shared_gate() -> None:
    """Repro 3: MoE router/block lack norm_topk_prob=False, routed_scaling_factor, and shared_expert_gate."""
    import inspect

    sig = inspect.signature(cutile_moe_router_topk)
    assert "norm_topk_prob" in sig.parameters
    assert "routed_scaling_factor" in sig.parameters
    blk = SparseMoEBlock(hidden_size=256)
    assert hasattr(blk, "norm_topk_prob")
    assert hasattr(blk, "routed_scaling_factor")
    assert hasattr(blk, "has_shared_expert_gate")


def test_repro_whisper_seq2seq_decoder_and_cross_attention_missing() -> None:
    """Repro 4: Full audio encoder-decoder (decoder + cross-attention + generation) is missing."""
    from cutile_forge.models import AudioSeq2SeqExecutor, AudioSeq2SeqGraph  # type: ignore[attr-defined]

    assert AudioSeq2SeqGraph is not None and AudioSeq2SeqExecutor is not None
    assert get_model_spec("speech_to_text").key == "speech_to_text"


def test_repro_siglip_map_pooler_clip_proj_smolvlm_pixart_missing() -> None:
    """Repro 5: SigLIP MAP pooling, CLIP projection, Phi/Phi3, SmolVLM/Idefics3, and PixArt missing."""
    from cutile_forge.models import (  # type: ignore[attr-defined]
        PixArtBlock,
        SiglipMAPHeadStage,
    )

    assert SiglipMAPHeadStage is not None and PixArtBlock is not None
    for key in ("phi", "phi3", "idefics3", "pixart"):
        _ = build_model_graph(key)


def test_repro_contracts_reject_unsupported_and_expose_fallback() -> None:
    """Repro 6: contracts module must validate configs explicitly and expose fallback state."""
    from cutile_forge.models.contracts import (  # type: ignore[import-not-found]
        ArchitectureConfigContract,
        ExecutionMetadata,
        UnsupportedArchitectureFeatureError,
    )

    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "deepseek_v2", "use_mla": True})

    meta = ExecutionMetadata(architecture="demo", native_execution=True)
    meta.record_fallback("test.fallback")
    assert meta.native_execution is False
    assert meta.fallback_ops == ["test.fallback"]
