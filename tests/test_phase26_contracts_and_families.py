"""Phase 26 unit tests: contracts, fallback visibility, kernels, and all 6 architecture families."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from cutile_forge.engine.kv_cache import PagedKVCache
from cutile_forge.models import (
    ArchitectureConfigContract,
    AudioSeq2SeqExecutor,
    AudioSeq2SeqGraph,
    CLIPVisionProjectionStage,
    DispatchAuditSession,
    GraphValidationContract,
    NativeDispatchViolationError,
    Seq2SeqDecoderBlock,
    SiglipMAPHeadStage,
    UnifiedModelExecutor,
    UnsupportedArchitectureFeatureError,
    ViTEncoderBlock,
    WeightMappingContract,
    build_model_graph,
    compute_cosine_fp64,
    init_synthetic_weights,
)


def test_architecture_contract_rejects_unsupported_features() -> None:
    """Contract must fail fast on unsupported features and deferred distributed configs."""
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "deepseek_v2", "use_mla": True})
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "llama", "trust_remote_code": True})
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "llama", "world_size": 2})
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate(
            {"model_type": "llama", "num_attention_heads": 8, "num_key_value_heads": 3}
        )
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "llama", "hidden_act": "mish"})
    with pytest.raises(UnsupportedArchitectureFeatureError):
        ArchitectureConfigContract.validate({"model_type": "unknown_arch_xyz"})


def test_dispatch_audit_rejects_fallback_by_default_and_marks_non_native_when_allowed() -> None:
    """Fallback cannot be silent: default raises; opt-in marks native_execution=False."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn((8, 16), device=dev, dtype=torch.float32)
    b = torch.randn((16, 8), device=dev, dtype=torch.float32)

    with pytest.raises(NativeDispatchViolationError):
        with DispatchAuditSession("fallback_demo", allow_fallback=False, enforce=True):
            _ = torch.matmul(a, b)

    with DispatchAuditSession(
        "fallback_demo", allow_fallback=True, min_cutile_launches=0, enforce=True
    ) as sess:
        _ = torch.matmul(a, b)
    assert sess.metadata.native_execution is False
    assert (
        "aten.mm.default" in sess.metadata.fallback_ops
        or "aten.matmul.default" in sess.metadata.fallback_ops
    )


def test_weight_and_graph_validation_contracts() -> None:
    """Graph and WeightMapping contracts must validate compatible graphs and catch missing keys."""
    g = build_model_graph(
        "gemma",
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
    )
    w = init_synthetic_weights(g, seed=1, device="cpu", dtype=torch.float32)
    GraphValidationContract.validate(g)
    WeightMappingContract.validate(g, w)

    bad_w = dict(w)
    bad_w["blocks"] = []
    with pytest.raises(ValueError):
        WeightMappingContract.validate(g, bad_w)


@pytest.mark.parametrize(
    "name,overrides",
    [
        (
            "gemma",
            {
                "vocab_size": 128,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
            },
        ),
        (
            "phi3",
            {
                "vocab_size": 128,
                "hidden_size": 192,
                "intermediate_size": 384,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 96,
                "sliding_window": 16,
            },
        ),
        (
            "phi",
            {
                "vocab_size": 128,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "partial_rotary_factor": 0.5,
            },
        ),
        (
            "qwen2_moe",
            {
                "vocab_size": 128,
                "hidden_size": 128,
                "intermediate_size": 128,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "norm_topk_prob": False,
            },
        ),
    ],
)
def test_decoder_and_moe_variants_paged_decode_cross_page_and_audit(
    name: str, overrides: dict
) -> None:
    """All new decoder & MoE variants match reference and pass cross-page decode + dispatch audit."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    g = build_model_graph(name, **overrides)
    w = init_synthetic_weights(g, seed=7, device=dev, dtype=dt)
    ex = UnifiedModelExecutor(g)

    torch.manual_seed(7)
    ids = torch.randint(0, 128, (1, 18), device=dev, dtype=torch.long)  # crosses page_size=16!
    kv = PagedKVCache(
        g.num_layers,
        g.blocks[0].num_key_value_heads,
        g.blocks[0].head_dim,
        page_size=16,
        device=dev,
        dtype=dt,
    )

    with torch.no_grad():
        ref_full = ex.reference_forward(w, input_ids=ids)
        _ = ex.forward(w, input_ids=ids[:, :15], kv_cache=kv, pos_offset=0)
        _ = ex.forward(w, input_ids=ids[:, 15:16], kv_cache=kv, pos_offset=15)  # page boundary!
        _ = ex.forward(w, input_ids=ids[:, 16:17], kv_cache=kv, pos_offset=16)  # page 1!
        if dev == "cuda":
            out_step, audit, _ = ex.forward_with_audit(
                w, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17
            )
            assert audit["native_execution"] is True
            assert audit["total_forbidden_compute"] == 0, audit["forbidden_compute_ops"]
            assert audit["total_cutile_launches"] > 0
        else:
            out_step = ex.forward(w, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17)

    cos = float(F.cosine_similarity(out_step[0, -1].float(), ref_full[0, -1].float(), dim=0).item())
    diff = float((out_step[0, -1].float() - ref_full[0, -1].float()).abs().max().item())
    assert cos >= 0.999 and diff < 5e-2, f"{name} mismatch: cos={cos}, diff={diff}"


def test_vision_map_pooler_clip_proj_smolvlm_and_pixart_native() -> None:
    """Test SigLIP MAP head, CLIP projection, SmolVLM (Idefics3), and PixArt native dispatch + parity."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    torch.manual_seed(17)

    # 1. SigLIP MAP Head
    g_sig = build_model_graph(
        "siglip_vision",
        image_size=32,
        patch_size=16,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
    )
    g_sig.output_stage = SiglipMAPHeadStage(hidden_size=128, num_heads=4, mlp_dim=256)
    w_sig = init_synthetic_weights(g_sig, seed=17, device=dev, dtype=dt)
    ex_sig = UnifiedModelExecutor(g_sig)
    pix_sig = torch.randn((1, 3, 32, 32), device=dev, dtype=dt) * 0.25

    # 2. CLIP Visual Projection
    g_clip = build_model_graph(
        "clip_vision",
        image_size=28,
        patch_size=14,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
    )
    g_clip.output_stage = CLIPVisionProjectionStage(hidden_size=128, out_hidden_size=64)
    w_clip = init_synthetic_weights(g_clip, seed=18, device=dev, dtype=dt)
    ex_clip = UnifiedModelExecutor(g_clip)
    pix_clip = torch.randn((1, 3, 28, 28), device=dev, dtype=dt) * 0.25

    # 3. SmolVLM (Idefics3)
    g_vlm = build_model_graph(
        "idefics3",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vision_hidden_size=64,
        vision_intermediate_size=128,
        vision_num_layers=1,
        vision_num_heads=4,
        image_size=64,
        patch_size=16,
        scale_factor=4,
    )
    w_vlm = init_synthetic_weights(g_vlm, seed=19, device=dev, dtype=dt)
    ex_vlm = UnifiedModelExecutor(g_vlm)
    pix_vlm = torch.randn((1, 3, 64, 64), device=dev, dtype=dt) * 0.25
    ids_vlm = torch.randint(0, 256, (1, 5), device=dev, dtype=torch.long)

    # 4. PixArt Diffusion
    g_pix = build_model_graph(
        "pixart",
        sample_size=8,
        image_size=8,
        patch_size=2,
        in_channels=4,
        out_channels=8,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        cross_attention_dim=128,
    )
    w_pix = init_synthetic_weights(g_pix, seed=21, device=dev, dtype=dt)
    w_pix["diffusion_embed"]["t_proj_w"] = torch.randn((128, 6 * 128), device=dev, dtype=dt) * 0.02
    w_pix["diffusion_embed"]["t_proj_b"] = torch.zeros((6 * 128,), device=dev, dtype=dt)
    w_pix["diffusion_embed"]["cap_fc1_w"] = torch.randn((128, 128), device=dev, dtype=dt) * 0.02
    w_pix["diffusion_embed"]["cap_fc1_b"] = torch.zeros((128,), device=dev, dtype=dt)
    w_pix["diffusion_embed"]["cap_fc2_w"] = torch.randn((128, 128), device=dev, dtype=dt) * 0.02
    w_pix["diffusion_embed"]["cap_fc2_b"] = torch.zeros((128,), device=dev, dtype=dt)
    w_pix["adaln_table"] = torch.zeros((2, 128), device=dev, dtype=dt)
    ex_pix = UnifiedModelExecutor(g_pix)
    lat_pix = torch.randn((1, 4, 8, 8), device=dev, dtype=dt) * 0.25
    ts_pix = torch.tensor([250], device=dev, dtype=torch.long)
    cap_pix = torch.randn((1, 6, 128), device=dev, dtype=dt) * 0.25

    with torch.no_grad():
        for label, ex_i, w_i, kw in [
            ("siglip_map", ex_sig, w_sig, {"pixel_values": pix_sig}),
            ("clip_proj", ex_clip, w_clip, {"pixel_values": pix_clip}),
            ("idefics3", ex_vlm, w_vlm, {"input_ids": ids_vlm, "pixel_values": pix_vlm}),
            (
                "pixart",
                ex_pix,
                w_pix,
                {"pixel_values": lat_pix, "timesteps": ts_pix, "encoder_hidden_states": cap_pix},
            ),
        ]:
            ref = ex_i.reference_forward(w_i, **kw)
            _ = ex_i.forward(w_i, **kw)
            if dev == "cuda":
                out, audit, _ = ex_i.forward_with_audit(w_i, **kw)
                assert audit["native_execution"] is True
                assert (
                    audit["total_forbidden_compute"] == 0
                ), f"{label}: {audit['forbidden_compute_ops']}"
                assert audit["total_cutile_launches"] > 0
            else:
                out = ex_i.forward(w_i, **kw)
            cos = float(
                F.cosine_similarity(out.float().view(-1), ref.float().view(-1), dim=0).item()
            )
            assert cos >= 0.999, f"{label} cos={cos}"


def test_audio_seq2seq_whisper_and_s2t_encode_decode_generate() -> None:
    """AudioSeq2SeqExecutor runs full encode, cross-attn decode, and greedy generation natively."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    torch.manual_seed(33)

    for family in ("whisper", "speech_to_text"):
        d = 64
        g = AudioSeq2SeqGraph(
            name=f"synth_{family}",
            family=family,
            d_model=d,
            vocab_size=128,
            num_mel_bins=16,
            max_source_positions=64,
            max_target_positions=32,
            encoder_layers=[
                ViTEncoderBlock(
                    hidden_size=d,
                    mlp_dim=128,
                    num_attention_heads=4,
                    head_dim=16,
                    activation="relu" if family == "speech_to_text" else "gelu_erf",
                )
            ],
            decoder_layers=[
                Seq2SeqDecoderBlock(
                    hidden_size=d,
                    mlp_dim=128,
                    num_attention_heads=4,
                    head_dim=16,
                    activation="relu" if family == "speech_to_text" else "gelu_erf",
                )
            ],
            encoder_embed_scale=math.sqrt(d) if family == "speech_to_text" else 1.0,
            decoder_embed_scale=math.sqrt(d) if family == "speech_to_text" else 1.0,
            pos_offset_base=2 if family == "speech_to_text" else 0,
            activation="relu" if family == "speech_to_text" else "gelu_erf",
        )
        c1_out = 2 * d if family == "speech_to_text" else d
        c1_in = 16 if family == "speech_to_text" else 16
        c2_in = d if family == "speech_to_text" else d
        c2_out = 2 * d if family == "speech_to_text" else d

        def _rw(*sh: int) -> torch.Tensor:
            return (torch.randn(sh, dtype=torch.float32) * 0.03).to(device=dev, dtype=dt)

        w = {
            "audio_embed": {
                "conv1_w": _rw(c1_out, c1_in, 3),
                "conv1_b": torch.zeros(c1_out, device=dev, dtype=dt),
                "conv2_w": _rw(c2_out, c2_in, 3),
                "conv2_b": torch.zeros(c2_out, device=dev, dtype=dt),
                "pos_embed": _rw(64, d),
            },
            "encoder_blocks": [
                {
                    "ln1_w": torch.ones(d, device=dev, dtype=dt),
                    "ln1_b": torch.zeros(d, device=dev, dtype=dt),
                    "ln2_w": torch.ones(d, device=dev, dtype=dt),
                    "ln2_b": torch.zeros(d, device=dev, dtype=dt),
                    "wqkv": _rw(d, 3 * d),
                    "bqkv": torch.zeros(3 * d, device=dev, dtype=dt),
                    "wo": _rw(d, d),
                    "bo": torch.zeros(d, device=dev, dtype=dt),
                    "fc1_w": _rw(d, 128),
                    "fc1_b": torch.zeros(128, device=dev, dtype=dt),
                    "fc2_w": _rw(128, d),
                    "fc2_b": torch.zeros(d, device=dev, dtype=dt),
                }
            ],
            "enc_norm_w": torch.ones(d, device=dev, dtype=dt),
            "enc_norm_b": torch.zeros(d, device=dev, dtype=dt),
            "dec_embed_tokens": _rw(128, d),
            "dec_pos_embed": _rw(32, d),
            "decoder_blocks": [
                {
                    "sa_ln_w": torch.ones(d, device=dev, dtype=dt),
                    "sa_ln_b": torch.zeros(d, device=dev, dtype=dt),
                    "sa_wq": _rw(d, d),
                    "sa_wk": _rw(d, d),
                    "sa_wv": _rw(d, d),
                    "sa_wo": _rw(d, d),
                    "ca_ln_w": torch.ones(d, device=dev, dtype=dt),
                    "ca_ln_b": torch.zeros(d, device=dev, dtype=dt),
                    "cross_wq": _rw(d, d),
                    "cross_wk": _rw(d, d),
                    "cross_wv": _rw(d, d),
                    "cross_wo": _rw(d, d),
                    "ffn_ln_w": torch.ones(d, device=dev, dtype=dt),
                    "ffn_ln_b": torch.zeros(d, device=dev, dtype=dt),
                    "fc1_w": _rw(d, 128),
                    "fc1_b": torch.zeros(128, device=dev, dtype=dt),
                    "fc2_w": _rw(128, d),
                    "fc2_b": torch.zeros(d, device=dev, dtype=dt),
                }
            ],
            "dec_norm_w": torch.ones(d, device=dev, dtype=dt),
            "dec_norm_b": torch.zeros(d, device=dev, dtype=dt),
            "lm_head": _rw(d, 128),
        }
        feat = _rw(1, 32, 16) if family == "speech_to_text" else _rw(1, 16, 32)
        dec_start = torch.tensor([[1, 2]], device=dev, dtype=torch.long)
        ex = AudioSeq2SeqExecutor(g)

        with torch.no_grad():
            enc_ref = ex.encode(w, feat, use_cutile=False)
            log_ref = ex.decode(w, dec_start, encoder_hidden=enc_ref, use_cutile=False)
            # Warmup
            _ = ex.generate(w, feat, dec_start, max_new_tokens=4, use_cutile=True)
            if dev == "cuda":
                with DispatchAuditSession(f"audio_{family}", enforce=True) as sess:
                    toks, enc_cu, log_cu = ex.generate(
                        w, feat, dec_start, max_new_tokens=4, use_cutile=True
                    )
                assert (
                    sess.metadata.total_forbidden_compute == 0
                ), sess.metadata.forbidden_compute_ops
                assert sess.metadata.total_cutile_launches > 0
            else:
                toks, enc_cu, log_cu = ex.generate(
                    w, feat, dec_start, max_new_tokens=4, use_cutile=False
                )
            assert len(toks) == 6
            assert (
                F.cosine_similarity(enc_cu.float().view(-1), enc_ref.float().view(-1), dim=0)
                > 0.999
            )
            assert (
                F.cosine_similarity(log_cu.float().view(-1), log_ref.float().view(-1), dim=0)
                > 0.999
            )


def test_fp64_cosine_metric_sanity_unclamped() -> None:
    """FP64 cosine must stay within [-1.0, 1.0] without clamping where FP32 overflows 1.0."""
    # Exact reproduction of large FP16 tensor (1, 1500, 384 = 576k elements) where FP32 rounding > 1.0
    a = torch.full((1, 1500, 384), 0.3, dtype=torch.float16)
    c32 = float(F.cosine_similarity(a.float().reshape(-1), a.float().reshape(-1), dim=0).item())
    assert c32 > 1.0, f"Expected FP32 cosine overflow > 1.0 for reproduction, got {c32}"

    res = compute_cosine_fp64(a, a)
    assert -1.0 <= res["cosine_fp64"] <= 1.0
    assert res["cosine_fp64"] >= 0.999999999999
    assert -1.0 <= res["per_row_cos_mean_fp64"] <= 1.0
    assert -1.0 <= res["per_row_cos_min_fp64"] <= 1.0

    # Near-identical perturbed large tensor where FP32 still exceeds 1.0
    g = torch.Generator().manual_seed(0)
    b = (a.float() + torch.randn((1, 1500, 384), generator=g) * 1e-4).half()
    res_p = compute_cosine_fp64(a, b)
    assert -1.0 <= res_p["cosine_fp64"] <= 1.0
    assert res_p["cosine_fp64"] > 0.99999

    # Orthogonal and opposite vectors + shape mismatch error
    u = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float16)
    v = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float16)
    assert abs(compute_cosine_fp64(u, v)["cosine_fp64"]) < 1e-12
    assert abs(compute_cosine_fp64(u, -u)["cosine_fp64"] + 1.0) < 1e-12
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_cosine_fp64(u, torch.zeros((1, 4), dtype=torch.float16))


def test_multimodal_stage_counters_prefill_vs_cached_decode() -> None:
    """Explicit stage counters must show vision stages on prefill and 0 on cached decode."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    g = build_model_graph(
        "idefics3",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vision_hidden_size=64,
        vision_intermediate_size=128,
        vision_num_layers=2,
        vision_num_heads=4,
        image_size=64,
        patch_size=16,
        scale_factor=4,
    )
    w = init_synthetic_weights(g, seed=19, device=dev, dtype=dt)
    ex = UnifiedModelExecutor(g)
    pix = torch.randn((1, 3, 64, 64), device=dev, dtype=dt) * 0.25
    ids_p = torch.randint(0, 256, (1, 5), device=dev, dtype=torch.long)
    ids_d = torch.randint(0, 256, (1, 1), device=dev, dtype=torch.long)
    kv = PagedKVCache(2, 2, 32, page_size=16, device=dev, dtype=dt)

    with torch.no_grad():
        _ = ex.forward(w, input_ids=ids_p, pixel_values=pix)
        if dev == "cuda":
            _, aud_p, _ = ex.forward_with_audit(w, input_ids=ids_p, pixel_values=pix, kv_cache=kv)
            pos = kv.seq_lens_valid(0)
            _, aud_d, _ = ex.forward_with_audit(
                w, input_ids=ids_d, pixel_values=None, kv_cache=kv, pos_offset=pos
            )
            sc_p = aud_p["stage_call_counts"]
            sc_d = aud_d["stage_call_counts"]
        else:
            _ = ex.forward(w, input_ids=ids_p, pixel_values=pix, kv_cache=kv)
            sc_p = dict(ex.last_stage_counts)
            pos = kv.seq_lens_valid(0)
            _ = ex.forward(w, input_ids=ids_d, pixel_values=None, kv_cache=kv, pos_offset=pos)
            sc_d = dict(ex.last_stage_counts)
    assert sc_p["vision_patch_embed"] == 1
    assert sc_p["vision_encoder_block"] == 2
    assert sc_p["multimodal_projector"] == 1
    assert sc_p["decoder_block"] == 2
    assert sc_d.get("vision_patch_embed", 0) == 0
    assert sc_d.get("vision_encoder_block", 0) == 0
    assert sc_d.get("vision_post_layernorm", 0) == 0
    assert sc_d.get("multimodal_projector", 0) == 0
    assert sc_d["text_embedding"] == 1
    assert sc_d["decoder_block"] == 2
