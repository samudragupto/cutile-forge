"""Declarative UnifiedModelGraph IR, TFG lowering, and portable executor.

Supports dense LLMs (Mistral, Llama-2/3, Qwen2), Sparse MoE models (Mixtral, DeepSeek-MoE,
Qwen2-MoE with shared + routed experts & single-GPU expert parallelism), Vision Transformers
(ViT, CLIP, SigLIP), Audio Encoders (Whisper), Multimodal pipelines (LLaVA: ViT -> 2-layer
GELU projector -> unified LLM prefill stream), and Diffusion models (DiT / UNet).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from cutile_forge.engine.kv_cache import PagedKVCache
from cutile_forge.forge.fusion_graph import DataTensor, FusionGraph, OpType, TileNode
from cutile_forge.forge.pass_manager import PassReport, default_pass_manager
from cutile_forge.kernels import (
    apply_rope,
    cutile_col_permute,
    cutile_conv2d,
    cutile_ew_add,
    cutile_ew_mul,
    cutile_gather,
    cutile_gelu,
    cutile_gelu_erf,
    cutile_gemm_fp16,
    cutile_layernorm,
    cutile_quick_gelu,
    cutile_relu,
    cutile_rmsnorm,
    cutile_scale,
    cutile_sigmoid,
    cutile_silu,
    cutile_timestep_embedding,
    fused_attention_gqa,
    fused_gemm_dequant,
    fused_moe_fp16_swiglu_native,
    fused_moe_int4_swiglu_native,
)

Modality = Literal["text", "vision", "audio", "multimodal", "diffusion"]


def compute_scaled_rope_freqs(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    rope_scaling: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(cos, sin)` tables supporting standard, Linear, NTK/YaRN, and Llama-3 RoPE."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    eff_theta = float(theta)
    scaling = rope_scaling or {}
    scale_type = str(scaling.get("rope_type", scaling.get("type", "none"))).lower()
    factor = float(scaling.get("factor", 1.0))

    if scale_type in ("ntk", "yarn") and factor > 1.0:
        eff_theta = eff_theta * (factor ** (head_dim / max(1.0, float(head_dim - 2))))

    inv_freq = 1.0 / (
        eff_theta
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )

    if scale_type == "llama3" and factor > 1.0:
        low_factor = float(scaling.get("low_freq_factor", 1.0))
        high_factor = float(scaling.get("high_freq_factor", 4.0))
        old_ctx = float(scaling.get("original_max_position_embeddings", 8192))
        low_wavelen = old_ctx / low_factor
        high_wavelen = old_ctx / high_factor
        wavelens = (2.0 * math.pi) / inv_freq
        scaled_parts: list[torch.Tensor] = []
        for idx in range(inv_freq.shape[0]):
            wl = float(wavelens[idx].item())
            freq_val = inv_freq[idx]
            if wl > low_wavelen:
                scaled_parts.append(freq_val / factor)
            elif wl < high_wavelen:
                scaled_parts.append(freq_val)
            else:
                smooth = (old_ctx / wl - low_factor) / max(1e-6, high_factor - low_factor)
                scaled_parts.append((1.0 - smooth) * (freq_val / factor) + smooth * freq_val)
        inv_freq = torch.stack(scaled_parts)
    elif scale_type == "linear" and factor > 1.0:
        inv_freq = inv_freq / factor

    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


# ---------------------------------------------------------------------------
# Declarative Graph Stages
# ---------------------------------------------------------------------------


@dataclass
class InputStage:
    """Base input stage for UnifiedModelGraph."""

    hidden_size: int


@dataclass
class TextEmbeddingStage(InputStage):
    """Token embedding table stage for decoder LLMs."""

    vocab_size: int = 32000
    embed_scale: float = 1.0


@dataclass
class VisionPatchEmbedStage(InputStage):
    """2D convolution patch embedding + class token / positional embedding stage."""

    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    use_cls_token: bool = True
    pre_layer_norm: bool = False
    layer_norm_eps: float = 1e-5

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def num_tokens(self) -> int:
        return self.num_patches + (1 if self.use_cls_token else 0)


@dataclass
class AudioConvEmbedStage(InputStage):
    """Whisper-style 2-layer Conv1d stem (`conv1 k=3 s=1 -> GELU -> conv2 k=3 s=2 -> GELU + pos_embed`)."""

    num_mel_bins: int = 80
    max_source_positions: int = 1500
    activation: Literal["gelu", "silu", "quick_gelu", "gelu_erf"] = "gelu_erf"


@dataclass
class DiffusionPatchEmbedStage(InputStage):
    """Diffusion Transformer (DiT) latent patch embedding + timestep conditioning MLP stage."""

    image_size: int = 32
    patch_size: int = 2
    in_channels: int = 4
    downscale_freq_shift: float = 1.0

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


@dataclass
class BlockStage:
    """Base transformer block stage."""

    hidden_size: int


@dataclass
class ViTEncoderBlock(BlockStage):
    """Bidirectional encoder block (Pre-LN + MHA + GELU MLP)."""

    mlp_dim: int = 3072
    num_attention_heads: int = 12
    head_dim: int = 64
    layer_norm_eps: float = 1e-5
    activation: Literal["gelu", "silu", "quick_gelu", "gelu_erf", "relu"] = "gelu"
    qkv_bias: bool = True


@dataclass
class MultimodalFusionStage(InputStage):
    """Combined vision encoder + projector + text embedding stage (LLaVA / SmolVLM)."""

    vocab_size: int = 32000
    vision_stage: VisionPatchEmbedStage = field(
        default_factory=lambda: VisionPatchEmbedStage(hidden_size=1024)
    )
    vision_blocks: list[ViTEncoderBlock] = field(default_factory=list)
    projector_hidden_size: int | None = None
    select_feature: str = "patch"
    vision_post_ln: bool = False
    connector_type: Literal["mlp2_gelu", "pixel_shuffle_linear"] = "mlp2_gelu"
    pixel_shuffle_scale: int = 4


@dataclass
class DenseTransformerBlock(BlockStage):
    """Decoder transformer block with GQA/MHA, RoPE/partial RoPE, SwiGLU/GeGLU/GELU, and optional bias."""

    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    norm_type: Literal["rmsnorm", "gemma_rmsnorm", "layernorm"] = "rmsnorm"
    activation: Literal["silu", "gelu", "gelu_new", "gelu_erf", "quick_gelu", "relu"] = "silu"
    mlp_type: Literal["gated", "standard"] = "gated"
    parallel_residual: bool = False
    rotary_dim: int | None = None
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    qkv_bias: bool = False
    attn_out_bias: bool = False
    mlp_bias: bool = False
    sliding_window: int | None = None


@dataclass
class SparseMoEBlock(BlockStage):
    """Mixture-of-Experts decoder block supporting routed + optional shared experts & EP partitions."""

    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_experts: int = 8
    top_k_experts: int = 2
    shared_expert_intermediate_size: int = 0
    ep_partitions: int = 1
    rms_norm_eps: float = 1e-5
    norm_type: Literal["rmsnorm", "gemma_rmsnorm", "layernorm"] = "rmsnorm"
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    qkv_bias: bool = False
    sliding_window: int | None = None
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    has_shared_expert_gate: bool = False


@dataclass
class DiTBlock(BlockStage):
    """Diffusion Transformer (DiT) block with AdaLN-Zero (`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`)."""

    mlp_dim: int = 1536
    num_attention_heads: int = 6
    head_dim: int = 64
    layer_norm_eps: float = 1e-6


@dataclass
class PixArtBlock(BlockStage):
    """PixArt-Alpha/Sigma Diffusion Transformer block (AdaLN-Single self-attn + text cross-attn + MLP)."""

    mlp_dim: int = 4608
    num_attention_heads: int = 16
    head_dim: int = 72
    cross_attention_dim: int = 1152
    layer_norm_eps: float = 1e-6
    attention_bias: bool = True


@dataclass
class OutputStage:
    """Base model output head stage."""

    hidden_size: int


@dataclass
class LMHeadStage(OutputStage):
    """Final normalization + vocabulary LM projection (optionally tied with input embeddings)."""

    vocab_size: int = 32000
    rms_norm_eps: float = 1e-5
    norm_type: Literal["rmsnorm", "gemma_rmsnorm", "layernorm"] = "rmsnorm"
    tie_word_embeddings: bool = False
    has_bias: bool = False


@dataclass
class VisionProjectionStage(OutputStage):
    """2-layer GELU MLP multimodal projector (LLaVA-style)."""

    out_hidden_size: int = 4096
    layer_norm_eps: float = 1e-5


@dataclass
class ClassifierHeadStage(OutputStage):
    """Vision classification head (`LN -> pool -> linear`)."""

    num_classes: int = 1000
    layer_norm_eps: float = 1e-5
    pool_type: Literal["cls", "mean", "none"] = "cls"


@dataclass
class SiglipMAPHeadStage(OutputStage):
    """SigLIP MultiheadAttentionPoolingHead (`probe -> cross-attn -> LN -> residual+MLP -> [:, 0]`)."""

    num_heads: int = 12
    mlp_dim: int = 3072
    layer_norm_eps: float = 1e-6


@dataclass
class CLIPVisionProjectionStage(OutputStage):
    """CLIP `LN -> CLS pool -> visual_projection` stage."""

    out_hidden_size: int = 512
    layer_norm_eps: float = 1e-5


@dataclass
class EncoderOutputStage(OutputStage):
    """Final LayerNorm sequence output stage for audio/vision encoders (`(B, S, D)`)."""

    layer_norm_eps: float = 1e-5


@dataclass
class DiffusionOutputStage(OutputStage):
    """DiT final AdaLN + linear patch unpatchify stage (`(B, C_out, H, W)`)."""

    image_size: int = 32
    patch_size: int = 2
    out_channels: int = 4
    layer_norm_eps: float = 1e-6


# ---------------------------------------------------------------------------
# UnifiedModelGraph + TFG Lowering
# ---------------------------------------------------------------------------


@dataclass
class UnifiedModelGraph:
    """Architecture-agnostic declarative IR for LLMs, MoE, Vision, and Multimodal models."""

    name: str
    family: str
    modality: Modality
    input_stage: InputStage
    blocks: list[BlockStage]
    output_stage: OutputStage
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.blocks)

    def estimate_param_count(self) -> int:
        """Estimate total parameter count across input, block stack, and output stages."""
        total = 0
        if isinstance(self.input_stage, TextEmbeddingStage):
            total += self.input_stage.vocab_size * self.input_stage.hidden_size
        elif isinstance(self.input_stage, VisionPatchEmbedStage):
            p = self.input_stage.patch_size
            total += (
                self.input_stage.hidden_size * self.input_stage.in_channels * p * p
                + self.input_stage.num_tokens * self.input_stage.hidden_size
            )
        elif isinstance(self.input_stage, AudioConvEmbedStage):
            d = self.input_stage.hidden_size
            total += (
                d * self.input_stage.num_mel_bins * 3
                + d * d * 3
                + self.input_stage.max_source_positions * d
            )
        elif isinstance(self.input_stage, DiffusionPatchEmbedStage):
            d = self.input_stage.hidden_size
            p = self.input_stage.patch_size
            total += (
                d * self.input_stage.in_channels * p * p
                + self.input_stage.num_patches * d
                + 2 * d * d
            )
        elif isinstance(self.input_stage, MultimodalFusionStage):
            total += self.input_stage.vocab_size * self.input_stage.hidden_size
            vs = self.input_stage.vision_stage
            total += (
                vs.hidden_size * vs.in_channels * vs.patch_size * vs.patch_size
                + vs.num_tokens * vs.hidden_size
            )
            for vb in self.input_stage.vision_blocks:
                total += 4 * vb.hidden_size * vb.hidden_size + 2 * vb.hidden_size * vb.mlp_dim
            proj_h = self.input_stage.projector_hidden_size or self.input_stage.hidden_size
            total += vs.hidden_size * proj_h + proj_h * self.input_stage.hidden_size

        for blk in self.blocks:
            d = blk.hidden_size
            if isinstance(blk, DenseTransformerBlock):
                kv = blk.num_key_value_heads * blk.head_dim
                q_dim = blk.num_attention_heads * blk.head_dim
                total += d * q_dim + 2 * d * kv + q_dim * d + 3 * d * blk.intermediate_size
            elif isinstance(blk, SparseMoEBlock):
                kv = blk.num_key_value_heads * blk.head_dim
                q_dim = blk.num_attention_heads * blk.head_dim
                total += d * q_dim + 2 * d * kv + q_dim * d
                total += d * blk.num_experts
                total += blk.num_experts * 3 * d * blk.intermediate_size
                if blk.shared_expert_intermediate_size > 0:
                    total += 3 * d * blk.shared_expert_intermediate_size
            elif isinstance(blk, ViTEncoderBlock):
                total += 4 * d * d + 2 * d * blk.mlp_dim
            elif isinstance(blk, (DiTBlock, PixArtBlock)):
                total += 10 * d * d + 2 * d * blk.mlp_dim

        if isinstance(self.output_stage, LMHeadStage):
            if not self.output_stage.tie_word_embeddings:
                total += self.output_stage.hidden_size * self.output_stage.vocab_size
        elif isinstance(self.output_stage, VisionProjectionStage):
            total += self.output_stage.hidden_size * self.output_stage.out_hidden_size * 2
        elif isinstance(self.output_stage, (ClassifierHeadStage, SiglipMAPHeadStage)):
            num_cls = getattr(self.output_stage, "num_classes", self.output_stage.hidden_size)
            total += self.output_stage.hidden_size * num_cls
        elif isinstance(self.output_stage, CLIPVisionProjectionStage):
            total += self.output_stage.hidden_size * self.output_stage.out_hidden_size
        elif isinstance(self.output_stage, EncoderOutputStage):
            total += 2 * self.output_stage.hidden_size
        elif isinstance(self.output_stage, DiffusionOutputStage):
            d = self.output_stage.hidden_size
            p = self.output_stage.patch_size
            total += 2 * d * d + d * (p * p * self.output_stage.out_channels)
        return total

    def to_fusion_graph(
        self,
        batch_size: int = 1,
        seq_len: int = 16,
        dtype: str = "float16",
        max_lowered_blocks: int = 4,
    ) -> FusionGraph:
        """Lower this declarative model graph into a validated Tile-Fusion Graph (`FusionGraph`)."""
        tokens = max(1, batch_size * seq_len)
        g = FusionGraph(name=f"umg_{self.name}")

        def _connect(src_id: str, dst_id: str, tensor: DataTensor) -> None:
            g.add_edge(src_id, dst_id, tensor)

        prev_id: str
        prev_tensor: DataTensor

        if isinstance(self.input_stage, MultimodalFusionStage):
            vs = self.input_stage.vision_stage
            img_t = DataTensor(
                "image_in", (batch_size, vs.in_channels, vs.image_size, vs.image_size), dtype, "hbm"
            )
            vis_tok = max(1, batch_size * vs.num_tokens)
            patch_out = DataTensor("patch_embeds", (vis_tok, vs.hidden_size), dtype, "hbm")
            g.add_node(
                TileNode(
                    node_id="input_vision_patch",
                    op_type=OpType.INPUT,
                    name="VisionPatchEmbed",
                    inputs=[img_t],
                    outputs=[patch_out],
                    attrs={"patch_size": vs.patch_size, "image_size": vs.image_size},
                )
            )
            proj_out = DataTensor(
                "vision_projected", (vis_tok, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="vision_projector",
                    op_type=OpType.GEMM,
                    name="VisionProjectorMLP",
                    inputs=[patch_out],
                    outputs=[proj_out],
                    attrs={"M": vis_tok, "N": self.input_stage.hidden_size, "K": vs.hidden_size},
                )
            )
            _connect("input_vision_patch", "vision_projector", patch_out)
            merged_tokens = vis_tok + tokens
            prev_tensor = DataTensor(
                "mm_tokens", (merged_tokens, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="mm_concat",
                    op_type=OpType.CUSTOM,
                    name="MultimodalConcat",
                    inputs=[proj_out],
                    outputs=[prev_tensor],
                    attrs={"vision_tokens": vis_tok, "text_tokens": tokens},
                )
            )
            _connect("vision_projector", "mm_concat", proj_out)
            prev_id = "mm_concat"
            eff_tokens = merged_tokens
        elif isinstance(self.input_stage, VisionPatchEmbedStage):
            vis_tok = max(1, batch_size * self.input_stage.num_tokens)
            prev_tensor = DataTensor(
                "patch_embeds", (vis_tok, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="input_patch_embed",
                    op_type=OpType.INPUT,
                    name="VisionPatchEmbed",
                    inputs=[],
                    outputs=[prev_tensor],
                    attrs={"patch_size": self.input_stage.patch_size},
                )
            )
            prev_id = "input_patch_embed"
            eff_tokens = vis_tok
        elif isinstance(self.input_stage, AudioConvEmbedStage):
            aud_tok = max(1, batch_size * seq_len)
            prev_tensor = DataTensor(
                "audio_embeds", (aud_tok, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="input_audio_conv",
                    op_type=OpType.INPUT,
                    name="AudioConvEmbed",
                    inputs=[],
                    outputs=[prev_tensor],
                    attrs={"num_mel_bins": self.input_stage.num_mel_bins},
                )
            )
            prev_id = "input_audio_conv"
            eff_tokens = aud_tok
        elif isinstance(self.input_stage, DiffusionPatchEmbedStage):
            dif_tok = max(1, batch_size * self.input_stage.num_patches)
            prev_tensor = DataTensor(
                "diffusion_patches", (dif_tok, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="input_diffusion_patch",
                    op_type=OpType.INPUT,
                    name="DiffusionPatchEmbed",
                    inputs=[],
                    outputs=[prev_tensor],
                    attrs={"patch_size": self.input_stage.patch_size},
                )
            )
            prev_id = "input_diffusion_patch"
            eff_tokens = dif_tok
        else:
            prev_tensor = DataTensor(
                "hidden_in", (tokens, self.input_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="input_embed",
                    op_type=OpType.INPUT,
                    name="TextEmbedding",
                    inputs=[],
                    outputs=[prev_tensor],
                    attrs={"vocab_size": getattr(self.input_stage, "vocab_size", 32000)},
                )
            )
            prev_id = "input_embed"
            eff_tokens = tokens

        lowered_blocks = self.blocks[:max_lowered_blocks]
        for idx, blk in enumerate(lowered_blocks):
            d = blk.hidden_size
            prefix = f"B{idx}"

            if isinstance(blk, (DenseTransformerBlock, SparseMoEBlock)):
                qkv_dim = (blk.num_attention_heads + 2 * blk.num_key_value_heads) * blk.head_dim
                t_qkv = DataTensor(f"{prefix}_qkv", (eff_tokens, qkv_dim), dtype, "hbm")
                t_attn = DataTensor(f"{prefix}_attn", (eff_tokens, d), dtype, "hbm")
                t_o = DataTensor(f"{prefix}_o", (eff_tokens, d), dtype, "hbm")
                t_ln1 = DataTensor(f"{prefix}_ln1", (eff_tokens, d), dtype, "hbm")
                t_up = DataTensor(
                    f"{prefix}_ffn_up", (eff_tokens, blk.intermediate_size), dtype, "hbm"
                )
                t_act = DataTensor(
                    f"{prefix}_silu", (eff_tokens, blk.intermediate_size), dtype, "hbm"
                )
                t_down = DataTensor(f"{prefix}_ffn_down", (eff_tokens, d), dtype, "hbm")
                t_out = DataTensor(f"{prefix}_out", (eff_tokens, d), dtype, "hbm")

                n_qkv = f"{prefix}_qkv"
                n_attn = f"{prefix}_attn"
                n_o = f"{prefix}_o"
                n_ln1 = f"{prefix}_ln1"
                n_up = f"{prefix}_ffn_up"
                n_act = f"{prefix}_silu"
                n_down = f"{prefix}_ffn_down"
                n_out = f"{prefix}_ln_res"

                g.add_node(
                    TileNode(
                        node_id=n_qkv,
                        op_type=OpType.QKV_GEMM,
                        name="QKV GEMM",
                        inputs=[prev_tensor],
                        outputs=[t_qkv],
                        attrs={"M": eff_tokens, "N": qkv_dim, "K": d, "qkv_bias": blk.qkv_bias},
                    )
                )
                _connect(prev_id, n_qkv, prev_tensor)

                g.add_node(
                    TileNode(
                        node_id=n_attn,
                        op_type=OpType.ATTENTION_GQA,
                        name="GQA Attention",
                        inputs=[t_qkv],
                        outputs=[t_attn],
                        attrs={
                            "n_heads": blk.num_attention_heads,
                            "n_kv_heads": blk.num_key_value_heads,
                            "head_dim": blk.head_dim,
                            "rope_theta": blk.rope_theta,
                            "sliding_window": blk.sliding_window,
                        },
                    )
                )
                _connect(n_qkv, n_attn, t_qkv)

                g.add_node(
                    TileNode(
                        node_id=n_o,
                        op_type=OpType.O_GEMM,
                        name="O GEMM",
                        inputs=[t_attn],
                        outputs=[t_o],
                        attrs={
                            "M": eff_tokens,
                            "N": d,
                            "K": blk.num_attention_heads * blk.head_dim,
                        },
                    )
                )
                _connect(n_attn, n_o, t_attn)

                g.add_node(
                    TileNode(
                        node_id=n_ln1,
                        op_type=OpType.LAYERNORM,
                        name="Norm",
                        inputs=[t_o],
                        outputs=[t_ln1],
                        attrs={"D": d},
                    )
                )
                _connect(n_o, n_ln1, t_o)

                ffn_attrs: dict[str, Any] = {
                    "M": eff_tokens,
                    "N": blk.intermediate_size,
                    "K": d,
                }
                if isinstance(blk, SparseMoEBlock):
                    ffn_attrs["num_experts"] = blk.num_experts
                    ffn_attrs["top_k_experts"] = blk.top_k_experts
                    ffn_attrs["shared_expert_intermediate_size"] = (
                        blk.shared_expert_intermediate_size
                    )

                g.add_node(
                    TileNode(
                        node_id=n_up,
                        op_type=OpType.FFN_UP_GEMM,
                        name="MoE Gate+Up" if isinstance(blk, SparseMoEBlock) else "FFN-up GEMM",
                        inputs=[t_ln1],
                        outputs=[t_up],
                        attrs=ffn_attrs,
                    )
                )
                _connect(n_ln1, n_up, t_ln1)

                act_op = (
                    OpType.GELU
                    if isinstance(blk, DenseTransformerBlock) and blk.activation == "gelu"
                    else OpType.SILU
                )
                g.add_node(
                    TileNode(
                        node_id=n_act,
                        op_type=act_op,
                        name="Act",
                        inputs=[t_up],
                        outputs=[t_act],
                        attrs={"D": blk.intermediate_size},
                    )
                )
                _connect(n_up, n_act, t_up)

                g.add_node(
                    TileNode(
                        node_id=n_down,
                        op_type=OpType.FFN_DOWN_GEMM,
                        name="MoE Down" if isinstance(blk, SparseMoEBlock) else "FFN-down GEMM",
                        inputs=[t_act],
                        outputs=[t_down],
                        attrs={"M": eff_tokens, "N": d, "K": blk.intermediate_size},
                    )
                )
                _connect(n_act, n_down, t_act)

                g.add_node(
                    TileNode(
                        node_id=n_out,
                        op_type=OpType.LAYERNORM_RESIDUAL,
                        name="PostNorm+Residual",
                        inputs=[t_down, t_o],
                        outputs=[t_out],
                        attrs={"D": d},
                    )
                )
                _connect(n_down, n_out, t_down)
                _connect(n_o, n_out, t_o)
                prev_id, prev_tensor = n_out, t_out

            elif isinstance(blk, (ViTEncoderBlock, DiTBlock, PixArtBlock)):
                t_ln1 = DataTensor(f"{prefix}_vit_ln1", (eff_tokens, d), dtype, "hbm")
                t_qkv = DataTensor(f"{prefix}_vit_qkv", (eff_tokens, 3 * d), dtype, "hbm")
                t_attn = DataTensor(f"{prefix}_vit_attn", (eff_tokens, d), dtype, "hbm")
                t_up = DataTensor(f"{prefix}_vit_fc1", (eff_tokens, blk.mlp_dim), dtype, "hbm")
                t_gelu = DataTensor(f"{prefix}_vit_gelu", (eff_tokens, blk.mlp_dim), dtype, "hbm")
                t_out = DataTensor(f"{prefix}_vit_out", (eff_tokens, d), dtype, "hbm")

                g.add_node(
                    TileNode(f"{prefix}_ln1", OpType.LAYERNORM, "ViT LN1", [prev_tensor], [t_ln1])
                )
                _connect(prev_id, f"{prefix}_ln1", prev_tensor)
                g.add_node(
                    TileNode(
                        f"{prefix}_qkv",
                        OpType.QKV_GEMM,
                        "ViT QKV",
                        [t_ln1],
                        [t_qkv],
                        attrs={"M": eff_tokens, "N": 3 * d, "K": d},
                    )
                )
                _connect(f"{prefix}_ln1", f"{prefix}_qkv", t_ln1)
                g.add_node(
                    TileNode(
                        f"{prefix}_attn",
                        OpType.ATTENTION_GQA,
                        "ViT MHA",
                        [t_qkv],
                        [t_attn],
                        attrs={"bidirectional": True, "n_heads": blk.num_attention_heads},
                    )
                )
                _connect(f"{prefix}_qkv", f"{prefix}_attn", t_qkv)
                g.add_node(
                    TileNode(
                        f"{prefix}_fc1",
                        OpType.GEMM,
                        "ViT MLP FC1",
                        [t_attn],
                        [t_up],
                        attrs={"M": eff_tokens, "N": blk.mlp_dim, "K": d},
                    )
                )
                _connect(f"{prefix}_attn", f"{prefix}_fc1", t_attn)
                g.add_node(TileNode(f"{prefix}_gelu", OpType.GELU, "ViT GELU", [t_up], [t_gelu]))
                _connect(f"{prefix}_fc1", f"{prefix}_gelu", t_up)
                g.add_node(
                    TileNode(
                        f"{prefix}_fc2",
                        OpType.GEMM,
                        "ViT MLP FC2",
                        [t_gelu],
                        [t_out],
                        attrs={"M": eff_tokens, "N": d, "K": blk.mlp_dim},
                    )
                )
                _connect(f"{prefix}_gelu", f"{prefix}_fc2", t_gelu)
                prev_id, prev_tensor = f"{prefix}_fc2", t_out

        if isinstance(self.output_stage, LMHeadStage):
            out_t = DataTensor("logits", (eff_tokens, self.output_stage.vocab_size), dtype, "hbm")
            g.add_node(
                TileNode(
                    node_id="output_lm_head",
                    op_type=OpType.GEMM,
                    name="LMHead",
                    inputs=[prev_tensor],
                    outputs=[out_t],
                    attrs={
                        "M": eff_tokens,
                        "N": self.output_stage.vocab_size,
                        "K": self.output_stage.hidden_size,
                    },
                )
            )
            _connect(prev_id, "output_lm_head", prev_tensor)
            g.graph_outputs = ["output_lm_head"]
        elif isinstance(self.output_stage, VisionProjectionStage):
            out_t = DataTensor(
                "mm_projected", (eff_tokens, self.output_stage.out_hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="output_vision_proj",
                    op_type=OpType.GEMM,
                    name="VisionProjector",
                    inputs=[prev_tensor],
                    outputs=[out_t],
                    attrs={
                        "M": eff_tokens,
                        "N": self.output_stage.out_hidden_size,
                        "K": self.output_stage.hidden_size,
                    },
                )
            )
            _connect(prev_id, "output_vision_proj", prev_tensor)
            g.graph_outputs = ["output_vision_proj"]
        elif isinstance(
            self.output_stage, (ClassifierHeadStage, SiglipMAPHeadStage, CLIPVisionProjectionStage)
        ):
            out_n = getattr(
                self.output_stage,
                "num_classes",
                getattr(self.output_stage, "out_hidden_size", self.output_stage.hidden_size),
            )
            out_t = DataTensor("class_logits", (batch_size, out_n), dtype, "hbm")
            g.add_node(
                TileNode(
                    node_id="output_classifier",
                    op_type=OpType.GEMM,
                    name="ClassifierHead",
                    inputs=[prev_tensor],
                    outputs=[out_t],
                    attrs={
                        "M": batch_size,
                        "N": out_n,
                        "K": self.output_stage.hidden_size,
                    },
                )
            )
            _connect(prev_id, "output_classifier", prev_tensor)
            g.graph_outputs = ["output_classifier"]
        elif isinstance(self.output_stage, (EncoderOutputStage, DiffusionOutputStage)):
            out_t = DataTensor(
                "encoder_out", (eff_tokens, self.output_stage.hidden_size), dtype, "hbm"
            )
            g.add_node(
                TileNode(
                    node_id="output_encoder_ln",
                    op_type=OpType.LAYERNORM,
                    name="EncoderOutputNorm",
                    inputs=[prev_tensor],
                    outputs=[out_t],
                    attrs={"D": self.output_stage.hidden_size},
                )
            )
            _connect(prev_id, "output_encoder_ln", prev_tensor)
            g.graph_outputs = ["output_encoder_ln"]

        g.validate()
        return g

    def compile_tfg(
        self,
        batch_size: int = 1,
        seq_len: int = 16,
        dtype: str = "float16",
    ) -> tuple[FusionGraph, PassReport]:
        """Lower to TFG and execute the default CuTileForge optimization pipeline."""
        tfg = self.to_fusion_graph(batch_size=batch_size, seq_len=seq_len, dtype=dtype)
        report = default_pass_manager().run(tfg)
        return tfg, report

    def summary(self) -> dict[str, Any]:
        block_types = sorted({type(b).__name__ for b in self.blocks})
        return {
            "name": self.name,
            "family": self.family,
            "modality": self.modality,
            "num_layers": self.num_layers,
            "block_types": block_types,
            "input_stage": type(self.input_stage).__name__,
            "output_stage": type(self.output_stage).__name__,
            "estimated_params": self.estimate_param_count(),
        }


# ---------------------------------------------------------------------------
# Weight Initialization & Portable Executor (CUDA CuTile + Reference PyTorch)
# ---------------------------------------------------------------------------


def _rand_weight(
    shape: tuple[int, ...],
    gen: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    scale: float = 0.05,
) -> torch.Tensor:
    w = torch.randn(shape, generator=gen, dtype=torch.float32) * scale
    return w.to(device=device, dtype=dtype)


def _init_block_weights(
    blk: BlockStage,
    gen: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    d = blk.hidden_size
    if isinstance(blk, DenseTransformerBlock):
        q_dim = blk.num_attention_heads * blk.head_dim
        kv_dim = blk.num_key_value_heads * blk.head_dim
        bw: dict[str, Any] = {
            "in_norm_w": torch.ones(d, device=device, dtype=dtype),
            "post_norm_w": torch.ones(d, device=device, dtype=dtype),
            "wq": _rand_weight((d, q_dim), gen, device, dtype),
            "wk": _rand_weight((d, kv_dim), gen, device, dtype),
            "wv": _rand_weight((d, kv_dim), gen, device, dtype),
            "wo": _rand_weight((q_dim, d), gen, device, dtype),
            "w_up": _rand_weight((d, blk.intermediate_size), gen, device, dtype),
            "w_down": _rand_weight((blk.intermediate_size, d), gen, device, dtype),
        }
        if blk.mlp_type == "gated":
            bw["w_gate"] = _rand_weight((d, blk.intermediate_size), gen, device, dtype)
        if blk.norm_type == "layernorm":
            bw["in_norm_b"] = torch.zeros(d, device=device, dtype=dtype)
            if not blk.parallel_residual:
                bw["post_norm_b"] = torch.zeros(d, device=device, dtype=dtype)
        if blk.qkv_bias:
            bw["bq"] = _rand_weight((q_dim,), gen, device, dtype, 0.02)
            bw["bk"] = _rand_weight((kv_dim,), gen, device, dtype, 0.02)
            bw["bv"] = _rand_weight((kv_dim,), gen, device, dtype, 0.02)
        if blk.attn_out_bias:
            bw["bo"] = torch.zeros(d, device=device, dtype=dtype)
        if blk.mlp_bias:
            bw["b_up"] = torch.zeros(blk.intermediate_size, device=device, dtype=dtype)
            bw["b_down"] = torch.zeros(d, device=device, dtype=dtype)
        return bw

    if isinstance(blk, SparseMoEBlock):
        q_dim = blk.num_attention_heads * blk.head_dim
        kv_dim = blk.num_key_value_heads * blk.head_dim
        experts = [
            {
                "w_gate": _rand_weight((d, blk.intermediate_size), gen, device, dtype),
                "w_up": _rand_weight((d, blk.intermediate_size), gen, device, dtype),
                "w_down": _rand_weight((blk.intermediate_size, d), gen, device, dtype),
            }
            for _ in range(blk.num_experts)
        ]
        bw = {
            "in_norm_w": torch.ones(d, device=device, dtype=dtype),
            "post_norm_w": torch.ones(d, device=device, dtype=dtype),
            "wq": _rand_weight((d, q_dim), gen, device, dtype),
            "wk": _rand_weight((d, kv_dim), gen, device, dtype),
            "wv": _rand_weight((d, kv_dim), gen, device, dtype),
            "wo": _rand_weight((q_dim, d), gen, device, dtype),
            "router": _rand_weight((d, blk.num_experts), gen, device, dtype),
            "experts": experts,
        }
        if blk.qkv_bias:
            bw["bq"] = _rand_weight((q_dim,), gen, device, dtype, 0.02)
            bw["bk"] = _rand_weight((kv_dim,), gen, device, dtype, 0.02)
            bw["bv"] = _rand_weight((kv_dim,), gen, device, dtype, 0.02)
        if blk.shared_expert_intermediate_size > 0:
            bw["shared_expert"] = {
                "w_gate": _rand_weight(
                    (d, blk.shared_expert_intermediate_size), gen, device, dtype
                ),
                "w_up": _rand_weight((d, blk.shared_expert_intermediate_size), gen, device, dtype),
                "w_down": _rand_weight(
                    (blk.shared_expert_intermediate_size, d), gen, device, dtype
                ),
            }
        if blk.has_shared_expert_gate:
            bw["se_gate_w"] = _rand_weight((d, 1), gen, device, dtype)
        return bw

    if isinstance(blk, ViTEncoderBlock):
        return {
            "ln1_w": torch.ones(d, device=device, dtype=dtype),
            "ln1_b": torch.zeros(d, device=device, dtype=dtype),
            "ln2_w": torch.ones(d, device=device, dtype=dtype),
            "ln2_b": torch.zeros(d, device=device, dtype=dtype),
            "wqkv": _rand_weight((d, 3 * d), gen, device, dtype),
            "bqkv": torch.zeros(3 * d, device=device, dtype=dtype),
            "wo": _rand_weight((d, d), gen, device, dtype),
            "bo": torch.zeros(d, device=device, dtype=dtype),
            "fc1_w": _rand_weight((d, blk.mlp_dim), gen, device, dtype),
            "fc1_b": torch.zeros(blk.mlp_dim, device=device, dtype=dtype),
            "fc2_w": _rand_weight((blk.mlp_dim, d), gen, device, dtype),
            "fc2_b": torch.zeros(d, device=device, dtype=dtype),
        }

    if isinstance(blk, DiTBlock):
        return {
            "adaln_w": _rand_weight((d, 6 * d), gen, device, dtype, 0.01),
            "adaln_b": torch.zeros(6 * d, device=device, dtype=dtype),
            "wqkv": _rand_weight((d, 3 * d), gen, device, dtype),
            "bqkv": torch.zeros(3 * d, device=device, dtype=dtype),
            "wo": _rand_weight((d, d), gen, device, dtype),
            "bo": torch.zeros(d, device=device, dtype=dtype),
            "fc1_w": _rand_weight((d, blk.mlp_dim), gen, device, dtype),
            "fc1_b": torch.zeros(blk.mlp_dim, device=device, dtype=dtype),
            "fc2_w": _rand_weight((blk.mlp_dim, d), gen, device, dtype),
            "fc2_b": torch.zeros(d, device=device, dtype=dtype),
        }

    if isinstance(blk, PixArtBlock):
        return {
            "scale_shift_table": torch.zeros((6, d), device=device, dtype=dtype),
            "wqkv": _rand_weight((d, 3 * d), gen, device, dtype),
            "bqkv": torch.zeros(3 * d, device=device, dtype=dtype),
            "wo": _rand_weight((d, d), gen, device, dtype),
            "bo": torch.zeros(d, device=device, dtype=dtype),
            "wq2": _rand_weight((d, d), gen, device, dtype),
            "bq2": torch.zeros(d, device=device, dtype=dtype),
            "wk2": _rand_weight((blk.cross_attention_dim, d), gen, device, dtype),
            "bk2": torch.zeros(d, device=device, dtype=dtype),
            "wv2": _rand_weight((blk.cross_attention_dim, d), gen, device, dtype),
            "bv2": torch.zeros(d, device=device, dtype=dtype),
            "wo2": _rand_weight((d, d), gen, device, dtype),
            "bo2": torch.zeros(d, device=device, dtype=dtype),
            "fc1_w": _rand_weight((d, blk.mlp_dim), gen, device, dtype),
            "fc1_b": torch.zeros(blk.mlp_dim, device=device, dtype=dtype),
            "fc2_w": _rand_weight((blk.mlp_dim, d), gen, device, dtype),
            "fc2_b": torch.zeros(d, device=device, dtype=dtype),
        }

    raise TypeError(f"Unsupported block type: {type(blk)}")


def init_synthetic_weights(
    graph: UnifiedModelGraph,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Create deterministic synthetic weights matching `graph` stages."""
    dev = torch.device(device)
    dt = dtype or (torch.float16 if dev.type == "cuda" else torch.float32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    weights: dict[str, Any] = {"blocks": []}

    def _init_vision_stage(vs: VisionPatchEmbedStage) -> dict[str, Any]:
        vw: dict[str, Any] = {
            "patch_w": _rand_weight(
                (vs.hidden_size, vs.in_channels, vs.patch_size, vs.patch_size), gen, dev, dt
            ),
            "patch_b": torch.zeros(vs.hidden_size, device=dev, dtype=dt),
            "pos_embed": _rand_weight((1, vs.num_tokens, vs.hidden_size), gen, dev, dt, 0.02),
        }
        if vs.use_cls_token:
            vw["cls_token"] = _rand_weight((1, 1, vs.hidden_size), gen, dev, dt, 0.02)
        if vs.pre_layer_norm:
            vw["pre_ln_w"] = torch.ones(vs.hidden_size, device=dev, dtype=dt)
            vw["pre_ln_b"] = torch.zeros(vs.hidden_size, device=dev, dtype=dt)
        return vw

    if isinstance(graph.input_stage, TextEmbeddingStage):
        weights["embed_tokens"] = _rand_weight(
            (graph.input_stage.vocab_size, graph.input_stage.hidden_size), gen, dev, dt
        )
    elif isinstance(graph.input_stage, VisionPatchEmbedStage):
        weights["vision_embed"] = _init_vision_stage(graph.input_stage)
    elif isinstance(graph.input_stage, AudioConvEmbedStage):
        ast = graph.input_stage
        d = ast.hidden_size
        weights["audio_embed"] = {
            "conv1_w": _rand_weight((d, ast.num_mel_bins, 3), gen, dev, dt),
            "conv1_b": torch.zeros(d, device=dev, dtype=dt),
            "conv2_w": _rand_weight((d, d, 3), gen, dev, dt),
            "conv2_b": torch.zeros(d, device=dev, dtype=dt),
            "pos_embed": _rand_weight((ast.max_source_positions, d), gen, dev, dt, 0.02),
        }
    elif isinstance(graph.input_stage, DiffusionPatchEmbedStage):
        dst = graph.input_stage
        d = dst.hidden_size
        weights["diffusion_embed"] = {
            "patch_w": _rand_weight(
                (d, dst.in_channels, dst.patch_size, dst.patch_size), gen, dev, dt
            ),
            "patch_b": torch.zeros(d, device=dev, dtype=dt),
            "pos_embed": _rand_weight((1, dst.num_patches, d), gen, dev, dt, 0.02),
            "t_fc1_w": _rand_weight((d, d), gen, dev, dt),
            "t_fc1_b": torch.zeros(d, device=dev, dtype=dt),
            "t_fc2_w": _rand_weight((d, d), gen, dev, dt),
            "t_fc2_b": torch.zeros(d, device=dev, dtype=dt),
        }
    elif isinstance(graph.input_stage, MultimodalFusionStage):
        weights["embed_tokens"] = _rand_weight(
            (graph.input_stage.vocab_size, graph.input_stage.hidden_size), gen, dev, dt
        )
        weights["vision_embed"] = _init_vision_stage(graph.input_stage.vision_stage)
        weights["vision_blocks"] = [
            _init_block_weights(vb, gen, dev, dt) for vb in graph.input_stage.vision_blocks
        ]
        vs_h = graph.input_stage.vision_stage.hidden_size
        if graph.input_stage.vision_post_ln:
            weights["vision_norm_w"] = torch.ones(vs_h, device=dev, dtype=dt)
            weights["vision_norm_b"] = torch.zeros(vs_h, device=dev, dtype=dt)
        if graph.input_stage.connector_type == "pixel_shuffle_linear":
            s_f = graph.input_stage.pixel_shuffle_scale
            weights["projector"] = {
                "fc1_w": _rand_weight(
                    (vs_h * s_f * s_f, graph.input_stage.hidden_size), gen, dev, dt
                ),
            }
        else:
            proj_h = graph.input_stage.projector_hidden_size or graph.input_stage.hidden_size
            weights["projector"] = {
                "fc1_w": _rand_weight((vs_h, proj_h), gen, dev, dt),
                "fc1_b": torch.zeros(proj_h, device=dev, dtype=dt),
                "fc2_w": _rand_weight((proj_h, graph.input_stage.hidden_size), gen, dev, dt),
                "fc2_b": torch.zeros(graph.input_stage.hidden_size, device=dev, dtype=dt),
            }

    weights["blocks"] = [_init_block_weights(b, gen, dev, dt) for b in graph.blocks]

    if isinstance(graph.output_stage, LMHeadStage):
        weights["norm_w"] = torch.ones(graph.output_stage.hidden_size, device=dev, dtype=dt)
        if graph.output_stage.norm_type == "layernorm":
            weights["norm_b"] = torch.zeros(graph.output_stage.hidden_size, device=dev, dtype=dt)
        if graph.output_stage.tie_word_embeddings and "embed_tokens" in weights:
            weights["lm_head"] = weights["embed_tokens"].t().contiguous()
        else:
            weights["lm_head"] = _rand_weight(
                (graph.output_stage.hidden_size, graph.output_stage.vocab_size), gen, dev, dt
            )
        if graph.output_stage.has_bias:
            weights["lm_head_b"] = torch.zeros(graph.output_stage.vocab_size, device=dev, dtype=dt)
    elif isinstance(graph.output_stage, VisionProjectionStage):
        h = graph.output_stage.hidden_size
        oh = graph.output_stage.out_hidden_size
        weights["norm_w"] = torch.ones(h, device=dev, dtype=dt)
        weights["norm_b"] = torch.zeros(h, device=dev, dtype=dt)
        weights["proj_fc1_w"] = _rand_weight((h, oh), gen, dev, dt)
        weights["proj_fc1_b"] = torch.zeros(oh, device=dev, dtype=dt)
        weights["proj_fc2_w"] = _rand_weight((oh, oh), gen, dev, dt)
        weights["proj_fc2_b"] = torch.zeros(oh, device=dev, dtype=dt)
    elif isinstance(graph.output_stage, ClassifierHeadStage):
        weights["norm_w"] = torch.ones(graph.output_stage.hidden_size, device=dev, dtype=dt)
        weights["norm_b"] = torch.zeros(graph.output_stage.hidden_size, device=dev, dtype=dt)
        weights["cls_w"] = _rand_weight(
            (graph.output_stage.hidden_size, graph.output_stage.num_classes), gen, dev, dt
        )
        weights["cls_b"] = torch.zeros(graph.output_stage.num_classes, device=dev, dtype=dt)
    elif isinstance(graph.output_stage, SiglipMAPHeadStage):
        d = graph.output_stage.hidden_size
        m_d = graph.output_stage.mlp_dim
        weights["norm_w"] = torch.ones(d, device=dev, dtype=dt)
        weights["norm_b"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_probe"] = _rand_weight((1, 1, d), gen, dev, dt, 0.02)
        weights["pool_wq"] = _rand_weight((d, d), gen, dev, dt)
        weights["pool_bq"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_wk"] = _rand_weight((d, d), gen, dev, dt)
        weights["pool_bk"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_wv"] = _rand_weight((d, d), gen, dev, dt)
        weights["pool_bv"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_wo"] = _rand_weight((d, d), gen, dev, dt)
        weights["pool_bo"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_ln_w"] = torch.ones(d, device=dev, dtype=dt)
        weights["pool_ln_b"] = torch.zeros(d, device=dev, dtype=dt)
        weights["pool_fc1_w"] = _rand_weight((d, m_d), gen, dev, dt)
        weights["pool_fc1_b"] = torch.zeros(m_d, device=dev, dtype=dt)
        weights["pool_fc2_w"] = _rand_weight((m_d, d), gen, dev, dt)
        weights["pool_fc2_b"] = torch.zeros(d, device=dev, dtype=dt)
    elif isinstance(graph.output_stage, CLIPVisionProjectionStage):
        d = graph.output_stage.hidden_size
        oh = graph.output_stage.out_hidden_size
        weights["norm_w"] = torch.ones(d, device=dev, dtype=dt)
        weights["norm_b"] = torch.zeros(d, device=dev, dtype=dt)
        weights["visual_proj_w"] = _rand_weight((d, oh), gen, dev, dt)
    elif isinstance(graph.output_stage, EncoderOutputStage):
        weights["norm_w"] = torch.ones(graph.output_stage.hidden_size, device=dev, dtype=dt)
        weights["norm_b"] = torch.zeros(graph.output_stage.hidden_size, device=dev, dtype=dt)
    elif isinstance(graph.output_stage, DiffusionOutputStage):
        d = graph.output_stage.hidden_size
        out_dim = (
            graph.output_stage.patch_size
            * graph.output_stage.patch_size
            * graph.output_stage.out_channels
        )
        weights["adaln_out_w"] = _rand_weight((d, 2 * d), gen, dev, dt, 0.01)
        weights["adaln_out_b"] = torch.zeros(2 * d, device=dev, dtype=dt)
        weights["proj_out_w"] = _rand_weight((d, out_dim), gen, dev, dt, 0.01)
        weights["proj_out_b"] = torch.zeros(out_dim, device=dev, dtype=dt)

    return weights


def _apply_rope_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_style: str = "interleaved",
    position_offset: int = 0,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    bsz, n_heads, seq_len, d_head = x.shape
    eff_dim = d_head if rotary_dim is None else int(rotary_dim)
    x_rot = x[..., :eff_dim] if eff_dim < d_head else x
    half_d = eff_dim // 2
    c = (
        cos[position_offset : position_offset + seq_len, :half_d]
        .float()
        .view(1, 1, seq_len, half_d)
    )
    s = (
        sin[position_offset : position_offset + seq_len, :half_d]
        .float()
        .view(1, 1, seq_len, half_d)
    )
    if rotary_style == "interleaved":
        x_pair = x_rot.float().view(bsz, n_heads, seq_len, half_d, 2)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        rot_out = torch.stack([o0, o1], dim=-1).reshape(bsz, n_heads, seq_len, eff_dim).to(x.dtype)
    else:
        x0 = x_rot[..., :half_d].float()
        x1 = x_rot[..., half_d:].float()
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        rot_out = torch.cat([o0, o1], dim=-1).to(x.dtype)
    if eff_dim < d_head:
        return torch.cat([rot_out, x[..., eff_dim:]], dim=-1)
    return rot_out


class UnifiedModelExecutor:
    """Portable executor running `UnifiedModelGraph` via CuTile kernels (CUDA) or PyTorch."""

    def __init__(self, graph: UnifiedModelGraph) -> None:
        self.graph = graph
        self._rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._tfreq_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self.last_stage_counts: dict[str, int] = {}

    def _inc_stage(self, stage_name: str, count: int = 1) -> None:
        self.last_stage_counts[stage_name] = self.last_stage_counts.get(stage_name, 0) + count

    def _rms_norm(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        use_cutile: bool,
        unit_offset: bool = False,
    ) -> torch.Tensor:
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            return cutile_rmsnorm(x, w, eps=eps, unit_offset=unit_offset)
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        wf = (1.0 + w.float()) if unit_offset else w.float()
        return ((x_f * torch.rsqrt(var + eps)) * wf).to(x.dtype)

    def _layer_norm(
        self,
        x: torch.Tensor,
        w: torch.Tensor | None,
        b: torch.Tensor | None,
        eps: float,
        use_cutile: bool,
    ) -> torch.Tensor:
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            return cutile_layernorm(x, w, bias=b, eps=eps)
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            w.float() if w is not None else None,
            b.float() if b is not None else None,
            eps,
        ).to(x.dtype)

    def _embed_tokens(
        self, ids: torch.Tensor, table: torch.Tensor, use_cutile: bool, embed_scale: float = 1.0
    ) -> torch.Tensor:
        if (
            use_cutile
            and table.is_cuda
            and table.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            emb = cutile_gather(table, ids)
        else:
            emb = F.embedding(ids, table)
        if abs(float(embed_scale) - 1.0) > 1e-6:
            # Match HF GemmaTextScaledWordEmbedding (normalizer cast to embed dtype, zero ATen ops)
            if (
                use_cutile
                and emb.is_cuda
                and emb.dtype in (torch.float16, torch.bfloat16, torch.float32)
            ):
                import struct

                if emb.dtype == torch.float16:
                    sc_val = float(struct.unpack("e", struct.pack("e", float(embed_scale)))[0])
                else:
                    sc_val = float(embed_scale)
                emb = cutile_scale(emb, sc_val)
            else:
                emb = emb * torch.tensor(embed_scale, dtype=emb.dtype, device=emb.device)
        return emb

    def _linear(
        self, x: torch.Tensor, w: Any, bias: torch.Tensor | None, use_cutile: bool
    ) -> torch.Tensor:
        from cutile_forge.engine.weight_loader import QuantLinearWeight

        shape_prefix = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if isinstance(w, QuantLinearWeight):
            n_out = w.qweight.shape[1]
            if use_cutile and x_2d.is_cuda and x_2d.dtype == torch.float16:
                x_p = cutile_col_permute(x_2d, w.perm) if w.perm is not None else x_2d
                out = fused_gemm_dequant(x_p, w.qweight, w.scales, w.zeros, group_size=w.group_size)
                if bias is not None:
                    out = cutile_ew_add(
                        out, bias.view(1, n_out).expand(out.shape[0], n_out).contiguous()
                    )
            else:
                from cutile_forge.kernels.gemm_dequant import unpack_int4_weights_torch

                w_fp = unpack_int4_weights_torch(
                    w.qweight, w.scales, w.zeros, group_size=w.group_size
                )
                x_p = x_2d[:, w.perm] if w.perm is not None else x_2d
                out = torch.matmul(x_p.float(), w_fp.float()).to(x.dtype)
                if bias is not None:
                    out = out + bias
            return out.view(*shape_prefix, n_out)

        if use_cutile and x_2d.is_cuda and x_2d.dtype == torch.float16 and w.dtype == torch.float16:
            out = cutile_gemm_fp16(x_2d, w, bias=bias)
        else:
            out = torch.matmul(x_2d.float(), w.float()).to(x.dtype)
            if bias is not None:
                out = out + bias
        return out.view(*shape_prefix, w.shape[-1])

    def _act(self, x: torch.Tensor, kind: str, use_cutile: bool) -> torch.Tensor:
        k = kind.lower()
        if use_cutile and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            if k == "quick_gelu":
                return cutile_quick_gelu(x)
            if k == "gelu_erf":
                return cutile_gelu_erf(x)
            if k == "relu":
                return cutile_relu(x)
            if k in ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh", "geglu"):
                return cutile_gelu(x)
            return cutile_silu(x)
        if k == "quick_gelu":
            return (x.float() * torch.sigmoid(1.702 * x.float())).to(x.dtype)
        if k == "gelu_erf":
            return F.gelu(x.float(), approximate="none").to(x.dtype)
        if k == "relu":
            return F.relu(x.float()).to(x.dtype)
        if k in ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh", "geglu"):
            return F.gelu(x.float(), approximate="tanh").to(x.dtype)
        return F.silu(x.float()).to(x.dtype)

    def _patch_embed_tokens(
        self,
        pixel_values: torch.Tensor,
        patch_w: torch.Tensor,
        patch_b: torch.Tensor | None,
        patch_size: int,
        use_cutile: bool,
    ) -> torch.Tensor:
        bsz, c_in, h_in, w_in = pixel_values.shape
        if (
            use_cutile
            and pixel_values.is_cuda
            and pixel_values.dtype == torch.float16
            and h_in % patch_size == 0
            and w_in % patch_size == 0
        ):
            gh, gw = h_in // patch_size, w_in // patch_size
            c_out = patch_w.shape[0]
            k_dim = c_in * patch_size * patch_size
            x_patches = (
                pixel_values.view(bsz, c_in, gh, patch_size, gw, patch_size)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(bsz * gh * gw, k_dim)
                .contiguous()
            )
            w_t = patch_w.view(c_out, k_dim).t().contiguous()
            out = cutile_gemm_fp16(x_patches, w_t)
            if patch_b is not None:
                out = out + patch_b
            return out.view(bsz, gh * gw, c_out)

        patches = F.conv2d(
            pixel_values.float(),
            patch_w.float(),
            bias=patch_b.float() if patch_b is not None else None,
            stride=patch_size,
            padding=0,
        )
        return patches.flatten(2).transpose(1, 2).to(pixel_values.dtype)

    def _run_vision_embed(
        self,
        pixel_values: torch.Tensor,
        vs: VisionPatchEmbedStage,
        vw: dict[str, Any],
        use_cutile: bool = True,
    ) -> torch.Tensor:
        bsz = pixel_values.shape[0]
        tokens = self._patch_embed_tokens(
            pixel_values, vw["patch_w"], vw.get("patch_b"), vs.patch_size, use_cutile
        )
        if vs.use_cls_token and "cls_token" in vw:
            cls = vw["cls_token"].expand(bsz, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        out = tokens + vw["pos_embed"][:, : tokens.shape[1], :]
        if vs.pre_layer_norm and "pre_ln_w" in vw:
            out = self._layer_norm(
                out, vw["pre_ln_w"], vw.get("pre_ln_b"), vs.layer_norm_eps, use_cutile
            )
        return out

    def _run_audio_embed(
        self,
        mel_features: torch.Tensor,
        ast: AudioConvEmbedStage,
        aw: dict[str, Any],
        use_cutile: bool = True,
    ) -> torch.Tensor:
        act_kind = str(getattr(ast, "activation", "gelu_erf"))
        if use_cutile and mel_features.is_cuda and mel_features.dtype == torch.float16:
            c1 = cutile_conv2d(
                mel_features.unsqueeze(2),
                aw["conv1_w"].unsqueeze(2),
                bias=aw["conv1_b"],
                stride=(1, 1),
                padding=(0, 1),
            ).squeeze(2)
            a1 = self._act(c1.transpose(1, 2).contiguous(), act_kind, use_cutile).transpose(1, 2)
            c2 = cutile_conv2d(
                a1.unsqueeze(2),
                aw["conv2_w"].unsqueeze(2),
                bias=aw["conv2_b"],
                stride=(1, 2),
                padding=(0, 1),
            ).squeeze(2)
            a2 = self._act(c2.transpose(1, 2).contiguous(), act_kind, use_cutile)
        else:
            c1 = F.conv1d(
                mel_features.float(),
                aw["conv1_w"].float(),
                bias=aw["conv1_b"].float(),
                stride=1,
                padding=1,
            ).to(mel_features.dtype)
            a1 = self._act(c1.transpose(1, 2).contiguous(), act_kind, use_cutile).transpose(1, 2)
            c2 = F.conv1d(
                a1.float(),
                aw["conv2_w"].float(),
                bias=aw["conv2_b"].float(),
                stride=2,
                padding=1,
            ).to(mel_features.dtype)
            a2 = self._act(c2.transpose(1, 2).contiguous(), act_kind, use_cutile)
        seq_len = a2.shape[1]
        return a2 + aw["pos_embed"][:seq_len, :].unsqueeze(0)

    def _timestep_embedding(
        self,
        timesteps: torch.Tensor,
        dim: int,
        dtype: torch.dtype,
        downscale_freq_shift: float = 1.0,
        flip_sin_to_cos: bool = True,
        use_cutile: bool = True,
    ) -> torch.Tensor:
        half = dim // 2
        denom = max(1.0, float(half) - float(downscale_freq_shift))
        f_key = (str(timesteps.device), half, float(downscale_freq_shift))
        freqs = self._tfreq_cache.get(f_key)
        if freqs is None:
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(0, half, device=timesteps.device, dtype=torch.float32)
                / denom
            )
            self._tfreq_cache[f_key] = freqs
        if use_cutile and timesteps.is_cuda:
            return cutile_timestep_embedding(
                timesteps, freqs, dtype=dtype, flip_sin_to_cos=flip_sin_to_cos
            )
        args = timesteps.float().view(-1, 1) * freqs.view(1, -1)
        pair = (
            [torch.cos(args), torch.sin(args)]
            if flip_sin_to_cos
            else [torch.sin(args), torch.cos(args)]
        )
        return torch.cat(pair, dim=-1).to(dtype)

    def _get_rope_cos_sin(
        self,
        need_len: int,
        eff_dim: int,
        theta: float,
        rope_scaling: dict[str, Any] | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale_key = repr(sorted(rope_scaling.items())) if isinstance(rope_scaling, dict) else "none"
        key = (str(device), str(dtype), eff_dim, float(theta), scale_key)
        cached = self._rope_cache.get(key)
        if cached is not None and cached[0].shape[0] >= need_len:
            return cached
        alloc_len = max(need_len, 2048)
        cos, sin = compute_scaled_rope_freqs(
            alloc_len, eff_dim, theta=theta, rope_scaling=rope_scaling, device=device, dtype=dtype
        )
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _add_tensors(self, a: torch.Tensor, b: torch.Tensor, use_cutile: bool) -> torch.Tensor:
        if use_cutile and a.is_cuda and a.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return cutile_ew_add(a, b.expand_as(a).contiguous())
        return a + b

    def _mul_tensors(self, a: torch.Tensor, b: torch.Tensor, use_cutile: bool) -> torch.Tensor:
        if use_cutile and a.is_cuda and a.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return cutile_ew_mul(a, b.expand_as(a).contiguous())
        return a * b

    def _dit_conditioning(
        self,
        t_emb_raw: torch.Tensor,
        class_labels: torch.Tensor | None,
        cond_weights: dict[str, Any],
        use_cutile: bool,
    ) -> torch.Tensor:
        t_h = self._act(
            self._linear(t_emb_raw, cond_weights["t_fc1_w"], cond_weights["t_fc1_b"], use_cutile),
            "silu",
            use_cutile,
        )
        cond = self._linear(t_h, cond_weights["t_fc2_w"], cond_weights["t_fc2_b"], use_cutile)
        if class_labels is not None and "class_embed" in cond_weights:
            cond = self._add_tensors(
                cond,
                self._embed_tokens(class_labels.long(), cond_weights["class_embed"], use_cutile),
                use_cutile,
            )
        return cond

    def _run_pixart_block(
        self,
        x: torch.Tensor,
        t_mod: torch.Tensor,
        cap_hidden: torch.Tensor | None,
        blk: PixArtBlock,
        bw: dict[str, Any],
        use_cutile: bool,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        mod = (bw["scale_shift_table"].unsqueeze(0) + t_mod.view(bsz, 6, d)).unbind(dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            m.unsqueeze(1) for m in mod
        ]

        ln1 = self._layer_norm(x, None, None, blk.layer_norm_eps, use_cutile)
        h1 = ln1 * (1.0 + scale_msa) + shift_msa
        qkv = self._linear(h1, bw["wqkv"], bw.get("bqkv"), use_cutile)
        q, k, v = qkv.view(bsz, seq_len, 3, blk.num_attention_heads, blk.head_dim).unbind(dim=2)
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            attn1 = fused_attention_gqa(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False
            )
        else:
            attn1 = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                is_causal=False,
            ).to(x.dtype)
        a1_out = self._linear(
            attn1.transpose(1, 2).contiguous().view(bsz, seq_len, d),
            bw["wo"],
            bw.get("bo"),
            use_cutile,
        )
        x = self._add_tensors(x, gate_msa * a1_out, use_cutile)

        # PixArt text cross-attention (diffusers norm_type="ada_norm_single": no norm2 before attn2)
        if cap_hidden is not None:
            s_cap = cap_hidden.shape[1]
            q2 = (
                self._linear(x, bw["wq2"], bw.get("bq2"), use_cutile)
                .view(bsz, seq_len, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
            )
            k2 = (
                self._linear(cap_hidden, bw["wk2"], bw.get("bk2"), use_cutile)
                .view(bsz, s_cap, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
            )
            v2 = (
                self._linear(cap_hidden, bw["wv2"], bw.get("bv2"), use_cutile)
                .view(bsz, s_cap, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
            )
            if use_cutile and x.is_cuda and x.dtype == torch.float16:
                attn2 = fused_attention_gqa(q2, k2, v2, causal=False)
            else:
                attn2 = F.scaled_dot_product_attention(
                    q2.float(), k2.float(), v2.float(), is_causal=False
                ).to(x.dtype)
            a2_out = self._linear(
                attn2.transpose(1, 2).contiguous().view(bsz, seq_len, d),
                bw["wo2"],
                bw.get("bo2"),
                use_cutile,
            )
            x = self._add_tensors(x, a2_out, use_cutile)

        ln2 = self._layer_norm(x, None, None, blk.layer_norm_eps, use_cutile)
        h2 = ln2 * (1.0 + scale_mlp) + shift_mlp
        mlp_h = self._act(
            self._linear(h2, bw["fc1_w"], bw.get("fc1_b"), use_cutile), "gelu", use_cutile
        )
        mlp_out = self._linear(mlp_h, bw["fc2_w"], bw.get("fc2_b"), use_cutile)
        return self._add_tensors(x, gate_mlp * mlp_out, use_cutile)

    def _run_dit_block(
        self,
        x: torch.Tensor,
        t_cond: torch.Tensor,
        blk: DiTBlock,
        bw: dict[str, Any],
        use_cutile: bool,
        t_emb_raw: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        blk_cond = (
            self._dit_conditioning(t_emb_raw, class_labels, bw, use_cutile)
            if (t_emb_raw is not None and "t_fc1_w" in bw)
            else t_cond
        )
        t_act = self._act(blk_cond, "silu", use_cutile)
        mod = self._linear(t_act, bw["adaln_w"], bw["adaln_b"], use_cutile).unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        ln1 = self._layer_norm(x, None, None, blk.layer_norm_eps, use_cutile)
        h1 = ln1 * (1.0 + scale_msa) + shift_msa
        qkv = self._linear(h1, bw["wqkv"], bw["bqkv"], use_cutile)
        q, k, v = qkv.view(bsz, seq_len, 3, blk.num_attention_heads, blk.head_dim).unbind(dim=2)
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            attn = fused_attention_gqa(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False
            )
        else:
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                is_causal=False,
            ).to(x.dtype)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        x = x + gate_msa * self._linear(attn_out, bw["wo"], bw["bo"], use_cutile)

        ln2 = self._layer_norm(x, None, None, blk.layer_norm_eps, use_cutile)
        h2 = ln2 * (1.0 + scale_mlp) + shift_mlp
        mlp_h = self._act(
            self._linear(h2, bw["fc1_w"], bw["fc1_b"], use_cutile), "gelu", use_cutile
        )
        return x + gate_mlp * self._linear(mlp_h, bw["fc2_w"], bw["fc2_b"], use_cutile)

    def _run_vit_block(
        self,
        x: torch.Tensor,
        blk: ViTEncoderBlock,
        bw: dict[str, Any],
        use_cutile: bool,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        h = self._layer_norm(x, bw["ln1_w"], bw["ln1_b"], blk.layer_norm_eps, use_cutile)
        qkv = self._linear(h, bw["wqkv"], bw["bqkv"], use_cutile)
        q, k, v = qkv.view(bsz, seq_len, 3, blk.num_attention_heads, blk.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            attn = fused_attention_gqa(q, k, v, causal=False)
        else:
            attn = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), is_causal=False
            ).to(x.dtype)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        x = x + self._linear(attn_out, bw["wo"], bw["bo"], use_cutile)

        h2 = self._layer_norm(x, bw["ln2_w"], bw["ln2_b"], blk.layer_norm_eps, use_cutile)
        mlp_h = self._act(
            self._linear(h2, bw["fc1_w"], bw["fc1_b"], use_cutile), blk.activation, use_cutile
        )
        return x + self._linear(mlp_h, bw["fc2_w"], bw["fc2_b"], use_cutile)

    def _causal_attention(
        self,
        h: torch.Tensor,
        bw: dict[str, Any],
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rope_scaling: dict[str, Any] | None,
        qkv_bias: bool,
        sliding_window: int | None,
        use_cutile: bool,
        kv_cache: PagedKVCache | None = None,
        layer_idx: int = 0,
        pos_offset: int = 0,
        rotary_dim: int | None = None,
        attn_out_bias: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        hf_cfg = self.graph.metadata.get("hf_config", {})
        max_pos_emb = hf_cfg.get("max_position_embeddings") if isinstance(hf_cfg, dict) else None
        if max_pos_emb is not None and pos_offset + seq_len > int(max_pos_emb):
            raise ValueError(
                f"Requested position end {pos_offset + seq_len} exceeds "
                f"max_position_embeddings={int(max_pos_emb)}"
            )
        q = self._linear(h, bw["wq"], bw.get("bq") if qkv_bias else None, use_cutile)
        k = self._linear(h, bw["wk"], bw.get("bk") if qkv_bias else None, use_cutile)
        v = self._linear(h, bw["wv"], bw.get("bv") if qkv_bias else None, use_cutile)

        q4 = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k4 = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v4 = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

        eff_rot = head_dim if rotary_dim is None else int(rotary_dim)
        rotary_style = str(self.graph.metadata.get("rotary_style", "half"))
        cos, sin = self._get_rope_cos_sin(
            pos_offset + seq_len,
            eff_rot,
            theta=rope_theta,
            rope_scaling=rope_scaling,
            device=h.device,
            dtype=h.dtype,
        )
        o_bias = bw.get("bo") if attn_out_bias else None
        if use_cutile and h.is_cuda and h.dtype == torch.float16:
            q4 = apply_rope(
                q4,
                cos,
                sin,
                position_offset=pos_offset,
                rotary_style=rotary_style,
                rotary_dim=eff_rot,
            )
            k4 = apply_rope(
                k4,
                cos,
                sin,
                position_offset=pos_offset,
                rotary_style=rotary_style,
                rotary_dim=eff_rot,
            )
            if kv_cache is not None:
                kv_cache.update(layer_idx, k4, v4, defer_prune=(seq_len > 1))
                k_full, v_full = kv_cache.get_kv(layer_idx)
            else:
                k_full, v_full = k4, v4
            attn_out = fused_attention_gqa(
                q4, k_full, v_full, causal=True, sliding_window=sliding_window or 0
            )
            if kv_cache is not None and seq_len > 1 and kv_cache.sliding_window is not None:
                kv_cache.prune_outside_window(layer_idx)
            attn_flat = (
                attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
            )
            return self._linear(attn_flat, bw["wo"], o_bias, use_cutile)

        q4 = _apply_rope_torch(
            q4,
            cos,
            sin,
            rotary_style=rotary_style,
            position_offset=pos_offset,
            rotary_dim=eff_rot,
        )
        k4 = _apply_rope_torch(
            k4,
            cos,
            sin,
            rotary_style=rotary_style,
            position_offset=pos_offset,
            rotary_dim=eff_rot,
        )
        if kv_cache is not None:
            kv_cache.update(layer_idx, k4, v4, defer_prune=(seq_len > 1))
            k_full, v_full = kv_cache.get_kv(layer_idx)
        else:
            k_full, v_full = k4, v4

        rep = num_heads // num_kv_heads
        if rep > 1:
            k_full = k_full.repeat_interleave(rep, dim=1)
            v_full = v_full.repeat_interleave(rep, dim=1)

        s_kv = k_full.shape[2]
        scores = torch.matmul(q4.float(), k_full.float().transpose(-1, -2)) / math.sqrt(
            float(head_dim)
        )
        q_pos = torch.arange(seq_len, device=h.device).view(seq_len, 1) + (s_kv - seq_len)
        k_pos = torch.arange(s_kv, device=h.device).view(1, s_kv)
        mask = q_pos >= k_pos
        if sliding_window is not None and sliding_window > 0:
            mask = mask & ((q_pos - k_pos) < sliding_window)
        scores = scores.masked_fill(~mask.view(1, 1, seq_len, s_kv), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_full.float()).to(h.dtype)
        if kv_cache is not None and seq_len > 1 and kv_cache.sliding_window is not None:
            kv_cache.prune_outside_window(layer_idx)
        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
        return self._linear(attn_flat, bw["wo"], o_bias, use_cutile)

    def _run_moe_block_routed(
        self, h_flat: torch.Tensor, blk: SparseMoEBlock, bw: dict[str, Any], use_cutile: bool
    ) -> torch.Tensor:
        """Execute routed experts cleanly without host syncs using stacked native MoE kernels."""
        from cutile_forge.engine.weight_loader import QuantLinearWeight

        if "experts_qw_gate" not in bw and "experts_w_gate" not in bw and "experts" in bw:
            exps = bw["experts"]
            if exps and isinstance(exps[0]["w_gate"], QuantLinearWeight):
                bw["experts_qw_gate"] = torch.stack(
                    [e["w_gate"].qweight for e in exps], dim=0
                ).contiguous()
                bw["experts_sc_gate"] = torch.stack(
                    [e["w_gate"].scales for e in exps], dim=0
                ).contiguous()
                bw["experts_zr_gate"] = torch.stack(
                    [e["w_gate"].zeros for e in exps], dim=0
                ).contiguous()
                bw["experts_qw_up"] = torch.stack(
                    [e["w_up"].qweight for e in exps], dim=0
                ).contiguous()
                bw["experts_sc_up"] = torch.stack(
                    [e["w_up"].scales for e in exps], dim=0
                ).contiguous()
                bw["experts_zr_up"] = torch.stack(
                    [e["w_up"].zeros for e in exps], dim=0
                ).contiguous()
                bw["experts_qw_down"] = torch.stack(
                    [e["w_down"].qweight for e in exps], dim=0
                ).contiguous()
                bw["experts_sc_down"] = torch.stack(
                    [e["w_down"].scales for e in exps], dim=0
                ).contiguous()
                bw["experts_zr_down"] = torch.stack(
                    [e["w_down"].zeros for e in exps], dim=0
                ).contiguous()
                bw["experts_group_size"] = int(exps[0]["w_gate"].group_size)
            elif exps:
                bw["experts_w_gate"] = torch.stack([e["w_gate"] for e in exps], dim=0).contiguous()
                bw["experts_w_up"] = torch.stack([e["w_up"] for e in exps], dim=0).contiguous()
                bw["experts_w_down"] = torch.stack([e["w_down"] for e in exps], dim=0).contiguous()

        rw = bw.get("router_row")
        if rw is None:
            rw = bw["router"].t().contiguous()
            bw["router_row"] = rw

        if use_cutile and h_flat.is_cuda and h_flat.dtype == torch.float16:
            if "experts_qw_gate" in bw:
                return fused_moe_int4_swiglu_native(
                    h_flat,
                    rw,
                    bw["experts_qw_gate"],
                    bw["experts_sc_gate"],
                    bw["experts_zr_gate"],
                    bw["experts_qw_up"],
                    bw["experts_sc_up"],
                    bw["experts_zr_up"],
                    bw["experts_qw_down"],
                    bw["experts_sc_down"],
                    bw["experts_zr_down"],
                    top_k=blk.top_k_experts,
                    group_size=int(bw.get("experts_group_size", 128)),
                    norm_topk_prob=blk.norm_topk_prob,
                    routed_scaling_factor=blk.routed_scaling_factor,
                )
            if "experts_w_gate" in bw:
                return fused_moe_fp16_swiglu_native(
                    h_flat,
                    rw,
                    bw["experts_w_gate"],
                    bw["experts_w_up"],
                    bw["experts_w_down"],
                    top_k=blk.top_k_experts,
                    norm_topk_prob=blk.norm_topk_prob,
                    routed_scaling_factor=blk.routed_scaling_factor,
                )

        # Reference / CPU path
        if "experts_qw_gate" in bw:
            return fused_moe_int4_swiglu_native(
                h_flat,
                rw,
                bw["experts_qw_gate"],
                bw["experts_sc_gate"],
                bw["experts_zr_gate"],
                bw["experts_qw_up"],
                bw["experts_sc_up"],
                bw["experts_zr_up"],
                bw["experts_qw_down"],
                bw["experts_sc_down"],
                bw["experts_zr_down"],
                top_k=blk.top_k_experts,
                group_size=int(bw.get("experts_group_size", 128)),
                norm_topk_prob=blk.norm_topk_prob,
                routed_scaling_factor=blk.routed_scaling_factor,
            )
        return fused_moe_fp16_swiglu_native(
            h_flat,
            rw,
            bw["experts_w_gate"],
            bw["experts_w_up"],
            bw["experts_w_down"],
            top_k=blk.top_k_experts,
            norm_topk_prob=blk.norm_topk_prob,
            routed_scaling_factor=blk.routed_scaling_factor,
        )

    def _run_forward(
        self,
        weights: dict[str, Any],
        input_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        mel_features: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        use_cutile: bool = True,
        kv_cache: PagedKVCache | None = None,
        pos_offset: int = 0,
        intermediates: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        g = self.graph
        self.last_stage_counts = {}
        t_cond: torch.Tensor | None = None
        t_mod: torch.Tensor | None = None
        t_emb_raw: torch.Tensor | None = None
        cap_hidden: torch.Tensor | None = None

        if isinstance(g.input_stage, TextEmbeddingStage):
            if input_ids is None:
                raise ValueError("input_ids required for text model")
            self._inc_stage("text_embedding")
            hidden = self._embed_tokens(
                input_ids,
                weights["embed_tokens"],
                use_cutile,
                embed_scale=g.input_stage.embed_scale,
            )
        elif isinstance(g.input_stage, VisionPatchEmbedStage):
            if pixel_values is None:
                raise ValueError("pixel_values required for vision model")
            self._inc_stage("vision_patch_embed")
            hidden = self._run_vision_embed(
                pixel_values, g.input_stage, weights["vision_embed"], use_cutile=use_cutile
            )
        elif isinstance(g.input_stage, AudioConvEmbedStage):
            inp_mel = mel_features if mel_features is not None else pixel_values
            if inp_mel is None:
                raise ValueError("mel_features required for audio model")
            self._inc_stage("audio_conv_embed")
            hidden = self._run_audio_embed(
                inp_mel, g.input_stage, weights["audio_embed"], use_cutile=use_cutile
            )
        elif isinstance(g.input_stage, DiffusionPatchEmbedStage):
            if pixel_values is None:
                raise ValueError("pixel_values (latents) required for diffusion model")
            self._inc_stage("diffusion_patch_embed")
            dw = weights["diffusion_embed"]
            hidden = self._add_tensors(
                self._patch_embed_tokens(
                    pixel_values,
                    dw["patch_w"],
                    dw.get("patch_b"),
                    g.input_stage.patch_size,
                    use_cutile,
                ),
                dw["pos_embed"],
                use_cutile,
            )
            ts = (
                timesteps
                if timesteps is not None
                else torch.full(
                    (pixel_values.shape[0],), 500, device=pixel_values.device, dtype=torch.long
                )
            )
            if "t_fc1_w" in dw:
                t_dim = int(dw["t_fc1_w"].shape[0])
                t_emb = self._timestep_embedding(
                    ts,
                    t_dim,
                    pixel_values.dtype,
                    downscale_freq_shift=g.input_stage.downscale_freq_shift,
                    flip_sin_to_cos=True,
                    use_cutile=use_cutile,
                )
                t_emb_raw = t_emb
                t_cond = self._dit_conditioning(t_emb, class_labels, dw, use_cutile)
                if "t_proj_w" in dw:
                    # PixArt AdaLayerNormSingle: t_cond is embedded_timestep; t_mod = linear(silu(t_cond))
                    t_mod = self._linear(
                        self._act(t_cond, "silu", use_cutile),
                        dw["t_proj_w"],
                        dw.get("t_proj_b"),
                        use_cutile,
                    )
            elif weights["blocks"] and "t_fc1_w" in weights["blocks"][0]:
                t_dim = int(weights["blocks"][0]["t_fc1_w"].shape[0])
                t_emb = self._timestep_embedding(
                    ts,
                    t_dim,
                    pixel_values.dtype,
                    downscale_freq_shift=g.input_stage.downscale_freq_shift,
                    flip_sin_to_cos=True,
                    use_cutile=use_cutile,
                )
                t_emb_raw = t_emb
                t_cond = self._dit_conditioning(
                    t_emb, class_labels, weights["blocks"][0], use_cutile
                )
            else:
                raise KeyError(
                    "Diffusion weights missing 't_fc1_w' in diffusion_embed or blocks[0]"
                )
            if encoder_hidden_states is not None:
                if "cap_fc1_w" in dw:
                    cap_h1 = self._act(
                        self._linear(
                            encoder_hidden_states, dw["cap_fc1_w"], dw.get("cap_fc1_b"), use_cutile
                        ),
                        "gelu",
                        use_cutile,
                    )
                    cap_hidden = self._linear(
                        cap_h1, dw["cap_fc2_w"], dw.get("cap_fc2_b"), use_cutile
                    )
                else:
                    cap_hidden = encoder_hidden_states
        elif isinstance(g.input_stage, MultimodalFusionStage):
            if input_ids is None:
                raise ValueError("input_ids required for multimodal model")
            if pixel_values is None:
                if kv_cache is None:
                    raise ValueError(
                        "Both input_ids and pixel_values required for multimodal model without kv_cache"
                    )
                self._inc_stage("text_embedding")
                hidden = self._embed_tokens(input_ids, weights["embed_tokens"], use_cutile)
            else:
                vs = g.input_stage.vision_stage
                self._inc_stage("vision_patch_embed")
                vis_h = self._run_vision_embed(
                    pixel_values, vs, weights["vision_embed"], use_cutile=use_cutile
                )
                for vb, vbw in zip(
                    g.input_stage.vision_blocks, weights["vision_blocks"], strict=True
                ):
                    self._inc_stage("vision_encoder_block")
                    vis_h = self._run_vit_block(vis_h, vb, vbw, use_cutile)
                if g.input_stage.vision_post_ln and "vision_norm_w" in weights:
                    self._inc_stage("vision_post_layernorm")
                    vis_h = self._layer_norm(
                        vis_h,
                        weights["vision_norm_w"],
                        weights.get("vision_norm_b"),
                        vs.layer_norm_eps,
                        use_cutile,
                    )
                if vs.use_cls_token and g.input_stage.select_feature == "patch":
                    vis_h = vis_h[:, 1:, :]
                proj = weights["projector"]
                self._inc_stage("multimodal_projector")
                if g.input_stage.connector_type == "pixel_shuffle_linear":
                    sf = g.input_stage.pixel_shuffle_scale
                    vb_sz, v_seq, v_dim = vis_h.shape
                    gh = gw = int(math.isqrt(v_seq))
                    shuf = (
                        vis_h.view(vb_sz, gh, gw, v_dim)
                        .view(vb_sz, gh, gw // sf, v_dim * sf)
                        .permute(0, 2, 1, 3)
                        .reshape(vb_sz, gw // sf, gh // sf, v_dim * sf * sf)
                        .permute(0, 2, 1, 3)
                        .reshape(vb_sz, v_seq // (sf * sf), v_dim * sf * sf)
                        .contiguous()
                    )
                    vis_proj = self._linear(shuf, proj["fc1_w"], proj.get("fc1_b"), use_cutile)
                else:
                    vis_proj = self._linear(
                        self._act(
                            self._linear(vis_h, proj["fc1_w"], proj["fc1_b"], use_cutile),
                            "gelu",
                            use_cutile,
                        ),
                        proj["fc2_w"],
                        proj["fc2_b"],
                        use_cutile,
                    )
                if intermediates is not None:
                    intermediates["vision_projected"] = vis_proj.detach()
                self._inc_stage("text_embedding")
                txt_h = self._embed_tokens(input_ids, weights["embed_tokens"], use_cutile)
                img_tok_id = proj.get("image_token_index")
                if img_tok_id is not None and proj.get("scatter_mode") == "mask":
                    img_mask = input_ids == int(img_tok_id)
                    hidden = txt_h.clone()
                    hidden[img_mask] = vis_proj.to(txt_h.dtype).reshape(-1, txt_h.shape[-1])
                elif img_tok_id is not None and bool((input_ids == int(img_tok_id)).any()):
                    img_mask = input_ids == int(img_tok_id)
                    n_img_slots = int(img_mask.sum().item())
                    if n_img_slots == vis_proj.shape[0] * vis_proj.shape[1]:
                        hidden = txt_h.clone()
                        hidden[img_mask] = vis_proj.to(txt_h.dtype).reshape(-1, txt_h.shape[-1])
                    else:
                        img_pos = img_mask[0].nonzero(as_tuple=False)[0].item()
                        hidden = torch.cat(
                            [
                                txt_h[:, :img_pos, :],
                                vis_proj.to(txt_h.dtype),
                                txt_h[:, img_pos + 1 :, :],
                            ],
                            dim=1,
                        )
                else:
                    hidden = torch.cat([vis_proj, txt_h], dim=1)
        else:
            raise TypeError(f"Unsupported input_stage: {type(g.input_stage)}")

        if intermediates is not None:
            intermediates["input_stage"] = hidden.detach()

        mid_idx = max(0, (len(g.blocks) // 2) - 1)
        for layer_idx, (blk, bw) in enumerate(zip(g.blocks, weights["blocks"], strict=True)):
            if isinstance(blk, DenseTransformerBlock):
                self._inc_stage("decoder_block")
                if blk.norm_type == "layernorm":
                    h_norm = self._layer_norm(
                        hidden, bw["in_norm_w"], bw.get("in_norm_b"), blk.rms_norm_eps, use_cutile
                    )
                else:
                    h_norm = self._rms_norm(
                        hidden,
                        bw["in_norm_w"],
                        blk.rms_norm_eps,
                        use_cutile,
                        unit_offset=(blk.norm_type == "gemma_rmsnorm"),
                    )

                attn_out = self._causal_attention(
                    h_norm,
                    bw,
                    blk.num_attention_heads,
                    blk.num_key_value_heads,
                    blk.head_dim,
                    blk.rope_theta,
                    blk.rope_scaling,
                    blk.qkv_bias,
                    blk.sliding_window,
                    use_cutile,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx,
                    pos_offset=pos_offset,
                    rotary_dim=blk.rotary_dim,
                    attn_out_bias=blk.attn_out_bias,
                )

                if blk.parallel_residual:
                    h_ffn = h_norm
                    res_base = self._add_tensors(hidden, attn_out, use_cutile)
                else:
                    hidden = self._add_tensors(hidden, attn_out, use_cutile)
                    if blk.norm_type == "layernorm":
                        h_ffn = self._layer_norm(
                            hidden,
                            bw["post_norm_w"],
                            bw.get("post_norm_b"),
                            blk.rms_norm_eps,
                            use_cutile,
                        )
                    else:
                        h_ffn = self._rms_norm(
                            hidden,
                            bw["post_norm_w"],
                            blk.rms_norm_eps,
                            use_cutile,
                            unit_offset=(blk.norm_type == "gemma_rmsnorm"),
                        )
                    res_base = hidden

                if blk.mlp_type == "standard":
                    mlp_h = self._act(
                        self._linear(
                            h_ffn,
                            bw["w_up"],
                            bw.get("b_up") if blk.mlp_bias else None,
                            use_cutile,
                        ),
                        blk.activation,
                        use_cutile,
                    )
                    mlp_out = self._linear(
                        mlp_h,
                        bw["w_down"],
                        bw.get("b_down") if blk.mlp_bias else None,
                        use_cutile,
                    )
                else:
                    gate = self._act(
                        self._linear(h_ffn, bw["w_gate"], None, use_cutile),
                        blk.activation,
                        use_cutile,
                    )
                    up = self._linear(h_ffn, bw["w_up"], None, use_cutile)
                    mlp_out = self._linear(
                        self._mul_tensors(gate, up, use_cutile), bw["w_down"], None, use_cutile
                    )
                hidden = self._add_tensors(res_base, mlp_out, use_cutile)

            elif isinstance(blk, SparseMoEBlock):
                self._inc_stage("moe_block")
                h_norm = self._rms_norm(hidden, bw["in_norm_w"], blk.rms_norm_eps, use_cutile)
                attn_out = self._causal_attention(
                    h_norm,
                    bw,
                    blk.num_attention_heads,
                    blk.num_key_value_heads,
                    blk.head_dim,
                    blk.rope_theta,
                    blk.rope_scaling,
                    blk.qkv_bias,
                    blk.sliding_window,
                    use_cutile,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx,
                    pos_offset=pos_offset,
                )
                hidden = self._add_tensors(hidden, attn_out, use_cutile)
                h_moe = self._rms_norm(hidden, bw["post_norm_w"], blk.rms_norm_eps, use_cutile)
                bsz_m, seq_m, d_m = h_moe.shape
                h_flat = h_moe.view(-1, d_m)
                moe_out = self._run_moe_block_routed(h_flat, blk, bw, use_cutile)

                if "shared_expert" in bw:
                    se = bw["shared_expert"]
                    sg = self._act(
                        self._linear(h_flat, se["w_gate"], None, use_cutile), "silu", use_cutile
                    )
                    su = self._linear(h_flat, se["w_up"], None, use_cutile)
                    se_out = self._linear(
                        self._mul_tensors(sg, su, use_cutile), se["w_down"], None, use_cutile
                    )
                    if blk.has_shared_expert_gate and "se_gate_w" in bw:
                        se_sc = self._linear(h_flat, bw["se_gate_w"], None, use_cutile)
                        se_sc = (
                            cutile_sigmoid(se_sc)
                            if (use_cutile and se_sc.is_cuda)
                            else torch.sigmoid(se_sc.float()).to(se_out.dtype)
                        )
                        se_out = self._mul_tensors(se_out, se_sc.expand_as(se_out), use_cutile)
                    moe_out = self._add_tensors(moe_out, se_out, use_cutile)

                hidden = self._add_tensors(hidden, moe_out.view(bsz_m, seq_m, d_m), use_cutile)

            elif isinstance(blk, ViTEncoderBlock):
                self._inc_stage("vit_encoder_block")
                hidden = self._run_vit_block(hidden, blk, bw, use_cutile)
            elif isinstance(blk, DiTBlock):
                self._inc_stage("diffusion_block")
                if t_cond is None:
                    raise ValueError("DiTBlock requires timestep conditioning")
                hidden = self._run_dit_block(
                    hidden,
                    t_cond,
                    blk,
                    bw,
                    use_cutile,
                    t_emb_raw=t_emb_raw,
                    class_labels=class_labels,
                )
            elif isinstance(blk, PixArtBlock):
                self._inc_stage("diffusion_block")
                if t_mod is None:
                    raise ValueError("PixArtBlock requires timestep modulation `t_mod`")
                hidden = self._run_pixart_block(hidden, t_mod, cap_hidden, blk, bw, use_cutile)

            if intermediates is not None:
                if layer_idx == 0:
                    intermediates["block_0"] = hidden.detach()
                if layer_idx == mid_idx:
                    intermediates["block_mid"] = hidden.detach()

        if intermediates is not None:
            intermediates["last_block"] = hidden.detach()

        self._inc_stage("output_stage")
        if isinstance(g.output_stage, LMHeadStage):
            if g.output_stage.norm_type == "layernorm":
                hidden = self._layer_norm(
                    hidden,
                    weights["norm_w"],
                    weights.get("norm_b"),
                    g.output_stage.rms_norm_eps,
                    use_cutile,
                )
            else:
                hidden = self._rms_norm(
                    hidden,
                    weights["norm_w"],
                    g.output_stage.rms_norm_eps,
                    use_cutile,
                    unit_offset=(g.output_stage.norm_type == "gemma_rmsnorm"),
                )
            if intermediates is not None:
                intermediates["final_norm"] = hidden.detach()
            return self._linear(
                hidden,
                weights["lm_head"],
                weights.get("lm_head_b") if g.output_stage.has_bias else None,
                use_cutile,
            )

        if isinstance(g.output_stage, VisionProjectionStage):
            hidden = self._layer_norm(
                hidden,
                weights["norm_w"],
                weights.get("norm_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )
            h1 = self._act(
                self._linear(hidden, weights["proj_fc1_w"], weights["proj_fc1_b"], use_cutile),
                "gelu",
                use_cutile,
            )
            return self._linear(h1, weights["proj_fc2_w"], weights["proj_fc2_b"], use_cutile)

        if isinstance(g.output_stage, ClassifierHeadStage):
            hidden = self._layer_norm(
                hidden,
                weights["norm_w"],
                weights.get("norm_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )
            if g.output_stage.pool_type == "cls":
                pooled = hidden[:, 0, :]
            elif g.output_stage.pool_type == "mean":
                pooled = hidden.mean(dim=1)
            else:
                return hidden
            if "cls_w" not in weights:
                return pooled
            return self._linear(pooled, weights["cls_w"], weights.get("cls_b"), use_cutile)

        if isinstance(g.output_stage, SiglipMAPHeadStage):
            enc_ln = self._layer_norm(
                hidden,
                weights["norm_w"],
                weights.get("norm_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )
            if intermediates is not None:
                intermediates["encoder_last_hidden"] = enc_ln.detach()
            bsz_p = enc_ln.shape[0]
            s_kv_p = enc_ln.shape[1]
            nh_p = g.output_stage.num_heads
            dh_p = g.output_stage.hidden_size // nh_p
            probe = weights["pool_probe"].expand(bsz_p, -1, -1).contiguous()
            qp = (
                self._linear(probe, weights["pool_wq"], weights.get("pool_bq"), use_cutile)
                .view(bsz_p, 1, nh_p, dh_p)
                .transpose(1, 2)
            )
            kp = (
                self._linear(enc_ln, weights["pool_wk"], weights.get("pool_bk"), use_cutile)
                .view(bsz_p, s_kv_p, nh_p, dh_p)
                .transpose(1, 2)
            )
            vp = (
                self._linear(enc_ln, weights["pool_wv"], weights.get("pool_bv"), use_cutile)
                .view(bsz_p, s_kv_p, nh_p, dh_p)
                .transpose(1, 2)
            )
            if use_cutile and enc_ln.is_cuda and enc_ln.dtype == torch.float16:
                att_p = fused_attention_gqa(qp, kp, vp, causal=False)
            else:
                att_p = F.scaled_dot_product_attention(
                    qp.float(), kp.float(), vp.float(), is_causal=False
                ).to(enc_ln.dtype)
            att_flat = att_p.transpose(1, 2).contiguous().view(bsz_p, 1, g.output_stage.hidden_size)
            pool_h = self._linear(att_flat, weights["pool_wo"], weights.get("pool_bo"), use_cutile)
            pool_ln = self._layer_norm(
                pool_h,
                weights["pool_ln_w"],
                weights.get("pool_ln_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )
            mlp1 = self._act(
                self._linear(pool_ln, weights["pool_fc1_w"], weights.get("pool_fc1_b"), use_cutile),
                "gelu",
                use_cutile,
            )
            mlp2 = self._linear(mlp1, weights["pool_fc2_w"], weights.get("pool_fc2_b"), use_cutile)
            return self._add_tensors(pool_h, mlp2, use_cutile)[:, 0, :]

        if isinstance(g.output_stage, CLIPVisionProjectionStage):
            enc_ln = self._layer_norm(
                hidden,
                weights["norm_w"],
                weights.get("norm_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )
            if intermediates is not None:
                intermediates["pooler_output"] = enc_ln[:, 0, :].detach()
            return self._linear(enc_ln[:, 0, :], weights["visual_proj_w"], None, use_cutile)

        if isinstance(g.output_stage, EncoderOutputStage):
            return self._layer_norm(
                hidden,
                weights["norm_w"],
                weights.get("norm_b"),
                g.output_stage.layer_norm_eps,
                use_cutile,
            )

        if isinstance(g.output_stage, DiffusionOutputStage):
            if t_cond is None:
                raise ValueError("DiffusionOutputStage requires timestep conditioning")
            if "adaln_table" in weights:
                shift_out, scale_out = (
                    weights["adaln_table"].unsqueeze(0) + t_cond.unsqueeze(1)
                ).chunk(2, dim=1)
            else:
                t_act = self._act(t_cond, "silu", use_cutile)
                shift_out, scale_out = (
                    self._linear(t_act, weights["adaln_out_w"], weights["adaln_out_b"], use_cutile)
                    .unsqueeze(1)
                    .chunk(2, dim=-1)
                )
            ln_out = self._layer_norm(hidden, None, None, g.output_stage.layer_norm_eps, use_cutile)
            h_mod = ln_out * (1.0 + scale_out) + shift_out
            patches_out = self._linear(
                h_mod, weights["proj_out_w"], weights["proj_out_b"], use_cutile
            )
            bsz = patches_out.shape[0]
            p = g.output_stage.patch_size
            grid_h = g.output_stage.image_size // p
            c_out = g.output_stage.out_channels
            return (
                patches_out.view(bsz, grid_h, grid_h, p, p, c_out)
                .permute(0, 5, 1, 3, 2, 4)
                .contiguous()
                .view(bsz, c_out, g.output_stage.image_size, g.output_stage.image_size)
            )

        raise TypeError(f"Unsupported output_stage: {type(g.output_stage)}")

    def forward(
        self,
        weights: dict[str, Any],
        input_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        mel_features: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        kv_cache: PagedKVCache | None = None,
        pos_offset: int = 0,
        intermediates: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute `UnifiedModelGraph` using CuTile kernels on CUDA (and PyTorch on CPU)."""
        return self._run_forward(
            weights,
            input_ids=input_ids,
            pixel_values=pixel_values,
            mel_features=mel_features,
            timesteps=timesteps,
            class_labels=class_labels,
            encoder_hidden_states=encoder_hidden_states,
            use_cutile=True,
            kv_cache=kv_cache,
            pos_offset=pos_offset,
            intermediates=intermediates,
        )

    def forward_with_audit(
        self,
        weights: dict[str, Any],
        *,
        allow_fallback: bool = False,
        min_cutile_launches: int = 1,
        capture_intermediates: bool = False,
        **fwd_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any], dict[str, torch.Tensor]]:
        """Execute forward pass wrapped in `DispatchAuditSession` and return `(out, audit, intermediates)`."""
        from cutile_forge.models.contracts import DispatchAuditSession

        inter: dict[str, torch.Tensor] | None = {} if capture_intermediates else None
        with DispatchAuditSession(
            self.graph.family,
            allow_fallback=allow_fallback,
            min_cutile_launches=min_cutile_launches,
            enforce=True,
        ) as sess:
            out = self.forward(weights, intermediates=inter, **fwd_kwargs)
        audit_dict = sess.metadata.to_dict()
        audit_dict["stage_call_counts"] = dict(self.last_stage_counts)
        return out, audit_dict, (inter or {})

    def reference_forward(
        self,
        weights: dict[str, Any],
        input_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        mel_features: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        kv_cache: PagedKVCache | None = None,
        pos_offset: int = 0,
        intermediates: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute pure-PyTorch reference forward pass for parity verification."""
        return self._run_forward(
            weights,
            input_ids=input_ids,
            pixel_values=pixel_values,
            mel_features=mel_features,
            timesteps=timesteps,
            class_labels=class_labels,
            encoder_hidden_states=encoder_hidden_states,
            use_cutile=False,
            kv_cache=kv_cache,
            pos_offset=pos_offset,
            intermediates=intermediates,
        )
