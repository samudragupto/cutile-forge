"""Reusable architecture, weight, graph-validation, and native-dispatch contracts."""

from __future__ import annotations

import functools
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cutile_forge.cuda_tile_init import ct

if TYPE_CHECKING:
    from cutile_forge.models.model_graph import UnifiedModelGraph


class UnsupportedArchitectureFeatureError(ValueError):
    """Raised explicitly when a config/checkpoint requests an unsupported model feature."""


class NativeDispatchViolationError(RuntimeError):
    """Raised when execution dispatches forbidden ATen compute ops or untracked fallback."""


FORBIDDEN_COMPUTE_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten.mm.default",
        "aten.bmm.default",
        "aten.addmm.default",
        "aten.matmul.default",
        "aten.linear.default",
        "aten.embedding.default",
        "aten.silu.default",
        "aten.gelu.default",
        "aten.sigmoid.default",
        "aten.relu.default",
        "aten.tanh.default",
        "aten.glu.default",
        "aten.layer_norm.default",
        "aten.native_layer_norm.default",
        "aten.rms_norm.default",
        "aten.scaled_dot_product_attention.default",
        "aten._scaled_dot_product_flash_attention.default",
        "aten._scaled_dot_product_efficient_attention.default",
        "aten.conv2d.default",
        "aten.conv1d.default",
        "aten.convolution.default",
        "aten.topk.default",
        "aten.softmax.int",
        "aten._softmax.default",
        "aten.index_add_.default",
        "aten.index_add.default",
        "aten.exp.default",
        "aten.rsqrt.default",
        "aten.cos.default",
        "aten.sin.default",
        "aten._local_scalar_dense.default",
    }
)

ALLOWED_METADATA_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten.index_select.default",
        "aten.index.Tensor",
        "aten.index_put_.default",
        "aten._index_put_impl_.default",
        "aten.nonzero.default",
        "aten.where.self",
        "aten.eq.Scalar",
        "aten.eq.Tensor",
        "aten.ne.Scalar",
        "aten.lt.Scalar",
        "aten.gt.Scalar",
        "aten.ge.Tensor",
        "aten.le.Tensor",
        "aten.any.default",
        "aten.all.default",
    }
)

ALLOWED_LAYOUT_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.permute.default",
        "aten.expand.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.unsqueeze.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.unbind.int",
        "aten.chunk.default",
        "aten.cat.default",
        "aten.clone.default",
        "aten.copy_.default",
        "aten.contiguous.default",
        "aten.alias.default",
        "aten.detach.default",
    }
)


@dataclass
class ExecutionMetadata:
    """Explicit execution & dispatch metadata recorded per model run."""

    architecture: str
    native_execution: bool = True
    allow_fallback: bool = False
    fallback_ops: list[str] = field(default_factory=list)
    cutile_kernel_launches: dict[str, int] = field(default_factory=dict)
    allowed_metadata_ops: dict[str, int] = field(default_factory=dict)
    allowed_layout_ops: dict[str, int] = field(default_factory=dict)
    forbidden_compute_ops: dict[str, int] = field(default_factory=dict)
    metadata_activation_ops: list[str] = field(default_factory=list)
    other_aten_ops: dict[str, int] = field(default_factory=dict)
    graph_captured: bool = False
    graph_replayed: bool = False
    graph_replay_count: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def total_cutile_launches(self) -> int:
        return sum(self.cutile_kernel_launches.values())

    @property
    def total_forbidden_compute(self) -> int:
        return sum(self.forbidden_compute_ops.values())

    def record_fallback(self, op_name: str, reason: str | None = None) -> None:
        """Mark a fallback event; fallback paths can never be reported as native."""
        self.fallback_ops.append(op_name)
        self.native_execution = False
        if reason:
            self.notes.append(reason)

    def assert_native(self, min_launches: int = 1) -> None:
        """Raise `NativeDispatchViolationError` if native guarantees are violated."""
        if self.forbidden_compute_ops:
            raise NativeDispatchViolationError(
                f"{self.architecture}: forbidden ATen compute ops dispatched: "
                f"{dict(self.forbidden_compute_ops)}"
            )
        if not self.native_execution or self.fallback_ops:
            raise NativeDispatchViolationError(
                f"{self.architecture}: execution fell back ({self.fallback_ops})"
            )
        if self.total_cutile_launches < min_launches:
            raise NativeDispatchViolationError(
                f"{self.architecture}: expected >= {min_launches} CuTile kernel launches, "
                f"observed {self.total_cutile_launches}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "native_execution": self.native_execution,
            "allow_fallback": self.allow_fallback,
            "fallback_ops": list(self.fallback_ops),
            "cutile_kernel_launches": dict(self.cutile_kernel_launches),
            "total_cutile_launches": self.total_cutile_launches,
            "allowed_metadata_ops": dict(self.allowed_metadata_ops),
            "allowed_layout_ops": dict(self.allowed_layout_ops),
            "forbidden_compute_ops": dict(self.forbidden_compute_ops),
            "total_forbidden_compute": self.total_forbidden_compute,
            "metadata_activation_ops": list(self.metadata_activation_ops),
            "other_aten_ops": dict(self.other_aten_ops),
            "graph_captured": self.graph_captured,
            "graph_replayed": self.graph_replayed,
            "graph_replay_count": self.graph_replay_count,
            "notes": list(self.notes),
        }


class DispatchAuditSession(TorchDispatchMode):
    """Simultaneously counts CuTile `ct.launch` calls and audits all ATen dispatches."""

    def __init__(
        self,
        architecture: str,
        *,
        allow_fallback: bool = False,
        min_cutile_launches: int = 1,
        enforce: bool = True,
        ignore_ops: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.allow_fallback = allow_fallback
        self.min_cutile_launches = min_cutile_launches
        self.enforce = enforce
        self.ignore_ops = ignore_ops
        self._kernel_counts: Counter[str] = Counter()
        self._meta_counts: Counter[str] = Counter()
        self._layout_counts: Counter[str] = Counter()
        self._forbidden_counts: Counter[str] = Counter()
        self._other_counts: Counter[str] = Counter()
        self._meta_act_violations: list[str] = []
        self._orig_launch: Any = None
        self.metadata = ExecutionMetadata(
            architecture=architecture,
            native_execution=True,
            allow_fallback=allow_fallback,
        )

    def __enter__(self) -> DispatchAuditSession:
        self._orig_launch = ct.launch
        counts = self._kernel_counts
        orig = self._orig_launch

        @functools.wraps(orig)
        def _counting_launch(stream: Any, grid: Any, kernel: Any, args: Any) -> Any:
            fn = getattr(kernel, "_pyfunc", getattr(kernel, "_fn", getattr(kernel, "fn", kernel)))
            k_name = (
                getattr(kernel, "__name__", None) or getattr(fn, "__name__", None) or repr(kernel)
            )
            counts[k_name] += 1
            return orig(stream, grid, kernel, args)

        ct.launch = _counting_launch
        return super().__enter__()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        super().__exit__(exc_type, exc_val, exc_tb)
        if self._orig_launch is not None:
            ct.launch = self._orig_launch
        self.metadata.cutile_kernel_launches = dict(self._kernel_counts)
        self.metadata.allowed_metadata_ops = dict(self._meta_counts)
        self.metadata.allowed_layout_ops = dict(self._layout_counts)
        self.metadata.forbidden_compute_ops = dict(self._forbidden_counts)
        self.metadata.other_aten_ops = dict(self._other_counts)
        self.metadata.metadata_activation_ops = list(self._meta_act_violations)
        if self.metadata.forbidden_compute_ops or self.metadata.fallback_ops:
            self.metadata.native_execution = False
        if exc_type is None and self.enforce:
            if self.allow_fallback:
                if self.metadata.forbidden_compute_ops:
                    for op in self.metadata.forbidden_compute_ops:
                        self.metadata.record_fallback(op, "ATen compute fallback permitted")
            else:
                self.metadata.assert_native(min_launches=self.min_cutile_launches)
        return False

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        if name in self.ignore_ops:
            return func(*args, **(kwargs or {}))
        if name in FORBIDDEN_COMPUTE_ATEN_OPS:
            self._forbidden_counts[name] += 1
        elif name in ALLOWED_METADATA_ATEN_OPS:
            self._meta_counts[name] += 1
            # Verify metadata ops operate only on index/bool tensors or discrete IDs
            if name in ("aten.nonzero.default", "aten.any.default", "aten.all.default"):
                for a in args:
                    if isinstance(a, torch.Tensor) and a.is_floating_point():
                        self._meta_act_violations.append(f"{name}:{tuple(a.shape)}:{a.dtype}")
        elif name in ALLOWED_LAYOUT_ATEN_OPS:
            self._layout_counts[name] += 1
        else:
            self._other_counts[name] += 1
        return func(*args, **(kwargs or {}))


class ArchitectureConfigContract:
    """Validates HuggingFace/Diffusers configs before graph lowering or weight loading."""

    SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
        {
            "mistral",
            "llama",
            "llama3",
            "qwen2",
            "qwen2_5",
            "gemma",
            "phi",
            "phi3",
            "mixtral",
            "deepseek",
            "deepseek_v2",
            "qwen2_moe",
            "vit",
            "deit",
            "clip",
            "clip_vision_model",
            "siglip",
            "siglip_vision_model",
            "whisper",
            "speech_to_text",
            "llava",
            "llava_next",
            "idefics3",
            "dit",
            "pixart",
            "transformer2d",
        }
    )

    SUPPORTED_ACTIVATIONS: frozenset[str] = frozenset(
        {
            "silu",
            "swish",
            "gelu",
            "gelu_new",
            "gelu_fast",
            "gelu_pytorch_tanh",
            "quick_gelu",
            "gelu_erf",
            "relu",
            "geglu",
        }
    )

    @classmethod
    def validate(cls, config: dict[str, Any], *, single_gpu: bool = True) -> None:
        if bool(config.get("trust_remote_code", False)):
            raise UnsupportedArchitectureFeatureError(
                "Custom trust_remote_code execution is rejected under Phase 26 contracts."
            )
        if not single_gpu or int(config.get("world_size", 1)) > 1:
            raise UnsupportedArchitectureFeatureError(
                "Multi-GPU / distributed execution is deferred in Phase 27 (BLOCKED: hardware)."
            )

        model_type = str(config.get("model_type", "")).strip().lower().replace("-", "_")
        if not model_type and "_class_name" in config:
            cls_name = str(config["_class_name"]).lower()
            model_type = "pixart" if "pixart" in cls_name else "dit"
        if model_type and model_type not in cls.SUPPORTED_MODEL_TYPES:
            raise UnsupportedArchitectureFeatureError(
                f"Unsupported HF model_type='{model_type}'. "
                f"Supported: {sorted(cls.SUPPORTED_MODEL_TYPES)}"
            )

        if bool(config.get("use_mla", False)) or (
            model_type in ("deepseek_v2", "deepseek_v3")
            and config.get("kv_lora_rank") is not None
            and config.get("use_mla", True) is not False
        ):
            # Reject Multi-head Latent Attention unless explicitly disabled (`use_mla=False`).
            if config.get("use_mla", False) is True or (
                config.get("kv_lora_rank") is not None and config.get("use_mla") is not False
            ):
                raise UnsupportedArchitectureFeatureError(
                    "DeepSeek Multi-head Latent Attention (use_mla=True) is not supported in Phase 26."
                )

        if model_type in ("gemma2", "gemma3"):
            raise UnsupportedArchitectureFeatureError(
                f"{model_type} logits soft-capping / alternating local-global norms not registered; use Gemma v1."
            )

        for act_key in ("hidden_act", "activation_function"):
            act_val = config.get(act_key)
            if act_val is not None:
                act_norm = str(act_val).strip().lower()
                if act_norm not in cls.SUPPORTED_ACTIVATIONS:
                    raise UnsupportedArchitectureFeatureError(
                        f"Unsupported activation '{act_val}' in config[{act_key!r}]."
                    )

        n_heads = config.get("num_attention_heads") or config.get("encoder_attention_heads")
        n_kv = config.get("num_key_value_heads") or n_heads
        if n_heads is not None and n_kv is not None and int(n_kv) > 0:
            if int(n_heads) % int(n_kv) != 0:
                raise UnsupportedArchitectureFeatureError(
                    f"num_attention_heads={n_heads} must be divisible by num_key_value_heads={n_kv}."
                )

        quant_cfg = config.get("quantization_config")
        if isinstance(quant_cfg, dict):
            qm = str(quant_cfg.get("quant_method", "")).lower()
            if qm and qm not in ("gptq", "awq", "fp8"):
                raise UnsupportedArchitectureFeatureError(
                    f"Unsupported quantization_config.quant_method='{qm}'."
                )


class GraphValidationContract:
    """Validates `UnifiedModelGraph` structural invariants across modalities."""

    @staticmethod
    def validate(graph: UnifiedModelGraph) -> None:
        if not graph.blocks:
            raise ValueError(f"Graph '{graph.name}' has zero blocks.")
        d_in = graph.input_stage.hidden_size
        d_out = graph.output_stage.hidden_size
        for idx, blk in enumerate(graph.blocks):
            if blk.hidden_size != d_in:
                raise ValueError(
                    f"Graph '{graph.name}' block[{idx}] hidden_size={blk.hidden_size} != input={d_in}"
                )
            n_q = getattr(blk, "num_attention_heads", None)
            n_kv = getattr(blk, "num_key_value_heads", n_q)
            if n_q is not None and n_kv is not None and n_q % n_kv != 0:
                raise ValueError(
                    f"Graph '{graph.name}' block[{idx}] invalid GQA heads {n_q} vs {n_kv}"
                )
        if d_out != d_in:
            raise ValueError(
                f"Graph '{graph.name}' output_stage hidden_size={d_out} != input={d_in}"
            )


class WeightMappingContract:
    """Validates extracted checkpoint weight dictionaries against a `UnifiedModelGraph`."""

    @staticmethod
    def validate(graph: UnifiedModelGraph, weights: dict[str, Any]) -> None:
        GraphValidationContract.validate(graph)
        blocks = weights.get("blocks")
        if not isinstance(blocks, list) or len(blocks) != len(graph.blocks):
            raise ValueError(
                f"Weight block count {len(blocks) if isinstance(blocks, list) else None} "
                f"!= graph blocks {len(graph.blocks)}"
            )
        from cutile_forge.models.model_graph import (
            AudioConvEmbedStage,
            ClassifierHeadStage,
            CLIPVisionProjectionStage,
            DenseTransformerBlock,
            DiffusionOutputStage,
            DiffusionPatchEmbedStage,
            DiTBlock,
            LMHeadStage,
            MultimodalFusionStage,
            PixArtBlock,
            SiglipMAPHeadStage,
            SparseMoEBlock,
            TextEmbeddingStage,
            VisionPatchEmbedStage,
            ViTEncoderBlock,
        )

        if isinstance(graph.input_stage, (TextEmbeddingStage, MultimodalFusionStage)):
            emb = weights.get("embed_tokens")
            if emb is None or emb.shape[1] != graph.input_stage.hidden_size:
                raise ValueError("Missing or shape-mismatched embed_tokens weight")
        if isinstance(graph.input_stage, VisionPatchEmbedStage):
            ve = weights.get("vision_embed", {})
            if "patch_w" not in ve or "pos_embed" not in ve:
                raise ValueError("Missing patch_w or pos_embed in vision_embed weights")
        if isinstance(graph.input_stage, AudioConvEmbedStage):
            ae = weights.get("audio_embed", {})
            if "conv1_w" not in ae or "pos_embed" not in ae:
                raise ValueError("Missing conv1_w or pos_embed in audio_embed weights")
        if isinstance(graph.input_stage, DiffusionPatchEmbedStage):
            de = weights.get("diffusion_embed", {})
            if "patch_w" not in de or "pos_embed" not in de:
                raise ValueError("Missing patch_w or pos_embed in diffusion_embed weights")

        for idx, (blk, bw) in enumerate(zip(graph.blocks, blocks, strict=True)):
            if isinstance(blk, DenseTransformerBlock):
                req: tuple[str, ...] = ("in_norm_w", "wq", "wk", "wv", "wo", "w_up", "w_down")
                if blk.mlp_type == "gated":
                    req = (*req, "w_gate")
                if not blk.parallel_residual:
                    req = (*req, "post_norm_w")
                for k in req:
                    if k not in bw:
                        raise KeyError(f"Dense block {idx} missing weight '{k}'")
            elif isinstance(blk, SparseMoEBlock):
                for k in ("in_norm_w", "post_norm_w", "wq", "wk", "wv", "wo", "router"):
                    if k not in bw:
                        raise KeyError(f"MoE block {idx} missing weight '{k}'")
                has_exps = "experts" in bw or ("experts_qw_gate" in bw or "experts_w_gate" in bw)
                if not has_exps:
                    raise KeyError(f"MoE block {idx} missing routed expert weights")
            elif isinstance(blk, ViTEncoderBlock):
                for k in ("wqkv", "wo", "fc1_w", "fc2_w"):
                    if k not in bw:
                        raise KeyError(f"Block {idx} missing weight '{k}'")
            elif isinstance(blk, (DiTBlock, PixArtBlock)):
                for k in ("wqkv", "wo", "fc1_w", "fc2_w"):
                    if k not in bw:
                        raise KeyError(f"Diffusion block {idx} missing weight '{k}'")

        if isinstance(graph.output_stage, LMHeadStage):
            if "norm_w" not in weights or "lm_head" not in weights:
                raise ValueError("Missing norm_w or lm_head in output weights")
        elif isinstance(
            graph.output_stage,
            (ClassifierHeadStage, SiglipMAPHeadStage, CLIPVisionProjectionStage),
        ):
            if "norm_w" not in weights:
                raise ValueError("Missing norm_w in vision output weights")
        elif isinstance(graph.output_stage, DiffusionOutputStage):
            if "proj_out_w" not in weights:
                raise ValueError("Missing proj_out_w in diffusion output weights")


def compute_cosine_fp64(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Compute unclamped FP64 cosine similarity and max abs diff (flat and per-row when 2D+)."""
    if a.shape != b.shape:
        raise ValueError(f"Tensor shape mismatch for cosine similarity: {a.shape} vs {b.shape}")
    if a.numel() == 0:
        raise ValueError("Cannot compute cosine similarity on empty tensors")

    af = a.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    bf = b.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    na = torch.linalg.vector_norm(af, ord=2)
    nb = torch.linalg.vector_norm(bf, ord=2)
    if not torch.isfinite(na) or not torch.isfinite(nb) or na.item() == 0.0 or nb.item() == 0.0:
        raise ValueError("Cannot compute cosine similarity with zero or non-finite norm")

    flat_cos = float((torch.dot(af, bf) / (na * nb)).item())
    if not (-1.0 - 1e-12 <= flat_cos <= 1.0 + 1e-12):
        raise ValueError(f"Unclamped FP64 cosine out of mathematical bounds: {flat_cos}")

    result: dict[str, Any] = {
        "cosine_fp64": flat_cos,
        "max_abs_diff": float((af - bf).abs().max().item()),
        "shape": [int(s) for s in a.shape],
        "numel": int(a.numel()),
    }
    if a.ndim >= 2 and int(a.shape[-1]) > 1:
        a2 = a.detach().to(dtype=torch.float64, device="cpu").reshape(-1, int(a.shape[-1]))
        b2 = b.detach().to(dtype=torch.float64, device="cpu").reshape(-1, int(b.shape[-1]))
        row_na = torch.linalg.vector_norm(a2, ord=2, dim=-1)
        row_nb = torch.linalg.vector_norm(b2, ord=2, dim=-1)
        valid = (row_na > 0.0) & (row_nb > 0.0)
        if bool(valid.any()):
            row_cos = (a2[valid] * b2[valid]).sum(dim=-1) / (row_na[valid] * row_nb[valid])
            result["per_row_cos_mean_fp64"] = float(row_cos.mean().item())
            result["per_row_cos_min_fp64"] = float(row_cos.min().item())
    return result


__all__ = [
    "ALLOWED_LAYOUT_ATEN_OPS",
    "ALLOWED_METADATA_ATEN_OPS",
    "FORBIDDEN_COMPUTE_ATEN_OPS",
    "ArchitectureConfigContract",
    "DispatchAuditSession",
    "ExecutionMetadata",
    "GraphValidationContract",
    "NativeDispatchViolationError",
    "UnsupportedArchitectureFeatureError",
    "WeightMappingContract",
    "compute_cosine_fp64",
]
