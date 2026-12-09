"""Revision-pinned model registry and single-GPU multi-model lifecycle manager."""

from __future__ import annotations

import gc
import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch

from cutile_forge.engine.kv_cache import KVCapacityError
from cutile_forge.engine.radix_cache import BlockRadixPrefixCache, RadixPrefixCache
from cutile_forge.models.contracts import (
    ArchitectureConfigContract,
    UnsupportedArchitectureFeatureError,
)
from cutile_forge.runtime.native_kv_cache import DynamicBlockPool
from cutile_forge.server.observability import LatencyTracker
from cutile_forge.server.scheduler import ContinuousBatchScheduler, SchedulerDrainingError

SUPPORTED_KV_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp8_e4m3fn"})


def _create_serving_block_pool(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    manifest: ModelManifest,
    device: str,
) -> DynamicBlockPool:
    """Create shared physical KV `DynamicBlockPool` sized for serving concurrency + prefix reuse."""
    block_size = 16
    use_cuda = str(device) == "cuda" and torch.cuda.is_available()
    is_fp8 = manifest.kv_dtype == "fp8_e4m3fn" and use_cuda
    elem_b = 1 if is_fp8 else 2
    scale_b = (2 * block_size * 4) if is_fp8 else 0
    bpb = num_layers * (2 * num_kv_heads * block_size * head_dim * elem_b + scale_b)
    blocks_full = manifest.max_batch_size * ((manifest.max_seq_len + block_size - 1) // block_size)
    default_blocks = min(
        blocks_full + min(64, max(16, blocks_full // 4)),
        max(64, manifest.max_batch_size * 128),
    )
    num_blocks = max(4, int(manifest.extra.get("num_kv_blocks", default_blocks)))
    return DynamicBlockPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        num_blocks=num_blocks,
        gpu_budget_bytes=max(bpb * (num_blocks + 2), 64 * 1024),
        kv_dtype=manifest.kv_dtype,
        device=device,
    )


class ModelState(StrEnum):
    """Lifecycle states for a managed model deployment."""

    REGISTERED = "registered"
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    DRAINING = "draining"
    UNLOADED = "unloaded"
    FAILED = "failed"


class _ManagedServingAdapter:
    """Adapter exposing InferenceEngine-compatible helpers over Native runtimes."""

    def __init__(self, runtime: Any, target: str = "sm_120") -> None:
        self.runtime = runtime
        self.config = runtime.config
        self.target = target
        self.radix_cache = getattr(runtime, "radix_cache", None)

    @property
    def graph_fallback_count(self) -> int:
        return int(getattr(self.runtime, "graph_fallback_count", 0))

    def _to_ids(self, prompt_ids: Any) -> list[int]:
        if hasattr(prompt_ids, "tolist"):
            raw = prompt_ids.tolist()
            return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
        return [int(x) for x in prompt_ids]

    def generate_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> list[int]:
        del temperature, top_k, top_p
        ids = self._to_ids(prompt_ids)
        out, _ = self.runtime.generate(ids, max_new_tokens=max_new_tokens, sync_interval=16)
        return list(out)

    def stream_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Iterator[int]:
        del temperature, top_k, top_p
        ids = self._to_ids(prompt_ids)
        p_t = torch.tensor([ids], dtype=torch.long, device=self.runtime.device)
        tok_t = self.runtime.prefill(p_t)
        yield int(tok_t.item())
        pos = len(ids)
        for _ in range(max(0, max_new_tokens - 1)):
            tok_t = self.runtime.decode_step(tok_t, pos=pos)
            pos += 1
            yield int(tok_t.item())


@dataclass(frozen=True)
class ModelManifest:
    """Declarative revision-pinned specification for a single-GPU model."""

    model_id: str
    model_path: str
    revision: str = "main"
    runtime_kind: str = (
        "auto"  # "auto" | "native_gptq" | "native_fp16" | "synthetic_gptq" | "custom"
    )
    max_seq_len: int = 1024
    max_batch_size: int = 16
    use_cuda_graph: bool = True
    kv_dtype: str = "fp16"
    dtype: str = "float16"
    enable_prefix_cache: bool = True
    radix_cache_entries: int = 64
    allow_remote_code: bool = False
    estimated_vram_mb: float | None = None
    tokenizer_path: str | None = None
    aliases: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    enable_chunked_prefill: bool = False
    prefill_chunk_size: int = 256
    max_num_batched_tokens: int = 512


@dataclass
class ManagedModelEntry:
    """Live runtime, scheduler, cache, and telemetry bundle for a registered model."""

    manifest: ModelManifest
    state: ModelState
    engine: Any
    runtime: Any
    tokenizer: Any | None
    scheduler: ContinuousBatchScheduler | None
    radix_cache: BlockRadixPrefixCache | RadixPrefixCache | None
    latency_tracker: LatencyTracker
    resolved_path: str = ""
    resolved_revision: str = ""
    runtime_kind: str = ""
    loaded_vram_mb: float = 0.0
    loaded_at: float = 0.0
    last_error: str | None = None
    inflight: int = 0
    config: Any = None
    prefix_namespace_kwargs: dict[str, Any] = field(default_factory=dict)
    eos_token_id: int | None = None
    _pinned_model_ref: Any = None


def _current_cuda_allocated_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _current_cuda_reserved_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.memory_reserved() / (1024.0 * 1024.0))
    return 0.0


def _alias_variants(model_id: str) -> list[str]:
    out: list[str] = [model_id]
    for cand in (model_id.replace("_", "-"), model_id.replace("-", "_")):
        if cand not in out:
            out.append(cand)
    return out


class VerifiedModelRegistry:
    """Offline-capable registry enforcing config, revision, and single-GPU contracts."""

    def __init__(self) -> None:
        self._manifests: dict[str, ModelManifest] = {}
        self._aliases: dict[str, str] = {}

    def register(self, manifest: ModelManifest) -> ModelManifest:
        if not manifest.model_id or not manifest.model_id.strip():
            raise ValueError("ModelManifest.model_id must be non-empty")
        if manifest.max_seq_len <= 0:
            raise ValueError("ModelManifest.max_seq_len must be > 0")
        if manifest.max_batch_size <= 0:
            raise ValueError("ModelManifest.max_batch_size must be > 0")
        self._manifests[manifest.model_id] = manifest
        self._aliases[manifest.model_id] = manifest.model_id
        for variant in _alias_variants(manifest.model_id):
            self._aliases.setdefault(variant, manifest.model_id)
        for alias in manifest.aliases:
            if alias:
                self._aliases[alias] = manifest.model_id
                for variant in _alias_variants(alias):
                    self._aliases.setdefault(variant, manifest.model_id)
        return manifest

    def resolve_id(self, model_id: str) -> str | None:
        if model_id in self._manifests:
            return model_id
        if model_id in self._aliases:
            return self._aliases[model_id]
        for variant in _alias_variants(model_id):
            if variant in self._manifests:
                return variant
            if variant in self._aliases:
                return self._aliases[variant]
        return None

    def get(self, model_id: str) -> ModelManifest | None:
        cid = self.resolve_id(model_id)
        return self._manifests.get(cid) if cid is not None else None

    def list_manifests(self) -> list[ModelManifest]:
        return list(self._manifests.values())

    def resolve_local_snapshot(
        self,
        model_path: str,
        revision: str | None = None,
    ) -> tuple[Path, str]:
        """Resolve a local model directory or offline HF snapshot without network calls."""
        p = Path(model_path)
        if p.exists():
            resolved_rev = revision or "local"
            if p.parent.name == "snapshots" and len(p.name) >= 7:
                if revision and revision not in ("main", "default", "local", p.name):
                    raise ValueError(
                        f"Pinned revision '{revision}' does not match local snapshot '{p.name}'"
                    )
                resolved_rev = p.name
            elif (p / "config.json").exists():
                if not revision or revision in ("main", "default"):
                    cfg_bytes = (p / "config.json").read_bytes()
                    resolved_rev = f"local-{hashlib.sha256(cfg_bytes).hexdigest()[:12]}"
            return p, resolved_rev

        from huggingface_hub import snapshot_download

        rev_arg = None if revision in (None, "", "local", "default") else revision
        snap_str = snapshot_download(
            repo_id=model_path,
            revision=rev_arg,
            local_files_only=True,
        )
        snap_path = Path(snap_str)
        resolved_rev = (
            snap_path.name if snap_path.parent.name == "snapshots" else (revision or "local")
        )
        return snap_path, resolved_rev

    def validate_manifest(self, manifest: ModelManifest) -> dict[str, Any]:
        """Validate revision pin, config contract, KV dtype, and estimated GPU VRAM."""
        if manifest.kv_dtype not in SUPPORTED_KV_DTYPES:
            raise UnsupportedArchitectureFeatureError(
                f"Unsupported kv_dtype='{manifest.kv_dtype}'. "
                f"Supported without silent precision changes: {sorted(SUPPORTED_KV_DTYPES)}"
            )
        if manifest.extra.get("trust_remote_code", False) and not manifest.allow_remote_code:
            raise UnsupportedArchitectureFeatureError(
                "Custom trust_remote_code=True is blocked unless allow_remote_code=True is opted in."
            )

        if manifest.runtime_kind in ("synthetic_gptq", "custom"):
            est_mb = (
                float(manifest.estimated_vram_mb)
                if manifest.estimated_vram_mb is not None
                else 64.0
            )
            return {
                "model_id": manifest.model_id,
                "resolved_path": manifest.model_path,
                "resolved_revision": manifest.revision,
                "runtime_kind": manifest.runtime_kind,
                "model_type": "mistral",
                "quantization": (
                    "synthetic" if manifest.runtime_kind == "synthetic_gptq" else "custom"
                ),
                "estimated_vram_mb": est_mb,
                "config": dict(manifest.extra.get("config", {})),
            }

        snap_path, resolved_rev = self.resolve_local_snapshot(
            manifest.model_path, revision=manifest.revision
        )
        cfg_file = snap_path / "config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing config.json in model directory: {snap_path}")
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid config.json object in {snap_path}")

        cfg_for_contract = dict(cfg)
        if manifest.allow_remote_code:
            cfg_for_contract["trust_remote_code"] = False
        ArchitectureConfigContract.validate(cfg_for_contract, single_gpu=True)

        qcfg = cfg.get("quantization_config") or {}
        is_gptq = isinstance(qcfg, dict) and (
            str(qcfg.get("quant_method", "")).lower() == "gptq" or int(qcfg.get("bits", 16)) <= 4
        )
        runtime_kind = manifest.runtime_kind
        if runtime_kind == "auto":
            runtime_kind = "native_gptq" if is_gptq else "native_fp16"

        if manifest.estimated_vram_mb is not None:
            est_mb = float(manifest.estimated_vram_mb)
        else:
            weight_bytes = 0
            for ext in ("*.safetensors", "*.bin"):
                for wf in snap_path.glob(ext):
                    weight_bytes += wf.stat().st_size
            n_layers = int(cfg.get("num_hidden_layers") or 24)
            n_heads = int(cfg.get("num_attention_heads") or 8)
            n_kv = int(cfg.get("num_key_value_heads") or n_heads)
            hidden_size = int(cfg.get("hidden_size") or 2048)
            head_dim = int(cfg.get("head_dim") or max(64, hidden_size // max(1, n_heads)))
            kv_elem_bytes = 1 if manifest.kv_dtype == "fp8_e4m3fn" else 2
            kv_bytes = (
                int(manifest.max_batch_size)
                * int(manifest.max_seq_len)
                * n_layers
                * n_kv
                * head_dim
                * 2
                * kv_elem_bytes
            )
            est_mb = (weight_bytes + kv_bytes) / (1024.0 * 1024.0) + 256.0

        return {
            "model_id": manifest.model_id,
            "resolved_path": str(snap_path),
            "resolved_revision": resolved_rev,
            "runtime_kind": runtime_kind,
            "model_type": str(cfg.get("model_type", "unknown")),
            "quantization": "gptq_4bit" if is_gptq else manifest.dtype,
            "estimated_vram_mb": float(est_mb),
            "config": cfg,
        }


class ModelLifecycleManager:
    """Coordinates single-GPU multi-model loading, warmup, routing, draining, and rollback."""

    def __init__(
        self,
        *,
        vram_budget_mb: float = 16384.0,
        registry: VerifiedModelRegistry | None = None,
        target: str = "sm_120",
        latency_tracker: LatencyTracker | None = None,
        gpu_lock: threading.RLock | None = None,
        max_queue_depth: int | None = None,
        max_queued_tokens: int | None = None,
        batch_wait_ms: float = 1.5,
        engine_factory: (
            Callable[[ModelManifest, dict[str, Any]], tuple[Any, Any, Any | None]] | None
        ) = None,
    ) -> None:
        self.vram_budget_mb = float(vram_budget_mb)
        self.registry = registry or VerifiedModelRegistry()
        self.target = target
        self.shared_latency_tracker = latency_tracker or LatencyTracker()
        self.gpu_lock = gpu_lock or threading.RLock()
        self.max_queue_depth = max_queue_depth
        self.max_queued_tokens = max_queued_tokens
        self.batch_wait_ms = batch_wait_ms
        self._engine_factory = engine_factory

        self._lock = threading.RLock()
        self._entries: dict[str, ManagedModelEntry] = {}
        self._aliases: dict[str, str] = {}
        self._drain_events: list[dict[str, Any]] = []

    def _register_aliases(self, manifest: ModelManifest) -> None:
        cid = manifest.model_id
        self._aliases[cid] = cid
        for variant in _alias_variants(cid):
            self._aliases.setdefault(variant, cid)
        for alias in manifest.aliases:
            if alias:
                self._aliases[alias] = cid
                for variant in _alias_variants(alias):
                    self._aliases.setdefault(variant, cid)

    def resolve_id(self, model_id: str) -> str | None:
        with self._lock:
            if model_id in self._entries:
                return model_id
            if model_id in self._aliases and self._aliases[model_id] in self._entries:
                return self._aliases[model_id]
            for variant in _alias_variants(model_id):
                if variant in self._entries:
                    return variant
                mapped = self._aliases.get(variant)
                if mapped and mapped in self._entries:
                    return mapped
            return None

    def get_entry(self, model_id: str) -> ManagedModelEntry | None:
        with self._lock:
            cid = self.resolve_id(model_id)
            if cid is None:
                return None
            entry = self._entries.get(cid)
            if entry is None or entry.state == ModelState.UNLOADED:
                return None
            return entry

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for entry in self._entries.values():
                if entry.state in (ModelState.READY, ModelState.DRAINING):
                    items.append(
                        {
                            "id": entry.manifest.model_id,
                            "object": "model",
                            "owned_by": "cutile-forge",
                            "state": entry.state.value,
                            "revision": entry.resolved_revision,
                            "runtime_kind": entry.runtime_kind,
                            "loaded_vram_mb": round(entry.loaded_vram_mb, 2),
                            "inflight": entry.inflight,
                            "kv_dtype": entry.manifest.kv_dtype,
                            "max_seq_len": entry.manifest.max_seq_len,
                            "max_batch_size": entry.manifest.max_batch_size,
                        }
                    )
            return items

    def is_ready(self) -> bool:
        with self._lock:
            return any(e.state == ModelState.READY for e in self._entries.values())

    def begin_request(self, model_id: str) -> ManagedModelEntry:
        with self._lock:
            cid = self.resolve_id(model_id)
            if cid is None:
                raise KeyError(f"Unknown model: {model_id}")
            entry = self._entries.get(cid)
            if entry is None or entry.state == ModelState.UNLOADED:
                raise KeyError(f"Unknown model: {model_id}")
            if entry.state != ModelState.READY:
                raise SchedulerDrainingError(
                    f"Model '{cid}' is not ready (state={entry.state.value})"
                )
            entry.inflight += 1
            return entry

    def end_request(self, entry: ManagedModelEntry) -> None:
        with self._lock:
            entry.inflight = max(0, entry.inflight - 1)

    def _active_tracked_vram_mb(self, *, exclude_id: str | None = None) -> float:
        with self._lock:
            return sum(
                e.loaded_vram_mb
                for mid, e in self._entries.items()
                if mid != exclude_id
                and e.state
                in (ModelState.LOADING, ModelState.WARMING, ModelState.READY, ModelState.DRAINING)
            )

    def _build_runtime_components(
        self,
        manifest: ModelManifest,
        validation: dict[str, Any],
    ) -> tuple[Any, Any, Any | None, Any | None]:
        """Construct `(engine, runtime, tokenizer, pinned_model_ref)`."""
        if self._engine_factory is not None:
            eng, rt, tok = self._engine_factory(manifest, validation)
            return eng, rt, tok, None

        rkind = validation["runtime_kind"]
        resolved_path = validation["resolved_path"]
        resolved_rev = validation["resolved_revision"]
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if rkind == "synthetic_gptq":
            from cutile_forge.engine import Mistral7B, ModelConfig
            from cutile_forge.runtime import NativeModelRuntime

            cfg_extra = manifest.extra.get("config", {})
            cfg = ModelConfig(
                vocab_size=int(cfg_extra.get("vocab_size", 512)),
                hidden_size=int(cfg_extra.get("hidden_size", 128)),
                intermediate_size=int(cfg_extra.get("intermediate_size", 256)),
                num_hidden_layers=int(cfg_extra.get("num_hidden_layers", 2)),
                num_attention_heads=int(cfg_extra.get("num_attention_heads", 4)),
                num_key_value_heads=int(cfg_extra.get("num_key_value_heads", 2)),
                head_dim=int(cfg_extra.get("head_dim", 32)),
                max_position_embeddings=max(manifest.max_seq_len, 256),
            )
            model = Mistral7B.from_random(cfg, device=device)
            pool = _create_serving_block_pool(
                num_layers=cfg.num_hidden_layers,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                manifest=manifest,
                device=device,
            )
            rt = NativeModelRuntime(
                model,
                max_seq_len=manifest.max_seq_len,
                kv_dtype=manifest.kv_dtype,
                use_cuda_graph=manifest.use_cuda_graph and device == "cuda",
                max_batch_size=manifest.max_batch_size,
                enable_prefix_cache=manifest.enable_prefix_cache,
                model_revision=f"{manifest.model_id}@{resolved_rev}",
                block_pool=pool,
            )
            return _ManagedServingAdapter(rt, target=self.target), rt, None, model

        if rkind == "native_gptq":
            from transformers import AutoTokenizer

            from cutile_forge.engine import Mistral7B
            from cutile_forge.engine.config import GPUConfig
            from cutile_forge.engine.weight_loader import load_gptq_weights
            from cutile_forge.runtime import NativeModelRuntime

            weights = load_gptq_weights(Path(resolved_path), device=device, pin_ddr5=False)
            model = Mistral7B(
                weights=weights,
                gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False),
                device=device,
            )
            tok_src = manifest.tokenizer_path or resolved_path
            tok = AutoTokenizer.from_pretrained(
                str(tok_src),
                local_files_only=True,
                trust_remote_code=manifest.allow_remote_code,
            )
            pool = _create_serving_block_pool(
                num_layers=model.config.num_hidden_layers,
                num_kv_heads=model.config.num_key_value_heads,
                head_dim=model.config.head_dim,
                manifest=manifest,
                device=device,
            )
            rt = NativeModelRuntime(
                model,
                max_seq_len=manifest.max_seq_len,
                kv_dtype=manifest.kv_dtype,
                use_cuda_graph=manifest.use_cuda_graph and device == "cuda",
                max_batch_size=manifest.max_batch_size,
                enable_prefix_cache=manifest.enable_prefix_cache,
                model_revision=f"{manifest.model_id}@{resolved_rev}",
                block_pool=pool,
            )
            if rt.use_cuda_graph and getattr(rt, "_all_layers_on_gpu", False):
                b_cap = 1
                while b_cap <= manifest.max_batch_size:
                    ws = rt._get_or_create_workspace(b_cap)
                    for ctx_b in rt.context_buckets:
                        if ctx_b <= manifest.max_seq_len:
                            _ = rt._capture_full_step_graph(ws, ctx_b)
                    b_cap *= 2
            return _ManagedServingAdapter(rt, target=self.target), rt, tok, model

        if rkind == "native_fp16":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from cutile_forge.models.checkpoint_loader import extract_hf_decoder_weights
            from cutile_forge.runtime import NativeFP16DecoderRuntime

            dt = torch.float16 if device == "cuda" else torch.float32
            hf_model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                torch_dtype=dt,
                local_files_only=True,
                trust_remote_code=manifest.allow_remote_code,
            )
            graph, fp16_weights = extract_hf_decoder_weights(
                hf_model,
                num_layers=None,
                device=device,
                dtype=dt,
            )
            del hf_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tok_src = manifest.tokenizer_path or resolved_path
            tok = AutoTokenizer.from_pretrained(
                str(tok_src),
                local_files_only=True,
                trust_remote_code=manifest.allow_remote_code,
            )
            b0: Any = graph.blocks[0]
            pool = _create_serving_block_pool(
                num_layers=len(graph.blocks),
                num_kv_heads=int(b0.num_key_value_heads),
                head_dim=int(b0.head_dim),
                manifest=manifest,
                device=device,
            )
            rt_fp16 = NativeFP16DecoderRuntime(
                graph,
                fp16_weights,
                max_seq_len=manifest.max_seq_len,
                kv_dtype=manifest.kv_dtype,
                use_cuda_graph=manifest.use_cuda_graph and device == "cuda",
                max_batch_size=manifest.max_batch_size,
                enable_prefix_cache=manifest.enable_prefix_cache,
                model_revision=f"{manifest.model_id}@{resolved_rev}",
                block_pool=pool,
            )
            if rt_fp16.use_cuda_graph and device == "cuda":
                b_cap = 1
                while b_cap <= manifest.max_batch_size:
                    ws_fp16 = rt_fp16._get_or_create_workspace(b_cap)
                    for ctx_b in rt_fp16.context_buckets:
                        if ctx_b <= manifest.max_seq_len:
                            _ = rt_fp16._capture_full_step_graph(ws_fp16, ctx_b)
                    b_cap *= 2
                if manifest.enable_chunked_prefill:
                    rt_fp16.prepare_prefill_chunk_graphs(chunk_size=manifest.prefill_chunk_size)
            return _ManagedServingAdapter(rt_fp16, target=self.target), rt_fp16, tok, None

        raise UnsupportedArchitectureFeatureError(f"Unsupported runtime_kind='{rkind}'")

    def _warmup_runtime(self, runtime: Any) -> None:
        if not (hasattr(runtime, "prefill_into_slots") and hasattr(runtime, "decode_slots_step")):
            return
        dev = getattr(runtime, "device", torch.device("cpu"))
        is_cuda = str(dev).startswith("cuda") and torch.cuda.is_available()
        max_seq = int(getattr(runtime, "max_seq_len", 3))
        max_bsz = int(getattr(runtime, "max_batch_size", 1))
        use_graph_warm = is_cuda and getattr(runtime, "use_cuda_graph", False)
        has_pool = getattr(runtime, "block_pool", None) is not None
        lengths = (
            [ln for ln in (1, 3, 15, 16, 37, 38, 64, 256) if ln <= max_seq] or [min(3, max_seq)]
            if use_graph_warm
            else [min(3, max_seq)]
        )
        with self.gpu_lock:
            last_tok = None
            for plen in lengths:
                p_t = torch.ones((1, plen), dtype=torch.long, device=dev)
                last_tok = runtime.prefill_into_slots([0], p_t)
            if use_graph_warm and has_pool and max_seq >= 16:
                p_ro = torch.ones((1, 1), dtype=torch.long, device=dev)
                _ = runtime.prefill_into_slots([0], p_ro, pos_offset=15, read_only_kv=True)
            if use_graph_warm and max_bsz >= 2 and max_seq >= 64:
                for plen in (1, 15, 16, 37, 38, 64):
                    p_b = torch.ones((2, plen), dtype=torch.long, device=dev)
                    _ = runtime.prefill_into_slots([0, 1], p_b)
                if has_pool:
                    p_b_ro = torch.ones((2, 1), dtype=torch.long, device=dev)
                    _ = runtime.prefill_into_slots([0, 1], p_b_ro, pos_offset=15, read_only_kv=True)
                if hasattr(runtime, "clear_slot"):
                    runtime.clear_slot(1)
            if last_tok is not None:
                dec_pos = min(max(0, max_seq - 1), lengths[-1])
                _ = runtime.decode_slots_step([0], last_tok.view(1), [dec_pos])
            if hasattr(runtime, "clear_slot"):
                runtime.clear_slot(0)
            if hasattr(runtime, "reset"):
                runtime.reset()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    def _build_entry(
        self,
        manifest: ModelManifest,
        *,
        exclude_budget_id: str | None = None,
    ) -> ManagedModelEntry:
        self.registry.register(manifest)
        validation = self.registry.validate_manifest(manifest)

        est_mb = float(validation["estimated_vram_mb"])
        tracked_mb = self._active_tracked_vram_mb(exclude_id=exclude_budget_id)
        if exclude_budget_id is None:
            current_mb = max(tracked_mb, _current_cuda_allocated_mb())
        else:
            # During swap budget pre-check, evaluate whether resident + new fits when budget allows staging
            current_mb = max(tracked_mb, _current_cuda_allocated_mb())
        if manifest.estimated_vram_mb is not None and current_mb + est_mb > self.vram_budget_mb:
            raise KVCapacityError(
                f"Cannot load '{manifest.model_id}': active {current_mb:.1f} MB + "
                f"estimated {est_mb:.1f} MB exceeds GPU VRAM budget {self.vram_budget_mb:.1f} MB"
            )
        if torch.cuda.is_available() and current_mb + est_mb > self.vram_budget_mb:
            raise KVCapacityError(
                f"Cannot load '{manifest.model_id}': active {current_mb:.1f} MB + "
                f"estimated {est_mb:.1f} MB exceeds GPU VRAM budget {self.vram_budget_mb:.1f} MB"
            )

        pre_alloc_mb = _current_cuda_allocated_mb()
        engine = None
        runtime = None
        tokenizer = None
        pinned_ref = None
        scheduler: ContinuousBatchScheduler | None = None
        try:
            with self.gpu_lock:
                engine, runtime, tokenizer, pinned_ref = self._build_runtime_components(
                    manifest, validation
                )
                self._warmup_runtime(runtime)
            post_alloc_mb = _current_cuda_allocated_mb()
            measured_mb = max(0.0, post_alloc_mb - pre_alloc_mb)
            loaded_vram_mb = (
                measured_mb
                if torch.cuda.is_available() and measured_mb > 1.0
                else float(validation["estimated_vram_mb"])
            )
            if torch.cuda.is_available() and post_alloc_mb > self.vram_budget_mb:
                raise KVCapacityError(
                    f"Post-load VRAM {post_alloc_mb:.1f} MB exceeded budget "
                    f"{self.vram_budget_mb:.1f} MB while loading '{manifest.model_id}'"
                )

            eos_id = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
            resolved_rev = str(validation["resolved_revision"])
            ns_kwargs = {
                "model_revision": f"{manifest.model_id}@{resolved_rev}",
                "kv_dtype": manifest.kv_dtype,
                "kv_layout": "paged_bh_sd",
                "rope_config_hash": str(getattr(runtime, "_rope_config_hash", "")),
                "sliding_window": int(
                    getattr(getattr(runtime, "config", None), "sliding_window", 0) or 0
                ),
            }
            block_pool = getattr(runtime, "block_pool", None) or getattr(
                getattr(runtime, "kv_cache", None), "block_pool", None
            )
            prefix_cache_obj: BlockRadixPrefixCache | RadixPrefixCache | None
            if block_pool is not None:
                block_pc = (
                    BlockRadixPrefixCache(block_pool) if manifest.enable_prefix_cache else None
                )
                prefix_cache_obj = block_pc
                legacy_radix_cache = None
            else:
                block_pc = None
                legacy_radix_cache = (
                    RadixPrefixCache(max_entries=manifest.radix_cache_entries)
                    if manifest.enable_prefix_cache
                    else None
                )
                prefix_cache_obj = legacy_radix_cache
            if hasattr(runtime, "prefill_into_slots") and hasattr(runtime, "decode_slots_step"):
                scheduler = ContinuousBatchScheduler(
                    runtime,
                    max_batch_size=manifest.max_batch_size,
                    batch_wait_ms=self.batch_wait_ms,
                    telemetry=None,
                    block_pool=block_pool,
                    prefix_cache=block_pc,
                    gpu_lock=self.gpu_lock,
                    radix_cache=legacy_radix_cache,
                    prefix_namespace_kwargs=ns_kwargs,
                    max_queue_depth=self.max_queue_depth,
                    max_queued_tokens=self.max_queued_tokens,
                    eos_token_id=eos_id,
                    latency_tracker=self.shared_latency_tracker,
                    enable_chunked_prefill=manifest.enable_chunked_prefill,
                    prefill_chunk_size=manifest.prefill_chunk_size,
                    max_num_batched_tokens=manifest.max_num_batched_tokens,
                )

            return ManagedModelEntry(
                manifest=manifest,
                state=ModelState.READY,
                engine=engine,
                runtime=runtime,
                tokenizer=tokenizer,
                scheduler=scheduler,
                radix_cache=prefix_cache_obj,
                latency_tracker=self.shared_latency_tracker,
                resolved_path=str(validation["resolved_path"]),
                resolved_revision=resolved_rev,
                runtime_kind=str(validation["runtime_kind"]),
                loaded_vram_mb=float(loaded_vram_mb),
                loaded_at=time.time(),
                config=getattr(runtime, "config", getattr(engine, "config", None)),
                prefix_namespace_kwargs=ns_kwargs,
                eos_token_id=eos_id,
                _pinned_model_ref=pinned_ref,
            )
        except Exception:
            if scheduler is not None:
                scheduler.close(timeout_s=1.0)
            del scheduler, engine, runtime, tokenizer, pinned_ref
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            raise

    def load_model(self, manifest: ModelManifest) -> ManagedModelEntry:
        """Validate, load, warm up, and register a ready model on the single GPU."""
        entry = self._build_entry(manifest)
        with self._lock:
            self._entries[manifest.model_id] = entry
            self._register_aliases(manifest)
        return entry

    def _release_entry_resources(
        self,
        model_id: str,
        entry: ManagedModelEntry,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        drained = 0
        if entry.scheduler is not None:
            drained = entry.scheduler.drain(timeout_s=timeout_s)
            entry.scheduler.close(timeout_s=2.0)

        # Wait for FastAPI inflight counter if requests are finishing response assembly
        deadline = time.monotonic() + min(5.0, timeout_s)
        while time.monotonic() < deadline:
            with self._lock:
                if entry.inflight <= 0:
                    break
            time.sleep(0.005)

        if torch.cuda.is_available():
            vram_before_mb = _current_cuda_allocated_mb()
        else:
            vram_before_mb = max(entry.loaded_vram_mb, self._active_tracked_vram_mb())

        entry.scheduler = None
        entry.engine = None
        entry.runtime = None
        entry.tokenizer = None
        entry.radix_cache = None
        entry._pinned_model_ref = None
        entry.state = ModelState.UNLOADED

        gc.collect()
        if torch.cuda.is_available():
            with self.gpu_lock:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            vram_after_mb = _current_cuda_allocated_mb()
        else:
            vram_after_mb = max(0.0, vram_before_mb - entry.loaded_vram_mb)

        reclaimed_mb = max(0.0, vram_before_mb - vram_after_mb)
        report = {
            "model_id": model_id,
            "state": ModelState.UNLOADED.value,
            "drained_requests": int(drained),
            "vram_before_mb": round(vram_before_mb, 2),
            "vram_after_mb": round(vram_after_mb, 2),
            "reclaimed_vram_mb": round(reclaimed_mb, 2),
        }
        with self._lock:
            self._drain_events.append(report)
        return report

    def drain_and_unload(self, model_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
        """Drain inflight requests on `model_id` without drops, then unload & reclaim VRAM."""
        with self._lock:
            cid = self.resolve_id(model_id)
            if cid is None or cid not in self._entries:
                raise KeyError(f"Unknown model: {model_id}")
            entry = self._entries[cid]
            entry.state = ModelState.DRAINING

        report = self._release_entry_resources(cid, entry, timeout_s=timeout_s)
        with self._lock:
            if self._entries.get(cid) is entry:
                del self._entries[cid]
        return report

    def swap_model(
        self,
        old_model_id: str,
        new_manifest: ModelManifest,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        """Stage and warm up `new_manifest` before atomically swapping; roll back cleanly on failure."""
        with self._lock:
            old_cid = self.resolve_id(old_model_id)
            if old_cid is None or old_cid not in self._entries:
                raise KeyError(f"Unknown model to swap: {old_model_id}")
            old_entry = self._entries[old_cid]

        # Build & warm up candidate before touching the live active entry.
        # Any validation/budget/load failure leaves `old_entry` healthy and READY.
        new_entry = self._build_entry(new_manifest)

        with self._lock:
            old_entry.state = ModelState.DRAINING
            self._entries[new_manifest.model_id] = new_entry
            self._register_aliases(new_manifest)
            if old_cid != new_manifest.model_id and self._entries.get(old_cid) is old_entry:
                del self._entries[old_cid]

        drain_report = self._release_entry_resources(old_cid, old_entry, timeout_s=timeout_s)
        return {
            "swapped_from": old_cid,
            "swapped_to": new_manifest.model_id,
            "new_revision": new_entry.resolved_revision,
            "old_drain": drain_report,
        }

    def close_all(self, timeout_s: float = 10.0) -> None:
        with self._lock:
            ids = list(self._entries.keys())
        for mid in ids:
            try:
                self.drain_and_unload(mid, timeout_s=timeout_s)
            except KeyError:
                pass

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            models = {
                mid: {
                    "state": e.state.value,
                    "revision": e.resolved_revision,
                    "inflight": e.inflight,
                    "loaded_vram_mb": round(e.loaded_vram_mb, 2),
                    "radix_cache_hits": e.radix_cache.hits if e.radix_cache else 0,
                    "radix_cache_lookups": e.radix_cache.lookups if e.radix_cache else 0,
                    "chunked_prefill_enabled": (
                        e.scheduler.enable_chunked_prefill
                        if e.scheduler is not None
                        else e.manifest.enable_chunked_prefill
                    ),
                    "prefill_chunks_executed": (
                        e.scheduler.prefill_chunks_executed if e.scheduler is not None else 0
                    ),
                    "prefill_tokens_chunked": (
                        e.scheduler.prefill_tokens_chunked if e.scheduler is not None else 0
                    ),
                    "decode_first_interleaves": (
                        e.scheduler.decode_first_interleaves if e.scheduler is not None else 0
                    ),
                }
                for mid, e in self._entries.items()
            }
            return {
                "vram_budget_mb": self.vram_budget_mb,
                "cuda_allocated_mb": round(_current_cuda_allocated_mb(), 2),
                "cuda_reserved_mb": round(_current_cuda_reserved_mb(), 2),
                "active_model_count": sum(
                    1 for e in self._entries.values() if e.state == ModelState.READY
                ),
                "models": models,
                "drain_events": list(self._drain_events[-16:]),
            }
