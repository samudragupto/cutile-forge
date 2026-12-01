"""High-level single-GPU platform SDK for model lifecycle, inspection, and bounded autotuning."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from cutile_forge.autotune.tuner import BoundedTuningResult
    from cutile_forge.server.model_manager import (
        ManagedModelEntry,
        ModelLifecycleManager,
        ModelManifest,
        VerifiedModelRegistry,
    )


class LoadedModelSession:
    """Managed single-GPU model session supporting generation, streaming, and clean unload."""

    def __init__(self, manager: ModelLifecycleManager, entry: ManagedModelEntry) -> None:
        self._manager = manager
        self._entry = entry
        self._closed = False

    @property
    def model_id(self) -> str:
        return self._entry.manifest.model_id

    @property
    def revision(self) -> str:
        return self._entry.resolved_revision

    @property
    def loaded_vram_mb(self) -> float:
        return self._entry.loaded_vram_mb

    def generate(
        self,
        prompt: str | list[int],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> str | list[int]:
        if self._closed:
            raise RuntimeError("LoadedModelSession has already been unloaded")
        if isinstance(prompt, str):
            tok = self._entry.tokenizer
            if tok is not None:
                ids = [int(x) for x in tok.encode(prompt, add_special_tokens=True)]
            else:
                vocab = int(getattr(self._entry.config, "vocab_size", 512))
                ids = [max(1, ord(c) % max(2, vocab)) for c in prompt] or [1]
            out_ids = list(
                self._entry.engine.generate_ids(
                    ids, max_new_tokens=max_new_tokens, temperature=temperature
                )
            )
            if tok is not None:
                return str(tok.decode(out_ids, skip_special_tokens=True))
            return " ".join(str(x) for x in out_ids)
        return list(
            self._entry.engine.generate_ids(
                list(prompt), max_new_tokens=max_new_tokens, temperature=temperature
            )
        )

    def stream(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> Iterator[int]:
        if self._closed:
            raise RuntimeError("LoadedModelSession has already been unloaded")
        dev = getattr(self._entry.runtime, "device", torch.device("cpu"))
        p_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        yield from self._entry.engine.stream_ids(
            p_t, max_new_tokens=max_new_tokens, temperature=temperature
        )

    def unload(self) -> dict[str, Any]:
        if self._closed:
            return {"model_id": self.model_id, "state": "unloaded", "reclaimed_vram_mb": 0.0}
        self._closed = True
        return self._manager.drain_and_unload(self.model_id)

    def __enter__(self) -> LoadedModelSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.unload()


def inspect_model(
    model_path: str | Path,
    *,
    model_id: str | None = None,
    revision: str = "main",
    runtime_kind: str = "auto",
    max_seq_len: int = 1024,
    max_batch_size: int = 16,
    kv_dtype: str = "fp16",
    allow_remote_code: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate checkpoint revision pin, config contract, and VRAM footprint without loading weights."""
    from cutile_forge.server.model_manager import ModelManifest, VerifiedModelRegistry

    p_str = str(model_path)
    mid = model_id or Path(p_str).name or "model"
    manifest = ModelManifest(
        model_id=mid,
        model_path=p_str,
        revision=revision,
        runtime_kind=runtime_kind,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        kv_dtype=kv_dtype,
        allow_remote_code=allow_remote_code,
        extra=dict(extra or {}),
    )
    reg = VerifiedModelRegistry()
    return reg.validate_manifest(manifest)


def load_model(
    model_path: str | Path,
    *,
    model_id: str | None = None,
    revision: str = "main",
    runtime_kind: str = "auto",
    max_seq_len: int = 1024,
    max_batch_size: int = 16,
    use_cuda_graph: bool = True,
    kv_dtype: str = "fp16",
    vram_budget_mb: float = 16384.0,
    allow_remote_code: bool = False,
    extra: dict[str, Any] | None = None,
) -> LoadedModelSession:
    """Validate, load, and warm up a verified model inside an isolated single-GPU lifecycle."""
    from cutile_forge.server.model_manager import ModelLifecycleManager, ModelManifest

    p_str = str(model_path)
    mid = model_id or Path(p_str).name or "model"
    manifest = ModelManifest(
        model_id=mid,
        model_path=p_str,
        revision=revision,
        runtime_kind=runtime_kind,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        use_cuda_graph=use_cuda_graph,
        kv_dtype=kv_dtype,
        allow_remote_code=allow_remote_code,
        extra=dict(extra or {}),
    )
    mgr = ModelLifecycleManager(vram_budget_mb=vram_budget_mb)
    entry = mgr.load_model(manifest)
    return LoadedModelSession(mgr, entry)


def autotune_kernel(
    op: str,
    shape: tuple[int, ...],
    candidates: list[dict[str, Any]],
    eval_fn: Any,
    *,
    reference_fn: Any | None = None,
    max_trials: int = 8,
    max_wall_time_s: float = 10.0,
    default_config: dict[str, Any] | None = None,
    target: str = "auto",
    db_path: Path | str | None = None,
    dtype: str = "float16",
    model_id: str = "",
    quant_format: str = "",
    kv_dtype: str = "fp16",
) -> BoundedTuningResult:
    """Run bounded, accuracy-verified kernel autotuning with deterministic fallback."""
    from cutile_forge.autotune.db import TuningDatabase
    from cutile_forge.autotune.tuner import CostGuidedAutotuner

    tuner = CostGuidedAutotuner(target=target, db=TuningDatabase(db_path) if db_path else None)
    return tuner.tune_bounded(
        op=op,
        shape=shape,
        candidates=candidates,
        eval_fn=eval_fn,
        reference_fn=reference_fn,
        max_trials=max_trials,
        max_wall_time_s=max_wall_time_s,
        default_config=default_config,
        dtype=dtype,
        model_id=model_id,
        quant_format=quant_format,
        kv_dtype=kv_dtype,
    )


def __getattr__(name: str) -> Any:
    if name in ("ModelLifecycleManager", "ModelManifest", "VerifiedModelRegistry"):
        from cutile_forge.server import model_manager

        return getattr(model_manager, name)
    if name == "BoundedTuningResult":
        from cutile_forge.autotune.tuner import BoundedTuningResult

        return BoundedTuningResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BoundedTuningResult",
    "LoadedModelSession",
    "ModelLifecycleManager",
    "ModelManifest",
    "VerifiedModelRegistry",
    "autotune_kernel",
    "inspect_model",
    "load_model",
]
