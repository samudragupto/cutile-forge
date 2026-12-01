"""Public developer SDK for building, compiling, and executing general CuTile graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cutile_forge.sdk.compiler import (
    GLOBAL_KERNEL_REGISTRY,
    CompiledArtifact,
    KernelRegistry,
    compile,
)
from cutile_forge.sdk.device import Device, DType
from cutile_forge.sdk.graph import Graph, TensorHandle
from cutile_forge.sdk.platform import (
    LoadedModelSession,
    autotune_kernel,
    inspect_model,
    load_model,
)

if TYPE_CHECKING:
    from cutile_forge.autotune.tuner import BoundedTuningResult
    from cutile_forge.server.model_manager import (
        ModelLifecycleManager,
        ModelManifest,
        VerifiedModelRegistry,
    )


def __getattr__(name: str) -> Any:
    if name in (
        "BoundedTuningResult",
        "ModelLifecycleManager",
        "ModelManifest",
        "VerifiedModelRegistry",
    ):
        from cutile_forge.sdk import platform

        return getattr(platform, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BoundedTuningResult",
    "CompiledArtifact",
    "DType",
    "Device",
    "GLOBAL_KERNEL_REGISTRY",
    "Graph",
    "KernelRegistry",
    "LoadedModelSession",
    "ModelLifecycleManager",
    "ModelManifest",
    "TensorHandle",
    "VerifiedModelRegistry",
    "autotune_kernel",
    "compile",
    "inspect_model",
    "load_model",
]
