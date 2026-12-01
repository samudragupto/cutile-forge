"""CuTileForge — Tile-Fusion Graph Compiler & CUDA Tile Ecosystem."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "4.2.0"
version = __version__

from cutile_forge.doctor import run_diagnostics  # noqa: E402
from cutile_forge.forge.fx_backend import register_cutile_forge_backend  # noqa: E402
from cutile_forge.sdk import (  # noqa: E402
    Device,
    DType,
    Graph,
    autotune_kernel,
    compile,
    inspect_model,
    load_model,
)

if TYPE_CHECKING:
    from cutile_forge.server.model_manager import (
        ModelLifecycleManager,
        ModelManifest,
        VerifiedModelRegistry,
    )

register_cutile_forge_backend()


def __getattr__(name: str) -> Any:
    if name in ("ModelLifecycleManager", "ModelManifest", "VerifiedModelRegistry"):
        from cutile_forge.sdk import platform

        return getattr(platform, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DType",
    "Device",
    "Graph",
    "ModelLifecycleManager",
    "ModelManifest",
    "VerifiedModelRegistry",
    "__version__",
    "autotune_kernel",
    "compile",
    "inspect_model",
    "load_model",
    "register_cutile_forge_backend",
    "run_diagnostics",
    "version",
]
