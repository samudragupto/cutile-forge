"""CuTileForge — Tile-Fusion Graph Compiler & CUDA Tile Ecosystem."""

__version__ = "4.2.0"
version = __version__

from cutile_forge.doctor import run_diagnostics  # noqa: E402
from cutile_forge.forge.fx_backend import register_cutile_forge_backend  # noqa: E402
from cutile_forge.sdk import (  # noqa: E402
    Device,
    DType,
    Graph,
    ModelLifecycleManager,
    ModelManifest,
    VerifiedModelRegistry,
    autotune_kernel,
    compile,
    inspect_model,
    load_model,
)

register_cutile_forge_backend()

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
