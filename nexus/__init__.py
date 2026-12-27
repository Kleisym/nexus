"""NEXUS v25.0 OMNI-CORE — Model-Agnostic Heterogeneous Inference Runtime."""
from __future__ import annotations

__version__ = "25.0.0"

from .accelerate import AcceleratedModel, NexusOnnxAccelerator, accelerate
from .gguf_loader import GGMLType, GGUFReader, GGUFTensorInfo, write_gguf_v3
from .kv_turbo import NexusKvTurbo, fwht
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .spec_engine import NexusSpecEngine
from .universal_adapter import (
    NexusLinear,
    NexusModelAdapter,
    NexusSparseMoELayer,
    inspect_model_file,
)

# Optional sibling submodules loaded lazily so core imports never fail.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "NexusDiffusionAccelerator": (".diffusion", "NexusDiffusionAccelerator"),
    "NexusVisionAccelerator": (".vision", "NexusVisionAccelerator"),
    "NexusAudioAccelerator": (".audio", "NexusAudioAccelerator"),
    "NexusCloudCoordinator": (".cloud.coordinator", "NexusCloudCoordinator"),
    "OmniPlanner": (".core.planner", "OmniPlanner"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    try:
        mod = importlib.import_module(mod_name, package=__name__)
        return getattr(mod, attr_name)
    except Exception as exc:
        raise ImportError(f"Optional export {name!r} is unavailable ({mod_name}): {exc}") from exc


__all__ = [
    "__version__",
    "accelerate",
    "AcceleratedModel",
    "NexusOnnxAccelerator",
    "NexusModelAdapter",
    "NexusLinear",
    "NexusSparseMoELayer",
    "inspect_model_file",
    "GGUFReader",
    "GGUFTensorInfo",
    "GGMLType",
    "write_gguf_v3",
    "NexusSpecEngine",
    "MobileSparseEngine",
    "DeviceProfile",
    "NexusKvTurbo",
    "fwht",
    "NexusDiffusionAccelerator",
    "NexusVisionAccelerator",
    "NexusAudioAccelerator",
    "NexusCloudCoordinator",
    "OmniPlanner",
]
