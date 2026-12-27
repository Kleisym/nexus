"""Flagship one-line universal acceleration API for NEXUS v25.0 OMNI-CORE.

Performs pure structural modality auto-detection (no model names!) across:
  - ONNX Runtime sessions / `.onnx` paths -> `NexusOnnxAccelerator`
  - DiT / Video-DiT / UNet modules -> `nexus.diffusion.NexusDiffusionAccelerator`
  - Vision / VLM / ViT modules -> `nexus.vision.NexusVisionAccelerator`
  - Audio modules -> `nexus.audio.NexusAudioAccelerator`
  - Default LLM / Transformer / `nn.Module` -> `NexusModelAdapter` +
    `NexusSpecEngine` + `NexusKvTurbo` + optional `MobileSparseEngine`
"""
from __future__ import annotations

import hashlib
import inspect
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .kv_turbo import NexusKvTurbo
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import cloud_available, isa_name, native_available
from .spec_engine import NexusSpecEngine
from .universal_adapter import NexusModelAdapter, inspect_model_file

try:
    import torch.nn as nn
except ImportError:  # pragma: no cover
    nn = None  # type: ignore[assignment]


class NexusOnnxAccelerator:
    """ONNX Runtime optimizer with graph optimization ALL and bounded LRU output cache."""

    def __init__(
        self,
        model_or_session: Any,
        *,
        threads: int = 0,
        cache_size: int = 64,
        providers: Optional[list[str]] = None,
    ) -> None:
        self.source = model_or_session
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.session: Any = None
        self.runtime_active = False

        if hasattr(model_or_session, "run") and hasattr(model_or_session, "get_inputs"):
            self.session = model_or_session
            self.runtime_active = True
        else:
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                nt = int(threads) if int(threads) > 0 else max(1, os.cpu_count() or 1)
                so.intra_op_num_threads = nt
                so.inter_op_num_threads = max(1, nt // 2)
                provs = providers or ort.get_available_providers()
                self.session = ort.InferenceSession(str(model_or_session), sess_options=so, providers=provs)
                self.runtime_active = True
            except Exception:
                self.session = None
                self.runtime_active = False

    def _hash_feed(self, feed_dict: dict[str, Any]) -> str:
        h = hashlib.blake2b(digest_size=16)
        for k in sorted(feed_dict.keys()):
            arr = np.ascontiguousarray(feed_dict[k])
            h.update(k.encode("utf-8"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(str(arr.dtype).encode("ascii"))
            h.update(arr.tobytes())
        return h.hexdigest()

    def run(self, output_names: Any, input_feed: dict[str, Any], **kwargs: Any) -> Any:
        if self.session is None:
            raise RuntimeError("onnxruntime is not installed or failed to open the ONNX model")
        if self.cache_size > 0:
            key = self._hash_feed(input_feed)
            if key in self._cache:
                self.cache_hits += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            self.cache_misses += 1
            out = self.session.run(output_names, input_feed, **kwargs)
            self._cache[key] = out
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return out
        return self.session.run(output_names, input_feed, **kwargs)

    def __call__(self, input_feed: dict[str, Any], output_names: Any = None) -> Any:
        return self.run(output_names, input_feed)

    def report(self) -> dict[str, Any]:
        return {
            "modality": "onnx",
            "runtime_active": self.runtime_active,
            "graph_optimization": "ORT_ENABLE_ALL",
            "cache_size": self.cache_size,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


class _ModalityFallbackAccelerator:
    """Thin structural wrapper when optional modality submodule is not installed."""

    def __init__(self, model: Any, modality: str, **kwargs: Any) -> None:
        self.model = model
        self.modality = modality
        self.options = dict(kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)

    def report(self) -> dict[str, Any]:
        return {"modality": self.modality, "fallback": True, "options": self.options}


def _is_onnx_target(model: Any) -> bool:
    if isinstance(model, (str, os.PathLike)):
        return Path(model).suffix.lower() == ".onnx"
    cls = type(model)
    mod_name = getattr(cls, "__module__", "")
    return "onnxruntime" in mod_name and cls.__name__ == "InferenceSession"


def _detect_modality(model: Any, mode: str) -> str:
    m = str(mode or "auto").strip().lower()
    if m not in ("", "auto"):
        if m in ("dit", "unet", "video", "image"):
            return "diffusion"
        if m in ("vit", "vlm"):
            return "vision"
        return m

    if _is_onnx_target(model):
        return "onnx"
    if isinstance(model, (str, os.PathLike)):
        return "file"

    if nn is None or not isinstance(model, nn.Module):
        return "llm"

    names: set[str] = set()
    has_conv2d = False
    has_conv1d = False
    has_adaln_or_time = False
    has_blocks = False
    for name, mod in model.named_modules():
        low = name.lower()
        tail = low.split(".")[-1]
        if tail:
            names.add(tail)
        if tail in ("blocks", "transformer_blocks", "layers"):
            has_blocks = True
        if any(k in low for k in ("adaln", "modulation", "timestep", "time_embed", "t_embedder")):
            has_adaln_or_time = True
        if isinstance(mod, nn.Conv2d):
            has_conv2d = True
        if isinstance(mod, nn.Conv1d):
            has_conv1d = True

    # Diffusion (DiT / Video-DiT / UNet) structural cues
    if ("down_blocks" in names and "up_blocks" in names) or "unet" in names:
        return "diffusion"
    if has_blocks and has_adaln_or_time:
        return "diffusion"
    try:
        sig = inspect.signature(model.forward)
        params = set(sig.parameters.keys())
        if params.intersection({"t", "timestep", "timesteps"}) and params.intersection(
            {"x", "sample", "hidden_states", "latent"}
        ):
            return "diffusion"
    except (TypeError, ValueError):
        pass

    # Vision / VLM / ViT structural cues
    if any(k in names for k in ("patch_embed", "vision_tower", "visual", "vision_encoder", "patch_embedding")):
        return "vision"
    if has_conv2d and has_blocks:
        return "vision"

    # Audio structural cues
    if any(k in names for k in ("mel", "mel_proj", "audio_encoder", "decoder_cross_attn", "spectrogram")):
        return "audio"
    if has_conv1d and "patch_embed" not in names and not has_conv2d:
        return "audio"

    return "llm"


def _load_optional_modality(modality: str, model: Any, kwargs: dict[str, Any]) -> Any:
    if modality == "diffusion":
        try:
            from .diffusion import NexusDiffusionAccelerator  # type: ignore[import-not-found]

            return NexusDiffusionAccelerator(model, **kwargs)
        except Exception:
            return _ModalityFallbackAccelerator(model, "diffusion", **kwargs)
    if modality == "vision":
        try:
            from .vision import NexusVisionAccelerator  # type: ignore[import-not-found]

            return NexusVisionAccelerator(model, **kwargs)
        except Exception:
            return _ModalityFallbackAccelerator(model, "vision", **kwargs)
    if modality == "audio":
        try:
            from .audio import NexusAudioAccelerator  # type: ignore[import-not-found]

            return NexusAudioAccelerator(model, **kwargs)
        except Exception:
            return _ModalityFallbackAccelerator(model, "audio", **kwargs)
    return None


@dataclass
class AcceleratedModel:
    """Handle returned by `nexus.accelerate(...)` with forwarding and telemetry."""

    model: Any
    modality: str
    precision: str
    tiers: str
    kv_mode: str
    sparse_tau: float
    device_profile: DeviceProfile
    spec_engine: Optional[NexusSpecEngine] = None
    kv_cache: Optional[NexusKvTurbo] = None
    sparse_engine: Optional[MobileSparseEngine] = None
    accelerator: Any = None
    adapter_stats: dict[str, Any] = field(default_factory=dict)
    active_features: list[str] = field(default_factory=list)
    file_info: Optional[dict[str, Any]] = None

    def report(self) -> dict[str, Any]:
        orig = int(self.adapter_stats.get("original_bytes", 0))
        acc = int(self.adapter_stats.get("compressed_bytes", 0))
        if orig == 0 and self.file_info is not None:
            orig = int(self.file_info.get("total_param_bytes", self.file_info.get("file_size_bytes", 0)))
            acc = orig
        ratio = float(orig) / float(acc) if acc > 0 else 1.0
        out: dict[str, Any] = {
            "modality": self.modality,
            "precision": self.precision,
            "replaced_layers": int(self.adapter_stats.get("replaced_layers", 0)),
            "skipped_layers": int(self.adapter_stats.get("skipped_layers", 0)),
            "padded_layers": int(self.adapter_stats.get("padded_layers", 0)),
            "compression_ratio": round(ratio, 3),
            "original_bytes": orig,
            "accelerated_bytes": acc,
            "active_features": list(self.active_features),
            "tiers": self.tiers,
            "kv_mode": self.kv_mode,
            "sparse_tau": float(self.sparse_tau),
            "device_profile": self.device_profile.to_dict(),
            "native_available": bool(native_available),
            "cloud_available": bool(cloud_available),
            "native_isa": isa_name(),
        }
        if self.accelerator is not None and hasattr(self.accelerator, "report"):
            try:
                out["accelerator_report"] = self.accelerator.report()
            except Exception:
                pass
        if self.file_info is not None:
            out["file_info"] = self.file_info
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.accelerator is not None and callable(self.accelerator):
            return self.accelerator(*args, **kwargs)
        return self.model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        model = object.__getattribute__(self, "model")
        return getattr(model, name)


def accelerate(
    model: Any,
    mode: str = "auto",
    precision: str = "auto",
    tiers: str = "auto",
    sparse_tau: float = 0.0,
    kv_mode: str = "fwht_q4",
    device_profile: str | DeviceProfile = "auto",
    **kwargs: Any,
) -> AcceleratedModel:
    """Wrap any PyTorch model, ONNX session, or checkpoint path in one line."""
    profile = DeviceProfile.resolve(device_profile)
    modality = _detect_modality(model, mode)
    features: list[str] = []
    adapter_stats: dict[str, Any] = {}
    spec_engine: Optional[NexusSpecEngine] = None
    kv_cache: Optional[NexusKvTurbo] = None
    sparse_engine: Optional[MobileSparseEngine] = None
    accelerator: Any = None
    file_info: Optional[dict[str, Any]] = None

    min_params = int(kwargs.pop("min_params", 1024))
    cloud_handle = kwargs.pop("cloud_handle", None)
    kv_heads = int(kwargs.pop("num_kv_heads", 1))
    head_dim = int(kwargs.pop("head_dim", 64))
    page_size = int(kwargs.pop("page_size", 64))

    if modality == "onnx":
        accelerator = NexusOnnxAccelerator(
            model,
            threads=int(kwargs.pop("threads", profile.cpu_threads)),
            cache_size=int(kwargs.pop("cache_size", 64)),
        )
        features.extend(["onnx_graph_opt_all", "onnx_lru_cache"])
        if isinstance(model, (str, os.PathLike)) and Path(model).is_file():
            file_info = inspect_model_file(model)
    elif modality == "file":
        file_info = inspect_model_file(model)
        spec_engine = NexusSpecEngine()
        kv_cache = NexusKvTurbo(num_kv_heads=kv_heads, head_dim=head_dim, page_size=page_size, mode=kv_mode)
        features.extend(["lazy_file_inspect", "spec_engine_kl0", f"kv_{kv_mode}"])
        if profile.name.startswith("smartphone") or sparse_tau > 0.0:
            sparse_engine = MobileSparseEngine(profile=profile)
            features.append("mobile_sparse")
    elif modality in ("diffusion", "vision", "audio"):
        if nn is not None and isinstance(model, nn.Module):
            model, adapter_stats = NexusModelAdapter.wrap_with_report(
                model,
                precision=precision,
                min_params=min_params,
                cloud_handle=cloud_handle,
            )
            if adapter_stats.get("replaced_layers", 0) > 0:
                features.append(f"linear_adapter_{precision}")
        accelerator = _load_optional_modality(modality, model, kwargs)
        features.append(f"{modality}_accelerator")
    else:
        # Default LLM / Transformer / generic nn.Module
        if nn is not None and isinstance(model, nn.Module):
            model, adapter_stats = NexusModelAdapter.wrap_with_report(
                model,
                precision=precision,
                min_params=min_params,
                cloud_handle=cloud_handle,
            )
            if adapter_stats.get("replaced_layers", 0) > 0:
                features.append(f"linear_adapter_{precision}")
        spec_engine = NexusSpecEngine()
        kv_cache = NexusKvTurbo(num_kv_heads=kv_heads, head_dim=head_dim, page_size=page_size, mode=kv_mode)
        features.extend(["spec_engine_kl0", f"kv_{kv_mode}"])
        if profile.name.startswith("smartphone") or "smartphone" in str(device_profile).lower() or float(sparse_tau) > 0.0:
            sparse_engine = MobileSparseEngine(profile=profile)
            features.append("mobile_sparse")

    if native_available:
        features.append(f"native_{isa_name()}")
    if cloud_available:
        features.append("cloud_abi_ready")

    return AcceleratedModel(
        model=model,
        modality=modality,
        precision=precision,
        tiers=tiers,
        kv_mode=kv_mode,
        sparse_tau=float(sparse_tau),
        device_profile=profile,
        spec_engine=spec_engine,
        kv_cache=kv_cache,
        sparse_engine=sparse_engine,
        accelerator=accelerator,
        adapter_stats=adapter_stats,
        active_features=features,
        file_info=file_info,
    )
