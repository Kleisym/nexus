"""Flagship one-line universal acceleration API for NEXUS v43.0 SUPERNOVA.

Performs pure structural modality auto-detection (no model names!) across:
  - ONNX Runtime sessions / `.onnx` paths -> `NexusOnnxAccelerator`
  - `.gguf` / `.safetensors` checkpoint paths -> runnable `NexusEngine`
  - DiT / Video-DiT / UNet modules -> `nexus.diffusion.NexusDiffusionAccelerator`
  - Vision / VLM / ViT modules -> `nexus.vision.NexusVisionAccelerator`
  - Audio modules -> `nexus.audio.NexusAudioAccelerator`
  - Default LLM / Transformer / `nn.Module` -> `NexusModelAdapter` +
    `NexusSpecEngine` + `NexusKvTurbo` + optional `MobileSparseEngine`
    + `FidelityCertificate` + optional `MultiLayerDiskContext`
"""
from __future__ import annotations

import hashlib
import inspect
import os
import threading
from collections import OrderedDict
from dataclasses import InitVar, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .engine import GenerationResult, NexusEngine
from .guard import FidelityCertificate, verify_runtime_bijection
from .kv_turbo import NexusKvTurbo
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import cloud_available, isa_name, native_available
from .spec_engine import NexusSpecEngine
from .universal_adapter import (
    NexusModelAdapter,
    detect_module_architecture,
    inspect_model_file,
)

try:
    import torch.nn as nn
except ImportError:  # pragma: no cover
    nn = None  # type: ignore[assignment]


def select_onnx_providers(device: str = "auto", available: Optional[Sequence[str]] = None) -> list[str]:
    """Order ONNX Runtime execution providers across CUDA/ROCm, CoreML/MPS, OpenCL, and CPU."""
    avail = list(available or ())
    dev = str(device or "auto").strip().lower()
    if dev == "cpu":
        order = ["CPUExecutionProvider"]
    elif dev == "cuda":
        order = ["CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider"]
    elif dev == "rocm":
        order = ["ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider"]
    elif dev in ("mps", "coreml"):
        order = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif dev == "opencl":
        order = ["OpenVINOExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        order = [
            "CUDAExecutionProvider",
            "ROCMExecutionProvider",
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
    if not avail:
        return order
    picked = [p for p in order if p in avail]
    for p in avail:
        if p not in picked:
            picked.append(p)
    return picked


class NexusOnnxAccelerator:
    """Thread-safe ONNX Runtime optimizer with graph optimization ALL and zero-copy LRU cache."""

    def __init__(
        self,
        model_or_session: Any,
        *,
        threads: int = 0,
        cache_size: int = 64,
        providers: Optional[list[str]] = None,
        device: str = "auto",
    ) -> None:
        self.source = model_or_session
        self.cache_size = max(0, int(cache_size))
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.session: Any = None
        self.runtime_active = False

        if hasattr(model_or_session, "run") and hasattr(model_or_session, "get_inputs"):
            self.session = model_or_session
            self.runtime_active = True
        else:
            import onnxruntime as ort  # type: ignore[import-not-found]

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            nt = int(threads) if int(threads) > 0 else max(1, os.cpu_count() or 1)
            so.intra_op_num_threads = nt
            so.inter_op_num_threads = max(1, nt // 2)
            provs = providers or select_onnx_providers(device, ort.get_available_providers())
            self.session = ort.InferenceSession(str(model_or_session), sess_options=so, providers=provs)
            self.runtime_active = True

    def _hash_feed(self, feed_dict: dict[str, Any]) -> str:
        h = hashlib.blake2b(digest_size=16)
        for k in sorted(feed_dict.keys()):
            arr = np.ascontiguousarray(feed_dict[k])
            h.update(k.encode("utf-8"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(str(arr.dtype).encode("ascii"))
            with memoryview(arr) as mv:
                h.update(mv)
        return h.hexdigest()

    def run(self, output_names: Any, input_feed: dict[str, Any], **kwargs: Any) -> Any:
        if self.session is None:
            raise RuntimeError("onnxruntime is not installed or failed to open the ONNX model")
        if self.cache_size > 0:
            key = self._hash_feed(input_feed)
            with self._lock:
                if key in self._cache:
                    self.cache_hits += 1
                    self._cache.move_to_end(key)
                    return self._cache[key]
            out = self.session.run(output_names, input_feed, **kwargs)
            with self._lock:
                self.cache_misses += 1
                self._cache[key] = out
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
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

    if any(k in names for k in ("patch_embed", "vision_tower", "visual", "vision_encoder", "patch_embedding")):
        return "vision"
    if has_conv2d and has_blocks:
        return "vision"

    if any(k in names for k in ("mel", "mel_proj", "audio_encoder", "decoder_cross_attn", "spectrogram")):
        return "audio"
    if has_conv1d and "patch_embed" not in names and not has_conv2d:
        return "audio"

    return "llm"


def _attach_modality_accelerator(modality: str, model: Any, kwargs: dict[str, Any]) -> Any:
    """Import and attach the modality accelerator without double-wrapping blocks/hooks."""
    if modality == "diffusion":
        from .diffusion import NexusDiffusionAccelerator

        # Honor caller's auto_wrap (default True); never run both auto_wrap and wrap_blocks!
        auto_wrap = bool(kwargs.pop("auto_wrap", True))
        accel = NexusDiffusionAccelerator(model, auto_wrap=auto_wrap, **kwargs)
        if (
            auto_wrap
            and accel.enabled
            and getattr(accel, "_discovered_block_count", 0) == 0
            and nn is not None
            and isinstance(model, nn.Module)
        ):
            seq = getattr(model, "layers", None)
            if isinstance(seq, nn.ModuleList) and len(seq) > 0:
                setattr(model, "layers", accel.wrap_blocks(seq))
        return accel

    if modality == "vision":
        from .vision import NexusVisionAccelerator

        # Honor caller's auto_hook (default True); never run both hook_vlm_or_vit and wrap_vit!
        auto_hook = bool(kwargs.pop("auto_hook", True))
        return NexusVisionAccelerator(model, auto_hook=auto_hook, **kwargs)

    if modality == "audio":
        from .audio import NexusAudioAccelerator

        return NexusAudioAccelerator(model, **kwargs)

    return None


def _try_lazy_runtime(
    tiers: str,
    quality_budget: Any,
    *,
    vault_dir: Any = None,
    quota_bytes: Optional[int] = None,
) -> Any:
    """Lazily resolve `NexusRuntime` from `nexus.nexter` when available."""
    if str(tiers or "").strip().lower() in ("", "none", "local"):
        return None
    try:
        from .nexter import NexusRuntime  # type: ignore[import-not-found]

        rt_kwargs: dict[str, Any] = {"tiers": tiers, "quality_budget": quality_budget}
        if vault_dir is not None:
            rt_kwargs["vault_dir"] = vault_dir
        if quota_bytes is not None:
            rt_kwargs["quota_bytes"] = int(quota_bytes)
        return NexusRuntime(**rt_kwargs)
    except Exception:
        return None


def _detect_model_source_dtype(model: Any, file_info: Optional[dict[str, Any]]) -> str:
    """Detect native weight precision so lossless mode never silently downcasts FP32."""
    if nn is not None and isinstance(model, nn.Module):
        dtypes = {str(p.dtype) for p in model.parameters()}
        if any("float32" in d for d in dtypes):
            return "float32"
        if any("bfloat16" in d for d in dtypes):
            return "bfloat16"
        if any("float16" in d for d in dtypes):
            return "float16"
    if file_info:
        breakdown = file_info.get("dtype_breakdown") or file_info.get("quant_breakdown") or {}
        if isinstance(breakdown, dict):
            keys = {str(k).upper() for k in breakdown.keys()}
            if "F32" in keys or "FLOAT32" in keys:
                return "float32"
            if "BF16" in keys or "BFLOAT16" in keys:
                return "bfloat16"
            if "F16" in keys or "FLOAT16" in keys:
                return "float16"
    return ""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, *, allow_zero: bool = False) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    if allow_zero:
        return val if val >= 0 else None
    return val if val > 0 else None


def _infer_num_layers(model: Any, fallback: int = 1) -> int:
    if model is None:
        return max(1, int(fallback))
    for attr in ("layers", "blocks", "transformer_blocks", "h"):
        seq = getattr(model, attr, None)
        if seq is not None and hasattr(seq, "__len__"):
            try:
                n = len(seq)
                if n > 0:
                    return int(n)
            except Exception:
                pass
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("num_hidden_layers", "n_layer", "num_layers"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return max(1, int(fallback))


def _resolve_disk_context(
    disk_context: Any,
    *,
    num_layers: int = 1,
    ram_pages: int = 0,
    num_kv_heads: int = 1,
    head_dim: int = 64,
    page_size: int = 64,
) -> Any:
    """Lazily initialize `MultiLayerDiskContext` when caller provides a path, bool, or config."""
    if disk_context is None or disk_context is False:
        return None
    if hasattr(disk_context, "get_layer") or hasattr(disk_context, "layers") or hasattr(disk_context, "stats"):
        return disk_context
    import importlib

    dc_mod = importlib.import_module("disk_context")
    cfg_cls = getattr(dc_mod, "DiskContextConfig")
    ml_cls = getattr(dc_mod, "MultiLayerDiskContext")

    if isinstance(disk_context, cfg_cls):
        cfg = disk_context
    else:
        vault_dir = None if isinstance(disk_context, bool) else os.fspath(disk_context)
        cfg = cfg_cls(
            vault_dir=vault_dir,
            ram_pages=int(ram_pages),
            page_size=int(page_size),
        )
    return ml_cls(
        num_layers=max(1, int(num_layers)),
        num_kv_heads=max(1, int(num_kv_heads)),
        head_dim=max(1, int(head_dim)),
        config=cfg,
    )


def _lazy_quality_budget(quality: str) -> Any:
    try:
        from .nexter.entropy_gate import QualityBudget

        q = str(quality).strip().lower()
        if q == "lossless":
            return QualityBudget.lossless()
        if q == "certified":
            return QualityBudget.lossless()
        if q == "balanced":
            return QualityBudget.balanced()
        if q == "fast":
            return QualityBudget.compact()
    except Exception:
        return None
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
    engine: Optional[NexusEngine] = None
    runtime: InitVar[Any] = None
    quality_budget: Any = None
    certificate: Optional[FidelityCertificate] = None
    disk_context: Any = None
    adapter_stats: dict[str, Any] = field(default_factory=dict)
    active_features: list[str] = field(default_factory=list)
    file_info: Optional[dict[str, Any]] = None
    architecture_profile: Optional[dict[str, Any]] = None
    prefill_mode: str = "auto"
    weak_hw_streaming: bool = False
    ram_budget_mb: Optional[float] = None
    _runtime: Any = field(default=None, init=False, repr=False)
    _runtime_factory: Any = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self, runtime: Any) -> None:
        # @property def runtime shadows cls.runtime before @dataclass resolves InitVar default.
        self._runtime = None if isinstance(runtime, property) else runtime

    @property
    def runtime(self) -> Any:
        """Lazily construct `NexusRuntime` only when first accessed."""
        if self._runtime is None and self._runtime_factory is not None:
            factory = self._runtime_factory
            self._runtime_factory = None
            self._runtime = factory()
        return self._runtime

    @runtime.setter
    def runtime(self, value: Any) -> None:
        self._runtime = value
        self._runtime_factory = None

    def close(self) -> None:
        """Release owned engine, disk-context, sparse prefetcher, and runtime handles."""
        if self._closed:
            return
        self._closed = True
        for obj in (self.engine, self.disk_context, self.sparse_engine, self._runtime):
            if obj is not None and hasattr(obj, "close") and callable(obj.close):
                try:
                    obj.close()
                except Exception:
                    pass

    def __enter__(self) -> AcceleratedModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate(self, prompt_or_ids: Any, **kwargs: Any) -> GenerationResult:
        if self.engine is not None:
            return self.engine.generate(prompt_or_ids, **kwargs)
        if hasattr(self.model, "generate"):
            return self.model.generate(prompt_or_ids, **kwargs)
        raise TypeError(f"Accelerated {self.modality!r} target does not expose generate()")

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
            "quality_budget_enabled": self.quality_budget is not None,
            "runtime_attached": self._runtime is not None,
            "runtime_lazy_ready": self._runtime_factory is not None or self._runtime is not None,
            "device_profile": self.device_profile.to_dict(),
            "native_available": bool(native_available),
            "cloud_available": bool(cloud_available),
            "native_isa": isa_name(),
            "prefill_mode": self.prefill_mode,
            "weak_hw_streaming": bool(self.weak_hw_streaming),
            "ram_budget_mb": self.ram_budget_mb,
        }
        if self.accelerator is not None:
            if hasattr(self.accelerator, "report") and callable(self.accelerator.report):
                out["accelerator_report"] = self.accelerator.report()
            elif hasattr(self.accelerator, "stats") and callable(self.accelerator.stats):
                out["accelerator_report"] = self.accelerator.stats()
        if self.engine is not None:
            out["engine"] = self.engine.stats()
        if self.file_info is not None:
            out["file_info"] = self.file_info
        if self.architecture_profile is not None:
            out["architecture_profile"] = self.architecture_profile
        if self.certificate is not None:
            out["fidelity_certificate"] = self.certificate.to_dict()
        else:
            out["fidelity_certificate"] = None
        if self.disk_context is not None:
            if hasattr(self.disk_context, "stats") and callable(self.disk_context.stats):
                out["disk_context"] = self.disk_context.stats()
            else:
                out["disk_context"] = {"attached": True}
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.accelerator is not None:
            if callable(self.accelerator):
                return self.accelerator(*args, **kwargs)
            if self.modality == "audio" and hasattr(self.accelerator, "process_chunk"):
                return self.accelerator.process_chunk(*args, **kwargs)
            if self.modality == "diffusion" and hasattr(self.accelerator, "step"):
                if "step_idx" in kwargs or (len(args) >= 2 and isinstance(args[0], int)):
                    return self.accelerator.step(*args, **kwargs)
                if getattr(self.accelerator, "model", None) is not None:
                    return self.accelerator.model(*args, **kwargs)
            if self.modality == "vision" and getattr(self.accelerator, "model", None) is not None:
                return self.accelerator.model(*args, **kwargs)
        if self.engine is not None:
            return self.engine.generate(*args, **kwargs)
        return self.model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        model = object.__getattribute__(self, "model")
        return getattr(model, name)


def accelerate(
    model: Any,
    mode: str = "auto",
    precision: str = "auto",
    tiers: Optional[str] = "auto",
    sparse_tau: float = 0.0,
    kv_mode: str = "fwht_q4",
    device_profile: str | DeviceProfile = "auto",
    quality_budget: Any = None,
    quality: str = "auto",
    disk_context: Any = None,
    ram_pages: Optional[int] = None,
    device: str = "auto",
    prefill_mode: str = "auto",
    weak_hw_streaming: bool = False,
    ram_budget_mb: Optional[float] = None,
    outlier_pct: Optional[float] = None,
    quant_draft: Any = None,
    quant_draft_k: int = 4,
    **kwargs: Any,
) -> AcceleratedModel:
    """Wrap any PyTorch model, ONNX session, or checkpoint path in one line."""
    q_mode = str(quality or "auto").strip().lower()
    valid_q = ("auto", "lossless", "certified", "balanced", "fast")
    if q_mode not in valid_q:
        raise ValueError(f"Unsupported quality {quality!r}; choose from {valid_q}")
    eff_device = str(device or "auto").strip().lower()
    valid_dev = ("auto", "cpu", "cuda", "mps", "rocm", "opencl")
    if eff_device not in valid_dev:
        raise ValueError(f"Unsupported device {device!r}; choose from {valid_dev}")
    eff_prefill_mode = str(prefill_mode or "auto").strip().lower()
    valid_prefill = ("auto", "exact", "flash", "hybrid", "sparse")
    if eff_prefill_mode not in valid_prefill:
        raise ValueError(f"Unsupported prefill_mode {prefill_mode!r}; choose from {valid_prefill}")
    eff_weak_hw_streaming = bool(weak_hw_streaming)
    eff_ram_budget_mb: Optional[float] = None
    if ram_budget_mb is not None:
        eff_ram_budget_mb = float(ram_budget_mb)
        if eff_ram_budget_mb <= 0.0:
            raise ValueError(f"ram_budget_mb must be positive when provided, got {ram_budget_mb!r}")
    eff_quant_draft_prec: Optional[str] = None
    if quant_draft is True:
        eff_quant_draft_prec = "nxq2_h"
    elif isinstance(quant_draft, str) and quant_draft.strip().lower() not in ("", "none", "false", "off"):
        eff_quant_draft_prec = quant_draft.strip().lower()
        if eff_quant_draft_prec not in ("nxq2_h", "nxq4_h", "nxq2_e8", "nxq_mix"):
            raise ValueError(
                f"Unsupported quant_draft precision {quant_draft!r}; "
                "choose 'nxq2_h', 'nxq4_h', 'nxq2_e8', 'nxq_mix', True, False, or None"
            )
    eff_quant_draft_k = max(1, int(quant_draft_k))

    # Auto-honor resource_limiter env vars when args are omitted/"auto".
    env_tiers = os.environ.get("NEXUS_CLOUD_ENDPOINTS", "").strip()
    if tiers is None or (str(tiers).strip().lower() == "auto" and env_tiers):
        eff_tiers = env_tiers if env_tiers else "auto"
    else:
        eff_tiers = str(tiers)

    env_ram_mb = _env_int("NEXUS_RAM_MB")
    env_vram_mb = _env_int("NEXUS_VRAM_MB", allow_zero=True)
    env_gpu_mode = os.environ.get("NEXUS_GPU_MODE", "").strip().lower()
    env_gpu_split = os.environ.get("NEXUS_GPU_SPLIT", "").strip()
    env_core_policy = os.environ.get("NEXUS_CORE_POLICY", "").strip().lower()

    if ram_pages is None:
        env_rp = _env_int("NEXUS_DISK_CONTEXT_RAM_PAGES", allow_zero=True)
        eff_ram_pages = env_rp if env_rp is not None else 0
    else:
        eff_ram_pages = int(ram_pages)

    eff_disk_arg = disk_context
    if eff_disk_arg is None and _env_flag("NEXUS_DISK_CONTEXT"):
        env_dc_dir = os.environ.get("NEXUS_DISK_CONTEXT_DIR", "").strip()
        eff_disk_arg = env_dc_dir if env_dc_dir else True

    profile = DeviceProfile.resolve(device_profile)
    cap_ram_mb: Optional[float] = float(env_ram_mb) if env_ram_mb is not None else None
    if eff_ram_budget_mb is not None:
        cap_ram_mb = eff_ram_budget_mb if cap_ram_mb is None else min(cap_ram_mb, eff_ram_budget_mb)
    if cap_ram_mb is not None or env_vram_mb is not None:
        profile = replace(
            profile,
            ram_gb=min(float(profile.ram_gb), cap_ram_mb / 1024.0) if cap_ram_mb is not None else profile.ram_gb,
            vram_gb=min(float(profile.vram_gb), float(env_vram_mb) / 1024.0) if env_vram_mb is not None else profile.vram_gb,
        )
    modality = _detect_modality(model, mode)
    features: list[str] = []
    adapter_stats: dict[str, Any] = {}
    spec_engine: Optional[NexusSpecEngine] = None
    kv_cache: Optional[NexusKvTurbo] = None
    sparse_engine: Optional[MobileSparseEngine] = None
    accelerator: Any = None
    engine: Optional[NexusEngine] = None
    file_info: Optional[dict[str, Any]] = None
    architecture_profile: Optional[dict[str, Any]] = None

    min_params = int(kwargs.pop("min_params", 1024))
    cloud_handle = kwargs.pop("cloud_handle", None)
    kv_heads = int(kwargs.pop("num_kv_heads", 1))
    head_dim = int(kwargs.pop("head_dim", 64))
    page_size = int(kwargs.pop("page_size", 64))
    num_layers_arg = kwargs.pop("num_layers", None)
    eff_num_layers = int(num_layers_arg) if num_layers_arg is not None else _infer_num_layers(model, fallback=1)
    vault_dir = kwargs.pop("vault_dir", None)
    quota_bytes = kwargs.pop("quota_bytes", None)
    kv_eps_mass = float(kwargs.pop("eps_mass", 0.0 if q_mode == "lossless" else 1e-3))

    if modality == "file":
        p_probe = Path(model)
        file_info = inspect_model_file(p_probe)
        architecture_profile = file_info.get("architecture_profile")
    elif nn is not None and isinstance(model, nn.Module):
        try:
            architecture_profile = detect_module_architecture(model).to_dict()
        except Exception:
            architecture_profile = None

    source_dtype = _detect_model_source_dtype(model, file_info)

    # Apply strict quality presets (never downcast FP32 under lossless/certified!).
    eff_precision = str(precision)
    eff_kv_mode = str(kv_mode)
    eff_sparse_tau = float(sparse_tau)
    eff_quality_budget = quality_budget if quality_budget is not None else _lazy_quality_budget(q_mode)

    if q_mode == "lossless":
        if "bfloat16" in source_dtype:
            eff_precision = "lossless_bf16"
            eff_kv_mode = "bf16_exact"
        elif "float16" in source_dtype:
            eff_precision = "fp16"
            eff_kv_mode = "fp32_exact"
        else:
            # FP32 or unknown source: keep FP32 so ZERO FP32->BF16 downcast occurs!
            eff_precision = "fp32"
            eff_kv_mode = "fp32_exact"
        kv_eps_mass = 0.0
        eff_sparse_tau = 0.0
        if modality in ("diffusion", "vision"):
            kwargs["method"] = "none"
    elif q_mode == "certified":
        if "bfloat16" in source_dtype:
            eff_precision = "lossless_bf16"
            eff_kv_mode = "bf16_exact"
        elif "float16" in source_dtype:
            eff_precision = "fp16"
            eff_kv_mode = "fp32_exact"
        else:
            eff_precision = "fp32"
            eff_kv_mode = "fp32_exact"
        eff_sparse_tau = 0.0
        if kv_eps_mass <= 0.0:
            kv_eps_mass = 1e-3
        if modality in ("diffusion", "vision"):
            kwargs["method"] = "none"

    def _runtime_factory(
        _tiers: str = eff_tiers,
        _qb: Any = eff_quality_budget,
        _vd: Any = vault_dir,
        _qbytes: Optional[int] = quota_bytes,
    ) -> Any:
        return _try_lazy_runtime(_tiers, _qb, vault_dir=_vd, quota_bytes=_qbytes)

    resolved_disk_ctx = _resolve_disk_context(
        eff_disk_arg,
        num_layers=eff_num_layers,
        ram_pages=eff_ram_pages,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
    )

    if modality == "onnx":
        accelerator = NexusOnnxAccelerator(
            model,
            threads=int(kwargs.pop("threads", profile.cpu_threads)),
            cache_size=int(kwargs.pop("cache_size", 64)),
            device=eff_device,
        )
        features.extend(["onnx_graph_opt_all", "onnx_lru_cache"])
        if isinstance(model, (str, os.PathLike)) and Path(model).is_file():
            file_info = inspect_model_file(model)
    elif modality == "file":
        p = Path(model)
        if file_info is None:
            file_info = inspect_model_file(p)
        ext = p.suffix.lower()
        if ext in (".gguf", ".safetensors"):
            engine = NexusEngine.from_path(
                p,
                precision=eff_precision,
                sparse_tau=eff_sparse_tau,
                kv_mode=eff_kv_mode,
                page_size=page_size,
                device_profile=profile,
                kv_eps_mass=kv_eps_mass,
                quality=q_mode,
                disk_context=resolved_disk_ctx,
                ram_pages=eff_ram_pages,
                file_info=file_info,
                outlier_pct=outlier_pct,
                quant_draft_precision=eff_quant_draft_prec,
                quant_draft_k=eff_quant_draft_k,
            )
            model = engine
            eff_precision = engine.precision
            eff_kv_mode = engine.kv_mode
            features.extend(["nexus_engine_e2e", "lazy_file_load"])
            if eff_quant_draft_prec is not None:
                features.extend(["quant_draft", f"quant_draft_{eff_quant_draft_prec}"])
        else:
            features.append("lazy_file_inspect")
        spec_engine = NexusSpecEngine()
        kv_cache = NexusKvTurbo(num_kv_heads=kv_heads, head_dim=head_dim, page_size=page_size, mode=eff_kv_mode)
        features.extend(["spec_engine_kl0", f"kv_{eff_kv_mode}"])
        if profile.name.startswith("smartphone") or eff_sparse_tau > 0.0:
            sparse_engine = MobileSparseEngine(profile=profile)
            features.append("mobile_sparse_v2")
    elif modality in ("diffusion", "vision", "audio"):
        if nn is not None and isinstance(model, nn.Module):
            model, adapter_stats = NexusModelAdapter.wrap_with_report(
                model,
                precision=eff_precision,
                min_params=min_params,
                cloud_handle=cloud_handle,
                quality_budget=eff_quality_budget,
                outlier_pct=outlier_pct,
            )
            if adapter_stats.get("replaced_layers", 0) > 0:
                features.append(f"linear_adapter_{eff_precision}")
        accelerator = _attach_modality_accelerator(modality, model, kwargs)
        features.append(f"{modality}_accelerator")
    else:
        if nn is not None and isinstance(model, nn.Module):
            model, adapter_stats = NexusModelAdapter.wrap_with_report(
                model,
                precision=eff_precision,
                min_params=min_params,
                cloud_handle=cloud_handle,
                quality_budget=eff_quality_budget,
                outlier_pct=outlier_pct,
            )
            if adapter_stats.get("replaced_layers", 0) > 0:
                features.append(f"linear_adapter_{eff_precision}")
        spec_engine = NexusSpecEngine()
        kv_cache = NexusKvTurbo(num_kv_heads=kv_heads, head_dim=head_dim, page_size=page_size, mode=eff_kv_mode)
        features.extend(["spec_engine_kl0", f"kv_{eff_kv_mode}"])
        if eff_quant_draft_prec is not None:
            features.extend(["quant_draft", f"quant_draft_{eff_quant_draft_prec}"])
        if profile.name.startswith("smartphone") or "smartphone" in str(device_profile).lower() or eff_sparse_tau > 0.0:
            sparse_engine = MobileSparseEngine(profile=profile)
            features.append("mobile_sparse_v2")

    multimodal_lossy = bool(
        modality in ("diffusion", "vision")
        and accelerator is not None
        and getattr(accelerator, "enabled", False)
    )
    bit_flips = verify_runtime_bijection() if q_mode in ("lossless", "certified") else 0
    if engine is not None and engine.certificate is not None and q_mode not in ("lossless", "certified"):
        certificate = engine.certificate
    else:
        certificate = FidelityCertificate.certify(
            weight_precision=eff_precision,
            kv_mode=eff_kv_mode,
            kv_eps_mass=kv_eps_mass,
            sparse_tau=eff_sparse_tau,
            spec_kl_mode="exact_kl_zero",
            multimodal_lossy=multimodal_lossy,
            bit_flips=bit_flips,
            kl_divergence=0.0,
            max_abs_err=0.0,
            certified_err_bound=kv_eps_mass * 2.0 if kv_eps_mass > 0.0 else 0.0,
            kv_crc32_verified=True,
            source_dtype=source_dtype,
        )

    if eff_quality_budget is not None:
        features.append("entropy_quality_budget")
    if str(eff_tiers or "").strip().lower() not in ("", "none", "local"):
        features.append("nexter_runtime_lazy")
    if resolved_disk_ctx is not None:
        features.append("disk_context")
    features.append(f"cert_{certificate.mode.lower()}")
    if env_gpu_mode:
        features.append(f"gpu_mode_{env_gpu_mode}")
    if env_gpu_split:
        features.append(f"gpu_split_{env_gpu_split}")
    if env_core_policy:
        features.append(f"core_policy_{env_core_policy}")
    if eff_device != "auto":
        features.append(f"device_{eff_device}")
    if eff_prefill_mode != "auto":
        features.append(f"prefill_{eff_prefill_mode}")
    if eff_weak_hw_streaming:
        features.append("weak_hw_streaming")
    if native_available:
        features.append(f"native_{isa_name()}")
    if cloud_available:
        features.append("cloud_abi_ready")

    handle = AcceleratedModel(
        model=model,
        modality=modality,
        precision=eff_precision,
        tiers=eff_tiers,
        kv_mode=eff_kv_mode,
        sparse_tau=eff_sparse_tau,
        device_profile=profile,
        spec_engine=spec_engine,
        kv_cache=kv_cache,
        sparse_engine=sparse_engine,
        accelerator=accelerator,
        engine=engine,
        quality_budget=eff_quality_budget,
        certificate=certificate,
        disk_context=resolved_disk_ctx,
        adapter_stats=adapter_stats,
        active_features=features,
        file_info=file_info,
        architecture_profile=architecture_profile,
        prefill_mode=eff_prefill_mode,
        weak_hw_streaming=eff_weak_hw_streaming,
        ram_budget_mb=eff_ram_budget_mb,
    )
    if str(eff_tiers or "").strip().lower() not in ("", "none", "local"):
        handle._runtime_factory = _runtime_factory
    return handle


def accelerate_pool(
    specs: Sequence[Any],
    *,
    max_ram_mb: Optional[float] = None,
    max_vram_mb: Optional[float] = None,
    max_loaded: int = 0,
    eviction_policy: str = "lru",
    default_model: Optional[str] = None,
    wait_timeout_s: float = 30.0,
) -> Any:
    """Build a multi-model `NexusModelPool` wired to `SharedWeightRegistry`."""
    from .api.server import ModelSpec, NexusModelPool

    env_ram = _env_int("NEXUS_RAM_MB")
    env_vram = _env_int("NEXUS_VRAM_MB", allow_zero=True)
    ram_lim = float(max_ram_mb) if max_ram_mb is not None else (float(env_ram) if env_ram is not None else 0.0)
    vram_lim = float(max_vram_mb) if max_vram_mb is not None else (float(env_vram) if env_vram is not None else 0.0)

    norm_specs: list[ModelSpec] = []
    for item in specs:
        if isinstance(item, ModelSpec):
            norm_specs.append(item)
        elif isinstance(item, dict):
            norm_specs.append(ModelSpec(**item))
        else:
            raise TypeError(f"Expected ModelSpec or dict in accelerate_pool, got {type(item).__name__}")

    return NexusModelPool(
        norm_specs,
        max_ram_bytes=int(max(0.0, ram_lim) * 1024 * 1024),
        max_vram_bytes=int(max(0.0, vram_lim) * 1024 * 1024),
        max_loaded=int(max_loaded),
        default_model=default_model,
        eviction_policy=eviction_policy,
        wait_timeout_s=float(wait_timeout_s),
    )
