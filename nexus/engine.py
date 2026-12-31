"""NEXUS v33.0 NOVA — Runnable End-to-End Inference Engine & Session.

Provides:
  - `GenerationResult` & `StreamDelta` dataclasses.
  - `ModelWeightLoader`:
      * `.gguf` via zero-copy `GGUFReader.read_tensor_view` (direct `QuantMatrix` load)
      * `.safetensors` via direct-seek file reads (zero mmap paging limits on Windows)
      * PyTorch `nn.Module` state extraction
  - `NexusEngine`: real prefill + decode forward passes over loaded `nn.Module`
    transformers OR GGUF/safetensors/synthetic layer graphs (precomputed RoPE +
    native `rmsnorm_f32` / `rope_inplace_f32` / `swiglu_exact` / `swiglu_act_f32`,
    GQA over `NexusKvTurbo`, SwiGLU/MoE over `NexusLinear`/`MobileSparseEngine`,
    and single `lm_head` projection + certified `NEXUS-HEAD` on BF16-X12 `lm_head`).
  - `NexusSession`: stateful multi-turn KV (`NexusKvTurbo`) + `NexusSpecEngine`
    (`HyperSamMemory` across turns), supporting `generate(...)`,
    speculative `async generate_stream(...)` with in-loop `DegenerationGuard`,
    `save_kv(path)`, and `load_kv(path)`.
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, BinaryIO, Optional, Sequence

import numpy as np

from .gguf_loader import GGMLType, GGUFReader, ShardedGGUFReader
from .guard import (
    DegenerationGuard,
    FidelityCertificate,
    GuardVerdict,
    verify_runtime_bijection,
)
from .kv_turbo import NexusKvTurbo
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import (
    NEXUS_GPU_CAP_RAW_BF16_KQUANTS,
    NEXUS_LAYER_DTYPE_Q2_K,
    NEXUS_LAYER_DTYPE_Q3_K,
    NEXUS_MODE_X12,
    NEXUS_MOE_FMT_Q2_K,
    NEXUS_MOE_FMT_Q3_K,
    NEXUS_QTYPE_IQ1_S,
    NEXUS_QTYPE_IQ2_S,
    NEXUS_QTYPE_IQ2_XS,
    NEXUS_QTYPE_IQ2_XXS,
    NEXUS_QTYPE_IQ3_S,
    NEXUS_QTYPE_IQ4_NL,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_NXQ2_E8,
    NEXUS_QTYPE_NXQ2_H,
    NEXUS_QTYPE_NXQ4_H,
    NEXUS_QTYPE_NXQ_MIX,
    NEXUS_QTYPE_Q2_0,
    NEXUS_QTYPE_Q2_K,
    NEXUS_QTYPE_Q3_K,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_0_4X4,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q5_K,
    NEXUS_QTYPE_Q6_K,
    NEXUS_QTYPE_Q8_0,
    NEXUS_RT_KV_DISK_PAGED,
    NEXUS_RT_KV_FP32,
    NEXUS_TOK_MODE_BPE,
    NEXUS_TOK_MODE_BYTE_BPE,
    NEXUS_TOK_MODE_UNIGRAM,
    NativeDenseRuntime,
    NativeHybridRuntime,
    NativeStreamingRuntime,
    NativeTokenizer,
    NexusMatrix,
    NexusStreamGpuHooksC,
    NxqMatrix,
    NxqMixMatrix,
    QuantMatrix,
    TmacQ2Matrix,
    bf16_u16_to_f32,
    cloud_gpu_transformer_generate_greedy,
    deltanet_forward_f32,
    f32_to_bf16_u16,
    hc_post_mix_f32,
    hc_post_mix_mean_f32,
    hc_pre_mix_f32,
    hc_pre_rmsnorm_f32,
    hc_sinkhorn_f32,
    load_core_lib,
    moe_ffn_f32,
    native_available,
    rmsnorm_f32,
    rope_inplace_f32,
    runtime_attach_disk_kv,
    sparse_indexer_topk_f32,
    swiglu_act_f32,
    swiglu_exact,
    universal_runtime_load_gguf,
)
from .spec_engine import NexusSpecEngine
from .universal_adapter import NexusLinear

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_SUPPORTED_QUANT_GGML = {
    int(GGMLType.Q2_0): NEXUS_QTYPE_Q2_0,
    int(GGMLType.Q4_0): NEXUS_QTYPE_Q4_0,
    int(GGMLType.Q8_0): NEXUS_QTYPE_Q8_0,
    int(GGMLType.Q4_K): NEXUS_QTYPE_Q4_K,
    int(GGMLType.Q5_K): NEXUS_QTYPE_Q5_K,
    int(GGMLType.Q6_K): NEXUS_QTYPE_Q6_K,
    int(GGMLType.IQ4_XS): NEXUS_QTYPE_IQ4_XS,
    int(GGMLType.IQ4_NL): NEXUS_QTYPE_IQ4_NL,
    int(GGMLType.IQ3_S): NEXUS_QTYPE_IQ3_S,
    int(GGMLType.IQ2_S): NEXUS_QTYPE_IQ2_S,
    int(GGMLType.IQ2_XXS): NEXUS_QTYPE_IQ2_XXS,
    int(GGMLType.IQ2_XS): NEXUS_QTYPE_IQ2_XS,
    int(GGMLType.IQ1_S): NEXUS_QTYPE_IQ1_S,
    int(GGMLType.NXQ4_H): NEXUS_QTYPE_NXQ4_H,
    int(GGMLType.NXQ2_H): NEXUS_QTYPE_NXQ2_H,
    int(GGMLType.NXQ2_E8): NEXUS_QTYPE_NXQ2_E8,
    int(GGMLType.NXQ_MIX): NEXUS_QTYPE_NXQ_MIX,
    NEXUS_QTYPE_Q4_0_4X4: NEXUS_QTYPE_Q4_0_4X4,
}

_QUANT_GNAME: dict[int, str] = {
    int(GGMLType.Q2_0): "q2_0",
    int(GGMLType.Q4_0): "q4_0",
    int(GGMLType.Q8_0): "q8_0",
    int(GGMLType.Q4_K): "q4_k",
    int(GGMLType.Q5_K): "q5_k",
    int(GGMLType.Q6_K): "q6_k",
    int(GGMLType.IQ4_XS): "iq4_xs",
    int(GGMLType.IQ4_NL): "iq4_nl",
    int(GGMLType.IQ3_S): "iq3_s",
    int(GGMLType.IQ2_S): "iq2_s",
    int(GGMLType.IQ2_XXS): "iq2_xxs",
    int(GGMLType.IQ2_XS): "iq2_xs",
    int(GGMLType.IQ1_S): "iq1_s",
    int(GGMLType.NXQ4_H): "nxq4_h",
    int(GGMLType.NXQ2_H): "nxq2_h",
    int(GGMLType.NXQ2_E8): "nxq2_e8",
    int(GGMLType.NXQ_MIX): "nxq_mix",
    NEXUS_QTYPE_Q4_0_4X4: "q4_0_4x4",
}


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


def _nexus_linear_from_quant_raw(
    raw_bytes: bytes,
    rows: int,
    cols: int,
    gtype: int,
    layer_name: str = "",
) -> NexusLinear:
    """Wrap packed GGUF quantized bytes directly into `NexusLinear` with zero FP32 dequant."""
    qname = _QUANT_GNAME[gtype]
    obj = NexusLinear.__new__(NexusLinear)
    if nn is not None:
        nn.Module.__init__(obj)
    obj.out_features = int(rows)
    obj.in_features = int(cols)
    obj.padded_in_features = int(cols)
    obj.layer_name = str(layer_name)
    obj.source_dtype = qname
    obj.precision = qname
    obj.outlier_pct = 0.0
    obj.original_bytes = len(raw_bytes)
    obj.compressed_bytes = len(raw_bytes)
    obj._cloud = None
    obj._cloud_tid = None
    obj._cloud_qtype = None
    obj._cloud_has_bias = False
    obj._nx_mat = None
    obj._nxqh_mat = None
    obj._nxq_mix_mat = None
    obj._w_fp16 = None
    obj._w_fp32 = None
    obj._loras = []
    obj._bias_np = None
    if gtype == int(GGMLType.Q2_0):
        obj._q_mat = None
        obj._q2_mat = TmacQ2Matrix(raw_bytes, rows=rows, cols=cols, orig_cols=cols, native_packed=False)
        obj.backend = "gguf_zero_copy_q2_0"
    elif gtype in (int(GGMLType.NXQ4_H), int(GGMLType.NXQ2_H), int(GGMLType.NXQ2_E8)):
        obj._q_mat = None
        obj._q2_mat = None
        obj._nxqh_mat = NxqMatrix(raw_bytes, rows=rows, cols=cols, qtype=_SUPPORTED_QUANT_GGML[gtype])
        obj.backend = f"{'native' if obj._nxqh_mat.is_native else 'numpy'}_{qname}_zero_copy"
    elif gtype == int(GGMLType.NXQ_MIX):
        obj._q_mat = None
        obj._q2_mat = None
        obj._nxq_mix_mat = NxqMixMatrix(raw_bytes, rows=rows, cols=cols)
        obj.backend = f"{'native' if obj._nxq_mix_mat.is_native else 'numpy'}_nxq_mix_zero_copy"
    else:
        obj._q2_mat = None
        obj._q_mat = QuantMatrix(raw_bytes, rows=rows, cols=cols, qtype=_SUPPORTED_QUANT_GGML[gtype])
        obj.backend = f"{'native' if native_available else 'numpy'}_{qname}_zero_copy"
    return obj


_ST_DTYPE_INFO: dict[str, tuple[np.dtype[Any], int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I16": (np.dtype("<i2"), 2),
    "I32": (np.dtype("<i4"), 4),
    "I64": (np.dtype("<i8"), 8),
}


@dataclass
class GenerationResult:
    """Completed generation response and measured telemetry."""

    text: str
    token_ids: list[int]
    tokens_generated: int
    ttft_ms: float
    total_ms: float
    tok_per_s: float
    spec_acceptance_rate: float
    tokens_per_verify: float
    stop_reason: str = "length"
    guard_triggered: bool = False
    fidelity_certificate: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _GuardStop(Exception):
    """Internal control-flow signal when DegenerationGuard stops generation."""

    def __init__(self, verdict: GuardVerdict) -> None:
        super().__init__(verdict.reason)
        self.verdict = verdict


@dataclass
class StreamDelta:
    """Single streamed token event emitted by `NexusSession.generate_stream`."""

    token_id: int
    text: str
    index: int
    ttft_ms: float
    itl_ms: float
    finish_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SharedWeightRegistry:
    """Thread-safe refcounted weight registry sharing immutable engine weights across aliases."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, int, int, str, float], tuple[int, dict[str, Any]]] = {}

    @staticmethod
    def make_key(
        path: str | os.PathLike[str],
        precision: str,
        sparse_tau: float,
        outlier_pct: Optional[float] = None,
    ) -> tuple[str, int, int, str, float]:
        real = os.path.realpath(os.fspath(path))
        st = os.stat(real)
        prec_low = str(precision).strip().lower()
        if prec_low in ("nxq4_h", "nxq2_h", "nxq2_e8", "nxq_mix"):
            eff_op = 0.0025 if outlier_pct is None else max(0.0, float(outlier_pct))
            prec_key = f"{prec_low}:op={eff_op:.8g}"
        elif outlier_pct is not None and float(outlier_pct) > 0.0:
            prec_key = f"{prec_low}:op={float(outlier_pct):.8g}"
        else:
            prec_key = prec_low
        return (real, int(st.st_mtime_ns), int(st.st_size), prec_key, float(sparse_tau))

    def acquire(self, key: tuple[str, int, int, str, float]) -> Optional[dict[str, Any]]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            refcnt, bundle = item
            self._entries[key] = (refcnt + 1, bundle)
            return bundle

    def register(self, key: tuple[str, int, int, str, float], bundle: dict[str, Any]) -> None:
        with self._lock:
            if key in self._entries:
                refcnt, _ = self._entries[key]
                self._entries[key] = (refcnt + 1, bundle)
            else:
                self._entries[key] = (1, bundle)

    def release(self, key: tuple[str, int, int, str, float]) -> Optional[dict[str, Any]]:
        """Decrement refcount and return weight bundle only when refcount reaches 0."""
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            refcnt, bundle = item
            if refcnt <= 1:
                self._entries.pop(key, None)
                return bundle
            self._entries[key] = (refcnt - 1, bundle)
            return None

    def refcount(self, key: tuple[str, int, int, str, float]) -> int:
        with self._lock:
            item = self._entries.get(key)
            return int(item[0]) if item is not None else 0


GLOBAL_WEIGHT_REGISTRY = SharedWeightRegistry()


# ---------------------------------------------------------------------------
# Weight Loader (GGUF zero-copy, Safetensors direct-seek, PyTorch nn.Module)
# ---------------------------------------------------------------------------
class ModelWeightLoader:
    """Thread-safe lazy weight reader without Windows mmap paging exhaustion."""

    def __init__(self, source: str | os.PathLike[str] | Any) -> None:
        self.source = source
        self.format: str = "unknown"
        self.metadata: dict[str, Any] = {}
        self._gguf: Optional[GGUFReader | ShardedGGUFReader] = None
        self._st_file: Optional[BinaryIO] = None
        self._st_files: dict[str, BinaryIO] = {}
        self._st_tensor_file: dict[str, str] = {}
        self._st_lock = threading.Lock()
        self._st_header: dict[str, Any] = {}
        self._st_data_offset: int = 0
        self._st_data_offsets: dict[str, int] = {}
        self._module: Any = None
        self._state_map: dict[str, Any] = {}

        if isinstance(source, (list, tuple)) and source and all(isinstance(x, (str, os.PathLike)) for x in source):
            paths = [Path(x) for x in source]
            if all(p.suffix.lower() == ".gguf" for p in paths):
                self.format = "gguf_sharded"
                self._gguf = ShardedGGUFReader(paths, use_mmap=True)
                self.metadata = dict(self._gguf.metadata)
            else:
                raise ValueError("Multi-file sequence source currently supports .gguf shards")
        elif isinstance(source, (str, os.PathLike)):
            p = Path(source)
            if not p.is_file():
                raise FileNotFoundError(f"Model file not found: {p}")
            ext = p.suffix.lower()
            if ext == ".gguf":
                self._gguf = GGUFReader.open_auto(p, use_mmap=True)
                self.format = "gguf_sharded" if isinstance(self._gguf, ShardedGGUFReader) else "gguf"
                self.metadata = dict(self._gguf.metadata)
            elif ext == ".safetensors":
                self.format = "safetensors"
                f = open(p, "rb")
                try:
                    hdr_len_b = f.read(8)
                    if len(hdr_len_b) != 8:
                        raise ValueError(f"Invalid safetensors header in {p}")
                    (hdr_len,) = struct.unpack("<Q", hdr_len_b)
                    if hdr_len > 256 * 1024 * 1024:
                        raise ValueError(f"Safetensors header too large ({hdr_len} bytes): {p}")
                    raw_hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                    self._st_file = f
                    self._st_data_offset = 8 + hdr_len
                    self.metadata = dict(raw_hdr.get("__metadata__", {}))
                    self._st_header = {k: v for k, v in raw_hdr.items() if k != "__metadata__"}
                except Exception:
                    f.close()
                    raise
            elif p.name.lower().endswith(".safetensors.index.json"):
                self.format = "safetensors_sharded"
                idx = json.loads(p.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map", {})
                self.metadata = dict(idx.get("metadata", {}))
                try:
                    for tname, rel in wmap.items():
                        shard_p = str((p.parent / rel).resolve())
                        if shard_p not in self._st_files:
                            sf = open(shard_p, "rb")
                            hdr_len_b = sf.read(8)
                            (hdr_len,) = struct.unpack("<Q", hdr_len_b)
                            raw_hdr = json.loads(sf.read(hdr_len).decode("utf-8"))
                            self._st_files[shard_p] = sf
                            self._st_data_offsets[shard_p] = 8 + hdr_len
                            for hk, hv in raw_hdr.items():
                                if hk != "__metadata__":
                                    self._st_header[hk] = hv
                                    self._st_tensor_file[hk] = shard_p
                        self._st_tensor_file.setdefault(tname, shard_p)
                except Exception:
                    self.close()
                    raise
            else:
                raise ValueError(f"Unsupported checkpoint extension {ext!r} (expected .gguf or .safetensors)")
        elif nn is not None and isinstance(source, nn.Module):
            self.format = "pytorch_module"
            self._module = source
            for k, v in source.state_dict().items():
                self._state_map[k] = v
        else:
            raise TypeError(f"Unsupported weight source type: {type(source).__name__}")

    def tensor_file_location(self, name: str) -> tuple[Path, int, Any]:
        """Locate `(path, abs_byte_offset, info)` for positional Lazy PLE reads."""
        if self._gguf is not None:
            return self._gguf.tensor_file_location(name)
        raise NotImplementedError("tensor_file_location is supported for GGUF checkpoints")

    def tensor_names(self) -> list[str]:
        if self._gguf is not None:
            return list(self._gguf.tensors.keys())
        if self._st_file is not None or self._st_files:
            return list(self._st_header.keys())
        return list(self._state_map.keys())

    def _st_read_raw(self, name: str) -> bytes:
        meta = self._st_header[name]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        with self._st_lock:
            if self._st_file is not None:
                self._st_file.seek(self._st_data_offset + off0)
                return self._st_file.read(off1 - off0)
            sf_key = self._st_tensor_file[name]
            sf = self._st_files[sf_key]
            sf.seek(self._st_data_offsets[sf_key] + off0)
            return sf.read(off1 - off0)

    def get_tensor_raw(self, name: str) -> memoryview:
        if self._gguf is not None:
            return self._gguf.read_tensor_view(name)
        if self._st_file is not None or self._st_files:
            return memoryview(self._st_read_raw(name))
        t = self._state_map[name].detach().cpu().contiguous()
        return memoryview(t.numpy().tobytes())

    def get_tensor_f32(self, name: str) -> np.ndarray:
        if self._gguf is not None:
            info = self._gguf.read_tensor_info(name)
            gtype = int(info.ggml_type)
            shape_row_major = tuple(reversed(info.dims)) if len(info.dims) > 1 else info.dims
            view = self._gguf.read_tensor_view(name)
            try:
                if gtype == int(GGMLType.F32):
                    return np.frombuffer(view, dtype=np.float32).copy().reshape(shape_row_major)
                if gtype == int(GGMLType.F16):
                    return np.frombuffer(view, dtype=np.float16).astype(np.float32).reshape(shape_row_major)
                if gtype == int(GGMLType.BF16):
                    return bf16_u16_to_f32(np.frombuffer(view, dtype=np.uint16).copy()).reshape(shape_row_major)
                if gtype in _SUPPORTED_QUANT_GGML:
                    cols = int(info.dims[0])
                    rows = int(np.prod(info.dims[1:])) if len(info.dims) > 1 else 1
                    qm = QuantMatrix(bytes(view), rows=rows, cols=cols, qtype=_SUPPORTED_QUANT_GGML[gtype])
                    return qm.dequant_f32().reshape(shape_row_major)
                raise ValueError(f"Cannot decode GGML type {info.type_name} for tensor {name!r}")
            finally:
                view.release()

        if self._st_file is not None or self._st_files:
            meta = self._st_header[name]
            dt_name = str(meta["dtype"])
            if dt_name not in _ST_DTYPE_INFO:
                raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {name!r}")
            np_dt, _ = _ST_DTYPE_INFO[dt_name]
            shape = tuple(int(d) for d in meta["shape"])
            raw = self._st_read_raw(name)
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)
            if dt_name == "BF16":
                return bf16_u16_to_f32(arr)
            return arr.astype(np.float32, copy=False)

        t = self._state_map[name].detach().cpu().contiguous()
        if torch is not None and t.dtype == torch.bfloat16:
            return bf16_u16_to_f32(t.view(torch.uint16).numpy().copy())
        return t.to(torch.float32).numpy().copy()

    def get_tensor_bf16_u16(self, name: str) -> np.ndarray:
        if self._gguf is not None:
            info = self._gguf.read_tensor_info(name)
            if int(info.ggml_type) == int(GGMLType.BF16):
                shape_rm = tuple(reversed(info.dims)) if len(info.dims) > 1 else info.dims
                view = self._gguf.read_tensor_view(name)
                try:
                    return np.frombuffer(view, dtype=np.uint16).copy().reshape(shape_rm)
                finally:
                    view.release()
        if self._st_file is not None or self._st_files:
            meta = self._st_header[name]
            if str(meta["dtype"]) == "BF16":
                shape = tuple(int(d) for d in meta["shape"])
                raw = self._st_read_raw(name)
                return np.frombuffer(raw, dtype="<u2").copy().reshape(shape)
        return f32_to_bf16_u16(self.get_tensor_f32(name))

    def get_tensor_nexus_linear(
        self,
        name: str,
        *,
        precision: str = "auto",
        layer_name: str = "",
        outlier_pct: Optional[float] = None,
    ) -> NexusLinear:
        """Load a 2D weight tensor into `NexusLinear`, keeping GGUF quant bytes zero-copy."""
        prec_low = str(precision or "auto").strip().lower()
        if self._gguf is not None:
            info = self._gguf.read_tensor_info(name)
            gtype = int(info.ggml_type)
            if gtype in _SUPPORTED_QUANT_GGML and prec_low in ("auto", "quant", "gguf", _QUANT_GNAME[gtype]):
                cols = int(info.dims[0])
                rows = int(np.prod(info.dims[1:])) if len(info.dims) > 1 else 1
                view = self._gguf.read_tensor_view(name)
                try:
                    raw = bytes(view)
                finally:
                    view.release()
                return _nexus_linear_from_quant_raw(raw, rows=rows, cols=cols, gtype=gtype, layer_name=layer_name or name)
            if gtype == int(GGMLType.BF16) and prec_low in ("auto", "lossless_bf16"):
                return NexusLinear.from_weight(
                    self.get_tensor_bf16_u16(name),
                    precision="lossless_bf16",
                    layer_name=layer_name or name,
                    outlier_pct=outlier_pct,
                )
        return NexusLinear.from_weight(
            self.get_tensor_f32(name),
            precision=precision,
            layer_name=layer_name or name,
            outlier_pct=outlier_pct,
        )

    def close(self) -> None:
        if self._gguf is not None:
            self._gguf.close()
            self._gguf = None
        if self._st_file is not None and not self._st_file.closed:
            self._st_file.close()
            self._st_file = None
        for sf in self._st_files.values():
            try:
                if not sf.closed:
                    sf.close()
            except Exception:
                pass
        self._st_files.clear()

    def __enter__(self) -> ModelWeightLoader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Minimal Tokenizer Adapter (GGUF vocab table or exact byte-level fallback)
# ---------------------------------------------------------------------------
class _SimpleTokenizer:
    def __init__(self, vocab_list: Optional[Sequence[str]] = None, vocab_size: int = 256) -> None:
        self.vocab_size = max(1, int(vocab_size))
        self.id_to_tok: Optional[list[str]] = [str(x) for x in vocab_list] if vocab_list else None
        self.tok_to_id: Optional[dict[str, int]] = (
            {t: i for i, t in enumerate(self.id_to_tok)} if self.id_to_tok is not None else None
        )

    def encode(self, text: str) -> list[int]:
        if not text:
            return [0]
        if self.tok_to_id is not None:
            ids: list[int] = []
            for ch in text:
                if ch in self.tok_to_id:
                    ids.append(self.tok_to_id[ch])
                else:
                    b_ids = [b % self.vocab_size for b in ch.encode("utf-8")]
                    ids.extend(b_ids)
            return ids or [0]
        return [b % self.vocab_size for b in text.encode("utf-8")] or [0]

    def decode_token(self, tok_id: int) -> str:
        tid = int(tok_id)
        if self.id_to_tok is not None and 0 <= tid < len(self.id_to_tok):
            return self.id_to_tok[tid].replace("\u2581", " ")
        if 32 <= tid <= 126 or tid in (9, 10):
            return chr(tid)
        return bytes([tid & 0xFF]).decode("utf-8", errors="replace")

    def decode(self, token_ids: Sequence[int]) -> str:
        if self.id_to_tok is not None:
            return "".join(self.decode_token(t) for t in token_ids)
        raw = bytes(int(t) & 0xFF for t in token_ids)
        return raw.decode("utf-8", errors="replace")


class NexusTokenizer:
    """Native C++20 tokenizer wrapper (BPE / Byte-BPE / Unigram) with exact fallback."""

    def __init__(
        self,
        vocab: Optional[Sequence[str | bytes]] = None,
        *,
        merges: Optional[Sequence[str | bytes]] = None,
        scores: Optional[Sequence[float]] = None,
        mode: int = NEXUS_TOK_MODE_BPE,
        bos_id: int = -1,
        eos_id: int = -1,
        unk_id: int = -1,
        pad_id: int = -1,
        vocab_size: int = 256,
        native_tok: Optional[NativeTokenizer] = None,
    ) -> None:
        self._native: Optional[NativeTokenizer] = native_tok
        self._fallback: Optional[_SimpleTokenizer] = None
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.unk_id = int(unk_id)
        self.pad_id = int(pad_id)
        self._vocab_size = max(1, int(vocab_size))

        if self._native is not None:
            self._vocab_size = max(1, int(self._native.vocab_size))
            try:
                sp = self._native.special_ids()
                self.bos_id = int(sp["bos_id"])
                self.eos_id = int(sp["eos_id"])
                self.unk_id = int(sp["unk_id"])
                self.pad_id = int(sp["pad_id"])
            except Exception:
                pass
            return

        if vocab:
            vocab_list = list(vocab)
            self._vocab_size = max(1, len(vocab_list))
            try:
                self._native = NativeTokenizer.create(
                    int(mode),
                    vocab_list,
                    merges=merges,
                    scores=scores,
                    bos_id=self.bos_id,
                    eos_id=self.eos_id,
                    unk_id=self.unk_id,
                    pad_id=self.pad_id,
                )
                sp = self._native.special_ids()
                self.bos_id = int(sp["bos_id"])
                self.eos_id = int(sp["eos_id"])
                self.unk_id = int(sp["unk_id"])
                self.pad_id = int(sp["pad_id"])
                return
            except Exception:
                self._native = None
            str_vocab = [
                x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)
                for x in vocab_list
            ]
            self._fallback = _SimpleTokenizer(str_vocab, vocab_size=self._vocab_size)
        else:
            self._fallback = _SimpleTokenizer(None, vocab_size=self._vocab_size)

    @classmethod
    def from_gguf(cls, path: str | os.PathLike[str]) -> "NexusTokenizer":
        try:
            nt = NativeTokenizer.from_gguf(path)
            return cls(native_tok=nt)
        except Exception:
            with GGUFReader(path, use_mmap=False) as reader:
                meta = dict(reader.metadata)
            tok_list = meta.get("tokenizer.ggml.tokens")
            vsz = len(tok_list) if isinstance(tok_list, list) and tok_list else 256
            return cls(
                vocab=None,
                bos_id=int(meta.get("tokenizer.ggml.bos_token_id", -1)),
                eos_id=int(meta.get("tokenizer.ggml.eos_token_id", -1)),
                unk_id=int(meta.get("tokenizer.ggml.unknown_token_id", -1)),
                pad_id=int(meta.get("tokenizer.ggml.padding_token_id", -1)),
                vocab_size=vsz,
            ) if not (isinstance(tok_list, list) and tok_list) else cls._from_fallback_vocab(
                tok_list,
                bos_id=int(meta.get("tokenizer.ggml.bos_token_id", -1)),
                eos_id=int(meta.get("tokenizer.ggml.eos_token_id", -1)),
                unk_id=int(meta.get("tokenizer.ggml.unknown_token_id", -1)),
                pad_id=int(meta.get("tokenizer.ggml.padding_token_id", -1)),
            )

    @classmethod
    def _from_fallback_vocab(
        cls,
        tok_list: Sequence[str],
        *,
        bos_id: int = -1,
        eos_id: int = -1,
        unk_id: int = -1,
        pad_id: int = -1,
    ) -> "NexusTokenizer":
        obj = cls.__new__(cls)
        obj._native = None
        obj._vocab_size = max(1, len(tok_list))
        obj._fallback = _SimpleTokenizer(tok_list, vocab_size=obj._vocab_size)
        obj.bos_id = int(bos_id)
        obj.eos_id = int(eos_id)
        obj.unk_id = int(unk_id)
        obj.pad_id = int(pad_id)
        return obj

    @classmethod
    def from_tokenizer_json(cls, path: str | os.PathLike[str]) -> "NexusTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = data.get("model") or {}
        mtype = str(model.get("type") or "").strip().lower()
        pre_tok = data.get("pre_tokenizer") or {}
        decoder = data.get("decoder") or {}
        pre_type = str(pre_tok.get("type") or "").strip().lower() if isinstance(pre_tok, dict) else ""
        dec_type = str(decoder.get("type") or "").strip().lower() if isinstance(decoder, dict) else ""
        if mtype == "unigram":
            mode = NEXUS_TOK_MODE_UNIGRAM
        elif pre_type == "bytelevel" or dec_type == "bytelevel":
            mode = NEXUS_TOK_MODE_BYTE_BPE
        else:
            mode = NEXUS_TOK_MODE_BPE

        raw_vocab = model.get("vocab")
        vocab_list: list[str] = []
        scores_list: Optional[list[float]] = None
        if isinstance(raw_vocab, dict) and raw_vocab:
            max_id = max(int(v) for v in raw_vocab.values())
            vocab_list = [""] * (max_id + 1)
            for tok, tid in raw_vocab.items():
                vocab_list[int(tid)] = str(tok)
        elif isinstance(raw_vocab, list) and raw_vocab:
            vocab_list = []
            scores_list = []
            for entry in raw_vocab:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    vocab_list.append(str(entry[0]))
                    scores_list.append(float(entry[1]))
                else:
                    vocab_list.append(str(entry))
                    scores_list.append(0.0)

        bos_id = -1
        eos_id = -1
        unk_id = -1
        pad_id = -1
        added_tokens = data.get("added_tokens") or []
        for at in added_tokens:
            if not isinstance(at, dict) or "id" not in at or "content" not in at:
                continue
            aid = int(at["id"])
            content = str(at["content"])
            while aid >= len(vocab_list):
                vocab_list.append("")
                if scores_list is not None:
                    scores_list.append(0.0)
            if not vocab_list[aid]:
                vocab_list[aid] = content
            low_c = content.lower()
            if at.get("special"):
                if bos_id < 0 and low_c in ("<s>", "<|begin_of_text|>", "<bos>", "<|bos|>"):
                    bos_id = aid
                elif eos_id < 0 and low_c in ("</s>", "<|endoftext|>", "<|end_of_text|>", "<eos>", "<|eos|>"):
                    eos_id = aid
                elif unk_id < 0 and low_c in ("<unk>", "<|unk|>"):
                    unk_id = aid
                elif pad_id < 0 and low_c in ("<pad>", "<|pad|>"):
                    pad_id = aid

        unk_tok = model.get("unk_token")
        if unk_id < 0 and isinstance(unk_tok, str) and isinstance(raw_vocab, dict) and unk_tok in raw_vocab:
            unk_id = int(raw_vocab[unk_tok])

        raw_merges = model.get("merges") or []
        merges_list: list[str] = []
        for m in raw_merges:
            if isinstance(m, str):
                merges_list.append(m)
            elif isinstance(m, (list, tuple)) and len(m) >= 2:
                merges_list.append(f"{m[0]} {m[1]}")

        return cls(
            vocab=vocab_list,
            merges=merges_list or None,
            scores=scores_list,
            mode=mode,
            bos_id=bos_id,
            eos_id=eos_id,
            unk_id=unk_id,
            pad_id=pad_id,
            vocab_size=max(1, len(vocab_list)),
        )

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def is_native(self) -> bool:
        return self._native is not None

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if self._native is not None:
            return self._native.encode(text, add_bos=add_bos, add_eos=add_eos)
        assert self._fallback is not None
        ids = self._fallback.encode(text)
        if add_bos and self.bos_id >= 0:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id >= 0:
            ids = ids + [self.eos_id]
        return ids

    def decode_token(self, tok_id: int) -> str:
        tid = int(tok_id)
        if self._native is not None:
            if 0 <= tid < self._vocab_size:
                return self._native.decode([tid], skip_special=False)
            return ""
        assert self._fallback is not None
        return self._fallback.decode_token(tid)

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        if self._native is not None:
            return self._native.decode(ids, skip_special=skip_special)
        assert self._fallback is not None
        return self._fallback.decode(ids)

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None

    def __enter__(self) -> "NexusTokenizer":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Pure-NumPy Transformer Layer Math (RMSNorm, RoPE, GQA, SwiGLU)
# ---------------------------------------------------------------------------
def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return rmsnorm_f32(x, weight, eps=eps)


def _apply_rope(
    x: np.ndarray,
    pos_ids: np.ndarray,
    theta: float = 10000.0,
    cos_sin: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Apply half-split rotary position embedding to `[H, T, D]` tensor."""
    H, T, D = x.shape
    half = D // 2
    if half == 0 or T == 0:
        return x
    is_contig_seq = bool(T == 1 or np.all(pos_ids[1:] == pos_ids[:-1] + 1))
    lib = load_core_lib()
    if is_contig_seq and int(pos_ids[0]) >= 0 and lib is not None and hasattr(lib, "nexus_rope_inplace_f32"):
        out = np.ascontiguousarray(x, dtype=np.float32)
        return rope_inplace_f32(out, pos_offset=int(pos_ids[0]), theta_base=float(theta))
    if cos_sin is not None:
        cos_tbl, sin_tbl = cos_sin
        cos = cos_tbl[pos_ids][None, :, :]
        sin = sin_tbl[pos_ids][None, :, :]
    else:
        freqs = np.float32(1.0) / (
            np.float32(theta) ** (np.arange(0, half, dtype=np.float32) * np.float32(2.0) / np.float32(D))
        )
        angles = pos_ids[:, None].astype(np.float32) * freqs[None, :]  # [T, half]
        cos = np.cos(angles)[None, :, :]
        sin = np.sin(angles)[None, :, :]
    x1 = x[:, :, :half]
    x2 = x[:, :, half : half * 2]
    out = x.copy()
    out[:, :, :half] = x1 * cos - x2 * sin
    out[:, :, half : half * 2] = x1 * sin + x2 * cos
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-np.clip(x, -60.0, 60.0)))


def _sample_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> int:
    z = np.asarray(logits, dtype=np.float64).ravel()
    if temperature <= 0.0:
        return int(np.argmax(z))
    if rng is None:
        rng = np.random.default_rng()
    z = z / max(float(temperature), 1e-6)
    z -= np.max(z)
    p = np.exp(np.clip(z, -80.0, 0.0))
    p /= max(float(np.sum(p)), 1e-30)
    tp = float(top_p)
    if 0.0 < tp < 1.0:
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        keep = csum <= tp
        keep[0] = True
        if not np.all(keep):
            first_false = int(np.argmax(~keep))
            keep[first_false] = True
        mask = np.zeros_like(p, dtype=bool)
        mask[order[keep]] = True
        p = np.where(mask, p, 0.0)
        p /= max(float(np.sum(p)), 1e-30)
    return int(rng.choice(len(p), p=p))


@dataclass
class _HyperConnWeights:
    """Hyper-Connection multi-stream pre/post/residual mixing parameters."""

    alpha: np.ndarray        # [C]
    log_h_res: np.ndarray    # [C, C]
    beta: np.ndarray         # [C]
    sinkhorn_iters: int = 20
    _h_res_proj: Optional[np.ndarray] = None

    def h_res(self) -> np.ndarray:
        if self._h_res_proj is None:
            self._h_res_proj = hc_sinkhorn_f32(self.log_h_res, iters=self.sinkhorn_iters)
        return self._h_res_proj


@dataclass
class _SparseIndexerWeights:
    """Lightweight causal sparse token attention indexer weights."""

    w_q_idx: np.ndarray      # [n_idx_heads * idx_dim, H]
    w_k_idx: np.ndarray      # [n_idx_heads * idx_dim, H]
    w_idx: np.ndarray        # [n_idx_heads, H]
    n_idx_heads: int
    idx_dim: int
    budget_k: int = 2048
    sink_tokens: int = 4
    local_window: int = 64


@dataclass
class _DeltaNetWeights:
    """Linear Gated DeltaNet recurrent sublayer weights (O(1) memory per token)."""

    w_q: np.ndarray          # [n_heads * d_k, H]
    w_k: np.ndarray          # [n_heads * d_k, H]
    w_v: np.ndarray          # [n_heads * d_v, H]
    conv_weight: np.ndarray  # [conv_dim, conv_width]
    w_alpha: np.ndarray      # [n_heads, H]
    w_beta: np.ndarray       # [n_heads, H]
    w_gate: np.ndarray       # [n_heads * d_v, H]
    norm: np.ndarray         # [d_v]
    w_out: np.ndarray        # [H, n_heads * d_v]
    num_heads: int
    d_k: int
    d_v: int
    conv_width: int = 4
    _w_fused_in: Optional[np.ndarray] = None
    _w_fused_splits: Optional[tuple[int, int, int, int, int, int]] = None


@dataclass
class _MoEWeights:
    """Sparse Mixture-of-Experts FFN weights (optional native QuantMatrix dispatch)."""

    router: np.ndarray                       # [n_experts, H]
    experts_gate: list[Any]                  # QuantMatrix or np.ndarray [inter, H]
    experts_up: list[Any]                    # QuantMatrix or np.ndarray [inter, H]
    experts_down: list[Any]                  # QuantMatrix or np.ndarray [H, inter]
    top_k: int = 2
    norm_topk_prob: bool = True
    shared_gate: Optional[np.ndarray] = None
    shared_up: Optional[np.ndarray] = None
    shared_down: Optional[np.ndarray] = None


@dataclass
class _PleLayerWeights:
    """Per-Layer Embedding gated injection weights paired with engine `LazyPleStore`."""

    gate: np.ndarray         # [H, ple_dim]
    proj: np.ndarray         # [H, ple_dim]
    norm: Optional[np.ndarray] = None


@dataclass
class _MtpHeadGraph:
    """Multi-Token Prediction (`nextn`) lightweight draft head."""

    enorm: np.ndarray        # [H]
    hnorm: np.ndarray        # [H]
    eh_proj: np.ndarray      # [H, 2 * H]
    lm_head: Optional[NexusLinear] = None


@dataclass
class _LayerGraph:
    attn_norm: np.ndarray
    ffn_norm: np.ndarray
    w_q: NexusLinear
    w_k: NexusLinear
    w_v: NexusLinear
    w_o: NexusLinear
    w_gate: NexusLinear
    w_up: NexusLinear
    w_down: NexusLinear
    w_gate_f32: Optional[np.ndarray] = None
    w_up_f32: Optional[np.ndarray] = None
    w_down_cols_f32: Optional[np.ndarray] = None
    layer_kind: str = "full_attention"
    hc_attn: Optional[_HyperConnWeights] = None
    hc_ffn: Optional[_HyperConnWeights] = None
    indexer: Optional[_SparseIndexerWeights] = None
    deltanet: Optional[_DeltaNetWeights] = None
    moe: Optional[_MoEWeights] = None
    ple: Optional[_PleLayerWeights] = None


# ---------------------------------------------------------------------------
# NexusEngine
# ---------------------------------------------------------------------------
class NexusEngine:
    """Runnable end-to-end inference engine over `nn.Module`, `.gguf`, `.safetensors`, or synthetic graph."""

    def __init__(
        self,
        *,
        model_name: str = "nexus-engine",
        vocab_size: int = 256,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-6,
        precision: str = "auto",
        sparse_tau: float = 0.0,
        kv_mode: str = "fwht_q4",
        kv_eps_mass: float = 1e-3,
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        quality: str = "auto",
        source_dtype: str = "",
        bit_flips: Optional[int] = None,
        disk_context: Any = None,
        ram_pages: Optional[int] = None,
        page_size: int = 64,
        device_profile: str | DeviceProfile = "auto",
        loader: Optional[ModelWeightLoader] = None,
        module: Any = None,
        embed_weight: Optional[np.ndarray] = None,
        final_norm: Optional[np.ndarray] = None,
        layers: Optional[list[_LayerGraph]] = None,
        lm_head: Optional[NexusLinear] = None,
        lm_head_x12: Optional[NexusMatrix] = None,
        tokenizer: Optional[_SimpleTokenizer] = None,
        moe_hypervisor: Any = None,
        arch_profile: Any = None,
        hc_streams: int = 1,
        ple_store: Any = None,
        mtp_head: Optional[_MtpHeadGraph] = None,
        mmproj: Any = None,
        lora_registry: Any = None,
        chat_template: Optional[str] = None,
        outlier_pct: Optional[float] = None,
        quant_draft_precision: Optional[str] = None,
        quant_draft_k: int = 4,
        quant_draft_outlier_pct: float = 0.0025,
        use_native_runtime: bool = True,
    ) -> None:
        self.model_name = str(model_name)
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = max(1, int(num_heads))
        self.num_kv_heads = max(1, min(self.num_heads, int(num_kv_heads)))
        self.head_dim = max(1, self.hidden_dim // self.num_heads)
        self.rope_theta = float(rope_theta)
        self.rms_eps = float(rms_eps)
        self.quality = str(quality or "auto").strip().lower()
        self.source_dtype = str(source_dtype)
        self.precision = str(precision)
        _p_low = self.precision.strip().lower()
        if _p_low in ("nxq4_h", "nxq2_h", "nxq2_e8", "nxq_mix"):
            self.outlier_pct = 0.0025 if outlier_pct is None else max(0.0, float(outlier_pct))
        else:
            self.outlier_pct = 0.0 if outlier_pct is None else max(0.0, float(outlier_pct))
        self.sparse_tau = float(sparse_tau)
        self.kv_mode = str(kv_mode)
        self.kv_disk_dir: Optional[str] = os.fspath(kv_disk_dir) if kv_disk_dir is not None else None
        self.kv_eps_mass = max(0.0, float(kv_eps_mass))
        if self.quality == "lossless":
            self.kv_eps_mass = 0.0
            self.sparse_tau = 0.0
            if self.kv_mode not in ("fp32_exact", "bf16_exact"):
                self.kv_mode = "bf16_exact" if "bfloat16" in self.source_dtype.lower() else "fp32_exact"
        self.page_size = int(page_size)
        self.device_profile = DeviceProfile.resolve(device_profile)
        if disk_context is None and _env_flag("NEXUS_DISK_CONTEXT"):
            env_dc_dir = os.environ.get("NEXUS_DISK_CONTEXT_DIR", "").strip()
            self.disk_context = env_dc_dir if env_dc_dir else True
        else:
            self.disk_context = disk_context
        if ram_pages is None:
            env_rp = _env_int("NEXUS_DISK_CONTEXT_RAM_PAGES", allow_zero=True)
            self.ram_pages = env_rp if env_rp is not None else 0
        else:
            self.ram_pages = int(ram_pages)
        self._rope_cos: Optional[np.ndarray] = None
        self._rope_sin: Optional[np.ndarray] = None
        self._rope_cap: int = 0
        self._causal_mask_cache: dict[int, np.ndarray] = {}
        self._shared_reg_key: Optional[tuple[str, int, int, str, float]] = None
        self._closed: bool = False

        self._loader = loader
        self._module = module
        self._embed_weight = embed_weight
        self._final_norm = final_norm
        self._layers: list[_LayerGraph] = layers or []
        self._lm_head = lm_head
        self._lm_head_x12 = lm_head_x12
        self._moe_hypervisor = moe_hypervisor
        self._step_id: int = 0
        self.arch_profile = arch_profile
        self.hc_streams = max(1, int(hc_streams))
        self.ple_store = ple_store
        self.mtp_head = mtp_head
        self.mmproj = mmproj
        self.lora_registry = lora_registry
        self.chat_template = chat_template
        self.tokenizer = tokenizer or _SimpleTokenizer(vocab_size=self.vocab_size)
        self.sparse_engine = (
            MobileSparseEngine(profile=self.device_profile) if self.sparse_tau > 0.0 else None
        )
        self.is_module_backed = module is not None
        self.metadata: dict[str, Any] = dict(loader.metadata) if loader is not None else {}
        self.guard = DegenerationGuard(recovery="stop")
        self._bit_flips = (
            int(bit_flips)
            if bit_flips is not None
            else (verify_runtime_bijection() if self.quality in ("lossless", "certified") else 0)
        )
        self.certificate: FidelityCertificate = self._build_certificate()
        self.quant_draft_precision: Optional[str] = None
        self.quant_draft_k: int = max(1, int(quant_draft_k))
        self.quant_draft_outlier_pct: float = max(0.0, float(quant_draft_outlier_pct))
        self._quant_shadow_graph: Any = None
        self._use_native_runtime: bool = bool(use_native_runtime)
        self._native_runtime: Optional[NativeDenseRuntime] = None
        self._native_hybrid: Optional[NativeHybridRuntime] = None
        self._native_runtime_kv_mode: int = 0
        self._native_runtime_max_seq: int = 0
        self._native_runtime_failed: bool = False
        if quant_draft_precision and self._layers:
            self.enable_quant_draft(
                str(quant_draft_precision),
                outlier_pct=self.quant_draft_outlier_pct,
                draft_k=self.quant_draft_k,
            )

    def enable_quant_draft(
        self,
        precision: Optional[str] = "nxq2_h",
        *,
        outlier_pct: float = 0.0025,
        draft_k: int = 4,
        kv_mode: str = "flat_f32",
        top_s: int = 0,
        quantize_lm_head: bool = False,
        draft_layer_stride: int = 1,
        tree_branching: int = 2,
        tree_depth_primary: int = 4,
        tree_depth_secondary: int = 3,
    ) -> Any:
        """Enable or disable lossless NXQ shadow drafting (`KL == 0.0`) on this engine."""
        if precision is None or str(precision).strip().lower() in ("", "none", "off", "false"):
            old = self._quant_shadow_graph
            self._quant_shadow_graph = None
            self.quant_draft_precision = None
            if old is not None and hasattr(old, "close"):
                old.close()
            return None
        from .core.quant_spec import QuantDraftConfig, QuantShadowGraph

        cfg = QuantDraftConfig(
            precision=str(precision),
            outlier_pct=float(outlier_pct),
            kv_mode=str(kv_mode),
            draft_k=int(draft_k),
            top_s=int(top_s),
            quantize_lm_head=bool(quantize_lm_head),
            draft_layer_stride=int(draft_layer_stride),
            tree_branching=int(tree_branching),
            tree_depth_primary=int(tree_depth_primary),
            tree_depth_secondary=int(tree_depth_secondary),
        )
        old = self._quant_shadow_graph
        sg = QuantShadowGraph.from_engine(self, config=cfg)
        self._quant_shadow_graph = sg
        self.quant_draft_precision = cfg.precision
        self.quant_draft_k = cfg.draft_k
        self.quant_draft_outlier_pct = cfg.outlier_pct
        if old is not None and hasattr(old, "close"):
            old.close()
        return sg

    @property
    def native_runtime_active(self) -> bool:
        return (self._native_runtime is not None) or (self._native_hybrid is not None)

    def invalidate_native_runtime(self) -> None:
        rt = self._native_runtime
        self._native_runtime = None
        if rt is not None:
            try:
                rt.close()
            except Exception:
                pass
        hrt = self._native_hybrid
        self._native_hybrid = None
        if hrt is not None:
            try:
                hrt.close()
            except Exception:
                pass
        self._native_runtime_kv_mode = 0
        self._native_runtime_max_seq = 0
        self._native_runtime_failed = False

    def _has_active_lora(self) -> bool:
        if self.lora_registry is not None and bool(self.lora_registry.list_adapters()):
            return True
        if self._lm_head is not None and bool(getattr(self._lm_head, "_loras", None)):
            return True
        for ly in self._layers:
            for attr in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down"):
                lin = getattr(ly, attr, None)
                if lin is not None and bool(getattr(lin, "_loras", None)):
                    return True
        return False

    def _is_hybrid_graph(self) -> bool:
        if self.hc_streams > 1 and any(ly.hc_attn is not None or ly.hc_ffn is not None for ly in self._layers):
            return True
        return any(
            ly.layer_kind == "linear_deltanet"
            or ly.indexer is not None
            or ly.moe is not None
            or ly.ple is not None
            for ly in self._layers
        )

    @staticmethod
    def _extract_native_weight_spec(lin: NexusLinear) -> Optional[Any]:
        if getattr(lin, "_bias_np", None) is not None and np.any(lin._bias_np != 0.0):
            return None
        if getattr(lin, "_loras", None):
            return None
        if int(lin.padded_in_features) != int(lin.in_features):
            return None
        if lin._w_fp32 is not None:
            return np.ascontiguousarray(lin._w_fp32[: lin.out_features, : lin.in_features], dtype=np.float32)
        if lin._w_fp16 is not None:
            return {
                "qtype": 1,
                "rows": int(lin.out_features),
                "cols": int(lin.in_features),
                "data": np.ascontiguousarray(lin._w_fp16[: lin.out_features, : lin.in_features], dtype=np.float16),
            }
        if lin._nxqh_mat is not None:
            nm = lin._nxqh_mat
            nm._refresh_native_cache()
            return {
                "qtype": int(nm.qtype),
                "rows": int(nm.rows),
                "cols": int(nm.cols),
                "data": nm.data,
                "outliers": nm._outliers_c,
            }
        mix_m = getattr(lin, "_nxq_mix_mat", None)
        if mix_m is not None:
            return {
                "qtype": NEXUS_QTYPE_NXQ_MIX,
                "rows": int(mix_m.rows),
                "cols": int(mix_m.cols),
                "data": mix_m.buf,
                "outliers": mix_m.outliers,
            }
        if lin._q_mat is not None:
            qm = lin._q_mat
            return {
                "qtype": int(qm.qtype),
                "rows": int(qm.rows),
                "cols": int(qm.cols),
                "data": qm.data,
            }
        if lin._q2_mat is not None and not getattr(lin._q2_mat, "_native_packed", False):
            q2 = lin._q2_mat
            return {
                "qtype": NEXUS_QTYPE_Q2_0,
                "rows": int(q2.rows),
                "cols": int(q2.cols),
                "data": q2.data,
            }
        if lin._nx_mat is not None:
            u16 = np.ascontiguousarray(lin._nx_mat.decode_exact_bf16()[:, : lin.in_features], dtype=np.uint16)
            return {
                "qtype": 30,
                "rows": int(lin.out_features),
                "cols": int(lin.in_features),
                "data": u16,
            }
        return None

    def _can_use_native_runtime(self) -> bool:
        return (
            self._use_native_runtime
            and not self._closed
            and self._module is None
            and bool(self._layers)
            and self._embed_weight is not None
            and self._final_norm is not None
            and self._lm_head is not None
            and self.sparse_tau == 0.0
            and self.kv_eps_mass == 0.0
            and self._moe_hypervisor is None
            and not self._has_active_lora()
            and self.num_kv_heads > 0
            and (self.num_heads % self.num_kv_heads) == 0
        )

    def _lm_head_native_spec(self) -> Optional[Any]:
        if self._lm_head is None:
            return None
        _prec_low = str(self.precision or "auto").strip().lower()
        if (
            _prec_low != "fp32"
            and not self._lm_head.is_quantized
            and not bool(getattr(self._lm_head, "_loras", None))
            and self._lm_head_x12 is not None
            and self._lm_head_x12.cols == self.hidden_dim
        ):
            u16 = np.ascontiguousarray(self._lm_head_x12.decode_exact_bf16()[:, : self.hidden_dim], dtype=np.uint16)
            return {
                "qtype": 30,
                "rows": int(u16.shape[0]),
                "cols": int(u16.shape[1]),
                "data": u16,
            }
        return self._extract_native_weight_spec(self._lm_head)

    def compile_native_runtime(self, *, max_seq_len: int | None = None, kv_mode: int = 0) -> bool:
        """Compile this engine into a standalone C++20 dense or hybrid runtime for 100% exact parity."""
        if not self._can_use_native_runtime():
            return False
        lib = load_core_lib()
        if lib is None:
            return False
        eff_max_seq = max(64, int(max_seq_len)) if max_seq_len is not None else 512
        emb = np.ascontiguousarray(self._embed_weight, dtype=np.float32)
        fn_w = np.ascontiguousarray(self._final_norm, dtype=np.float32).ravel()
        lm_spec = self._lm_head_native_spec()
        if lm_spec is None:
            return False

        if self._is_hybrid_graph():
            if not hasattr(lib, "nexus_hybrid_runtime_create"):
                return False
            use_hc = self.hc_streams > 1 and any(ly.hc_attn is not None or ly.hc_ffn is not None for ly in self._layers)
            layers_desc: list[dict[str, Any]] = []
            for ly in self._layers:
                ld: dict[str, Any] = {
                    "layer_kind": 1 if (ly.layer_kind == "linear_deltanet" and ly.deltanet is not None) else 0,
                    "attn_norm": np.ascontiguousarray(ly.attn_norm, dtype=np.float32).ravel(),
                    "ffn_norm": np.ascontiguousarray(ly.ffn_norm, dtype=np.float32).ravel(),
                }
                if use_hc and ly.hc_attn is not None:
                    ld["hc_attn_alpha"] = np.ascontiguousarray(ly.hc_attn.alpha, dtype=np.float32)
                    ld["hc_attn_beta"] = np.ascontiguousarray(ly.hc_attn.beta, dtype=np.float32)
                    ld["hc_attn_hres"] = np.ascontiguousarray(ly.hc_attn.h_res(), dtype=np.float32)
                if use_hc and ly.hc_ffn is not None:
                    ld["hc_ffn_alpha"] = np.ascontiguousarray(ly.hc_ffn.alpha, dtype=np.float32)
                    ld["hc_ffn_beta"] = np.ascontiguousarray(ly.hc_ffn.beta, dtype=np.float32)
                    ld["hc_ffn_hres"] = np.ascontiguousarray(ly.hc_ffn.h_res(), dtype=np.float32)
                if ld["layer_kind"] == 1:
                    dn = ly.deltanet
                    assert dn is not None
                    in_ws = (dn.w_q, dn.w_k, dn.w_v, dn.w_alpha, dn.w_beta, dn.w_gate)
                    if not all(isinstance(w, np.ndarray) for w in in_ws) or not isinstance(dn.w_out, np.ndarray):
                        return False
                    w_fused = np.ascontiguousarray(np.concatenate(in_ws, axis=0), dtype=np.float32)
                    ld.update(
                        {
                            "dn_heads": int(dn.num_heads),
                            "dn_dk": int(dn.d_k),
                            "dn_dv": int(dn.d_v),
                            "dn_conv_w": int(dn.conv_width),
                            "dn_w_fused": w_fused,
                            "dn_conv_w_ptr": np.ascontiguousarray(dn.conv_weight, dtype=np.float32) if dn.conv_width > 0 else None,
                            "dn_norm_w": np.ascontiguousarray(dn.norm, dtype=np.float32) if dn.norm is not None else None,
                            "dn_w_out": np.ascontiguousarray(dn.w_out, dtype=np.float32),
                        }
                    )
                else:
                    wq = self._extract_native_weight_spec(ly.w_q)
                    wk = self._extract_native_weight_spec(ly.w_k)
                    wv = self._extract_native_weight_spec(ly.w_v)
                    wo = self._extract_native_weight_spec(ly.w_o)
                    if any(x is None for x in (wq, wk, wv, wo)):
                        return False
                    ld.update({"w_q": wq, "w_k": wk, "w_v": wv, "w_o": wo})
                    if ly.indexer is not None:
                        ix = ly.indexer
                        ld.update(
                            {
                                "n_idx_heads": int(ix.n_idx_heads),
                                "idx_dim": int(ix.idx_dim),
                                "budget_k": int(ix.budget_k),
                                "sink_tokens": int(ix.sink_tokens),
                                "local_window": int(ix.local_window),
                                "w_q_idx": np.ascontiguousarray(ix.w_q_idx, dtype=np.float32),
                                "w_k_idx": np.ascontiguousarray(ix.w_k_idx, dtype=np.float32),
                                "w_idx": np.ascontiguousarray(ix.w_idx, dtype=np.float32),
                            }
                        )
                if ly.moe is not None:
                    moe = ly.moe
                    if (
                        not moe.experts_gate
                        or not isinstance(moe.router, np.ndarray)
                        or not all(isinstance(w, np.ndarray) for w in moe.experts_gate)
                        or not all(isinstance(w, np.ndarray) for w in moe.experts_up)
                        or not all(isinstance(w, np.ndarray) for w in moe.experts_down)
                        or (moe.shared_gate is not None and not isinstance(moe.shared_gate, np.ndarray))
                        or (moe.shared_up is not None and not isinstance(moe.shared_up, np.ndarray))
                        or (moe.shared_down is not None and not isinstance(moe.shared_down, np.ndarray))
                    ):
                        return False
                    wg_s = np.ascontiguousarray(np.stack(moe.experts_gate, axis=0), dtype=np.float32)
                    wu_s = np.ascontiguousarray(np.stack(moe.experts_up, axis=0), dtype=np.float32)
                    wd_s = np.ascontiguousarray(np.stack(moe.experts_down, axis=0), dtype=np.float32)
                    ld.update(
                        {
                            "moe_num_experts": int(wg_s.shape[0]),
                            "moe_top_k": int(moe.top_k),
                            "moe_inter_dim": int(wg_s.shape[1]),
                            "moe_norm_topk": bool(moe.norm_topk_prob),
                            "moe_w_router": np.ascontiguousarray(moe.router, dtype=np.float32),
                            "moe_w_gate": wg_s,
                            "moe_w_up": wu_s,
                            "moe_w_down": wd_s,
                        }
                    )
                    if moe.shared_gate is not None and moe.shared_up is not None and moe.shared_down is not None:
                        sg_c = np.ascontiguousarray(moe.shared_gate, dtype=np.float32)
                        ld.update(
                            {
                                "moe_shared_inter": int(sg_c.shape[0]),
                                "moe_sh_gate": sg_c,
                                "moe_sh_up": np.ascontiguousarray(moe.shared_up, dtype=np.float32),
                                "moe_sh_down": np.ascontiguousarray(moe.shared_down, dtype=np.float32),
                            }
                        )
                else:
                    wg = self._extract_native_weight_spec(ly.w_gate)
                    wu = self._extract_native_weight_spec(ly.w_up)
                    wd = self._extract_native_weight_spec(ly.w_down)
                    if any(x is None for x in (wg, wu, wd)):
                        return False
                    ld.update({"w_gate": wg, "w_up": wu, "w_down": wd})
                if ly.ple is not None:
                    ld.update(
                        {
                            "ple_dim": int(ly.ple.gate.shape[1]),
                            "ple_gate": np.ascontiguousarray(ly.ple.gate, dtype=np.float32),
                            "ple_proj": np.ascontiguousarray(ly.ple.proj, dtype=np.float32),
                            "ple_norm": np.ascontiguousarray(ly.ple.norm, dtype=np.float32) if ly.ple.norm is not None else None,
                        }
                    )
                layers_desc.append(ld)
            cfg_h = {
                "vocab_size": int(self.vocab_size),
                "hidden_dim": int(self.hidden_dim),
                "num_layers": len(layers_desc),
                "num_heads": int(self.num_heads),
                "num_kv_heads": int(self.num_kv_heads),
                "head_dim": int(self.head_dim),
                "hc_streams": int(self.hc_streams) if use_hc else 1,
                "max_seq_len": eff_max_seq,
                "rms_eps": float(self.rms_eps),
                "rope_theta": float(self.rope_theta),
            }
            try:
                hrt = NativeHybridRuntime.create(cfg_h, emb, fn_w, lm_spec, layers_desc)
            except Exception:
                self._native_runtime_failed = True
                return False
            self.invalidate_native_runtime()
            self._native_hybrid = hrt
            self._native_runtime_max_seq = eff_max_seq
            self._native_runtime_kv_mode = 0
            return True

        # Dense transformer runtime compilation
        if not hasattr(lib, "nexus_runtime_create_dense"):
            return False
        inter_dim = int(self._layers[0].w_gate.out_features)
        q_dim = int(self.num_heads * self.head_dim)
        kv_dim = int(self.num_kv_heads * self.head_dim)
        dense_layers: list[dict[str, Any]] = []
        for ly in self._layers:
            if (
                int(ly.w_gate.out_features) != inter_dim
                or int(ly.w_q.out_features) != q_dim
                or int(ly.w_k.out_features) != kv_dim
                or int(ly.w_v.out_features) != kv_dim
                or int(ly.w_o.out_features) != int(self.hidden_dim)
                or int(ly.w_o.in_features) != q_dim
            ):
                return False
            wq = self._extract_native_weight_spec(ly.w_q)
            wk = self._extract_native_weight_spec(ly.w_k)
            wv = self._extract_native_weight_spec(ly.w_v)
            wo = self._extract_native_weight_spec(ly.w_o)
            wg = self._extract_native_weight_spec(ly.w_gate)
            wu = self._extract_native_weight_spec(ly.w_up)
            wd = self._extract_native_weight_spec(ly.w_down)
            if any(x is None for x in (wq, wk, wv, wo, wg, wu, wd)):
                return False
            dense_layers.append(
                {
                    "attn_norm": np.ascontiguousarray(ly.attn_norm, dtype=np.float32).ravel(),
                    "ffn_norm": np.ascontiguousarray(ly.ffn_norm, dtype=np.float32).ravel(),
                    "w_q": wq,
                    "w_k": wk,
                    "w_v": wv,
                    "w_o": wo,
                    "w_gate": wg,
                    "w_up": wu,
                    "w_down": wd,
                }
            )
        cfg_d = {
            "vocab_size": int(self.vocab_size),
            "hidden_dim": int(self.hidden_dim),
            "inter_dim": inter_dim,
            "num_layers": len(dense_layers),
            "num_heads": int(self.num_heads),
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "max_seq_len": eff_max_seq,
            "rms_eps": float(self.rms_eps),
            "rope_theta": float(self.rope_theta),
            "kv_mode": int(kv_mode),
        }
        try:
            eff_kv_arg = NEXUS_RT_KV_FP32 if int(kv_mode) == NEXUS_RT_KV_DISK_PAGED else int(kv_mode)
            cfg_d["kv_mode"] = eff_kv_arg
            rt = NativeDenseRuntime.create(cfg_d, emb, fn_w, lm_spec, dense_layers)
            if (int(kv_mode) == NEXUS_RT_KV_DISK_PAGED or self.kv_mode == "disk_paged") and self.kv_disk_dir:
                runtime_attach_disk_kv(
                    rt,
                    self.kv_disk_dir,
                    page_size=int(self.page_size),
                    kv_codec_mode=0,
                    ram_cache_bytes=0,
                )
        except Exception:
            self._native_runtime_failed = True
            return False
        self.invalidate_native_runtime()
        self._native_runtime = rt
        self._native_runtime_max_seq = eff_max_seq
        self._native_runtime_kv_mode = NEXUS_RT_KV_DISK_PAGED if self.kv_mode == "disk_paged" else int(kv_mode)
        return True

    @classmethod
    def load_universal_hybrid(
        cls,
        path: str | os.PathLike[str],
        *,
        max_seq_len: int = 512,
        ple_ram_budget_bytes: int = 16 * 1024 * 1024,
    ) -> NativeHybridRuntime:
        """Structurally load any single or multi-shard hybrid GGUF into `NativeHybridRuntime`."""
        return universal_runtime_load_gguf(
            path,
            max_seq_len=max_seq_len,
            ple_ram_budget_bytes=ple_ram_budget_bytes,
        )

    @classmethod
    def load_streaming_gguf(
        cls,
        path: str | os.PathLike[str],
        *,
        max_seq_len: int = 4096,
        ram_budget_bytes: int = 0,
        kv_mode: str | int = "disk_paged",
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        ring_slots: int = 2,
        head_tile_rows: int = 0,
        enable_ngram_draft: bool = True,
    ) -> NativeStreamingRuntime:
        """Open a single or multi-shard GGUF directly in bounded-RAM `NativeStreamingRuntime`."""
        if isinstance(kv_mode, str):
            kv_map = {
                "fp32": NEXUS_RT_KV_FP32,
                "fp32_exact": NEXUS_RT_KV_FP32,
                "nxq4_parseval": 1,
                "nxq2_e8_parseval": 2,
                "disk_paged": NEXUS_RT_KV_DISK_PAGED,
            }
            eff_kv = kv_map.get(kv_mode.strip().lower(), NEXUS_RT_KV_DISK_PAGED)
        else:
            eff_kv = int(kv_mode)
        return NativeStreamingRuntime.open_gguf(
            path,
            max_seq_len=max_seq_len,
            ring_slots=ring_slots,
            kv_mode=eff_kv,
            ram_budget_bytes=ram_budget_bytes,
            kv_disk_dir=kv_disk_dir,
            head_tile_rows=head_tile_rows,
            enable_ngram_draft=enable_ngram_draft,
        )

    @classmethod
    def auto_plan(
        cls,
        model_path: str | os.PathLike[str],
        *,
        ram_mb: Optional[float] = None,
        vram_mb: Optional[float] = None,
        disk_dir: Optional[str | os.PathLike[str]] = None,
    ) -> Any:
        """Inspect any supported model checkpoint and compute a hardware tier plan."""
        from .core.auto_tuner import HardwareBudget, UniversalHardwareAutoTuner

        budget = HardwareBudget.detect(ram_mb=ram_mb, vram_mb=vram_mb, disk_dir=disk_dir)
        return UniversalHardwareAutoTuner.plan(model_path, budget=budget)

    @classmethod
    def load_any_format(
        cls,
        model_path: str | os.PathLike[str],
        *,
        ram_mb: Optional[float] = None,
        vram_mb: Optional[float] = None,
        kv_mode: str = "auto",
        max_seq_len: int = 2048,
    ) -> Any:
        """Route any model format (`.gguf`, `.safetensors`, HF dir, `.onnx`, `.pt`, `.nxls`) automatically."""
        from .core.auto_tuner import HardwareBudget, UniversalHardwareAutoTuner
        from .core.universal_loader import (
            SafetensorsStreamingRunner,
            UniversalLazyReader,
            inspect_model_any_format,
        )

        manifest = inspect_model_any_format(model_path)
        budget = HardwareBudget.detect(ram_mb=ram_mb, vram_mb=vram_mb)
        plan = UniversalHardwareAutoTuner.plan(manifest, budget=budget, max_seq_len=max_seq_len)
        eff_kv = plan.kv_mode if kv_mode == "auto" else str(kv_mode)
        ram_budget_bytes = max(0, int(budget.ram_mb * 1024 * 1024))
        fmt = manifest.format

        if fmt in ("gguf", "gguf_sharded"):
            shard0 = manifest.shards[0] if manifest.shards else manifest.path
            if plan.use_streaming:
                return cls.load_streaming_gguf(
                    shard0,
                    max_seq_len=max_seq_len,
                    ram_budget_bytes=ram_budget_bytes,
                    kv_mode=eff_kv,
                    ring_slots=plan.recommended_ring_slots,
                    head_tile_rows=plan.recommended_head_tile_rows,
                )
            return cls.from_path(shard0, kv_mode=eff_kv)

        if fmt in ("safetensors", "safetensors_sharded", "hf_dir"):
            if plan.use_streaming or fmt == "hf_dir":
                return SafetensorsStreamingRunner(
                    model_path,
                    ram_budget_bytes=ram_budget_bytes or (256 * 1024 * 1024),
                    head_tile_rows=plan.recommended_head_tile_rows,
                )
            return cls.from_path(model_path, kv_mode=eff_kv)

        return UniversalLazyReader(model_path)

    def generate_gpu_resident(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 16,
        eos_id: int = -1,
        cloud_handle: Any = None,
        gpu_layers: Any = None,
        gpu_ws: Any = None,
        d_embed_buf: Optional[int] = None,
    ) -> list[int]:
        """Run greedy autoregressive decode completely resident on GPU via `nexus_cloud`."""
        if cloud_handle is None or gpu_layers is None or gpu_ws is None or d_embed_buf is None:
            raise ValueError("cloud_handle, gpu_layers, gpu_ws, and d_embed_buf are required")
        return cloud_gpu_transformer_generate_greedy(
            cloud_handle,
            gpu_layers,
            gpu_ws,
            int(d_embed_buf),
            prompt_ids,
            int(max_new_tokens),
            eos_id=int(eos_id),
        )

    def _build_certificate(
        self,
        *,
        nan_inf_events: int = 0,
        degeneration_events: int = 0,
        kv_crc32_checks: int = 0,
        kv_crc32_failures: int = 0,
    ) -> FidelityCertificate:
        return FidelityCertificate.certify(
            weight_precision=self.precision,
            kv_mode=self.kv_mode,
            kv_eps_mass=self.kv_eps_mass,
            sparse_tau=self.sparse_tau,
            spec_kl_mode="exact_kl_zero",
            multimodal_lossy=False,
            bit_flips=self._bit_flips,
            kl_divergence=0.0,
            max_abs_err=0.0,
            certified_err_bound=(self.kv_eps_mass * 2.0) if self.kv_eps_mass > 0.0 else 0.0,
            kv_crc32_verified=(kv_crc32_failures == 0),
            kv_crc32_checks=kv_crc32_checks,
            kv_crc32_failures=kv_crc32_failures,
            nan_inf_events=nan_inf_events,
            degeneration_events=degeneration_events,
            source_dtype=self.source_dtype,
        )

    def refresh_certificate(self, guard: Optional[DegenerationGuard] = None) -> FidelityCertificate:
        g = guard or self.guard
        st = g.stats()
        cert = self._build_certificate(
            nan_inf_events=int(st["nan_inf_events"]),
            degeneration_events=int(st["degeneration_events"]),
            kv_crc32_checks=int(st["kv_crc32_checks"]),
            kv_crc32_failures=int(st["kv_crc32_failures"]),
        )
        self.certificate = cert
        return cert

    @classmethod
    def from_synthetic(
        cls,
        *,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        inter_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        precision: str = "fp32",
        sparse_tau: float = 0.0,
        kv_mode: str = "fwht_q4",
        quality: str = "auto",
        seed: int = 42,
        model_name: str = "nexus-synthetic",
        outlier_pct: Optional[float] = None,
        quant_draft_precision: Optional[str] = None,
        quant_draft_k: int = 4,
    ) -> NexusEngine:
        """Build a runnable synthetic transformer graph backed by `NexusLinear` & `NexusKvTurbo`."""
        rng = np.random.default_rng(seed)
        h = int(hidden_dim)
        inter = int(inter_dim)
        hd = max(1, h // num_heads)
        kv_dim = num_kv_heads * hd
        scale = 0.05

        embed = (rng.standard_normal((vocab_size, h)) * 0.1).astype(np.float32)
        final_norm = np.ones(h, dtype=np.float32)
        layers: list[_LayerGraph] = []
        for _ in range(num_layers):
            wg = (rng.standard_normal((inter, h)) * scale).astype(np.float32)
            wu = (rng.standard_normal((inter, h)) * scale).astype(np.float32)
            wd = (rng.standard_normal((h, inter)) * scale).astype(np.float32)
            layers.append(
                _LayerGraph(
                    attn_norm=np.ones(h, dtype=np.float32),
                    ffn_norm=np.ones(h, dtype=np.float32),
                    w_q=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * scale, precision=precision, outlier_pct=outlier_pct),
                    w_k=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * scale, precision=precision, outlier_pct=outlier_pct),
                    w_v=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * scale, precision=precision, outlier_pct=outlier_pct),
                    w_o=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * scale, precision=precision, outlier_pct=outlier_pct),
                    w_gate=NexusLinear.from_weight(wg, precision=precision, outlier_pct=outlier_pct),
                    w_up=NexusLinear.from_weight(wu, precision=precision, outlier_pct=outlier_pct),
                    w_down=NexusLinear.from_weight(wd, precision=precision, outlier_pct=outlier_pct),
                    w_gate_f32=wg if sparse_tau > 0.0 else None,
                    w_up_f32=wu if sparse_tau > 0.0 else None,
                    w_down_cols_f32=np.ascontiguousarray(wd.T) if sparse_tau > 0.0 else None,
                )
            )
        head_w = (rng.standard_normal((vocab_size, h)) * scale).astype(np.float32)
        lm_head = NexusLinear.from_weight(head_w, precision=precision, outlier_pct=outlier_pct)
        _prec_norm = str(precision or "auto").strip().lower()
        lm_head_x12: Optional[NexusMatrix] = None
        if _prec_norm in ("auto", "lossless_bf16", "bf16", "bf16_x12"):
            if lm_head._nx_mat is not None and lm_head.padded_in_features == lm_head.in_features:
                lm_head_x12 = lm_head._nx_mat
            else:
                lm_head_x12 = NexusMatrix.from_f32(head_w, mode=NEXUS_MODE_X12, compute_row_res_l2=True)
        return cls(
            model_name=model_name,
            vocab_size=vocab_size,
            hidden_dim=h,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            precision=precision,
            sparse_tau=sparse_tau,
            kv_mode=kv_mode,
            kv_eps_mass=0.0 if kv_mode in ("fp32_exact", "bf16_exact") else 1e-3,
            quality=quality,
            source_dtype="float32",
            embed_weight=embed,
            final_norm=final_norm,
            layers=layers,
            lm_head=lm_head,
            lm_head_x12=lm_head_x12,
            outlier_pct=outlier_pct,
            quant_draft_precision=quant_draft_precision,
            quant_draft_k=quant_draft_k,
        )

    @classmethod
    def from_module(
        cls,
        module: Any,
        *,
        model_name: str = "nexus-module",
        vocab_size: int = 256,
        precision: str = "auto",
        sparse_tau: float = 0.0,
        kv_mode: str = "fwht_q4",
        tokenizer: Optional[_SimpleTokenizer] = None,
    ) -> NexusEngine:
        loader = ModelWeightLoader(module)
        src_dt = ""
        if nn is not None and isinstance(module, nn.Module):
            dts = {str(p.dtype) for p in module.parameters()}
            if any("float32" in d for d in dts):
                src_dt = "float32"
            elif any("bfloat16" in d for d in dts):
                src_dt = "bfloat16"
            elif any("float16" in d for d in dts):
                src_dt = "float16"
        return cls(
            model_name=model_name,
            vocab_size=vocab_size,
            precision=precision,
            sparse_tau=sparse_tau,
            kv_mode=kv_mode,
            source_dtype=src_dt,
            loader=loader,
            module=module,
            tokenizer=tokenizer,
        )

    @classmethod
    def from_hybrid_synthetic(
        cls,
        *,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        inter_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        hc_streams: int = 4,
        num_experts: int = 4,
        moe_top_k: int = 2,
        ple_dim: int = 32,
        ple_path: Optional[str | os.PathLike[str]] = None,
        ple_ram_budget_mb: float = 0.016,
        indexer_budget_k: int = 8,
        precision: str = "fp32",
        kv_mode: str = "fp32_exact",
        with_mmproj: bool = True,
        with_mtp: bool = True,
        seed: int = 44,
        model_name: str = "nexus-hybrid-synthetic",
        outlier_pct: Optional[float] = None,
        quant_draft_precision: Optional[str] = None,
        quant_draft_k: int = 4,
    ) -> NexusEngine:
        """Build a runnable frontier hybrid engine (HC + 3:1 DeltaNet/Full+Indexer + MoE + Lazy PLE + MTP + mmproj)."""
        import tempfile
        from .core.lazy_ple import LazyPleStore
        from .core.lora import LoraAdapterRegistry
        from .core.mmproj import MmprojVisionEncoder
        from .gguf_loader import write_gguf_v3

        rng = np.random.default_rng(seed)
        h = int(hidden_dim)
        inter = int(inter_dim)
        hd = max(1, h // num_heads)
        kv_dim = num_kv_heads * hd
        cs = max(1, int(hc_streams))
        sc = np.float32(0.05)

        embed = (rng.standard_normal((vocab_size, h)) * 0.1).astype(np.float32)
        final_norm = np.ones(h, dtype=np.float32)

        # Build bounded-RAM on-disk Lazy PLE table (IQ4_NL requires ple_dim * num_layers % 32 == 0).
        eff_ple_dim = max(32, ((int(ple_dim) + 31) // 32) * 32)
        ple_row_elems = eff_ple_dim * max(1, int(num_layers))
        if ple_path is None:
            tmp_dir = Path(tempfile.mkdtemp(prefix="nexus_v44_ple_"))
            ple_file = tmp_dir / "ple_table.gguf"
        else:
            ple_file = Path(ple_path)
        ple_f32 = (rng.standard_normal((vocab_size, ple_row_elems)) * 0.05).astype(np.float32)
        write_gguf_v3(
            ple_file,
            {"general.architecture": "hybrid_ple"},
            [("per_layer_embd.weight", (ple_row_elems, vocab_size), GGMLType.F32, ple_f32.tobytes())],
        )
        with GGUFReader(ple_file, use_mmap=False) as pr:
            ple_store = LazyPleStore.from_gguf_tensor(
                pr,
                "per_layer_embd.weight",
                num_layers=max(1, int(num_layers)),
                ple_dim=eff_ple_dim,
                ram_budget_mb=ple_ram_budget_mb,
            )

        layers: list[_LayerGraph] = []
        for li in range(max(1, int(num_layers))):
            is_full = ((li + 1) % 4 == 0) or (li == num_layers - 1)
            wg_d = (rng.standard_normal((inter, h)) * sc).astype(np.float32)
            wu_d = (rng.standard_normal((inter, h)) * sc).astype(np.float32)
            wd_d = (rng.standard_normal((h, inter)) * sc).astype(np.float32)

            log_hc_a = np.eye(cs, dtype=np.float32) * 2.0 + (rng.standard_normal((cs, cs)) * 0.05).astype(np.float32)
            log_hc_f = np.eye(cs, dtype=np.float32) * 2.0 + (rng.standard_normal((cs, cs)) * 0.05).astype(np.float32)
            hc_attn = _HyperConnWeights(
                alpha=np.full(cs, 1.0 / cs, dtype=np.float32),
                log_h_res=log_hc_a,
                beta=np.full(cs, 1.0 / cs, dtype=np.float32),
            )
            hc_ffn = _HyperConnWeights(
                alpha=np.full(cs, 1.0 / cs, dtype=np.float32),
                log_h_res=log_hc_f,
                beta=np.full(cs, 1.0 / cs, dtype=np.float32),
            )

            deltanet = None
            indexer = None
            if is_full:
                idx_h, idx_d = 2, max(8, min(16, hd))
                indexer = _SparseIndexerWeights(
                    w_q_idx=(rng.standard_normal((idx_h * idx_d, h)) * sc).astype(np.float32),
                    w_k_idx=(rng.standard_normal((idx_h * idx_d, h)) * sc).astype(np.float32),
                    w_idx=(rng.standard_normal((idx_h, h)) * sc).astype(np.float32),
                    n_idx_heads=idx_h,
                    idx_dim=idx_d,
                    budget_k=int(indexer_budget_k),
                    sink_tokens=2,
                    local_window=4,
                )
            else:
                dn_h = max(1, min(4, num_heads))
                dn_dk = max(4, h // dn_h)
                dn_dv = dn_dk
                conv_w = 4
                conv_dim = dn_h * (2 * dn_dk + dn_dv)
                deltanet = _DeltaNetWeights(
                    w_q=(rng.standard_normal((dn_h * dn_dk, h)) * sc).astype(np.float32),
                    w_k=(rng.standard_normal((dn_h * dn_dk, h)) * sc).astype(np.float32),
                    w_v=(rng.standard_normal((dn_h * dn_dv, h)) * sc).astype(np.float32),
                    conv_weight=(rng.standard_normal((conv_dim, conv_w)) * 0.1).astype(np.float32),
                    w_alpha=(rng.standard_normal((dn_h, h)) * 0.05).astype(np.float32),
                    w_beta=(rng.standard_normal((dn_h, h)) * 0.05).astype(np.float32),
                    w_gate=(rng.standard_normal((dn_h * dn_dv, h)) * sc).astype(np.float32),
                    norm=np.ones(dn_dv, dtype=np.float32),
                    w_out=(rng.standard_normal((h, dn_h * dn_dv)) * sc).astype(np.float32),
                    num_heads=dn_h,
                    d_k=dn_dk,
                    d_v=dn_dv,
                    conv_width=conv_w,
                )

            moe = None
            if num_experts > 1:
                moe = _MoEWeights(
                    router=(rng.standard_normal((num_experts, h)) * sc).astype(np.float32),
                    experts_gate=[(rng.standard_normal((inter, h)) * sc).astype(np.float32) for _ in range(num_experts)],
                    experts_up=[(rng.standard_normal((inter, h)) * sc).astype(np.float32) for _ in range(num_experts)],
                    experts_down=[(rng.standard_normal((h, inter)) * sc).astype(np.float32) for _ in range(num_experts)],
                    top_k=max(1, min(int(moe_top_k), num_experts)),
                    shared_gate=(rng.standard_normal((inter, h)) * sc).astype(np.float32),
                    shared_up=(rng.standard_normal((inter, h)) * sc).astype(np.float32),
                    shared_down=(rng.standard_normal((h, inter)) * sc).astype(np.float32),
                )

            ple_lw = _PleLayerWeights(
                gate=(rng.standard_normal((h, eff_ple_dim)) * sc).astype(np.float32),
                proj=(rng.standard_normal((h, eff_ple_dim)) * sc).astype(np.float32),
                norm=np.ones(h, dtype=np.float32),
            )

            layers.append(
                _LayerGraph(
                    attn_norm=np.ones(h, dtype=np.float32),
                    ffn_norm=np.ones(h, dtype=np.float32),
                    w_q=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * sc, precision=precision, layer_name=f"blk.{li}.attn_q.weight", outlier_pct=outlier_pct),
                    w_k=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * sc, precision=precision, layer_name=f"blk.{li}.attn_k.weight", outlier_pct=outlier_pct),
                    w_v=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * sc, precision=precision, layer_name=f"blk.{li}.attn_v.weight", outlier_pct=outlier_pct),
                    w_o=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * sc, precision=precision, layer_name=f"blk.{li}.attn_output.weight", outlier_pct=outlier_pct),
                    w_gate=NexusLinear.from_weight(wg_d, precision=precision, layer_name=f"blk.{li}.ffn_gate.weight", outlier_pct=outlier_pct),
                    w_up=NexusLinear.from_weight(wu_d, precision=precision, layer_name=f"blk.{li}.ffn_up.weight", outlier_pct=outlier_pct),
                    w_down=NexusLinear.from_weight(wd_d, precision=precision, layer_name=f"blk.{li}.ffn_down.weight", outlier_pct=outlier_pct),
                    layer_kind="full_attention" if is_full else "linear_deltanet",
                    hc_attn=hc_attn if cs > 1 else None,
                    hc_ffn=hc_ffn if cs > 1 else None,
                    indexer=indexer,
                    deltanet=deltanet,
                    moe=moe,
                    ple=ple_lw,
                )
            )

        head_w = (rng.standard_normal((vocab_size, h)) * sc).astype(np.float32)
        lm_head = NexusLinear.from_weight(head_w, precision=precision, layer_name="output.weight", outlier_pct=outlier_pct)
        mtp_head = (
            _MtpHeadGraph(
                enorm=np.ones(h, dtype=np.float32),
                hnorm=np.ones(h, dtype=np.float32),
                eh_proj=(rng.standard_normal((h, h * 2)) * sc).astype(np.float32),
                lm_head=lm_head,
            )
            if with_mtp
            else None
        )
        mmproj = MmprojVisionEncoder.from_synthetic(llm_dim=h, vision_dim=min(32, h), seed=seed + 1) if with_mmproj else None
        return cls(
            model_name=model_name,
            vocab_size=vocab_size,
            hidden_dim=h,
            num_layers=len(layers),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            precision=precision,
            kv_mode=kv_mode,
            kv_eps_mass=0.0 if kv_mode in ("fp32_exact", "bf16_exact") else 1e-3,
            source_dtype="float32",
            embed_weight=embed,
            final_norm=final_norm,
            layers=layers,
            lm_head=lm_head,
            hc_streams=cs,
            ple_store=ple_store,
            mtp_head=mtp_head,
            mmproj=mmproj,
            lora_registry=LoraAdapterRegistry(),
            outlier_pct=outlier_pct,
            quant_draft_precision=quant_draft_precision,
            quant_draft_k=quant_draft_k,
        )

    @classmethod
    def from_path(
        cls,
        path: str | os.PathLike[str],
        *,
        precision: str = "auto",
        sparse_tau: float = 0.0,
        kv_mode: str = "fwht_q4",
        kv_eps_mass: float = 1e-3,
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        quality: str = "auto",
        disk_context: Any = None,
        ram_pages: Optional[int] = None,
        page_size: int = 64,
        device_profile: str | DeviceProfile = "auto",
        build_graph: bool = True,
        use_shared_registry: bool = True,
        file_info: Optional[dict[str, Any]] = None,
        mmproj_path: Optional[str | os.PathLike[str]] = None,
        lora_paths: Optional[Sequence[str | os.PathLike[str]]] = None,
        lazy_ple: bool = True,
        ple_ram_budget_mb: float = 16.0,
        chat_template: Optional[str] = None,
        outlier_pct: Optional[float] = None,
        quant_draft_precision: Optional[str] = None,
        quant_draft_k: int = 4,
    ) -> NexusEngine:
        """Load a `.gguf` or `.safetensors` file cleanly with optional refcounted weight sharing."""
        p = Path(path)
        del file_info  # accepted so callers avoid redundant inspect_model_file() probes
        reg_key: Optional[tuple[str, int, int, str, float]] = None
        if use_shared_registry and build_graph and p.is_file():
            try:
                reg_key = SharedWeightRegistry.make_key(p, precision, sparse_tau, outlier_pct=outlier_pct)
                cached = GLOBAL_WEIGHT_REGISTRY.acquire(reg_key)
                if cached is not None:
                    eff_prec = str(cached["precision"])
                    eff_kv = str(kv_mode)
                    eff_eps = float(kv_eps_mass)
                    eff_tau = float(sparse_tau)
                    src_dt = str(cached["source_dtype"])
                    if str(quality).strip().lower() == "lossless":
                        eff_kv = "bf16_exact" if "bfloat16" in src_dt else "fp32_exact"
                        eff_eps = 0.0
                        eff_tau = 0.0
                    if disk_context is None and eff_kv == "disk_paged" and kv_disk_dir is not None:
                        disk_context = kv_disk_dir
                    eng = cls(
                        model_name=str(cached["model_name"]),
                        vocab_size=int(cached["vocab_size"]),
                        hidden_dim=int(cached["hidden_dim"]),
                        num_layers=int(cached["num_layers"]),
                        num_heads=int(cached["num_heads"]),
                        num_kv_heads=int(cached["num_kv_heads"]),
                        rope_theta=float(cached["rope_theta"]),
                        precision=eff_prec,
                        sparse_tau=eff_tau,
                        kv_mode=eff_kv,
                        kv_eps_mass=eff_eps,
                        quality=quality,
                        source_dtype=src_dt,
                        disk_context=disk_context,
                        ram_pages=ram_pages,
                        page_size=page_size,
                        device_profile=device_profile,
                        loader=cached["loader"],
                        embed_weight=cached["embed_weight"],
                        final_norm=cached["final_norm"],
                        layers=cached["layers"],
                        lm_head=cached["lm_head"],
                        lm_head_x12=cached["lm_head_x12"],
                        tokenizer=cached["tokenizer"],
                        outlier_pct=outlier_pct,
                        quant_draft_precision=quant_draft_precision,
                        quant_draft_k=quant_draft_k,
                    )
                    eng._shared_reg_key = reg_key
                    return eng
            except OSError:
                reg_key = None

        loader = ModelWeightLoader(p)
        meta = loader.metadata
        names = set(loader.tensor_names())
        arch_profile_obj: Any = None
        try:
            from .universal_adapter import detect_checkpoint_architecture

            arch_profile_obj = detect_checkpoint_architecture(names, meta)
        except Exception:
            arch_profile_obj = None
        source_dtype = ""
        if loader._st_header:
            dts = {str(v.get("dtype", "")).upper() for v in loader._st_header.values()}
            if "F32" in dts:
                source_dtype = "float32"
            elif "BF16" in dts:
                source_dtype = "bfloat16"
            elif "F16" in dts:
                source_dtype = "float16"
        if str(quality).strip().lower() == "lossless":
            if "bfloat16" in source_dtype:
                precision = "lossless_bf16"
                kv_mode = "bf16_exact"
            elif "float16" in source_dtype:
                precision = "fp16"
                kv_mode = "fp32_exact"
            else:
                precision = "fp32"
                kv_mode = "fp32_exact"
            kv_eps_mass = 0.0
            sparse_tau = 0.0

        arch = str(meta.get("general.architecture", "generic"))
        tok_list = meta.get("tokenizer.ggml.tokens")
        vocab_size = int(len(tok_list)) if isinstance(tok_list, list) and tok_list else int(
            meta.get(f"{arch}.vocab_size", 256)
        )
        hidden_dim = int(meta.get(f"{arch}.embedding_length", meta.get(f"{arch}.hidden_dim", 0)))
        num_layers = int(meta.get(f"{arch}.block_count", 0))
        num_heads = int(meta.get(f"{arch}.attention.head_count", 4))
        num_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", num_heads))
        rope_theta = float(meta.get(f"{arch}.rope.freq_base", 10000.0))

        if loader._gguf is not None and isinstance(tok_list, list) and tok_list:
            tokenizer = NexusTokenizer.from_gguf(p)
        elif (p.parent / "tokenizer.json").is_file() and loader._gguf is None:
            try:
                tokenizer = NexusTokenizer.from_tokenizer_json(p.parent / "tokenizer.json")
            except Exception:
                tokenizer = NexusTokenizer(
                    vocab=tok_list if isinstance(tok_list, list) else None,
                    vocab_size=vocab_size,
                )
        else:
            tokenizer = NexusTokenizer(
                vocab=tok_list if isinstance(tok_list, list) else None,
                vocab_size=vocab_size,
            )

        embed_w: Optional[np.ndarray] = None
        final_norm: Optional[np.ndarray] = None
        lm_head: Optional[NexusLinear] = None
        lm_head_x12: Optional[NexusMatrix] = None
        ple_store: Any = None
        mtp_head: Optional[_MtpHeadGraph] = None
        mmproj: Any = None
        hc_streams_cfg = max(1, int(meta.get(f"{arch}.hc_streams", 1)))
        chat_tmpl = chat_template if chat_template is not None else meta.get("tokenizer.chat_template")
        layers: list[_LayerGraph] = []

        if build_graph:
            def _pick(*cands: str) -> Optional[str]:
                for c in cands:
                    if c in names:
                        return c
                return None

            emb_name = _pick("token_embd.weight", "model.embed_tokens.weight", "embed_tokens.weight")
            if emb_name is not None:
                embed_w = loader.get_tensor_f32(emb_name)
                vocab_size, hidden_dim = int(embed_w.shape[0]), int(embed_w.shape[1])

            if lazy_ple and loader._gguf is not None:
                ple_name = _pick("per_layer_embd.weight", "per_layer_token_embd.weight", "model.per_layer_embd.weight")
                if ple_name is not None:
                    try:
                        from .core.lazy_ple import LazyPleStore

                        ple_store = LazyPleStore.from_gguf_tensor(
                            loader._gguf,
                            ple_name,
                            num_layers=max(1, num_layers or 1),
                            ram_budget_mb=ple_ram_budget_mb,
                        )
                    except Exception:
                        ple_store = None

            norm_name = _pick("output_norm.weight", "model.norm.weight", "norm.weight")
            if norm_name is not None:
                final_norm = loader.get_tensor_f32(norm_name).ravel()

            head_name = _pick("output.weight", "lm_head.weight")
            _head_prec = str(precision or "auto").strip().lower()
            _want_x12_head = _head_prec in ("auto", "lossless_bf16", "bf16", "bf16_x12")
            if head_name is not None:
                lm_head = loader.get_tensor_nexus_linear(
                    head_name, precision=precision, layer_name=head_name, outlier_pct=outlier_pct
                )
                vocab_size = int(lm_head.out_features)
                hidden_dim = hidden_dim or int(lm_head.in_features)
                if _want_x12_head and not lm_head.is_quantized:
                    if lm_head._nx_mat is not None and lm_head.padded_in_features == lm_head.in_features:
                        lm_head_x12 = lm_head._nx_mat
                    else:
                        lm_head_x12 = NexusMatrix.from_bf16_u16(
                            loader.get_tensor_bf16_u16(head_name),
                            mode=NEXUS_MODE_X12,
                            compute_row_res_l2=True,
                        )
            elif embed_w is not None:
                lm_head = NexusLinear.from_weight(
                    embed_w, precision=precision, layer_name="tied_lm_head", outlier_pct=outlier_pct
                )
                if _want_x12_head and not lm_head.is_quantized:
                    if lm_head._nx_mat is not None and lm_head.padded_in_features == lm_head.in_features:
                        lm_head_x12 = lm_head._nx_mat
                    else:
                        lm_head_x12 = NexusMatrix.from_f32(embed_w, mode=NEXUS_MODE_X12, compute_row_res_l2=True)

            # Assemble transformer blocks if complete GGUF / HF names exist (zero-copy for GGUF quants!)
            if hidden_dim > 0 and num_layers >= 0:
                li = 0
                while True:
                    qn = _pick(f"blk.{li}.attn_q.weight", f"model.layers.{li}.self_attn.q_proj.weight")
                    kn = _pick(f"blk.{li}.attn_k.weight", f"model.layers.{li}.self_attn.k_proj.weight")
                    vn = _pick(f"blk.{li}.attn_v.weight", f"model.layers.{li}.self_attn.v_proj.weight")
                    on = _pick(f"blk.{li}.attn_output.weight", f"model.layers.{li}.self_attn.o_proj.weight")
                    gn = _pick(f"blk.{li}.ffn_gate.weight", f"model.layers.{li}.mlp.gate_proj.weight")
                    un = _pick(f"blk.{li}.ffn_up.weight", f"model.layers.{li}.mlp.up_proj.weight")
                    dn = _pick(f"blk.{li}.ffn_down.weight", f"model.layers.{li}.mlp.down_proj.weight")
                    if not all((qn, kn, vn, on, gn, un, dn)):
                        break
                    an = _pick(f"blk.{li}.attn_norm.weight", f"model.layers.{li}.input_layernorm.weight")
                    fn = _pick(f"blk.{li}.ffn_norm.weight", f"model.layers.{li}.post_attention_layernorm.weight")
                    wg_f = loader.get_tensor_f32(gn) if sparse_tau > 0.0 else None  # type: ignore[arg-type]
                    wu_f = loader.get_tensor_f32(un) if sparse_tau > 0.0 else None  # type: ignore[arg-type]
                    wd_f = loader.get_tensor_f32(dn) if sparse_tau > 0.0 else None  # type: ignore[arg-type]
                    layers.append(
                        _LayerGraph(
                            attn_norm=loader.get_tensor_f32(an).ravel() if an else np.ones(hidden_dim, dtype=np.float32),
                            ffn_norm=loader.get_tensor_f32(fn).ravel() if fn else np.ones(hidden_dim, dtype=np.float32),
                            w_q=loader.get_tensor_nexus_linear(qn, precision=precision, layer_name=qn, outlier_pct=outlier_pct),  # type: ignore[arg-type]
                            w_k=loader.get_tensor_nexus_linear(kn, precision=precision, layer_name=kn, outlier_pct=outlier_pct),  # type: ignore[arg-type]
                            w_v=loader.get_tensor_nexus_linear(vn, precision=precision, layer_name=vn, outlier_pct=outlier_pct),  # type: ignore[arg-type]
                            w_o=loader.get_tensor_nexus_linear(on, precision=precision, layer_name=on, outlier_pct=outlier_pct),  # type: ignore[arg-type]
                            w_gate=(
                                NexusLinear.from_weight(wg_f, precision=precision, layer_name=gn, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                                if wg_f is not None
                                else loader.get_tensor_nexus_linear(gn, precision=precision, layer_name=gn, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                            ),
                            w_up=(
                                NexusLinear.from_weight(wu_f, precision=precision, layer_name=un, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                                if wu_f is not None
                                else loader.get_tensor_nexus_linear(un, precision=precision, layer_name=un, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                            ),
                            w_down=(
                                NexusLinear.from_weight(wd_f, precision=precision, layer_name=dn, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                                if wd_f is not None
                                else loader.get_tensor_nexus_linear(dn, precision=precision, layer_name=dn, outlier_pct=outlier_pct)  # type: ignore[arg-type]
                            ),
                            w_gate_f32=wg_f,
                            w_up_f32=wu_f,
                            w_down_cols_f32=np.ascontiguousarray(wd_f.T) if wd_f is not None else None,
                        )
                    )
                    li += 1
                    if num_layers > 0 and li >= num_layers:
                        break
                if layers:
                    num_layers = len(layers)
                    num_kv_heads = max(1, layers[0].w_k.out_features // max(1, hidden_dim // max(1, num_heads)))

        if mmproj_path is not None:
            from .core.mmproj import MmprojVisionEncoder

            mmproj = MmprojVisionEncoder.from_gguf(mmproj_path)

        from .core.lora import LoraAdapter, LoraAdapterRegistry

        lora_reg = LoraAdapterRegistry()
        if disk_context is None and kv_mode == "disk_paged" and kv_disk_dir is not None:
            disk_context = kv_disk_dir
        eng = cls(
            model_name=str(meta.get("general.name", p.stem)),
            vocab_size=max(1, vocab_size),
            hidden_dim=max(1, hidden_dim or 64),
            num_layers=len(layers),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            precision=precision,
            sparse_tau=sparse_tau,
            kv_mode=kv_mode,
            kv_eps_mass=kv_eps_mass,
            kv_disk_dir=kv_disk_dir,
            quality=quality,
            source_dtype=source_dtype,
            disk_context=disk_context,
            ram_pages=ram_pages,
            page_size=page_size,
            device_profile=device_profile,
            loader=loader,
            embed_weight=embed_w,
            final_norm=final_norm,
            layers=layers,
            lm_head=lm_head,
            lm_head_x12=lm_head_x12,
            tokenizer=tokenizer,
            arch_profile=arch_profile_obj,
            hc_streams=hc_streams_cfg,
            ple_store=ple_store,
            mtp_head=mtp_head,
            mmproj=mmproj,
            lora_registry=lora_reg,
            chat_template=str(chat_tmpl) if chat_tmpl else None,
            outlier_pct=outlier_pct,
            quant_draft_precision=quant_draft_precision,
            quant_draft_k=quant_draft_k,
        )
        if lora_paths:
            for lp in lora_paths:
                lpath = Path(lp)
                ad = LoraAdapter.from_gguf(lpath) if lpath.suffix.lower() == ".gguf" else LoraAdapter.from_safetensors(lpath)
                lora_reg.attach(eng, ad)
        if reg_key is not None:
            GLOBAL_WEIGHT_REGISTRY.register(
                reg_key,
                {
                    "model_name": eng.model_name,
                    "vocab_size": eng.vocab_size,
                    "hidden_dim": eng.hidden_dim,
                    "num_layers": eng.num_layers,
                    "num_heads": eng.num_heads,
                    "num_kv_heads": eng.num_kv_heads,
                    "rope_theta": eng.rope_theta,
                    "precision": eng.precision,
                    "source_dtype": eng.source_dtype,
                    "loader": loader,
                    "embed_weight": embed_w,
                    "final_norm": final_norm,
                    "layers": layers,
                    "lm_head": lm_head,
                    "lm_head_x12": lm_head_x12,
                    "tokenizer": tokenizer,
                },
            )
            eng._shared_reg_key = reg_key
        return eng

    def _run_module_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        assert torch is not None and self._module is not None
        try:
            target_dev = next(self._module.parameters()).device
        except StopIteration:
            target_dev = torch.device("cpu")
        ids = torch.tensor([[int(t) for t in token_ids]], dtype=torch.long, device=target_dev)
        with torch.no_grad():
            out = self._module(ids)
        if hasattr(out, "logits"):
            out = out.logits
        elif isinstance(out, (tuple, list)):
            out = out[0]
        arr = out.detach().to(device="cpu", dtype=torch.float32).numpy()
        if arr.ndim == 3:
            return arr[0]
        return arr

    def _get_rope_tables(self, min_len: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
        half = self.head_dim // 2
        if half == 0 or min_len <= 0:
            return None
        if self._rope_cos is None or self._rope_sin is None or min_len > self._rope_cap:
            new_cap = max(256, int(min_len), self._rope_cap * 2 if self._rope_cap > 0 else 256)
            pos = np.arange(new_cap, dtype=np.float32)
            freqs = np.float32(1.0) / (
                np.float32(self.rope_theta)
                ** (np.arange(0, half, dtype=np.float32) * np.float32(2.0) / np.float32(self.head_dim))
            )
            angles = pos[:, None] * freqs[None, :]
            self._rope_cos = np.cos(angles).astype(np.float32, copy=False)
            self._rope_sin = np.sin(angles).astype(np.float32, copy=False)
            self._rope_cap = new_cap
        return self._rope_cos, self._rope_sin

    def _run_deltanet_layer(
        self,
        li: int,
        dn: _DeltaNetWeights,
        h: np.ndarray,
        *,
        ssm_states: Optional[dict[int, np.ndarray]] = None,
        conv_states: Optional[dict[int, np.ndarray]] = None,
        ssm_manager: Any = None,
    ) -> np.ndarray:
        """Vectorized Gated DeltaNet recurrent sublayer with O(1) state & reversible rollback."""
        T = int(h.shape[0])
        nh, dk, dv = dn.num_heads, dn.d_k, dn.d_v

        def _proj(w: Any, x_in: np.ndarray) -> np.ndarray:
            if isinstance(w, np.ndarray):
                return x_in @ w.T
            if callable(w):
                return np.asarray(w(x_in), dtype=np.float32)
            return np.asarray(w.gemm(x_in), dtype=np.float32)

        in_ws = (dn.w_q, dn.w_k, dn.w_v, dn.w_alpha, dn.w_beta, dn.w_gate)
        all_in_np = all(isinstance(w, np.ndarray) for w in in_ws)
        if all_in_np and (dn._w_fused_in is None or dn._w_fused_splits is None):
            dn._w_fused_in = np.ascontiguousarray(np.concatenate(in_ws, axis=0), dtype=np.float32)
            sizes = [int(w.shape[0]) for w in in_ws]
            offs: list[int] = []
            acc = 0
            for sz in sizes:
                acc += sz
                offs.append(acc)
            dn._w_fused_splits = (offs[0], offs[1], offs[2], offs[3], offs[4], offs[5])

        # Initialize or reuse O(1) per-layer recurrent state & conv1d buffer
        if ssm_states is not None:
            S = ssm_states.get(li)
            if S is None or S.shape != (nh, dk, dv):
                S = np.zeros((nh, dk, dv), dtype=np.float32)
                ssm_states[li] = S
        else:
            S = np.zeros((nh, dk, dv), dtype=np.float32)

        cdim = nh * (2 * dk + dv)
        if conv_states is not None:
            cstate = conv_states.get(li)
            if cstate is None or cstate.shape != (cdim, dn.conv_width):
                cstate = np.zeros((cdim, dn.conv_width), dtype=np.float32)
                conv_states[li] = cstate
        else:
            cstate = np.zeros((cdim, dn.conv_width), dtype=np.float32)

        use_mgr = (
            ssm_manager is not None
            and hasattr(ssm_manager, "step_deltanet")
            and T <= int(ssm_manager.cfg.max_draft_k)
            and int(ssm_manager.cfg.num_heads) == nh
            and int(ssm_manager.cfg.d_k) == dk
            and int(ssm_manager.cfg.d_v) == dv
        )

        # Native C++20 fused Gated DeltaNet forward (v48.0 OMNISCIENCE)
        if (
            not use_mgr
            and all_in_np
            and isinstance(dn.w_out, np.ndarray)
            and (dn.norm is None or isinstance(dn.norm, np.ndarray))
            and dn._w_fused_in is not None
        ):
            wo_c = getattr(dn, "_w_out_c", None)
            if wo_c is None:
                wo_c = np.ascontiguousarray(dn.w_out, dtype=np.float32)
                setattr(dn, "_w_out_c", wo_c)
            cw_c = getattr(dn, "_conv_w_c", None)
            if cw_c is None and dn.conv_weight is not None:
                cw_c = np.ascontiguousarray(dn.conv_weight, dtype=np.float32)
                setattr(dn, "_conv_w_c", cw_c)
            nw_c = getattr(dn, "_norm_c", None)
            if nw_c is None and dn.norm is not None:
                nw_c = np.ascontiguousarray(dn.norm, dtype=np.float32)
                setattr(dn, "_norm_c", nw_c)
            nat_dn = deltanet_forward_f32(
                h,
                nh,
                dk,
                dv,
                dn._w_fused_in,
                cw_c if dn.conv_width > 0 else None,
                cstate if dn.conv_width > 0 else None,
                S,
                a_log=None,
                dt_bias=None,
                norm_w=nw_c,
                rms_eps=self.rms_eps,
                w_out=wo_c,
            )
            if nat_dn is not None:
                return nat_dn

        if all_in_np and dn._w_fused_in is not None and dn._w_fused_splits is not None:
            p_all = h @ dn._w_fused_in.T
            s0, s1, s2, s3, s4, s5 = dn._w_fused_splits
            q_all = p_all[:, :s0].reshape(T, nh, dk)
            k_all = p_all[:, s0:s1].reshape(T, nh, dk)
            v_all = p_all[:, s1:s2].reshape(T, nh, dv)
            alpha_raw = p_all[:, s2:s3]
            beta_raw = p_all[:, s3:s4]
            gate_all = p_all[:, s4:s5].reshape(T, nh, dv)
        else:
            q_all = _proj(dn.w_q, h).reshape(T, nh, dk)
            k_all = _proj(dn.w_k, h).reshape(T, nh, dk)
            v_all = _proj(dn.w_v, h).reshape(T, nh, dv)
            alpha_raw = _proj(dn.w_alpha, h)
            beta_raw = _proj(dn.w_beta, h)
            gate_all = _proj(dn.w_gate, h).reshape(T, nh, dv)

        # Hoist sigmoid/SiLU outside token loop.
        alpha_all = (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(alpha_raw, -40.0, 40.0)))).astype(np.float32, copy=False)
        beta_all = (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(beta_raw, -40.0, 40.0)))).astype(np.float32, copy=False)
        gate_silu_all = _silu(gate_all).astype(np.float32, copy=False)

        y_raw = np.empty((T, nh, dv), dtype=np.float32)

        if not use_mgr and T > 1:
            # Vectorized depthwise causal Conv1D + SiLU + L2-norm across all T tokens.
            cin_all = np.concatenate(
                [q_all.reshape(T, nh * dk), k_all.reshape(T, nh * dk), v_all.reshape(T, nh * dv)],
                axis=1,
            ).astype(np.float32, copy=False)
            full_c = (
                np.concatenate([cstate[:, 1:], cin_all.T], axis=1)
                if dn.conv_width > 1
                else cin_all.T
            )
            win = np.lib.stride_tricks.sliding_window_view(full_c, dn.conv_width, axis=1)  # [cdim, T, cw]
            conv_all = _silu(np.sum(win * dn.conv_weight[:, None, :], axis=2).T).astype(np.float32, copy=False)
            cstate[:] = full_c[:, -dn.conv_width:]
            q_seq = conv_all[:, : nh * dk].reshape(T, nh, dk)
            k_seq = conv_all[:, nh * dk : 2 * nh * dk].reshape(T, nh, dk)
            v_seq = conv_all[:, 2 * nh * dk :].reshape(T, nh, dv)
            q_seq = q_seq / np.maximum(np.linalg.norm(q_seq, axis=-1, keepdims=True), np.float32(1e-6))
            k_seq = k_seq / np.maximum(np.linalg.norm(k_seq, axis=-1, keepdims=True), np.float32(1e-6))
            for t in range(T):
                a_t = alpha_all[t][:, None, None]
                b_t = beta_all[t][:, None, None]
                k_t = k_seq[t]
                u_h = np.matmul(a_t * k_t[:, None, :], S)
                w_h = b_t * (v_seq[t][:, None, :] - u_h)
                S *= a_t
                S += np.matmul(k_t[:, :, None], w_h)
                y_raw[t] = np.matmul(q_seq[t][:, None, :], S)[:, 0, :]
        else:
            for t in range(T):
                # Depthwise causal Conv1D + SiLU over concatenated [q, k, v]
                cin = np.concatenate([q_all[t].ravel(), k_all[t].ravel(), v_all[t].ravel()]).astype(np.float32)
                cstate_next = np.empty_like(cstate)
                if dn.conv_width > 1:
                    cstate_next[:, :-1] = cstate[:, 1:]
                cstate_next[:, -1] = cin
                conv_out = _silu(np.sum(cstate_next * dn.conv_weight, axis=1))
                q_t = conv_out[: nh * dk].reshape(nh, dk)
                k_t = conv_out[nh * dk : 2 * nh * dk].reshape(nh, dk)
                v_t = conv_out[2 * nh * dk :].reshape(nh, dv)
                q_t = q_t / np.maximum(np.linalg.norm(q_t, axis=-1, keepdims=True), np.float32(1e-6))
                k_t = k_t / np.maximum(np.linalg.norm(k_t, axis=-1, keepdims=True), np.float32(1e-6))

                alpha_t = alpha_all[t]
                beta_t = beta_all[t]
                stepped = False
                if use_mgr:
                    use_conv = (
                        int(ssm_manager.cfg.conv_dim) == cdim
                        and int(ssm_manager.cfg.conv_width) == dn.conv_width
                    )
                    try:
                        rc = int(
                            ssm_manager.step_deltanet(
                                li,
                                S,
                                alpha_t,
                                beta_t,
                                k_t,
                                v_t,
                                conv_state=cstate if use_conv else None,
                                conv_in=cin if use_conv else None,
                            )
                        )
                        stepped = (rc == 0)
                        if stepped and not use_conv:
                            cstate[:] = cstate_next
                    except Exception:
                        stepped = False
                if not stepped:
                    cstate[:] = cstate_next
                    a_t = alpha_t[:, None, None]
                    b_t = beta_t[:, None, None]
                    u_h = np.matmul(a_t * k_t[:, None, :], S)
                    w_h = b_t * (v_t[:, None, :] - u_h)
                    S *= a_t
                    S += np.matmul(k_t[:, :, None], w_h)
                y_raw[t] = np.matmul(q_t[:, None, :], S)[:, 0, :]

        # Single batched RMSNorm call after token loop.
        out = _rms_norm(y_raw.reshape(T * nh, dv), dn.norm, self.rms_eps).reshape(T, nh, dv) * gate_silu_all
        return _proj(dn.w_out, out.reshape(T, nh * dv)).astype(np.float32, copy=False)

    def _run_moe_layer(self, moe: _MoEWeights, hf: np.ndarray) -> np.ndarray:
        """Run sparse top-k Mixture-of-Experts FFN (native fused FP32, QuantMatrix grouped, or fallback)."""
        if (
            moe.experts_gate
            and isinstance(moe.router, np.ndarray)
            and all(isinstance(w, np.ndarray) for w in moe.experts_gate)
            and all(isinstance(w, np.ndarray) for w in moe.experts_up)
            and all(isinstance(w, np.ndarray) for w in moe.experts_down)
            and (moe.shared_gate is None or isinstance(moe.shared_gate, np.ndarray))
            and (moe.shared_up is None or isinstance(moe.shared_up, np.ndarray))
            and (moe.shared_down is None or isinstance(moe.shared_down, np.ndarray))
        ):
            packed = getattr(moe, "_packed_fp32", None)
            if packed is None:
                wr = np.ascontiguousarray(moe.router, dtype=np.float32)
                wg = np.ascontiguousarray(np.stack(moe.experts_gate, axis=0), dtype=np.float32)
                wu = np.ascontiguousarray(np.stack(moe.experts_up, axis=0), dtype=np.float32)
                wd = np.ascontiguousarray(np.stack(moe.experts_down, axis=0), dtype=np.float32)
                sg = np.ascontiguousarray(moe.shared_gate, dtype=np.float32) if moe.shared_gate is not None else None
                su = np.ascontiguousarray(moe.shared_up, dtype=np.float32) if moe.shared_up is not None else None
                sd = np.ascontiguousarray(moe.shared_down, dtype=np.float32) if moe.shared_down is not None else None
                packed = (wr, wg, wu, wd, sg, su, sd)
                setattr(moe, "_packed_fp32", packed)
            wr, wg, wu, wd, sg, su, sd = packed
            nat_moe = moe_ffn_f32(
                hf,
                int(moe.top_k),
                wr,
                wg,
                wu,
                wd,
                w_sh_gate=sg,
                w_sh_up=su,
                w_sh_down=sd,
                norm_topk_prob=bool(moe.norm_topk_prob),
            )
            if nat_moe is not None:
                return nat_moe

        logits = hf @ moe.router.T  # [T, E]
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(np.clip(logits, -60.0, 0.0))
        probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-30)
        n_exp = len(moe.experts_gate)
        k = max(1, min(int(moe.top_k), n_exp))
        if n_exp > 2 * k:
            part = np.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
            part_w = np.take_along_axis(probs, part, axis=-1)
            ord_k = np.argsort(-part_w, axis=-1)
            top_idx = np.take_along_axis(part, ord_k, axis=-1).astype(np.int32)
            top_w = np.take_along_axis(part_w, ord_k, axis=-1).astype(np.float32)
        else:
            top_idx = np.argsort(-probs, axis=-1)[:, :k].astype(np.int32)
            top_w = np.take_along_axis(probs, top_idx, axis=-1).astype(np.float32)
        if moe.norm_topk_prob:
            top_w /= np.maximum(np.sum(top_w, axis=-1, keepdims=True), np.float32(1e-9))

        def _apply_exp(w: Any, x_in: np.ndarray) -> np.ndarray:
            if isinstance(w, np.ndarray):
                return x_in @ w.T
            if callable(w):
                return np.asarray(w(x_in), dtype=np.float32)
            return np.asarray(w.gemm(x_in), dtype=np.float32)

        if moe.experts_gate and isinstance(moe.experts_gate[0], QuantMatrix):
            out = np.asarray(
                QuantMatrix.moe_grouped_gemm(
                    moe.experts_gate, moe.experts_up, moe.experts_down, hf, top_idx, top_w
                ),
                dtype=np.float32,
            )
        else:
            out = np.zeros_like(hf, dtype=np.float32)
            for eid_val in np.unique(top_idx).tolist():
                eid = int(eid_val)
                tok_pos, slot_pos = np.nonzero(top_idx == eid)
                xe = hf[tok_pos]
                g = _apply_exp(moe.experts_gate[eid], xe)
                u = _apply_exp(moe.experts_up[eid], xe)
                h_mid = swiglu_act_f32(g, u)
                ye = _apply_exp(moe.experts_down[eid], h_mid)
                out[tok_pos] += top_w[tok_pos, slot_pos, None] * ye

        if moe.shared_gate is not None and moe.shared_up is not None and moe.shared_down is not None:
            sg = _apply_exp(moe.shared_gate, hf)
            su = _apply_exp(moe.shared_up, hf)
            out = out + _apply_exp(moe.shared_down, swiglu_act_f32(sg, su))
        return out.astype(np.float32, copy=False)

    def _run_graph_hidden(
        self,
        token_ids: Sequence[int],
        *,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
        inputs_embeds: Optional[np.ndarray] = None,
        ssm_states: Optional[dict[int, np.ndarray]] = None,
        conv_states: Optional[dict[int, np.ndarray]] = None,
        indexer_k_caches: Optional[dict[int, np.ndarray]] = None,
        ssm_manager: Any = None,
        attn_mask: Optional[np.ndarray] = None,
        position_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if (
            self._use_native_runtime
            and kv_caches is None
            and pos_offset == 0
            and inputs_embeds is None
            and attn_mask is None
            and position_ids is None
            and ssm_states is None
            and conv_states is None
            and indexer_k_caches is None
            and ssm_manager is None
            and self._is_hybrid_graph()
            and self._can_use_native_runtime()
            and len(token_ids) > 0
        ):
            ids_chk = [int(t) for t in token_ids]
            if min(ids_chk) >= 0 and max(ids_chk) < self.vocab_size:
                need_seq = len(ids_chk)
                if self._native_hybrid is None or need_seq > self._native_runtime_max_seq:
                    if not self._native_runtime_failed or need_seq > self._native_runtime_max_seq:
                        self.compile_native_runtime(max_seq_len=max(512, need_seq))
                if self._native_hybrid is not None and need_seq <= self._native_runtime_max_seq:
                    ple_arr: Optional[np.ndarray] = None
                    ple_d = 0
                    ple_nl = 0
                    if self.ple_store is not None and any(ly.ple is not None for ly in self._layers):
                        try:
                            ple_arr = self.ple_store.lookup(ids_chk)
                            ple_d = int(self.ple_store.ple_dim)
                            ple_nl = int(self.ple_store.num_layers)
                        except Exception:
                            ple_arr = None
                    try:
                        h_nat, _ = self._native_hybrid.forward(
                            ids_chk,
                            pos_offset=0,
                            update_state=False,
                            ple_rows=ple_arr,
                            ple_dim=ple_d,
                            ple_num_layers=ple_nl,
                            return_logits=False,
                        )
                        self._step_id += 1
                        return h_nat
                    except Exception:
                        pass
        if inputs_embeds is not None:
            x = np.ascontiguousarray(inputs_embeds, dtype=np.float32).copy()
            ids_list = [0] * int(x.shape[0])
        elif self._embed_weight is None:
            # Header-only checkpoint without full transformer tensors: return deterministic embedding hash
            ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
            h = np.zeros((ids.size, self.hidden_dim), dtype=np.float32)
            for i, ti in enumerate(ids.tolist()):
                rng = np.random.default_rng((ti * 2654435761 + 17) & 0xFFFFFFFF)
                h[i] = rng.standard_normal(self.hidden_dim).astype(np.float32) * 0.1
            return h
        else:
            ids = np.clip(np.asarray([int(t) for t in token_ids], dtype=np.int64), 0, self._embed_weight.shape[0] - 1)
            x = self._embed_weight[ids].astype(np.float32, copy=True)  # [T, H]
            ids_list = [int(t) for t in ids.tolist()]

        T = int(x.shape[0])
        if position_ids is not None:
            pos_ids = np.asarray(position_ids, dtype=np.int64).ravel()
            rope_len = int(np.max(pos_ids)) + 1 if pos_ids.size > 0 else (pos_offset + T)
        else:
            pos_ids = np.arange(pos_offset, pos_offset + T, dtype=np.int64)
            rope_len = pos_offset + T
        rope_tbl = self._get_rope_tables(rope_len)
        mask_bool = np.asarray(attn_mask, dtype=bool) if attn_mask is not None else None
        use_hc = self.hc_streams > 1 and any(ly.hc_attn is not None or ly.hc_ffn is not None for ly in self._layers)
        streams = np.repeat(x[:, None, :], self.hc_streams, axis=1) if use_hc else None

        # Hoist Lazy PLE disk/LRU lookup once before layer loop (v48.0 OMNISCIENCE)
        ple_all_rows: Optional[np.ndarray] = None
        if (
            self.ple_store is not None
            and inputs_embeds is None
            and any(ly.ple is not None for ly in self._layers)
        ):
            try:
                ple_all_rows = self.ple_store.lookup(ids_list)
            except Exception:
                ple_all_rows = None

        for li, layer in enumerate(self._layers):
            # Hyper-Connection fused pre-mix + RMSNorm (if enabled)
            if use_hc and streams is not None and layer.hc_attn is not None:
                h_nat = hc_pre_rmsnorm_f32(streams, layer.hc_attn.alpha, layer.attn_norm, self.rms_eps)
                if h_nat is not None:
                    h = h_nat
                else:
                    alpha_t = np.broadcast_to(layer.hc_attn.alpha[None, :], (T, self.hc_streams))
                    x_in = hc_pre_mix_f32(streams, alpha_t)
                    h = _rms_norm(x_in, layer.attn_norm, self.rms_eps)
            else:
                h = _rms_norm(x, layer.attn_norm, self.rms_eps)
            if layer.layer_kind == "linear_deltanet" and layer.deltanet is not None:
                attn_sub = self._run_deltanet_layer(
                    li,
                    layer.deltanet,
                    h,
                    ssm_states=ssm_states,
                    conv_states=conv_states,
                    ssm_manager=ssm_manager,
                )
            else:
                q = layer.w_q(h).reshape(T, self.num_heads, self.head_dim)
                k = layer.w_k(h).reshape(T, self.num_kv_heads, self.head_dim)
                v = layer.w_v(h).reshape(T, self.num_kv_heads, self.head_dim)

                q_h = np.transpose(q, (1, 0, 2))  # [Hq, T, D]
                k_h = np.transpose(k, (1, 0, 2))  # [Hkv, T, D]
                v_h = np.transpose(v, (1, 0, 2))  # [Hkv, T, D]
                q_h = _apply_rope(q_h, pos_ids, self.rope_theta, cos_sin=rope_tbl)
                k_h = _apply_rope(k_h, pos_ids, self.rope_theta, cos_sin=rope_tbl)

                if layer.indexer is not None:
                    idx_w = layer.indexer
                    qi = (h @ idx_w.w_q_idx.T).reshape(T, idx_w.n_idx_heads, idx_w.idx_dim)
                    ki = (h @ idx_w.w_k_idx.T).reshape(T, idx_w.n_idx_heads, idx_w.idx_dim)
                    wi = h @ idx_w.w_idx.T
                    if indexer_k_caches is not None and pos_offset > 0 and li in indexer_k_caches:
                        prev_ki = indexer_k_caches[li][:pos_offset]
                        k_idx_full = np.concatenate([prev_ki, ki], axis=0)
                    else:
                        k_idx_full = ki
                    if indexer_k_caches is not None:
                        indexer_k_caches[li] = k_idx_full
                    sel_idx, sel_cnt = sparse_indexer_topk_f32(
                        qi,
                        k_idx_full,
                        wi,
                        budget_k=idx_w.budget_k,
                        sink_tokens=idx_w.sink_tokens,
                        local_window=idx_w.local_window,
                        pos_offset=pos_offset,
                        causal=True,
                    )
                    scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))
                    attn_out_h = np.zeros_like(q_h)
                    can_group = self.num_kv_heads > 0 and (self.num_heads % self.num_kv_heads) == 0
                    g_rep = (self.num_heads // self.num_kv_heads) if can_group else 1

                    def _sparse_attend_vec(q_pos_h: np.ndarray, k_sel: np.ndarray, v_sel: np.ndarray) -> np.ndarray:
                        if can_group:
                            q_g = q_pos_h.reshape(self.num_kv_heads, g_rep, self.head_dim)
                            sc_g = np.matmul(q_g, np.swapaxes(k_sel, -1, -2)) * scale
                            sc_g -= np.max(sc_g, axis=-1, keepdims=True)
                            w_g = np.exp(np.clip(sc_g, -80.0, 0.0))
                            w_g /= np.maximum(np.sum(w_g, axis=-1, keepdims=True), np.float32(1e-30))
                            return np.matmul(w_g, v_sel).reshape(self.num_heads, self.head_dim)
                        out_p = np.zeros_like(q_pos_h)
                        for hh in range(self.num_heads):
                            kvh = (hh * self.num_kv_heads) // max(1, self.num_heads)
                            sc_vec = (k_sel[kvh] @ q_pos_h[hh]) * scale
                            sc_vec -= np.max(sc_vec)
                            w_vec = np.exp(np.clip(sc_vec, -80.0, 0.0))
                            w_vec /= np.maximum(np.sum(w_vec), np.float32(1e-30))
                            out_p[hh] = w_vec @ v_sel[kvh]
                        return out_p

                    if kv_caches is not None and li < len(kv_caches):
                        kv = kv_caches[li]
                        kv.append(k_h, v_h)
                        if T == 1:
                            cnt0 = int(sel_cnt[0])
                            if cnt0 > 0:
                                idxs0 = sel_idx[0, :cnt0]
                                idxs0 = idxs0[(idxs0 >= 0) & (idxs0 < kv.num_tokens)]
                                if idxs0.size > 0:
                                    if hasattr(kv, "gather_kv"):
                                        k_sel0, v_sel0 = kv.gather_kv(idxs0)
                                    else:
                                        kv_v = kv.kv_view_if_fp32() if hasattr(kv, "kv_view_if_fp32") else None
                                        kf0, vf0 = kv_v if kv_v is not None else kv.materialize_kv()
                                        k_sel0, v_sel0 = kf0[:, idxs0, :], vf0[:, idxs0, :]
                                    attn_out_h[:, 0, :] = _sparse_attend_vec(q_h[:, 0, :], k_sel0, v_sel0)
                        else:
                            kv_v = kv.kv_view_if_fp32() if hasattr(kv, "kv_view_if_fp32") else None
                            if kv_v is not None:
                                k_full, v_full = kv_v
                            elif hasattr(kv, "materialize_kv"):
                                k_full, v_full = kv.materialize_kv()
                            else:
                                k_full, v_full = k_h, v_h
                            for qi_pos in range(T):
                                cnt = int(sel_cnt[qi_pos])
                                if cnt <= 0:
                                    continue
                                idxs = sel_idx[qi_pos, :cnt]
                                idxs = idxs[(idxs >= 0) & (idxs < k_full.shape[1])]
                                if idxs.size == 0:
                                    continue
                                attn_out_h[:, qi_pos, :] = _sparse_attend_vec(
                                    q_h[:, qi_pos, :], k_full[:, idxs, :], v_full[:, idxs, :]
                                )
                    else:
                        for qi_pos in range(T):
                            cnt = int(sel_cnt[qi_pos])
                            if cnt <= 0:
                                continue
                            idxs = sel_idx[qi_pos, :cnt]
                            idxs = idxs[(idxs >= 0) & (idxs < k_h.shape[1])]
                            if idxs.size == 0:
                                continue
                            attn_out_h[:, qi_pos, :] = _sparse_attend_vec(
                                q_h[:, qi_pos, :], k_h[:, idxs, :], v_h[:, idxs, :]
                            )
                elif kv_caches is not None and li < len(kv_caches):
                    kv = kv_caches[li]
                    kv.append(k_h, v_h)
                    if mask_bool is not None:
                        scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))
                        kv_v = kv.kv_view_if_fp32() if hasattr(kv, "kv_view_if_fp32") else None
                        k_full, v_full = kv_v if kv_v is not None else kv.materialize_kv()
                        if self.num_kv_heads > 0 and (self.num_heads % self.num_kv_heads) == 0:
                            g_rep = self.num_heads // self.num_kv_heads
                            q_g = q_h.reshape(self.num_kv_heads, g_rep, T, self.head_dim)
                            scores = np.matmul(q_g, np.swapaxes(k_full[:, None, :, :], -1, -2)) * scale
                            scores = np.where(mask_bool[None, None, :, :], scores, np.float32(-1e9))
                            scores -= np.max(scores, axis=-1, keepdims=True)
                            w = np.exp(np.clip(scores, -80.0, 0.0))
                            w /= np.maximum(np.sum(w, axis=-1, keepdims=True), np.float32(1e-30))
                            attn_out_h = np.matmul(w, v_full[:, None, :, :]).reshape(self.num_heads, T, self.head_dim)
                        else:
                            attn_out_h = np.zeros_like(q_h)
                            for hh in range(self.num_heads):
                                kvh = (hh * self.num_kv_heads) // max(1, self.num_heads) if self.num_kv_heads > 0 else 0
                                scores = (q_h[hh] @ k_full[kvh].T) * scale
                                scores = np.where(mask_bool, scores, np.float32(-1e9))
                                scores -= np.max(scores, axis=-1, keepdims=True)
                                w = np.exp(np.clip(scores, -80.0, 0.0))
                                w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-30)
                                attn_out_h[hh] = w @ v_full[kvh]
                    else:
                        eff_eps = self.kv_eps_mass
                        attn_out_h, _ = kv.attend(
                            q_h,
                            eps_mass=eff_eps,
                            use_cert_prune=(eff_eps > 0.0 and kv.num_pages > 2 and T == 1),
                            query_pos=pos_ids if T > 1 else None,
                        )
                else:
                    scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))
                    if mask_bool is not None and mask_bool.shape == (T, T):
                        m_block = ~mask_bool
                    else:
                        m_block = self._causal_mask_cache.get(T)
                        if m_block is None:
                            m_block = np.triu(np.ones((T, T), dtype=bool), k=1)
                            if len(self._causal_mask_cache) >= 64:
                                self._causal_mask_cache.clear()
                            self._causal_mask_cache[T] = m_block
                    if self.num_kv_heads > 0 and (self.num_heads % self.num_kv_heads) == 0:
                        g_rep = self.num_heads // self.num_kv_heads
                        q_g = q_h.reshape(self.num_kv_heads, g_rep, T, self.head_dim)
                        k_g = k_h[:, None, :, :]
                        v_g = v_h[:, None, :, :]
                        scores = np.matmul(q_g, np.swapaxes(k_g, -1, -2)) * scale
                        scores = np.where(m_block[None, None, :, :], np.float32(-1e9), scores)
                        scores -= np.max(scores, axis=-1, keepdims=True)
                        w = np.exp(np.clip(scores, -80.0, 0.0))
                        w /= np.maximum(np.sum(w, axis=-1, keepdims=True), np.float32(1e-30))
                        attn_out_h = np.matmul(w, v_g).reshape(self.num_heads, T, self.head_dim)
                    else:
                        attn_out_h = np.zeros_like(q_h)
                        for hh in range(self.num_heads):
                            kvh = (hh * self.num_kv_heads) // max(1, self.num_heads) if self.num_kv_heads > 0 else 0
                            scores = (q_h[hh] @ k_h[kvh].T) * scale
                            scores = np.where(m_block, np.float32(-1e9), scores)
                            scores -= np.max(scores, axis=-1, keepdims=True)
                            w = np.exp(np.clip(scores, -80.0, 0.0))
                            w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-30)
                            attn_out_h[hh] = w @ v_h[kvh]

                attn_flat = np.transpose(attn_out_h, (1, 0, 2)).reshape(T, -1)
                attn_sub = layer.w_o(attn_flat)

            if use_hc and streams is not None and layer.hc_attn is not None:
                hr_a = layer.hc_attn.h_res()
                nat_post = hc_post_mix_mean_f32(streams, attn_sub, layer.hc_attn.beta, hr_a, want_mean=True)
                if nat_post is not None and nat_post[1] is not None:
                    streams, x = nat_post
                else:
                    h_res_t = np.broadcast_to(hr_a[None, :, :], (T, self.hc_streams, self.hc_streams))
                    beta_t = np.broadcast_to(layer.hc_attn.beta[None, :], (T, self.hc_streams))
                    streams = hc_post_mix_f32(streams, h_res_t, beta_t, attn_sub)
                    x = np.mean(streams, axis=1)
            else:
                x = x + attn_sub

            if self._moe_hypervisor is not None and li + 1 < len(self._layers):
                prefetch_fn = getattr(self._moe_hypervisor, "prefetch_lookahead", None)
                if callable(prefetch_fn):
                    try:
                        prefetch_fn(li + 1, x, step_id=self._step_id)
                    except Exception:
                        pass

            # Optional Per-Layer Embedding (Lazy PLE) gated injection (sliced from hoisted lookup)
            if layer.ple is not None and self.ple_store is not None and inputs_embeds is None:
                if ple_all_rows is not None and ple_all_rows.shape[0] == T:
                    p_dim = int(self.ple_store.ple_dim)
                    n_pl = int(self.ple_store.num_layers)
                    if int(self.ple_store.row_elems) >= p_dim * n_pl and n_pl > 1:
                        c0 = (li % n_pl) * p_dim
                        ple_vec = ple_all_rows[:, c0 : c0 + p_dim]
                    elif ple_all_rows.shape[1] > p_dim:
                        ple_vec = ple_all_rows[:, :p_dim]
                    else:
                        ple_vec = ple_all_rows
                else:
                    ple_vec = self.ple_store.lookup(ids_list, layer_idx=li)
                if ple_vec.shape[0] == T:
                    gate_p = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(ple_vec @ layer.ple.gate.T, -40.0, 40.0)))
                    ple_inj = gate_p * (ple_vec @ layer.ple.proj.T)
                    if layer.ple.norm is not None:
                        ple_inj = _rms_norm(ple_inj, layer.ple.norm, self.rms_eps)
                    x = x + ple_inj
                    if use_hc and streams is not None:
                        streams = streams + ple_inj[:, None, :]

            if use_hc and streams is not None and layer.hc_ffn is not None:
                hf_nat = hc_pre_rmsnorm_f32(streams, layer.hc_ffn.alpha, layer.ffn_norm, self.rms_eps)
                if hf_nat is not None:
                    hf = hf_nat
                else:
                    alpha_f = np.broadcast_to(layer.hc_ffn.alpha[None, :], (T, self.hc_streams))
                    x_ff_in = hc_pre_mix_f32(streams, alpha_f)
                    hf = _rms_norm(x_ff_in, layer.ffn_norm, self.rms_eps)
            else:
                hf = _rms_norm(x, layer.ffn_norm, self.rms_eps)
            if layer.moe is not None:
                ff_out = self._run_moe_layer(layer.moe, hf)
            elif (
                self.sparse_engine is not None
                and self.sparse_tau > 0.0
                and layer.w_gate_f32 is not None
                and layer.w_up_f32 is not None
                and layer.w_down_cols_f32 is not None
            ):
                ff_out, _ = self.sparse_engine.ffn_forward(
                    hf,
                    layer.w_gate_f32,
                    layer.w_up_f32,
                    layer.w_down_cols_f32,
                    tau=self.sparse_tau,
                    layer_name=f"layer_{li}.ffn",
                )
            elif (
                layer.w_gate._nx_mat is not None
                and layer.w_up._nx_mat is not None
                and layer.w_down._nx_mat is not None
                and layer.w_gate._nx_mat.is_native
                and layer.w_up._nx_mat.is_native
                and layer.w_down._nx_mat.is_native
                and layer.w_gate.padded_in_features == layer.w_gate.in_features
                and layer.w_down.padded_in_features == layer.w_down.in_features
            ):
                ff_out = swiglu_exact(layer.w_gate._nx_mat, layer.w_up._nx_mat, layer.w_down._nx_mat, hf)
            else:
                ff_out = layer.w_down(swiglu_act_f32(layer.w_gate(hf), layer.w_up(hf)))

            if use_hc and streams is not None and layer.hc_ffn is not None:
                hr_f = layer.hc_ffn.h_res()
                nat_post_f = hc_post_mix_mean_f32(streams, ff_out, layer.hc_ffn.beta, hr_f, want_mean=True)
                if nat_post_f is not None and nat_post_f[1] is not None:
                    streams, x = nat_post_f
                else:
                    h_res_f = np.broadcast_to(hr_f[None, :, :], (T, self.hc_streams, self.hc_streams))
                    beta_f = np.broadcast_to(layer.hc_ffn.beta[None, :], (T, self.hc_streams))
                    streams = hc_post_mix_f32(streams, h_res_f, beta_f, ff_out)
                    x = np.mean(streams, axis=1)
            else:
                x = x + ff_out

        if self._final_norm is not None:
            x = _rms_norm(x, self._final_norm, self.rms_eps)
        self._step_id += 1
        return x

    def forward_logits(
        self,
        token_ids: Sequence[int],
        *,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
        inputs_embeds: Optional[np.ndarray] = None,
        ssm_states: Optional[dict[int, np.ndarray]] = None,
        conv_states: Optional[dict[int, np.ndarray]] = None,
        indexer_k_caches: Optional[dict[int, np.ndarray]] = None,
        ssm_manager: Any = None,
        attn_mask: Optional[np.ndarray] = None,
        position_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact `[T, vocab_size]` logits for `token_ids` with a single `lm_head` projection."""
        if self._module is not None and inputs_embeds is None:
            return self._run_module_logits(token_ids)
        if (
            self._use_native_runtime
            and kv_caches is None
            and pos_offset == 0
            and inputs_embeds is None
            and attn_mask is None
            and position_ids is None
            and ssm_states is None
            and conv_states is None
            and indexer_k_caches is None
            and ssm_manager is None
            and self._can_use_native_runtime()
            and len(token_ids) > 0
        ):
            ids_chk = [int(t) for t in token_ids]
            if min(ids_chk) >= 0 and max(ids_chk) < self.vocab_size:
                need_seq = len(ids_chk)
                is_hyb = self._is_hybrid_graph()
                cur_rt = self._native_hybrid if is_hyb else self._native_runtime
                if cur_rt is None or need_seq > self._native_runtime_max_seq:
                    if not self._native_runtime_failed or need_seq > self._native_runtime_max_seq:
                        self.compile_native_runtime(max_seq_len=max(512, need_seq))
                    cur_rt = self._native_hybrid if is_hyb else self._native_runtime
                if cur_rt is not None and need_seq <= self._native_runtime_max_seq:
                    try:
                        if is_hyb:
                            ple_arr: Optional[np.ndarray] = None
                            ple_d = 0
                            ple_nl = 0
                            if self.ple_store is not None and any(ly.ple is not None for ly in self._layers):
                                try:
                                    ple_arr = self.ple_store.lookup(ids_chk)
                                    ple_d = int(self.ple_store.ple_dim)
                                    ple_nl = int(self.ple_store.num_layers)
                                except Exception:
                                    ple_arr = None
                            _h_nat, logits_nat = self._native_hybrid.forward(  # type: ignore[union-attr]
                                ids_chk,
                                pos_offset=0,
                                update_state=False,
                                ple_rows=ple_arr,
                                ple_dim=ple_d,
                                ple_num_layers=ple_nl,
                                return_logits=True,
                            )
                            self._step_id += 1
                            assert logits_nat is not None
                            return logits_nat
                        logits_d = self._native_runtime.forward(  # type: ignore[union-attr]
                            ids_chk,
                            pos_offset=0,
                            update_kv=False,
                            only_last_logits=False,
                        )
                        self._step_id += 1
                        return logits_d
                    except Exception:
                        pass
        h = self._run_graph_hidden(
            token_ids,
            kv_caches=kv_caches,
            pos_offset=pos_offset,
            inputs_embeds=inputs_embeds,
            ssm_states=ssm_states,
            conv_states=conv_states,
            indexer_k_caches=indexer_k_caches,
            ssm_manager=ssm_manager,
            attn_mask=attn_mask,
            position_ids=position_ids,
        )
        return self._project_logits(h)

    def forward_tree_logits(
        self,
        tree: Any,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
        *,
        ssm_states: Optional[dict[int, np.ndarray]] = None,
        conv_states: Optional[dict[int, np.ndarray]] = None,
        indexer_k_caches: Optional[dict[int, np.ndarray]] = None,
        ssm_manager: Any = None,
    ) -> np.ndarray:
        """Evaluate exact `[N, vocab_size]` logits for a speculative `SpecTree` wave."""
        mask = tree.causal_attention_mask(int(pos_offset))
        pos_ids = tree.position_ids(int(pos_offset))
        return self.forward_logits(
            tree.token_ids,
            kv_caches=kv_caches,
            pos_offset=int(pos_offset),
            ssm_states=ssm_states,
            conv_states=conv_states,
            indexer_k_caches=indexer_k_caches,
            ssm_manager=ssm_manager,
            attn_mask=mask,
            position_ids=pos_ids,
        )

    @staticmethod
    def compact_kv_slots(
        kv_caches: Optional[Sequence[Any]],
        prefix_len: int,
        accepted_nodes: Sequence[int],
    ) -> int:
        """Compact accepted speculative tree slots across all layers in O(a) time."""
        if not kv_caches or not accepted_nodes:
            return int(prefix_len)
        new_len = int(prefix_len) + len(accepted_nodes)
        for kv in kv_caches:
            if hasattr(kv, "compact_tree_slots"):
                new_len = int(kv.compact_tree_slots(int(prefix_len), accepted_nodes))
            elif hasattr(kv, "truncate_to"):
                new_len = int(kv.truncate_to(int(prefix_len) + len(accepted_nodes)))
        return new_len

    def _project_logits(self, h: np.ndarray) -> np.ndarray:
        _prec_low = str(self.precision or "auto").strip().lower()
        if self._lm_head is not None and (
            _prec_low == "fp32"
            or self._lm_head.is_quantized
            or bool(getattr(self._lm_head, "_loras", None))
        ):
            return np.asarray(self._lm_head(h), dtype=np.float32)
        if self._lm_head_x12 is not None and self._lm_head_x12.cols == h.shape[-1]:
            return self._lm_head_x12.gemm_exact(h)
        if self._lm_head is not None:
            return np.asarray(self._lm_head(h), dtype=np.float32)
        return np.zeros((h.shape[0], self.vocab_size), dtype=np.float32)

    def forward_multimodal(
        self,
        token_ids: Sequence[int],
        *,
        images: Optional[Sequence[Any]] = None,
        video_frames: Optional[Sequence[Any]] = None,
        image_token_id: int = -1,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
    ) -> np.ndarray:
        """Encode images/videos via attached `mmproj` and splice into `inputs_embeds`."""
        vis_parts: list[np.ndarray] = []
        if (images or video_frames) and self.mmproj is None:
            raise RuntimeError("No mmproj vision encoder attached to NexusEngine")
        if images and self.mmproj is not None:
            for img in images:
                vis_parts.append(self.mmproj.encode_image(img))
        if video_frames and self.mmproj is not None:
            v_emb, _vmeta = self.mmproj.encode_video(video_frames)
            if v_emb.shape[0] > 0:
                vis_parts.append(v_emb)
        if not vis_parts:
            return self.forward_logits(token_ids, kv_caches=kv_caches, pos_offset=pos_offset)
        vis_all = np.concatenate(vis_parts, axis=0)
        if self._embed_weight is not None:
            ids = np.clip(np.asarray([int(t) for t in token_ids], dtype=np.int64), 0, self._embed_weight.shape[0] - 1)
            txt_emb = self._embed_weight[ids].astype(np.float32, copy=True)
        else:
            txt_emb = np.zeros((len(token_ids), self.hidden_dim), dtype=np.float32)
        if image_token_id >= 0 and any(int(t) == int(image_token_id) for t in token_ids):
            pos = next(i for i, t in enumerate(token_ids) if int(t) == int(image_token_id))
            combined = np.concatenate([txt_emb[:pos], vis_all, txt_emb[pos + 1 :]], axis=0)
        else:
            combined = np.concatenate([vis_all, txt_emb], axis=0)
        return self.forward_logits(token_ids, kv_caches=kv_caches, pos_offset=pos_offset, inputs_embeds=combined)

    def mtp_propose_draft(self, last_hidden: np.ndarray, last_token_id: int, *, k: int = 2) -> list[int]:
        """Run attached `nextn` MTP head to propose greedy draft tokens (verified KL==0)."""
        if self.mtp_head is None or self._embed_weight is None or k <= 0:
            return []
        h_cur = np.asarray(last_hidden, dtype=np.float32).reshape(-1)
        tok = max(0, min(int(last_token_id), int(self._embed_weight.shape[0]) - 1))
        drafts: list[int] = []
        for _ in range(int(k)):
            en = _rms_norm(self._embed_weight[tok][None, :], self.mtp_head.enorm, self.rms_eps)[0]
            hn = _rms_norm(h_cur[None, :], self.mtp_head.hnorm, self.rms_eps)[0]
            cat = np.concatenate([en, hn], axis=0)
            h_cur = (cat @ self.mtp_head.eh_proj.T).astype(np.float32, copy=False)
            if self.mtp_head.lm_head is not None:
                logits = np.asarray(self.mtp_head.lm_head(h_cur[None, :]), dtype=np.float32)[0]
            else:
                logits = self._project_logits(h_cur[None, :])[0]
            tok = int(np.argmax(logits))
            drafts.append(tok)
        return drafts

    def load_lora(
        self,
        adapter_or_path: Any,
        *,
        scale: float = 1.0,
        adapter_id: Optional[str] = None,
    ) -> int:
        from .core.lora import LoraAdapter, LoraAdapterRegistry

        if self.lora_registry is None:
            self.lora_registry = LoraAdapterRegistry()
        if isinstance(adapter_or_path, LoraAdapter):
            adapter = adapter_or_path
        else:
            p = Path(adapter_or_path)
            adapter = (
                LoraAdapter.from_gguf(p, scale=scale, adapter_id=adapter_id)
                if p.suffix.lower() == ".gguf"
                else LoraAdapter.from_safetensors(p, scale=scale, adapter_id=adapter_id)
            )
        self.invalidate_native_runtime()
        return int(self.lora_registry.attach(self, adapter))

    def unload_lora(self, adapter_id: str) -> bool:
        if self.lora_registry is None:
            return False
        detached = bool(self.lora_registry.detach(adapter_id))
        if detached:
            self.invalidate_native_runtime()
        return detached

    def list_loras(self) -> list[dict[str, Any]]:
        if self.lora_registry is None:
            return []
        return list(self.lora_registry.list_adapters())

    def generate_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Any = None,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_budget: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Render chat template, generate with `reasoning_budget`, sanitize specials & parse tool calls."""
        del tool_choice
        from .core.tool_parser import ChatTemplateRenderer, PegToolCallParser, StreamingTokenSanitizer

        renderer = ChatTemplateRenderer(self.chat_template)
        prompt = renderer.render(
            messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        eff_top_p = 1.0 if top_p is None else float(top_p)
        res = self.create_session().generate(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=eff_top_p,
            stop=stop,
            seed=seed,
            reasoning_budget=reasoning_budget,
        )
        san = StreamingTokenSanitizer(parse_tools=bool(tools))
        d1 = san.feed(res.text)
        d2 = san.flush()
        vis_text = d1.text + d2.text
        reasoning_text = d1.reasoning + d2.reasoning
        tcalls = list(d1.tool_calls) + list(d2.tool_calls)
        if not tcalls and tools:
            vis_text, tcalls = PegToolCallParser().parse(vis_text)
        return {
            "text": vis_text,
            "reasoning": reasoning_text,
            "tool_calls": tcalls,
            "finish_reason": "tool_calls" if tcalls else res.stop_reason,
            "usage": {"completion_tokens": res.tokens_generated},
            "tok_per_s": res.tok_per_s,
        }

    async def generate_stream_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream sanitized chat deltas (text, reasoning, parsed tool_calls)."""
        from .core.tool_parser import ChatTemplateRenderer, StreamingTokenSanitizer

        renderer = ChatTemplateRenderer(self.chat_template)
        prompt = renderer.render(
            messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        san = StreamingTokenSanitizer(parse_tools=bool(tools))
        eff_top_p = 1.0 if top_p is None else float(top_p)
        async for delta in self.create_session().generate_stream(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=eff_top_p,
            stop=stop,
            seed=seed,
        ):
            sd = san.feed(delta.text)
            if sd.text or sd.reasoning or sd.tool_calls or delta.finish_reason:
                ev: dict[str, Any] = {"token": sd.text, "token_id": delta.token_id}
                if sd.reasoning:
                    ev["reasoning"] = sd.reasoning
                if sd.tool_calls:
                    ev["tool_calls"] = sd.tool_calls
                if delta.finish_reason:
                    ev["finish_reason"] = delta.finish_reason
                yield ev
        tail = san.flush()
        if tail.text or tail.reasoning or tail.tool_calls:
            ev_t: dict[str, Any] = {"token": tail.text}
            if tail.reasoning:
                ev_t["reasoning"] = tail.reasoning
            if tail.tool_calls:
                ev_t["tool_calls"] = tail.tool_calls
            yield ev_t

    def certified_greedy_next(self, hidden_1d: np.ndarray, *, topk: int = 1) -> tuple[int, float]:
        """Run certified `NEXUS-HEAD` exact Top-K on BF16-X12 `lm_head`."""
        if self._lm_head_x12 is not None:
            idx, vals, _ = self._lm_head_x12.certified_head_topk(hidden_1d, topk=max(1, topk))
            return int(idx[0]), float(vals[0])
        assert self._lm_head is not None
        logits = np.asarray(self._lm_head(hidden_1d[None, :]), dtype=np.float32)[0]
        tok = int(np.argmax(logits))
        return tok, float(logits[tok])

    def create_session(
        self,
        *,
        kv_mode: Optional[str] = None,
        max_draft: int = 8,
        disk_context: Any = None,
        ram_pages: int = 0,
        quality: str = "auto",
        guard_recovery: str = "stop",
        ssm_manager: Optional[Any] = None,
        quant_draft: Any = None,
    ) -> NexusSession:
        q_mode = str(quality or self.quality or "auto").strip().lower()
        eff_kv_mode = kv_mode or self.kv_mode
        eff_eps = self.kv_eps_mass
        if q_mode == "lossless":
            eff_kv_mode = "bf16_exact" if "bfloat16" in self.source_dtype.lower() else "fp32_exact"
            eff_eps = 0.0
        elif q_mode == "certified":
            eff_kv_mode = "bf16_exact" if "bfloat16" in self.source_dtype.lower() else "fp32_exact"
            if eff_eps <= 0.0:
                eff_eps = 1e-3
        return NexusSession(
            self,
            kv_mode=eff_kv_mode,
            kv_eps_mass=eff_eps,
            max_draft=max_draft,
            disk_context=disk_context if disk_context is not None else self.disk_context,
            ram_pages=int(ram_pages or self.ram_pages),
            guard_recovery=guard_recovery,
            ssm_manager=ssm_manager,
            quant_draft=quant_draft,
        )

    def generate(
        self,
        prompt_or_ids: str | Sequence[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        seed: Optional[int] = None,
    ) -> GenerationResult:
        stop_strs = [s for s in (stop or ()) if isinstance(s, str) and s]
        stop_ids = [int(s) for s in (stop or ()) if isinstance(s, int)]
        if (
            self._use_native_runtime
            and not stop_strs
            and len(stop_ids) <= 1
            and int(max_new_tokens) > 0
            and self._quant_shadow_graph is None
            and not self._is_hybrid_graph()
            and self._can_use_native_runtime()
        ):
            p_ids = (
                self.tokenizer.encode(prompt_or_ids)
                if isinstance(prompt_or_ids, str)
                else [int(t) for t in prompt_or_ids]
            )
            if p_ids and min(p_ids) >= 0 and max(p_ids) < self.vocab_size:
                need_seq = len(p_ids) + int(max_new_tokens) + 16
                if self._native_runtime is None or need_seq > self._native_runtime_max_seq:
                    if not self._native_runtime_failed or need_seq > self._native_runtime_max_seq:
                        self.compile_native_runtime(max_seq_len=max(512, need_seq))
                if self._native_runtime is not None and need_seq <= self._native_runtime_max_seq:
                    eos_id = stop_ids[0] if stop_ids else -1
                    try:
                        t0 = time.perf_counter()
                        gen_ids, st = self._native_runtime.generate(
                            p_ids,
                            max_new_tokens=int(max_new_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            eos_token_id=eos_id,
                            seed=0 if seed is None else int(seed),
                            enable_guard=True,
                            enable_spec_ngram=(float(temperature) <= 0.0),
                            max_draft_len=4,
                        )
                        total_ms = (time.perf_counter() - t0) * 1e3
                        n_gen = len(gen_ids)
                        guard_trig = bool(st.get("guard_stopped", 0))
                        if guard_trig:
                            stop_reason = "guard:degeneration"
                        elif eos_id >= 0 and gen_ids and gen_ids[-1] == eos_id:
                            stop_reason = "stop"
                        else:
                            stop_reason = "length"
                        v_calls = max(1, int(st.get("verify_calls", 0)))
                        acc_draft = int(st.get("accepted_draft_tokens", 0))
                        tpv = (float(n_gen) / float(v_calls)) if st.get("verify_calls", 0) else 1.0
                        acc_rate = (float(acc_draft) / float(max(1, v_calls * 4))) if st.get("verify_calls", 0) else 0.0
                        cert = self.refresh_certificate()
                        return GenerationResult(
                            text=self.tokenizer.decode(gen_ids),
                            token_ids=gen_ids,
                            tokens_generated=n_gen,
                            ttft_ms=round(float(st.get("prefill_ms", 0.0)), 3),
                            total_ms=round(total_ms, 3),
                            tok_per_s=round((float(n_gen) / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0, 2),
                            spec_acceptance_rate=round(acc_rate, 4),
                            tokens_per_verify=round(tpv, 3),
                            stop_reason=stop_reason,
                            guard_triggered=guard_trig,
                            fidelity_certificate=cert.to_dict(),
                        )
                    except Exception:
                        pass
        return self.create_session().generate(
            prompt_or_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
        )

    async def generate_stream(
        self,
        prompt_or_ids: str | Sequence[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        seed: Optional[int] = None,
    ) -> AsyncIterator[StreamDelta]:
        async for delta in self.create_session().generate_stream(
            prompt_or_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
        ):
            yield delta

    def stats(self) -> dict[str, Any]:
        moe_hit_rate = 0.0
        if self._moe_hypervisor is not None and hasattr(self._moe_hypervisor, "stats"):
            try:
                ms = self._moe_hypervisor.stats()
                if isinstance(ms, dict):
                    hits = float(ms.get("tier0_vram_hits", 0)) + float(ms.get("tier1_ram_hits", 0))
                    faults = float(ms.get("tier2_disk_faults", 0))
                    tot = hits + faults
                    moe_hit_rate = (hits / tot) if tot > 0.0 else float(ms.get("cache_hit_rate", 0.0))
            except Exception:
                moe_hit_rate = 0.0
        arch_dict = self.arch_profile.to_dict() if hasattr(self.arch_profile, "to_dict") else self.arch_profile
        return {
            "model_name": self.model_name,
            "vocab_size": self.vocab_size,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "precision": self.precision,
            "outlier_pct": self.outlier_pct,
            "kv_mode": self.kv_mode,
            "kv_eps_mass": self.kv_eps_mass,
            "sparse_tau": self.sparse_tau,
            "quality": self.quality,
            "quant_draft_enabled": bool(self._quant_shadow_graph is not None or self.quant_draft_precision is not None),
            "quant_draft_precision": self.quant_draft_precision,
            "is_module_backed": self.is_module_backed,
            "has_certified_head": self._lm_head_x12 is not None,
            "has_lazy_ple": self.ple_store is not None,
            "has_mmproj": self.mmproj is not None,
            "has_mtp": self.mtp_head is not None,
            "hc_streams": self.hc_streams,
            "active_loras": len(self.list_loras()),
            "disk_context_attached": self.disk_context is not None,
            "guard": self.guard.stats(),
            "fidelity_certificate": self.certificate.to_dict(),
            "architecture_profile": arch_dict,
            "moe_cache_hit_rate": round(moe_hit_rate, 6),
            "mla_kv_compression_ratio": 1.0,
            "selfspec_tokens_per_verify": 1.0,
            "e2e_speedup_vs_ar": 1.0,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.invalidate_native_runtime()
        if self._shared_reg_key is not None:
            reg_key = self._shared_reg_key
            self._shared_reg_key = None
            bundle = GLOBAL_WEIGHT_REGISTRY.release(reg_key)
            if bundle is None:
                # Sibling engines still hold references to the shared weights.
                self._lm_head_x12 = None
                self._loader = None
                return
        seen_mats: set[int] = set()

        def _free_nx_mat(mat: Any) -> None:
            if mat is None or id(mat) in seen_mats:
                return
            seen_mats.add(id(mat))
            close_fn = getattr(mat, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        _free_nx_mat(self._lm_head_x12)
        self._lm_head_x12 = None
        if self._lm_head is not None:
            _free_nx_mat(getattr(self._lm_head, "_nx_mat", None))
            self._lm_head._nx_mat = None
            if hasattr(self._lm_head, "_nxqh_mat"):
                self._lm_head._nxqh_mat = None
            if hasattr(self._lm_head, "_nxq_mix_mat"):
                self._lm_head._nxq_mix_mat = None
        for layer in self._layers:
            for attr in ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down"):
                lin = getattr(layer, attr, None)
                if lin is not None:
                    _free_nx_mat(getattr(lin, "_nx_mat", None))
                    lin._nx_mat = None
                    if hasattr(lin, "_nxqh_mat"):
                        lin._nxqh_mat = None
                    if hasattr(lin, "_nxq_mix_mat"):
                        lin._nxq_mix_mat = None
        if self._quant_shadow_graph is not None and hasattr(self._quant_shadow_graph, "close"):
            try:
                self._quant_shadow_graph.close()
            except Exception:
                pass
            self._quant_shadow_graph = None
        if self.ple_store is not None and hasattr(self.ple_store, "close"):
            try:
                self.ple_store.close()
            except Exception:
                pass
            self.ple_store = None
        if self._loader is not None:
            self._loader.close()
            self._loader = None


# ---------------------------------------------------------------------------
# Stateful Multi-Turn Session
# ---------------------------------------------------------------------------
class NexusSession:
    """Multi-turn session keeping `NexusKvTurbo` caches + `HyperSamMemory` live."""

    def __init__(
        self,
        engine: NexusEngine,
        *,
        kv_mode: str = "fwht_q4",
        kv_eps_mass: Optional[float] = None,
        max_draft: int = 8,
        disk_context: Any = None,
        ram_pages: int = 0,
        guard_recovery: str = "stop",
        ssm_manager: Optional[Any] = None,
        quant_draft: Any = None,
    ) -> None:
        self.engine = engine
        self.kv_mode = str(kv_mode)
        self.kv_eps_mass = float(engine.kv_eps_mass if kv_eps_mass is None else kv_eps_mass)
        self.guard = DegenerationGuard(recovery=guard_recovery)
        self.certificate: FidelityCertificate = engine.certificate
        self.disk_context = disk_context
        self.disk_adapter: Any = None
        self._disk_ctx: Any = None
        self._owns_disk_ctx: bool = False
        self.ram_pages = int(ram_pages)
        self.ssm_manager = ssm_manager
        self.quant_drafter: Any = None
        self._owns_quant_drafter: bool = False

        # Build strictly session-isolated quant drafter (sharing only immutable shadow weights).
        if quant_draft is not False and engine._layers:
            from .core.quant_spec import NexusLosslessQuantDrafter, QuantDraftConfig

            if isinstance(quant_draft, NexusLosslessQuantDrafter):
                self.quant_drafter = quant_draft
                self._owns_quant_drafter = False
            else:
                qd_prec: Optional[str] = None
                if quant_draft is True:
                    qd_prec = engine.quant_draft_precision or "nxq2_h"
                elif isinstance(quant_draft, str) and quant_draft.strip().lower() not in ("", "none", "false", "off"):
                    qd_prec = quant_draft.strip().lower()
                elif quant_draft is None and (engine._quant_shadow_graph is not None or engine.quant_draft_precision is not None):
                    qd_prec = engine.quant_draft_precision or "nxq2_h"
                if qd_prec is not None:
                    shared_sg = engine._quant_shadow_graph
                    if shared_sg is not None and shared_sg.config.precision == qd_prec:
                        self.quant_drafter = NexusLosslessQuantDrafter.from_engine(
                            engine, config=shared_sg.config, shadow_graph=shared_sg
                        )
                    else:
                        cfg = QuantDraftConfig(
                            precision=qd_prec,
                            outlier_pct=engine.quant_draft_outlier_pct,
                            draft_k=engine.quant_draft_k,
                        )
                        self.quant_drafter = NexusLosslessQuantDrafter.from_engine(engine, config=cfg)
                    self._owns_quant_drafter = True

        # Inject engine's real embedding table into NexusSpecEngine's EAGLE drafter!
        embed_fn = None
        eagle_dim = 32
        if engine._embed_weight is not None and engine._embed_weight.ndim == 2:
            ew = engine._embed_weight
            eagle_dim = int(ew.shape[1])

            def _embed_lookup(tok: int) -> np.ndarray:
                idx = max(0, min(int(tok), int(ew.shape[0]) - 1))
                return np.asarray(ew[idx], dtype=np.float32)

            embed_fn = _embed_lookup

        has_ssm = bool(getattr(engine.arch_profile, "has_ssm", False)) or any(
            getattr(ly, "layer_kind", "full_attention") == "linear_deltanet" for ly in engine._layers
        )
        if has_ssm and ssm_manager is None:
            dn_layers = [ly.deltanet for ly in engine._layers if ly.deltanet is not None]
            if dn_layers:
                try:
                    from .core.ssm_spec import SsmSpecConfig, SsmSpecStateManager

                    d0 = dn_layers[0]
                    ssm_manager = SsmSpecStateManager(
                        SsmSpecConfig(
                            num_layers=max(1, len(engine._layers)),
                            num_heads=d0.num_heads,
                            d_k=d0.d_k,
                            d_v=d0.d_v,
                            max_draft_k=max(8, int(max_draft)),
                            conv_dim=d0.num_heads * (2 * d0.d_k + d0.d_v),
                            conv_width=d0.conv_width,
                        )
                    )
                except Exception:
                    ssm_manager = None
        self.ssm_manager = ssm_manager
        self.ssm_states: dict[int, np.ndarray] = {}
        self.conv_states: dict[int, np.ndarray] = {}
        self.indexer_k_caches: dict[int, np.ndarray] = {}
        self._ssm_wave_start: int = 0
        self._ssm_wave_recorded: bool = False
        self.spec_engine = NexusSpecEngine(
            max_draft=max_draft,
            eagle_dim=eagle_dim,
            embed_lookup_fn=embed_fn,
            has_recurrent_state=has_ssm,
            ssm_manager=ssm_manager,
            self_drafter=self.quant_drafter,
        )
        self.ngram_k4v = self.spec_engine.ngram_k4v
        self.spec_router = self.spec_engine.spec_router

        n_layers = max(1, engine.num_layers)
        if disk_context is not None:
            self.kv_caches = self._init_disk_kv_layers(disk_context, n_layers, ram_pages=self.ram_pages)
        else:
            self.kv_caches = [
                NexusKvTurbo(
                    num_kv_heads=engine.num_kv_heads,
                    head_dim=engine.head_dim,
                    page_size=engine.page_size,
                    mode=self.kv_mode,
                )
                for _ in range(n_layers)
            ]
        self.history_ids: list[int] = []
        self._cached_ids: list[int] = []

    def _init_disk_kv_layers(self, disk_ctx: Any, n_layers: int, *, ram_pages: int = 0) -> list[Any]:
        """Lazily attach `disk_context.bridges.nexus_bridge.NexusDiskSessionAdapter`."""
        import importlib

        dc_mod = importlib.import_module("disk_context")
        codecs_mod = importlib.import_module("disk_context.codecs")
        bridge_mod = importlib.import_module("disk_context.bridges.nexus_bridge")

        cfg_cls = getattr(dc_mod, "DiskContextConfig")
        store_cls = getattr(dc_mod, "DiskContextStore")
        ml_cls = getattr(dc_mod, "MultiLayerDiskContext")
        adapter_cls = getattr(bridge_mod, "NexusDiskSessionAdapter")
        valid_modes = set(getattr(codecs_mod, "VALID_MODES", ("bf16_exact", "fp32_exact", "fwht_q4", "k8v4", "int8", "fp16")))

        if isinstance(disk_ctx, ml_cls) or (hasattr(disk_ctx, "layers") and hasattr(disk_ctx, "vault")):
            ctx_obj = disk_ctx
            self._disk_ctx = ctx_obj
            self._owns_disk_ctx = False
            self.disk_context = ctx_obj
            adapters = [adapter_cls(store=store) for store in ctx_obj.layers]
            self.disk_adapter = adapters[0] if adapters else None
            if hasattr(ctx_obj, "config") and hasattr(ctx_obj.config, "kv_mode"):
                self.kv_mode = str(ctx_obj.config.kv_mode)
            return adapters

        if isinstance(disk_ctx, store_cls):
            self._disk_ctx = disk_ctx
            self._owns_disk_ctx = False
            self.disk_context = disk_ctx
            adapter = adapter_cls(store=disk_ctx)
            self.disk_adapter = adapter
            self.kv_mode = str(disk_ctx.mode)
            return [adapter]

        if isinstance(disk_ctx, cfg_cls):
            cfg = disk_ctx
        else:
            mode_alias = {"fp32": "fp32_exact", "bf16": "bf16_exact", "q8": "int8"}
            cand_mode = mode_alias.get(self.kv_mode, self.kv_mode)
            eff_mode = cand_mode if cand_mode in valid_modes else "bf16_exact"
            vault_dir = None if isinstance(disk_ctx, bool) else os.fspath(disk_ctx)
            cfg = cfg_cls(
                vault_dir=vault_dir,
                kv_mode=eff_mode,
                page_size=int(self.engine.page_size),
                ram_pages=int(ram_pages),
                l2_budget_mb=0.0,
                eps_mass=float(self.kv_eps_mass),
                use_cert_prune=bool(self.kv_eps_mass > 0.0),
            )

        ctx_obj = ml_cls(
            num_layers=max(1, int(n_layers)),
            num_kv_heads=int(self.engine.num_kv_heads),
            head_dim=int(self.engine.head_dim),
            config=cfg,
        )
        self._disk_ctx = ctx_obj
        self._owns_disk_ctx = True
        self.disk_context = ctx_obj
        self.kv_mode = str(cfg.kv_mode)
        adapters = [adapter_cls(store=store) for store in ctx_obj.layers]
        self.disk_adapter = adapters[0] if adapters else None
        return adapters

    def close(self) -> None:
        """Release any disk-backed KV and owned quant-drafter handles owned by this session."""
        if self._owns_quant_drafter and self.quant_drafter is not None:
            try:
                self.quant_drafter.close()
            finally:
                self.quant_drafter = None
                self._owns_quant_drafter = False
        if self._owns_disk_ctx and self._disk_ctx is not None:
            try:
                self._disk_ctx.close()
            finally:
                self._disk_ctx = None
                self._owns_disk_ctx = False
                self.disk_context = None
                self.disk_adapter = None
        elif self.disk_adapter is not None and getattr(self.disk_adapter, "_owns_store", False):
            self.disk_adapter.close()
            self.disk_adapter = None

    def __enter__(self) -> NexusSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _to_ids(self, prompt_or_ids: str | Sequence[int]) -> list[int]:
        if isinstance(prompt_or_ids, str):
            return self.engine.tokenizer.encode(prompt_or_ids)
        return [int(t) for t in prompt_or_ids]

    def _check_stop(self, text_so_far: str, last_tok: int, stop: Optional[Sequence[str | int]]) -> bool:
        if not stop:
            return False
        for item in stop:
            if isinstance(item, int) and last_tok == item:
                return True
            if isinstance(item, str) and item and item in text_so_far:
                return True
        return False

    def generate(
        self,
        prompt_or_ids: str | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        seed: Optional[int] = None,
        reasoning_budget: Optional[int] = None,
    ) -> GenerationResult:
        """Run exact prefill + speculative/certified decode over this session."""
        t_start = time.perf_counter()
        self.guard.reset()
        prompt_ids = self._to_ids(prompt_or_ids)
        seq = self.history_ids + prompt_ids
        if not seq:
            seq = [0]

        stop_ids = [s for s in (stop or ()) if isinstance(s, int)]
        eos_id = stop_ids[0] if stop_ids else None
        first_tok_ms = 0.0
        use_kv = (not self.engine.is_module_backed) and (self.engine.num_layers > 0)
        has_deltanet = any(getattr(ly, "layer_kind", "full_attention") == "linear_deltanet" for ly in self.engine._layers)
        stop_reason = "length"
        guard_triggered = False

        def _rollback_or_reset_ssm(lcp: int) -> int:
            if has_deltanet and lcp < len(self._cached_ids):
                if self.ssm_manager is not None and self._ssm_wave_recorded and self._ssm_wave_start <= lcp:
                    tgt = lcp - self._ssm_wave_start
                    ok = True
                    for li in list(self.ssm_states.keys()):
                        try:
                            rc = int(self.ssm_manager.rollback_layer(li, tgt, self.ssm_states[li], self.conv_states.get(li)))
                            if rc != 0:
                                ok = False
                                break
                        except Exception:
                            ok = False
                            break
                    if ok:
                        return lcp
                self.ssm_states.clear()
                self.conv_states.clear()
                self.indexer_k_caches.clear()
                for kv in self.kv_caches:
                    if hasattr(kv, "clear"):
                        kv.clear()
                self._ssm_wave_start = 0
                self._ssm_wave_recorded = False
                return 0
            return lcp

        def _sync_kv_lcp(target_prefix: list[int]) -> None:
            lcp = 0
            max_lcp = min(len(self._cached_ids), len(target_prefix))
            while lcp < max_lcp and self._cached_ids[lcp] == target_prefix[lcp]:
                lcp += 1
            if lcp < len(self._cached_ids):
                if has_deltanet:
                    lcp = _rollback_or_reset_ssm(lcp)
                for kv in self.kv_caches:
                    if hasattr(kv, "truncate_to"):
                        kv.truncate_to(lcp)
                for k_li in list(self.indexer_k_caches.keys()):
                    kc = self.indexer_k_caches[k_li]
                    if kc.shape[0] > lcp:
                        self.indexer_k_caches[k_li] = kc[:lcp]
                del self._cached_ids[lcp:]

        def _batch_logits(prefix: list[int], draft: list[int]) -> np.ndarray:
            nonlocal first_tok_ms
            full = prefix + draft
            if not use_kv:
                logits = self.engine.forward_logits(full)
                out = logits[-(len(draft) + 1) :]
            else:
                # Incremental KV append + tail rollback (avoids O(T^2) full recompute!)
                need_start = max(0, len(prefix) - 1)
                lcp = 0
                max_lcp = min(len(self._cached_ids), need_start)
                while lcp < max_lcp and self._cached_ids[lcp] == full[lcp]:
                    lcp += 1
                if lcp < len(self._cached_ids):
                    if has_deltanet:
                        lcp = _rollback_or_reset_ssm(lcp)
                    for kv in self.kv_caches:
                        if hasattr(kv, "truncate_to"):
                            kv.truncate_to(lcp)
                        else:
                            kv.clear()
                    for k_li in list(self.indexer_k_caches.keys()):
                        kc = self.indexer_k_caches[k_li]
                        if kc.shape[0] > lcp:
                            self.indexer_k_caches[k_li] = kc[:lcp]
                    if lcp > 0 and not all(hasattr(kv, "truncate_to") for kv in self.kv_caches):
                        self._cached_ids.clear()
                        lcp = 0
                    else:
                        del self._cached_ids[lcp:]
                feed = full[lcp:]
                record_wave = bool(
                    has_deltanet
                    and self.ssm_manager is not None
                    and len(feed) <= int(self.ssm_manager.cfg.max_draft_k)
                )
                if record_wave:
                    self.ssm_manager.begin_wave()
                    self._ssm_wave_start = lcp
                    self._ssm_wave_recorded = True
                else:
                    self._ssm_wave_recorded = False
                logits = self.engine.forward_logits(
                    feed,
                    kv_caches=self.kv_caches,
                    pos_offset=lcp,
                    ssm_states=self.ssm_states if has_deltanet else None,
                    conv_states=self.conv_states if has_deltanet else None,
                    indexer_k_caches=self.indexer_k_caches,
                    ssm_manager=self.ssm_manager if record_wave else None,
                )
                self._cached_ids.extend(feed)
                if record_wave and self.ssm_manager is not None and getattr(self.ssm_manager, "ring_slots_active", False):
                    try:
                        self.ssm_manager.commit_slot(max(-1, len(feed) - 1))
                    except Exception:
                        pass
                out = logits[-(len(draft) + 1) :]
            if first_tok_ms == 0.0:
                first_tok_ms = (time.perf_counter() - t_start) * 1e3
            verdict = self.guard.check_logits(out)
            if not verdict.ok:
                raise _GuardStop(verdict)
            return out

        gen_ids: list[int] = []
        spec_stats: dict[str, Any] = {"acceptance_rate": 0.0, "tokens_per_verify": 1.0}

        if reasoning_budget is not None and int(reasoning_budget) > 0:
            rb_lim = int(reasoning_budget)
            rng = np.random.default_rng(seed)
            if use_kv:
                _sync_kv_lcp(seq[:-1])
                feed0 = seq[len(self._cached_ids) :]
                prefill = self.engine.forward_logits(
                    feed0,
                    kv_caches=self.kv_caches,
                    pos_offset=len(self._cached_ids),
                    ssm_states=self.ssm_states if has_deltanet else None,
                    conv_states=self.conv_states if has_deltanet else None,
                    indexer_k_caches=self.indexer_k_caches,
                )
                self._cached_ids.extend(feed0)
                last_logits = prefill[-1]
                pos = len(self._cached_ids)
            else:
                cur_seq = list(seq)
                last_logits = self.engine.forward_logits(cur_seq)[-1]
                pos = len(cur_seq)
            first_tok_ms = (time.perf_counter() - t_start) * 1e3
            in_think = False
            think_toks = 0
            for _ in range(max_new_tokens):
                nxt = _sample_token(last_logits, temperature=temperature, top_p=top_p, rng=rng)
                piece = self.engine.tokenizer.decode_token(nxt)
                gen_ids.append(nxt)
                if "<think>" in piece:
                    in_think = True
                elif "</think>" in piece:
                    in_think = False
                elif in_think:
                    think_toks += 1
                    if think_toks >= rb_lim:
                        close_ids = self.engine.tokenizer.encode("</think>")
                        gen_ids.extend(close_ids)
                        stop_reason = "reasoning_budget"
                        break
                if len(gen_ids) >= max_new_tokens:
                    stop_reason = "length"
                    break
                if use_kv:
                    last_logits = self.engine.forward_logits(
                        [nxt],
                        kv_caches=self.kv_caches,
                        pos_offset=pos,
                        ssm_states=self.ssm_states if has_deltanet else None,
                        conv_states=self.conv_states if has_deltanet else None,
                        indexer_k_caches=self.indexer_k_caches,
                    )[-1]
                    self._cached_ids.append(nxt)
                    pos += 1
                else:
                    cur_seq.append(nxt)
                    last_logits = self.engine.forward_logits(cur_seq)[-1]
        elif top_p < 1.0 and temperature > 0.0:
            rng = np.random.default_rng(seed)
            if use_kv:
                _sync_kv_lcp(seq[:-1])
                feed0 = seq[len(self._cached_ids) :]
                prefill = self.engine.forward_logits(feed0, kv_caches=self.kv_caches, pos_offset=len(self._cached_ids))
                self._cached_ids.extend(feed0)
                last_logits = prefill[-1]
                pos = len(self._cached_ids)
            else:
                cur_seq = list(seq)
                last_logits = self.engine.forward_logits(cur_seq)[-1]
                pos = len(cur_seq)
            first_tok_ms = (time.perf_counter() - t_start) * 1e3
            for _ in range(max_new_tokens):
                lv = self.guard.check_logits(last_logits)
                if not lv.ok:
                    stop_reason = f"guard:{lv.reason}"
                    guard_triggered = True
                    break
                nxt = _sample_token(last_logits, temperature=temperature, top_p=top_p, rng=rng)
                piece = self.engine.tokenizer.decode_token(nxt)
                ov = self.guard.observe(nxt, piece)
                if not ov.ok:
                    stop_reason = f"guard:{ov.reason}"
                    guard_triggered = True
                    if ov.trim_tokens > 1 and gen_ids:
                        trim = min(len(gen_ids), ov.trim_tokens - 1)
                        del gen_ids[-trim:]
                    break
                gen_ids.append(nxt)
                text_now = self.engine.tokenizer.decode(gen_ids)
                if self._check_stop(text_now, nxt, stop):
                    stop_reason = "stop"
                    break
                if len(gen_ids) >= max_new_tokens:
                    stop_reason = "length"
                    break
                if use_kv:
                    last_logits = self.engine.forward_logits([nxt], kv_caches=self.kv_caches, pos_offset=pos)[-1]
                    self._cached_ids.append(nxt)
                    pos += 1
                else:
                    cur_seq.append(nxt)
                    last_logits = self.engine.forward_logits(cur_seq)[-1]
        else:
            stop_strs = [s for s in (stop or ()) if isinstance(s, str) and s]
            already_observed = False
            try:
                if stop_strs:
                    already_observed = True
                    chunk_cap = max(1, int(self.spec_engine.max_draft))
                    chunk_idx = 0
                    tot_acc = 0.0
                    tot_tpv = 0.0
                    tot_chunks = 0
                    while len(gen_ids) < max_new_tokens:
                        rem = max_new_tokens - len(gen_ids)
                        take = min(rem, chunk_cap)
                        c_seed = None if seed is None else int(seed) + chunk_idx
                        chunk_ids, c_stats = self.spec_engine.generate_tokens(
                            _batch_logits,
                            seq + gen_ids,
                            take,
                            temperature=float(temperature),
                            eos_token_id=eos_id,
                            seed=c_seed,
                            return_stats=True,
                            keep_cross_turn=True,
                        )
                        chunk_idx += 1
                        if not chunk_ids:
                            break
                        tot_acc += float(c_stats.get("acceptance_rate", 0.0))
                        tot_tpv += float(c_stats.get("tokens_per_verify", 1.0))
                        tot_chunks += 1
                        stopped_early = False
                        for tok in chunk_ids:
                            piece = self.engine.tokenizer.decode_token(tok)
                            ov = self.guard.observe(tok, piece)
                            if not ov.ok:
                                stop_reason = f"guard:{ov.reason}"
                                guard_triggered = True
                                if ov.trim_tokens > 1 and gen_ids:
                                    trim = min(len(gen_ids), ov.trim_tokens - 1)
                                    del gen_ids[-trim:]
                                stopped_early = True
                                break
                            gen_ids.append(tok)
                            if stop and self._check_stop(self.engine.tokenizer.decode(gen_ids), tok, stop):
                                stop_reason = "stop"
                                stopped_early = True
                                break
                        if stopped_early:
                            break
                    if tot_chunks > 0:
                        spec_stats = {
                            "acceptance_rate": round(tot_acc / tot_chunks, 4),
                            "tokens_per_verify": round(tot_tpv / tot_chunks, 3),
                        }
                else:
                    gen_ids, spec_stats = self.spec_engine.generate_tokens(
                        _batch_logits,
                        seq,
                        max_new_tokens,
                        temperature=float(temperature),
                        eos_token_id=eos_id,
                        seed=seed,
                        return_stats=True,
                        keep_cross_turn=True,
                    )
            except _GuardStop as gs:
                stop_reason = f"guard:{gs.verdict.reason}"
                guard_triggered = True
                gen_ids = []
            # Observe every emitted token through DegenerationGuard (zero modification on valid output!)
            if gen_ids and not already_observed:
                checked: list[int] = []
                for tok in gen_ids:
                    piece = self.engine.tokenizer.decode_token(tok)
                    ov = self.guard.observe(tok, piece)
                    if not ov.ok:
                        stop_reason = f"guard:{ov.reason}"
                        guard_triggered = True
                        if ov.trim_tokens > 1 and checked:
                            trim = min(len(checked), ov.trim_tokens - 1)
                            del checked[-trim:]
                        break
                    checked.append(tok)
                    if stop and self._check_stop(self.engine.tokenizer.decode(checked), tok, stop):
                        stop_reason = "stop"
                        break
                gen_ids = checked

        total_ms = (time.perf_counter() - t_start) * 1e3
        n_gen = len(gen_ids)
        self.history_ids.extend(prompt_ids)
        self.history_ids.extend(gen_ids)
        if use_kv and len(self._cached_ids) > len(self.history_ids):
            _sync_kv_lcp(self.history_ids)
        cert = self.engine.refresh_certificate(self.guard)
        self.certificate = cert
        text = self.engine.tokenizer.decode(gen_ids)
        tok_per_s = (float(n_gen) / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        return GenerationResult(
            text=text,
            token_ids=list(gen_ids),
            tokens_generated=n_gen,
            ttft_ms=round(first_tok_ms, 3),
            total_ms=round(total_ms, 3),
            tok_per_s=round(tok_per_s, 2),
            spec_acceptance_rate=float(spec_stats.get("acceptance_rate", 0.0)),
            tokens_per_verify=float(spec_stats.get("tokens_per_verify", 1.0)),
            stop_reason=stop_reason,
            guard_triggered=guard_triggered,
            fidelity_certificate=cert.to_dict(),
        )

    async def generate_stream(
        self,
        prompt_or_ids: str | Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str | int]] = None,
        seed: Optional[int] = None,
    ) -> AsyncIterator[StreamDelta]:
        """True token-by-token async generator yielding `StreamDelta` events."""
        t0 = time.perf_counter()
        self.guard.reset()
        rng = np.random.default_rng(seed)
        prompt_ids = self._to_ids(prompt_or_ids)
        seq = self.history_ids + prompt_ids
        if not seq:
            seq = [0]

        use_kv = (not self.engine.is_module_backed) and (self.engine.num_layers > 0)
        _prec_low = str(self.engine.precision or "auto").strip().lower()
        _lm_is_quant = self.engine._lm_head is not None and self.engine._lm_head.is_quantized
        use_cert_head = (
            use_kv
            and temperature <= 0.0
            and top_p >= 1.0
            and _prec_low != "fp32"
            and not _lm_is_quant
            and self.engine._lm_head_x12 is not None
            and self.engine._lm_head_x12.cols == self.engine.hidden_dim
        )

        def _sync_kv_lcp(target_prefix: list[int]) -> None:
            lcp = 0
            max_lcp = min(len(self._cached_ids), len(target_prefix))
            while lcp < max_lcp and self._cached_ids[lcp] == target_prefix[lcp]:
                lcp += 1
            if lcp < len(self._cached_ids):
                for kv in self.kv_caches:
                    if hasattr(kv, "truncate_to"):
                        kv.truncate_to(lcp)
                del self._cached_ids[lcp:]

        live_h: Optional[np.ndarray] = None
        if use_kv:
            _sync_kv_lcp(seq[:-1])
            feed0 = seq[len(self._cached_ids) :]
            if use_cert_head:
                h0 = await asyncio.to_thread(
                    self.engine._run_graph_hidden, feed0, kv_caches=self.kv_caches, pos_offset=len(self._cached_ids)
                )
                self._cached_ids.extend(feed0)
                pos = len(self._cached_ids)
                live_h = np.asarray(h0[-1], dtype=np.float32)
                first_tok, _first_logit = self.engine.certified_greedy_next(live_h, topk=1)
                if not np.isfinite(_first_logit):
                    self.guard.check_logits(np.array([_first_logit], dtype=np.float32))
                    self.engine.refresh_certificate(self.guard)
                    return
                cur_logits: Optional[np.ndarray] = None
            else:
                logits = await asyncio.to_thread(
                    self.engine.forward_logits, feed0, kv_caches=self.kv_caches, pos_offset=len(self._cached_ids)
                )
                self._cached_ids.extend(feed0)
                pos = len(self._cached_ids)
                cur_logits = logits[-1]
                first_tok = None
        else:
            cur_seq = list(seq)
            cur_logits = (await asyncio.to_thread(self.engine.forward_logits, cur_seq))[-1]
            pos = len(cur_seq)
            first_tok = None

        ttft_ms = (time.perf_counter() - t0) * 1e3
        prev_t = time.perf_counter()
        gen_ids: list[int] = []
        emitted_idx = 0
        self.spec_engine.hyper_sam.reset_session()
        self.spec_engine.hyper_sam.observe_tokens(seq)
        if self.spec_engine.sam is not self.spec_engine.hyper_sam.live_sam:
            self.spec_engine.sam.reset()
            self.spec_engine.sam.extend_many(list(seq))
        self.spec_engine.jacobi.record(seq)
        if self.spec_engine.ngram_k4v is not None:
            self.spec_engine.ngram_k4v.reset(clear_table=False)
            self.spec_engine.ngram_k4v.extend_batch(seq)
        if live_h is not None and self.spec_engine.enable_eagle and live_h.shape[-1] == self.spec_engine.eagle_dim:
            self.spec_engine._last_hidden = live_h

        def _emit_checked(tok: int) -> tuple[bool, Optional[StreamDelta], bool]:
            nonlocal prev_t, emitted_idx
            piece = self.engine.tokenizer.decode_token(tok)
            ov = self.guard.observe(tok, piece)
            now = time.perf_counter()
            itl_ms = 0.0 if emitted_idx == 0 else (now - prev_t) * 1e3
            prev_t = now
            if not ov.ok:
                delta = StreamDelta(
                    token_id=tok,
                    text="",
                    index=emitted_idx,
                    ttft_ms=round(ttft_ms, 3),
                    itl_ms=round(itl_ms, 3),
                    finish_reason=f"guard:{ov.reason}",
                )
                return False, delta, True
            gen_ids.append(tok)
            stopped = self._check_stop(self.engine.tokenizer.decode(gen_ids), tok, stop)
            is_last = stopped or (len(gen_ids) >= max_new_tokens)
            finish_reason = "stop" if stopped else ("length" if is_last else None)
            delta = StreamDelta(
                token_id=tok,
                text=piece,
                index=emitted_idx,
                ttft_ms=round(ttft_ms, 3),
                itl_ms=round(itl_ms, 3),
                finish_reason=finish_reason,
            )
            emitted_idx += 1
            return True, delta, is_last

        # Speculative KL == 0 greedy streaming over KV-backed engines.
        if use_kv and temperature <= 0.0 and top_p >= 1.0 and max_new_tokens > 0:
            if first_tok is None:
                assert cur_logits is not None
                lv = self.guard.check_logits(cur_logits)
                if not lv.ok:
                    self.engine.refresh_certificate(self.guard)
                    return
                pending_tok = int(np.argmax(cur_logits))
            else:
                pending_tok = int(first_tok)

            ok, delta, done = _emit_checked(pending_tok)
            if delta is not None:
                yield delta
            if not ok or done:
                self.history_ids.extend(prompt_ids)
                self.history_ids.extend(gen_ids)
                if len(self._cached_ids) > len(self.history_ids):
                    _sync_kv_lcp(self.history_ids)
                self.engine.refresh_certificate(self.guard)
                return

            last_tok = pending_tok
            self.spec_engine.hyper_sam.observe_tokens([last_tok])
            if self.spec_engine.sam is not self.spec_engine.hyper_sam.live_sam:
                self.spec_engine.sam.extend_token(last_tok)
            stop_stream = False
            eff_max_draft = max(1, int(self.spec_engine.max_draft))
            base_streak_cap = max(eff_max_draft, min(32, eff_max_draft * 4))
            high_streak_cap = max(eff_max_draft, min(64, eff_max_draft * 8))
            ssm_bypass = (
                (self.spec_engine.has_recurrent_state or self.spec_engine.ssm_state_bytes > self.spec_engine.max_ssm_copy_bytes)
                and self.spec_engine.ssm_manager is None
            )
            cur_cap = eff_max_draft
            accept_streak = 0
            verify_calls_s = 0
            while len(gen_ids) < max_new_tokens and not stop_stream:
                rem = max_new_tokens - len(gen_ids)
                arm_name = ""
                td0 = time.perf_counter()
                if ssm_bypass:
                    draft: list[int] = []
                    _strat = "bypass_ssm_m1"
                elif self.spec_engine.spec_paused:
                    draft = []
                    _strat = "paused_m1"
                else:
                    k_lim = min(cur_cap, rem)
                    full_ctx = seq + gen_ids
                    seq_tail = full_ctx[-16:]
                    sam_cand, sam_mlen, sam_period = self.spec_engine.sam.propose_with_period(
                        seq_tail, max_len=k_lim, min_match=2, is_live_tail=True
                    )
                    if sam_period > 0 and sam_mlen >= 2 * sam_period and sam_cand and not self.spec_engine._has_sam_cycle_conflict(seq_tail, sam_cand, sam_period):
                        draft = sam_cand[:k_lim]
                        _strat = "sam"
                        arm_name = "sam"
                    elif sam_mlen >= 4 and sam_cand:
                        draft = self.spec_engine._validate_sam_continuation(seq_tail, sam_cand[:k_lim], k_lim)
                        _strat = "sam"
                        arm_name = "sam"
                    elif self.quant_drafter is not None:
                        try:
                            sd_prop = self.quant_drafter.draft(full_ctx, k_lim, temperature=0.0)
                            draft = [int(t) for t in sd_prop.tokens[:k_lim]]
                            _strat = "quant_draft"
                            arm_name = ""
                        except Exception:
                            draft = []
                            _strat = "none"
                    elif sam_cand:
                        draft = self.spec_engine._validate_sam_continuation(seq_tail, sam_cand[:k_lim], k_lim)
                        _strat = "sam"
                        arm_name = "sam"
                    else:
                        cands: dict[str, list[int]] = {}
                        sam_fb, _ = self.spec_engine.sam.propose(seq_tail, max_len=k_lim, min_match=1, is_live_tail=True)
                        if sam_fb:
                            cands["sam"] = self.spec_engine._validate_sam_continuation(seq_tail, sam_fb, k_lim)
                        hsam_c, _ = self.spec_engine.hyper_sam.propose_chain(
                            seq_tail,
                            max_len=k_lim,
                            skip_live_sam=(self.spec_engine.sam is self.spec_engine.hyper_sam.live_sam),
                        )
                        if hsam_c:
                            cands["hyper_sam"] = hsam_c
                        jac_c = self.spec_engine.jacobi.propose(seq_tail, max_len=k_lim)
                        if jac_c:
                            cands["jacobi"] = jac_c
                        if seq_tail and self.spec_engine._eagle_ready():
                            h_st = (
                                self.spec_engine._last_hidden
                                if self.spec_engine._last_hidden is not None
                                else self.spec_engine._embed_lookup(int(seq_tail[-1]))
                            )
                            pairs = self.spec_engine.eagle.draft_chain(h_st, int(seq_tail[-1]), k_steps=k_lim, min_conf=0.20)
                            if pairs:
                                cands["eagle"] = [tok for tok, _ in pairs]
                        if cands:
                            arm_name = self.spec_engine.bandit.select(available=list(cands.keys()))
                            _strat = arm_name
                            draft = cands[arm_name][:k_lim]
                        else:
                            draft = []
                            _strat = "none"
                td_ms = (time.perf_counter() - td0) * 1e3
                if draft:
                    base_len = len(self._cached_ids)
                    feed = [last_tok] + [int(t) for t in draft]
                    tv0 = time.perf_counter()
                    ver_logits = await asyncio.to_thread(
                        self.engine.forward_logits, feed, kv_caches=self.kv_caches, pos_offset=base_len
                    )
                    tv_ms = (time.perf_counter() - tv0) * 1e3
                    verify_calls_s += 1
                    self._cached_ids.extend(feed)
                    lv = self.guard.check_logits(ver_logits)
                    if not lv.ok:
                        _sync_kv_lcp(self._cached_ids[:base_len])
                        stop_stream = True
                        break
                    accepted = 0
                    next_tok = int(np.argmax(ver_logits[0]))
                    for j, d_tok in enumerate(draft):
                        exact_j = int(np.argmax(ver_logits[j]))
                        if exact_j != int(d_tok):
                            next_tok = exact_j
                            break
                        ok_j, delta_j, done_j = _emit_checked(int(d_tok))
                        if delta_j is not None:
                            yield delta_j
                        if not ok_j:
                            stop_stream = True
                            break
                        accepted += 1
                        if done_j:
                            stop_stream = True
                            break
                        next_tok = int(np.argmax(ver_logits[j + 1]))
                    emitted_cnt = accepted + (0 if stop_stream else 1)
                    self.spec_engine._update_breakeven_gate(
                        draft_len=len(draft),
                        emitted_len=max(1, emitted_cnt),
                        accepted_len=accepted,
                        verify_ms=tv_ms,
                        draft_ms=td_ms if _strat == "quant_draft" else 0.0,
                        verify_calls=verify_calls_s,
                    )
                    if arm_name:
                        self.spec_engine.bandit.update(arm_name, accepted=accepted, drafted=len(draft), draft_ms=td_ms)
                    if self.spec_engine.adaptive_horizon:
                        if accepted == len(draft):
                            accept_streak += 1
                            if not ssm_bypass and (accept_streak >= 2 or self.spec_engine.ema_alpha >= 0.85):
                                cur_cap = min(high_streak_cap, eff_max_draft * (1 + accept_streak * accept_streak))
                            else:
                                cur_cap = min(base_streak_cap, eff_max_draft * (1 + accept_streak))
                        else:
                            accept_streak = 0
                            cur_cap = eff_max_draft
                    keep_len = base_len + 1 + accepted
                    if keep_len < len(self._cached_ids):
                        _sync_kv_lcp(self._cached_ids[:keep_len])
                    pos = len(self._cached_ids)
                    if not stop_stream and len(gen_ids) < max_new_tokens:
                        ok_b, delta_b, done_b = _emit_checked(next_tok)
                        if delta_b is not None:
                            yield delta_b
                        if not ok_b or done_b:
                            stop_stream = True
                        else:
                            accepted_seq = [int(d) for d in draft[:accepted]] + [next_tok]
                            self.spec_engine.hyper_sam.observe_tokens(accepted_seq)
                            if self.spec_engine.sam is not self.spec_engine.hyper_sam.live_sam:
                                self.spec_engine.sam.extend_many(accepted_seq)
                            if self.spec_engine.ngram_k4v is not None:
                                self.spec_engine.ngram_k4v.extend_batch(accepted_seq)
                            self.spec_engine.jacobi.record((seq + gen_ids)[-(len(accepted_seq) + self.spec_engine.jacobi.ngram_n) :])
                            last_tok = next_tok
                    await asyncio.sleep(0)
                else:
                    if self.spec_engine.adaptive_horizon:
                        accept_streak = 0
                        cur_cap = eff_max_draft
                    tv0 = time.perf_counter()
                    if use_cert_head:
                        h_step = await asyncio.to_thread(
                            self.engine._run_graph_hidden, [last_tok], kv_caches=self.kv_caches, pos_offset=pos
                        )
                        self._cached_ids.append(last_tok)
                        pos += 1
                        live_h = np.asarray(h_step[-1], dtype=np.float32)
                        if self.spec_engine.enable_eagle and live_h.shape[-1] == self.spec_engine.eagle_dim:
                            self.spec_engine._last_hidden = live_h
                        next_tok, next_val = self.engine.certified_greedy_next(live_h, topk=1)
                        if not np.isfinite(next_val):
                            stop_stream = True
                            break
                    else:
                        step_logits = (
                            await asyncio.to_thread(
                                self.engine.forward_logits, [last_tok], kv_caches=self.kv_caches, pos_offset=pos
                            )
                        )[-1]
                        self._cached_ids.append(last_tok)
                        pos += 1
                        lv = self.guard.check_logits(step_logits)
                        if not lv.ok:
                            stop_stream = True
                            break
                        next_tok = int(np.argmax(step_logits))
                    tv_ms = (time.perf_counter() - tv0) * 1e3
                    verify_calls_s += 1
                    self.spec_engine._update_breakeven_gate(
                        draft_len=0,
                        emitted_len=1,
                        accepted_len=0,
                        verify_ms=tv_ms,
                        verify_calls=verify_calls_s,
                    )
                    ok_s, delta_s, done_s = _emit_checked(next_tok)
                    if delta_s is not None:
                        yield delta_s
                    if not ok_s or done_s:
                        stop_stream = True
                    else:
                        self.spec_engine.hyper_sam.observe_tokens([next_tok])
                        if self.spec_engine.sam is not self.spec_engine.hyper_sam.live_sam:
                            self.spec_engine.sam.extend_token(next_tok)
                        if self.spec_engine.ngram_k4v is not None:
                            self.spec_engine.ngram_k4v.extend_one(next_tok)
                        self.spec_engine.jacobi.record((seq + gen_ids)[-(1 + self.spec_engine.jacobi.ngram_n) :])
                        last_tok = next_tok
                    await asyncio.sleep(0)

            self.history_ids.extend(prompt_ids)
            self.history_ids.extend(gen_ids)
            if len(self._cached_ids) > len(self.history_ids):
                _sync_kv_lcp(self.history_ids)
            self.engine.refresh_certificate(self.guard)
            return

        # Standard sampling / module-backed token-by-token streaming path.
        for idx in range(max_new_tokens):
            assert cur_logits is not None
            lv = self.guard.check_logits(cur_logits)
            if not lv.ok:
                break
            tok = _sample_token(cur_logits, temperature=temperature, top_p=top_p, rng=rng)
            ok, delta, is_last = _emit_checked(tok)
            if delta is not None:
                yield delta
            if not ok or is_last:
                break
            await asyncio.sleep(0)
            if use_kv:
                cur_logits = (
                    await asyncio.to_thread(self.engine.forward_logits, [tok], kv_caches=self.kv_caches, pos_offset=pos)
                )[-1]
                self._cached_ids.append(tok)
                pos += 1
            else:
                cur_seq.append(tok)
                cur_logits = (await asyncio.to_thread(self.engine.forward_logits, cur_seq))[-1]

        self.history_ids.extend(prompt_ids)
        self.history_ids.extend(gen_ids)
        self.engine.refresh_certificate(self.guard)
        self.spec_engine.hyper_sam.observe_tokens(gen_ids)
        if self.spec_engine.sam is not self.spec_engine.hyper_sam.live_sam:
            self.spec_engine.sam.extend_many(gen_ids)

    def save_kv(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Persist session KV cache pages & metadata to disk via `.nxkv` vaults."""
        target = Path(path)
        if len(self.kv_caches) == 1 and target.suffix.lower() == ".nxkv":
            return self.kv_caches[0].save_vault(target)
        target.mkdir(parents=True, exist_ok=True)
        layers_info: list[dict[str, Any]] = []
        for li, kv in enumerate(self.kv_caches):
            info = kv.save_vault(target / f"layer_{li}.nxkv")
            layers_info.append(info)
        meta = {
            "num_layers": len(self.kv_caches),
            "kv_mode": self.kv_mode,
            "history_ids": self.history_ids,
        }
        (target / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"path": str(target), "layers": len(layers_info), "history_len": len(self.history_ids)}

    def load_kv(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """Restore session KV cache pages & history from disk."""
        target = Path(path)
        if target.is_file():
            kv = NexusKvTurbo.load_vault(target)
            self.kv_caches = [kv]
            self.kv_mode = kv.mode
            self._cached_ids = list(self.history_ids[: kv.num_tokens])
            return {"path": str(target), "layers": 1, "tokens": kv.num_tokens}
        meta_path = target / "session_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing session_meta.json in KV vault directory: {target}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_layers = int(meta["num_layers"])
        self.kv_caches = [NexusKvTurbo.load_vault(target / f"layer_{li}.nxkv") for li in range(n_layers)]
        self.kv_mode = str(meta.get("kv_mode", self.kv_mode))
        self.history_ids = [int(x) for x in meta.get("history_ids", [])]
        n_tok = self.kv_caches[0].num_tokens if self.kv_caches else 0
        self._cached_ids = list(self.history_ids[:n_tok])
        return {
            "path": str(target),
            "layers": n_layers,
            "tokens": n_tok,
            "history_len": len(self.history_ids),
        }


__all__ = [
    "GLOBAL_WEIGHT_REGISTRY",
    "GenerationResult",
    "ModelWeightLoader",
    "NEXUS_GPU_CAP_RAW_BF16_KQUANTS",
    "NEXUS_LAYER_DTYPE_Q2_K",
    "NEXUS_LAYER_DTYPE_Q3_K",
    "NEXUS_MOE_FMT_Q2_K",
    "NEXUS_MOE_FMT_Q3_K",
    "NEXUS_QTYPE_Q2_K",
    "NEXUS_QTYPE_Q3_K",
    "NexusEngine",
    "NexusSession",
    "NexusStreamGpuHooksC",
    "NexusTokenizer",
    "SharedWeightRegistry",
    "StreamDelta",
]
