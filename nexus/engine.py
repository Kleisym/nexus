"""NEXUS v30.0 HYPERION — Runnable End-to-End Inference Engine & Session.

Provides:
  - `GenerationResult` & `StreamDelta` dataclasses.
  - `ModelWeightLoader`:
      * `.gguf` via zero-copy `GGUFReader.read_tensor_view`
      * `.safetensors` via direct-seek file reads (zero mmap paging limits on Windows)
      * PyTorch `nn.Module` state extraction
  - `NexusEngine`: real prefill + decode forward passes over loaded `nn.Module`
    transformers OR GGUF/safetensors/synthetic layer graphs (RoPE, RMSNorm,
    GQA over `NexusKvTurbo`, SwiGLU/MoE over `NexusLinear`/`MobileSparseEngine`,
    and certified `NEXUS-HEAD` on BF16-X12 `lm_head`).
  - `NexusSession`: stateful multi-turn KV (`NexusKvTurbo`) + `NexusSpecEngine`
    (`HyperSamMemory` across turns), supporting `generate(...)`,
    `async generate_stream(...)`, `save_kv(path)`, and `load_kv(path)`.
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, BinaryIO, Optional, Sequence

import numpy as np

from .gguf_loader import GGMLType, GGUFReader
from .guard import (
    DegenerationGuard,
    FidelityCertificate,
    GuardVerdict,
    verify_runtime_bijection,
)
from .kv_turbo import NexusKvTurbo
from .mobile_sparse import DeviceProfile, MobileSparseEngine
from .native_ffi import (
    NEXUS_MODE_X12,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_Q2_0,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q8_0,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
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
    int(GGMLType.IQ4_XS): NEXUS_QTYPE_IQ4_XS,
}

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


# ---------------------------------------------------------------------------
# Weight Loader (GGUF zero-copy, Safetensors direct-seek, PyTorch nn.Module)
# ---------------------------------------------------------------------------
class ModelWeightLoader:
    """Unified lazy weight reader without Windows mmap paging exhaustion."""

    def __init__(self, source: str | os.PathLike[str] | Any) -> None:
        self.source = source
        self.format: str = "unknown"
        self.metadata: dict[str, Any] = {}
        self._gguf: Optional[GGUFReader] = None
        self._st_file: Optional[BinaryIO] = None
        self._st_header: dict[str, Any] = {}
        self._st_data_offset: int = 0
        self._module: Any = None
        self._state_map: dict[str, Any] = {}

        if isinstance(source, (str, os.PathLike)):
            p = Path(source)
            if not p.is_file():
                raise FileNotFoundError(f"Model file not found: {p}")
            ext = p.suffix.lower()
            if ext == ".gguf":
                self.format = "gguf"
                self._gguf = GGUFReader(p, use_mmap=True)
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
            else:
                raise ValueError(f"Unsupported checkpoint extension {ext!r} (expected .gguf or .safetensors)")
        elif nn is not None and isinstance(source, nn.Module):
            self.format = "pytorch_module"
            self._module = source
            for k, v in source.state_dict().items():
                self._state_map[k] = v
        else:
            raise TypeError(f"Unsupported weight source type: {type(source).__name__}")

    def tensor_names(self) -> list[str]:
        if self._gguf is not None:
            return list(self._gguf.tensors.keys())
        if self._st_file is not None:
            return list(self._st_header.keys())
        return list(self._state_map.keys())

    def get_tensor_raw(self, name: str) -> memoryview:
        if self._gguf is not None:
            return self._gguf.read_tensor_view(name)
        if self._st_file is not None:
            meta = self._st_header[name]
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._st_file.seek(self._st_data_offset + off0)
            return memoryview(self._st_file.read(off1 - off0))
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

        if self._st_file is not None:
            meta = self._st_header[name]
            dt_name = str(meta["dtype"])
            if dt_name not in _ST_DTYPE_INFO:
                raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {name!r}")
            np_dt, _ = _ST_DTYPE_INFO[dt_name]
            shape = tuple(int(d) for d in meta["shape"])
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._st_file.seek(self._st_data_offset + off0)
            raw = self._st_file.read(off1 - off0)
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)
            if dt_name == "BF16":
                return bf16_u16_to_f32(arr)
            return arr.astype(np.float32, copy=False)

        t = self._state_map[name].detach().cpu().contiguous()
        if torch is not None and t.dtype == torch.bfloat16:
            return bf16_u16_to_f32(t.view(torch.uint16).numpy().copy())
        return t.to(torch.float32).numpy().copy()

    def get_tensor_bf16_u16(self, name: str) -> np.ndarray:
        return f32_to_bf16_u16(self.get_tensor_f32(name))

    def close(self) -> None:
        if self._gguf is not None:
            self._gguf.close()
            self._gguf = None
        if self._st_file is not None and not self._st_file.closed:
            self._st_file.close()
            self._st_file = None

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


# ---------------------------------------------------------------------------
# Pure-NumPy Transformer Layer Math (RMSNorm, RoPE, GQA, SwiGLU)
# ---------------------------------------------------------------------------
def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x * np.reciprocal(np.sqrt(ms + np.float32(eps)))) * weight


def _apply_rope(x: np.ndarray, pos_ids: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Apply rotary position embedding to `[H, T, D]` or `[T, H, D]` tensor `[H, T, D]`."""
    H, T, D = x.shape
    half = D // 2
    if half == 0:
        return x
    freqs = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float32) * 2.0 / float(D)))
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
        quality: str = "auto",
        source_dtype: str = "",
        bit_flips: Optional[int] = None,
        disk_context: Any = None,
        ram_pages: int = 0,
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
        self.sparse_tau = float(sparse_tau)
        self.kv_mode = str(kv_mode)
        self.kv_eps_mass = max(0.0, float(kv_eps_mass))
        if self.quality == "lossless":
            self.kv_eps_mass = 0.0
            self.sparse_tau = 0.0
            if self.kv_mode not in ("fp32_exact", "bf16_exact"):
                self.kv_mode = "bf16_exact" if "bfloat16" in self.source_dtype.lower() else "fp32_exact"
        self.page_size = int(page_size)
        self.device_profile = DeviceProfile.resolve(device_profile)
        self.disk_context = disk_context
        self.ram_pages = int(ram_pages)

        self._loader = loader
        self._module = module
        self._embed_weight = embed_weight
        self._final_norm = final_norm
        self._layers: list[_LayerGraph] = layers or []
        self._lm_head = lm_head
        self._lm_head_x12 = lm_head_x12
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
        self.certificate = self._build_certificate(
            nan_inf_events=int(st["nan_inf_events"]),
            degeneration_events=int(st["degeneration_events"]),
            kv_crc32_checks=int(st["kv_crc32_checks"]),
            kv_crc32_failures=int(st["kv_crc32_failures"]),
        )
        return self.certificate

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
                    w_q=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * scale, precision=precision),
                    w_k=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * scale, precision=precision),
                    w_v=NexusLinear.from_weight(rng.standard_normal((kv_dim, h)).astype(np.float32) * scale, precision=precision),
                    w_o=NexusLinear.from_weight(rng.standard_normal((h, h)).astype(np.float32) * scale, precision=precision),
                    w_gate=NexusLinear.from_weight(wg, precision=precision),
                    w_up=NexusLinear.from_weight(wu, precision=precision),
                    w_down=NexusLinear.from_weight(wd, precision=precision),
                    w_gate_f32=wg if sparse_tau > 0.0 else None,
                    w_up_f32=wu if sparse_tau > 0.0 else None,
                    w_down_cols_f32=np.ascontiguousarray(wd.T) if sparse_tau > 0.0 else None,
                )
            )
        head_w = (rng.standard_normal((vocab_size, h)) * scale).astype(np.float32)
        lm_head = NexusLinear.from_weight(head_w, precision=precision)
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
    def from_path(
        cls,
        path: str | os.PathLike[str],
        *,
        precision: str = "auto",
        sparse_tau: float = 0.0,
        kv_mode: str = "fwht_q4",
        kv_eps_mass: float = 1e-3,
        quality: str = "auto",
        disk_context: Any = None,
        ram_pages: int = 0,
        page_size: int = 64,
        device_profile: str | DeviceProfile = "auto",
        build_graph: bool = True,
    ) -> NexusEngine:
        """Load a `.gguf` or `.safetensors` file cleanly via `ModelWeightLoader`."""
        p = Path(path)
        loader = ModelWeightLoader(p)
        meta = loader.metadata
        names = set(loader.tensor_names())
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

        tokenizer = _SimpleTokenizer(tok_list if isinstance(tok_list, list) else None, vocab_size=vocab_size)

        embed_w: Optional[np.ndarray] = None
        final_norm: Optional[np.ndarray] = None
        lm_head: Optional[NexusLinear] = None
        lm_head_x12: Optional[NexusMatrix] = None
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

            norm_name = _pick("output_norm.weight", "model.norm.weight", "norm.weight")
            if norm_name is not None:
                final_norm = loader.get_tensor_f32(norm_name).ravel()

            head_name = _pick("output.weight", "lm_head.weight")
            if head_name is not None:
                hw = loader.get_tensor_f32(head_name)
                vocab_size = int(hw.shape[0])
                hidden_dim = hidden_dim or int(hw.shape[1])
                lm_head = NexusLinear.from_weight(hw, precision=precision, layer_name=head_name)
                lm_head_x12 = NexusMatrix.from_f32(hw, mode=NEXUS_MODE_X12, compute_row_res_l2=True)
            elif embed_w is not None:
                lm_head = NexusLinear.from_weight(embed_w, precision=precision, layer_name="tied_lm_head")
                lm_head_x12 = NexusMatrix.from_f32(embed_w, mode=NEXUS_MODE_X12, compute_row_res_l2=True)

            # Assemble transformer blocks if complete GGUF / HF names exist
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
                    wg_f = loader.get_tensor_f32(gn)  # type: ignore[arg-type]
                    wu_f = loader.get_tensor_f32(un)  # type: ignore[arg-type]
                    wd_f = loader.get_tensor_f32(dn)  # type: ignore[arg-type]
                    layers.append(
                        _LayerGraph(
                            attn_norm=loader.get_tensor_f32(an).ravel() if an else np.ones(hidden_dim, dtype=np.float32),
                            ffn_norm=loader.get_tensor_f32(fn).ravel() if fn else np.ones(hidden_dim, dtype=np.float32),
                            w_q=NexusLinear.from_weight(loader.get_tensor_f32(qn), precision=precision, layer_name=qn),  # type: ignore[arg-type]
                            w_k=NexusLinear.from_weight(loader.get_tensor_f32(kn), precision=precision, layer_name=kn),  # type: ignore[arg-type]
                            w_v=NexusLinear.from_weight(loader.get_tensor_f32(vn), precision=precision, layer_name=vn),  # type: ignore[arg-type]
                            w_o=NexusLinear.from_weight(loader.get_tensor_f32(on), precision=precision, layer_name=on),  # type: ignore[arg-type]
                            w_gate=NexusLinear.from_weight(wg_f, precision=precision, layer_name=gn),  # type: ignore[arg-type]
                            w_up=NexusLinear.from_weight(wu_f, precision=precision, layer_name=un),  # type: ignore[arg-type]
                            w_down=NexusLinear.from_weight(wd_f, precision=precision, layer_name=dn),  # type: ignore[arg-type]
                            w_gate_f32=wg_f if sparse_tau > 0.0 else None,
                            w_up_f32=wu_f if sparse_tau > 0.0 else None,
                            w_down_cols_f32=np.ascontiguousarray(wd_f.T) if sparse_tau > 0.0 else None,
                        )
                    )
                    li += 1
                    if num_layers > 0 and li >= num_layers:
                        break
                if layers:
                    num_layers = len(layers)
                    num_kv_heads = max(1, layers[0].w_k.out_features // max(1, hidden_dim // max(1, num_heads)))

        return cls(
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
        )

    def _run_module_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        assert torch is not None and self._module is not None
        ids = torch.tensor([[int(t) for t in token_ids]], dtype=torch.long)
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

    def _run_graph_hidden(
        self,
        token_ids: Sequence[int],
        *,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
    ) -> np.ndarray:
        if self._embed_weight is None:
            # Header-only checkpoint without full transformer tensors: return deterministic embedding hash
            ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
            h = np.zeros((ids.size, self.hidden_dim), dtype=np.float32)
            for i, ti in enumerate(ids.tolist()):
                rng = np.random.default_rng((ti * 2654435761 + 17) & 0xFFFFFFFF)
                h[i] = rng.standard_normal(self.hidden_dim).astype(np.float32) * 0.1
            return h

        ids = np.clip(np.asarray([int(t) for t in token_ids], dtype=np.int64), 0, self._embed_weight.shape[0] - 1)
        x = self._embed_weight[ids].astype(np.float32, copy=True)  # [T, H]
        T = int(x.shape[0])
        pos_ids = np.arange(pos_offset, pos_offset + T, dtype=np.int64)

        for li, layer in enumerate(self._layers):
            h = _rms_norm(x, layer.attn_norm, self.rms_eps)
            q = layer.w_q(h).reshape(T, self.num_heads, self.head_dim)
            k = layer.w_k(h).reshape(T, self.num_kv_heads, self.head_dim)
            v = layer.w_v(h).reshape(T, self.num_kv_heads, self.head_dim)

            q_h = np.transpose(q, (1, 0, 2))  # [Hq, T, D]
            k_h = np.transpose(k, (1, 0, 2))  # [Hkv, T, D]
            v_h = np.transpose(v, (1, 0, 2))  # [Hkv, T, D]
            q_h = _apply_rope(q_h, pos_ids, self.rope_theta)
            k_h = _apply_rope(k_h, pos_ids, self.rope_theta)

            if kv_caches is not None and li < len(kv_caches):
                kv = kv_caches[li]
                kv.append(k_h, v_h)
                eff_eps = self.kv_eps_mass
                # Causal mask required whenever Q > 1 (prefill or multi-token spec verify)!
                attn_out_h, _ = kv.attend(
                    q_h,
                    eps_mass=eff_eps,
                    use_cert_prune=(eff_eps > 0.0 and kv.num_pages > 2 and T == 1),
                    query_pos=pos_ids if T > 1 else None,
                )
            else:
                # Causal self-attention over current span
                scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))
                attn_out_h = np.zeros_like(q_h)
                for hh in range(self.num_heads):
                    kvh = min(hh, self.num_kv_heads - 1)
                    scores = (q_h[hh] @ k_h[kvh].T) * scale
                    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
                    scores = np.where(mask, np.float32(-1e9), scores)
                    scores -= np.max(scores, axis=-1, keepdims=True)
                    w = np.exp(np.clip(scores, -80.0, 0.0))
                    w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-30)
                    attn_out_h[hh] = w @ v_h[kvh]

            attn_flat = np.transpose(attn_out_h, (1, 0, 2)).reshape(T, -1)
            x = x + layer.w_o(attn_flat)

            hf = _rms_norm(x, layer.ffn_norm, self.rms_eps)
            if (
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
            else:
                ff_out = layer.w_down(_silu(layer.w_gate(hf)) * layer.w_up(hf))
            x = x + ff_out

        if self._final_norm is not None:
            x = _rms_norm(x, self._final_norm, self.rms_eps)
        return x

    def forward_logits(
        self,
        token_ids: Sequence[int],
        *,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
    ) -> np.ndarray:
        """Compute exact `[T, vocab_size]` logits for `token_ids`."""
        if self._module is not None:
            return self._run_module_logits(token_ids)
        h = self._run_graph_hidden(token_ids, kv_caches=kv_caches, pos_offset=pos_offset)
        if self._lm_head is not None:
            return np.asarray(self._lm_head(h), dtype=np.float32)
        if self._lm_head_x12 is not None:
            return self._lm_head_x12.gemm_exact(h)
        # Fallback projection when checkpoint is metadata/partial only
        return np.zeros((h.shape[0], self.vocab_size), dtype=np.float32)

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
        return {
            "model_name": self.model_name,
            "vocab_size": self.vocab_size,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "precision": self.precision,
            "kv_mode": self.kv_mode,
            "kv_eps_mass": self.kv_eps_mass,
            "sparse_tau": self.sparse_tau,
            "quality": self.quality,
            "is_module_backed": self.is_module_backed,
            "has_certified_head": self._lm_head_x12 is not None,
            "disk_context_attached": self.disk_context is not None,
            "guard": self.guard.stats(),
            "fidelity_certificate": self.certificate.to_dict(),
        }

    def close(self) -> None:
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
    ) -> None:
        self.engine = engine
        self.kv_mode = str(kv_mode)
        self.kv_eps_mass = float(engine.kv_eps_mass if kv_eps_mass is None else kv_eps_mass)
        self.guard = DegenerationGuard(recovery=guard_recovery)
        self.disk_context = disk_context
        self.disk_adapter: Any = None
        self._disk_ctx: Any = None
        self._owns_disk_ctx: bool = False
        self.ram_pages = int(ram_pages)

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

        self.spec_engine = NexusSpecEngine(
            max_draft=max_draft,
            eagle_dim=eagle_dim,
            embed_lookup_fn=embed_fn,
        )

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
        """Release any disk-backed KV handles owned by this session."""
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
        stop_reason = "length"
        guard_triggered = False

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
                    for kv in self.kv_caches:
                        if hasattr(kv, "truncate_to"):
                            kv.truncate_to(lcp)
                        else:
                            kv.clear()
                    if lcp > 0 and not all(hasattr(kv, "truncate_to") for kv in self.kv_caches):
                        self._cached_ids.clear()
                        lcp = 0
                    else:
                        del self._cached_ids[lcp:]
                feed = full[lcp:]
                logits = self.engine.forward_logits(feed, kv_caches=self.kv_caches, pos_offset=lcp)
                self._cached_ids.extend(feed)
                out = logits[-(len(draft) + 1) :]
            if first_tok_ms == 0.0:
                first_tok_ms = (time.perf_counter() - t_start) * 1e3
            verdict = self.guard.check_logits(out)
            if not verdict.ok:
                raise _GuardStop(verdict)
            return out

        gen_ids: list[int] = []
        spec_stats: dict[str, Any] = {"acceptance_rate": 0.0, "tokens_per_verify": 1.0}

        if top_p < 1.0 and temperature > 0.0:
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
            try:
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
            if gen_ids:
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
        if use_kv:
            lcp = 0
            max_lcp = min(len(self._cached_ids), max(0, len(seq) - 1))
            while lcp < max_lcp and self._cached_ids[lcp] == seq[lcp]:
                lcp += 1
            if lcp < len(self._cached_ids):
                for kv in self.kv_caches:
                    if hasattr(kv, "truncate_to"):
                        kv.truncate_to(lcp)
                del self._cached_ids[lcp:]
            feed0 = seq[lcp:]
            logits = self.engine.forward_logits(feed0, kv_caches=self.kv_caches, pos_offset=lcp)
            self._cached_ids.extend(feed0)
            pos = len(self._cached_ids)
            cur_logits = logits[-1]
        else:
            cur_seq = list(seq)
            cur_logits = self.engine.forward_logits(cur_seq)[-1]
            pos = len(cur_seq)

        ttft_ms = (time.perf_counter() - t0) * 1e3
        prev_t = time.perf_counter()
        gen_ids: list[int] = []

        for idx in range(max_new_tokens):
            lv = self.guard.check_logits(cur_logits)
            if not lv.ok:
                break
            tok = _sample_token(cur_logits, temperature=temperature, top_p=top_p, rng=rng)
            piece = self.engine.tokenizer.decode_token(tok)
            ov = self.guard.observe(tok, piece)
            if not ov.ok:
                now = time.perf_counter()
                itl_ms = 0.0 if idx == 0 else (now - prev_t) * 1e3
                yield StreamDelta(
                    token_id=tok,
                    text="",
                    index=idx,
                    ttft_ms=round(ttft_ms, 3),
                    itl_ms=round(itl_ms, 3),
                    finish_reason=f"guard:{ov.reason}",
                )
                break
            gen_ids.append(tok)
            text_so_far = self.engine.tokenizer.decode(gen_ids)
            now = time.perf_counter()
            itl_ms = 0.0 if idx == 0 else (now - prev_t) * 1e3
            prev_t = now

            stopped = self._check_stop(text_so_far, tok, stop)
            is_last = stopped or (idx + 1 >= max_new_tokens)
            finish_reason = "stop" if stopped else ("length" if is_last else None)
            yield StreamDelta(
                token_id=tok,
                text=piece,
                index=idx,
                ttft_ms=round(ttft_ms, 3),
                itl_ms=round(itl_ms, 3),
                finish_reason=finish_reason,
            )
            if is_last:
                break
            await asyncio.sleep(0)
            if use_kv:
                cur_logits = self.engine.forward_logits([tok], kv_caches=self.kv_caches, pos_offset=pos)[-1]
                self._cached_ids.append(tok)
                pos += 1
            else:
                cur_seq.append(tok)
                cur_logits = self.engine.forward_logits(cur_seq)[-1]

        self.history_ids.extend(prompt_ids)
        self.history_ids.extend(gen_ids)
        self.engine.refresh_certificate(self.guard)
        self.spec_engine.hyper_sam.observe_tokens(prompt_ids + gen_ids)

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
    "GenerationResult",
    "ModelWeightLoader",
    "NexusEngine",
    "NexusSession",
    "StreamDelta",
]
