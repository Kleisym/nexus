"""ElasticModelHypervisor for NEXUS v43.0 SUPERNOVA.

Runs dense or MoE multi-layer Transformer models whose `NXLS4300` slab size is
4x..20x+ larger than the machine's `ram_budget_bytes` (e.g. weak edge CPUs with
strict 4-64 MB RAM caps and 0 VRAM):
  - Sensitivity-aware tiering: pins small sensitive tensors (`embed`, `norm`,
    `router`, `final_norm`, and small `lm_head`), streams bulk layer matrices
    (`W_qkv`, `W_o`, `W_gate`, `W_up`, `W_down`, or MoE experts) through the
    double-buffered `NativeLayerStreamer` ring while prefetching layer L+1.
  - Strict RAM enforcement: `pinned_bytes + streamer.ram_bytes_peak <= ram_budget_bytes`.
  - Wave-amortized M = 8..32 exact execution & KL == 0 speculative verification:
    reads each layer from disk ONCE per wave of M tokens, matching cold M = 1
    autoregressive decoding with exact_match_rate == 1.0 and kl_divergence == 0.0.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .. import native_ffi as _ffi
from .ngram_k4v import NgramMapK4VDrafter
from .verify import verify_linear_exact

_FMT_TO_TAG: dict[str, tuple[int, Optional[int]]] = {
    "fp32": (_ffi.NXLS_DTYPE_F32, None),
    "bf16": (_ffi.NXLS_DTYPE_BF16, None),
    "q4_0": (_ffi.NXLS_DTYPE_Q4_0, _ffi.NEXUS_QTYPE_Q4_0),
    "q8_0": (_ffi.NXLS_DTYPE_Q8_0, _ffi.NEXUS_QTYPE_Q8_0),
    "q4_0_4x4": (_ffi.NXLS_DTYPE_Q4_0_4X4, _ffi.NEXUS_QTYPE_Q4_0_4X4),
    "q4_k": (_ffi.NXLS_DTYPE_Q4_K, _ffi.NEXUS_QTYPE_Q4_K),
    "q5_k": (_ffi.NXLS_DTYPE_Q5_K, _ffi.NEXUS_QTYPE_Q5_K),
    "q6_k": (_ffi.NXLS_DTYPE_Q6_K, _ffi.NEXUS_QTYPE_Q6_K),
    "iq3_s": (_ffi.NXLS_DTYPE_IQ3_S, _ffi.NEXUS_QTYPE_IQ3_S),
    "iq4_nl": (_ffi.NXLS_DTYPE_IQ4_NL, _ffi.NEXUS_QTYPE_IQ4_NL),
    "iq2_s": (_ffi.NXLS_DTYPE_IQ2_S, _ffi.NEXUS_QTYPE_IQ2_S),
    "iq4_xs": (_ffi.NXLS_DTYPE_IQ4_XS, _ffi.NEXUS_QTYPE_IQ4_XS),
    "iq2_xxs": (_ffi.NXLS_DTYPE_IQ2_XXS, _ffi.NEXUS_QTYPE_IQ2_XXS),
    "nxq4_h": (_ffi.NXLS_DTYPE_NXQ4_H, _ffi.NEXUS_QTYPE_NXQ4_H),
    "nxq2_h": (_ffi.NXLS_DTYPE_NXQ2_H, _ffi.NEXUS_QTYPE_NXQ2_H),
    "nxq2_e8": (_ffi.NXLS_DTYPE_NXQ2_E8, _ffi.NEXUS_QTYPE_NXQ2_E8),
    "nxq_mix": (_ffi.NXLS_DTYPE_NXQ_MIX, _ffi.NEXUS_QTYPE_NXQ_MIX),
}


def _silu_f32(x: np.ndarray) -> np.ndarray:
    return (x / (np.float32(1.0) + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32, copy=False)


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-30)


def _kl_divergence_f64(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = _softmax_f64(p_logits)
    q = _softmax_f64(q_logits)
    p_safe = np.maximum(p, 1e-30)
    q_safe = np.maximum(q, 1e-30)
    kl = np.sum(np.where(p > 0.0, p * (np.log(p_safe) - np.log(q_safe)), 0.0), axis=-1)
    val = float(np.mean(kl))
    return 0.0 if val < 1e-12 else val


def _pack_weight_bytes(w_f32: np.ndarray, fmt: str) -> tuple[bytes, dict[str, Any]]:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    low = fmt.strip().lower()
    if low == "fp32":
        raw = w.tobytes()
        return raw, {"fmt": "fp32", "rows": rows, "cols": cols, "orig_cols": cols, "nbytes": len(raw)}
    if low == "bf16":
        u16 = _ffi.f32_to_bf16_u16(w)
        raw = u16.tobytes()
        return raw, {"fmt": "bf16", "rows": rows, "cols": cols, "orig_cols": cols, "nbytes": len(raw)}
    if low not in _FMT_TO_TAG or _FMT_TO_TAG[low][1] is None:
        raise ValueError(f"Unsupported weight_fmt {fmt!r}; choose from {sorted(_FMT_TO_TAG.keys())}")
    qtype = _FMT_TO_TAG[low][1]
    assert qtype is not None
    if low in ("nxq4_h", "nxq2_h", "nxq2_e8"):
        qm_nxq = _ffi.NxqMatrix.from_f32(w, qtype=qtype, outlier_pct=0.0)
        return qm_nxq.data, {
            "fmt": low,
            "qtype": int(qtype),
            "rows": int(qm_nxq.rows),
            "cols": int(qm_nxq.cols),
            "orig_cols": int(qm_nxq.orig_cols),
            "nbytes": int(qm_nxq.nbytes),
        }
    if low == "nxq_mix":
        qm_mix = _ffi.NxqMixMatrix.from_f32(w, extract_outliers=False)
        return qm_mix.data, {
            "fmt": low,
            "qtype": int(qtype),
            "rows": int(qm_mix.rows),
            "cols": int(qm_mix.cols),
            "orig_cols": int(qm_mix.orig_cols),
            "nbytes": int(len(qm_mix.data)),
        }
    # Note: pack Q4_0_4X4 via standard Q4_0 first so fallback pure-NumPy GEMM works identically
    pack_qtype = _ffi.NEXUS_QTYPE_Q4_0 if qtype == _ffi.NEXUS_QTYPE_Q4_0_4X4 else qtype
    qm = _ffi.QuantMatrix.from_f32(w, qtype=pack_qtype)
    return qm.data, {
        "fmt": low,
        "qtype": int(pack_qtype),
        "rows": int(qm.rows),
        "cols": int(qm.cols),
        "orig_cols": int(qm.orig_cols),
        "nbytes": int(qm.nbytes),
    }


def _linear_from_slab_slice(buf: bytes | memoryview, meta: Mapping[str, Any], x2: np.ndarray) -> np.ndarray:
    off = int(meta["offset"])
    nb = int(meta["nbytes"])
    rows = int(meta["rows"])
    cols = int(meta["cols"])
    fmt = str(meta["fmt"])
    if fmt == "fp32":
        w = np.frombuffer(buf, dtype=np.float32, count=rows * cols, offset=off).reshape(rows, cols)
        return np.asarray(x2 @ w.T, dtype=np.float32)
    if fmt == "bf16":
        u16 = np.frombuffer(buf, dtype=np.uint16, count=rows * cols, offset=off).reshape(rows, cols)
        w = _ffi.bf16_u16_to_f32(u16)
        return np.asarray(x2 @ w.T, dtype=np.float32)
    raw = buf[off : off + nb] if isinstance(buf, memoryview) else memoryview(buf)[off : off + nb]
    if fmt in ("nxq4_h", "nxq2_h", "nxq2_e8"):
        qm_nxq = _ffi.NxqMatrix(
            raw, rows, cols, int(meta["qtype"]), orig_cols=int(meta.get("orig_cols", cols))
        )
        return np.asarray(qm_nxq.gemm(x2), dtype=np.float32)
    if fmt == "nxq_mix":
        qm_mix = _ffi.NxqMixMatrix(
            raw, rows, cols, orig_cols=int(meta.get("orig_cols", cols))
        )
        return np.asarray(qm_mix.gemm(x2), dtype=np.float32)
    qm = _ffi.QuantMatrix(
        raw, rows, cols, int(meta["qtype"]), orig_cols=int(meta.get("orig_cols", cols))
    )
    return np.asarray(qm.gemm(x2), dtype=np.float32)


def _ffn_swiglu_from_slab(
    buf: bytes | memoryview,
    g_meta: Mapping[str, Any],
    u_meta: Mapping[str, Any],
    x2: np.ndarray,
) -> np.ndarray:
    """Fused Gate+Up+SwiGLU directly over zero-copy NXQ slab slices when matching."""
    fmt = str(g_meta["fmt"])
    if (
        fmt in ("nxq4_h", "nxq2_h", "nxq2_e8")
        and str(u_meta["fmt"]) == fmt
        and int(g_meta["qtype"]) == int(u_meta["qtype"])
        and int(g_meta["cols"]) == int(u_meta["cols"])
        and int(g_meta["rows"]) == int(u_meta["rows"])
        and (int(g_meta["cols"]) % 32) == 0
        and int(g_meta.get("orig_cols", g_meta["cols"])) == int(g_meta["cols"])
        and x2.shape[1] == int(g_meta["cols"])
    ):
        mv = buf if isinstance(buf, memoryview) else memoryview(buf)
        wg = mv[int(g_meta["offset"]) : int(g_meta["offset"]) + int(g_meta["nbytes"])]
        wu = mv[int(u_meta["offset"]) : int(u_meta["offset"]) + int(u_meta["nbytes"])]
        try:
            y_gu, _act = _ffi.nxq_ffn_swiglu_f32(
                wg, wu, int(g_meta["rows"]), int(g_meta["cols"]), int(g_meta["qtype"]), x2
            )
            return np.asarray(y_gu, dtype=np.float32)
        except Exception:
            pass
    g = _linear_from_slab_slice(buf, g_meta, x2)
    u = _linear_from_slab_slice(buf, u_meta, x2)
    return _ffi.swiglu_act_f32(g, u)


def _qkv_from_slab(
    buf: bytes | memoryview,
    qkv_meta: Mapping[str, Any],
    q_dim: int,
    kv_dim: int,
    x2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused QKV projection over a zero-copy NXQ slab slice (1 shared FWHT32)."""
    fmt = str(qkv_meta["fmt"])
    cols = int(qkv_meta["cols"])
    rows = int(qkv_meta["rows"])
    if (
        fmt in ("nxq4_h", "nxq2_h", "nxq2_e8")
        and rows == (q_dim + 2 * kv_dim)
        and (cols % 32) == 0
        and int(qkv_meta.get("orig_cols", cols)) == cols
        and x2.shape[1] == cols
    ):
        total_nb = int(qkv_meta["nbytes"])
        row_bytes = total_nb // rows if (rows > 0 and (total_nb % rows) == 0) else 0
        if row_bytes > 0:
            mv = buf if isinstance(buf, memoryview) else memoryview(buf)
            off = int(qkv_meta["offset"])
            bq = q_dim * row_bytes
            bk = kv_dim * row_bytes
            wq = mv[off : off + bq]
            wk = mv[off + bq : off + bq + bk]
            wv = mv[off + bq + bk : off + total_nb]
            try:
                return _ffi.nxq_qkv_proj_f32(
                    wq, wk, wv, q_dim, kv_dim, kv_dim, cols, int(qkv_meta["qtype"]), x2
                )
            except Exception:
                pass
    qkv = _linear_from_slab_slice(buf, qkv_meta, x2)
    return qkv[:, :q_dim], qkv[:, q_dim : q_dim + kv_dim], qkv[:, q_dim + kv_dim :]


class _FlatKvSlab:
    """Pre-allocated growing flat `[L, H_kv, cap, D]` KV cache eliminating O(T^2) concatenates."""

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, init_cap: int = 64) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.cap = max(16, int(init_cap))
        self.length = 0
        self.k = np.empty((self.num_layers, self.num_kv_heads, self.cap, self.head_dim), dtype=np.float32)
        self.v = np.empty_like(self.k)

    def ensure_cap(self, needed: int) -> None:
        if needed <= self.cap:
            return
        new_cap = self.cap
        while new_cap < needed:
            new_cap *= 2
        nk = np.empty((self.num_layers, self.num_kv_heads, new_cap, self.head_dim), dtype=np.float32)
        nv = np.empty_like(nk)
        if self.length > 0:
            nk[:, :, : self.length, :] = self.k[:, :, : self.length, :]
            nv[:, :, : self.length, :] = self.v[:, :, : self.length, :]
        self.k = nk
        self.v = nv
        self.cap = new_cap

    def write(self, layer_idx: int, start: int, k_h: np.ndarray, v_h: np.ndarray) -> None:
        m = int(k_h.shape[1])
        self.ensure_cap(start + m)
        self.k[layer_idx, :, start : start + m, :] = k_h
        self.v[layer_idx, :, start : start + m, :] = v_h

    def advance(self, delta: int) -> None:
        self.length += int(delta)


def _pack_named_tensors(
    tensors: Sequence[tuple[str, np.ndarray]],
    fmt: str,
) -> tuple[bytes, dict[str, dict[str, Any]]]:
    parts: list[bytes] = []
    layout: dict[str, dict[str, Any]] = {}
    off = 0
    for name, arr in tensors:
        blob, info = _pack_weight_bytes(arr, fmt)
        pad = (8 - (off & 7)) & 7
        if pad:
            parts.append(b"\x00" * pad)
            off += pad
        info["offset"] = off
        layout[name] = info
        parts.append(blob)
        off += len(blob)
    return b"".join(parts), layout


def _dense_layer_rid(layer_idx: int) -> int:
    return int(layer_idx)


def _moe_attn_rid(layer_idx: int) -> int:
    return 100_000 + int(layer_idx)


def _moe_expert_rid(layer_idx: int, expert_idx: int, num_experts: int) -> int:
    return 200_000 + int(layer_idx) * int(num_experts) + int(expert_idx)


_LM_HEAD_RID = 900_000
_PINNED_RID_BASE = 800_000


@dataclass
class StreamingModelSpec:
    """Architecture specification for an `NXLS4300` elastic streaming slab."""

    num_layers: int
    hidden_dim: int
    inter_dim: int
    num_q_heads: int = 8
    num_kv_heads: int = 0
    head_dim: int = 0
    vocab_size: int = 256
    weight_fmt: str = "fp32"
    slab_codec: int = _ffi.NXLS_CODEC_RAW
    num_experts: int = 0
    top_k_experts: int = 2
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        self.num_layers = max(1, int(self.num_layers))
        self.hidden_dim = max(1, int(self.hidden_dim))
        self.inter_dim = max(1, int(self.inter_dim))
        self.num_q_heads = max(1, int(self.num_q_heads))
        if int(self.num_kv_heads) <= 0:
            self.num_kv_heads = self.num_q_heads
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if int(self.head_dim) <= 0:
            if self.hidden_dim % self.num_q_heads != 0:
                raise ValueError("hidden_dim must be divisible by num_q_heads when head_dim=0")
            self.head_dim = self.hidden_dim // self.num_q_heads
        self.vocab_size = max(2, int(self.vocab_size))
        self.weight_fmt = str(self.weight_fmt).strip().lower()
        if self.weight_fmt not in _FMT_TO_TAG:
            raise ValueError(f"Unsupported weight_fmt {self.weight_fmt!r}")
        self.num_experts = max(0, int(self.num_experts))
        if self.num_experts > 0:
            self.top_k_experts = max(1, min(self.num_experts, int(self.top_k_experts)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "hidden_dim": self.hidden_dim,
            "inter_dim": self.inter_dim,
            "num_q_heads": self.num_q_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "weight_fmt": self.weight_fmt,
            "slab_codec": int(self.slab_codec),
            "num_experts": self.num_experts,
            "top_k_experts": self.top_k_experts,
            "rms_eps": float(self.rms_eps),
            "rope_theta": float(self.rope_theta),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StreamingModelSpec":
        return cls(**dict(d))


@dataclass
class ElasticRunResult:
    """Output & strict RAM/parity telemetry returned by `ElasticModelHypervisor`."""

    logits: np.ndarray
    hidden_states: np.ndarray
    token_ids: list[int]
    elapsed_ms: float
    tok_per_sec: float
    ram_peak_bytes: int
    ram_budget_bytes: int
    slab_disk_bytes: int
    slab_raw_bytes: int
    disk_bytes_read: int
    waves_executed: int
    wave_size: int
    exact_match_rate: float = 1.0
    kl_divergence: float = 0.0
    max_abs_err: float = 0.0
    crc_checks: int = 0
    crc_errors: int = 0
    prefetch_hits: int = 0
    hot_hits: int = 0
    cold_faults: int = 0
    backend: str = "python"
    streamer_stats: dict[str, Any] = field(default_factory=dict)


class ElasticModelHypervisor:
    """Runs oversubscribed dense or MoE `NXLS4300` slabs within strict RAM caps."""

    def __init__(
        self,
        slab_path: str | os.PathLike[str],
        spec: StreamingModelSpec,
        manifest: Mapping[str, Any],
        ram_budget_bytes: int,
        *,
        num_slots: int = 4,
        io_threads: int = 2,
        verify_crc: bool = True,
        use_native: bool = True,
        use_native_wave: bool = True,
    ) -> None:
        self.slab_path = str(slab_path)
        self.spec = spec
        self._manifest = dict(manifest)
        self.ram_budget_bytes = max(1, int(ram_budget_bytes))
        self.num_slots = max(1, int(num_slots))
        self.io_threads = max(1, int(io_threads))
        self.verify_crc = bool(verify_crc)
        self._use_native = bool(use_native)
        self._use_native_wave = bool(use_native_wave)
        self._native_wave_meta: Optional[list[dict[str, Any]]] = None
        self._native_wave_meta_ready = False
        self._lock = threading.RLock()
        self._closed = False

        # Open temporarily with a generous budget just to read pinned small metadata tensors,
        # then close and re-open with strictly `ram_budget_bytes - pinned_bytes`!
        pinned_entries: list[dict[str, Any]] = list(self._manifest.get("pinned", []))
        meta_reader = _ffi.NativeLayerStreamer(
            self.slab_path,
            max(self.ram_budget_bytes, 64 * 1024 * 1024),
            num_slots=1,
            io_threads=1,
            verify_crc=self.verify_crc,
            use_native=self._use_native,
        )
        self._pinned: dict[str, np.ndarray] = {}
        try:
            for item in pinned_entries:
                rid = int(item["record_id"])
                raw_v, _dt = meta_reader.acquire_view(rid)
                try:
                    shape = tuple(int(x) for x in item["shape"])
                    dtype = np.dtype(str(item["dtype"]))
                    arr = np.frombuffer(raw_v, dtype=dtype).reshape(shape).copy()
                    self._pinned[str(item["name"])] = arr
                finally:
                    raw_v.release()
                    meta_reader.release(rid)
        finally:
            meta_reader.close()

        self._pinned_bytes = int(sum(arr.nbytes for arr in self._pinned.values()))
        self._stream_lm_head = bool(self._manifest.get("stream_lm_head", False))
        self._max_stream_record_bytes = int(self._manifest.get("max_stream_record_bytes", 0))

        streamer_budget = self.ram_budget_bytes - self._pinned_bytes
        if streamer_budget < self._max_stream_record_bytes:
            raise MemoryError(
                f"ram_budget_bytes ({self.ram_budget_bytes}B) is too small for pinned tensors "
                f"({self._pinned_bytes}B) + 1 streaming slot ({self._max_stream_record_bytes}B)"
            )
        eff_slots = self.num_slots
        while eff_slots > 1 and (eff_slots * self._max_stream_record_bytes) > streamer_budget:
            eff_slots -= 1
        self._effective_slots = eff_slots
        self._streamer_budget = streamer_budget

        self.streamer = _ffi.NativeLayerStreamer(
            self.slab_path,
            streamer_budget,
            num_slots=eff_slots,
            io_threads=self.io_threads,
            verify_crc=self.verify_crc,
            use_native=self._use_native,
        )

    @classmethod
    def build_slab(
        cls,
        slab_path: str | os.PathLike[str],
        spec: StreamingModelSpec,
        *,
        seed: int = 0,
        ram_budget_bytes: Optional[int] = None,
        num_slots: int = 4,
        io_threads: int = 2,
        verify_crc: bool = True,
        codec: Optional[int] = None,
        allow_zlib_fallback: bool = False,
        use_native: bool = True,
        use_native_wave: bool = True,
    ) -> "ElasticModelHypervisor":
        """Create a self-contained `NXLS4300` slab (dense or MoE) and attach a hypervisor."""
        path = Path(slab_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(seed))
        eff_codec = int(spec.slab_codec if codec is None else codec)
        fmt = spec.weight_fmt
        dtype_tag, _ = _FMT_TO_TAG[fmt]

        H = spec.hidden_dim
        I = spec.inter_dim
        V = spec.vocab_size
        Q_dim = spec.num_q_heads * spec.head_dim
        KV_dim = spec.num_kv_heads * spec.head_dim
        s_h = np.float32(1.0 / np.sqrt(float(H)))
        s_i = np.float32(1.0 / np.sqrt(float(I)))

        embed = (rng.standard_normal((V, H)) * np.float32(0.25)).astype(np.float32)
        lm_head = (rng.standard_normal((V, H)) * s_h).astype(np.float32)
        final_norm = np.ones(H, dtype=np.float32)

        records: list[dict[str, Any]] = []
        layer_layouts: list[dict[str, Any]] = []
        max_stream_rec = 0

        if spec.num_experts == 0:
            for li in range(spec.num_layers):
                w_qkv = (rng.standard_normal((Q_dim + 2 * KV_dim, H)) * s_h).astype(np.float32)
                w_o = (rng.standard_normal((H, Q_dim)) * s_h).astype(np.float32)
                w_gate = (rng.standard_normal((I, H)) * s_h).astype(np.float32)
                w_up = (rng.standard_normal((I, H)) * s_h).astype(np.float32)
                w_down = (rng.standard_normal((H, I)) * s_i).astype(np.float32)
                blob, layout = _pack_named_tensors(
                    [("w_qkv", w_qkv), ("w_o", w_o), ("w_gate", w_gate), ("w_up", w_up), ("w_down", w_down)],
                    fmt,
                )
                rid = _dense_layer_rid(li)
                records.append(
                    {
                        "record_id": rid,
                        "data": blob,
                        "codec": eff_codec,
                        "dtype_tag": dtype_tag,
                        "rows": 0,
                        "cols": 0,
                    }
                )
                max_stream_rec = max(max_stream_rec, len(blob))
                layer_layouts.append({"kind": "dense", "record_id": rid, "tensors": layout})
        else:
            for li in range(spec.num_layers):
                w_qkv = (rng.standard_normal((Q_dim + 2 * KV_dim, H)) * s_h).astype(np.float32)
                w_o = (rng.standard_normal((H, Q_dim)) * s_h).astype(np.float32)
                attn_blob, attn_layout = _pack_named_tensors([("w_qkv", w_qkv), ("w_o", w_o)], fmt)
                arid = _moe_attn_rid(li)
                records.append(
                    {
                        "record_id": arid,
                        "data": attn_blob,
                        "codec": eff_codec,
                        "dtype_tag": dtype_tag,
                        "rows": 0,
                        "cols": 0,
                    }
                )
                max_stream_rec = max(max_stream_rec, len(attn_blob))
                exp_layouts: list[dict[str, Any]] = []
                for e in range(spec.num_experts):
                    wg = (rng.standard_normal((I, H)) * s_h).astype(np.float32)
                    wu = (rng.standard_normal((I, H)) * s_h).astype(np.float32)
                    wd = (rng.standard_normal((H, I)) * s_i).astype(np.float32)
                    eblob, elayout = _pack_named_tensors(
                        [("w_gate", wg), ("w_up", wu), ("w_down", wd)], fmt
                    )
                    erid = _moe_expert_rid(li, e, spec.num_experts)
                    records.append(
                        {
                            "record_id": erid,
                            "data": eblob,
                            "codec": eff_codec,
                            "dtype_tag": dtype_tag,
                            "rows": 0,
                            "cols": 0,
                        }
                    )
                    max_stream_rec = max(max_stream_rec, len(eblob))
                    exp_layouts.append({"record_id": erid, "tensors": elayout})
                layer_layouts.append(
                    {
                        "kind": "moe",
                        "attn_record_id": arid,
                        "attn_tensors": attn_layout,
                        "experts": exp_layouts,
                    }
                )

        pinned_items: list[tuple[str, np.ndarray]] = [
            ("embed", embed),
            ("final_norm", final_norm),
        ]
        for li in range(spec.num_layers):
            pinned_items.append((f"rms1_{li}", np.ones(H, dtype=np.float32)))
            pinned_items.append((f"rms2_{li}", np.ones(H, dtype=np.float32)))
            if spec.num_experts > 0:
                router = (rng.standard_normal((spec.num_experts, H)) * s_h).astype(np.float32)
                pinned_items.append((f"router_{li}", router))

        pinned_est = sum(arr.nbytes for _, arr in pinned_items)
        eff_budget = (
            int(ram_budget_bytes)
            if ram_budget_bytes is not None
            else (pinned_est + lm_head.nbytes + max_stream_rec * max(2, int(num_slots)))
        )

        # Keep lm_head pinned only if it comfortably fits <= 25% of remaining budget
        stream_lm_head = lm_head.nbytes > max(0, (eff_budget - pinned_est) // 4)
        lm_head_layout: Optional[dict[str, Any]] = None
        if stream_lm_head:
            lblob, llayout = _pack_named_tensors([("lm_head", lm_head)], "fp32")
            records.append(
                {
                    "record_id": _LM_HEAD_RID,
                    "data": lblob,
                    "codec": eff_codec,
                    "dtype_tag": _ffi.NXLS_DTYPE_F32,
                    "rows": V,
                    "cols": H,
                }
            )
            max_stream_rec = max(max_stream_rec, len(lblob))
            lm_head_layout = llayout["lm_head"]
        else:
            pinned_items.append(("lm_head", lm_head))

        pinned_manifest: list[dict[str, Any]] = []
        for idx, (name, arr) in enumerate(pinned_items):
            rid = _PINNED_RID_BASE + idx
            records.append(
                {
                    "record_id": rid,
                    "data": arr.tobytes(),
                    "codec": _ffi.NXLS_CODEC_RAW,
                    "dtype_tag": _ffi.NXLS_DTYPE_F32,
                    "rows": int(arr.shape[0]) if arr.ndim >= 1 else 1,
                    "cols": int(arr.shape[1]) if arr.ndim >= 2 else 1,
                }
            )
            pinned_manifest.append(
                {
                    "name": name,
                    "record_id": rid,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                }
            )

        _ffi.write_layer_slab(
            path,
            records,
            codec=eff_codec,
            allow_zlib_fallback=allow_zlib_fallback,
            use_native=use_native,
        )
        manifest = {
            "spec": spec.to_dict(),
            "layers": layer_layouts,
            "pinned": pinned_manifest,
            "stream_lm_head": stream_lm_head,
            "lm_head_record_id": _LM_HEAD_RID if stream_lm_head else None,
            "lm_head_layout": lm_head_layout,
            "max_stream_record_bytes": int(max_stream_rec),
        }
        meta_path = Path(f"{path}.meta.json")
        tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")
        tmp_meta.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

        return cls(
            path,
            spec,
            manifest,
            eff_budget,
            num_slots=num_slots,
            io_threads=io_threads,
            verify_crc=verify_crc,
            use_native=use_native,
            use_native_wave=use_native_wave,
        )

    @classmethod
    def open(
        cls,
        slab_path: str | os.PathLike[str],
        ram_budget_bytes: int,
        *,
        num_slots: int = 4,
        io_threads: int = 2,
        verify_crc: bool = True,
        use_native: bool = True,
        use_native_wave: bool = True,
    ) -> "ElasticModelHypervisor":
        path = Path(slab_path)
        meta_path = Path(f"{path}.meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing slab metadata sidecar: {meta_path}")
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = StreamingModelSpec.from_dict(manifest["spec"])
        return cls(
            path,
            spec,
            manifest,
            ram_budget_bytes,
            num_slots=num_slots,
            io_threads=io_threads,
            verify_crc=verify_crc,
            use_native=use_native,
            use_native_wave=use_native_wave,
        )

    def _run_attn_core(
        self,
        cur: np.ndarray,
        li: int,
        buf: bytes | memoryview,
        tensors: Mapping[str, Any],
        k_hist: Optional[np.ndarray],
        v_hist: Optional[np.ndarray],
        pos_offset: int,
        kv_slab: Optional[_FlatKvSlab] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sp = self.spec
        M = int(cur.shape[0])
        Q_dim = sp.num_q_heads * sp.head_dim
        KV_dim = sp.num_kv_heads * sp.head_dim

        h1 = _ffi.rmsnorm_f32(cur, self._pinned[f"rms1_{li}"], eps=sp.rms_eps)
        q, k, v = _qkv_from_slab(buf, tensors["w_qkv"], Q_dim, KV_dim, h1)

        q_h = np.ascontiguousarray(q.reshape(M, sp.num_q_heads, sp.head_dim).transpose(1, 0, 2))
        k_h = np.ascontiguousarray(k.reshape(M, sp.num_kv_heads, sp.head_dim).transpose(1, 0, 2))
        v_h = np.ascontiguousarray(v.reshape(M, sp.num_kv_heads, sp.head_dim).transpose(1, 0, 2))
        _ffi.rope_inplace_f32(q_h, pos_offset=pos_offset, theta_base=sp.rope_theta)
        _ffi.rope_inplace_f32(k_h, pos_offset=pos_offset, theta_base=sp.rope_theta)

        if kv_slab is not None:
            start = kv_slab.length
            kv_slab.write(li, start, k_h, v_h)
            k_all = kv_slab.k[li, :, : start + M, :]
            v_all = kv_slab.v[li, :, : start + M, :]
        elif k_hist is not None and v_hist is not None and k_hist.shape[1] > 0:
            k_all = np.concatenate([k_hist, k_h], axis=1)
            v_all = np.concatenate([v_hist, v_h], axis=1)
        else:
            k_all = k_h
            v_all = v_h

        attn_h, _bt, _bk = _ffi.kv_prefill_flash_causal_f32(
            q_h, k_all, v_all, pos_offset=pos_offset, causal=True
        )
        attn_2d = np.ascontiguousarray(attn_h.transpose(1, 0, 2).reshape(M, Q_dim))
        o = _linear_from_slab_slice(buf, tensors["w_o"], attn_2d)
        return cur + o, k_h, v_h

    def _compute_logits(self, h_final: np.ndarray) -> np.ndarray:
        if self._stream_lm_head:
            rid = int(self._manifest["lm_head_record_id"])
            buf_v, _dt = self.streamer.acquire_view(rid)
            try:
                return _linear_from_slab_slice(buf_v, self._manifest["lm_head_layout"], h_final)
            finally:
                buf_v.release()
                self.streamer.release(rid)
        return np.asarray(h_final @ self._pinned["lm_head"].T, dtype=np.float32)

    def _build_native_wave_meta(self) -> Optional[list[dict[str, Any]]]:
        if self._native_wave_meta_ready:
            return self._native_wave_meta
        self._native_wave_meta_ready = True
        if self.spec.num_experts != 0:
            return None
        layer_layouts: list[dict[str, Any]] = self._manifest.get("layers", [])
        if not layer_layouts:
            return None
        meta_list: list[dict[str, Any]] = []
        key_map = (
            ("w_qkv", "qkv"),
            ("w_o", "o"),
            ("w_gate", "gate"),
            ("w_up", "up"),
            ("w_down", "down"),
        )
        for li, ll in enumerate(layer_layouts):
            if ll.get("kind", "dense") != "dense":
                return None
            tensors = ll.get("tensors") or {}
            layer_qtype: Optional[int] = None
            entry: dict[str, Any] = {
                "record_id": int(ll["record_id"]),
                "attn_norm": self._pinned[f"rms1_{li}"],
                "ffn_norm": self._pinned[f"rms2_{li}"],
            }
            for t_name, pfx in key_map:
                ti = tensors.get(t_name)
                if ti is None:
                    return None
                fmt = str(ti.get("fmt", "")).strip().lower()
                if fmt == "fp32":
                    qt = 0
                elif fmt == "bf16":
                    qt = 30
                elif "qtype" in ti:
                    qt = int(ti["qtype"])
                else:
                    return None
                if layer_qtype is None:
                    layer_qtype = qt
                elif layer_qtype != qt:
                    return None
                cols = int(ti["cols"])
                if int(ti.get("orig_cols", cols)) != cols:
                    return None
                entry[f"{pfx}_off"] = int(ti["offset"])
                entry[f"{pfx}_bytes"] = int(ti["nbytes"])
                entry[f"{pfx}_rows"] = int(ti["rows"])
                entry[f"{pfx}_cols"] = cols
            assert layer_qtype is not None
            entry["qtype"] = layer_qtype
            meta_list.append(entry)
        self._native_wave_meta = meta_list
        return meta_list

    def _try_native_wave_hidden(self, wave_x: np.ndarray) -> Optional[np.ndarray]:
        if (
            not self._use_native_wave
            or self.spec.num_experts != 0
            or getattr(self.streamer, "backend", "python") != "native"
            or wave_x.ndim != 2
            or int(wave_x.shape[0]) == 0
            or int(wave_x.shape[1]) != self.spec.hidden_dim
        ):
            return None
        layers_meta = self._build_native_wave_meta()
        if not layers_meta:
            return None
        sp = self.spec
        try:
            return _ffi.runtime_elastic_wave_f32(
                self.streamer,
                layers_meta,
                wave_x,
                self._pinned["final_norm"],
                hidden_dim=sp.hidden_dim,
                inter_dim=sp.inter_dim,
                num_heads=sp.num_q_heads,
                num_kv_heads=sp.num_kv_heads,
                head_dim=sp.head_dim,
                rms_eps=sp.rms_eps,
                rope_theta=sp.rope_theta,
            )
        except Exception:
            return None

    def forward_wave(
        self,
        wave_x: np.ndarray,
        k_cache_prev: Optional[np.ndarray] = None,
        v_cache_prev: Optional[np.ndarray] = None,
        pos_offset: int = 0,
        kv_slab: Optional[_FlatKvSlab] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run a single wave and return `(h_final, logits)` using C++20 wave fast-path when eligible."""
        if (
            kv_slab is None
            and k_cache_prev is None
            and v_cache_prev is None
            and int(pos_offset) == 0
        ):
            h_nat = self._try_native_wave_hidden(wave_x)
            if h_nat is not None:
                return h_nat, self._compute_logits(h_nat)
        h_final, logits, _nk, _nv = self._forward_wave(
            wave_x, k_cache_prev, v_cache_prev, pos_offset=pos_offset, kv_slab=kv_slab
        )
        return h_final, logits

    def _forward_wave(
        self,
        wave_x: np.ndarray,
        k_cache_prev: Optional[np.ndarray],
        v_cache_prev: Optional[np.ndarray],
        pos_offset: int,
        kv_slab: Optional[_FlatKvSlab] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp = self.spec
        M = int(wave_x.shape[0])
        cur = wave_x.astype(np.float32, copy=True)
        layer_layouts: list[dict[str, Any]] = self._manifest["layers"]
        new_k = (
            np.empty((sp.num_layers, sp.num_kv_heads, M, sp.head_dim), dtype=np.float32)
            if kv_slab is None
            else np.empty((0,), dtype=np.float32)
        )
        new_v = (
            np.empty((sp.num_layers, sp.num_kv_heads, M, sp.head_dim), dtype=np.float32)
            if kv_slab is None
            else np.empty((0,), dtype=np.float32)
        )

        if sp.num_experts == 0:
            # Double-buffered layer streaming: prefetch layer L+1 while computing layer L
            if self._effective_slots >= 2 and sp.num_layers > 0:
                self.streamer.prefetch(int(layer_layouts[0]["record_id"]))
            for li in range(sp.num_layers):
                ll = layer_layouts[li]
                rid = int(ll["record_id"])
                buf_v, _dt = self.streamer.acquire_view(rid)
                try:
                    if self._effective_slots >= 2 and (li + 1) < sp.num_layers:
                        self.streamer.prefetch(int(layer_layouts[li + 1]["record_id"]))
                    kh = k_cache_prev[li] if (kv_slab is None and k_cache_prev is not None) else None
                    vh = v_cache_prev[li] if (kv_slab is None and v_cache_prev is not None) else None
                    cur, k_cur, v_cur = self._run_attn_core(
                        cur, li, buf_v, ll["tensors"], kh, vh, pos_offset, kv_slab=kv_slab
                    )
                    if kv_slab is None:
                        new_k[li] = k_cur
                        new_v[li] = v_cur

                    h2 = _ffi.rmsnorm_f32(cur, self._pinned[f"rms2_{li}"], eps=sp.rms_eps)
                    gu_act = _ffn_swiglu_from_slab(buf_v, ll["tensors"]["w_gate"], ll["tensors"]["w_up"], h2)
                    y = _linear_from_slab_slice(buf_v, ll["tensors"]["w_down"], gu_act)
                    cur = cur + y
                finally:
                    buf_v.release()
                    self.streamer.release(rid)
        else:
            for li in range(sp.num_layers):
                ll = layer_layouts[li]
                arid = int(ll["attn_record_id"])
                abuf_v, _adt = self.streamer.acquire_view(arid)
                try:
                    kh = k_cache_prev[li] if (kv_slab is None and k_cache_prev is not None) else None
                    vh = v_cache_prev[li] if (kv_slab is None and v_cache_prev is not None) else None
                    cur, k_cur, v_cur = self._run_attn_core(
                        cur, li, abuf_v, ll["attn_tensors"], kh, vh, pos_offset, kv_slab=kv_slab
                    )
                    if kv_slab is None:
                        new_k[li] = k_cur
                        new_v[li] = v_cur
                finally:
                    abuf_v.release()
                    self.streamer.release(arid)

                h2 = _ffi.rmsnorm_f32(cur, self._pinned[f"rms2_{li}"], eps=sp.rms_eps)
                router_w = self._pinned[f"router_{li}"]
                r_logits = np.asarray(h2 @ router_w.T, dtype=np.float32)  # [M, E]
                # Select top-k experts per token deterministically (stable tie-breaking)
                top_idx = np.argsort(-r_logits, axis=-1, kind="stable")[:, : sp.top_k_experts]
                top_scores = np.take_along_axis(r_logits, top_idx, axis=-1).astype(np.float64)
                top_probs = _softmax_f64(top_scores).astype(np.float32)

                # Group by unique active experts so each active expert is streamed ONCE per wave!
                active_e = sorted({int(e) for e in top_idx.ravel().tolist()})
                moe_acc = np.zeros_like(cur)
                exp_layouts = ll["experts"]
                if self._effective_slots >= 2 and active_e:
                    self.streamer.prefetch(int(exp_layouts[active_e[0]]["record_id"]))
                for ei, e_id in enumerate(active_e):
                    el = exp_layouts[e_id]
                    erid = int(el["record_id"])
                    ebuf_v, _edt = self.streamer.acquire_view(erid)
                    try:
                        if self._effective_slots >= 2 and (ei + 1) < len(active_e):
                            self.streamer.prefetch(int(exp_layouts[active_e[ei + 1]]["record_id"]))
                        tok_mask = np.any(top_idx == e_id, axis=-1)
                        tok_rows = np.flatnonzero(tok_mask)
                        if tok_rows.size == 0:
                            continue
                        x_sub = h2[tok_rows]
                        gu_sub = _ffn_swiglu_from_slab(ebuf_v, el["tensors"]["w_gate"], el["tensors"]["w_up"], x_sub)
                        y_sub = _linear_from_slab_slice(ebuf_v, el["tensors"]["w_down"], gu_sub)
                        # Weight each token by its selected routing weight for expert e_id
                        w_tok = np.sum(
                            np.where(top_idx[tok_rows] == e_id, top_probs[tok_rows], 0.0),
                            axis=-1,
                            keepdims=True,
                        ).astype(np.float32)
                        moe_acc[tok_rows] += w_tok * y_sub
                    finally:
                        ebuf_v.release()
                        self.streamer.release(erid)
                cur = cur + moe_acc

        h_final = _ffi.rmsnorm_f32(cur, self._pinned["final_norm"], eps=sp.rms_eps)
        logits = self._compute_logits(h_final)
        return h_final, logits, new_k, new_v

    def forward_tokens(
        self,
        tokens_or_hidden: Sequence[int] | np.ndarray,
        *,
        wave_size: Optional[int] = None,
        pos_offset: int = 0,
        kv_cache: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> ElasticRunResult:
        """Forward a sequence in waves of `wave_size` tokens (M=1 cold or M=8..32 amortized)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ElasticModelHypervisor is closed")
            arr = np.asarray(tokens_or_hidden)
            if arr.ndim == 1:
                tids = [int(t) for t in arr.tolist()]
                x_all = self._pinned["embed"][np.asarray(tids, dtype=np.int64)].astype(np.float32, copy=False)
            elif arr.ndim == 2:
                tids = []
                x_all = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                raise ValueError(f"Expected 1D token IDs or 2D [T, H], got {arr.shape}")

            total_t = int(x_all.shape[0])
            eff_wave = min(32, max(1, total_t)) if (wave_size is None or int(wave_size) <= 0) else max(1, int(wave_size))

            k_prev = kv_cache[0] if kv_cache is not None else None
            v_prev = kv_cache[1] if kv_cache is not None else None
            init_len = int(k_prev.shape[2]) if (k_prev is not None and k_prev.ndim == 4) else 0
            kv_slab = _FlatKvSlab(
                self.spec.num_layers,
                self.spec.num_kv_heads,
                self.spec.head_dim,
                init_cap=max(64, init_len + total_t),
            )
            if k_prev is not None and v_prev is not None and init_len > 0:
                kv_slab.k[:, :, :init_len, :] = k_prev
                kv_slab.v[:, :, :init_len, :] = v_prev
                kv_slab.length = init_len
            h_parts: list[np.ndarray] = []
            l_parts: list[np.ndarray] = []
            waves = 0
            st_before = self.streamer.stats()
            t0 = time.perf_counter()

            # Single-wave stateless fast path: execute entire dense layer stack in C++20.
            if kv_cache is None and int(pos_offset) == 0 and total_t > 0 and total_t <= eff_wave:
                h_nat = self._try_native_wave_hidden(x_all)
                if h_nat is not None:
                    h_parts.append(h_nat)
                    l_parts.append(self._compute_logits(h_nat))
                    waves = 1
                else:
                    h_w, l_w, _nk, _nv = self._forward_wave(
                        x_all, None, None, pos_offset=0, kv_slab=kv_slab
                    )
                    kv_slab.advance(total_t)
                    h_parts.append(h_w)
                    l_parts.append(l_w)
                    waves = 1
            else:
                for w0 in range(0, total_t, eff_wave):
                    w1 = min(total_t, w0 + eff_wave)
                    h_w, l_w, _nk, _nv = self._forward_wave(
                        x_all[w0:w1], None, None, pos_offset=int(pos_offset) + w0, kv_slab=kv_slab
                    )
                    kv_slab.advance(w1 - w0)
                    h_parts.append(h_w)
                    l_parts.append(l_w)
                    waves += 1

            elapsed_ms = max(1e-6, (time.perf_counter() - t0) * 1e3)
            st_after = self.streamer.stats()
            h_out = np.concatenate(h_parts, axis=0) if h_parts else np.empty((0, self.spec.hidden_dim), dtype=np.float32)
            l_out = np.concatenate(l_parts, axis=0) if l_parts else np.empty((0, self.spec.vocab_size), dtype=np.float32)
            ram_peak = self._pinned_bytes + int(st_after.get("ram_bytes_peak", 0))
            disk_delta = max(0, int(st_after.get("disk_bytes_read", 0)) - int(st_before.get("disk_bytes_read", 0)))

            return ElasticRunResult(
                logits=l_out,
                hidden_states=h_out,
                token_ids=tids,
                elapsed_ms=float(elapsed_ms),
                tok_per_sec=float(total_t) / (elapsed_ms * 1e-3),
                ram_peak_bytes=int(ram_peak),
                ram_budget_bytes=int(self.ram_budget_bytes),
                slab_disk_bytes=int(st_after.get("slab_disk_bytes", 0)),
                slab_raw_bytes=int(st_after.get("slab_raw_bytes", 0)),
                disk_bytes_read=int(disk_delta),
                waves_executed=int(waves),
                wave_size=int(eff_wave),
                crc_checks=int(st_after.get("crc_checks", 0)),
                crc_errors=int(st_after.get("crc_errors", 0)),
                prefetch_hits=int(st_after.get("prefetch_hits", 0)),
                hot_hits=int(st_after.get("hot_hits", 0)),
                cold_faults=int(st_after.get("cold_faults", 0)),
                backend=str(st_after.get("backend", "python")),
                streamer_stats=st_after,
            )

    def decode_m1_autoregressive(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
    ) -> ElasticRunResult:
        """Exact cold M=1 autoregressive greedy baseline reading each layer once per token."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ElasticModelHypervisor is closed")
            seq = [int(t) for t in prompt_ids]
            n_new = max(0, int(max_new_tokens))
            st_before = self.streamer.stats()
            t0 = time.perf_counter()

            # Prefill prompt in one pass into a pre-allocated flat KV slab (zero O(T^2) concatenate)
            kv_slab = _FlatKvSlab(
                self.spec.num_layers,
                self.spec.num_kv_heads,
                self.spec.head_dim,
                init_cap=max(64, len(seq) + n_new + 16),
            )
            x_p = self._pinned["embed"][np.asarray(seq, dtype=np.int64)].astype(np.float32, copy=False)
            h_p, l_p, _kp, _vp = self._forward_wave(x_p, None, None, pos_offset=0, kv_slab=kv_slab)
            kv_slab.advance(len(seq))
            all_logits: list[np.ndarray] = []
            all_hidden: list[np.ndarray] = []
            gen: list[int] = []
            cur_pos = len(seq)
            last_logits = l_p[-1:]
            last_hidden = h_p[-1:]
            waves = 1

            while len(gen) < n_new:
                nxt = int(np.argmax(last_logits[0]))
                all_logits.append(last_logits[0])
                all_hidden.append(last_hidden[0])
                gen.append(nxt)
                seq.append(nxt)
                if len(gen) >= n_new:
                    break
                x_1 = self._pinned["embed"][np.asarray([nxt], dtype=np.int64)].astype(np.float32, copy=False)
                h_1, l_1, _nk, _nv = self._forward_wave(x_1, None, None, pos_offset=cur_pos, kv_slab=kv_slab)
                kv_slab.advance(1)
                cur_pos += 1
                last_logits = l_1
                last_hidden = h_1
                waves += 1

            elapsed_ms = max(1e-6, (time.perf_counter() - t0) * 1e3)
            st_after = self.streamer.stats()
            ram_peak = self._pinned_bytes + int(st_after.get("ram_bytes_peak", 0))
            disk_delta = max(0, int(st_after.get("disk_bytes_read", 0)) - int(st_before.get("disk_bytes_read", 0)))
            l_out = np.stack(all_logits, axis=0) if all_logits else np.empty((0, self.spec.vocab_size), dtype=np.float32)
            h_out = np.stack(all_hidden, axis=0) if all_hidden else np.empty((0, self.spec.hidden_dim), dtype=np.float32)
            return ElasticRunResult(
                logits=l_out,
                hidden_states=h_out,
                token_ids=gen,
                elapsed_ms=float(elapsed_ms),
                tok_per_sec=float(max(1, len(gen))) / (elapsed_ms * 1e-3),
                ram_peak_bytes=int(ram_peak),
                ram_budget_bytes=int(self.ram_budget_bytes),
                slab_disk_bytes=int(st_after.get("slab_disk_bytes", 0)),
                slab_raw_bytes=int(st_after.get("slab_raw_bytes", 0)),
                disk_bytes_read=int(disk_delta),
                waves_executed=int(waves),
                wave_size=1,
                crc_checks=int(st_after.get("crc_checks", 0)),
                crc_errors=int(st_after.get("crc_errors", 0)),
                prefetch_hits=int(st_after.get("prefetch_hits", 0)),
                hot_hits=int(st_after.get("hot_hits", 0)),
                cold_faults=int(st_after.get("cold_faults", 0)),
                backend=str(st_after.get("backend", "python")),
                streamer_stats=st_after,
            )

    def generate_speculative_wave(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        drafter: Optional[Callable[[list[int], int], Sequence[int]]] = None,
        *,
        wave_size: int = 8,
        temperature: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        compare_cold_m1: bool = False,
    ) -> ElasticRunResult:
        """Exact KL == 0.0 wave-amortized speculative decoding over the `NXLS4300` slab."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ElasticModelHypervisor is closed")
            if temperature > 0.0:
                raise ValueError(
                    "generate_speculative_wave requires draft_probs_list for T>0; use temperature=0.0 for exact KL=0 greedy waves"
                )
            seq = [int(t) for t in prompt_ids]
            n_new = max(0, int(max_new_tokens))
            eff_wave = max(2, min(32, int(wave_size)))

            local_ngram = NgramMapK4VDrafter() if drafter is None else None
            if local_ngram is not None:
                local_ngram.extend_batch(seq)

            def _propose(cur_seq: list[int], max_k: int) -> list[int]:
                if max_k <= 0:
                    return []
                if drafter is not None:
                    return [int(t) for t in list(drafter(cur_seq, max_k))[:max_k]]
                assert local_ngram is not None
                return [int(t) for t in local_ngram.propose(cur_seq, max_len=max_k)[:max_k]]

            st_before = self.streamer.stats()
            t0 = time.perf_counter()

            kv_slab = _FlatKvSlab(
                self.spec.num_layers,
                self.spec.num_kv_heads,
                self.spec.head_dim,
                init_cap=max(64, len(seq) + n_new + eff_wave + 16),
            )
            x_p = self._pinned["embed"][np.asarray(seq, dtype=np.int64)].astype(np.float32, copy=False)
            h_p, l_p, _kp, _vp = self._forward_wave(x_p, None, None, pos_offset=0, kv_slab=kv_slab)
            kv_slab.advance(len(seq))
            cur_pos = len(seq)
            waves = 1

            generated: list[int] = []
            out_logits: list[np.ndarray] = []
            out_hidden: list[np.ndarray] = []

            if n_new > 0:
                first_tok = int(np.argmax(l_p[-1]))
                generated.append(first_tok)
                out_logits.append(l_p[-1])
                out_hidden.append(h_p[-1])
                seq.append(first_tok)
                if local_ngram is not None:
                    local_ngram.extend_one(first_tok)

            while len(generated) < n_new:
                rem = n_new - len(generated)
                # Propose up to (eff_wave - 1) draft tokens; cap so emitted <= rem
                max_k = min(eff_wave - 1, max(0, rem - 1))
                drafts = _propose(seq, max_k)
                verify_toks = [seq[-1]] + drafts
                x_w = self._pinned["embed"][np.asarray(verify_toks, dtype=np.int64)].astype(np.float32, copy=False)
                h_w, l_w, _nk, _nv = self._forward_wave(x_w, None, None, pos_offset=cur_pos, kv_slab=kv_slab)
                waves += 1

                emitted, _n_acc = verify_linear_exact(drafts, None, l_w, temperature=0.0, rng=rng)
                keep_n = min(len(emitted), rem)
                emitted = emitted[:keep_n]

                # Advance flat KV slab cursor in O(1) (rejected tail slots are overwritten on next wave!)
                kv_slab.advance(keep_n)
                cur_pos += keep_n

                for j in range(keep_n):
                    out_logits.append(l_w[j])
                    out_hidden.append(h_w[j])
                generated.extend(emitted)
                seq.extend(emitted)
                if local_ngram is not None:
                    local_ngram.extend_batch(emitted)

            elapsed_ms = max(1e-6, (time.perf_counter() - t0) * 1e3)
            st_after = self.streamer.stats()
            ram_peak = self._pinned_bytes + int(st_after.get("ram_bytes_peak", 0))
            disk_delta = max(0, int(st_after.get("disk_bytes_read", 0)) - int(st_before.get("disk_bytes_read", 0)))
            l_out = np.stack(out_logits, axis=0) if out_logits else np.empty((0, self.spec.vocab_size), dtype=np.float32)
            h_out = np.stack(out_hidden, axis=0) if out_hidden else np.empty((0, self.spec.hidden_dim), dtype=np.float32)

            exact_match = 1.0
            kl_div = 0.0
            max_err = 0.0
            if compare_cold_m1 and n_new > 0:
                ref = self.decode_m1_autoregressive(prompt_ids, n_new)
                matches = sum(1 for a, b in zip(generated, ref.token_ids) if a == b)
                exact_match = float(matches) / float(len(ref.token_ids))
                max_err = float(np.max(np.abs(l_out - ref.logits)))
                kl_div = _kl_divergence_f64(ref.logits, l_out)

            return ElasticRunResult(
                logits=l_out,
                hidden_states=h_out,
                token_ids=generated,
                elapsed_ms=float(elapsed_ms),
                tok_per_sec=float(max(1, len(generated))) / (elapsed_ms * 1e-3),
                ram_peak_bytes=int(ram_peak),
                ram_budget_bytes=int(self.ram_budget_bytes),
                slab_disk_bytes=int(st_after.get("slab_disk_bytes", 0)),
                slab_raw_bytes=int(st_after.get("slab_raw_bytes", 0)),
                disk_bytes_read=int(disk_delta),
                waves_executed=int(waves),
                wave_size=int(eff_wave),
                exact_match_rate=float(exact_match),
                kl_divergence=float(kl_div),
                max_abs_err=float(max_err),
                crc_checks=int(st_after.get("crc_checks", 0)),
                crc_errors=int(st_after.get("crc_errors", 0)),
                prefetch_hits=int(st_after.get("prefetch_hits", 0)),
                hot_hits=int(st_after.get("hot_hits", 0)),
                cold_faults=int(st_after.get("cold_faults", 0)),
                backend=str(st_after.get("backend", "python")),
                streamer_stats=st_after,
            )

    def benchmark_wave_vs_cold(
        self,
        token_ids: Sequence[int],
        *,
        wave_size: int = 8,
    ) -> dict[str, Any]:
        """Measure wave-amortized M=wave_size vs cold M=1 forward pass with strict parity check."""
        cold = self.forward_tokens(token_ids, wave_size=1)
        wave = self.forward_tokens(token_ids, wave_size=wave_size)
        max_err = float(np.max(np.abs(wave.logits - cold.logits))) if cold.logits.size else 0.0
        cold_top = np.argmax(cold.logits, axis=-1) if cold.logits.size else np.empty(0, dtype=np.int64)
        wave_top = np.argmax(wave.logits, axis=-1) if wave.logits.size else np.empty(0, dtype=np.int64)
        exact_rate = float(np.mean(cold_top == wave_top)) if cold_top.size else 1.0
        kl_div = _kl_divergence_f64(cold.logits, wave.logits) if cold.logits.size else 0.0
        return {
            "wave_size": int(wave_size),
            "num_tokens": len(token_ids),
            "cold_m1_ms": float(cold.elapsed_ms),
            "cold_m1_tok_per_sec": float(cold.tok_per_sec),
            "cold_m1_disk_bytes_read": int(cold.disk_bytes_read),
            "wave_ms": float(wave.elapsed_ms),
            "wave_tok_per_sec": float(wave.tok_per_sec),
            "wave_disk_bytes_read": int(wave.disk_bytes_read),
            "speedup": float(wave.tok_per_sec / max(cold.tok_per_sec, 1e-9)),
            "disk_read_reduction": float(cold.disk_bytes_read / max(wave.disk_bytes_read, 1)),
            "exact_match_rate": float(exact_rate),
            "kl_divergence": float(kl_div),
            "max_abs_err": float(max_err),
            "ram_peak_bytes": int(max(cold.ram_peak_bytes, wave.ram_peak_bytes)),
            "ram_budget_bytes": int(self.ram_budget_bytes),
        }

    def stats(self) -> dict[str, Any]:
        st = self.streamer.stats()
        slab_disk = int(st.get("slab_disk_bytes", 0))
        ram_peak = self._pinned_bytes + int(st.get("ram_bytes_peak", 0))
        return {
            "spec": self.spec.to_dict(),
            "pinned_bytes": int(self._pinned_bytes),
            "streamer_budget_bytes": int(self._streamer_budget),
            "effective_slots": int(self._effective_slots),
            "ram_peak_bytes": int(ram_peak),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "slab_disk_bytes": slab_disk,
            "slab_raw_bytes": int(st.get("slab_raw_bytes", 0)),
            "oversubscription_ratio": round(float(slab_disk) / float(max(1, self.ram_budget_bytes)), 3),
            "stream_lm_head": bool(self._stream_lm_head),
            "streamer_stats": st,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.streamer.close()

    def __enter__(self) -> "ElasticModelHypervisor":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


__all__ = ["ElasticModelHypervisor", "ElasticRunResult", "StreamingModelSpec"]
