"""NEXUS v42.0 OMEGA — Nexter v5.1 Entropy Gate.

Routes each tensor, opaque byte block, or KV-cache page to its exact
``(hot_format, cold_format, codec_id, qtype, enc_flags)`` decision under a
``QualityBudget`` by combining native/NumPy multi-stride entropy probing,
BF16 exponent-plane entropy, sign-magnitude monotonic temporal-delta entropy
for KV pages, kurtosis/outlier detection, and the canonical ``ThrashGuardFSM``
imported from ``nexus.core.planner``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import numpy as np

from nexus.core.planner import ThrashGuardFSM, probe_byte_entropy

from .spec import (
    CODEC_BPW,
    CODEC_DELTA_BP,
    CODEC_DELTA_BP_P5,
    CODEC_NXAR_V9,
    CODEC_NXQ2_E8,
    CODEC_NXQ2_H,
    CODEC_NXQ4_H,
    CODEC_NXQ_MIX,
    CODEC_QUANT_IQ1_S,
    CODEC_QUANT_IQ2_XS,
    CODEC_QUANT_IQ2_XXS,
    CODEC_QUANT_IQ3_S,
    CODEC_QUANT_IQ4_XS,
    CODEC_QUANT_Q4_0,
    CODEC_QUANT_Q4_0_4X4,
    CODEC_QUANT_Q4_K,
    CODEC_QUANT_Q6_K,
    CODEC_QUANT_Q8,
    CODEC_QUANT_TMAC_Q2,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_SPLIT,
    CODEC_ZLIB,
    FLAG_ZERO_RAM_REPACK,
    _probe_cpu_topology,
    codec_to_qtype,
)

QualityMode = Literal[
    "lossless",
    "near_lossless",
    "high_fidelity",
    "balanced",
    "compact",
    "ultra_compact",
]

# Native encoder flag constants (match nexus.native_ffi)
_NXAR_ENC_FAST_HIST = 2
_NXAR_ENC_FORCE_V9 = 4
_NXAR_ENC_V9_FLAGS = _NXAR_ENC_FORCE_V9 | _NXAR_ENC_FAST_HIST  # 6
_DB_PRED_MASK_P5 = 1 << 5  # 32

_PROTECTED_ROLES = frozenset(
    {
        "norm",
        "rmsnorm",
        "layernorm",
        "pre_norm",
        "post_norm",
        "qk_norm",
        "router",
        "gate_router",
        "moe_router",
        "bias",
        "scale",
    }
)
_PROTECTED_SUFFIXES: tuple[str, ...] = (
    "_norm",
    ".norm",
    "_rmsnorm",
    ".rmsnorm",
    "_layernorm",
    ".layernorm",
    "pre_norm",
    "post_norm",
    "qk_norm",
    "_router",
    ".router",
    "_bias",
    ".bias",
    "_scale",
    ".scale",
)
_HEAD_ROLES = frozenset({"lm_head", "embed", "embedding", "embed_tokens", "wte", "output_head"})

_KV_SAMPLE_ELEMS = 32_768


def _is_protected_role(role_l: str) -> bool:
    return role_l in _PROTECTED_ROLES or role_l.endswith(_PROTECTED_SUFFIXES)


def _get_native_entropy_probe():
    try:
        from nexus import native_ffi as ffi

        return getattr(ffi, "entropy_probe_bytes", None)
    except Exception:
        return None


def _shannon_entropy_u8(sample: np.ndarray) -> float:
    if sample.size == 0:
        return 0.0
    counts = np.bincount(sample.ravel(), minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(sample.size)
    return float(-np.sum(probs * np.log2(probs)))


def _to_bf16_u16_and_f32(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if arr.dtype == np.uint16:
        u16 = np.ascontiguousarray(arr, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return u16, f32
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    u16 = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        u16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), u16)
    return u16, f32


def _normalize_kv_htd_u16(page: np.ndarray) -> np.ndarray:
    """Convert an arbitrary KV page tensor to canonical ``(H, T, D)`` BF16 ``uint16``."""
    arr = np.asarray(page)
    if arr.size == 0:
        return np.empty((0, 0, 0), dtype=np.uint16)
    u16, _ = _to_bf16_u16_and_f32(arr)
    if u16.ndim == 1:
        return u16.reshape(1, u16.shape[0], 1)
    if u16.ndim == 2:
        return u16.reshape(1, u16.shape[0], u16.shape[1])
    if u16.ndim == 3:
        return u16
    return u16.reshape(-1, u16.shape[-2], u16.shape[-1])


def _bf16_temporal_delta_sample(page_htd: np.ndarray, max_elems: int = _KV_SAMPLE_ELEMS) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_u16_sample, mono_tdelta_u16_sample)`` along temporal axis ``T``."""
    h, t, d = page_htd.shape
    if h == 0 or t < 2 or d == 0:
        raw_flat = page_htd.ravel()
        if raw_flat.size > max_elems:
            raw_flat = raw_flat[:: max(1, raw_flat.size // max_elems)][:max_elems]
        return np.ascontiguousarray(raw_flat, dtype=np.uint16), np.empty(0, dtype=np.uint16)

    # Slice heads/dims before computing deltas on very large pages so adjacent T pairs stay intact
    sub = page_htd
    if h * t * d > max_elems * 2:
        d_step = max(1, d // min(d, max(1, max_elems // max(2, t))))
        sub = sub[:, :, ::d_step]
        if sub.shape[0] * sub.shape[1] * sub.shape[2] > max_elems * 2:
            h_lim = max(1, (max_elems * 2) // max(1, sub.shape[1] * sub.shape[2]))
            sub = sub[:h_lim, :, :]
        if sub.shape[0] * sub.shape[1] * sub.shape[2] > max_elems * 2:
            t_lim = max(2, (max_elems * 2) // max(1, sub.shape[0] * sub.shape[2]))
            sub = sub[:, :t_lim, :]

    mask = np.where((sub & np.uint16(0x8000)) != 0, np.uint16(0xFFFF), np.uint16(0x8000))
    mono = np.bitwise_xor(sub, mask).astype(np.uint16, copy=False)
    tdelta = (mono[:, 1:, :] - mono[:, :-1, :]).astype(np.uint16, copy=False)

    raw_s = sub.ravel()
    if raw_s.size > max_elems:
        raw_s = raw_s[:: max(1, raw_s.size // max_elems)][:max_elems]
    td_s = tdelta.ravel()
    if td_s.size > max_elems:
        td_s = td_s[:: max(1, td_s.size // max_elems)][:max_elems]
    return np.ascontiguousarray(raw_s, dtype=np.uint16), np.ascontiguousarray(td_s, dtype=np.uint16)


@dataclass(frozen=True)
class QualityBudget:
    """Per-tensor or model-wide fidelity and bit-rate constraint."""

    mode: QualityMode = "lossless"
    min_cosine: float = 1.0
    max_bpw: float = 16.0
    prefer_compute_ready: bool = True
    prefer_lattice: bool = False

    @classmethod
    def lossless(cls, *, prefer_compute_ready: bool = True) -> QualityBudget:
        return cls("lossless", 1.0, 16.0, prefer_compute_ready)

    @classmethod
    def near_lossless(cls, *, max_bpw: float = 6.6) -> QualityBudget:
        return cls("near_lossless", 0.997, max_bpw, True)

    @classmethod
    def high_fidelity(cls, *, max_bpw: float = 8.0) -> QualityBudget:
        return cls("high_fidelity", 0.999, max_bpw, True)

    @classmethod
    def balanced(cls, *, max_bpw: float = 4.5) -> QualityBudget:
        return cls("balanced", 0.99, max_bpw, True)

    @classmethod
    def compact(cls, *, max_bpw: float = 2.5) -> QualityBudget:
        return cls("compact", 0.95, max_bpw, True)

    @classmethod
    def ultra_compact(cls, *, max_bpw: float = 2.1) -> QualityBudget:
        return cls("ultra_compact", 0.92, max_bpw, True)

    @classmethod
    def e8_lattice(cls, max_bpw: float = 2.5) -> QualityBudget:
        return cls("ultra_compact", 0.95, max_bpw, True, prefer_lattice=True)


@dataclass(frozen=True)
class CodecDecision:
    """Entropy-gated hot (compute) and cold (vault) representation decision."""

    hot_format: str
    cold_format: str
    h_raw_bpb: float
    h_exp_bpb: float
    h_delta_bpb: float
    est_cold_bpw: float
    reason: str
    best_stride: int = 1
    thrash_state: str = "NORMAL"
    codec_id: int = CODEC_RAW
    qtype: int | None = None
    enc_flags: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EntropyGate:
    """Adaptive entropy-based codec selector backed by ``ThrashGuardFSM``."""

    def __init__(
        self,
        thrash_guard: ThrashGuardFSM | None = None,
        *,
        h_high_bpb: float = 7.75,
        h_exp_compressible_bpb: float = 5.5,
        min_quant_elems: int = 4096,
        outlier_sigma: float = 6.0,
        outlier_kurtosis: float = 12.0,
        nxq_kurtosis_threshold: float = 6.0,
        strides: Sequence[int] = (1, 2, 4, 8, 16),
        is_weak_cpu_edge: bool | None = None,
        prefer_zero_ram_repack: bool | None = None,
        kv_delta_gain_bpb: float = 0.25,
        use_nxar_v9: bool = True,
        prefer_e8_lattice: bool = False,
    ) -> None:
        self.thrash_guard = thrash_guard if thrash_guard is not None else ThrashGuardFSM(h_high_bpb=h_high_bpb)
        self.h_high_bpb = float(h_high_bpb)
        self.h_exp_compressible_bpb = float(h_exp_compressible_bpb)
        self.min_quant_elems = max(1, int(min_quant_elems))
        self.outlier_sigma = float(outlier_sigma)
        self.outlier_kurtosis = float(outlier_kurtosis)
        self.nxq_kurtosis_threshold = float(nxq_kurtosis_threshold)
        self.strides = tuple(int(s) for s in strides if int(s) >= 1) or (1, 2, 4, 8, 16)
        if is_weak_cpu_edge is None:
            self.is_weak_cpu_edge = bool(_probe_cpu_topology().get("is_weak_cpu_edge", False))
        else:
            self.is_weak_cpu_edge = bool(is_weak_cpu_edge)
        self.prefer_zero_ram_repack = (
            bool(prefer_zero_ram_repack) if prefer_zero_ram_repack is not None else None
        )
        self.kv_delta_gain_bpb = float(kv_delta_gain_bpb)
        self.use_nxar_v9 = bool(use_nxar_v9)
        self.prefer_e8_lattice = bool(prefer_e8_lattice)

    def probe_bytes(self, data: bytes | bytearray | memoryview) -> tuple[float, float, int]:
        """Return ``(h_raw_bpb, h_delta_bpb, best_stride)`` via native FFI or NumPy."""
        if len(data) == 0:
            return 0.0, 0.0, self.strides[0]
        native_fn = _get_native_entropy_probe()
        if callable(native_fn):
            try:
                res = native_fn(data)
                if isinstance(res, dict):
                    return (
                        float(res.get("h_raw_bpb", res.get("h_raw", 8.0))),
                        float(res.get("h_delta_best_bpb", res.get("h_delta", 8.0))),
                        int(res.get("best_stride", 1)),
                    )
                if isinstance(res, (tuple, list)) and len(res) >= 2:
                    return float(res[0]), float(res[1]), int(res[2]) if len(res) >= 3 else 1
            except Exception:
                pass
        return probe_byte_entropy(data, strides=self.strides)

    @staticmethod
    def probe_bf16_exponent_entropy(u16: np.ndarray) -> float:
        """Compute Shannon entropy (0..8 bpb) of IEEE-754 BF16 exponent bytes."""
        flat = np.asarray(u16, dtype=np.uint16).ravel()
        if flat.size == 0:
            return 0.0
        if flat.size > 65_536:
            step = max(1, flat.size // 65_536)
            flat = flat[::step]
        exp_byte = ((flat >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        return _shannon_entropy_u8(exp_byte)

    @staticmethod
    def _distribution_stats(f32: np.ndarray) -> tuple[float, float]:
        """Return ``(max_sigma, excess_kurtosis)`` for finite values."""
        flat = np.asarray(f32, dtype=np.float32).ravel()
        if flat.size == 0:
            return 0.0, 0.0
        if flat.size > 65_536:
            step = max(1, flat.size // 65_536)
            flat = flat[::step]
        finite = flat[np.isfinite(flat)].astype(np.float64)
        if finite.size < 4:
            return 0.0, 0.0
        mean = float(np.mean(finite))
        centered = finite - mean
        var = float(np.mean(centered * centered))
        if var <= 1e-24:
            return 0.0, 0.0
        std = var ** 0.5
        max_sigma = float(np.max(np.abs(centered)) / std)
        m4 = float(np.mean(centered ** 4))
        excess_kurt = (m4 / (var * var)) - 3.0
        return max_sigma, excess_kurt

    def evaluate_bytes(
        self,
        data: bytes | bytearray | memoryview,
        budget: QualityBudget | None = None,
        *,
        thrash_check: bool = True,
    ) -> CodecDecision:
        """Decide cold storage format for an opaque byte blob."""
        del budget
        if len(data) == 0:
            return CodecDecision(
                "raw_bytes",
                "raw_bypass",
                0.0,
                0.0,
                0.0,
                0.0,
                "EMPTY_PAYLOAD",
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        h_raw, h_delta, stride = self.probe_bytes(data)
        action = "COMPRESS"
        if thrash_check:
            action, _ = self.thrash_guard.decide_from_entropy(h_raw, h_delta, stride)

        if action == "BYPASS_RAW" or (h_raw >= self.h_high_bpb and h_delta >= self.h_high_bpb):
            return CodecDecision(
                hot_format="raw_bytes",
                cold_format="raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_raw, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=8.0,
                reason="INCOMPRESSIBLE_OR_THRASH_GUARD",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        is_delta = h_delta + 0.20 < h_raw
        cold = "delta_bp" if is_delta else "zlib"
        cid = CODEC_DELTA_BP if is_delta else CODEC_ZLIB
        est_bpb = max(0.5, min(8.0, min(h_raw, h_delta) * 1.05))
        return CodecDecision(
            hot_format="raw_bytes",
            cold_format=cold,
            h_raw_bpb=round(h_raw, 4),
            h_exp_bpb=round(h_raw, 4),
            h_delta_bpb=round(h_delta, 4),
            est_cold_bpw=round(est_bpb, 3),
            reason="DELTA_ENTROPY_WIN" if is_delta else "COMPRESSIBLE_BYTES",
            best_stride=stride,
            thrash_state=self.thrash_guard.state,
            codec_id=cid,
            qtype=None,
            enc_flags=0,
        )

    def evaluate_tensor(
        self,
        arr: np.ndarray,
        budget: QualityBudget | None = None,
        *,
        role: str = "linear",
        thrash_check: bool = True,
        is_weak_cpu_edge: bool | None = None,
        prefer_zero_ram_repack: bool | None = None,
        prefer_e8_lattice: bool | None = None,
    ) -> CodecDecision:
        """Select exact ``(hot_format, cold_format, codec_id, qtype, enc_flags)`` for a tensor."""
        b = budget if budget is not None else QualityBudget.lossless()
        role_l = str(role).strip().lower()
        t_arr = np.asarray(arr)
        is_small = t_arr.size < self.min_quant_elems or t_arr.ndim < 2

        eff_weak = self.is_weak_cpu_edge if is_weak_cpu_edge is None else bool(is_weak_cpu_edge)
        eff_lattice = bool(
            b.prefer_lattice or (self.prefer_e8_lattice if prefer_e8_lattice is None else prefer_e8_lattice)
        )
        if prefer_zero_ram_repack is not None:
            use_4x4 = bool(prefer_zero_ram_repack)
        elif self.prefer_zero_ram_repack is not None:
            use_4x4 = bool(self.prefer_zero_ram_repack)
        else:
            use_4x4 = eff_weak

        # Never quantize norms, routers, biases, scales, 1-D vectors, or tiny tensors.
        if _is_protected_role(role_l) or is_small:
            raw_fmt = "fp32" if t_arr.dtype == np.float32 else "raw_bf16"
            u16, _ = (
                _to_bf16_u16_and_f32(t_arr)
                if t_arr.size
                else (np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32))
            )
            h_exp = self.probe_bf16_exponent_entropy(u16)
            raw_bytes = t_arr.tobytes()
            h_raw, h_delta, stride = self.probe_bytes(raw_bytes) if raw_bytes else (0.0, 0.0, 1)
            bpw = 32.0 if raw_fmt == "fp32" else 16.0
            return CodecDecision(
                hot_format=raw_fmt,
                cold_format="raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=bpw,
                reason="PROTECTED_ROLE_OR_SMALL_TENSOR",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        u16, f32 = _to_bf16_u16_and_f32(t_arr)
        raw_bf16 = u16.tobytes()
        h_raw, h_delta, stride = self.probe_bytes(raw_bf16)
        h_exp = self.probe_bf16_exponent_entropy(u16)

        thrash_action = "COMPRESS"
        if thrash_check:
            # BF16 exponent entropy captures ZEXP/NXAR-v9 compressibility even when mantissas look uniform.
            h_eff = min(h_raw, h_exp)
            thrash_action, _ = self.thrash_guard.decide_from_entropy(h_eff, h_delta, stride)

        def _make_quant(
            fmt: str,
            cid: int,
            reason: str,
            *,
            cold_fmt: str | None = None,
            enc_flags: int = 0,
            est_bpw: float | None = None,
        ) -> CodecDecision:
            return CodecDecision(
                hot_format=fmt,
                cold_format=fmt if cold_fmt is None else cold_fmt,
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=CODEC_BPW[cid] if est_bpw is None else est_bpw,
                reason=reason,
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=cid,
                qtype=codec_to_qtype(cid),
                enc_flags=enc_flags,
            )

        def _raw_fallback(reason: str) -> CodecDecision:
            return CodecDecision(
                hot_format="raw_bf16",
                cold_format="raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=16.0,
                reason=reason,
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        is_lossless = b.mode == "lossless" or b.min_cosine >= 0.9999
        if is_lossless:
            if thrash_action == "BYPASS_RAW":
                return _raw_fallback("LOSSLESS_THRASH_GUARD_BYPASS")
            if h_exp < self.h_exp_compressible_bpb:
                est = min(16.0, max(8.5, h_exp + (7.95 if self.use_nxar_v9 else 8.15)))
                cold_fmt = "nxar_v9" if self.use_nxar_v9 else "nxar_rans"
                cid = CODEC_NXAR_V9 if self.use_nxar_v9 else CODEC_RANS_LOHI
                eflags = _NXAR_ENC_V9_FLAGS if self.use_nxar_v9 else 0
                reason = (
                    "LOSSLESS_LOW_EXP_ENTROPY"
                    if h_raw >= self.h_high_bpb
                    else "LOSSLESS_NXAR_V9_EXP_WIN" if self.use_nxar_v9 else "LOSSLESS_NXAR_RANS_EXP_WIN"
                )
                return CodecDecision(
                    hot_format="bf16_x12" if b.prefer_compute_ready else "raw_bf16",
                    cold_format=cold_fmt,
                    h_raw_bpb=round(h_raw, 4),
                    h_exp_bpb=round(h_exp, 4),
                    h_delta_bpb=round(h_delta, 4),
                    est_cold_bpw=round(est, 3),
                    reason=reason,
                    best_stride=stride,
                    thrash_state=self.thrash_guard.state,
                    codec_id=cid,
                    qtype=None,
                    enc_flags=eflags,
                )
            if h_raw >= self.h_high_bpb or h_exp >= 7.2:
                return _raw_fallback(
                    "LOSSLESS_INCOMPRESSIBLE_BYPASS" if h_raw >= self.h_high_bpb else "LOSSLESS_HIGH_EXP_BYPASS"
                )
            return CodecDecision(
                hot_format="bf16_x12" if b.prefer_compute_ready else "raw_bf16",
                cold_format="zexp_zlib",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=round(min(16.0, max(8.5, h_exp + 8.4)), 3),
                reason="LOSSLESS_ZEXP_FALLBACK",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_ZEXP_SPLIT,
                qtype=None,
                enc_flags=0,
            )

        # Lossy quantization allowed under QualityBudget
        cols = int(t_arr.shape[-1])
        rows = int(t_arr.size // max(1, cols))
        align_32 = cols % 32 == 0
        align_64 = cols % 64 == 0
        align_256 = cols % 256 == 0

        # Guard A: embeddings / output heads never drop below Q6_K (or Q8_0 if not 256-aligned)
        if role_l in _HEAD_ROLES:
            if b.max_bpw >= 8.5 and align_32:
                return _make_quant("q8_0", CODEC_QUANT_Q8, "HEAD_ROLE_GUARD_Q8_0")
            if align_256:
                return _make_quant("q6_k", CODEC_QUANT_Q6_K, "HEAD_ROLE_GUARD_Q6_K")
            if align_32:
                return _make_quant("q8_0", CODEC_QUANT_Q8, "HEAD_ROLE_GUARD_Q8_0")
            return _raw_fallback("HEAD_ROLE_UNALIGNED_BYPASS")

        # Guard B: heavy-tailed / outlier tensors route to FWHT-32 NXQ under sub-6.5625 budgets, else Q8_0
        bpw_max = float(b.max_bpw)
        max_sigma, excess_kurt = self._distribution_stats(f32)
        if excess_kurt > self.nxq_kurtosis_threshold and bpw_max < 6.5625 and align_32:
            if bpw_max <= 3.0:
                if b.mode == "ultra_compact" or eff_lattice:
                    return _make_quant("nxq2_e8", CODEC_NXQ2_E8, "HIGH_KURTOSIS_FWHT_NXQ2_E8")
                return _make_quant("nxq2_h", CODEC_NXQ2_H, "HIGH_KURTOSIS_FWHT_NXQ2_H")
            if bpw_max <= 3.5 and eff_lattice:
                return _make_quant("nxq_mix", CODEC_NXQ_MIX, "HIGH_KURTOSIS_FWHT_NXQ_MIX")
            return _make_quant("nxq4_h", CODEC_NXQ4_H, "HIGH_KURTOSIS_FWHT_NXQ4_H")
        if max_sigma > self.outlier_sigma or excess_kurt > self.outlier_kurtosis:
            if align_32:
                if h_raw < self.h_high_bpb and thrash_action != "BYPASS_RAW":
                    cold = "nxar_v9" if self.use_nxar_v9 else "nxar_rans"
                    eflags = _NXAR_ENC_V9_FLAGS if self.use_nxar_v9 else 0
                else:
                    cold = "q8_0"
                    eflags = 0
                return _make_quant(
                    "q8_0",
                    CODEC_QUANT_Q8,
                    "HIGH_KURTOSIS_OR_OUTLIER_GUARD_Q8",
                    cold_fmt=cold,
                    enc_flags=eflags,
                )
            return _raw_fallback("OUTLIER_UNALIGNED_BYPASS")

        def _q4_0_or_4x4(reason_4x4: str, reason_q4: str) -> CodecDecision:
            if use_4x4 and rows >= 4 and align_32:
                return _make_quant(
                    "q4_0_4x4",
                    CODEC_QUANT_Q4_0_4X4,
                    reason_4x4,
                    enc_flags=FLAG_ZERO_RAM_REPACK,
                )
            if align_32:
                return _make_quant("q4_0", CODEC_QUANT_Q4_0, reason_q4)
            return _raw_fallback("UNALIGNED_BYPASS")

        # Full v42 quantization ladder
        if bpw_max >= 8.5:
            if align_32:
                return _make_quant("q8_0", CODEC_QUANT_Q8, "HIGH_FIDELITY_Q8_0")
            return _raw_fallback("UNALIGNED_BYPASS")

        if 6.5625 <= bpw_max < 8.5:
            if align_256:
                return _make_quant("q6_k", CODEC_QUANT_Q6_K, "SUPERBLOCK_ALIGNED_Q6_K")
            if b.mode in ("high_fidelity", "near_lossless"):
                if align_32:
                    return _make_quant("q8_0", CODEC_QUANT_Q8, "HIGH_FIDELITY_GUARD_Q8_0")
                return _raw_fallback("UNALIGNED_BYPASS")
            return _q4_0_or_4x4("ZERO_RAM_REPACK_Q4_0_4X4", "DEFAULT_LOSSY_Q4_0")

        if eff_lattice and align_32:
            if (1.75 < bpw_max <= 2.8) or (b.mode == "ultra_compact" and bpw_max >= 2.0):
                return _make_quant("nxq2_e8", CODEC_NXQ2_E8, "E8_LATTICE_NXQ2_E8")
            if 2.8 < bpw_max <= 3.6:
                return _make_quant("nxq_mix", CODEC_NXQ_MIX, "E8_LATTICE_NXQ_MIX")

        if bpw_max <= 1.75:
            if align_256:
                return _make_quant("iq1_s", CODEC_QUANT_IQ1_S, "ULTRA_COMPACT_IQ1_S")
            if align_64:
                return _make_quant("tmac_q2", CODEC_QUANT_TMAC_Q2, "COMPACT_BUDGET_TMAC_Q2")
            if align_32:
                return _make_quant("q4_0", CODEC_QUANT_Q4_0, "FALLBACK_Q4_0")
            return _raw_fallback("UNALIGNED_BYPASS")

        if 1.75 < bpw_max <= 2.15:
            if align_256:
                return _make_quant("iq2_xxs", CODEC_QUANT_IQ2_XXS, "ULTRA_COMPACT_IQ2_XXS")
            if align_64:
                return _make_quant("tmac_q2", CODEC_QUANT_TMAC_Q2, "COMPACT_BUDGET_TMAC_Q2")
            if align_32:
                return _make_quant("q4_0", CODEC_QUANT_Q4_0, "FALLBACK_Q4_0")
            return _raw_fallback("UNALIGNED_BYPASS")

        if 2.15 < bpw_max <= 2.6:
            if align_256 and bpw_max >= 2.3125:
                return _make_quant("iq2_xs", CODEC_QUANT_IQ2_XS, "COMPACT_SUPERBLOCK_IQ2_XS")
            if align_256:
                return _make_quant("iq2_xxs", CODEC_QUANT_IQ2_XXS, "COMPACT_SUPERBLOCK_IQ2_XXS")
            if align_64:
                return _make_quant("tmac_q2", CODEC_QUANT_TMAC_Q2, "COMPACT_BUDGET_TMAC_Q2")
            if align_32:
                return _make_quant("q4_0", CODEC_QUANT_Q4_0, "FALLBACK_Q4_0")
            return _raw_fallback("UNALIGNED_BYPASS")

        if 2.6 < bpw_max <= 3.8:
            if align_256 and bpw_max >= 3.4375:
                return _make_quant("iq3_s", CODEC_QUANT_IQ3_S, "SUPERBLOCK_ALIGNED_IQ3_S")
            if align_256:
                return _make_quant("iq2_xs", CODEC_QUANT_IQ2_XS, "SUPERBLOCK_ALIGNED_IQ2_XS")
            if align_64:
                return _make_quant("tmac_q2", CODEC_QUANT_TMAC_Q2, "COMPACT_BUDGET_TMAC_Q2")
            if align_32:
                return _make_quant("q4_0", CODEC_QUANT_Q4_0, "FALLBACK_Q4_0")
            return _raw_fallback("UNALIGNED_BYPASS")

        if 3.8 < bpw_max <= 4.35:
            if align_256 and bpw_max >= 4.25:
                return _make_quant("iq4_xs", CODEC_QUANT_IQ4_XS, "SUPERBLOCK_ALIGNED_IQ4_XS")
            if align_256:
                return _make_quant("iq3_s", CODEC_QUANT_IQ3_S, "SUPERBLOCK_ALIGNED_IQ3_S")
            return _q4_0_or_4x4("ZERO_RAM_REPACK_Q4_0_4X4", "DEFAULT_LOSSY_Q4_0")

        # 4.35 < bpw_max < 6.5625
        if use_4x4 and rows >= 4 and align_32:
            return _make_quant(
                "q4_0_4x4",
                CODEC_QUANT_Q4_0_4X4,
                "ZERO_RAM_REPACK_Q4_0_4X4",
                enc_flags=FLAG_ZERO_RAM_REPACK,
            )
        if align_256:
            return _make_quant("q4_k", CODEC_QUANT_Q4_K, "SUPERBLOCK_ALIGNED_Q4_K")
        if align_32:
            return _make_quant("q4_0", CODEC_QUANT_Q4_0, "DEFAULT_LOSSY_Q4_0")
        return _raw_fallback("UNALIGNED_BYPASS")

    def evaluate_kv_page(
        self,
        k_page: np.ndarray,
        v_page: np.ndarray | None = None,
        *,
        budget: QualityBudget | None = None,
        kv_mode: str = "bf16_exact",
        thrash_check: bool = True,
    ) -> CodecDecision:
        """Route a KV-cache page using sign-magnitude monotonic temporal-delta entropy."""
        del budget
        k_htd = _normalize_kv_htd_u16(k_page)
        if k_htd.size == 0:
            return CodecDecision(
                hot_format=str(kv_mode),
                cold_format="raw_bypass",
                h_raw_bpb=0.0,
                h_exp_bpb=0.0,
                h_delta_bpb=0.0,
                est_cold_bpw=0.0,
                reason="EMPTY_KV_PAGE",
                best_stride=1,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        if v_page is not None:
            v_htd = _normalize_kv_htd_u16(v_page)
        else:
            v_htd = np.empty((0, 0, 0), dtype=np.uint16)

        if v_htd.size > 0:
            per_half = max(1, _KV_SAMPLE_ELEMS // 2)
            k_raw_s, k_td_s = _bf16_temporal_delta_sample(k_htd, max_elems=per_half)
            v_raw_s, v_td_s = _bf16_temporal_delta_sample(v_htd, max_elems=per_half)
            raw_s = np.concatenate([k_raw_s, v_raw_s])
            td_s = np.concatenate([k_td_s, v_td_s]) if (k_td_s.size or v_td_s.size) else np.empty(0, dtype=np.uint16)
        else:
            raw_s, td_s = _bf16_temporal_delta_sample(k_htd, max_elems=_KV_SAMPLE_ELEMS)

        raw_bytes = raw_s.tobytes()
        h_raw, _, stride = self.probe_bytes(raw_bytes)
        h_exp = self.probe_bf16_exponent_entropy(raw_s)

        if td_s.size == 0:
            return CodecDecision(
                hot_format=str(kv_mode),
                cold_format="raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_raw, 4),
                est_cold_bpw=16.0,
                reason="KV_PAGE_SINGLE_STEP_BYPASS",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        h_tdelta_bpb = _shannon_entropy_u8(td_s.view(np.uint8))

        thrash_action = "COMPRESS"
        if thrash_check:
            thrash_action, _ = self.thrash_guard.decide_from_entropy(h_tdelta_bpb, h_tdelta_bpb, 1)

        if thrash_action == "BYPASS_RAW":
            return CodecDecision(
                hot_format=str(kv_mode),
                cold_format="raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_tdelta_bpb, 4),
                est_cold_bpw=16.0,
                reason="KV_THRASH_GUARD_BYPASS",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_RAW,
                qtype=None,
                enc_flags=0,
            )

        delta_win = (h_tdelta_bpb + self.kv_delta_gain_bpb < h_raw) or (h_tdelta_bpb < 0.5)
        if delta_win and h_tdelta_bpb < self.h_high_bpb:
            est_bpw = max(0.5, min(16.0, 2.0 * h_tdelta_bpb * 1.05))
            return CodecDecision(
                hot_format=str(kv_mode),
                cold_format="delta_bp_p5",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_tdelta_bpb, 4),
                est_cold_bpw=round(est_bpw, 3),
                reason="KV_TEMPORAL_DELTA_P5_WIN",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
                codec_id=CODEC_DELTA_BP_P5,
                qtype=None,
                enc_flags=_DB_PRED_MASK_P5,
            )

        return CodecDecision(
            hot_format=str(kv_mode),
            cold_format="raw_bypass",
            h_raw_bpb=round(h_raw, 4),
            h_exp_bpb=round(h_exp, 4),
            h_delta_bpb=round(h_tdelta_bpb, 4),
            est_cold_bpw=16.0,
            reason="KV_INCOMPRESSIBLE_BYPASS",
            best_stride=stride,
            thrash_state=self.thrash_guard.state,
            codec_id=CODEC_RAW,
            qtype=None,
            enc_flags=0,
        )


__all__ = [
    "CodecDecision",
    "EntropyGate",
    "QualityBudget",
    "QualityMode",
]
