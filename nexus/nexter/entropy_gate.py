"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Entropy Gate.

Routes each tensor or byte block to its exact ``(hot_format, cold_format)`` pair
under a ``QualityBudget`` by combining native/NumPy multi-stride entropy probing,
BF16 exponent-plane entropy, kurtosis/outlier detection, and the canonical
``ThrashGuardFSM`` imported from ``nexus.core.planner``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import numpy as np

from nexus.core.planner import ThrashGuardFSM, probe_byte_entropy

QualityMode = Literal["lossless", "high_fidelity", "balanced", "compact"]

_PROTECTED_ROLES = frozenset(
    {"norm", "rmsnorm", "layernorm", "router", "gate_router", "moe_router", "bias", "scale"}
)
_HEAD_ROLES = frozenset({"lm_head", "embed", "embedding", "embed_tokens"})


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


@dataclass(frozen=True)
class QualityBudget:
    """Per-tensor or model-wide fidelity and bit-rate constraint."""

    mode: QualityMode = "lossless"
    min_cosine: float = 1.0
    max_bpw: float = 16.0
    prefer_compute_ready: bool = True

    @classmethod
    def lossless(cls, *, prefer_compute_ready: bool = True) -> QualityBudget:
        return cls("lossless", 1.0, 16.0, prefer_compute_ready)

    @classmethod
    def high_fidelity(cls, *, max_bpw: float = 8.0) -> QualityBudget:
        return cls("high_fidelity", 0.999, max_bpw, True)

    @classmethod
    def balanced(cls, *, max_bpw: float = 4.5) -> QualityBudget:
        return cls("balanced", 0.99, max_bpw, True)

    @classmethod
    def compact(cls, *, max_bpw: float = 2.5) -> QualityBudget:
        return cls("compact", 0.95, max_bpw, True)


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
        strides: Sequence[int] = (1, 2, 4, 8, 16),
    ) -> None:
        self.thrash_guard = thrash_guard if thrash_guard is not None else ThrashGuardFSM(h_high_bpb=h_high_bpb)
        self.h_high_bpb = float(h_high_bpb)
        self.h_exp_compressible_bpb = float(h_exp_compressible_bpb)
        self.min_quant_elems = max(1, int(min_quant_elems))
        self.outlier_sigma = float(outlier_sigma)
        self.outlier_kurtosis = float(outlier_kurtosis)
        self.strides = tuple(int(s) for s in strides if int(s) >= 1) or (1, 2, 4, 8, 16)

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
            return CodecDecision("raw_bytes", "raw_bypass", 0.0, 0.0, 0.0, 0.0, "EMPTY_PAYLOAD")

        h_raw, h_delta, stride = self.probe_bytes(data)
        action = "COMPRESS"
        if thrash_check:
            action, _ = self.thrash_guard.decide(data)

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
            )

        cold = "delta_bp" if (h_delta + 0.20 < h_raw) else "zlib"
        est_bpb = max(0.5, min(8.0, min(h_raw, h_delta) * 1.05))
        return CodecDecision(
            hot_format="raw_bytes",
            cold_format=cold,
            h_raw_bpb=round(h_raw, 4),
            h_exp_bpb=round(h_raw, 4),
            h_delta_bpb=round(h_delta, 4),
            est_cold_bpw=round(est_bpb, 3),
            reason="DELTA_ENTROPY_WIN" if cold == "delta_bp" else "COMPRESSIBLE_BYTES",
            best_stride=stride,
            thrash_state=self.thrash_guard.state,
        )

    def evaluate_tensor(
        self,
        arr: np.ndarray,
        budget: QualityBudget | None = None,
        *,
        role: str = "linear",
        thrash_check: bool = True,
    ) -> CodecDecision:
        """Select exact ``(hot_format, cold_format)`` for a weight/activation tensor."""
        b = budget if budget is not None else QualityBudget.lossless()
        role_l = str(role).strip().lower()
        t_arr = np.asarray(arr)
        is_small = t_arr.size < self.min_quant_elems or t_arr.ndim < 2

        # Never quantize norms, routers, biases, 1-D vectors, or tiny tensors.
        if role_l in _PROTECTED_ROLES or is_small:
            raw_fmt = "fp32" if t_arr.dtype == np.float32 else "raw_bf16"
            u16, _ = _to_bf16_u16_and_f32(t_arr) if t_arr.size else (np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32))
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
            )

        u16, f32 = _to_bf16_u16_and_f32(t_arr)
        raw_bf16 = u16.tobytes()
        h_raw, h_delta, stride = self.probe_bytes(raw_bf16)
        h_exp = self.probe_bf16_exponent_entropy(u16)

        thrash_action = "COMPRESS"
        if thrash_check:
            thrash_action, _ = self.thrash_guard.decide(raw_bf16)

        is_lossless = (
            b.mode == "lossless"
            or b.min_cosine >= 0.9999
            or (role_l in _HEAD_ROLES and b.mode == "lossless")
        )
        if is_lossless:
            if h_raw >= self.h_high_bpb or thrash_action == "BYPASS_RAW":
                if h_exp < self.h_exp_compressible_bpb and thrash_action != "BYPASS_RAW":
                    est = min(16.0, max(8.5, h_exp + 8.15))
                    return CodecDecision(
                        hot_format="bf16_x12" if b.prefer_compute_ready else "raw_bf16",
                        cold_format="nxar_rans",
                        h_raw_bpb=round(h_raw, 4),
                        h_exp_bpb=round(h_exp, 4),
                        h_delta_bpb=round(h_delta, 4),
                        est_cold_bpw=round(est, 3),
                        reason="LOSSLESS_LOW_EXP_ENTROPY",
                        best_stride=stride,
                        thrash_state=self.thrash_guard.state,
                    )
                return CodecDecision(
                    hot_format="raw_bf16",
                    cold_format="raw_bypass",
                    h_raw_bpb=round(h_raw, 4),
                    h_exp_bpb=round(h_exp, 4),
                    h_delta_bpb=round(h_delta, 4),
                    est_cold_bpw=16.0,
                    reason="LOSSLESS_INCOMPRESSIBLE_BYPASS",
                    best_stride=stride,
                    thrash_state=self.thrash_guard.state,
                )
            if h_exp < self.h_exp_compressible_bpb:
                est = min(16.0, max(8.5, h_exp + 8.15))
                return CodecDecision(
                    hot_format="bf16_x12",
                    cold_format="nxar_rans",
                    h_raw_bpb=round(h_raw, 4),
                    h_exp_bpb=round(h_exp, 4),
                    h_delta_bpb=round(h_delta, 4),
                    est_cold_bpw=round(est, 3),
                    reason="LOSSLESS_NXAR_RANS_EXP_WIN",
                    best_stride=stride,
                    thrash_state=self.thrash_guard.state,
                )
            return CodecDecision(
                hot_format="bf16_x12" if b.prefer_compute_ready else "raw_bf16",
                cold_format="zexp_zlib" if h_exp < 7.2 else "raw_bypass",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=round(min(16.0, max(8.5, h_exp + 8.4)) if h_exp < 7.2 else 16.0, 3),
                reason="LOSSLESS_ZEXP_FALLBACK" if h_exp < 7.2 else "LOSSLESS_HIGH_EXP_BYPASS",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
            )

        # Lossy quantization allowed under QualityBudget
        max_sigma, excess_kurt = self._distribution_stats(f32)
        cols = int(t_arr.shape[-1])
        if max_sigma > self.outlier_sigma or excess_kurt > self.outlier_kurtosis:
            cold = "nxar_rans" if (h_raw < self.h_high_bpb and thrash_action != "BYPASS_RAW") else "q8_0"
            return CodecDecision(
                hot_format="q8_0",
                cold_format=cold,
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=8.5,
                reason="HIGH_KURTOSIS_OR_OUTLIER_GUARD_Q8",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
            )

        if b.max_bpw <= 2.6:
            return CodecDecision(
                hot_format="tmac_q2",
                cold_format="tmac_q2",
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=2.25,
                reason="COMPACT_BUDGET_TMAC_Q2",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
            )

        if b.max_bpw <= 5.0 and cols % 256 == 0:
            fmt = "iq4_xs" if b.max_bpw <= 4.35 else "q4_k"
            est = 4.25 if fmt == "iq4_xs" else 4.5
            return CodecDecision(
                hot_format=fmt,
                cold_format=fmt,
                h_raw_bpb=round(h_raw, 4),
                h_exp_bpb=round(h_exp, 4),
                h_delta_bpb=round(h_delta, 4),
                est_cold_bpw=est,
                reason=f"SUPERBLOCK_ALIGNED_{fmt.upper()}",
                best_stride=stride,
                thrash_state=self.thrash_guard.state,
            )

        return CodecDecision(
            hot_format="q4_0",
            cold_format="q4_0",
            h_raw_bpb=round(h_raw, 4),
            h_exp_bpb=round(h_exp, 4),
            h_delta_bpb=round(h_delta, 4),
            est_cold_bpw=4.5,
            reason="DEFAULT_LOSSY_Q4_0",
            best_stride=stride,
            thrash_state=self.thrash_guard.state,
        )


__all__ = [
    "CodecDecision",
    "EntropyGate",
    "QualityBudget",
    "QualityMode",
]
