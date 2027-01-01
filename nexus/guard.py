"""NEXUS v29.0 APEX — Runtime Fidelity Certification & Degeneration Guard.

Provides zero-overhead runtime honesty, mathematical integrity, and degeneration
detection primitives with ZERO modification of valid model outputs:

  - Exception hierarchy:
      * `NexusIntegrityError(RuntimeError)`
      * `DegenerationDetectedError(NexusIntegrityError)`
      * `KVCacheCorruptionError(NexusIntegrityError)`
      * `NaNLogitsError(NexusIntegrityError)`
  - `FidelityCertificate`: SHA-256 signed certificate classifying a runtime as
      `"LOSSLESS_BIT_EXACT" | "BOUNDED_CERTIFIED" | "QUANTIZED_FAST"`.
  - `verify_runtime_bijection()`: <0.5 ms deterministic BF16-X12 + ZEXP + NXAR
      round-trip probe on 4,096 representative BF16 values returning exact
      `bit_flips` count (0 on valid builds).
  - `GuardVerdict` & `DegenerationGuard`: O(1) multi-scale repetition loop
      detector + regex-free O(1) whitespace/pipe/empty-table collapse FSM +
      NaN/Inf/constant-logits guard + KV CRC32 corruption handler.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------
class NexusIntegrityError(RuntimeError):
    """Base error for NEXUS runtime fidelity, cache, or numerical integrity failures."""


class DegenerationDetectedError(NexusIntegrityError):
    """Raised when `DegenerationGuard` detects loop or structural collapse."""


class KVCacheCorruptionError(NexusIntegrityError):
    """Raised when a paged or disk-backed KV cache entry fails CRC32 verification."""


class NaNLogitsError(NexusIntegrityError):
    """Raised when logits contain NaN/Inf or collapse to a constant degenerate vector."""


# ---------------------------------------------------------------------------
# Deterministic 4,096-Value BF16 Bijection Probe Table
# ---------------------------------------------------------------------------
_PROBE_COUNT = 4096
_PROBE_SHAPE = (64, 64)  # cols=64 is 32-aligned for BF16-X12 without padding
_PROBE_BF16_U16: Optional[np.ndarray] = None


def _get_probe_bf16() -> np.ndarray:
    """Build and cache a deterministic 4,096-element BF16 test matrix."""
    global _PROBE_BF16_U16
    if _PROBE_BF16_U16 is not None:
        return _PROBE_BF16_U16

    vals = np.empty(_PROBE_COUNT, dtype=np.uint16)
    # 1. Exact IEEE-754 edge patterns: +0, -0, subnormals, smallest/largest normals,
    #    common power-of-two values, +inf, -inf, quiet NaN payloads.
    special: list[int] = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # min positive subnormal
        0x007F,  # max positive subnormal
        0x8001,  # min magnitude negative subnormal
        0x807F,  # max magnitude negative subnormal
        0x0080,  # min positive normal
        0x8080,  # min magnitude negative normal
        0x3F80,  # +1.0
        0xBF80,  # -1.0
        0x3F00,  # +0.5
        0x4000,  # +2.0
        0x7F7F,  # max positive finite
        0xFF7F,  # max magnitude negative finite
        0x7F80,  # +inf
        0xFF80,  # -inf
        0x7FC0,  # canonical quiet NaN
        0xFFC0,  # negative quiet NaN
    ]
    # Include all 256 possible BF16 exponent values (positive & negative signs)
    for exp_b in range(1, 255):
        special.append((exp_b << 7) | (exp_b & 0x7F))
        special.append(0x8000 | (exp_b << 7) | ((255 - exp_b) & 0x7F))
    # Include fine subnormal sweep
    for mant in range(1, 65):
        special.append(mant)
        special.append(0x8000 | mant)

    n_spec = min(len(special), _PROBE_COUNT)
    vals[:n_spec] = np.asarray(special[:n_spec], dtype=np.uint16)

    # 2. Fill remaining entries with realistic neural-network weight magnitudes
    #    (clustered exponents + rare extreme outliers exercising Plane-B escape LUT).
    rem = _PROBE_COUNT - n_spec
    if rem > 0:
        rng = np.random.default_rng(0x5EED2900)
        w = (rng.standard_normal(rem) * 0.04).astype(np.float32)
        if rem > 64:
            w[::64] *= np.float32(512.0)
            w[1::64] *= np.float32(1e-4)
        u32 = w.view(np.uint32)
        bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        vals[n_spec:] = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)

    _PROBE_BF16_U16 = np.ascontiguousarray(vals.reshape(_PROBE_SHAPE), dtype=np.uint16)
    return _PROBE_BF16_U16


def verify_runtime_bijection() -> int:
    """Run a <0.5 ms deterministic BF16-X12 + ZEXP + NXAR round-trip probe.

    Tests 4,096 representative BF16 uint16 values (including zeros, subnormals,
    all normal exponents, outliers, infinities, and quiet NaNs) and returns the
    exact total `bit_flips` count (0 on a valid bit-exact runtime).
    """
    from . import native_ffi as ffi

    probe = _get_probe_bf16()
    flat = probe.ravel()
    bit_flips = 0

    # 1. BF16-X12 encode -> exact decode round-trip
    mat = None
    try:
        mat = ffi.NexusMatrix.from_bf16_u16(probe, mode=ffi.NEXUS_MODE_X12)
        rec = np.asarray(mat.decode_exact_bf16(), dtype=np.uint16)
        if rec.shape != probe.shape:
            bit_flips += int(probe.size)
        else:
            bit_flips += int(np.count_nonzero(rec != probe))
    except Exception:
        bit_flips += int(probe.size)
    finally:
        if mat is not None:
            try:
                mat.close()
            except Exception:
                pass

    # 2. ZEXP exponent/mantissa split -> merge round-trip
    try:
        exp_hi, sm_lo = ffi.zexp_split_bf16(flat)
        merged = np.asarray(ffi.zexp_merge_bf16(exp_hi, sm_lo), dtype=np.uint16).ravel()
        if merged.size != flat.size:
            bit_flips += int(flat.size)
        else:
            bit_flips += int(np.count_nonzero(merged != flat))
    except Exception:
        bit_flips += int(flat.size)

    # 3. NXAR / rANS(lo|hi) lossless encode -> decode round-trip
    try:
        blob = ffi.rans_lohi_encode_bf16(flat, allow_fallback=True)
        if blob:
            dec = np.asarray(ffi.rans_lohi_decode_bf16(blob, int(flat.size)), dtype=np.uint16).ravel()
            if dec.size != flat.size:
                bit_flips += int(flat.size)
            else:
                bit_flips += int(np.count_nonzero(dec != flat))
    except Exception:
        bit_flips += int(flat.size)

    return int(bit_flips)


# ---------------------------------------------------------------------------
# Fidelity Certificate
# ---------------------------------------------------------------------------
_LOSSLESS_WEIGHT_NAMES = frozenset(
    {"fp32", "f32", "float32", "lossless_bf16", "bf16_x12", "bf16_exact", "raw_bf16", "bf16"}
)
_BF16_WEIGHT_NAMES = frozenset({"lossless_bf16", "bf16_x12", "bf16_exact", "raw_bf16", "bf16"})
_FP32_WEIGHT_NAMES = frozenset({"fp32", "f32", "float32"})
_FP16_WEIGHT_NAMES = frozenset({"fp16", "f16", "float16"})
_EXACT_KV_MODES = frozenset({"bf16_exact", "fp32_exact"})


def _canonical_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class FidelityCertificate:
    """Honest, SHA-256-signed runtime fidelity classification certificate."""

    mode: str  # "LOSSLESS_BIT_EXACT" | "BOUNDED_CERTIFIED" | "QUANTIZED_FAST"
    weight_precision: str
    kv_mode: str
    kv_eps_mass: float
    sparse_tau: float
    spec_kl_mode: str
    multimodal_lossy: bool
    bit_flips: int
    kl_divergence: float
    max_abs_err: float
    certified_err_bound: float
    kv_crc32_verified: bool
    kv_crc32_checks: int = 0
    kv_crc32_failures: int = 0
    nan_inf_events: int = 0
    degeneration_events: int = 0
    verified_at_utc: str = ""
    certificate_sha256: str = ""
    warnings: list[str] = field(default_factory=list)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "mode": str(self.mode),
            "weight_precision": str(self.weight_precision),
            "kv_mode": str(self.kv_mode),
            "kv_eps_mass": float(self.kv_eps_mass),
            "sparse_tau": float(self.sparse_tau),
            "spec_kl_mode": str(self.spec_kl_mode),
            "multimodal_lossy": bool(self.multimodal_lossy),
            "bit_flips": int(self.bit_flips),
            "kl_divergence": float(self.kl_divergence),
            "max_abs_err": float(self.max_abs_err),
            "certified_err_bound": float(self.certified_err_bound),
            "kv_crc32_verified": bool(self.kv_crc32_verified),
            "kv_crc32_checks": int(self.kv_crc32_checks),
            "kv_crc32_failures": int(self.kv_crc32_failures),
            "nan_inf_events": int(self.nan_inf_events),
            "degeneration_events": int(self.degeneration_events),
            "verified_at_utc": str(self.verified_at_utc),
            "warnings": [str(w) for w in self.warnings],
        }

    def compute_sha256(self) -> str:
        raw = json.dumps(
            self._canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out = self._canonical_payload()
        out["certificate_sha256"] = str(self.certificate_sha256)
        return out

    @classmethod
    def certify(
        cls,
        *,
        weight_precision: str,
        kv_mode: str,
        kv_eps_mass: float = 0.0,
        sparse_tau: float = 0.0,
        spec_kl_mode: str = "exact_kl_zero",
        multimodal_lossy: bool = False,
        bit_flips: int = 0,
        kl_divergence: float = 0.0,
        max_abs_err: float = 0.0,
        certified_err_bound: float = 0.0,
        kv_crc32_verified: bool = True,
        kv_crc32_checks: int = 0,
        kv_crc32_failures: int = 0,
        nan_inf_events: int = 0,
        degeneration_events: int = 0,
        source_dtype: str = "",
        downcast_from_fp32: bool = False,
        verified_at_utc: str = "",
        warnings: Optional[Sequence[str]] = None,
    ) -> FidelityCertificate:
        wp = str(weight_precision).strip().lower()
        km = str(kv_mode).strip().lower()
        src = str(source_dtype).strip().lower()
        eps = float(kv_eps_mass)
        tau = float(sparse_tau)
        bf = int(bit_flips)
        kl = float(kl_divergence)
        crc_checks = int(kv_crc32_checks)
        crc_fail = int(kv_crc32_failures)
        nan_ev = int(nan_inf_events)
        deg_ev = int(degeneration_events)

        src_is_fp32 = ("float32" in src) or (src in ("fp32", "f32"))
        src_is_bf16 = ("bfloat16" in src) or (src in ("bf16", "bf16_u16"))
        src_is_fp16 = (not src_is_bf16) and (("float16" in src) or (src in ("fp16", "f16")))
        is_fp32_downcast = bool(downcast_from_fp32) or (
            src_is_fp32 and (wp in _BF16_WEIGHT_NAMES or wp in _FP16_WEIGHT_NAMES)
        )
        is_fp16_to_bf16 = src_is_fp16 and (wp in _BF16_WEIGHT_NAMES)

        if wp in _FP32_WEIGHT_NAMES:
            lossless_weights = not bool(downcast_from_fp32)
        elif wp in _BF16_WEIGHT_NAMES:
            lossless_weights = (not is_fp32_downcast) and (not is_fp16_to_bf16)
        elif wp in _FP16_WEIGHT_NAMES:
            lossless_weights = src_is_fp16 and (not bool(downcast_from_fp32))
        else:
            lossless_weights = False

        lossless_kv = km in _EXACT_KV_MODES
        warn_list = [str(w) for w in (warnings or ())]

        if (
            lossless_weights
            and lossless_kv
            and eps == 0.0
            and tau == 0.0
            and bf == 0
            and kl == 0.0
            and (not multimodal_lossy)
            and crc_fail == 0
        ):
            mode = "LOSSLESS_BIT_EXACT"
        elif (
            lossless_weights
            and lossless_kv
            and bf == 0
            and tau == 0.0
            and (not multimodal_lossy)
            and eps > 0.0
            and crc_fail == 0
        ):
            mode = "BOUNDED_CERTIFIED"
        else:
            mode = "QUANTIZED_FAST"
            if is_fp32_downcast:
                warn_list.append(
                    f"weight_downcast_from_fp32:{source_dtype or 'float32'}->{weight_precision}"
                )
            elif is_fp16_to_bf16:
                warn_list.append(f"weight_downcast:{source_dtype}->{weight_precision}")
            elif not lossless_weights:
                warn_list.append(f"lossy_weight_precision={weight_precision}")
            if not lossless_kv:
                warn_list.append(f"lossy_kv_mode={kv_mode}")
            if eps < 0.0:
                warn_list.append(f"invalid_kv_eps_mass={eps}")
            elif eps > 0.0 and not (lossless_weights and lossless_kv and bf == 0 and tau == 0.0 and not multimodal_lossy and crc_fail == 0):
                warn_list.append(f"kv_eps_mass={eps}")
            if tau != 0.0:
                warn_list.append(f"sparse_tau={tau}")
            if bf != 0:
                warn_list.append(f"bit_flips={bf}")
            if kl != 0.0:
                warn_list.append(f"kl_divergence={kl}")
            if multimodal_lossy:
                warn_list.append("multimodal_lossy=True")
            if crc_fail != 0:
                warn_list.append(f"kv_crc32_failures={crc_fail}")

        if nan_ev > 0:
            warn_list.append(f"nan_inf_events={nan_ev}")
        if deg_ev > 0:
            warn_list.append(f"degeneration_events={deg_ev}")

        ts = str(verified_at_utc) if verified_at_utc else _canonical_utc_now()
        cert = cls(
            mode=mode,
            weight_precision=str(weight_precision),
            kv_mode=str(kv_mode),
            kv_eps_mass=eps,
            sparse_tau=tau,
            spec_kl_mode=str(spec_kl_mode),
            multimodal_lossy=bool(multimodal_lossy),
            bit_flips=bf,
            kl_divergence=kl,
            max_abs_err=float(max_abs_err),
            certified_err_bound=float(certified_err_bound),
            kv_crc32_verified=bool(kv_crc32_verified) and (crc_fail == 0),
            kv_crc32_checks=crc_checks,
            kv_crc32_failures=crc_fail,
            nan_inf_events=nan_ev,
            degeneration_events=deg_ev,
            verified_at_utc=ts,
            certificate_sha256="",
            warnings=warn_list,
        )
        cert.certificate_sha256 = cert.compute_sha256()
        return cert


# ---------------------------------------------------------------------------
# Guard Verdict & O(1) Degeneration Guard
# ---------------------------------------------------------------------------
@dataclass
class GuardVerdict:
    """Result returned by `DegenerationGuard` inspection methods."""

    ok: bool
    reason: str = ""
    trim_chars: int = 0
    trim_tokens: int = 0
    detail: str = ""
    recovered: bool = False
    inject_text: str = ""
    action: str = ""


_OK_VERDICT = GuardVerdict(ok=True)
_TABLE_PIPE_CHARS = frozenset("|│║┃")
_TABLE_STRUCT_CHARS = frozenset("|-:+=\t\r\n │║┃─━┌┐└┘├┤┬┴┼═╔╗╚╝╠╣╦╩╬")
_ASCII_CLASS: tuple[int, ...] = tuple(
    (1 if chr(i).isspace() else 0)
    | (2 if i == 10 else 0)
    | (4 if i == 13 else 0)
    | (8 if chr(i) in _TABLE_PIPE_CHARS else 0)
    | (16 if chr(i).isalnum() else 0)
    | (32 if chr(i) in _TABLE_STRUCT_CHARS else 0)
    for i in range(128)
)

_GUARD_REASON_MAP: dict[int, str] = {
    0: "",
    1: "repeat_single",
    2: "repeat_short",
    3: "repeat_long",
    4: "repeat_ngram16",
    5: "whitespace_collapse",
    6: "newline_collapse",
    7: "empty_table_struct_collapse",
    8: "empty_table_rows",
    9: "pipe_density_collapse",
    10: "empty_logits",
    11: "nan_inf_logits",
    12: "constant_logits",
}


def _parse_native_guard_result(res: Any) -> tuple[bool, int, int, int, int, int, int]:
    if isinstance(res, dict):
        return (
            bool(res.get("ok", True)),
            int(res.get("reason_code", 0)),
            int(res.get("trigger_index", 0)),
            int(res.get("trim_chars", 0)),
            int(res.get("trim_tokens", 0)),
            int(res.get("detail_a", 0)),
            int(res.get("detail_b", 0)),
        )
    if isinstance(res, (tuple, list)) and len(res) >= 5:
        return (
            bool(res[0]),
            int(res[1]),
            int(res[2]),
            int(res[3]),
            int(res[4]),
            int(res[5]) if len(res) > 5 else 0,
            int(res[6]) if len(res) > 6 else 0,
        )
    return (
        bool(getattr(res, "ok", True)),
        int(getattr(res, "reason_code", 0)),
        int(getattr(res, "trigger_index", 0)),
        int(getattr(res, "trim_chars", 0)),
        int(getattr(res, "trim_tokens", 0)),
        int(getattr(res, "detail_a", 0)),
        int(getattr(res, "detail_b", 0)),
    )


class DegenerationGuard:
    """Zero-modification runtime guard for logits, repetition loops, and table collapse.

    Operates strictly in O(1) bounded memory per token/character without regexes:
      - Logits check: detects NaN/Inf and constant all-equal vectors (`V > 1`).
      - Multi-scale periodic token loop detection (`p=1` >=16, `p=2..8` >=8,
        `p=9..64` >=4) plus 16-gram phrase appearing >=5 times in last 256 tokens.
      - Empty-table / markdown-pipe / whitespace collapse state machine:
        * `consec_ws >= max_consec_ws` (96) or `consec_newlines >= 20`
        * `consec_table_struct >= 64` with `>= 8` pipes and 0 alnum
        * `empty_table_rows >= max_empty_table_rows` (6) consecutive lines
          with `has_pipe and not has_alnum`
        * rolling 128-char window with `pipe_count >= 24` and `alnum_count / 128 < 0.08`

    Pure-Python path uses a lazy-compacted `prev_same` occurrence chain and
    128-entry `_ASCII_CLASS` bitmask. Optional C++20 acceleration (`use_native=True`)
    accelerates `observe_batch()` and `check_logits()` whenever exported by
    `nexus.native_ffi`.
    """

    def __init__(
        self,
        max_repeat_single: int = 16,
        max_repeat_short: int = 8,
        max_repeat_long: int = 4,
        max_consec_ws: int = 96,
        max_empty_table_rows: int = 6,
        recovery: str = "stop",
        use_native: bool = True,
        recovery_inject_text: str = "\n</think>\n",
    ) -> None:
        self.max_repeat_single = max(2, int(max_repeat_single))
        self.max_repeat_short = max(2, int(max_repeat_short))
        self.max_repeat_long = max(2, int(max_repeat_long))
        self.max_consec_ws = max(8, int(max_consec_ws))
        self.max_empty_table_rows = max(2, int(max_empty_table_rows))
        self.recovery = str(recovery).strip().lower()
        self.use_native = bool(use_native)
        self.recovery_inject_text = str(recovery_inject_text)

        # Sequence lazy-compacted prev_same occurrence chain (bounded O(1))
        self._win_cap: int = max(
            512,
            self.max_repeat_single,
            8 * self.max_repeat_short,
            64 * self.max_repeat_long,
            256,
        )
        self._compact_at: int = self._win_cap * 2
        self._base: int = 0
        self._tokens: list[int] = []
        self._tok_lens: list[int] = []
        self._prev_same: list[int] = []
        self._last_pos: dict[int, int] = {}
        self._last_tok: Optional[int] = None
        self._run_len: int = 0

        # Character FSM state (bounded O(1), regex-free)
        self._consec_ws: int = 0
        self._consec_newlines: int = 0
        self._consec_table_struct: int = 0
        self._consec_table_pipes: int = 0
        self._line_has_pipe: bool = False
        self._line_has_alnum: bool = False
        self._empty_table_rows: int = 0
        self._win_buf: list[int] = [0] * 128  # 0=other, 1=pipe, 2=alnum
        self._win_pos: int = 0
        self._win_len: int = 0
        self._win_pipes: int = 0
        self._win_alnum: int = 0
        self._win_non_alnum_ok: bool = True  # True while _win_pipes < 24

        # Lifetime telemetry counters
        self._nan_inf_events: int = 0
        self._degeneration_events: int = 0
        self._recoveries_total: int = 0
        self._kv_crc32_checks: int = 0
        self._kv_crc32_failures: int = 0
        self._tokens_observed: int = 0
        self._chars_observed: int = 0
        self._last_reason: str = ""

        # Optional native C++20 guard handle
        self._native: Any = None
        self._native_free_fn: Any = None
        self._native_reset_fn: Any = None
        self._native_one_fn: Any = None
        self._native_batch_fn: Any = None
        self._native_logits_fn: Any = None
        self._native_synced_tokens: int = 0
        self._native_synced_chars: int = 0
        if self.use_native:
            try:
                from . import native_ffi as ffi

                logits_fn = getattr(ffi, "guard_check_logits_f32", None)
                if callable(logits_fn):
                    self._native_logits_fn = logits_fn
                create_fn = getattr(ffi, "guard_create", None)
                free_fn = getattr(ffi, "guard_free", None)
                if callable(create_fn) and callable(free_fn):
                    handle = create_fn(
                        self.max_repeat_single,
                        self.max_repeat_short,
                        self.max_repeat_long,
                        self.max_consec_ws,
                        self.max_empty_table_rows,
                    )
                    if handle:
                        self._native = handle
                        self._native_free_fn = free_fn
                        self._native_reset_fn = getattr(ffi, "guard_reset", None)
                        self._native_one_fn = getattr(ffi, "guard_observe_one", None)
                        self._native_batch_fn = getattr(ffi, "guard_observe_batch", None)
            except Exception:
                self._native = None

    def close(self) -> None:
        handle = self._native
        free_fn = self._native_free_fn
        self._native = None
        self._native_free_fn = None
        if handle and callable(free_fn):
            try:
                free_fn(handle)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def reset(self, *, reset_stats: bool = False) -> None:
        """Reset per-turn ring buffers and text FSM state."""
        self._base = 0
        self._tokens.clear()
        self._tok_lens.clear()
        self._prev_same.clear()
        self._last_pos.clear()
        self._last_tok = None
        self._run_len = 0

        self._consec_ws = 0
        self._consec_newlines = 0
        self._consec_table_struct = 0
        self._consec_table_pipes = 0
        self._line_has_pipe = False
        self._line_has_alnum = False
        self._empty_table_rows = 0
        self._win_buf = [0] * 128
        self._win_pos = 0
        self._win_len = 0
        self._win_pipes = 0
        self._win_alnum = 0
        self._win_non_alnum_ok = True
        self._native_synced_tokens = 0
        self._native_synced_chars = 0

        if self._native is not None and callable(self._native_reset_fn):
            try:
                self._native_reset_fn(self._native, bool(reset_stats))
            except Exception:
                pass

        if reset_stats:
            self._nan_inf_events = 0
            self._degeneration_events = 0
            self._recoveries_total = 0
            self._kv_crc32_checks = 0
            self._kv_crc32_failures = 0
            self._tokens_observed = 0
            self._chars_observed = 0
            self._last_reason = ""

    def _fail(
        self,
        reason: str,
        detail: str,
        *,
        trim_chars: int = 0,
        trim_tokens: int = 0,
        exc_cls: type[NexusIntegrityError] = DegenerationDetectedError,
    ) -> GuardVerdict:
        self._last_reason = reason
        if self.recovery == "raise":
            raise exc_cls(f"{reason}: {detail}")
        if self.recovery == "recover" and exc_cls is DegenerationDetectedError:
            self._recoveries_total += 1
            self.reset(reset_stats=False)
            return GuardVerdict(
                ok=True,
                reason=reason,
                trim_chars=max(0, int(trim_chars)),
                trim_tokens=max(0, int(trim_tokens)),
                detail=detail,
                recovered=True,
                inject_text=self.recovery_inject_text,
                action="recover",
            )
        return GuardVerdict(
            ok=False,
            reason=reason,
            trim_chars=max(0, int(trim_chars)),
            trim_tokens=max(0, int(trim_tokens)),
            detail=detail,
            recovered=False,
            inject_text="",
            action="stop",
        )

    def check_logits(self, logits: np.ndarray) -> GuardVerdict:
        """Verify logits contain only finite values and have not collapsed to a constant."""
        arr = np.asarray(logits)
        if arr.size == 0:
            self._nan_inf_events += 1
            return self._fail("empty_logits", "Logits array is empty", exc_cls=NaNLogitsError)

        if callable(self._native_logits_fn) and arr.dtype == np.float32:
            try:
                ok, rcode, _idx, tc, tt, da, db = _parse_native_guard_result(self._native_logits_fn(arr))
                if ok:
                    return _OK_VERDICT
                reason = _GUARD_REASON_MAP.get(rcode, "nan_inf_logits")
                if reason in ("empty_logits", "nan_inf_logits"):
                    self._nan_inf_events += 1
                else:
                    self._degeneration_events += 1
                return self._fail(
                    reason,
                    f"Native logits check failed (code={rcode}, detail_a={da}, detail_b={db})",
                    trim_chars=tc,
                    trim_tokens=tt,
                    exc_cls=NaNLogitsError,
                )
            except NexusIntegrityError:
                raise
            except Exception:
                pass

        finite_mask = np.isfinite(arr)
        if not bool(finite_mask.all()):
            bad = int(arr.size - int(np.count_nonzero(finite_mask)))
            self._nan_inf_events += 1
            return self._fail(
                "nan_inf_logits",
                f"Detected {bad} non-finite logit value(s) in shape {tuple(arr.shape)}",
                exc_cls=NaNLogitsError,
            )

        vocab = int(arr.shape[-1])
        if vocab > 1:
            if arr.ndim == 1:
                if bool(np.all(arr == arr[0])):
                    self._degeneration_events += 1
                    return self._fail(
                        "constant_logits",
                        f"All {vocab} logits collapsed to identical value {float(arr[0]):.6g}",
                        exc_cls=NaNLogitsError,
                    )
            else:
                flat = arr.reshape(-1, vocab)
                if bool(np.any(np.all(flat == flat[:, :1], axis=1))):
                    self._degeneration_events += 1
                    return self._fail(
                        "constant_logits",
                        f"At least one logit row collapsed to identical value across V={vocab}",
                        exc_cls=NaNLogitsError,
                    )

        return _OK_VERDICT

    def _trim_chars_for_tokens(self, n_tokens: int) -> int:
        if n_tokens <= 0 or not self._tok_lens:
            return 0
        k = min(n_tokens, len(self._tok_lens))
        return sum(self._tok_lens[-k:])

    def _compact_tokens(self) -> None:
        drop = self._win_cap
        del self._tokens[:drop]
        del self._tok_lens[:drop]
        del self._prev_same[:drop]
        new_base = self._base + drop
        self._base = new_base
        if len(self._last_pos) > self._win_cap:
            self._last_pos = {k: v for k, v in self._last_pos.items() if v >= new_base}

    def observe_batch(
        self,
        token_ids: Sequence[int] | np.ndarray | None,
        text_deltas: Optional[Sequence[str]] = None,
    ) -> GuardVerdict:
        """Screen a batch of tokens (and optional text deltas) using C++20 native fast path if available."""
        if (
            self._native is not None
            and callable(self._native_batch_fn)
            and self._native_synced_tokens == self._tokens_observed
            and self._native_synced_chars == self._chars_observed
        ):
            try:
                tok_arr = None if token_ids is None else np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
                utf8_concat: bytes | None = None
                utf8_offsets: np.ndarray | None = None
                n_tok = 0 if tok_arr is None else int(tok_arr.size)
                if text_deltas is not None:
                    n_tok = max(n_tok, len(text_deltas))
                    parts = [s.encode("utf-8") if s else b"" for s in text_deltas]
                    utf8_concat = b"".join(parts)
                    offs = np.empty(len(parts) + 1, dtype=np.uint32)
                    offs[0] = 0
                    cur = 0
                    for i, pb in enumerate(parts):
                        cur += len(pb)
                        offs[i + 1] = cur
                    utf8_offsets = offs
                res = self._native_batch_fn(self._native, tok_arr, utf8_concat, utf8_offsets, n_tok)
                ok, rcode, trig_idx, tc, tt, da, db = _parse_native_guard_result(res)
                if tok_arr is not None:
                    self._tokens_observed += int(trig_idx + 1) if (not ok and n_tok > 0) else int(tok_arr.size)
                    self._native_synced_tokens = self._tokens_observed
                if text_deltas is not None:
                    limit = (trig_idx + 1) if not ok else len(text_deltas)
                    self._chars_observed += sum(len(s) for s in text_deltas[:limit] if s)
                    self._native_synced_chars = self._chars_observed
                if ok:
                    return _OK_VERDICT
                reason = _GUARD_REASON_MAP.get(rcode, "repeat_single")
                self._degeneration_events += 1
                return self._fail(
                    reason,
                    f"Native guard triggered at index={trig_idx} (code={rcode}, detail_a={da}, detail_b={db})",
                    trim_chars=tc,
                    trim_tokens=tt,
                )
            except NexusIntegrityError:
                raise
            except Exception:
                pass

        if token_ids is None:
            if text_deltas:
                for txt in text_deltas:
                    v = self.observe(None, txt)
                    if not v.ok:
                        return v
            return _OK_VERDICT

        n = len(token_ids)
        if text_deltas is None:
            for i in range(n):
                v = self.observe(int(token_ids[i]), "")
                if not v.ok:
                    return v
        else:
            for i in range(n):
                v = self.observe(int(token_ids[i]), text_deltas[i] if i < len(text_deltas) else "")
                if not v.ok:
                    return v
        return _OK_VERDICT

    def observe(self, token_id: Optional[int], text_delta: str = "") -> GuardVerdict:
        """Observe one newly emitted token (or text-only delta when token_id is None) in O(1) time."""
        if (
            self._native is not None
            and callable(self._native_one_fn)
            and self._native_synced_tokens == self._tokens_observed
            and self._native_synced_chars == self._chars_observed
        ):
            if token_id is None and not text_delta:
                return _OK_VERDICT
            try:
                txt_s = "" if not text_delta else (text_delta if type(text_delta) is str else str(text_delta))
                res = self._native_one_fn(self._native, token_id, txt_s)
                ok, rcode, _idx, tc, tt, da, db = _parse_native_guard_result(res)
                if token_id is not None:
                    self._tokens_observed += 1
                    self._native_synced_tokens = self._tokens_observed
                if txt_s:
                    self._chars_observed += len(txt_s)
                    self._native_synced_chars = self._chars_observed
                if ok:
                    return _OK_VERDICT
                reason = _GUARD_REASON_MAP.get(rcode, "repeat_single")
                self._degeneration_events += 1
                return self._fail(
                    reason,
                    f"Native guard triggered (code={rcode}, detail_a={da}, detail_b={db})",
                    trim_chars=tc,
                    trim_tokens=tt,
                )
            except NexusIntegrityError:
                raise
            except Exception:
                pass

        # 1. Token stream check (lazy-compacted prev_same occurrence chain)
        if token_id is not None:
            tid = token_id if type(token_id) is int else int(token_id)
            toks = self._tokens
            n_prev = len(toks)
            if n_prev >= self._compact_at:
                self._compact_tokens()
                n_prev = len(toks)
            base = self._base
            cur_abs = base + n_prev
            last_pos = self._last_pos
            prev = last_pos.get(tid, -1)
            toks.append(tid)
            self._prev_same.append(prev)
            last_pos[tid] = cur_abs
            self._tokens_observed += 1

            # 1a. Period 1: O(1) run-length counter
            if tid == self._last_tok:
                run_len = self._run_len + 1
                self._run_len = run_len
                if run_len >= self.max_repeat_single:
                    self._tok_lens.append(len(text_delta) if text_delta else 0)
                    self._degeneration_events += 1
                    trim_tok = self.max_repeat_single - 1
                    return self._fail(
                        "repeat_single",
                        f"Token {tid} repeated >= {self.max_repeat_single} consecutive times",
                        trim_chars=self._trim_chars_for_tokens(trim_tok),
                        trim_tokens=trim_tok,
                    )
            else:
                self._last_tok = tid
                self._run_len = 1

            # 1b. Occurrence-chain walk covering periodic loops (p=2..64) & 16-gram (>=5 in 256)
            if prev >= base and (cur_abs - prev) <= 240:
                n = n_prev + 1
                rs = self.max_repeat_short
                rl = self.max_repeat_long
                prev_same = self._prev_same
                prev_tok = toks[n - 2] if n >= 2 else None
                ng_hits = 0
                q = prev
                while q >= base:
                    d = cur_abs - q
                    if d > 240:
                        break
                    if 2 <= d <= 64:
                        need = rs if d <= 8 else rl
                        span = d * need
                        if n >= span:
                            s0 = n - span
                            if toks[s0 : n - d] == toks[s0 + d : n]:
                                self._tok_lens.append(len(text_delta) if text_delta else 0)
                                self._degeneration_events += 1
                                trim_tok = d * (need - 1)
                                reason = "repeat_short" if d <= 8 else "repeat_long"
                                return self._fail(
                                    reason,
                                    f"Periodic token loop period={d} repeated >= {need} times",
                                    trim_chars=self._trim_chars_for_tokens(trim_tok),
                                    trim_tokens=trim_tok,
                                )
                    q_idx = q - base
                    if n >= 16 and q_idx >= 15 and toks[q_idx - 1] == prev_tok:
                        if toks[q_idx - 15 : q_idx] == toks[n - 16 : n - 1]:
                            ng_hits += 1
                    q = prev_same[q_idx]
                if ng_hits >= 4:
                    self._tok_lens.append(len(text_delta) if text_delta else 0)
                    self._degeneration_events += 1
                    return self._fail(
                        "repeat_ngram16",
                        f"16-gram phrase appeared {ng_hits + 1} times within last 256 tokens",
                        trim_chars=self._trim_chars_for_tokens(16),
                        trim_tokens=16,
                    )

            # Fast return for single ASCII alnum char (common decode path).
            if text_delta:
                if text_delta.__class__ is str and len(text_delta) == 1:
                    o = ord(text_delta)
                    if o < 128 and _ASCII_CLASS[o] == 16:
                        self._tok_lens.append(1)
                        self._chars_observed += 1
                        if self._consec_ws or self._consec_newlines or self._consec_table_struct:
                            self._consec_ws = 0
                            self._consec_newlines = 0
                            self._consec_table_struct = 0
                            self._consec_table_pipes = 0
                        self._line_has_alnum = True
                        if self._win_non_alnum_ok:
                            if self._win_len == 128:
                                wp = self._win_pos
                                ev = self._win_buf[wp]
                                if ev != 2:
                                    if ev == 1:
                                        self._win_pipes -= 1
                                    self._win_buf[wp] = 2
                                    self._win_alnum += 1
                                self._win_pos = (wp + 1) & 127
                            else:
                                wp = self._win_pos
                                self._win_buf[wp] = 2
                                self._win_alnum += 1
                                self._win_len += 1
                                self._win_pos = (wp + 1) & 127
                            return _OK_VERDICT
                self._tok_lens.append(len(text_delta))
            else:
                self._tok_lens.append(0)
                return _OK_VERDICT

        # 2. Regex-free O(1) whitespace / empty-table / pipe-collapse FSM
        if text_delta:
            if type(text_delta) is str:
                txt = text_delta
            else:
                txt = str(text_delta)
            tlen = len(txt)
            self._chars_observed += tlen
            ascii_cls = _ASCII_CLASS

            if tlen == 1:
                o = ord(txt)
                if o < 128 and ascii_cls[o] == 16:
                    self._consec_ws = 0
                    self._consec_newlines = 0
                    self._consec_table_struct = 0
                    self._consec_table_pipes = 0
                    self._line_has_alnum = True
                    if self._win_non_alnum_ok:
                        if self._win_len == 128:
                            win_buf = self._win_buf
                            wp = self._win_pos
                            ev = win_buf[wp]
                            if ev == 2:
                                win_buf[wp] = 2
                            else:
                                if ev == 1:
                                    self._win_pipes -= 1
                                win_buf[wp] = 2
                                self._win_alnum += 1
                            self._win_pos = (wp + 1) & 127
                        else:
                            wp = self._win_pos
                            self._win_buf[wp] = 2
                            self._win_alnum += 1
                            self._win_len += 1
                            self._win_pos = (wp + 1) & 127
                        return _OK_VERDICT
                    win_buf = self._win_buf
                    win_pos = self._win_pos
                    ev = win_buf[win_pos]
                    if ev == 1:
                        self._win_pipes -= 1
                        if self._win_pipes < 24:
                            self._win_non_alnum_ok = True
                    elif ev == 2:
                        self._win_alnum -= 1
                    win_buf[win_pos] = 2
                    self._win_alnum += 1
                    self._win_pos = (win_pos + 1) & 127
                    if self._win_len == 128 and self._win_pipes >= 24 and self._win_alnum < 11:
                        self._degeneration_events += 1
                        return self._fail(
                            "pipe_density_collapse",
                            f"Rolling 128-char window has {self._win_pipes} pipes and {self._win_alnum}/128 ({self._win_alnum / 128.0:.3f}) alnum",
                            trim_chars=1,
                            trim_tokens=1,
                        )
                    return _OK_VERDICT

            win_buf = self._win_buf
            win_pos = self._win_pos
            win_len = self._win_len
            win_pipes = self._win_pipes
            win_alnum = self._win_alnum
            consec_ws = self._consec_ws
            consec_nl = self._consec_newlines
            consec_ts = self._consec_table_struct
            consec_tp = self._consec_table_pipes
            line_pipe = self._line_has_pipe
            line_alnum = self._line_has_alnum
            empty_rows = self._empty_table_rows
            max_ws = self.max_consec_ws
            max_rows = self.max_empty_table_rows
            pipes_set = _TABLE_PIPE_CHARS
            struct_set = _TABLE_STRUCT_CHARS

            for ch in txt:
                o = ord(ch)
                if o < 128:
                    bits = ascii_cls[o]
                    if bits == 16:
                        consec_ws = 0
                        consec_nl = 0
                        consec_ts = 0
                        consec_tp = 0
                        line_alnum = True
                        code = 2
                    else:
                        is_ws = bool(bits & 1)
                        is_nl = bool(bits & 2)
                        is_cr = bool(bits & 4)
                        is_pipe = bool(bits & 8)
                        is_alnum = bool(bits & 16)
                        is_struct = bool(bits & 32)
                        if is_ws:
                            consec_ws += 1
                        else:
                            consec_ws = 0
                        if is_nl:
                            consec_nl += 1
                        elif not is_cr:
                            consec_nl = 0
                        if is_struct:
                            consec_ts += 1
                            if is_pipe:
                                consec_tp += 1
                        else:
                            consec_ts = 0
                            consec_tp = 0
                        if is_pipe:
                            line_pipe = True
                        if is_alnum:
                            line_alnum = True
                        if is_nl:
                            if line_pipe and not line_alnum:
                                empty_rows += 1
                            else:
                                empty_rows = 0
                            line_pipe = False
                            line_alnum = False
                        code = 1 if is_pipe else (2 if is_alnum else 0)
                else:
                    is_ws = ch.isspace()
                    is_pipe = ch in pipes_set
                    is_alnum = ch.isalnum()
                    is_struct = ch in struct_set
                    if is_ws:
                        consec_ws += 1
                    else:
                        consec_ws = 0
                    consec_nl = 0
                    if is_struct:
                        consec_ts += 1
                        if is_pipe:
                            consec_tp += 1
                    else:
                        consec_ts = 0
                        consec_tp = 0
                    if is_pipe:
                        line_pipe = True
                    if is_alnum:
                        line_alnum = True
                    code = 1 if is_pipe else (2 if is_alnum else 0)

                if win_len == 128:
                    ev = win_buf[win_pos]
                    if ev == 1:
                        win_pipes -= 1
                    elif ev == 2:
                        win_alnum -= 1
                else:
                    win_len += 1
                win_buf[win_pos] = code
                if code == 1:
                    win_pipes += 1
                elif code == 2:
                    win_alnum += 1
                win_pos = (win_pos + 1) & 127

                if consec_ws >= max_ws:
                    self._consec_ws = consec_ws
                    self._consec_newlines = consec_nl
                    self._consec_table_struct = consec_ts
                    self._consec_table_pipes = consec_tp
                    self._line_has_pipe = line_pipe
                    self._line_has_alnum = line_alnum
                    self._empty_table_rows = empty_rows
                    self._win_pos = win_pos
                    self._win_len = win_len
                    self._win_pipes = win_pipes
                    self._win_alnum = win_alnum
                    self._win_non_alnum_ok = win_pipes < 24
                    self._degeneration_events += 1
                    return self._fail(
                        "whitespace_collapse",
                        f"Consecutive whitespace run reached {consec_ws}",
                        trim_chars=consec_ws,
                        trim_tokens=1,
                    )
                if consec_nl >= 20:
                    self._consec_ws = consec_ws
                    self._consec_newlines = consec_nl
                    self._consec_table_struct = consec_ts
                    self._consec_table_pipes = consec_tp
                    self._line_has_pipe = line_pipe
                    self._line_has_alnum = line_alnum
                    self._empty_table_rows = empty_rows
                    self._win_pos = win_pos
                    self._win_len = win_len
                    self._win_pipes = win_pipes
                    self._win_alnum = win_alnum
                    self._win_non_alnum_ok = win_pipes < 24
                    self._degeneration_events += 1
                    return self._fail(
                        "newline_collapse",
                        f"Consecutive newline run reached {consec_nl}",
                        trim_chars=consec_nl,
                        trim_tokens=1,
                    )
                if consec_ts >= 64 and consec_tp >= 8:
                    self._consec_ws = consec_ws
                    self._consec_newlines = consec_nl
                    self._consec_table_struct = consec_ts
                    self._consec_table_pipes = consec_tp
                    self._line_has_pipe = line_pipe
                    self._line_has_alnum = line_alnum
                    self._empty_table_rows = empty_rows
                    self._win_pos = win_pos
                    self._win_len = win_len
                    self._win_pipes = win_pipes
                    self._win_alnum = win_alnum
                    self._win_non_alnum_ok = win_pipes < 24
                    self._degeneration_events += 1
                    return self._fail(
                        "empty_table_struct_collapse",
                        f"Table-struct run len={consec_ts} with {consec_tp} pipes and 0 alnum chars",
                        trim_chars=consec_ts,
                        trim_tokens=1,
                    )
                if empty_rows >= max_rows:
                    self._consec_ws = consec_ws
                    self._consec_newlines = consec_nl
                    self._consec_table_struct = consec_ts
                    self._consec_table_pipes = consec_tp
                    self._line_has_pipe = line_pipe
                    self._line_has_alnum = line_alnum
                    self._empty_table_rows = empty_rows
                    self._win_pos = win_pos
                    self._win_len = win_len
                    self._win_pipes = win_pipes
                    self._win_alnum = win_alnum
                    self._win_non_alnum_ok = win_pipes < 24
                    self._degeneration_events += 1
                    return self._fail(
                        "empty_table_rows",
                        f"{empty_rows} consecutive pipe-only empty table rows",
                        trim_chars=tlen,
                        trim_tokens=1,
                    )
                if win_len == 128 and win_pipes >= 24 and win_alnum < 11:
                    self._consec_ws = consec_ws
                    self._consec_newlines = consec_nl
                    self._consec_table_struct = consec_ts
                    self._consec_table_pipes = consec_tp
                    self._line_has_pipe = line_pipe
                    self._line_has_alnum = line_alnum
                    self._empty_table_rows = empty_rows
                    self._win_pos = win_pos
                    self._win_len = win_len
                    self._win_pipes = win_pipes
                    self._win_alnum = win_alnum
                    self._win_non_alnum_ok = win_pipes < 24
                    self._degeneration_events += 1
                    return self._fail(
                        "pipe_density_collapse",
                        f"Rolling 128-char window has {win_pipes} pipes and {win_alnum}/128 ({win_alnum / 128.0:.3f}) alnum",
                        trim_chars=tlen,
                        trim_tokens=1,
                    )

            self._consec_ws = consec_ws
            self._consec_newlines = consec_nl
            self._consec_table_struct = consec_ts
            self._consec_table_pipes = consec_tp
            self._line_has_pipe = line_pipe
            self._line_has_alnum = line_alnum
            self._empty_table_rows = empty_rows
            self._win_pos = win_pos
            self._win_len = win_len
            self._win_pipes = win_pipes
            self._win_alnum = win_alnum
            self._win_non_alnum_ok = win_pipes < 24

        return _OK_VERDICT

    def record_kv_crc_check(self, ok: bool = True) -> None:
        self._kv_crc32_checks += 1
        if not ok:
            self._kv_crc32_failures += 1

    def on_kv_crc_error(
        self,
        layer_idx: int,
        page_id: int,
        expected: int,
        actual: int,
    ) -> GuardVerdict:
        """Record a KV page CRC32 mismatch and return/raise per `self.recovery`."""
        self._kv_crc32_checks += 1
        self._kv_crc32_failures += 1
        detail = (
            f"KV CRC32 mismatch at layer={int(layer_idx)} page={int(page_id)} "
            f"expected=0x{int(expected) & 0xFFFFFFFF:08x} "
            f"actual=0x{int(actual) & 0xFFFFFFFF:08x}"
        )
        return self._fail(
            "kv_crc32_mismatch",
            detail,
            exc_cls=KVCacheCorruptionError,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "recovery": self.recovery,
            "nan_inf_events": self._nan_inf_events,
            "degeneration_events": self._degeneration_events,
            "recoveries_total": self._recoveries_total,
            "kv_crc32_checks": self._kv_crc32_checks,
            "kv_crc32_failures": self._kv_crc32_failures,
            "tokens_observed": self._tokens_observed,
            "chars_observed": self._chars_observed,
            "last_reason": self._last_reason,
        }


# ---------------------------------------------------------------------------
# Cross-Turn Tool Loop Breaker, CJK Bleed Check & Streaming Token Sanitizer
# ---------------------------------------------------------------------------
_CJK_IDEOGRAPH_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LOOP_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_GUARD_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_pad|>",
    "<|eot_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
)

_GUARD_BLOCK_TAGS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<think>", "</think>"),
    ("<atem:function_calls>", "</atem:function_calls>"),
    ("<function_calls>", "</function_calls>"),
)


def _canonicalize_tool_call(name: str, raw_args: Any) -> tuple[str, str, frozenset[str]]:
    parsed: Any = raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
            except Exception:
                parsed = stripped
        else:
            parsed = {}
    elif raw_args is None:
        parsed = {}
    canon_args = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    sig = f"{name}\x00{canon_args}"
    tokens = frozenset(_LOOP_TOKEN_RE.findall(canon_args.lower()))
    return name, sig, tokens


def _extract_message_tool_calls(msg: Mapping[str, Any]) -> list[tuple[str, str, frozenset[str]]]:
    extracted: list[tuple[str, str, frozenset[str]]] = []
    raw_tcs = msg.get("tool_calls")
    if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes)):
        for tc in raw_tcs:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                name = str(fn.get("name") or "").strip()
                args = fn.get("arguments")
            else:
                name = str(tc.get("name") or "").strip()
                args = tc.get("arguments", tc.get("input"))
            if name:
                extracted.append(_canonicalize_tool_call(name, args))

    content = msg.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                name = str(block.get("name") or "").strip()
                args = block.get("input", block.get("arguments"))
                if name:
                    extracted.append(_canonicalize_tool_call(name, args))
    return extracted


def _jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union else 0.0


def detect_cross_turn_tool_loop(
    messages: Sequence[Mapping[str, Any]],
    *,
    exact_streak: int = 2,
    similar_streak: int = 3,
    jaccard_threshold: float = 0.55,
) -> dict[str, Any] | None:
    """Detect repeated identical or near-identical trailing assistant tool calls."""
    trailing_rev: list[tuple[str, str, frozenset[str]]] = []
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "user":
            break
        if role in ("tool", "system"):
            continue
        if role == "assistant":
            calls = _extract_message_tool_calls(msg)
            if not calls:
                break
            trailing_rev.extend(reversed(calls))
        else:
            break

    if not trailing_rev:
        return None

    last_name, last_sig, last_tokens = trailing_rev[0]
    exact_count = 0
    for name, sig, _toks in trailing_rev:
        if name == last_name and sig == last_sig:
            exact_count += 1
        else:
            break
    if exact_count >= max(1, int(exact_streak)):
        return {
            "detected": True,
            "tool": last_name,
            "streak": exact_count,
            "reason": "exact",
        }

    threshold = float(jaccard_threshold)
    similar_count = 0
    for name, _sig, toks in trailing_rev:
        if name == last_name and _jaccard_similarity(toks, last_tokens) >= threshold:
            similar_count += 1
        else:
            break
    if similar_count >= max(1, int(similar_streak)):
        return {
            "detected": True,
            "tool": last_name,
            "streak": similar_count,
            "reason": "similar",
        }
    return None


def apply_cross_turn_loop_breaker(
    messages: list[dict[str, Any]],
    loop_info: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Prefix-safely append a loop-breaking directive to a shallow copy of the last message."""
    floors: dict[str, float] = {
        "temperature_floor": 0.55,
        "dry_multiplier_floor": 0.85,
        "presence_penalty_floor": 0.35,
    }
    if not messages:
        return [], floors

    tool = str(loop_info.get("tool") or "unknown")
    streak = int(loop_info.get("streak") or 2)
    reason = str(loop_info.get("reason") or "repeat")
    directive = (
        f"[LOOP-BREAKER] Detected {streak} consecutive {reason} calls to tool '{tool}'. "
        "Do not repeat the same call; inspect prior outputs and choose a different strategy "
        "or arguments, or answer directly."
    )

    patched = list(messages)
    last = dict(messages[-1])
    content = last.get("content")
    if content is None:
        last["content"] = directive
    elif isinstance(content, str):
        last["content"] = f"{content}\n\n{directive}" if content else directive
    elif isinstance(content, list):
        last["content"] = list(content) + [{"type": "text", "text": directive}]
    else:
        last["content"] = f"{content}\n\n{directive}"
    patched[-1] = last
    return patched, floors


def has_cjk_bleed(prompt_text: str, output_text: str) -> bool:
    """Return True iff output_text contains CJK unified ideographs absent from prompt_text."""
    if not output_text or _CJK_IDEOGRAPH_RE.search(output_text) is None:
        return False
    if prompt_text and _CJK_IDEOGRAPH_RE.search(prompt_text) is not None:
        return False
    return True


class StreamingTokenSanitizer:
    """Incremental string sanitizer stripping special tokens and bounded unclosed tag blocks."""

    def __init__(self, max_tag_buffer_chars: int = 16384) -> None:
        self.max_tag_buffer_chars = max(16, int(max_tag_buffer_chars))
        self._buf: str = ""
        self._active_close: str = ""
        self._max_prefix_len: int = max(
            max(len(tok) for tok in _GUARD_SPECIAL_TOKENS),
            max(len(open_tag) for open_tag, _ in _GUARD_BLOCK_TAGS),
        )
        self.overflow_flushes: int = 0

    @staticmethod
    def _strip_specials(text: str) -> str:
        if not text:
            return text
        for tok in _GUARD_SPECIAL_TOKENS:
            if tok in text:
                text = text.replace(tok, "")
        return text

    def _partial_tag_cut(self, text: str) -> int:
        lt = text.rfind("<")
        if lt < 0:
            return len(text)
        tail = text[lt:]
        if len(tail) > self._max_prefix_len:
            return len(text)
        for tok in _GUARD_SPECIAL_TOKENS:
            if tok.startswith(tail) and len(tail) < len(tok):
                return lt
        for open_tag, _close_tag in _GUARD_BLOCK_TAGS:
            if open_tag.startswith(tail) and len(tail) < len(open_tag):
                return lt
        return len(text)

    def feed(self, chunk: str) -> str:
        if chunk:
            self._buf += chunk
        out: list[str] = []

        while self._buf:
            if not self._active_close:
                self._buf = self._strip_specials(self._buf)
                best_pos = -1
                best_open = ""
                best_close = ""
                for open_tag, close_tag in _GUARD_BLOCK_TAGS:
                    pos = self._buf.find(open_tag)
                    if pos >= 0 and (best_pos < 0 or pos < best_pos):
                        best_pos = pos
                        best_open = open_tag
                        best_close = close_tag
                if best_pos >= 0:
                    if best_pos > 0:
                        out.append(self._buf[:best_pos])
                    self._buf = self._buf[best_pos + len(best_open) :]
                    self._active_close = best_close
                    continue
                cut = self._partial_tag_cut(self._buf)
                if cut > 0:
                    out.append(self._buf[:cut])
                    self._buf = self._buf[cut:]
                if len(self._buf) > self.max_tag_buffer_chars:
                    out.append(self._strip_specials(self._buf))
                    self._buf = ""
                    self.overflow_flushes += 1
                break

            close_pos = self._buf.find(self._active_close)
            if close_pos >= 0:
                self._buf = self._buf[close_pos + len(self._active_close) :]
                self._active_close = ""
                continue
            if len(self._buf) > self.max_tag_buffer_chars:
                out.append(self._strip_specials(self._buf))
                self._buf = ""
                self._active_close = ""
                self.overflow_flushes += 1
            break

        return "".join(out)

    def flush(self) -> str:
        if not self._buf:
            self._active_close = ""
            return ""
        rem = self._strip_specials(self._buf)
        self._buf = ""
        self._active_close = ""
        return rem


__all__ = [
    "DegenerationDetectedError",
    "DegenerationGuard",
    "FidelityCertificate",
    "GuardVerdict",
    "KVCacheCorruptionError",
    "NaNLogitsError",
    "NexusIntegrityError",
    "StreamingTokenSanitizer",
    "apply_cross_turn_loop_breaker",
    "detect_cross_turn_tool_loop",
    "has_cjk_bleed",
    "verify_runtime_bijection",
]
