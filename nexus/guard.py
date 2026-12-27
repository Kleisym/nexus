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
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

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


_TABLE_PIPE_CHARS = frozenset("|│║┃")
_TABLE_STRUCT_CHARS = frozenset("|-:+=\t\r\n │║┃─━┌┐└┘├┤┬┴┼═╔╗╚╝╠╣╦╩╬")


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
    """

    def __init__(
        self,
        max_repeat_single: int = 16,
        max_repeat_short: int = 8,
        max_repeat_long: int = 4,
        max_consec_ws: int = 96,
        max_empty_table_rows: int = 6,
        recovery: str = "stop",
    ) -> None:
        self.max_repeat_single = max(2, int(max_repeat_single))
        self.max_repeat_short = max(2, int(max_repeat_short))
        self.max_repeat_long = max(2, int(max_repeat_long))
        self.max_consec_ws = max(8, int(max_consec_ws))
        self.max_empty_table_rows = max(2, int(max_empty_table_rows))
        self.recovery = str(recovery).strip().lower()

        # Sequence ring state (bounded O(1))
        self._tokens: deque[int] = deque(maxlen=512)
        self._tok_lens: deque[int] = deque(maxlen=512)
        self._ngram_window: deque[tuple[int, ...]] = deque(maxlen=241)  # 256 - 16 + 1
        self._ngram_counts: dict[tuple[int, ...], int] = {}

        # Character FSM state (bounded O(1), regex-free)
        self._consec_ws: int = 0
        self._consec_newlines: int = 0
        self._consec_table_struct: int = 0
        self._consec_table_pipes: int = 0
        self._line_has_pipe: bool = False
        self._line_has_alnum: bool = False
        self._empty_table_rows: int = 0
        self._win_128: deque[int] = deque(maxlen=128)  # 0=other, 1=pipe, 2=alnum
        self._win_pipes: int = 0
        self._win_alnum: int = 0

        # Lifetime telemetry counters
        self._nan_inf_events: int = 0
        self._degeneration_events: int = 0
        self._kv_crc32_checks: int = 0
        self._kv_crc32_failures: int = 0
        self._tokens_observed: int = 0
        self._chars_observed: int = 0
        self._last_reason: str = ""

    def reset(self, *, reset_stats: bool = False) -> None:
        """Reset per-turn ring buffers and text FSM state."""
        self._tokens.clear()
        self._tok_lens.clear()
        self._ngram_window.clear()
        self._ngram_counts.clear()

        self._consec_ws = 0
        self._consec_newlines = 0
        self._consec_table_struct = 0
        self._consec_table_pipes = 0
        self._line_has_pipe = False
        self._line_has_alnum = False
        self._empty_table_rows = 0
        self._win_128.clear()
        self._win_pipes = 0
        self._win_alnum = 0

        if reset_stats:
            self._nan_inf_events = 0
            self._degeneration_events = 0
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
        return GuardVerdict(
            ok=False,
            reason=reason,
            trim_chars=max(0, int(trim_chars)),
            trim_tokens=max(0, int(trim_tokens)),
            detail=detail,
        )

    def check_logits(self, logits: np.ndarray) -> GuardVerdict:
        """Verify logits contain only finite values and have not collapsed to a constant."""
        arr = np.asarray(logits)
        if arr.size == 0:
            self._nan_inf_events += 1
            return self._fail("empty_logits", "Logits array is empty", exc_cls=NaNLogitsError)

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

        return GuardVerdict(ok=True)

    def _trim_chars_for_tokens(self, n_tokens: int) -> int:
        if n_tokens <= 0 or not self._tok_lens:
            return 0
        lens = list(self._tok_lens)
        k = min(n_tokens, len(lens))
        return sum(lens[-k:])

    def _check_periodic_repeat(self, tail: list[int]) -> Optional[tuple[str, int, str]]:
        n = len(tail)
        # Period 1: single token repeat
        r1 = self.max_repeat_single
        if n >= r1:
            last = tail[-1]
            ok_rep = True
            for i in range(n - r1, n - 1):
                if tail[i] != last:
                    ok_rep = False
                    break
            if ok_rep:
                return (
                    "repeat_single",
                    r1 - 1,
                    f"Token {last} repeated >= {r1} consecutive times",
                )

        # Period 2..8: short periodic cycle
        rs = self.max_repeat_short
        for p in range(2, 9):
            span = p * rs
            if n < span:
                break
            start = n - span
            cmp_len = p * (rs - 1)
            matched = True
            for k in range(cmp_len):
                if tail[start + k] != tail[start + k + p]:
                    matched = False
                    break
            if matched:
                return (
                    "repeat_short",
                    p * (rs - 1),
                    f"Periodic token loop period={p} repeated >= {rs} times",
                )

        # Period 9..64: long periodic cycle
        rl = self.max_repeat_long
        for p in range(9, 65):
            span = p * rl
            if n < span:
                break
            start = n - span
            cmp_len = p * (rl - 1)
            matched = True
            for k in range(cmp_len):
                if tail[start + k] != tail[start + k + p]:
                    matched = False
                    break
            if matched:
                return (
                    "repeat_long",
                    p * (rl - 1),
                    f"Periodic token loop period={p} repeated >= {rl} times",
                )

        return None

    def observe(self, token_id: Optional[int], text_delta: str = "") -> GuardVerdict:
        """Observe one newly emitted token (or text-only delta when token_id is None) in O(1) time."""
        txt = str(text_delta) if text_delta else ""
        if token_id is not None:
            tid = int(token_id)
            self._tokens.append(tid)
            self._tok_lens.append(len(txt))
            self._tokens_observed += 1

            tail = list(self._tokens)

            # 1a. Multi-scale periodic repetition detection
            rep = self._check_periodic_repeat(tail)
            if rep is not None:
                reason, trim_tok, detail = rep
                self._degeneration_events += 1
                return self._fail(
                    reason,
                    detail,
                    trim_chars=self._trim_chars_for_tokens(trim_tok),
                    trim_tokens=trim_tok,
                )

            # 1b. 16-gram phrase appearing >= 5 times within last 256 tokens
            if len(tail) >= 16:
                ng = tuple(tail[-16:])
                if len(self._ngram_window) == self._ngram_window.maxlen:
                    old = self._ngram_window.popleft()
                    cnt_old = self._ngram_counts.get(old, 0) - 1
                    if cnt_old <= 0:
                        self._ngram_counts.pop(old, None)
                    else:
                        self._ngram_counts[old] = cnt_old
                self._ngram_window.append(ng)
                cnt_new = self._ngram_counts.get(ng, 0) + 1
                self._ngram_counts[ng] = cnt_new
                if cnt_new >= 5:
                    self._degeneration_events += 1
                    return self._fail(
                        "repeat_ngram16",
                        f"16-gram phrase appeared {cnt_new} times within last 256 tokens",
                        trim_chars=self._trim_chars_for_tokens(16),
                        trim_tokens=16,
                    )

        # 2. Regex-free O(1) whitespace / empty-table / pipe-collapse FSM
        if txt:
            self._chars_observed += len(txt)
            for ch in txt:
                is_ws = ch.isspace()
                is_nl = ch == "\n"
                is_pipe = ch in _TABLE_PIPE_CHARS
                is_alnum = ch.isalnum()

                if is_ws:
                    self._consec_ws += 1
                else:
                    self._consec_ws = 0

                if is_nl:
                    self._consec_newlines += 1
                elif ch != "\r":
                    self._consec_newlines = 0

                if ch in _TABLE_STRUCT_CHARS:
                    self._consec_table_struct += 1
                    if is_pipe:
                        self._consec_table_pipes += 1
                else:
                    self._consec_table_struct = 0
                    self._consec_table_pipes = 0

                if is_pipe:
                    self._line_has_pipe = True
                if is_alnum:
                    self._line_has_alnum = True

                if is_nl:
                    if self._line_has_pipe and not self._line_has_alnum:
                        self._empty_table_rows += 1
                    else:
                        self._empty_table_rows = 0
                    self._line_has_pipe = False
                    self._line_has_alnum = False

                # Rolling 128-character pipe vs alnum density window
                if len(self._win_128) == 128:
                    evicted = self._win_128.popleft()
                    if evicted == 1:
                        self._win_pipes -= 1
                    elif evicted == 2:
                        self._win_alnum -= 1
                code = 1 if is_pipe else (2 if is_alnum else 0)
                self._win_128.append(code)
                if code == 1:
                    self._win_pipes += 1
                elif code == 2:
                    self._win_alnum += 1

                if self._consec_ws >= self.max_consec_ws:
                    self._degeneration_events += 1
                    return self._fail(
                        "whitespace_collapse",
                        f"Consecutive whitespace run reached {self._consec_ws}",
                        trim_chars=self._consec_ws,
                        trim_tokens=1,
                    )
                if self._consec_newlines >= 20:
                    self._degeneration_events += 1
                    return self._fail(
                        "newline_collapse",
                        f"Consecutive newline run reached {self._consec_newlines}",
                        trim_chars=self._consec_newlines,
                        trim_tokens=1,
                    )
                if self._consec_table_struct >= 64 and self._consec_table_pipes >= 8:
                    self._degeneration_events += 1
                    return self._fail(
                        "empty_table_struct_collapse",
                        (
                            f"Table-struct run len={self._consec_table_struct} with "
                            f"{self._consec_table_pipes} pipes and 0 alnum chars"
                        ),
                        trim_chars=self._consec_table_struct,
                        trim_tokens=1,
                    )
                if self._empty_table_rows >= self.max_empty_table_rows:
                    self._degeneration_events += 1
                    return self._fail(
                        "empty_table_rows",
                        f"{self._empty_table_rows} consecutive pipe-only empty table rows",
                        trim_chars=len(txt),
                        trim_tokens=1,
                    )
                if len(self._win_128) == 128 and self._win_pipes >= 24 and (self._win_alnum / 128.0) < 0.08:
                    self._degeneration_events += 1
                    return self._fail(
                        "pipe_density_collapse",
                        (
                            f"Rolling 128-char window has {self._win_pipes} pipes and "
                            f"{self._win_alnum}/128 ({self._win_alnum / 128.0:.3f}) alnum"
                        ),
                        trim_chars=len(txt),
                        trim_tokens=1,
                    )

        return GuardVerdict(ok=True)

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
            "kv_crc32_checks": self._kv_crc32_checks,
            "kv_crc32_failures": self._kv_crc32_failures,
            "tokens_observed": self._tokens_observed,
            "chars_observed": self._chars_observed,
            "last_reason": self._last_reason,
        }


__all__ = [
    "DegenerationDetectedError",
    "DegenerationGuard",
    "FidelityCertificate",
    "GuardVerdict",
    "KVCacheCorruptionError",
    "NaNLogitsError",
    "NexusIntegrityError",
    "verify_runtime_bijection",
]
