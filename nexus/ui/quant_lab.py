"""Real quantization benchmark engine for the NEXUS Studio Lab & CLI.

Uses `nexus.native_ffi` kernels dynamically when present and falls back to exact
locked-LUT pure-NumPy implementations for `NXQ4_H` (with/without sparse outlier
lane), `NXQ_MIX`, `NXQ2_E8`, `NXQ2_H`, `Q4_0`, `IQ4_NL`, `IQ2_XXS`, and `BF16`.
Never fabricates metrics: every SQNR, cosine, error, byte count, and timing is
measured live.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .. import native_ffi as ffi
from ..core import iq_tables as _iqt

# Locked NXQ Lloyd-Max Gaussian codebooks (shared contract with native kernels)
NXQ4_LUT_I8 = np.array(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.float32,
)
NXQ4_INV_SCALE = np.float32(1.0 / 38.2)
NXQ4_LUT_F32 = NXQ4_LUT_I8 * NXQ4_INV_SCALE

NXQ2_LUT_I8 = np.array([-100, -30, 30, 100], dtype=np.float32)
NXQ2_INV_SCALE = np.float32(1.5104176 / 100.0)
NXQ2_LUT_F32 = NXQ2_LUT_I8 * NXQ2_INV_SCALE

# Canonical ordered format IDs exposed in API and CLI (9 formats)
AVAILABLE_FORMATS: tuple[str, ...] = (
    "nxq4_h",
    "nxq4_h_no_outliers",
    "nxq_mix",
    "nxq2_e8",
    "nxq2_h",
    "q4_0",
    "iq4_nl",
    "iq2_xxs",
    "bf16",
)

_FORMAT_LABELS: dict[str, str] = {
    "nxq4_h": "NXQ4_H (outlier lane)",
    "nxq4_h_no_outliers": "NXQ4_H (no outlier)",
    "nxq_mix": "NXQ_MIX (Mixed-Bit+Outliers)",
    "nxq2_e8": "NXQ2_E8 (8D E8 Lattice)",
    "nxq2_h": "NXQ2_H",
    "q4_0": "Q4_0",
    "iq4_nl": "IQ4_NL",
    "iq2_xxs": "IQ2_XXS",
    "bf16": "BF16",
}

_FORMAT_ALIASES: dict[str, str] = {
    "nxq4_h": "nxq4_h",
    "nxq4_h_outliers": "nxq4_h",
    "nxq4_h_outlier": "nxq4_h",
    "nxq4_h_no_outliers": "nxq4_h_no_outliers",
    "nxq4_h_no_outlier": "nxq4_h_no_outliers",
    "nxq4_h_base": "nxq4_h_no_outliers",
    "nxq4_h_plain": "nxq4_h_no_outliers",
    "nxq_mix": "nxq_mix",
    "nxqmix": "nxq_mix",
    "mixed": "nxq_mix",
    "nxq2_e8": "nxq2_e8",
    "nxq_e8": "nxq2_e8",
    "e8": "nxq2_e8",
    "nxq2_h": "nxq2_h",
    "q4_0": "q4_0",
    "iq4_nl": "iq4_nl",
    "iq2_xxs": "iq2_xxs",
    "bf16": "bf16",
}

# Canonical NXQ2_E8 (qtype=43) 2-shell 8D E8 lattice codebooks
_E8_QTYPE = 43
_E8_ALPHA2 = np.float32(19.0 / 32.0)
_E8_INV_SCALE = np.float32(1.0 / 64.0)


def _build_e8_codebooks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c1 = np.zeros((256, 8), dtype=np.int16)
    t1_map = np.full((8, 8, 2, 2), 255, dtype=np.uint8)
    idx = 0
    # 0..111: Type-1 (±64, ±64, 0^6) — canonical order matching native/supercluster
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                bi = (s >> 1) & 1
                bj = s & 1
                c1[idx, i] = -64 if bi else 64
                c1[idx, j] = -64 if bj else 64
                t1_map[i, j, bi, bj] = idx
                idx += 1
    # 112..239: Type-2 (±32)^8 even minus count
    for m in range(128):
        m8 = m | ((bin(m).count("1") & 1) << 7)
        for k in range(8):
            c1[idx, k] = -32 if ((m8 >> k) & 1) else 32
        idx += 1
    # 240..255: Type-3 (±64, 0^7)
    for i in range(8):
        for neg in range(2):
            c1[240 + (i << 1) + neg, i] = -64 if neg else 64
            idx += 1
    assert idx == 256
    c2 = ((c1.astype(np.int32) * 19) // 32).astype(np.int16)
    return c1, c2, t1_map


_E8_C1_I16, _E8_C2_I16, _E8_T1_MAP = _build_e8_codebooks()
_E8_C1_F32 = (_E8_C1_I16.astype(np.float32) * _E8_INV_SCALE).astype(np.float32)
_E8_C2_F32 = (_E8_C2_I16.astype(np.float32) * _E8_INV_SCALE).astype(np.float32)
_E8_C1_F32_T = np.ascontiguousarray(_E8_C1_F32.T)
_E8_C2_F32_T = np.ascontiguousarray(_E8_C2_F32.T)
_E8_C1_N2 = np.sum(_E8_C1_F32 * _E8_C1_F32, axis=-1).astype(np.float32)
_E8_C2_N2 = np.sum(_E8_C2_F32 * _E8_C2_F32, axis=-1).astype(np.float32)
_E8_C1_DOT_C2 = np.ascontiguousarray(_E8_C1_F32 @ _E8_C2_F32_T, dtype=np.float32)
_E8_T2_BIT_W = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.uint8)

# Precomputed IQ2_XXS codebook matrix (256 x 8) and squared norms for fast real encoding
_IQ2XXS_GRID_U8 = _iqt.IQ2XXS_GRID.view(np.uint8).reshape(256, 8).astype(np.float32)
_IQ2XXS_GRID_T = np.ascontiguousarray(_IQ2XXS_GRID_U8.T)
_IQ2XXS_GRID_NORM2 = np.sum(_IQ2XXS_GRID_U8 * _IQ2XXS_GRID_U8, axis=1)


def _normalize_formats(formats: Sequence[str] | None) -> list[str]:
    if not formats:
        return list(AVAILABLE_FORMATS)
    out: list[str] = []
    seen: set[str] = set()
    for raw in formats:
        key = str(raw).strip().lower().replace("-", "_")
        if key not in _FORMAT_ALIASES:
            raise ValueError(
                f"Unknown quantization format {raw!r}; expected subset of {list(AVAILABLE_FORMATS)}"
            )
        canon = _FORMAT_ALIASES[key]
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if not out:
        raise ValueError("formats must contain at least one valid format")
    return out


def _fwht32_ortho(x: np.ndarray) -> np.ndarray:
    """Orthonormal FWHT along blocks of 32 elements (self-inverse)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = arr.shape
    if (orig_shape[-1] % 32) != 0:
        raise ValueError(f"FWHT-32 requires last dim divisible by 32, got {orig_shape[-1]}")
    y = arr.reshape(-1, 32).copy()
    h = 1
    while h < 32:
        v = y.reshape(-1, 32 // (2 * h), 2, h)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        h <<= 1
    y *= np.float32(1.0 / np.sqrt(32.0))
    return y.reshape(orig_shape)


def _f32_to_bf16_u16_exact(w_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 (uses native_ffi when available)."""
    arr = np.ascontiguousarray(w_f32, dtype=np.float32)
    fn = getattr(ffi, "f32_to_bf16_u16", None)
    if callable(fn):
        return np.asarray(fn(arr), dtype=np.uint16)
    u32 = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32_exact(bf: np.ndarray) -> np.ndarray:
    fn = getattr(ffi, "bf16_u16_to_f32", None)
    if callable(fn):
        return np.asarray(fn(bf), dtype=np.float32)
    return (np.asarray(bf, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _pack_nxq4_h_np(w_f32: np.ndarray, *, with_outliers: bool) -> dict[str, Any]:
    """Pack matrix using orthonormal FWHT-32 + locked 4-bit Lloyd-Max LUT.

    When `with_outliers=True`, extreme residual spikes exceeding a robust per-row
    sigma threshold are extracted into an exact FP16 sparse escape lane
    (`col_u16 + val_f16` = 4 B/escape, capped at 2% of elements) before FWHT-32.
    """
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ4_H requires cols % 32 == 0, got {cols}")
    work = np.ascontiguousarray(w_f32, dtype=np.float32)
    esc_rows: list[np.ndarray] = []
    esc_cols: list[np.ndarray] = []
    esc_vals_f16: list[np.ndarray] = []
    esc_bytes = 0
    if with_outliers:
        # Robust per-row sigma via MAD avoids outlier self-masking.
        med = np.median(np.abs(work), axis=1, keepdims=True)
        rob_sigma = np.maximum(med * np.float32(1.4826), np.float32(1e-6))
        thr = rob_sigma * np.float32(4.25)
        abs_w = np.abs(work)
        max_esc = max(1, int(work.size * 0.02))
        mask = abs_w > thr
        cnt = int(np.count_nonzero(mask))
        if cnt > max_esc:
            scores = np.where(mask, abs_w / rob_sigma, np.float32(-1.0)).ravel()
            top_idx = np.argpartition(scores, -max_esc)[-max_esc:]
            mask = np.zeros(work.size, dtype=bool)
            mask[top_idx] = True
            mask = mask.reshape(rows, cols)
            cnt = max_esc
        if cnt > 0:
            rr, cc = np.nonzero(mask)
            vals16 = work[rr, cc].astype(np.float16)
            esc_rows.append(rr.astype(np.int32))
            esc_cols.append(cc.astype(np.uint16))
            esc_vals_f16.append(vals16)
            work = work.copy()
            work[rr, cc] = np.float32(0.0)
            # 2B row header + 4B (col_u16, val_f16) per escape
            esc_bytes = rows * 2 + cnt * 4

    nb = cols // 32
    rot = _fwht32_ortho(work).reshape(rows * nb, 32)
    rms = np.sqrt(np.mean(rot * rot, axis=1, keepdims=True))
    inv_s = np.where(rms > np.float32(1e-12), np.float32(1.0) / rms, np.float32(0.0))
    normed = rot * inv_s
    q_idx = np.argmin(np.abs(normed[:, :, None] - NXQ4_LUT_F32[None, None, :]), axis=2).astype(np.uint8)
    c = NXQ4_LUT_F32[q_idx]
    denom = np.sum(c * c, axis=1, keepdims=True)
    # 1-step MSE-optimal OLS block scale stored in fp16
    d_opt = np.where(denom > np.float32(1e-12), np.sum(rot * c, axis=1, keepdims=True) / denom, rms)
    d_f16 = np.maximum(d_opt, np.float32(0.0)).astype(np.float16)
    qs = (q_idx[:, :16] | (q_idx[:, 16:] << np.uint8(4))).astype(np.uint8)
    packed_blocks = np.concatenate([d_f16.view(np.uint8).reshape(rows * nb, 2), qs], axis=1).tobytes()
    return {
        "rows": rows,
        "cols": cols,
        "blocks": packed_blocks,
        "esc_rows": esc_rows[0] if esc_rows else None,
        "esc_cols": esc_cols[0] if esc_cols else None,
        "esc_vals_f16": esc_vals_f16[0] if esc_vals_f16 else None,
        "packed_bytes": len(packed_blocks) + esc_bytes,
    }


def _dequant_nxq4_h_np(pkg: dict[str, Any]) -> np.ndarray:
    rows, cols = int(pkg["rows"]), int(pkg["cols"])
    nb = cols // 32
    raw = np.frombuffer(pkg["blocks"], dtype=np.uint8, count=rows * nb * 18).reshape(rows * nb, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    lo = NXQ4_LUT_F32[qs & 0x0F]
    hi = NXQ4_LUT_F32[qs >> 4]
    rot = np.concatenate([lo, hi], axis=1) * d
    w = _fwht32_ortho(rot.reshape(rows, cols))
    if pkg["esc_rows"] is not None:
        w = w.copy()
        w[pkg["esc_rows"], pkg["esc_cols"].astype(np.int32)] = pkg["esc_vals_f16"].astype(np.float32)
    return w.astype(np.float32, copy=False)


def _pack_nxq2_h_np(w_f32: np.ndarray) -> dict[str, Any]:
    """Pack matrix using orthonormal FWHT-32 + locked 2-bit Lloyd-Max LUT (2.5 bpw)."""
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ2_H requires cols % 32 == 0, got {cols}")
    nb = cols // 32
    rot = _fwht32_ortho(w_f32).reshape(rows * nb, 32)
    rms = np.sqrt(np.mean(rot * rot, axis=1, keepdims=True))
    inv_s = np.where(rms > np.float32(1e-12), np.float32(1.0) / rms, np.float32(0.0))
    normed = rot * inv_s
    q_idx = np.argmin(np.abs(normed[:, :, None] - NXQ2_LUT_F32[None, None, :]), axis=2).astype(np.uint8)
    c = NXQ2_LUT_F32[q_idx]
    denom = np.sum(c * c, axis=1, keepdims=True)
    d_opt = np.where(denom > np.float32(1e-12), np.sum(rot * c, axis=1, keepdims=True) / denom, rms)
    d_f16 = np.maximum(d_opt, np.float32(0.0)).astype(np.float16)
    qs = (
        q_idx[:, 0:8]
        | (q_idx[:, 8:16] << np.uint8(2))
        | (q_idx[:, 16:24] << np.uint8(4))
        | (q_idx[:, 24:32] << np.uint8(6))
    ).astype(np.uint8)
    packed_blocks = np.concatenate([d_f16.view(np.uint8).reshape(rows * nb, 2), qs], axis=1).tobytes()
    return {
        "rows": rows,
        "cols": cols,
        "blocks": packed_blocks,
        "packed_bytes": len(packed_blocks),
    }


def _dequant_nxq2_h_np(pkg: dict[str, Any]) -> np.ndarray:
    rows, cols = int(pkg["rows"]), int(pkg["cols"])
    nb = cols // 32
    raw = np.frombuffer(pkg["blocks"], dtype=np.uint8, count=rows * nb * 10).reshape(rows * nb, 10)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    c0 = NXQ2_LUT_F32[qs & 0x03]
    c1 = NXQ2_LUT_F32[(qs >> 2) & 0x03]
    c2 = NXQ2_LUT_F32[(qs >> 4) & 0x03]
    c3 = NXQ2_LUT_F32[(qs >> 6) & 0x03]
    rot = np.concatenate([c0, c1, c2, c3], axis=1) * d
    return _fwht32_ortho(rot.reshape(rows, cols)).astype(np.float32, copy=False)


def _e8_nearest_shell_o8(u: np.ndarray) -> np.ndarray:
    """Exact O(8) nearest-point search over canonical 256-entry `kE8C1` shell."""
    n = int(u.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    ar = np.arange(n)
    au = np.abs(u)
    order = np.argsort(-au, axis=1)
    top0 = order[:, 0]
    top1 = order[:, 1]
    a0 = au[ar, top0]
    a1 = au[ar, top1]

    # Type-1: (±1, ±1, 0^6), ||c||^2 = 2, score = 2*(|u_i| + |u_j|) - 2
    i1 = np.minimum(top0, top1)
    j1 = np.maximum(top0, top1)
    b1 = (u[ar, i1] < np.float32(0.0)).astype(np.int64)
    b2 = (u[ar, j1] < np.float32(0.0)).astype(np.int64)
    idx1 = _E8_T1_MAP[i1, j1, b1, b2]
    sc1 = np.float32(2.0) * (a0 + a1) - np.float32(2.0)

    # Type-2: (±0.5)^8 even minus count, ||c||^2 = 2, score = sum(±u) - 2
    neg = u < np.float32(0.0)
    odd = (np.sum(neg, axis=1) & 1) == 1
    if np.any(odd):
        min_pos = order[:, 7]
        neg = neg.copy()
        neg[odd, min_pos[odd]] = ~neg[odd, min_pos[odd]]
    sum_signed = np.sum(np.where(neg, -u, u), axis=1)
    idx2 = (np.uint8(112) + np.sum(neg[:, :7].astype(np.uint8) * _E8_T2_BIT_W[None, :], axis=1)).astype(np.uint8)
    sc2 = sum_signed - np.float32(2.0)

    # Type-3: (±1, 0^7), ||c||^2 = 1, score = 2*|u_i| - 1
    neg_top0 = (u[ar, top0] < np.float32(0.0)).astype(np.uint8)
    idx3 = (np.uint8(240) + np.uint8(2) * top0.astype(np.uint8) + neg_top0).astype(np.uint8)
    sc3 = np.float32(2.0) * a0 - np.float32(1.0)

    best = np.where(sc2 >= sc1, idx2, idx1)
    best_sc = np.maximum(sc1, sc2)
    return np.where(sc3 > best_sc, idx3, best).astype(np.uint8)


def _e8_assign_2shell_topk(
    y_dot_c1: np.ndarray,
    y_dot_c2: np.ndarray,
    d_sub: np.ndarray,
    topk: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-K joint 2-shell E8 assignment over canonical `kE8C1`/`kE8C2`."""
    n_sub = int(y_dot_c1.shape[0])
    rows_idx = np.arange(n_sub)
    d_half = d_sub * np.float32(0.5)
    sc1 = y_dot_c1 - d_half[:, None] * _E8_C1_N2[None, :]
    tk = np.argpartition(-sc1, topk, axis=-1)[:, :topk]
    best_score = np.full(n_sub, -np.inf, dtype=np.float32)
    best_i1 = np.zeros(n_sub, dtype=np.uint8)
    best_i2 = np.zeros(n_sub, dtype=np.uint8)
    for k in range(topk):
        c1i = tk[:, k]
        base_s = y_dot_c1[rows_idx, c1i] - d_half * _E8_C1_N2[c1i]
        sc2 = y_dot_c2 - d_sub[:, None] * _E8_C1_DOT_C2[c1i] - d_half[:, None] * _E8_C2_N2[None, :]
        c2i = np.argmax(sc2, axis=-1)
        tot_s = base_s + sc2[rows_idx, c2i]
        imp = tot_s > best_score
        best_score = np.where(imp, tot_s, best_score)
        best_i1 = np.where(imp, c1i.astype(np.uint8), best_i1)
        best_i2 = np.where(imp, c2i.astype(np.uint8), best_i2)
    return best_i1, best_i2


def _encode_e8_blocks_np(blocks_f32: np.ndarray) -> bytes:
    """Pack `[n_blocks, 32]` FP32 blocks into canonical 10B/block `NXQ2_E8`."""
    n_blk = int(blocks_f32.shape[0])
    if n_blk == 0:
        return b""
    y = np.ascontiguousarray(blocks_f32, dtype=np.float32).reshape(n_blk, 32)
    rms = np.sqrt(np.mean(y * y, axis=-1)).astype(np.float32)
    y8 = y.reshape(n_blk * 4, 8)
    y_dot_c1 = y8 @ _E8_C1_F32_T
    y_dot_c2 = y8 @ _E8_C2_F32_T

    best_err = np.full(n_blk, np.inf, dtype=np.float32)
    best_d = np.zeros(n_blk, dtype=np.float32)

    for g in (1.25, 1.65, 2.05):
        d = rms * np.float32(g)
        si1, si2 = _e8_assign_2shell_topk(y_dot_c1, y_dot_c2, np.repeat(d, 4), topk=4)
        q = (_E8_C1_F32[si1] + _E8_C2_F32[si2]).reshape(n_blk, 32)
        denom = np.sum(q * q, axis=-1)
        numer = np.sum(y * q, axis=-1)
        d_opt = np.divide(numer, denom, out=np.zeros_like(denom), where=(denom > np.float32(1e-12))).astype(np.float32)
        d_opt = np.maximum(d_opt, np.float32(0.0))
        err_b = np.sum((y - q * d_opt[:, None]) ** 2, axis=-1)
        imp_b = err_b < best_err
        best_err = np.where(imp_b, err_b, best_err)
        best_d = np.where(imp_b, d_opt, best_d)

    # Quantize block scale to FP16 LE (canonical: (kE8C1 + kE8C2) * fp16(d) * (1/64)) and lock indices.
    d_f16 = np.clip(best_d, np.float32(0.0), np.float32(65504.0)).astype("<f2")
    d_eff = d_f16.astype(np.float32)
    idx1, idx2 = _e8_assign_2shell_topk(y_dot_c1, y_dot_c2, np.repeat(d_eff, 4), topk=4)
    zero_b = d_eff <= np.float32(0.0)
    i1_b = idx1.reshape(n_blk, 4)
    i2_b = idx2.reshape(n_blk, 4)
    if np.any(zero_b):
        i1_b[zero_b] = 0
        i2_b[zero_b] = 0

    out = np.empty((n_blk, 10), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2::2] = i1_b
    out[:, 3::2] = i2_b
    return out.tobytes()


def _decode_e8_blocks_np(raw_bytes: bytes, n_blocks: int) -> np.ndarray:
    """Decode canonical 10B/block `NXQ2_E8` bytes into `[n_blocks, 32]` FP32."""
    if n_blocks == 0:
        return np.empty((0, 32), dtype=np.float32)
    raw = np.frombuffer(raw_bytes, dtype=np.uint8, count=n_blocks * 10).reshape(n_blocks, 10)
    d_f32 = raw[:, :2].copy().view("<f2").reshape(n_blocks).astype(np.float32)
    idx1 = raw[:, 2::2]
    idx2 = raw[:, 3::2]
    recon = (_E8_C1_I16[idx1].astype(np.float32) + _E8_C2_I16[idx2].astype(np.float32)) * _E8_INV_SCALE
    return (recon * d_f32[:, None, None]).reshape(n_blocks, 32).astype(np.float32, copy=False)


def _pack_nxq2_e8_np(w_f32: np.ndarray) -> dict[str, Any]:
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ2_E8 requires cols % 32 == 0, got {cols}")
    nb = rows * (cols // 32)
    packed = _encode_e8_blocks_np(np.ascontiguousarray(w_f32, dtype=np.float32).reshape(nb, 32))
    return {"rows": rows, "cols": cols, "blocks": packed, "packed_bytes": len(packed)}


def _dequant_nxq2_e8_np(pkg: dict[str, Any]) -> np.ndarray:
    rows, cols = int(pkg["rows"]), int(pkg["cols"])
    nb = rows * (cols // 32)
    return _decode_e8_blocks_np(pkg["blocks"], nb).reshape(rows, cols)


def _pack_nxq_mix_np(w_f32: np.ndarray, *, top_p_4bit: float = 0.30, apply_fwht: bool = True) -> dict[str, Any]:
    """Mixed-bit FWHT-32 codec: top `top_p_4bit` energy blocks NXQ4_H (18B), rest NXQ2_E8 (10B) + 1 bit/blk bitmap."""
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ_MIX requires cols % 32 == 0, got {cols}")
    nb = rows * (cols // 32)
    work = _fwht32_ortho(w_f32) if apply_fwht else np.ascontiguousarray(w_f32, dtype=np.float32)
    blocks = work.reshape(nb, 32)
    energies = np.sum(blocks * blocks, axis=1)
    k4 = max(0, min(nb, int(round(float(nb) * float(top_p_4bit)))))
    is_4bit = np.zeros(nb, dtype=bool)
    if k4 == nb:
        is_4bit[:] = True
    elif k4 > 0:
        top_idx = np.argpartition(energies, -k4)[-k4:]
        is_4bit[top_idx] = True

    idx4 = np.flatnonzero(is_4bit)
    idx2 = np.flatnonzero(~is_4bit)

    b4 = b""
    if idx4.size > 0:
        blk4 = blocks[idx4]
        rms4 = np.sqrt(np.mean(blk4 * blk4, axis=1, keepdims=True))
        inv_s4 = np.where(rms4 > np.float32(1e-12), np.float32(1.0) / rms4, np.float32(0.0))
        q_idx = np.argmin(np.abs((blk4 * inv_s4)[:, :, None] - NXQ4_LUT_F32[None, None, :]), axis=2).astype(np.uint8)
        c = NXQ4_LUT_F32[q_idx]
        denom = np.sum(c * c, axis=1, keepdims=True)
        d_opt = np.where(denom > np.float32(1e-12), np.sum(blk4 * c, axis=1, keepdims=True) / denom, rms4)
        d_f16 = np.maximum(d_opt, np.float32(0.0)).astype("<f2")
        qs = (q_idx[:, :16] | (q_idx[:, 16:] << np.uint8(4))).astype(np.uint8)
        b4 = np.concatenate([d_f16.view(np.uint8).reshape(idx4.size, 2), qs], axis=1).tobytes()

    b2 = _encode_e8_blocks_np(blocks[idx2]) if idx2.size > 0 else b""
    bitmap_bytes = (nb + 7) // 8
    return {
        "rows": rows,
        "cols": cols,
        "apply_fwht": bool(apply_fwht),
        "is_4bit": is_4bit,
        "blocks_4": b4,
        "blocks_2": b2,
        "packed_bytes": len(b4) + len(b2) + bitmap_bytes,
        "blocks_4bit": int(idx4.size),
        "blocks_e8": int(idx2.size),
    }


def _dequant_nxq_mix_np(pkg: dict[str, Any]) -> np.ndarray:
    rows, cols = int(pkg["rows"]), int(pkg["cols"])
    nb = rows * (cols // 32)
    is_4bit = np.asarray(pkg["is_4bit"], dtype=bool)
    out = np.zeros((nb, 32), dtype=np.float32)
    idx4 = np.flatnonzero(is_4bit)
    idx2 = np.flatnonzero(~is_4bit)
    if idx4.size > 0:
        raw4 = np.frombuffer(pkg["blocks_4"], dtype=np.uint8, count=idx4.size * 18).reshape(idx4.size, 18)
        d4 = raw4[:, :2].copy().view("<f2").astype(np.float32)
        qs = raw4[:, 2:]
        out[idx4] = np.concatenate([NXQ4_LUT_F32[qs & 0x0F], NXQ4_LUT_F32[qs >> 4]], axis=1) * d4
    if idx2.size > 0:
        out[idx2] = _decode_e8_blocks_np(pkg["blocks_2"], int(idx2.size))
    mat = out.reshape(rows, cols)
    return _fwht32_ortho(mat) if pkg.get("apply_fwht", True) else mat


def _pack_iq2_xxs_np(w_f32: np.ndarray) -> bytes:
    """Clean-room GGML IQ2_XXS (type 16, 256 elems -> 66 B) encoder."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 256) != 0:
        raise ValueError(f"IQ2_XXS requires cols % 256 == 0, got {cols}")
    nb = (rows * cols) // 256
    # [nb, 8 sub-blocks, 4 groups, 8 elems]
    groups = w.reshape(nb, 8, 4, 8)
    abs_g = np.abs(groups)

    # Encode 7-bit sign index; KSIGNS_IQ2XS sets bit-7 to enforce even parity.
    neg_bits = (groups < np.float32(0.0)).astype(np.uint8)
    bit_weights = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.uint8)
    s_idx = np.sum(neg_bits[:, :, :, :7] * bit_weights[None, None, None, :], axis=3).astype(np.uint8)
    eff_signs = _iqt.KSIGNS_IQ2XS[s_idx.astype(np.int64)]
    sign_f = np.where((eff_signs[:, :, :, None] & _iqt.KMASK_IQ2XS[None, None, None, :]) != 0, np.float32(-1.0), np.float32(1.0))
    # Signed target along the representable parity-constrained sign vector.
    signed_proj = groups * sign_f  # [nb, 8, 4, 8]

    # Pick optimal grid vector per group via BLAS matmul on non-negative weights.
    flat_proj = np.maximum(signed_proj, np.float32(0.0)).reshape(-1, 8)
    best_idx_all = np.empty(flat_proj.shape[0], dtype=np.uint8)
    best_db_all = np.empty(flat_proj.shape[0], dtype=np.float32)
    # Chunked to bound peak temp memory for 1024x2048 matrices (~262k groups).
    chunk = 8192
    for start in range(0, flat_proj.shape[0], chunk):
        end = min(flat_proj.shape[0], start + chunk)
        blk = flat_proj[start:end]
        # Grid L2 norms differ, so score by cosine proxy `dot / ||g||` first.
        dots = blk @ _IQ2XXS_GRID_T  # [C, 256]
        inv_gn = np.float32(1.0) / np.sqrt(np.maximum(_IQ2XXS_GRID_NORM2, np.float32(1e-6)))
        idx_c = np.argmax(dots * inv_gn[None, :], axis=1)
        g_norm2 = np.maximum(_IQ2XXS_GRID_NORM2[idx_c], np.float32(1e-6))
        best_dot = dots[np.arange(end - start), idx_c]
        best_idx_all[start:end] = idx_c.astype(np.uint8)
        best_db_all[start:end] = best_dot / g_norm2

    grid_idx = best_idx_all.reshape(nb, 8, 4)
    g_vecs = _IQ2XXS_GRID_U8[grid_idx.astype(np.int64)] * sign_f  # [nb, 8, 4, 8]
    # Per-sub-block optimal scale db_sub = dot(w, g) / dot(g, g).
    num_sub = np.sum(groups * g_vecs, axis=(2, 3))
    den_sub = np.maximum(np.sum(g_vecs * g_vecs, axis=(2, 3)), np.float32(1e-12))
    db_sub = np.maximum(num_sub / den_sub, np.float32(0.0))  # [nb, 8]

    # Super-block fp16 scale d: db = d * (0.5 + ls) * 0.25 with ls in [0..15] (max 3.875 * d).
    max_db = np.max(db_sub, axis=1)
    d_f32 = (max_db / np.float32(3.875)).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)[:, None]
    ls = np.where(
        d_eff > np.float32(0.0),
        np.clip(np.rint(db_sub / np.maximum(d_eff * np.float32(0.25), np.float32(1e-30)) - np.float32(0.5)), 0, 15),
        0,
    ).astype(np.uint32)

    aux0 = (
        grid_idx[:, :, 0].astype(np.uint32)
        | (grid_idx[:, :, 1].astype(np.uint32) << np.uint32(8))
        | (grid_idx[:, :, 2].astype(np.uint32) << np.uint32(16))
        | (grid_idx[:, :, 3].astype(np.uint32) << np.uint32(24))
    )
    aux1 = (
        s_idx[:, :, 0].astype(np.uint32)
        | (s_idx[:, :, 1].astype(np.uint32) << np.uint32(7))
        | (s_idx[:, :, 2].astype(np.uint32) << np.uint32(14))
        | (s_idx[:, :, 3].astype(np.uint32) << np.uint32(21))
        | (ls << np.uint32(28))
    )
    qs_u32 = np.stack([aux0, aux1], axis=2).reshape(nb, 16)
    qs_u8 = qs_u32.view(np.uint8).reshape(nb, 64)
    d_u8 = d_f16.view(np.uint8).reshape(nb, 2)
    return np.concatenate([d_u8, qs_u8], axis=1).reshape(-1).tobytes()


def _compute_metrics(w_ref: np.ndarray, w_hat: np.ndarray) -> dict[str, float]:
    diff = w_ref - w_hat
    sig_p = float(np.sum(w_ref.astype(np.float64) ** 2))
    err_p = float(np.sum(diff.astype(np.float64) ** 2))
    if err_p <= 0.0:
        sqnr_db = 120.0
    elif sig_p <= 0.0:
        sqnr_db = 0.0
    else:
        sqnr_db = float(10.0 * np.log10(sig_p / err_p))
    ref_n = float(np.sqrt(sig_p))
    hat_n = float(np.linalg.norm(w_hat.astype(np.float64)))
    if ref_n > 0.0 and hat_n > 0.0:
        cosine = float(np.sum(w_ref.astype(np.float64) * w_hat.astype(np.float64)) / (ref_n * hat_n))
    else:
        cosine = 0.0
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(err_p / max(1, w_ref.size)))
    return {
        "sqnr_db": round(sqnr_db, 4),
        "cosine": round(cosine, 6),
        "max_abs_error": round(max_abs, 6),
        "rmse": round(rmse, 6),
    }


def _try_native_nxq_eval(
    fmt: str,
    w: np.ndarray,
    x: np.ndarray,
    gemm_iters: int,
    outlier_frac: float = 0.01,
) -> dict[str, Any] | None:
    """Dynamically delegate to native `NxqMatrix` / `NxqMixMatrix` if present."""
    if not getattr(ffi, "native_available", False):
        return None
    if fmt == "nxq_mix":
        mix_cls = getattr(ffi, "NxqMixMatrix", None)
        if mix_cls is not None and hasattr(mix_cls, "from_f32"):
            try:
                t0 = time.perf_counter()
                mat = mix_cls.from_f32(w, top_p_4bit=0.30, apply_fwht=True, select_mode=0)
                quant_ms = (time.perf_counter() - t0) * 1e3
                t1 = time.perf_counter()
                w_hat = np.asarray(mat.dequant_f32(), dtype=np.float32)[:, : w.shape[1]]
                dequant_ms = (time.perf_counter() - t1) * 1e3
                t2 = time.perf_counter()
                y_hat = None
                for _ in range(gemm_iters):
                    y_hat = mat.gemm(x)
                gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
                packed_bytes = int(getattr(mat, "nbytes", 0))
                if packed_bytes > 0:
                    return {
                        "w_hat": w_hat,
                        "y_hat": np.asarray(y_hat, dtype=np.float32) if y_hat is not None else None,
                        "packed_bytes": packed_bytes,
                        "quant_ms": quant_ms,
                        "dequant_ms": dequant_ms,
                        "gemm_ms": gemm_ms,
                        "native_accel": bool(getattr(mat, "is_native", False)),
                    }
            except (TypeError, ValueError, AttributeError, RuntimeError, OSError):
                return None
        return None

    qtype_name_map = {
        "nxq2_h": "NEXUS_QTYPE_NXQ2_H",
        "nxq2_e8": "NEXUS_QTYPE_NXQ2_E8",
        "nxq4_h": "NEXUS_QTYPE_NXQ4_H",
        "nxq4_h_no_outliers": "NEXUS_QTYPE_NXQ4_H",
    }
    qtype_id = getattr(ffi, qtype_name_map.get(fmt, "NEXUS_QTYPE_NXQ4_H"), None)
    if qtype_id is None:
        return None
    nxq_cls = getattr(ffi, "NxqMatrix", None)
    if nxq_cls is not None and hasattr(nxq_cls, "from_f32"):
        try:
            t0 = time.perf_counter()
            if fmt == "nxq4_h_no_outliers":
                mat = nxq_cls.from_f32(w, qtype=qtype_id, outlier_pct=0.0, k_sigma=0.0, val_dtype="f16")
            elif fmt == "nxq4_h":
                eff_pct = min(0.02, max(0.0025, float(outlier_frac))) if float(outlier_frac) > 0.0 else 0.0
                mat = nxq_cls.from_f32(w, qtype=qtype_id, outlier_pct=eff_pct, k_sigma=4.0, val_dtype="f16")
            else:
                mat = nxq_cls.from_f32(w, qtype=qtype_id, outlier_pct=0.0, k_sigma=0.0, val_dtype="f16")
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = np.asarray(mat.dequant_f32(), dtype=np.float32)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            y_hat = None
            for _ in range(gemm_iters):
                y_hat = mat.gemm(x)
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = int(getattr(mat, "nbytes", 0))
            if packed_bytes > 0:
                return {
                    "w_hat": w_hat,
                    "y_hat": np.asarray(y_hat, dtype=np.float32) if y_hat is not None else None,
                    "packed_bytes": packed_bytes,
                    "quant_ms": quant_ms,
                    "dequant_ms": dequant_ms,
                    "gemm_ms": gemm_ms,
                    "native_accel": bool(getattr(mat, "is_native", False)),
                }
        except (TypeError, ValueError, AttributeError, RuntimeError, OSError):
            return None
    return None


def _eval_format(
    fmt: str,
    w: np.ndarray,
    x: np.ndarray,
    y_ref: np.ndarray,
    gemm_iters: int,
    outlier_frac: float = 0.01,
) -> dict[str, Any]:
    rows, cols = int(w.shape[0]), int(w.shape[1])
    total_elems = rows * cols
    lib = ffi.load_core_lib() if hasattr(ffi, "load_core_lib") else None
    has_native_quant = bool(
        getattr(ffi, "native_available", False)
        and lib is not None
        and hasattr(lib, "nexus_quant_pack_f32")
        and hasattr(lib, "nexus_quant_dequant_f32")
        and hasattr(lib, "nexus_quant_gemm_f32")
    )

    native_accel = False
    y_hat: np.ndarray | None = None

    if fmt in ("nxq4_h", "nxq4_h_no_outliers", "nxq_mix", "nxq2_e8", "nxq2_h"):
        nat = _try_native_nxq_eval(fmt, w, x, gemm_iters, outlier_frac=outlier_frac)
        if nat is not None:
            w_hat = nat["w_hat"]
            y_hat = nat["y_hat"]
            packed_bytes = nat["packed_bytes"]
            quant_ms = nat["quant_ms"]
            dequant_ms = nat["dequant_ms"]
            gemm_ms = nat["gemm_ms"]
            native_accel = bool(nat["native_accel"])
        elif fmt == "nxq_mix":
            t0 = time.perf_counter()
            pkg = _pack_nxq_mix_np(w, top_p_4bit=0.30, apply_fwht=True)
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = _dequant_nxq_mix_np(pkg)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            for _ in range(gemm_iters):
                y_hat = x @ w_hat.T
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = int(pkg["packed_bytes"])
        elif fmt == "nxq2_e8":
            t0 = time.perf_counter()
            pkg = _pack_nxq2_e8_np(w)
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = _dequant_nxq2_e8_np(pkg)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            for _ in range(gemm_iters):
                y_hat = x @ w_hat.T
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = int(pkg["packed_bytes"])
        elif fmt == "nxq2_h":
            t0 = time.perf_counter()
            pkg = _pack_nxq2_h_np(w)
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = _dequant_nxq2_h_np(pkg)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            for _ in range(gemm_iters):
                y_hat = x @ w_hat.T
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = int(pkg["packed_bytes"])
        else:
            with_out = fmt == "nxq4_h"
            t0 = time.perf_counter()
            pkg = _pack_nxq4_h_np(w, with_outliers=with_out)
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = _dequant_nxq4_h_np(pkg)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            for _ in range(gemm_iters):
                y_hat = x @ w_hat.T
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = int(pkg["packed_bytes"])
    elif fmt == "q4_0":
        t0 = time.perf_counter()
        qm = ffi.QuantMatrix.from_f32(w, qtype=ffi.NEXUS_QTYPE_Q4_0)
        quant_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        w_hat = qm.dequant_f32(strip_pad=True)
        dequant_ms = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        for _ in range(gemm_iters):
            y_hat = qm.gemm(x)
        gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
        packed_bytes = int(qm.nbytes)
        native_accel = has_native_quant
    elif fmt == "iq4_nl":
        t0 = time.perf_counter()
        qm = ffi.QuantMatrix.from_f32(w, qtype=ffi.NEXUS_QTYPE_IQ4_NL)
        quant_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        w_hat = qm.dequant_f32(strip_pad=True)
        dequant_ms = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        for _ in range(gemm_iters):
            y_hat = qm.gemm(x)
        gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
        packed_bytes = int(qm.nbytes)
        native_accel = bool(
            getattr(ffi, "native_available", False)
            and lib is not None
            and hasattr(lib, "nexus_iq4_nl_dequant_f32")
        )
    elif fmt == "iq2_xxs":
        used_native = False
        if has_native_quant and hasattr(ffi, "NEXUS_QTYPE_IQ2_XXS"):
            try:
                t0 = time.perf_counter()
                qm = ffi.QuantMatrix.from_f32(w, qtype=ffi.NEXUS_QTYPE_IQ2_XXS)
                quant_ms = (time.perf_counter() - t0) * 1e3
                t1 = time.perf_counter()
                w_hat = qm.dequant_f32(strip_pad=True)
                dequant_ms = (time.perf_counter() - t1) * 1e3
                t2 = time.perf_counter()
                for _ in range(gemm_iters):
                    y_hat = qm.gemm(x)
                gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
                packed_bytes = int(qm.nbytes)
                native_accel = True
                used_native = True
            except (ValueError, RuntimeError, OSError):
                used_native = False
        if not used_native:
            t0 = time.perf_counter()
            blob = _pack_iq2_xxs_np(w)
            quant_ms = (time.perf_counter() - t0) * 1e3
            t1 = time.perf_counter()
            w_hat = _iqt.dequant_iq2_xxs(blob, rows, cols)
            dequant_ms = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            for _ in range(gemm_iters):
                y_hat = x @ w_hat.T
            gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
            packed_bytes = len(blob)
            native_accel = False
    elif fmt == "bf16":
        t0 = time.perf_counter()
        bf = _f32_to_bf16_u16_exact(w)
        quant_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        w_hat = _bf16_u16_to_f32_exact(bf)
        dequant_ms = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        for _ in range(gemm_iters):
            y_hat = x @ w_hat.T
        gemm_ms = (time.perf_counter() - t2) * 1e3 / gemm_iters
        packed_bytes = int(bf.nbytes)
        native_accel = bool(
            getattr(ffi, "native_available", False)
            and lib is not None
            and hasattr(lib, "nexus_f32_to_bf16_u16")
        )
    else:
        raise ValueError(f"Unsupported format {fmt!r}")

    metrics = _compute_metrics(w, w_hat)
    gemm_max_err = float(np.max(np.abs(y_ref - y_hat))) if y_hat is not None else 0.0
    bpw = (float(packed_bytes) * 8.0) / float(max(1, total_elems))
    total_ms = quant_ms + dequant_ms + gemm_ms
    return {
        "format": fmt,
        "label": _FORMAT_LABELS.get(fmt, fmt.upper()),
        "sqnr_db": metrics["sqnr_db"],
        "cosine": metrics["cosine"],
        "max_abs_error": metrics["max_abs_error"],
        "rmse": metrics["rmse"],
        "bpw": round(bpw, 4),
        "packed_bytes": int(packed_bytes),
        "quant_ms": round(quant_ms, 3),
        "dequant_ms": round(dequant_ms, 3),
        "gemm_ms": round(gemm_ms, 3),
        "total_ms": round(total_ms, 3),
        "gemm_max_abs_err": round(gemm_max_err, 6),
        "native_accel": native_accel,
        "delta_sqnr_vs_q4_0_db": 0.0,
    }


def run_quant_comparison(
    *,
    rows: int = 128,
    cols: int = 512,
    seed: int = 42,
    outlier_frac: float = 0.01,
    outlier_scale: float = 15.0,
    gemm_iters: int = 3,
    formats: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run a real live quantization benchmark comparing NXQ, GGML, and BF16 formats."""
    r = int(rows)
    c = int(cols)
    if r < 32 or r > 1024:
        raise ValueError(f"rows must be in [32, 1024], got {r}")
    if c < 256 or c > 2048 or (c % 256) != 0:
        raise ValueError(f"cols must be in [256, 2048] and divisible by 256, got {c}")
    of = float(outlier_frac)
    if not (0.0 <= of <= 0.1):
        raise ValueError(f"outlier_frac must be in [0.0, 0.1], got {of}")
    osc = float(outlier_scale)
    if not (1.0 <= osc <= 100.0):
        raise ValueError(f"outlier_scale must be in [1.0, 100.0], got {osc}")
    iters = int(gemm_iters)
    if not (1 <= iters <= 20):
        raise ValueError(f"gemm_iters must be in [1, 20], got {iters}")

    fmt_list = _normalize_formats(formats)
    rng = np.random.default_rng(int(seed))
    w = rng.standard_normal((r, c)).astype(np.float32) * np.float32(0.05)
    injected_outliers = 0
    if of > 0.0:
        n_out = max(1, int(round(w.size * of)))
        flat_idx = rng.choice(w.size, size=n_out, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_out)
        w.ravel()[flat_idx] *= np.float32(osc)
        w.ravel()[flat_idx] += signs * np.float32(0.05 * osc)
        injected_outliers = int(n_out)

    x = rng.standard_normal((4, c)).astype(np.float32)
    y_ref = x @ w.T

    results: list[dict[str, Any]] = []
    q4_0_sqnr: float | None = None
    for fmt in fmt_list:
        row = _eval_format(fmt, w, x, y_ref, iters, outlier_frac=of)
        results.append(row)
        if fmt == "q4_0":
            q4_0_sqnr = float(row["sqnr_db"])

    if q4_0_sqnr is None:
        base_row = _eval_format("q4_0", w, x, y_ref, 1, outlier_frac=of)
        q4_0_sqnr = float(base_row["sqnr_db"])

    for row in results:
        row["delta_sqnr_vs_q4_0_db"] = round(float(row["sqnr_db"]) - q4_0_sqnr, 3)

    return {
        "rows": r,
        "cols": c,
        "seed": int(seed),
        "outlier_frac": of,
        "outlier_scale": osc,
        "injected_outliers": injected_outliers,
        "gemm_iters": iters,
        "isa": ffi.isa_name() if hasattr(ffi, "isa_name") else "unknown",
        "native_available": bool(getattr(ffi, "native_available", False)),
        "q4_0_baseline_sqnr_db": round(q4_0_sqnr, 4),
        "formats": results,
    }


__all__ = ["AVAILABLE_FORMATS", "run_quant_comparison"]
