#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable, typed runtime library for Nexter v4.1 (Track 53).

Provides structure-probing, algorithm-dispatching, and succinct data-structure
primitives with explicit epistemic contracts, input immutability, exact
round-trip verification hooks, and negative-control refusal paths.

All modules operate strictly inside established physical, information-theoretic,
and complexity bounds: every speedup or memory reduction cites the exact
structural redundancy, fixed key width, sparsity, monotonicity, or spectral
support exploited.  Probabilistic verification (``FreivaldsVerifier``) is
explicitly tagged ``[PROB-VERIFIED]`` and kept separate from ``[ZERO-LOSS]``
deterministic kernels.

No imports from Round 1-9 benchmark scripts.  No global BLAS thread mutation on
import (callers may pin ``OPENBLAS_NUM_THREADS=1`` etc. before importing NumPy
when running single-threaded benchmarks).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numba import njit, prange
import scipy.sparse as sp
import zstandard as zstd

# ---------------------------------------------------------------------------
# Constants: 3 NTT-friendly primes < 2^30 with verified primitive root g = 3.
# Product M = p1 * p2 * p3 = 78,674,626,319,836,206,717,730,817 (~2^86.024).
# ---------------------------------------------------------------------------
NTT_P1: int = 998_244_353  # 119 * 2^23 + 1
NTT_P2: int = 469_762_049  # 7 * 2^26 + 1
NTT_P3: int = 167_772_161  # 5 * 2^25 + 1
NTT_G: int = 3
NTT_MODULUS_PRODUCT: int = NTT_P1 * NTT_P2 * NTT_P3

DEFAULT_ENTROPY_STRIDES: Tuple[int, ...] = (1, 2, 4, 8, 16)


def sha256_bytes(data: Union[bytes, bytearray, memoryview]) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def verify_primitive_root(g: int, mod: int) -> bool:
    """Verify that ``g`` is a primitive root modulo prime ``mod``."""
    if mod < 3 or g <= 1 or g >= mod:
        return False
    phi = mod - 1
    factors: List[int] = []
    d = 2
    temp = phi
    while d * d <= temp:
        if temp % d == 0:
            factors.append(d)
            while temp % d == 0:
                temp //= d
        d += 1
    if temp > 1:
        factors.append(temp)
    return all(pow(g, phi // f, mod) != 1 for f in factors)


def _shannon_entropy_u8(sample: np.ndarray) -> float:
    """Empirical Shannon entropy in bits per byte for a 1-D uint8 array."""
    if sample.size == 0:
        return 0.0
    counts = np.bincount(sample, minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    probs = nz / float(sample.size)
    return float(-np.sum(probs * np.log2(probs)))


# ===========================================================================
# Low-level Numba JIT kernels
# ===========================================================================


# ---------------------------------------------------------------------------
# W1: CSR SpMV (1T)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _csr_spmv_f64_1t(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    n_rows = indptr.shape[0] - 1
    for r in range(n_rows):
        s = 0.0
        start = indptr[r]
        end = indptr[r + 1]
        for k in range(start, end):
            s += data[k] * x[indices[k]]
        y[r] = s
    return y


@njit(cache=False)
def _csr_spmv_i64_1t(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    n_rows = indptr.shape[0] - 1
    for r in range(n_rows):
        s = np.int64(0)
        start = indptr[r]
        end = indptr[r + 1]
        for k in range(start, end):
            s += data[k] * x[indices[k]]
        y[r] = s
    return y


# ---------------------------------------------------------------------------
# W2: Bitpacked Bitmap + 512-bit Rank Directory + SWAR popcount/select
# ---------------------------------------------------------------------------
@njit(cache=False, inline="always")
def popcount64_swar(x: np.uint64) -> np.uint64:
    """Exact branchless 64-bit Hamming weight (SWAR popcount)."""
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    v = x - ((x >> np.uint64(1)) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    return (v * h01) >> np.uint64(56)


@njit(cache=False, inline="always")
def select_in_word64(word: np.uint64, k_zero_based: np.uint32) -> np.uint64:
    """Return bit index [0..63] of the ``k_zero_based``-th set bit in ``word``."""
    rem = k_zero_based
    w = word
    shift = np.uint64(0)
    for _ in range(8):
        b = w & np.uint64(0xFF)
        cnt = np.uint32(popcount64_swar(b))
        if rem < cnt:
            for bit in range(8):
                if (b >> np.uint64(bit)) & np.uint64(1):
                    if rem == np.uint32(0):
                        return shift + np.uint64(bit)
                    rem -= np.uint32(1)
        rem -= cnt
        w >>= np.uint64(8)
        shift += np.uint64(8)
    return np.uint64(63)


@njit(cache=False)
def _bitmap_build_from_keys(
    keys: np.ndarray, universe: int
) -> Tuple[np.ndarray, np.ndarray]:
    n_words = max(1, (universe + 63) >> 6)
    words = np.zeros(n_words, dtype=np.uint64)
    n_keys = keys.shape[0]
    for i in range(n_keys):
        k = np.uint64(keys[i])
        words[k >> np.uint64(6)] |= np.uint64(1) << (k & np.uint64(63))
    n_blocks = (n_words + 7) >> 3
    rank_dir = np.empty(n_blocks + 1, dtype=np.uint32)
    acc = np.uint32(0)
    for b in range(n_blocks):
        rank_dir[b] = acc
        w0 = b << 3
        w1 = min(n_words, w0 + 8)
        for w in range(w0, w1):
            acc += np.uint32(popcount64_swar(words[w]))
    rank_dir[n_blocks] = acc
    return words, rank_dir


@njit(cache=False)
def _bitmap_batch_contains(
    words: np.ndarray, queries: np.ndarray, out: np.ndarray
) -> np.ndarray:
    nq = queries.shape[0]
    for i in range(nq):
        q = np.uint64(queries[i])
        out[i] = np.uint8((words[q >> np.uint64(6)] >> (q & np.uint64(63))) & np.uint64(1))
    return out


@njit(cache=False)
def _bitmap_batch_contains_and_rank(
    words: np.ndarray,
    rank_dir: np.ndarray,
    queries: np.ndarray,
    out_hit: np.ndarray,
    out_rank: np.ndarray,
) -> None:
    nq = queries.shape[0]
    all_ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    for i in range(nq):
        q = np.uint64(queries[i])
        w_idx = q >> np.uint64(6)
        b_idx = w_idx >> np.uint64(3)
        word = words[w_idx]
        bit_off = q & np.uint64(63)
        out_hit[i] = np.uint8((word >> bit_off) & np.uint64(1))
        res = rank_dir[b_idx]
        w0 = b_idx << np.uint64(3)
        for w in range(w0, w_idx):
            res += np.uint32(popcount64_swar(words[w]))
        mask = (np.uint64(2) << bit_off) - np.uint64(1) if bit_off < np.uint64(63) else all_ones
        res += np.uint32(popcount64_swar(word & mask))
        out_rank[i] = res


@njit(cache=False)
def _bitmap_batch_select(
    words: np.ndarray,
    rank_dir: np.ndarray,
    ranks_zero_based: np.ndarray,
    out_pos: np.ndarray,
) -> np.ndarray:
    n_blocks = rank_dir.shape[0] - 1
    n_words = words.shape[0]
    nq = ranks_zero_based.shape[0]
    for i in range(nq):
        r = ranks_zero_based[i]
        lo = 0
        hi = n_blocks
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if rank_dir[mid] <= r:
                lo = mid
            else:
                hi = mid
        rem = r - rank_dir[lo]
        w = lo << 3
        w_end = min(n_words, w + 8)
        pos = np.uint64(0)
        while w < w_end:
            cnt = np.uint32(popcount64_swar(words[w]))
            if rem < cnt:
                pos = (np.uint64(w) << np.uint64(6)) + select_in_word64(words[w], rem)
                break
            rem -= cnt
            w += 1
        out_pos[i] = pos
    return out_pos


# ---------------------------------------------------------------------------
# W3: Zero-Bitrev DIF-DIT Shoup uint32 3-Prime CRT-NTT (1T & 3T)
# ---------------------------------------------------------------------------
@njit(cache=False, inline="always")
def _shoup_mul_u32(x: np.uint32, w: np.uint32, wp: np.uint32, mod: np.uint32) -> np.uint32:
    q = np.uint32((np.uint64(x) * np.uint64(wp)) >> np.uint64(32))
    r = np.uint64(x) * np.uint64(w) - np.uint64(q) * np.uint64(mod)
    if r >= np.uint64(mod):
        r -= np.uint64(mod)
    return np.uint32(r)


@njit(cache=False, inline="always")
def _barrett_mod_u64_to_u32(p: np.uint64, mod: np.uint32, mu: np.uint64) -> np.uint32:
    q = ((p >> np.uint64(29)) * mu) >> np.uint64(31)
    m64 = np.uint64(mod)
    r = p - q * m64
    while r >= m64:
        r -= m64
    return np.uint32(r)


@njit(cache=False, inline="always")
def _mul_mod_u32(x: np.uint32, y: np.uint32, mod: np.uint32, mu: np.uint64) -> np.uint32:
    return _barrett_mod_u64_to_u32(np.uint64(x) * np.uint64(y), mod, mu)


@njit(cache=False)
def _ntt_dif_u32(a: np.ndarray, w: np.ndarray, wp: np.ndarray, mod: np.uint32) -> None:
    n = a.shape[0]
    h = n >> 1
    while h >= 2:
        length = h << 1
        for i in range(0, n, length):
            for k in range(h):
                u = a[i + k]
                v = a[i + k + h]
                s = u + v
                if s >= mod:
                    s -= mod
                d = u - v if u >= v else u + mod - v
                a[i + k] = s
                a[i + k + h] = _shoup_mul_u32(d, w[h + k], wp[h + k], mod)
        h >>= 1
    if n >= 2:
        for i in range(0, n, 2):
            u = a[i]
            v = a[i + 1]
            s = u + v
            if s >= mod:
                s -= mod
            d = u - v if u >= v else u + mod - v
            a[i] = s
            a[i + 1] = d


@njit(cache=False)
def _intt_dit_u32(
    a: np.ndarray,
    wi: np.ndarray,
    wip: np.ndarray,
    mod: np.uint32,
    n_inv: np.uint32,
    n_inv_p: np.uint32,
) -> None:
    n = a.shape[0]
    if n >= 2:
        for i in range(0, n, 2):
            u = a[i]
            v = a[i + 1]
            s = u + v
            if s >= mod:
                s -= mod
            d = u - v if u >= v else u + mod - v
            a[i] = s
            a[i + 1] = d
    h = 2
    while h < n:
        length = h << 1
        for i in range(0, n, length):
            for k in range(h):
                u = a[i + k]
                v = _shoup_mul_u32(a[i + k + h], wi[h + k], wip[h + k], mod)
                s = u + v
                if s >= mod:
                    s -= mod
                d = u - v if u >= v else u + mod - v
                a[i + k] = s
                a[i + k + h] = d
        h <<= 1
    for i in range(n):
        a[i] = _shoup_mul_u32(a[i], n_inv, n_inv_p, mod)


@njit(cache=False)
def _convolve_1prime_u32(
    a: np.ndarray,
    b: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    wf: np.ndarray,
    wfp: np.ndarray,
    wi: np.ndarray,
    wip: np.ndarray,
    mod: np.uint32,
    n_inv: np.uint32,
    n_inv_p: np.uint32,
    mu: np.uint64,
) -> None:
    n_pad = fa.shape[0]
    na = a.shape[0]
    nb = b.shape[0]
    # Exact modulo handles the full uint32 input range safely (even x >= 2*p3).
    for i in range(na):
        x = np.uint32(a[i])
        fa[i] = x % mod if x >= mod else x
    for i in range(na, n_pad):
        fa[i] = np.uint32(0)
    for i in range(nb):
        x = np.uint32(b[i])
        fb[i] = x % mod if x >= mod else x
    for i in range(nb, n_pad):
        fb[i] = np.uint32(0)
    _ntt_dif_u32(fa, wf, wfp, mod)
    _ntt_dif_u32(fb, wf, wfp, mod)
    for i in range(n_pad):
        fa[i] = _mul_mod_u32(fa[i], fb[i], mod, mu)
    _intt_dit_u32(fa, wi, wip, mod, n_inv, n_inv_p)


@njit(cache=False, inline="always")
def _mul_u64_to_u128(x: np.uint64, y: np.uint64) -> Tuple[np.uint64, np.uint64]:
    mask = np.uint64(0xFFFFFFFF)
    x0 = x & mask
    x1 = x >> np.uint64(32)
    y0 = y & mask
    y1 = y >> np.uint64(32)
    p00 = x0 * y0
    p01 = x0 * y1
    p10 = x1 * y0
    p11 = x1 * y1
    mid = (p00 >> np.uint64(32)) + (p01 & mask) + (p10 & mask)
    lo = (p00 & mask) | ((mid & mask) << np.uint64(32))
    hi = p11 + (p01 >> np.uint64(32)) + (p10 >> np.uint64(32)) + (mid >> np.uint64(32))
    return hi, lo


@njit(cache=False)
def _garner_3prime_u128(
    r1: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    out_hi: np.ndarray,
    out_lo: np.ndarray,
    mu2: np.uint64,
    mu3: np.uint64,
    inv_p1_p2: np.uint32,
    inv_p1p2_p3: np.uint32,
) -> None:
    p2_u32 = np.uint32(NTT_P2)
    p3_u32 = np.uint32(NTT_P3)
    p1_u64 = np.uint64(NTT_P1)
    p1p2 = p1_u64 * np.uint64(NTT_P2)
    out_len = out_lo.shape[0]
    for i in range(out_len):
        x1 = r1[i]
        x1_m2 = x1
        if x1_m2 >= p2_u32:
            x1_m2 -= p2_u32
        if x1_m2 >= p2_u32:
            x1_m2 -= p2_u32
        v2 = r2[i]
        d2 = v2 - x1_m2 if v2 >= x1_m2 else (v2 + p2_u32 - x1_m2)
        x2 = _mul_mod_u32(d2, inv_p1_p2, p2_u32, mu2)
        t12 = np.uint64(x1) + p1_u64 * np.uint64(x2)
        t12_m3 = _barrett_mod_u64_to_u32(t12, p3_u32, mu3)
        v3 = r3[i]
        d3 = v3 - t12_m3 if v3 >= t12_m3 else (v3 + p3_u32 - t12_m3)
        x3 = _mul_mod_u32(d3, inv_p1p2_p3, p3_u32, mu3)
        m_hi, m_lo = _mul_u64_to_u128(p1p2, np.uint64(x3))
        new_lo = m_lo + t12
        carry = np.uint64(1) if new_lo < m_lo else np.uint64(0)
        out_hi[i] = m_hi + carry
        out_lo[i] = new_lo


@njit(cache=False)
def _crt_ntt_convolve_u128_1t(
    a: np.ndarray,
    b: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    fb: np.ndarray,
    out_hi: np.ndarray,
    out_lo: np.ndarray,
    wf1: np.ndarray, wfp1: np.ndarray, wi1: np.ndarray, wip1: np.ndarray,
    ni1: np.uint32, nip1: np.uint32, mu1: np.uint64,
    wf2: np.ndarray, wfp2: np.ndarray, wi2: np.ndarray, wip2: np.ndarray,
    ni2: np.uint32, nip2: np.uint32, mu2: np.uint64,
    wf3: np.ndarray, wfp3: np.ndarray, wi3: np.ndarray, wip3: np.ndarray,
    ni3: np.uint32, nip3: np.uint32, mu3: np.uint64,
    inv_p1_p2: np.uint32,
    inv_p1p2_p3: np.uint32,
) -> Tuple[np.ndarray, np.ndarray]:
    _convolve_1prime_u32(a, b, r1, fb, wf1, wfp1, wi1, wip1, np.uint32(NTT_P1), ni1, nip1, mu1)
    _convolve_1prime_u32(a, b, r2, fb, wf2, wfp2, wi2, wip2, np.uint32(NTT_P2), ni2, nip2, mu2)
    _convolve_1prime_u32(a, b, r3, fb, wf3, wfp3, wi3, wip3, np.uint32(NTT_P3), ni3, nip3, mu3)
    _garner_3prime_u128(r1, r2, r3, out_hi, out_lo, mu2, mu3, inv_p1_p2, inv_p1p2_p3)
    return out_hi, out_lo


@njit(cache=False, parallel=True)
def _crt_ntt_convolve_u128_3t(
    a: np.ndarray,
    b: np.ndarray,
    fa_all: np.ndarray,
    fb_all: np.ndarray,
    out_hi: np.ndarray,
    out_lo: np.ndarray,
    wf_all: np.ndarray, wfp_all: np.ndarray, wi_all: np.ndarray, wip_all: np.ndarray,
    mods: np.ndarray, n_invs: np.ndarray, n_inv_ps: np.ndarray, mus: np.ndarray,
    inv_p1_p2: np.uint32,
    inv_p1p2_p3: np.uint32,
) -> Tuple[np.ndarray, np.ndarray]:
    for p_idx in prange(3):
        _convolve_1prime_u32(
            a, b, fa_all[p_idx], fb_all[p_idx],
            wf_all[p_idx], wfp_all[p_idx], wi_all[p_idx], wip_all[p_idx],
            mods[p_idx], n_invs[p_idx], n_inv_ps[p_idx], mus[p_idx],
        )
    _garner_3prime_u128(
        fa_all[0], fa_all[1], fa_all[2], out_hi, out_lo, mus[1], mus[2], inv_p1_p2, inv_p1p2_p3
    )
    return out_hi, out_lo


@njit(cache=False)
def schoolbook_convolve_u128_1t(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact O(N^2) schoolbook convolution returning 128-bit ``(hi, lo)`` limbs."""
    na = a.shape[0]
    nb = b.shape[0]
    out_len = na + nb - 1
    out_hi = np.zeros(out_len, dtype=np.uint64)
    out_lo = np.zeros(out_len, dtype=np.uint64)
    for i in range(na):
        ai = np.uint64(a[i])
        for j in range(nb):
            prod = ai * np.uint64(b[j])
            k = i + j
            old_lo = out_lo[k]
            new_lo = old_lo + prod
            out_lo[k] = new_lo
            if new_lo < old_lo:
                out_hi[k] += np.uint64(1)
    return out_hi, out_lo


@njit(cache=False, parallel=True)
def schoolbook_convolve_u128_par(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel exact O(N^2) schoolbook convolution returning ``(hi, lo)`` limbs."""
    na = a.shape[0]
    nb = b.shape[0]
    out_len = na + nb - 1
    out_hi = np.zeros(out_len, dtype=np.uint64)
    out_lo = np.zeros(out_len, dtype=np.uint64)
    for k in prange(out_len):
        i0 = 0 if k < nb else (k - nb + 1)
        i1 = k + 1 if k + 1 < na else na
        s_lo = np.uint64(0)
        s_hi = np.uint64(0)
        for i in range(i0, i1):
            prod = np.uint64(a[i]) * np.uint64(b[k - i])
            nl = s_lo + prod
            if nl < s_lo:
                s_hi += np.uint64(1)
            s_lo = nl
        out_hi[k] = s_hi
        out_lo[k] = s_lo
    return out_hi, out_lo


# ---------------------------------------------------------------------------
# W4a: Cache-Tiled Hong-Kung GEMM
# ---------------------------------------------------------------------------
@njit(cache=False)
def gemm_naive_ijk_1t(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    m, k_dim = A.shape
    n = B.shape[1]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for k in range(k_dim):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


@njit(cache=False, fastmath={"contract"})
def gemm_hong_kung_4x8_1t(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, BM: int = 64, BN: int = 128, BK: int = 128
) -> np.ndarray:
    """Hong-Kung cache-blocked GEMM with packed panels and 4x8 microkernel."""
    m, k_dim = A.shape
    n = B.shape[1]
    C[:, :] = 0.0
    Ap = np.empty((BM, BK), dtype=np.float64)
    Bp = np.empty((BK, BN), dtype=np.float64)
    for j0 in range(0, n, BN):
        j1 = min(n, j0 + BN)
        bn = j1 - j0
        for k0 in range(0, k_dim, BK):
            k1 = min(k_dim, k0 + BK)
            bk = k1 - k0
            for kk in range(bk):
                for jj in range(bn):
                    Bp[kk, jj] = B[k0 + kk, j0 + jj]
            for i0 in range(0, m, BM):
                i1 = min(m, i0 + BM)
                bm = i1 - i0
                for ii in range(bm):
                    for kk in range(bk):
                        Ap[ii, kk] = A[i0 + ii, k0 + kk]
                ii = 0
                while ii + 4 <= bm:
                    jj = 0
                    while jj + 8 <= bn:
                        i = i0 + ii
                        j = j0 + jj
                        c00 = C[i, j];     c01 = C[i, j+1];   c02 = C[i, j+2];   c03 = C[i, j+3]
                        c04 = C[i, j+4];   c05 = C[i, j+5];   c06 = C[i, j+6];   c07 = C[i, j+7]
                        c10 = C[i+1, j];   c11 = C[i+1, j+1]; c12 = C[i+1, j+2]; c13 = C[i+1, j+3]
                        c14 = C[i+1, j+4]; c15 = C[i+1, j+5]; c16 = C[i+1, j+6]; c17 = C[i+1, j+7]
                        c20 = C[i+2, j];   c21 = C[i+2, j+1]; c22 = C[i+2, j+2]; c23 = C[i+2, j+3]
                        c24 = C[i+2, j+4]; c25 = C[i+2, j+5]; c26 = C[i+2, j+6]; c27 = C[i+2, j+7]
                        c30 = C[i+3, j];   c31 = C[i+3, j+1]; c32 = C[i+3, j+2]; c33 = C[i+3, j+3]
                        c34 = C[i+3, j+4]; c35 = C[i+3, j+5]; c36 = C[i+3, j+6]; c37 = C[i+3, j+7]
                        for kk in range(bk):
                            b0 = Bp[kk, jj];   b1 = Bp[kk, jj+1]; b2 = Bp[kk, jj+2]; b3 = Bp[kk, jj+3]
                            b4 = Bp[kk, jj+4]; b5 = Bp[kk, jj+5]; b6 = Bp[kk, jj+6]; b7 = Bp[kk, jj+7]
                            a0 = Ap[ii, kk]
                            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                            c04 += a0 * b4; c05 += a0 * b5; c06 += a0 * b6; c07 += a0 * b7
                            a1 = Ap[ii+1, kk]
                            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                            c14 += a1 * b4; c15 += a1 * b5; c16 += a1 * b6; c17 += a1 * b7
                            a2 = Ap[ii+2, kk]
                            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                            c24 += a2 * b4; c25 += a2 * b5; c26 += a2 * b6; c27 += a2 * b7
                            a3 = Ap[ii+3, kk]
                            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                            c34 += a3 * b4; c35 += a3 * b5; c36 += a3 * b6; c37 += a3 * b7
                        C[i, j] = c00;     C[i, j+1] = c01;   C[i, j+2] = c02;   C[i, j+3] = c03
                        C[i, j+4] = c04;   C[i, j+5] = c05;   C[i, j+6] = c06;   C[i, j+7] = c07
                        C[i+1, j] = c10;   C[i+1, j+1] = c11; C[i+1, j+2] = c12; C[i+1, j+3] = c13
                        C[i+1, j+4] = c14; C[i+1, j+5] = c15; C[i+1, j+6] = c16; C[i+1, j+7] = c17
                        C[i+2, j] = c20;   C[i+2, j+1] = c21; C[i+2, j+2] = c22; C[i+2, j+3] = c23
                        C[i+2, j+4] = c24; C[i+2, j+5] = c25; C[i+2, j+6] = c26; C[i+2, j+7] = c27
                        C[i+3, j] = c30;   C[i+3, j+1] = c31; C[i+3, j+2] = c32; C[i+3, j+3] = c33
                        C[i+3, j+4] = c34; C[i+3, j+5] = c35; C[i+3, j+6] = c36; C[i+3, j+7] = c37
                        jj += 8
                    while jj < bn:
                        for r in range(4):
                            s = C[i0 + ii + r, j0 + jj]
                            for kk in range(bk):
                                s += Ap[ii + r, kk] * Bp[kk, jj]
                            C[i0 + ii + r, j0 + jj] = s
                        jj += 1
                    ii += 4
                while ii < bm:
                    for jj in range(bn):
                        s = C[i0 + ii, j0 + jj]
                        for kk in range(bk):
                            s += Ap[ii, kk] * Bp[kk, jj]
                        C[i0 + ii, j0 + jj] = s
                    ii += 1
    return C


@njit(cache=False, fastmath={"contract"}, parallel=True)
def gemm_hong_kung_4x4_par(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, BM: int = 64, BN: int = 64, BK: int = 64
) -> np.ndarray:
    m, k_dim = A.shape
    n = B.shape[1]
    n_bi = (m + BM - 1) // BM
    for bi in prange(n_bi):
        i0 = bi * BM
        i1 = min(m, i0 + BM)
        for ii in range(i0, i1):
            for jj in range(n):
                C[ii, jj] = 0.0
        Bp = np.empty((BK, BN), dtype=np.float64)
        for j0 in range(0, n, BN):
            j1 = min(n, j0 + BN)
            bn = j1 - j0
            for k0 in range(0, k_dim, BK):
                k1 = min(k_dim, k0 + BK)
                bk = k1 - k0
                for kk in range(bk):
                    for jj in range(bn):
                        Bp[kk, jj] = B[k0 + kk, j0 + jj]
                i = i0
                while i + 4 <= i1:
                    j = 0
                    while j + 4 <= bn:
                        c00 = C[i, j0+j];   c01 = C[i, j0+j+1];   c02 = C[i, j0+j+2];   c03 = C[i, j0+j+3]
                        c10 = C[i+1, j0+j]; c11 = C[i+1, j0+j+1]; c12 = C[i+1, j0+j+2]; c13 = C[i+1, j0+j+3]
                        c20 = C[i+2, j0+j]; c21 = C[i+2, j0+j+1]; c22 = C[i+2, j0+j+2]; c23 = C[i+2, j0+j+3]
                        c30 = C[i+3, j0+j]; c31 = C[i+3, j0+j+1]; c32 = C[i+3, j0+j+2]; c33 = C[i+3, j0+j+3]
                        for kk in range(bk):
                            b0 = Bp[kk, j]; b1 = Bp[kk, j+1]; b2 = Bp[kk, j+2]; b3 = Bp[kk, j+3]
                            a0 = A[i, k0+kk]
                            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                            a1 = A[i+1, k0+kk]
                            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                            a2 = A[i+2, k0+kk]
                            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                            a3 = A[i+3, k0+kk]
                            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                        C[i, j0+j] = c00;   C[i, j0+j+1] = c01;   C[i, j0+j+2] = c02;   C[i, j0+j+3] = c03
                        C[i+1, j0+j] = c10; C[i+1, j0+j+1] = c11; C[i+1, j0+j+2] = c12; C[i+1, j0+j+3] = c13
                        C[i+2, j0+j] = c20; C[i+2, j0+j+1] = c21; C[i+2, j0+j+2] = c22; C[i+2, j0+j+3] = c23
                        C[i+3, j0+j] = c30; C[i+3, j0+j+1] = c31; C[i+3, j0+j+2] = c32; C[i+3, j0+j+3] = c33
                        j += 4
                    while j < bn:
                        for r in range(4):
                            s = C[i + r, j0 + j]
                            for kk in range(bk):
                                s += A[i + r, k0 + kk] * Bp[kk, j]
                            C[i + r, j0 + j] = s
                        j += 1
                    i += 4
                while i < i1:
                    for j in range(bn):
                        s = C[i, j0 + j]
                        for kk in range(bk):
                            s += A[i, k0 + kk] * Bp[kk, j]
                        C[i, j0 + j] = s
                    i += 1
    return C


# ---------------------------------------------------------------------------
# W4b: 2D 5-Point Stencil Kernels
# ---------------------------------------------------------------------------
@njit(cache=False)
def _stencil_col_major(a: np.ndarray, out: np.ndarray) -> np.ndarray:
    rows, cols = a.shape
    for j in range(1, cols - 1):
        for i in range(1, rows - 1):
            out[i, j] = 0.25 * ((a[i - 1, j] + a[i + 1, j]) + (a[i, j - 1] + a[i, j + 1]))
    return out


@njit(cache=False)
def _stencil_row_major(a: np.ndarray, out: np.ndarray) -> np.ndarray:
    rows, cols = a.shape
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * ((a[i - 1, j] + a[i + 1, j]) + (a[i, j - 1] + a[i, j + 1]))
    return out


@njit(cache=False)
def _stencil_tiled(a: np.ndarray, out: np.ndarray, tile: int = 64) -> np.ndarray:
    rows, cols = a.shape
    for i0 in range(1, rows - 1, tile):
        i1 = min(rows - 1, i0 + tile)
        for j0 in range(1, cols - 1, tile):
            j1 = min(cols - 1, j0 + tile)
            for i in range(i0, i1):
                for j in range(j0, j1):
                    out[i, j] = 0.25 * ((a[i - 1, j] + a[i + 1, j]) + (a[i, j - 1] + a[i, j + 1]))
    return out


# ---------------------------------------------------------------------------
# W5: Fused Deinterleave + Mod-2^w Delta + Byte-Plane Telemetry Kernels
# ---------------------------------------------------------------------------
@njit(cache=False)
def _encode_bp_i16(arr: np.ndarray, out: np.ndarray) -> np.ndarray:
    n_frames, n_ch = arr.shape
    total = n_frames * n_ch
    for c in range(n_ch):
        base = c * n_frames
        prev = np.uint16(0)
        for t in range(n_frames):
            cur = np.uint16(arr[t, c])
            d = np.uint16(cur - prev) if t > 0 else cur
            prev = cur
            idx = base + t
            out[idx] = np.uint8(d & np.uint16(0xFF))
            out[total + idx] = np.uint8(d >> np.uint16(8))
    return out


@njit(cache=False)
def _decode_bp_i16(bp: np.ndarray, n_frames: int, n_ch: int, out: np.ndarray) -> np.ndarray:
    total = n_frames * n_ch
    for c in range(n_ch):
        base = c * n_frames
        acc = np.uint16(0)
        for t in range(n_frames):
            idx = base + t
            d = np.uint16(bp[idx]) | (np.uint16(bp[total + idx]) << np.uint16(8))
            acc = np.uint16(acc + d) if t > 0 else d
            out[t, c] = np.int16(acc)
    return out


@njit(cache=False)
def _encode_bp_u32(arr: np.ndarray, out: np.ndarray) -> np.ndarray:
    n_frames, n_ch = arr.shape
    total = n_frames * n_ch
    t2 = total * 2
    t3 = total * 3
    for c in range(n_ch):
        base = c * n_frames
        prev = np.uint32(0)
        for t in range(n_frames):
            cur = arr[t, c]
            d = np.uint32(cur - prev) if t > 0 else cur
            prev = cur
            idx = base + t
            out[idx] = np.uint8(d & np.uint32(0xFF))
            out[total + idx] = np.uint8((d >> np.uint32(8)) & np.uint32(0xFF))
            out[t2 + idx] = np.uint8((d >> np.uint32(16)) & np.uint32(0xFF))
            out[t3 + idx] = np.uint8(d >> np.uint32(24))
    return out


@njit(cache=False)
def _decode_bp_u32(bp: np.ndarray, n_frames: int, n_ch: int, out: np.ndarray) -> np.ndarray:
    total = n_frames * n_ch
    t2 = total * 2
    t3 = total * 3
    for c in range(n_ch):
        base = c * n_frames
        acc = np.uint32(0)
        for t in range(n_frames):
            idx = base + t
            d = (
                np.uint32(bp[idx])
                | (np.uint32(bp[total + idx]) << np.uint32(8))
                | (np.uint32(bp[t2 + idx]) << np.uint32(16))
                | (np.uint32(bp[t3 + idx]) << np.uint32(24))
            )
            acc = np.uint32(acc + d) if t > 0 else d
            out[t, c] = acc
    return out


# ---------------------------------------------------------------------------
# W6: Single-Read Fused-Histogram LSD Radix-8 (1T & parallel)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _lsd_radix8_fused_hist_1t(src: np.ndarray, buf: np.ndarray, dst: np.ndarray) -> np.ndarray:
    n = src.shape[0]
    if n == 0:
        return dst
    c0 = np.zeros(256, dtype=np.int32)
    c1 = np.zeros(256, dtype=np.int32)
    c2 = np.zeros(256, dtype=np.int32)
    c3 = np.zeros(256, dtype=np.int32)
    for i in range(n):
        v = src[i]
        c0[v & np.uint32(0xFF)] += 1
        c1[(v >> np.uint32(8)) & np.uint32(0xFF)] += 1
        c2[(v >> np.uint32(16)) & np.uint32(0xFF)] += 1
        c3[v >> np.uint32(24)] += 1

    skip0 = False
    skip1 = False
    skip2 = False
    skip3 = False
    t0 = np.int32(0)
    t1 = np.int32(0)
    t2 = np.int32(0)
    t3 = np.int32(0)
    for k in range(256):
        x0 = c0[k]
        if x0 == n:
            skip0 = True
        c0[k] = t0
        t0 += x0
        x1 = c1[k]
        if x1 == n:
            skip1 = True
        c1[k] = t1
        t1 += x1
        x2 = c2[k]
        if x2 == n:
            skip2 = True
        c2[k] = t2
        t2 += x2
        x3 = c3[k]
        if x3 == n:
            skip3 = True
        c3[k] = t3
        t3 += x3

    state = 0  # 0=src, 1=buf, 2=dst (src is NEVER mutated)
    if not skip0:
        for i in range(n):
            v = src[i]
            k = v & np.uint32(0xFF)
            idx = c0[k]
            buf[idx] = v
            c0[k] = idx + 1
        state = 1
    if not skip1:
        if state == 0:
            for i in range(n):
                v = src[i]; k = (v >> np.uint32(8)) & np.uint32(0xFF)
                idx = c1[k]; buf[idx] = v; c1[k] = idx + 1
            state = 1
        elif state == 1:
            for i in range(n):
                v = buf[i]; k = (v >> np.uint32(8)) & np.uint32(0xFF)
                idx = c1[k]; dst[idx] = v; c1[k] = idx + 1
            state = 2
        else:
            for i in range(n):
                v = dst[i]; k = (v >> np.uint32(8)) & np.uint32(0xFF)
                idx = c1[k]; buf[idx] = v; c1[k] = idx + 1
            state = 1
    if not skip2:
        if state == 0:
            for i in range(n):
                v = src[i]; k = (v >> np.uint32(16)) & np.uint32(0xFF)
                idx = c2[k]; buf[idx] = v; c2[k] = idx + 1
            state = 1
        elif state == 1:
            for i in range(n):
                v = buf[i]; k = (v >> np.uint32(16)) & np.uint32(0xFF)
                idx = c2[k]; dst[idx] = v; c2[k] = idx + 1
            state = 2
        else:
            for i in range(n):
                v = dst[i]; k = (v >> np.uint32(16)) & np.uint32(0xFF)
                idx = c2[k]; buf[idx] = v; c2[k] = idx + 1
            state = 1
    if not skip3:
        if state == 0:
            for i in range(n):
                v = src[i]; k = v >> np.uint32(24)
                idx = c3[k]; buf[idx] = v; c3[k] = idx + 1
            state = 1
        elif state == 1:
            for i in range(n):
                v = buf[i]; k = v >> np.uint32(24)
                idx = c3[k]; dst[idx] = v; c3[k] = idx + 1
            state = 2
        else:
            for i in range(n):
                v = dst[i]; k = v >> np.uint32(24)
                idx = c3[k]; buf[idx] = v; c3[k] = idx + 1
            state = 1
    if state == 0:
        for i in range(n):
            dst[i] = src[i]
        return dst
    if state == 1:
        return buf
    return dst


@njit(cache=False, parallel=True)
def _lsd_radix8_par(src: np.ndarray, buf: np.ndarray, dst: np.ndarray, nt: int = 6) -> np.ndarray:
    n = src.shape[0]
    if n == 0:
        return dst
    chunk = (n + nt - 1) // nt
    hists = np.empty((nt, 256), dtype=np.int32)
    starts = np.empty((nt, 256), dtype=np.int32)
    a = src
    b = buf
    for p in range(4):
        shift = np.uint32(p * 8)
        for t in prange(nt):
            s0 = t * chunk
            s1 = min(n, s0 + chunk)
            for k in range(256):
                hists[t, k] = 0
            for i in range(s0, s1):
                hists[t, (a[i] >> shift) & np.uint32(0xFF)] += 1
        tot = np.int32(0)
        for k in range(256):
            for t in range(nt):
                starts[t, k] = tot
                tot += hists[t, k]
        for t in prange(nt):
            s0 = t * chunk
            s1 = min(n, s0 + chunk)
            for i in range(s0, s1):
                v = a[i]
                k = (v >> shift) & np.uint32(0xFF)
                idx = starts[t, k]
                b[idx] = v
                starts[t, k] = idx + 1
        if p == 0:
            a, b = buf, dst
        elif p == 1:
            a, b = dst, buf
        elif p == 2:
            a, b = buf, dst
        else:
            a, b = dst, buf
    return a


# ---------------------------------------------------------------------------
# W7b: Elias-Fano Succinct Monotone Sequence (true uint64 with base offset)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _ef_build_u64(
    arr: np.ndarray, low_bits: int, sel1_step: int, sel0_step: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.uint64, np.uint64]:
    n = arr.shape[0]
    base = arr[0]
    span = arr[n - 1] - base
    low_mask = np.uint64((1 << low_bits) - 1) if low_bits > 0 else np.uint64(0)

    total_low_bits = np.int64(n) * np.int64(low_bits)
    n_low_words = int((total_low_bits + 63) // 64) + 1
    low_words = np.zeros(n_low_words, dtype=np.uint64)
    if low_bits > 0:
        for i in range(n):
            v = (arr[i] - base) & low_mask
            bit_pos = np.int64(i) * np.int64(low_bits)
            w_idx = bit_pos >> np.int64(6)
            off = bit_pos & np.int64(63)
            low_words[w_idx] |= v << np.uint64(off)
            if off + np.int64(low_bits) > np.int64(64):
                low_words[w_idx + 1] |= v >> np.uint64(np.int64(64) - off)

    high_max = int(span >> np.uint64(low_bits))
    hb_len = n + high_max + 2
    n_hb_words = (hb_len + 63) // 64
    high_words = np.zeros(n_hb_words, dtype=np.uint64)

    n_sel1 = (n + sel1_step - 1) // sel1_step + 1
    sel1 = np.zeros(n_sel1, dtype=np.uint32)
    n_sel0 = (high_max + 2 + sel0_step - 1) // sel0_step + 1
    sel0 = np.zeros(n_sel0, dtype=np.uint32)

    for i in range(n):
        h = int((arr[i] - base) >> np.uint64(low_bits))
        pos1 = h + i
        high_words[pos1 >> 6] |= np.uint64(1) << np.uint64(pos1 & 63)
        if i % sel1_step == 0:
            sel1[i // sel1_step] = np.uint32(pos1)

    # Word-accelerated sel0 directory construction (skips full-1 words via SWAR popcount).
    zeros_seen = 0
    next_target = 0
    for w_idx in range(n_hb_words):
        w_start = w_idx << 6
        if w_start >= hb_len:
            break
        inv = ~high_words[w_idx]
        if w_start + 64 > hb_len:
            rem_bits = hb_len - w_start
            mask = (np.uint64(1) << np.uint64(rem_bits)) - np.uint64(1)
            inv &= mask
        cnt = int(popcount64_swar(inv))
        while next_target < zeros_seen + cnt:
            k_in_word = np.uint32(next_target - zeros_seen)
            bit_idx = int(select_in_word64(inv, k_in_word))
            sel0[next_target // sel0_step] = np.uint32(w_start + bit_idx)
            next_target += sel0_step
        zeros_seen += cnt

    sel1[n_sel1 - 1] = np.uint32(hb_len)
    sel0[n_sel0 - 1] = np.uint32(hb_len)
    return low_words, high_words, sel1, sel0, hb_len, base, span


@njit(cache=False, inline="always")
def _ef_get_low(low_words: np.ndarray, idx: np.int64, low_bits: int, low_mask: np.uint64) -> np.uint64:
    if low_bits == 0:
        return np.uint64(0)
    bit_pos = idx * np.int64(low_bits)
    w_idx = bit_pos >> np.int64(6)
    off = bit_pos & np.int64(63)
    val = low_words[w_idx] >> np.uint64(off)
    if off + np.int64(low_bits) > np.int64(64):
        val |= low_words[w_idx + 1] << np.uint64(np.int64(64) - off)
    return val & low_mask


@njit(cache=False, inline="always")
def _ef_select1(
    high_words: np.ndarray, sel1: np.ndarray, idx: np.int64, sel1_step: np.int64
) -> np.int64:
    grp = idx // sel1_step
    pos = np.int64(sel1[grp])
    rem = idx - grp * sel1_step
    if rem == np.int64(0):
        return pos
    w = pos >> np.int64(6)
    off = pos & np.int64(63)
    if off < np.int64(63):
        cur = high_words[w] & (np.uint64(0xFFFFFFFFFFFFFFFF) << np.uint64(off + np.int64(1)))
    else:
        w += np.int64(1)
        cur = high_words[w]
    rem_u = np.uint32(rem - np.int64(1))
    while True:
        cnt = np.uint32(popcount64_swar(cur))
        if rem_u < cnt:
            return (w << np.int64(6)) + np.int64(select_in_word64(cur, rem_u))
        rem_u -= cnt
        w += np.int64(1)
        cur = high_words[w]


@njit(cache=False, inline="always")
def _ef_select0(
    high_words: np.ndarray, sel0: np.ndarray, h: np.int64, sel0_step: np.int64
) -> np.int64:
    grp = h // sel0_step
    pos = np.int64(sel0[grp])
    rem = h - grp * sel0_step
    if rem == np.int64(0):
        return pos
    w = pos >> np.int64(6)
    off = pos & np.int64(63)
    if off < np.int64(63):
        cur = (~high_words[w]) & (np.uint64(0xFFFFFFFFFFFFFFFF) << np.uint64(off + np.int64(1)))
    else:
        w += np.int64(1)
        cur = ~high_words[w]
    rem_u = np.uint32(rem - np.int64(1))
    while True:
        cnt = np.uint32(popcount64_swar(cur))
        if rem_u < cnt:
            return (w << np.int64(6)) + np.int64(select_in_word64(cur, rem_u))
        rem_u -= cnt
        w += np.int64(1)
        cur = ~high_words[w]


@njit(cache=False)
def _ef_batch_access_u64(
    low_words: np.ndarray,
    high_words: np.ndarray,
    sel1: np.ndarray,
    indices: np.ndarray,
    base: np.uint64,
    low_bits: int,
    sel1_step: int,
    out: np.ndarray,
) -> np.ndarray:
    low_mask = np.uint64((1 << low_bits) - 1) if low_bits > 0 else np.uint64(0)
    step64 = np.int64(sel1_step)
    nq = indices.shape[0]
    for i in range(nq):
        idx = np.int64(indices[i])
        pos1 = _ef_select1(high_words, sel1, idx, step64)
        high_val = np.uint64(pos1 - idx)
        low_val = _ef_get_low(low_words, idx, low_bits, low_mask)
        out[i] = base + ((high_val << np.uint64(low_bits)) | low_val)
    return out


@njit(cache=False)
def _ef_batch_next_geq_u64(
    low_words: np.ndarray,
    high_words: np.ndarray,
    sel0: np.ndarray,
    queries: np.ndarray,
    n: int,
    base: np.uint64,
    span: np.uint64,
    low_bits: int,
    sel0_step: int,
    out_idx: np.ndarray,
) -> np.ndarray:
    low_mask = np.uint64((1 << low_bits) - 1) if low_bits > 0 else np.uint64(0)
    high_max = np.int64(span >> np.uint64(low_bits))
    step64 = np.int64(sel0_step)
    n64 = np.int64(n)
    u_max = base + span
    nq = queries.shape[0]
    for qi in range(nq):
        q = queries[qi]
        if q <= base:
            out_idx[qi] = np.int64(0)
            continue
        if q > u_max:
            out_idx[qi] = n64
            continue
        dq = q - base
        qh = np.int64(dq >> np.uint64(low_bits))
        ql = dq & low_mask
        if qh > high_max:
            out_idx[qi] = n64
            continue
        if qh == np.int64(0):
            idx = np.int64(0)
            pos = np.int64(0)
        else:
            pos0 = _ef_select0(high_words, sel0, qh - np.int64(1), step64)
            idx = pos0 - (qh - np.int64(1))
            pos = pos0 + np.int64(1)
        found = n64
        while idx < n64:
            is_one = (high_words[pos >> np.int64(6)] >> np.uint64(pos & np.int64(63))) & np.uint64(1)
            if is_one == np.uint64(0):
                found = idx
                break
            lv = _ef_get_low(low_words, idx, low_bits, low_mask)
            if lv >= ql:
                found = idx
                break
            idx += np.int64(1)
            pos += np.int64(1)
        out_idx[qi] = found
    return out_idx


# ===========================================================================
# High-level Reusable Classes
# ===========================================================================


@dataclass(frozen=True)
class EntropyProbeResult:
    """Output of multi-stride byte-entropy probing."""

    h_raw_bpb: float
    h_delta_by_stride: Dict[int, float]
    best_stride: int
    h_delta_best_bpb: float
    is_compressible: bool
    recommended_mode: str


class EntropyGate:
    """Multi-stride entropy probe and zero-bloat compression gate.

    Probes byte-level Shannon entropy of raw data and modular byte differences
    across ``strides`` (default ``(1, 2, 4, 8, 16)`` covering ``{1, 2, 4, 8}``
    plus 4-channel interleaved ``float32`` frames of 16 bytes).  Incompressible
    streams where ``h_raw`` and every ``h_delta(s)`` meet ``h_high_bpb`` are
    bypassed verbatim (``RAW_BYPASS``, zero bloat).
    """

    def __init__(
        self,
        zstd_level: int = 3,
        sample_bytes: int = 32_768,
        h_high_bpb: float = 7.75,
        strides: Sequence[int] = DEFAULT_ENTROPY_STRIDES,
    ) -> None:
        self.zstd_level = zstd_level
        self.sample_bytes = sample_bytes
        self.h_high_bpb = h_high_bpb
        self.strides: Tuple[int, ...] = tuple(int(s) for s in strides if s >= 1)
        if not self.strides:
            raise ValueError("strides must contain at least one positive integer")
        self.cctx = zstd.ZstdCompressor(level=zstd_level)
        self.dctx = zstd.ZstdDecompressor()

    def _sample(self, data: Union[bytes, bytearray, memoryview]) -> np.ndarray:
        n = len(data)
        if n == 0:
            return np.empty(0, dtype=np.uint8)
        arr = np.frombuffer(data, dtype=np.uint8)
        if n <= self.sample_bytes:
            return arr
        chunk = 256
        n_chunks = max(1, min(self.sample_bytes // chunk, n // chunk))
        step = max(1, (n - chunk) // max(1, n_chunks))
        return np.concatenate([arr[i * step : i * step + chunk] for i in range(n_chunks)])

    def probe(self, data: Union[bytes, bytearray, memoryview]) -> EntropyProbeResult:
        """Compute raw and multi-stride byte-delta Shannon entropy."""
        sample = self._sample(data)
        if sample.size == 0:
            return EntropyProbeResult(
                h_raw_bpb=0.0,
                h_delta_by_stride={s: 0.0 for s in self.strides},
                best_stride=self.strides[0],
                h_delta_best_bpb=0.0,
                is_compressible=False,
                recommended_mode="RAW_BYPASS",
            )
        h_raw = _shannon_entropy_u8(sample)
        h_by_stride: Dict[int, float] = {}
        for s in self.strides:
            if sample.size > s:
                # Exact mod-256 byte difference at periodic stride s (uint8 wraparound).
                diff = (sample[s:] - sample[:-s])
                h_by_stride[s] = _shannon_entropy_u8(diff)
            else:
                h_by_stride[s] = h_raw
        best_stride = min(h_by_stride, key=lambda k: (h_by_stride[k], k))
        h_delta_best = h_by_stride[best_stride]
        is_comp = not (h_raw >= self.h_high_bpb and h_delta_best >= self.h_high_bpb)
        if not is_comp:
            mode = "RAW_BYPASS"
        elif h_delta_best + 0.15 < h_raw:
            mode = "DEINTERLEAVE_DELTA_BP_ZSTD3"
        else:
            mode = "ZSTD_L3"
        return EntropyProbeResult(
            h_raw_bpb=h_raw,
            h_delta_by_stride=h_by_stride,
            best_stride=best_stride,
            h_delta_best_bpb=h_delta_best,
            is_compressible=is_comp,
            recommended_mode=mode,
        )

    def compress_gated(self, raw: bytes) -> Tuple[str, bytes, EntropyProbeResult]:
        """Compress ``raw`` only when entropy probe finds redundancy; else zero-bloat bypass."""
        res = self.probe(raw)
        if not res.is_compressible:
            return "RAW_BYPASS", raw, res
        comp = self.cctx.compress(raw)
        if len(comp) >= len(raw):
            return "RAW_FALLBACK_NO_GAIN", raw, res
        return "ZSTD_L3", comp, res


@dataclass
class ThrashGuardFSM:
    """Hysteresis FSM preventing compressor thrashing on incompressible bursts.

    States: ``NORMAL`` -> ``SUSPECT`` -> ``BYPASS_RAW`` (with periodic canary
    re-probes every ``cooldown_blocks`` blocks to recover to ``NORMAL``).
    """

    h_high_bpb: float = 7.75
    h_low_bpb: float = 7.20
    h_delta_low_bpb: float = 6.50
    suspect_after: int = 2
    trip_consecutive: int = 3
    cooldown_blocks: int = 4

    state: str = "NORMAL"
    high_streak: int = 0
    cooldown_left: int = 0
    probes_executed: int = 0
    probes_skipped: int = 0
    tripped_count: int = 0
    recovered_count: int = 0
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self.state = "NORMAL"
        self.high_streak = 0
        self.cooldown_left = 0
        self.probes_executed = 0
        self.probes_skipped = 0
        self.tripped_count = 0
        self.recovered_count = 0
        self.trace.clear()

    def decide(
        self,
        data: Union[bytes, bytearray, memoryview],
        gate: EntropyGate,
        record_trace: bool = False,
    ) -> Tuple[str, Optional[EntropyProbeResult]]:
        """Return ``('COMPRESS'|'BYPASS_RAW', probe_result_or_None)`` for next block."""
        if self.state == "BYPASS_RAW" and self.cooldown_left > 0:
            self.cooldown_left -= 1
            self.probes_skipped += 1
            if record_trace:
                self.trace.append({"state": self.state, "action": "BYPASS_SKIP", "h_raw": None, "h_delta_best": None})
            return "BYPASS_RAW", None

        res = gate.probe(data)
        self.probes_executed += 1
        incomp = (res.h_raw_bpb >= self.h_high_bpb) and (res.h_delta_best_bpb >= self.h_high_bpb)
        clearly_comp = (res.h_raw_bpb < self.h_low_bpb) or (res.h_delta_best_bpb < self.h_delta_low_bpb)

        if self.state == "BYPASS_RAW":
            if clearly_comp or not incomp:
                self.state = "NORMAL"
                self.high_streak = 0
                self.cooldown_left = 0
                self.recovered_count += 1
                action = "COMPRESS_RECOVER"
            else:
                self.cooldown_left = self.cooldown_blocks
                action = "BYPASS_RENEW"
        else:
            if incomp:
                self.high_streak += 1
                if self.high_streak >= self.trip_consecutive:
                    self.state = "BYPASS_RAW"
                    self.cooldown_left = self.cooldown_blocks
                    self.tripped_count += 1
                    action = "BYPASS_TRIP"
                elif self.high_streak >= self.suspect_after:
                    self.state = "SUSPECT"
                    action = "BYPASS_SUSPECT"
                else:
                    action = "BYPASS_RAW"
            else:
                self.high_streak = 0
                self.state = "NORMAL"
                action = "COMPRESS"

        if record_trace:
            self.trace.append(
                {
                    "state": self.state,
                    "action": action,
                    "h_raw": round(res.h_raw_bpb, 4),
                    "h_delta_best": round(res.h_delta_best_bpb, 4),
                    "best_stride": res.best_stride,
                }
            )
        return ("COMPRESS" if action.startswith("COMPRESS") else "BYPASS_RAW"), res


class SparseCSRDispatcher:
    """Automatic sparse/dense SpMV dispatcher with diagonal-safe density probing."""

    def __init__(self, density_threshold: float = 0.10, sample_points: int = 4096) -> None:
        self.density_threshold = density_threshold
        self.sample_points = sample_points

    def estimate_density(self, mat: np.ndarray) -> float:
        """Estimate non-zero fraction using a coprime-stride sample (avoids diagonal aliasing)."""
        flat = mat.ravel()
        n = flat.size
        if n == 0:
            return 0.0
        if n <= self.sample_points:
            return float(np.count_nonzero(flat) / n)
        step = max(1, n // self.sample_points)
        # Ensure stride is coprime to n (and odd/shifted vs row width) to avoid periodic diagonals.
        cols = mat.shape[1] if mat.ndim == 2 else 1
        while math.gcd(step, n) != 1 or (cols > 1 and step % cols == 0) or (cols > 1 and step % (cols + 1) == 0):
            step += 1
        idx = (np.arange(self.sample_points, dtype=np.int64) * step) % n
        return float(np.count_nonzero(flat[idx]) / self.sample_points)

    def spmv(
        self, mat: Union[np.ndarray, sp.spmatrix], x: np.ndarray
    ) -> Tuple[str, np.ndarray]:
        """Dispatch ``mat @ x`` to zero-copy CSR, converted CSR, or dense BLAS."""
        if sp.issparse(mat):
            csr = mat if sp.isspmatrix_csr(mat) else mat.tocsr()
            return "CSR_ZERO_COPY", csr @ x
        est_density = self.estimate_density(mat)
        if est_density < self.density_threshold:
            return "CSR_CONVERTED", sp.csr_matrix(mat) @ x
        return "DENSE_BLAS", mat @ x

    @staticmethod
    def spmv_numba_f64(csr: sp.csr_matrix, x: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Execute compiled 1T CSR SpMV (float64)."""
        y = out if out is not None else np.empty(csr.shape[0], dtype=np.float64)
        return _csr_spmv_f64_1t(csr.indptr, csr.indices, csr.data, x, y)

    @staticmethod
    def spmv_numba_i64(csr: sp.csr_matrix, x: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Execute compiled exact 1T CSR SpMV (int64)."""
        y = out if out is not None else np.empty(csr.shape[0], dtype=np.int64)
        return _csr_spmv_i64_1t(csr.indptr, csr.indices, csr.data, x, y)


class BitmapRankSelect:
    """Succinct bitpacked bitmap with 512-bit prefix-popcount rank directory and select1."""

    def __init__(self, words: np.ndarray, rank_dir: np.ndarray, universe: int, n_keys: int) -> None:
        self.words = words
        self.rank_dir = rank_dir
        self.universe = int(universe)
        self.n_keys = int(n_keys)

    @staticmethod
    def bitmap_bytes(universe: int) -> int:
        """Exact byte footprint of bitmap + 512-bit rank directory."""
        n_words = max(1, (universe + 63) >> 6)
        n_blocks = (n_words + 7) >> 3
        return n_words * 8 + (n_blocks + 1) * 4

    @classmethod
    def recommend_mode(cls, n_keys: int, universe: int) -> str:
        """Choose succinct bitmap iff it beats smallest exact sorted array type."""
        elem_bytes = 4 if universe <= (1 << 32) else 8
        if cls.bitmap_bytes(universe) <= n_keys * elem_bytes:
            return "SUCCINCT_BITMAP_RANK_SELECT"
        return "REFUSED_SPARSE_USE_SORTED_U32" if elem_bytes == 4 else "REFUSED_SPARSE_USE_SORTED_U64"

    @classmethod
    def from_keys(cls, keys: np.ndarray, universe: int) -> "BitmapRankSelect":
        """Build immutable succinct bitmap from integer keys in ``[0, universe)``."""
        if universe <= 0:
            raise ValueError("universe must be positive")
        arr = np.asarray(keys)
        if arr.ndim != 1:
            raise ValueError("keys must be 1-D")
        if arr.size > 0:
            if int(arr.min()) < 0 or int(arr.max()) >= universe:
                raise ValueError("keys out of [0, universe) bounds")
        words, rank_dir = _bitmap_build_from_keys(arr.astype(np.uint64, copy=False), int(universe))
        return cls(words=words, rank_dir=rank_dir, universe=universe, n_keys=int(rank_dir[-1]))

    @property
    def nbytes(self) -> int:
        return int(self.words.nbytes + self.rank_dir.nbytes)

    @property
    def bits_per_key(self) -> float:
        return (8.0 * self.nbytes / self.n_keys) if self.n_keys > 0 else float("inf")

    def batch_contains(self, queries: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        buf = out if out is not None else np.empty(queries.shape[0], dtype=np.uint8)
        return _bitmap_batch_contains(self.words, queries, buf)

    def batch_contains_and_rank(
        self,
        queries: np.ndarray,
        out_hit: Optional[np.ndarray] = None,
        out_rank: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        hit = out_hit if out_hit is not None else np.empty(queries.shape[0], dtype=np.uint8)
        rnk = out_rank if out_rank is not None else np.empty(queries.shape[0], dtype=np.uint32)
        _bitmap_batch_contains_and_rank(self.words, self.rank_dir, queries, hit, rnk)
        return hit, rnk

    def batch_select(
        self, ranks_zero_based: np.ndarray, out_pos: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if ranks_zero_based.size > 0:
            if int(ranks_zero_based.max()) >= self.n_keys:
                raise IndexError("select rank out of range")
        pos = out_pos if out_pos is not None else np.empty(ranks_zero_based.shape[0], dtype=np.uint64)
        return _bitmap_batch_select(self.words, self.rank_dir, ranks_zero_based, pos)


class EliasFano:
    """Succinct monotone uint64 sequence with frame-of-reference base offset.

    Stores ``base = arr[0]`` explicitly (+8 bytes counted in ``nbytes``) so
    64-bit Unix nanosecond timestamps and 40-bit+ counters compress tightly
    without losing exactness.
    """

    def __init__(
        self,
        low_words: np.ndarray,
        high_words: np.ndarray,
        sel1: np.ndarray,
        sel0: np.ndarray,
        low_bits: int,
        hb_len: int,
        n: int,
        base: np.uint64,
        span: np.uint64,
        sel1_step: int,
        sel0_step: int,
    ) -> None:
        self.low_words = low_words
        self.high_words = high_words
        self.sel1 = sel1
        self.sel0 = sel0
        self.low_bits = int(low_bits)
        self.hb_len = int(hb_len)
        self.n = int(n)
        self.base = np.uint64(base)
        self.span = np.uint64(span)
        self.u_max = np.uint64(int(base) + int(span))
        self.sel1_step = int(sel1_step)
        self.sel0_step = int(sel0_step)

    @classmethod
    def dispatch(
        cls, arr: np.ndarray, sel1_step: int = 64, sel0_step: int = 64
    ) -> Tuple[str, Optional["EliasFano"]]:
        """Validate monotonicity and build Elias-Fano index, or refuse non-monotone input."""
        if arr.ndim != 1 or arr.size < 2:
            return "REFUSED_TOO_SMALL", None
        a = np.asarray(arr, dtype=np.uint64)
        if not bool(np.all(a[:-1] <= a[1:])):
            return "REFUSED_NON_MONOTONE", None
        span = int(a[-1]) - int(a[0])
        if span >= (1 << 63):
            return "REFUSED_SPAN_OVERFLOW", None
        n = int(a.size)
        mean_gap = max(1.0, span / float(n))
        low_bits = max(0, int(math.floor(math.log2(mean_gap))))
        low_w, high_w, sel1, sel0, hb_len, base, span_u64 = _ef_build_u64(
            a, low_bits, int(sel1_step), int(sel0_step)
        )
        return "ELIAS_FANO_SUCCINCT", cls(
            low_words=low_w,
            high_words=high_w,
            sel1=sel1,
            sel0=sel0,
            low_bits=low_bits,
            hb_len=hb_len,
            n=n,
            base=base,
            span=span_u64,
            sel1_step=sel1_step,
            sel0_step=sel0_step,
        )

    @property
    def nbytes(self) -> int:
        # Includes explicit 8-byte base offset so footprint accounting is exact.
        return int(self.low_words.nbytes + self.high_words.nbytes + self.sel1.nbytes + self.sel0.nbytes + 8)

    @property
    def access_only_bytes(self) -> int:
        return int(self.low_words.nbytes + self.high_words.nbytes + self.sel1.nbytes + 8)

    @property
    def bits_per_element(self) -> float:
        return 8.0 * self.nbytes / self.n

    def batch_access(self, indices: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        buf = out if out is not None else np.empty(indices.shape[0], dtype=np.uint64)
        return _ef_batch_access_u64(
            self.low_words, self.high_words, self.sel1, indices, self.base, self.low_bits, self.sel1_step, buf
        )

    def batch_next_geq(self, queries: np.ndarray, out_idx: Optional[np.ndarray] = None) -> np.ndarray:
        buf = out_idx if out_idx is not None else np.empty(queries.shape[0], dtype=np.int64)
        return _ef_batch_next_geq_u64(
            self.low_words,
            self.high_words,
            self.sel0,
            queries,
            self.n,
            self.base,
            self.span,
            self.low_bits,
            self.sel0_step,
            buf,
        )


def _build_dif_dit_plan(m_pad: int, mod: int, g: int = NTT_G) -> Dict[str, Any]:
    wf_arr = np.empty(m_pad, dtype=np.uint32)
    wfp_arr = np.empty(m_pad, dtype=np.uint32)
    wi_arr = np.empty(m_pad, dtype=np.uint32)
    wip_arr = np.empty(m_pad, dtype=np.uint32)
    wf_arr[0] = 1
    wfp_arr[0] = (1 << 32) // mod
    wi_arr[0] = 1
    wip_arr[0] = (1 << 32) // mod
    h = m_pad >> 1
    while h >= 1:
        length = h << 1
        wlen_f = pow(g, (mod - 1) // length, mod)
        wlen_i = pow(wlen_f, mod - 2, mod)
        wf = 1
        wi = 1
        for k in range(h):
            wf_arr[h + k] = wf
            wfp_arr[h + k] = (wf << 32) // mod
            wi_arr[h + k] = wi
            wip_arr[h + k] = (wi << 32) // mod
            wf = (wf * wlen_f) % mod
            wi = (wi * wlen_i) % mod
        h >>= 1
    n_inv = pow(m_pad, mod - 2, mod)
    n_inv_p = (n_inv << 32) // mod
    mu = (1 << 60) // mod
    return {
        "mod": np.uint32(mod),
        "wf": wf_arr,
        "wfp": wfp_arr,
        "wi": wi_arr,
        "wip": wip_arr,
        "n_inv": np.uint32(n_inv),
        "n_inv_p": np.uint32(n_inv_p),
        "mu": np.uint64(mu),
    }


class CRTNTTConvolver:
    """Exact uint128 polynomial convolution via 3-prime DIF-DIT Shoup CRT-NTT."""

    def __init__(self) -> None:
        self.inv_p1_p2 = np.uint32(pow(NTT_P1, NTT_P2 - 2, NTT_P2))
        self.inv_p1p2_p3 = np.uint32(pow((NTT_P1 * NTT_P2) % NTT_P3, NTT_P3 - 2, NTT_P3))
        self._plans: Dict[int, Dict[str, Any]] = {}

    def build_plan(self, m_pad: int) -> Dict[str, Any]:
        if m_pad < 1 or (m_pad & (m_pad - 1)) != 0:
            raise ValueError("m_pad must be a power of 2")
        p1 = _build_dif_dit_plan(m_pad, NTT_P1, NTT_G)
        p2 = _build_dif_dit_plan(m_pad, NTT_P2, NTT_G)
        p3 = _build_dif_dit_plan(m_pad, NTT_P3, NTT_G)
        plan = {
            "m_pad": m_pad,
            "p1": p1, "p2": p2, "p3": p3,
            "r1": np.empty(m_pad, dtype=np.uint32),
            "r2": np.empty(m_pad, dtype=np.uint32),
            "r3": np.empty(m_pad, dtype=np.uint32),
            "fb": np.empty(m_pad, dtype=np.uint32),
            "fa_all": np.empty((3, m_pad), dtype=np.uint32),
            "fb_all": np.empty((3, m_pad), dtype=np.uint32),
            "wf_all": np.stack([p1["wf"], p2["wf"], p3["wf"]], axis=0),
            "wfp_all": np.stack([p1["wfp"], p2["wfp"], p3["wfp"]], axis=0),
            "wi_all": np.stack([p1["wi"], p2["wi"], p3["wi"]], axis=0),
            "wip_all": np.stack([p1["wip"], p2["wip"], p3["wip"]], axis=0),
            "mods": np.array([p1["mod"], p2["mod"], p3["mod"]], dtype=np.uint32),
            "n_invs": np.array([p1["n_inv"], p2["n_inv"], p3["n_inv"]], dtype=np.uint32),
            "n_inv_ps": np.array([p1["n_inv_p"], p2["n_inv_p"], p3["n_inv_p"]], dtype=np.uint32),
            "mus": np.array([p1["mu"], p2["mu"], p3["mu"]], dtype=np.uint64),
            "out_hi": np.empty(m_pad, dtype=np.uint64),
            "out_lo": np.empty(m_pad, dtype=np.uint64),
        }
        self._plans[m_pad] = plan
        return plan

    def _get_plan(self, out_len: int) -> Dict[str, Any]:
        m_pad = 1 if out_len <= 1 else (1 << (out_len - 1).bit_length())
        pl = self._plans.get(m_pad)
        if pl is None:
            pl = self.build_plan(m_pad)
        return pl

    def convolve_1t(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single-threaded exact CRT-NTT convolution returning ``(hi, lo)`` views."""
        if a.size == 0 or b.size == 0:
            raise ValueError("input arrays must be non-empty")
        out_len = a.size + b.size - 1
        upper = min(int(a.size), int(b.size)) * int(a.max()) * int(b.max())
        if upper >= NTT_MODULUS_PRODUCT:
            raise OverflowError("convolution coefficient bound exceeds 3-prime CRT modulus M")
        pl = self._get_plan(out_len)
        p1, p2, p3 = pl["p1"], pl["p2"], pl["p3"]
        oh = pl["out_hi"][:out_len]
        ol = pl["out_lo"][:out_len]
        return _crt_ntt_convolve_u128_1t(
            a, b, pl["r1"], pl["r2"], pl["r3"], pl["fb"], oh, ol,
            p1["wf"], p1["wfp"], p1["wi"], p1["wip"], p1["n_inv"], p1["n_inv_p"], p1["mu"],
            p2["wf"], p2["wfp"], p2["wi"], p2["wip"], p2["n_inv"], p2["n_inv_p"], p2["mu"],
            p3["wf"], p3["wfp"], p3["wi"], p3["wip"], p3["n_inv"], p3["n_inv_p"], p3["mu"],
            self.inv_p1_p2, self.inv_p1p2_p3,
        )

    def convolve_3t(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """3-thread parallel exact CRT-NTT convolution (one prime per thread)."""
        if a.size == 0 or b.size == 0:
            raise ValueError("input arrays must be non-empty")
        out_len = a.size + b.size - 1
        upper = min(int(a.size), int(b.size)) * int(a.max()) * int(b.max())
        if upper >= NTT_MODULUS_PRODUCT:
            raise OverflowError("convolution coefficient bound exceeds 3-prime CRT modulus M")
        pl = self._get_plan(out_len)
        oh = pl["out_hi"][:out_len]
        ol = pl["out_lo"][:out_len]
        return _crt_ntt_convolve_u128_3t(
            a, b, pl["fa_all"], pl["fb_all"], oh, ol,
            pl["wf_all"], pl["wfp_all"], pl["wi_all"], pl["wip_all"],
            pl["mods"], pl["n_invs"], pl["n_inv_ps"], pl["mus"],
            self.inv_p1_p2, self.inv_p1p2_p3,
        )

    def dispatch(self, a: np.ndarray, b: np.ndarray) -> Tuple[str, Any]:
        """Route small bounds ``<= 2^51`` to exact FP64 FFT, larger bounds to CRT-NTT."""
        na, nb = int(a.size), int(b.size)
        if na == 0 or nb == 0:
            raise ValueError("input arrays must be non-empty")
        upper = min(na, nb) * int(a.max()) * int(b.max())
        if upper <= (1 << 51):
            out_len = na + nb - 1
            m_pad = 1 if out_len <= 1 else (1 << (out_len - 1).bit_length())
            fa = np.fft.rfft(a.astype(np.float64), m_pad)
            fb = np.fft.rfft(b.astype(np.float64), m_pad)
            res = np.rint(np.fft.irfft(fa * fb, m_pad)[:out_len]).astype(np.int64)
            return "FP64_FFT_EXACT", res
        return "CRT_NTT_3PRIME_SHOUP", self.convolve_1t(a, b)


class LSDRadixSorter:
    """Non-mutating uint32 LSD Radix-8 sorter with allocating and scratch-reusing APIs."""

    def __init__(self, radix_threshold: int = 4096) -> None:
        self.radix_threshold = int(radix_threshold)

    def radix_sort(self, arr: np.ndarray) -> np.ndarray:
        """Sort ``uint32`` 1-D array allocating scratch buffers inside the call.

        Input ``arr`` is never mutated.  Returns a freshly allocated sorted array.
        """
        if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint32 and arr.ndim == 1):
            raise TypeError("radix_sort requires a 1-D numpy uint32 array")
        if arr.size <= 1:
            return arr.copy()
        buf = np.empty_like(arr)
        dst = np.empty_like(arr)
        return _lsd_radix8_fused_hist_1t(arr, buf, dst)

    def radix_sort_into(
        self, arr: np.ndarray, buf: np.ndarray, dst: np.ndarray
    ) -> np.ndarray:
        """Sort ``uint32`` 1-D array reusing caller-owned ``buf`` and ``dst`` scratch."""
        if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint32 and arr.ndim == 1):
            raise TypeError("radix_sort_into requires a 1-D numpy uint32 array")
        if buf.shape != arr.shape or dst.shape != arr.shape or buf.dtype != np.uint32 or dst.dtype != np.uint32:
            raise ValueError("buf and dst must match arr shape and uint32 dtype")
        if arr.size <= 1:
            if arr.size == 1:
                dst[0] = arr[0]
            return dst
        return _lsd_radix8_fused_hist_1t(arr, buf, dst)

    def radix_sort_par(self, arr: np.ndarray, nt: int = 6) -> np.ndarray:
        """Parallel LSD Radix-8 allocating scratch buffers inside the call."""
        if not (isinstance(arr, np.ndarray) and arr.dtype == np.uint32 and arr.ndim == 1):
            raise TypeError("radix_sort_par requires a 1-D numpy uint32 array")
        if arr.size <= 1:
            return arr.copy()
        buf = np.empty_like(arr)
        dst = np.empty_like(arr)
        return _lsd_radix8_par(arr, buf, dst, nt)

    def radix_sort_par_into(
        self, arr: np.ndarray, buf: np.ndarray, dst: np.ndarray, nt: int = 6
    ) -> np.ndarray:
        """Parallel LSD Radix-8 reusing caller-owned scratch buffers."""
        if arr.size <= 1:
            if arr.size == 1:
                dst[0] = arr[0]
            return dst
        return _lsd_radix8_par(arr, buf, dst, nt)

    def dispatch(
        self,
        data: Any,
        buf: Optional[np.ndarray] = None,
        dst: Optional[np.ndarray] = None,
    ) -> Tuple[str, Any]:
        """Dispatch large 1-D ``uint32`` arrays to LSD Radix-8; else NumPy/Timsort."""
        if isinstance(data, np.ndarray) and data.dtype == np.uint32 and data.ndim == 1:
            if data.size >= self.radix_threshold:
                if buf is not None and dst is not None:
                    return "LSD_RADIX_8_FUSED_INTO", self.radix_sort_into(data, buf, dst)
                return "LSD_RADIX_8_FUSED_ALLOC", self.radix_sort(data)
            return "NP_SORT_SMALL", np.sort(data)
        return "TIMSORT_FALLBACK", sorted(data)


class StencilDispatcher:
    """Layout-aware 2D 5-point stencil dispatcher.

    Fixes Audit 51 ``W4b``: C-contiguous 2D arrays route directly to
    ``ROW_MAJOR`` (leveraging the CPU hardware stream prefetcher even above
    L2/L3 cache), while non-C-contiguous (transposed/Fortran-order/strided)
    inputs or explicit ``force_tiled=True`` route to cache-blocked
    ``TILED_64X64``.
    """

    def __init__(self, tile_size: int = 64) -> None:
        self.tile_size = int(tile_size)

    def dispatch(
        self,
        a: np.ndarray,
        out: np.ndarray,
        force_tiled: bool = False,
    ) -> Tuple[str, np.ndarray]:
        if a.ndim != 2 or out.ndim != 2 or a.shape != out.shape:
            raise ValueError("a and out must be 2-D arrays of identical shape")
        if force_tiled or not (a.flags.c_contiguous and out.flags.c_contiguous):
            _stencil_tiled(a, out, self.tile_size)
            return "TILED_64X64", out
        _stencil_row_major(a, out)
        return "ROW_MAJOR", out

    @staticmethod
    def run_col_major(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        return _stencil_col_major(a, out)

    @staticmethod
    def run_row_major(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        return _stencil_row_major(a, out)

    @staticmethod
    def run_tiled(a: np.ndarray, out: np.ndarray, tile: int = 64) -> np.ndarray:
        return _stencil_tiled(a, out, tile)


class StructuredTelemetryCodec:
    """Bit-exact ``deinterleave + mod-2^w delta + byte-plane + Zstd-3`` codec."""

    def __init__(self, zstd_level: int = 3) -> None:
        self.zstd_level = zstd_level
        self.cctx = zstd.ZstdCompressor(level=zstd_level)
        self.dctx = zstd.ZstdDecompressor()

    def encode_i16(self, raw: bytes, n_ch: int) -> bytes:
        arr = np.frombuffer(raw, dtype=np.int16)
        if arr.size % n_ch != 0:
            raise ValueError("raw byte length not divisible by n_ch * 2")
        mat = arr.reshape(-1, n_ch)
        bp = np.empty(len(raw), dtype=np.uint8)
        _encode_bp_i16(mat, bp)
        return self.cctx.compress(bp)

    def decode_i16(self, comp: bytes, n_frames: int, n_ch: int) -> bytes:
        buf = self.dctx.decompress(comp, max_output_size=n_frames * n_ch * 2)
        bp = np.frombuffer(buf, dtype=np.uint8)
        out = np.empty((n_frames, n_ch), dtype=np.int16)
        _decode_bp_i16(bp, n_frames, n_ch, out)
        return out.tobytes()

    def encode_f32(self, raw: bytes, n_ch: int) -> bytes:
        arr = np.frombuffer(raw, dtype=np.uint32)
        if arr.size % n_ch != 0:
            raise ValueError("raw byte length not divisible by n_ch * 4")
        mat = arr.reshape(-1, n_ch)
        bp = np.empty(len(raw), dtype=np.uint8)
        _encode_bp_u32(mat, bp)
        return self.cctx.compress(bp)

    def decode_f32(self, comp: bytes, n_frames: int, n_ch: int) -> bytes:
        buf = self.dctx.decompress(comp, max_output_size=n_frames * n_ch * 4)
        bp = np.frombuffer(buf, dtype=np.uint8)
        out = np.empty((n_frames, n_ch), dtype=np.uint32)
        _decode_bp_u32(bp, n_frames, n_ch, out)
        return out.tobytes()


class LandauUnitaryReconstructor:
    """Multi-coset sub-Nyquist reconstructor with exact Parseval unitarity auditing."""

    def __init__(self, unitary_tol: float = 1e-12) -> None:
        self.unitary_tol = unitary_tol

    @staticmethod
    def build_mixing_matrix(
        cosets: Sequence[int], active_bands: Sequence[int], l_bands: int
    ) -> np.ndarray:
        c_arr = np.asarray(cosets, dtype=np.float64)[:, None]
        k_arr = np.asarray(active_bands, dtype=np.float64)[None, :]
        return (1.0 / float(l_bands)) * np.exp(2j * np.pi * c_arr * k_arr / float(l_bands))

    def analyze_geometry(
        self, cosets: Sequence[int], active_bands: Sequence[int], l_bands: int
    ) -> Dict[str, Any]:
        """Compute SVD rank, condition number, and Parseval noise-amplification metrics."""
        p = len(cosets)
        k_act = len(active_bands)
        if p < k_act or k_act == 0:
            return {
                "rank": 0,
                "cond": None,
                "is_unitary": False,
                "rho_var": None,
                "rho_rms": None,
                "noise_penalty_dB": None,
            }
        a_mat = self.build_mixing_matrix(cosets, active_bands, l_bands)
        sv = np.linalg.svd(a_mat, compute_uv=False)
        rank = int(np.sum(sv > 1e-10 * sv[0])) if sv[0] > 0 else 0
        if rank < k_act or sv[-1] <= 1e-14:
            return {
                "rank": rank,
                "cond": None,
                "is_unitary": False,
                "rho_var": None,
                "rho_rms": None,
                "noise_penalty_dB": None,
            }
        cond = float(sv[0] / sv[-1])
        # Normalize A by sqrt(p)/L so a perfectly unitary coset has sv_norm == [1, ..., 1].
        sv_norm = sv / (math.sqrt(float(p)) / float(l_bands))
        rho_var = float(np.mean(1.0 / (sv_norm ** 2)))
        rho_rms = float(math.sqrt(rho_var))
        noise_db = float(10.0 * math.log10(rho_var))
        is_unitary = (p == k_act) and (abs(cond - 1.0) <= self.unitary_tol) and (abs(rho_var - 1.0) <= self.unitary_tol)
        return {
            "rank": rank,
            "cond": cond,
            "is_unitary": bool(is_unitary),
            "rho_var": rho_var,
            "rho_rms": rho_rms,
            "noise_penalty_dB": noise_db,
        }

    def reconstruct(
        self,
        y_cosets: np.ndarray,
        cosets: Sequence[int],
        active_bands: Sequence[int],
        l_bands: int,
        m_frames: int,
        verify_coset: Optional[Tuple[int, np.ndarray]] = None,
        require_unitary: bool = False,
        alias_tol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Reconstruct multiband signal from ``p`` coset streams with optional out-of-band check."""
        p = len(cosets)
        k_act = len(active_bands)
        if p < k_act:
            return {"status": "REFUSED_BELOW_LANDAU", "rank": 0, "cond": None}
        geom = self.analyze_geometry(cosets, active_bands, l_bands)
        if geom["rank"] < k_act or geom["cond"] is None or geom["cond"] > 1e6:
            return {"status": "REFUSED_SINGULAR_GEOMETRY", "rank": geom["rank"], "cond": None}
        if require_unitary and not geom["is_unitary"]:
            return {
                "status": "REFUSED_NON_UNITARY_COSET",
                "rank": geom["rank"],
                "cond": geom["cond"],
                "rho_var": geom["rho_var"],
                "noise_penalty_dB": geom["noise_penalty_dB"],
            }
        a_mat = self.build_mixing_matrix(cosets, active_bands, l_bands)
        c_arr = np.asarray(cosets, dtype=np.float64)[:, None]
        n_sig = l_bands * m_frames
        y_fft = np.fft.fft(y_cosets, axis=1)
        r_idx = np.arange(m_frames, dtype=np.float64)[None, :]
        phase = np.exp(-2j * np.pi * c_arr * r_idx / float(n_sig))
        y_comp = y_fft * phase
        x_bands = (
            np.linalg.solve(a_mat, y_comp)
            if p == k_act
            else np.linalg.lstsq(a_mat, y_comp, rcond=None)[0]
        )
        x_spec = np.zeros(n_sig, dtype=np.complex128)
        for j, k_band in enumerate(active_bands):
            x_spec[k_band * m_frames : (k_band + 1) * m_frames] = x_bands[j]
        x_rec = np.fft.ifft(x_spec)
        rel_res = 0.0
        certified = verify_coset is not None
        if verify_coset is not None:
            vc, yv_true = verify_coset
            if vc in cosets:
                raise ValueError("verify_coset must be disjoint from reconstruction cosets")
            yv_pred = x_rec[vc::l_bands]
            denom = float(np.linalg.norm(yv_true))
            rel_res = float(np.linalg.norm(yv_pred - yv_true) / (denom if denom > 0.0 else 1.0))
            if rel_res > alias_tol:
                return {
                    "status": "REFUSED_OUT_OF_BAND_ALIASING",
                    "rank": geom["rank"],
                    "cond": geom["cond"],
                    "rho_var": geom["rho_var"],
                    "noise_penalty_dB": geom["noise_penalty_dB"],
                    "alias_rel_res": rel_res,
                    "certified": False,
                }
        return {
            "status": "LANDAU_MULTICOSET_EXACT",
            "rank": geom["rank"],
            "cond": geom["cond"],
            "is_unitary": geom["is_unitary"],
            "rho_var": geom["rho_var"],
            "rho_rms": geom["rho_rms"],
            "noise_penalty_dB": geom["noise_penalty_dB"],
            "alias_rel_res": rel_res,
            "certified": certified,
            "x_rec": x_rec,
        }


@dataclass(frozen=True)
class FreivaldsResult:
    """Result of probabilistic Freivalds matrix-product verification."""

    ok: bool
    k_rounds: int
    fp_bound: float
    epistemic_tag: str
    exact_integer_regime: Optional[bool]
    max_abs_diff: float
    caveat: str


class FreivaldsVerifier:
    """Batched & sequential Freivalds verification ``A @ B == C`` in ``O(k n^2)``.

    Explicitly tagged ``[PROB-VERIFIED]``: false-positive probability on a
    corrupted product is at most ``2^{-k}`` for exact integer arithmetic.  For
    general IEEE-754 floating-point inputs, soundness holds only up to rounding
    tolerance ``(rtol, atol)`` and MUST NOT be mixed into ``[ZERO-LOSS]`` claims.
    """

    def __init__(self, k_rounds: int = 20) -> None:
        if k_rounds < 1:
            raise ValueError("k_rounds must be >= 1")
        self.k_rounds = int(k_rounds)
        self.fp_bound = float(2.0 ** (-self.k_rounds))

    def should_use(self, n: int) -> bool:
        """True iff arithmetic ops ``6 * k * n^2 < 2 * n^3`` (i.e., ``n > 3 * k``)."""
        return n > 3 * self.k_rounds

    @staticmethod
    def is_exact_integer_fp64(A: np.ndarray, B: np.ndarray) -> bool:
        """Conservative exact-integer check for ``A @ (B @ R)`` in float64 (``<= 2^53``)."""
        if A.dtype != np.float64 or B.dtype != np.float64:
            return False
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            return False
        if not (np.all(A == np.floor(A)) and np.all(B == np.floor(B))):
            return False
        k_dim = A.shape[1]
        max_a = float(np.max(np.abs(A))) if A.size else 0.0
        max_b = float(np.max(np.abs(B))) if B.size else 0.0
        bound = float(k_dim) * float(B.shape[1]) * max_a * max_b
        return bound <= float(1 << 53)

    def _caveat_for(self, exact_int: Optional[bool]) -> str:
        if exact_int is True:
            return f"Probabilistic check <= 2^-{self.k_rounds} ({self.fp_bound:.3e}); exact integer float64 regime verified."
        if exact_int is False:
            return f"Probabilistic check <= 2^-{self.k_rounds} with FP64 rounding caveat (not exact over R)."
        return f"Probabilistic check <= 2^-{self.k_rounds} (caller-asserted input regime; call is_exact_integer_fp64 once if untrusted)."

    def verify_batched(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        check_exact_regime: bool = False,
    ) -> FreivaldsResult:
        """Check ``A @ (B @ R) == C @ R`` for binary ``R in {0, 1}^{m x k}`` via BLAS-3."""
        gen = rng if rng is not None else np.random.default_rng()
        m = B.shape[1]
        R = gen.integers(0, 2, size=(m, self.k_rounds)).astype(A.dtype, copy=False)
        lhs = A @ (B @ R)
        rhs = C @ R
        diff = lhs - rhs
        max_diff = float(np.max(np.abs(diff))) if diff.size else 0.0
        if rtol == 0.0 and atol == 0.0:
            ok = bool(max_diff == 0.0)
        else:
            ok = bool(np.allclose(lhs, rhs, rtol=rtol, atol=atol))
        exact_int = self.is_exact_integer_fp64(A, B) if check_exact_regime else None
        return FreivaldsResult(
            ok=ok,
            k_rounds=self.k_rounds,
            fp_bound=self.fp_bound,
            epistemic_tag="[PROB-VERIFIED]",
            exact_integer_regime=exact_int,
            max_abs_diff=max_diff,
            caveat=self._caveat_for(exact_int),
        )

    def verify_sequential(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        check_exact_regime: bool = False,
    ) -> FreivaldsResult:
        """Check ``k`` independent binary vectors sequentially with early exit."""
        gen = rng if rng is not None else np.random.default_rng()
        m = B.shape[1]
        max_diff = 0.0
        ok = True
        for _ in range(self.k_rounds):
            r = gen.integers(0, 2, size=(m,)).astype(A.dtype, copy=False)
            lhs = A @ (B @ r)
            rhs = C @ r
            d = float(np.max(np.abs(lhs - rhs))) if lhs.size else 0.0
            if d > max_diff:
                max_diff = d
            if rtol == 0.0 and atol == 0.0:
                if d != 0.0:
                    ok = False
                    break
            elif not bool(np.allclose(lhs, rhs, rtol=rtol, atol=atol)):
                ok = False
                break
        exact_int = self.is_exact_integer_fp64(A, B) if check_exact_regime else None
        return FreivaldsResult(
            ok=ok,
            k_rounds=self.k_rounds,
            fp_bound=self.fp_bound,
            epistemic_tag="[PROB-VERIFIED]",
            exact_integer_regime=exact_int,
            max_abs_diff=max_diff,
            caveat=self._caveat_for(exact_int),
        )


class NexterV4Runtime:
    """Unified Nexter v4.1 runtime combining all deterministic and probabilistic subsystems."""

    def __init__(
        self,
        zstd_level: int = 3,
        sample_bytes: int = 32_768,
        freivalds_k: int = 20,
    ) -> None:
        self.entropy_gate = EntropyGate(zstd_level=zstd_level, sample_bytes=sample_bytes)
        self.thrash_guard = ThrashGuardFSM()
        self.sparse_csr = SparseCSRDispatcher()
        self.ntt = CRTNTTConvolver()
        self.radix_sorter = LSDRadixSorter()
        self.landau = LandauUnitaryReconstructor()
        self.telemetry = StructuredTelemetryCodec(zstd_level=zstd_level)
        self.stencil = StencilDispatcher(tile_size=64)
        self.freivalds = FreivaldsVerifier(k_rounds=freivalds_k)

    @staticmethod
    def build_bitmap(keys: np.ndarray, universe: int) -> Tuple[str, Optional[BitmapRankSelect]]:
        """Dispatch succinct bitmap iff smaller than smallest native exact sorted array."""
        mode = BitmapRankSelect.recommend_mode(int(keys.size), int(universe))
        if mode != "SUCCINCT_BITMAP_RANK_SELECT":
            return mode, None
        return mode, BitmapRankSelect.from_keys(keys, universe)

    @staticmethod
    def build_elias_fano(
        arr: np.ndarray, sel1_step: int = 64, sel0_step: int = 64
    ) -> Tuple[str, Optional[EliasFano]]:
        """Build succinct monotone Elias-Fano sequence with base offset."""
        return EliasFano.dispatch(arr, sel1_step=sel1_step, sel0_step=sel0_step)

    @staticmethod
    def gemm_dispatch(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> Tuple[str, np.ndarray]:
        """Route L1-fit GEMM to simple loop, larger blocks to Hong-Kung 4x8 packed microkernel."""
        if A.nbytes + B.nbytes + C.nbytes <= 32 * 1024:
            gemm_naive_ijk_1t(A, B, C)
            return "L1_FIT_SIMPLE_GEMM", C
        gemm_hong_kung_4x8_1t(A, B, C)
        return "HONG_KUNG_4X8_TILED", C

    def warmup(self) -> None:
        """Compile all Numba JIT kernels on tiny synthetic arrays before benchmarking."""
        # W1
        ci = np.array([0, 1, 2], dtype=np.int32)
        cj = np.array([0, 1], dtype=np.int32)
        cd_f = np.array([1.0, 2.0], dtype=np.float64)
        cd_i = np.array([1, 2], dtype=np.int64)
        _csr_spmv_f64_1t(ci, cj, cd_f, np.ones(2), np.empty(2))
        _csr_spmv_i64_1t(ci, cj, cd_i, np.ones(2, dtype=np.int64), np.empty(2, dtype=np.int64))
        # W2
        bm = BitmapRankSelect.from_keys(np.array([0, 2, 7, 63, 64, 127], dtype=np.uint32), 256)
        bm.batch_contains(np.array([0, 1, 63], dtype=np.uint32))
        bm.batch_contains_and_rank(np.array([0, 1, 63], dtype=np.uint32))
        bm.batch_select(np.array([0, 3, 5], dtype=np.uint32))
        # W3
        aw = np.array([1, 2, 3, 4], dtype=np.uint32)
        self.ntt.convolve_1t(aw, aw)
        self.ntt.convolve_3t(aw, aw)
        schoolbook_convolve_u128_1t(aw, aw)
        schoolbook_convolve_u128_par(aw, aw)
        # W4
        Am = np.ones((16, 16), dtype=np.float64)
        Cm = np.empty((16, 16), dtype=np.float64)
        gemm_naive_ijk_1t(Am, Am, Cm)
        gemm_hong_kung_4x8_1t(Am, Am, Cm, 8, 16, 16)
        gemm_hong_kung_4x4_par(Am, Am, Cm, 8, 8, 8)
        gs = np.ones((16, 16), dtype=np.float64)
        go = np.zeros_like(gs)
        _stencil_col_major(gs, go)
        _stencil_row_major(gs, go)
        _stencil_tiled(gs, go, 8)
        # W5
        self.telemetry.decode_i16(self.telemetry.encode_i16(bytes(32), 4), 4, 4)
        self.telemetry.decode_f32(self.telemetry.encode_f32(bytes(64), 4), 4, 4)
        # W6
        rs = np.array([5, 3, 1, 4, 2, 0xFFFFFFFF, 0], dtype=np.uint32)
        rb = np.empty_like(rs)
        rd = np.empty_like(rs)
        self.radix_sorter.radix_sort_into(rs, rb, rd)
        self.radix_sorter.radix_sort_par_into(rs, rb, rd, 2)
        # W7b
        _, ef = self.build_elias_fano(np.array([10, 25, 40, 100, 1000], dtype=np.uint64), 2, 2)
        if ef is not None:
            ef.batch_access(np.array([0, 2, 4], dtype=np.int64))
            ef.batch_next_geq(np.array([0, 10, 30, 1001], dtype=np.uint64))
