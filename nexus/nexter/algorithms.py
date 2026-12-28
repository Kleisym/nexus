"""NEXUS v30.0 HYPERION — Nexter v5.0 Zero-Loss & Verified Algorithms.

Zero hard dependencies beyond ``numpy`` + stdlib (NO ``numba`` import anywhere;
``scipy.sparse`` and ``zstandard`` are lazy/optional with clean fallbacks).
Delegates hot loops to ``nexus.native_ffi`` defensively via ``getattr`` when
available, with exact pure-NumPy fallbacks for every primitive.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import scipy.sparse as _sp  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    _sp = None  # type: ignore[assignment]

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _zstd = None  # type: ignore[assignment]

# 3 NTT-friendly primes < 2^30 with primitive root g = 3.
# Product M = p1 * p2 * p3 ~ 7.867e25 (~2^86.024).
NTT_P1: int = 998_244_353
NTT_P2: int = 469_762_049
NTT_P3: int = 167_772_161
NTT_G: int = 3
NTT_MODULUS_PRODUCT: int = NTT_P1 * NTT_P2 * NTT_P3

_TELEM_HDR = struct.Struct("<B")  # 0=raw, 1=zlib, 2=zstd


def _ffi_fn(name: str):
    try:
        from nexus import native_ffi as ffi

        fn = getattr(ffi, name, None)
        return fn if callable(fn) else None
    except Exception:
        return None


def _popcount_u64_np(words: np.ndarray) -> np.ndarray:
    """Exact vectorized 64-bit SWAR popcount over a ``uint64`` array."""
    v = words.astype(np.uint64, copy=True)
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    v = v - ((v >> np.uint64(1)) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    return ((v * h01) >> np.uint64(56)).astype(np.uint32)


def _select_in_word64_py(word: int, k_zero_based: int) -> int:
    """Return bit index [0..63] of the ``k_zero_based``-th set bit in ``word``."""
    rem = int(k_zero_based)
    w = int(word) & 0xFFFFFFFFFFFFFFFF
    for bit_base in range(0, 64, 8):
        b = (w >> bit_base) & 0xFF
        cnt = b.bit_count()
        if rem < cnt:
            for bit in range(8):
                if (b >> bit) & 1:
                    if rem == 0:
                        return bit_base + bit
                    rem -= 1
        rem -= cnt
    raise IndexError("select_in_word64 rank exceeded set bits")


# ---------------------------------------------------------------------------
# 1. LSD Radix Sorter (uint64 / uint32, constant-byte pass skip)
# ---------------------------------------------------------------------------
class LSDRadixSorter:
    """Non-mutating LSD Radix-8 sorter delegating to ``native_ffi.lsd_radix_sort_u64``."""

    def __init__(self, radix_threshold: int = 4096) -> None:
        self.radix_threshold = max(0, int(radix_threshold))

    @staticmethod
    def _radix_sort_u64_np(arr: np.ndarray) -> np.ndarray:
        n = int(arr.size)
        if n <= 1:
            return arr.copy()
        cur = arr.astype(np.uint64, copy=True)
        for byte_idx in range(8):
            shift = np.uint64(byte_idx * 8)
            digits = ((cur >> shift) & np.uint64(0xFF)).astype(np.uint8)
            # Constant-byte pass skip
            if int(digits.min()) == int(digits.max()):
                continue
            order = np.argsort(digits, kind="stable")
            cur = cur[order]
        return cur

    def sort(self, arr: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        a = np.asarray(arr)
        if a.ndim != 1:
            raise ValueError("LSDRadixSorter expects a 1-D array")
        if a.dtype not in (np.uint32, np.uint64):
            raise TypeError(f"Expected uint32 or uint64 array, got {a.dtype}")
        orig_dtype = a.dtype
        n = int(a.size)
        if out is not None:
            if (
                not isinstance(out, np.ndarray)
                or out.dtype not in (orig_dtype, np.uint64)
                or not out.flags.c_contiguous
                or not out.flags.writeable
                or int(out.size) < n
            ):
                raise ValueError(
                    f"out must be a writeable C-contiguous {orig_dtype} (or uint64) ndarray with size >= {n}"
                )
        if n <= 1:
            if out is None:
                return a.copy()
            dst = out.ravel()
            if n == 1:
                dst[0] = a[0]
            if out.dtype == orig_dtype:
                return out if out.size == n else dst[:n]
            return dst[:n].astype(orig_dtype, copy=False)

        u64 = np.ascontiguousarray(a, dtype=np.uint64)
        ffi_out = out if (out is not None and out.dtype == np.uint64) else None
        native = _ffi_fn("lsd_radix_sort_u64")
        res_u64: Optional[np.ndarray] = None
        if native is not None:
            try:
                cand = native(u64) if ffi_out is None else native(u64, out=ffi_out)
                arr_cand = np.asarray(cand, dtype=np.uint64)
                if arr_cand.shape == u64.shape:
                    res_u64 = arr_cand
            except Exception:
                res_u64 = None
        if res_u64 is None:
            res_u64 = self._radix_sort_u64_np(u64)
            if ffi_out is not None:
                dst = ffi_out.ravel()
                dst[:n] = res_u64
                res_u64 = ffi_out if ffi_out.size == n else dst[:n]
        if out is not None and out.dtype == orig_dtype:
            if out.dtype == np.uint64:
                return out if out.size == n else out.ravel()[:n]
            dst = out.ravel()
            dst[:n] = res_u64
            return out if out.size == n else dst[:n]
        return res_u64.astype(orig_dtype, copy=False)

    def radix_sort(self, arr: np.ndarray) -> np.ndarray:
        return self.sort(arr)


# ---------------------------------------------------------------------------
# 2. Succinct Bitmap + 512-bit Rank Directory + Select1
# ---------------------------------------------------------------------------
class BitmapRankSelect:
    """Bounds-checked succinct bitmap with hardware/SWAR popcount and 512-bit rank dir."""

    def __init__(self, words: np.ndarray, rank_dir: np.ndarray, universe: int, n_keys: int) -> None:
        self.words = words
        self.rank_dir = rank_dir
        self._rank_dir_u64 = np.ascontiguousarray(rank_dir, dtype=np.uint64)
        self._rank9_dir: Optional[np.ndarray] = None
        self.universe = int(universe)
        self.n_keys = int(n_keys)

    def _ensure_rank9_dir(self) -> Optional[np.ndarray]:
        if self._rank9_dir is None:
            builder = _ffi_fn("bitmap_build_rank9_dir")
            if builder is not None:
                try:
                    self._rank9_dir = builder(self.words)
                except Exception:
                    self._rank9_dir = None
        return self._rank9_dir

    @staticmethod
    def bitmap_bytes(universe: int) -> int:
        n_words = max(1, (int(universe) + 63) >> 6)
        n_blocks = (n_words + 7) >> 3
        return n_words * 8 + (n_blocks + 1) * 4

    @classmethod
    def recommend_mode(cls, n_keys: int, universe: int) -> str:
        elem_bytes = 4 if universe <= (1 << 32) else 8
        if cls.bitmap_bytes(universe) <= max(0, n_keys) * elem_bytes:
            return "SUCCINCT_BITMAP_RANK_SELECT"
        return "REFUSED_SPARSE_USE_SORTED_U32" if elem_bytes == 4 else "REFUSED_SPARSE_USE_SORTED_U64"

    @classmethod
    def from_keys(cls, keys: np.ndarray, universe: int) -> BitmapRankSelect:
        u = int(universe)
        if u <= 0:
            raise ValueError("universe must be positive")
        arr = np.asarray(keys)
        if arr.ndim != 1:
            raise ValueError("keys must be 1-D")
        if arr.size > 0:
            if int(arr.min()) < 0 or int(arr.max()) >= u:
                raise ValueError(f"keys out of [0, {u}) bounds")
        n_words = max(1, (u + 63) >> 6)
        words = np.zeros(n_words, dtype=np.uint64)
        if arr.size > 0:
            k64 = arr.astype(np.uint64, copy=False)
            w_idx = k64 >> np.uint64(6)
            bits = np.uint64(1) << (k64 & np.uint64(63))
            np.bitwise_or.at(words, w_idx, bits)
        counts = _popcount_u64_np(words)
        n_blocks = (n_words + 7) >> 3
        padded = np.zeros(n_blocks * 8, dtype=np.uint32)
        padded[:n_words] = counts
        block_sums = padded.reshape(n_blocks, 8).sum(axis=1, dtype=np.uint64)
        rank_dir = np.zeros(n_blocks + 1, dtype=np.uint32)
        rank_dir[1:] = np.cumsum(block_sums, dtype=np.uint64).astype(np.uint32)
        return cls(words=words, rank_dir=rank_dir, universe=u, n_keys=int(rank_dir[-1]))

    @property
    def nbytes(self) -> int:
        return int(self.words.nbytes + self.rank_dir.nbytes)

    def _validate_queries(self, queries: np.ndarray) -> np.ndarray:
        q = np.asarray(queries)
        if q.ndim != 1:
            raise ValueError("queries must be 1-D")
        if q.size > 0:
            if int(q.min()) < 0 or int(q.max()) >= self.universe:
                raise IndexError(f"query out of [0, {self.universe}) bounds")
        return q.astype(np.uint64, copy=False)

    def batch_contains(self, queries: np.ndarray) -> np.ndarray:
        q = self._validate_queries(queries)
        if q.size == 0:
            return np.empty(0, dtype=np.uint8)
        w_idx = q >> np.uint64(6)
        bit_off = q & np.uint64(63)
        return ((self.words[w_idx] >> bit_off) & np.uint64(1)).astype(np.uint8)

    def batch_contains_and_rank(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_in = np.asarray(queries)
        if q_in.ndim != 1:
            raise ValueError("queries must be 1-D")
        nq = int(q_in.size)
        if nq == 0:
            return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint32)

        native = _ffi_fn("bitmap_contains_and_rank_batch")
        if native is not None:
            q = np.ascontiguousarray(q_in, dtype=np.uint64)
            r9 = self._ensure_rank9_dir()
            # Single FFI call with cached Rank9 dir; native returns -2 -> ValueError on OOB.
            return native(self.words, self.universe, r9, q)

        if int(q_in.min()) < 0 or int(q_in.max()) >= self.universe:
            raise ValueError(f"query out of [0, {self.universe}) bounds")
        q = q_in.astype(np.uint64, copy=False)
        hits = np.empty(nq, dtype=np.uint8)
        ranks = np.empty(nq, dtype=np.uint32)
        all_ones = np.uint64(0xFFFFFFFFFFFFFFFF)
        for i in range(nq):
            qv = q[i]
            wi = int(qv >> np.uint64(6))
            bi = wi >> 3
            word = self.words[wi]
            bo = qv & np.uint64(63)
            hits[i] = np.uint8((word >> bo) & np.uint64(1))
            r = int(self.rank_dir[bi])
            w0 = bi << 3
            if wi > w0:
                r += int(np.sum(_popcount_u64_np(self.words[w0:wi])))
            mask = ((np.uint64(2) << bo) - np.uint64(1)) if bo < np.uint64(63) else all_ones
            r += int(word & mask).bit_count()
            ranks[i] = np.uint32(r)
        return hits, ranks

    def batch_select(self, ranks_zero_based: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(ranks_zero_based)
        if r_arr.ndim != 1:
            raise ValueError("ranks must be 1-D")
        if r_arr.size == 0:
            return np.empty(0, dtype=np.uint64)
        if int(r_arr.min()) < 0 or int(r_arr.max()) >= self.n_keys:
            raise IndexError(f"select rank out of [0, {self.n_keys}) bounds")
        native = _ffi_fn("bitmap_rank_select_batch")
        if native is not None:
            try:
                rq = np.ascontiguousarray(r_arr, dtype=np.uint64)
                res = np.asarray(native(self.words, rq, mode="select", rank_dir=self._rank_dir_u64), dtype=np.uint64)
                if res.shape == rq.shape:
                    return res
            except Exception:
                pass
        n_blocks = int(self.rank_dir.size) - 1
        n_words = int(self.words.size)
        out = np.empty(r_arr.size, dtype=np.uint64)
        for i in range(int(r_arr.size)):
            target = int(r_arr[i])
            lo, hi = 0, n_blocks
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                if int(self.rank_dir[mid]) <= target:
                    lo = mid
                else:
                    hi = mid
            rem = target - int(self.rank_dir[lo])
            w = lo << 3
            w_end = min(n_words, w + 8)
            while w < w_end:
                wv = int(self.words[w])
                cnt = wv.bit_count()
                if rem < cnt:
                    out[i] = np.uint64((w << 6) + _select_in_word64_py(wv, rem))
                    break
                rem -= cnt
                w += 1
        return out


# ---------------------------------------------------------------------------
# 3. Elias-Fano Succinct Monotone Sequence (64-bit safe, bounds-checked)
# ---------------------------------------------------------------------------
class EliasFano:
    """Bounds-checked 64-bit-safe Elias-Fano monotone sequence."""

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
    ) -> tuple[str, EliasFano | None]:
        a_in = np.asarray(arr)
        if a_in.ndim != 1 or a_in.size < 2:
            return "REFUSED_TOO_SMALL", None
        a = a_in.astype(np.uint64, copy=False)
        if not bool(np.all(a[:-1] <= a[1:])):
            return "REFUSED_NON_MONOTONE", None
        base_py = int(a[0])
        span_py = int(a[-1]) - base_py
        if span_py >= (1 << 63):
            return "REFUSED_SPAN_OVERFLOW", None
        n = int(a.size)
        mean_gap = max(1.0, span_py / float(n))
        low_bits = max(0, int(math.floor(math.log2(mean_gap))))
        high_max = span_py >> low_bits
        hb_len = n + high_max + 2
        if hb_len >= (1 << 32):
            return "REFUSED_HIGH_BITS_OVERFLOW", None

        low_mask = (1 << low_bits) - 1 if low_bits > 0 else 0
        total_low_bits = n * low_bits
        n_low_words = ((total_low_bits + 63) // 64) + 1
        low_words = np.zeros(n_low_words, dtype=np.uint64)
        n_hb_words = (hb_len + 63) // 64
        high_words = np.zeros(n_hb_words, dtype=np.uint64)

        s1_step = max(1, int(sel1_step))
        s0_step = max(1, int(sel0_step))
        n_sel1 = (n + s1_step - 1) // s1_step + 1
        sel1 = np.zeros(n_sel1, dtype=np.uint32)
        n_sel0 = (high_max + 2 + s0_step - 1) // s0_step + 1
        sel0 = np.zeros(n_sel0, dtype=np.uint32)

        for i in range(n):
            dv = int(a[i]) - base_py
            if low_bits > 0:
                lv = dv & low_mask
                bit_pos = i * low_bits
                w_idx = bit_pos >> 6
                off = bit_pos & 63
                low_words[w_idx] |= np.uint64((lv << off) & 0xFFFFFFFFFFFFFFFF)
                if off + low_bits > 64:
                    low_words[w_idx + 1] |= np.uint64(lv >> (64 - off))
            h = dv >> low_bits
            pos1 = h + i
            high_words[pos1 >> 6] |= np.uint64(1 << (pos1 & 63))
            if i % s1_step == 0:
                sel1[i // s1_step] = np.uint32(pos1)

        zeros_seen = 0
        next_target = 0
        for w_idx in range(n_hb_words):
            w_start = w_idx << 6
            if w_start >= hb_len:
                break
            inv = (~int(high_words[w_idx])) & 0xFFFFFFFFFFFFFFFF
            if w_start + 64 > hb_len:
                rem_bits = hb_len - w_start
                inv &= (1 << rem_bits) - 1
            cnt = inv.bit_count()
            while next_target < zeros_seen + cnt:
                k_in = next_target - zeros_seen
                sel0[next_target // s0_step] = np.uint32(w_start + _select_in_word64_py(inv, k_in))
                next_target += s0_step
            zeros_seen += cnt
        sel1[-1] = np.uint32(hb_len)
        sel0[-1] = np.uint32(hb_len)

        return "ELIAS_FANO_SUCCINCT", cls(
            low_words=low_words,
            high_words=high_words,
            sel1=sel1,
            sel0=sel0,
            low_bits=low_bits,
            hb_len=hb_len,
            n=n,
            base=np.uint64(base_py),
            span=np.uint64(span_py),
            sel1_step=s1_step,
            sel0_step=s0_step,
        )

    @property
    def nbytes(self) -> int:
        return int(self.low_words.nbytes + self.high_words.nbytes + self.sel1.nbytes + self.sel0.nbytes + 8)

    def _get_low(self, idx: int) -> int:
        if self.low_bits == 0:
            return 0
        bit_pos = idx * self.low_bits
        w_idx = bit_pos >> 6
        off = bit_pos & 63
        val = int(self.low_words[w_idx]) >> off
        if off + self.low_bits > 64:
            val |= int(self.low_words[w_idx + 1]) << (64 - off)
        return val & ((1 << self.low_bits) - 1)

    def _select1(self, idx: int) -> int:
        grp = idx // self.sel1_step
        pos = int(self.sel1[grp])
        rem = idx - grp * self.sel1_step
        if rem == 0:
            return pos
        w = pos >> 6
        off = pos & 63
        if off < 63:
            cur = int(self.high_words[w]) & ((0xFFFFFFFFFFFFFFFF << (off + 1)) & 0xFFFFFFFFFFFFFFFF)
        else:
            w += 1
            cur = int(self.high_words[w])
        rem -= 1
        while True:
            cnt = cur.bit_count()
            if rem < cnt:
                return (w << 6) + _select_in_word64_py(cur, rem)
            rem -= cnt
            w += 1
            cur = int(self.high_words[w])

    def _select0(self, h: int) -> int:
        grp = h // self.sel0_step
        pos = int(self.sel0[grp])
        rem = h - grp * self.sel0_step
        if rem == 0:
            return pos
        w = pos >> 6
        off = pos & 63
        if off < 63:
            cur = (~int(self.high_words[w])) & ((0xFFFFFFFFFFFFFFFF << (off + 1)) & 0xFFFFFFFFFFFFFFFF)
        else:
            w += 1
            cur = (~int(self.high_words[w])) & 0xFFFFFFFFFFFFFFFF
        rem -= 1
        while True:
            cnt = cur.bit_count()
            if rem < cnt:
                return (w << 6) + _select_in_word64_py(cur, rem)
            rem -= cnt
            w += 1
            cur = (~int(self.high_words[w])) & 0xFFFFFFFFFFFFFFFF

    def batch_access(self, indices: np.ndarray) -> np.ndarray:
        idx_arr = np.asarray(indices)
        if idx_arr.ndim != 1:
            raise ValueError("indices must be 1-D")
        if idx_arr.size == 0:
            return np.empty(0, dtype=np.uint64)
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= self.n:
            raise IndexError(f"EliasFano index out of [0, {self.n}) bounds")
        out = np.empty(idx_arr.size, dtype=np.uint64)
        base_py = int(self.base)
        for i in range(int(idx_arr.size)):
            idx = int(idx_arr[i])
            pos1 = self._select1(idx)
            high_val = pos1 - idx
            low_val = self._get_low(idx)
            out[i] = np.uint64(base_py + ((high_val << self.low_bits) | low_val))
        return out

    def batch_next_geq(self, queries: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(queries, dtype=np.uint64)
        if q_arr.ndim != 1:
            raise ValueError("queries must be 1-D")
        if q_arr.size == 0:
            return np.empty(0, dtype=np.int64)

        native = _ffi_fn("elias_fano_next_geq_batch")
        if native is not None:
            try:
                res = native(
                    self.low_words,
                    self.high_words,
                    self.sel0,
                    q_arr,
                    self.n,
                    int(self.base),
                    int(self.span),
                    self.low_bits,
                    self.sel0_step,
                )
                out_n = np.asarray(res, dtype=np.int64)
                if out_n.shape == q_arr.shape:
                    return out_n
            except Exception:
                pass

        base_py = int(self.base)
        u_max_py = base_py + int(self.span)
        high_max = int(self.span) >> self.low_bits
        low_mask = (1 << self.low_bits) - 1 if self.low_bits > 0 else 0
        out = np.empty(q_arr.size, dtype=np.int64)
        for qi in range(int(q_arr.size)):
            q = int(q_arr[qi])
            if q <= base_py:
                out[qi] = 0
                continue
            if q > u_max_py:
                out[qi] = self.n
                continue
            dq = q - base_py
            qh = dq >> self.low_bits
            ql = dq & low_mask
            if qh > high_max:
                out[qi] = self.n
                continue
            if qh == 0:
                idx, pos = 0, 0
            else:
                pos0 = self._select0(qh - 1)
                idx = pos0 - (qh - 1)
                pos = pos0 + 1
            found = self.n
            while idx < self.n:
                is_one = (int(self.high_words[pos >> 6]) >> (pos & 63)) & 1
                if is_one == 0:
                    found = idx
                    break
                if self._get_low(idx) >= ql:
                    found = idx
                    break
                idx += 1
                pos += 1
            out[qi] = found
        return out


# ---------------------------------------------------------------------------
# 4. Diagonal-Safe Sparse CSR Dispatcher (scipy optional!)
# ---------------------------------------------------------------------------
class SparseCSRDispatcher:
    """Sparse/dense SpMV dispatcher with coprime-stride diagonal-safe probing."""

    def __init__(self, density_threshold: float = 0.10, sample_points: int = 4096) -> None:
        self.density_threshold = float(density_threshold)
        self.sample_points = max(64, int(sample_points))

    def estimate_density(self, mat: np.ndarray) -> float:
        flat = np.asarray(mat).ravel()
        n = int(flat.size)
        if n == 0:
            return 0.0
        if n <= self.sample_points:
            return float(np.count_nonzero(flat) / n)
        step = max(1, n // self.sample_points)
        cols = int(mat.shape[1]) if mat.ndim == 2 else 1
        while (
            math.gcd(step, n) != 1
            or (cols > 1 and step % cols == 0)
            or (cols > 1 and step % (cols + 1) == 0)
        ):
            step += 1
        idx = (np.arange(self.sample_points, dtype=np.int64) * step) % n
        return float(np.count_nonzero(flat[idx]) / self.sample_points)

    @staticmethod
    def _numpy_csr_spmv(mat: np.ndarray, x: np.ndarray) -> np.ndarray:
        rows, cols = np.nonzero(mat)
        vals = mat[rows, cols]
        out = np.zeros(mat.shape[0], dtype=np.result_type(mat.dtype, x.dtype))
        if vals.size:
            np.add.at(out, rows, vals * x[cols])
        return out

    def spmv(self, mat: Any, x: np.ndarray) -> tuple[str, np.ndarray]:
        x_arr = np.asarray(x)
        if _sp is not None and _sp.issparse(mat):
            csr = mat if _sp.isspmatrix_csr(mat) else mat.tocsr()
            return "CSR_ZERO_COPY", np.asarray(csr @ x_arr)
        m_arr = np.asarray(mat)
        if self.estimate_density(m_arr) < self.density_threshold:
            if _sp is not None:
                return "CSR_CONVERTED", np.asarray(_sp.csr_matrix(m_arr) @ x_arr)
            return "CSR_NUMPY_FALLBACK", self._numpy_csr_spmv(m_arr, x_arr)
        return "DENSE_BLAS", m_arr @ x_arr


# ---------------------------------------------------------------------------
# 5. Thread-Safe 3-Prime CRT-NTT Convolver (64-bit safe!)
# ---------------------------------------------------------------------------
def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = (n - 1).bit_length()
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return rev


def _ntt_iterative_np(a_u64: np.ndarray, mod: int, invert: bool) -> np.ndarray:
    """Pure-NumPy vectorized iterative Cooley-Tukey NTT (exact in uint64)."""
    n = int(a_u64.size)
    if n == 1:
        return a_u64.copy() % np.uint64(mod)
    m64 = np.uint64(mod)
    arr = a_u64[_bit_reverse_indices(n)].astype(np.uint64, copy=True) % m64
    length = 2
    while length <= n:
        half = length >> 1
        wlen = pow(NTT_G, (mod - 1) // length, mod)
        if invert:
            wlen = pow(wlen, mod - 2, mod)
        w = np.empty(half, dtype=np.uint64)
        cur = 1
        for k in range(half):
            w[k] = cur
            cur = (cur * wlen) % mod
        view = arr.reshape(n // length, length)
        u = view[:, :half].copy()
        v = (view[:, half:] * w[None, :]) % m64
        s = u + v
        s = np.where(s >= m64, s - m64, s)
        d = np.where(u >= v, u - v, u + m64 - v)
        view[:, :half] = s
        view[:, half:] = d
        length <<= 1
    if invert:
        n_inv = np.uint64(pow(n, mod - 2, mod))
        arr = (arr * n_inv) % m64
    return arr


def _mul_u64_to_u128_np(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


class CRTNTTConvolver:
    """Thread-safe exact 128-bit convolution via 3-prime CRT-NTT.

    Fixes:
      1. Reduces ``uint64`` inputs modulo each prime BEFORE any ``uint32`` cast
         so inputs ``>= 2**32`` produce exact results.
      2. Uses isolated per-call scratch buffers (zero shared mutable arrays).
    """

    def __init__(self) -> None:
        self.inv_p1_p2 = np.uint64(pow(NTT_P1, NTT_P2 - 2, NTT_P2))
        self.inv_p1p2_p3 = np.uint64(pow((NTT_P1 * NTT_P2) % NTT_P3, NTT_P3 - 2, NTT_P3))

    @staticmethod
    def _convolve_mod(a_u64: np.ndarray, b_u64: np.ndarray, m_pad: int, mod: int) -> np.ndarray:
        # Reduce in uint64 BEFORE casting/packing to avoid truncation for >= 2**32 inputs.
        m64 = np.uint64(mod)
        fa = np.zeros(m_pad, dtype=np.uint64)
        fb = np.zeros(m_pad, dtype=np.uint64)
        fa[: a_u64.size] = a_u64 % m64
        fb[: b_u64.size] = b_u64 % m64
        ta = _ntt_iterative_np(fa, mod, invert=False)
        tb = _ntt_iterative_np(fb, mod, invert=False)
        prod = (ta * tb) % m64
        return _ntt_iterative_np(prod, mod, invert=True)

    def convolve(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact 128-bit ``(hi, lo)`` ``uint64`` convolution limbs."""
        a_arr = np.asarray(a)
        b_arr = np.asarray(b)
        if a_arr.ndim != 1 or b_arr.ndim != 1 or a_arr.size == 0 or b_arr.size == 0:
            raise ValueError("CRT-NTT inputs must be non-empty 1-D arrays")
        if int(a_arr.min()) < 0 or int(b_arr.min()) < 0:
            raise ValueError("CRT-NTT inputs must be non-negative")
        na, nb = int(a_arr.size), int(b_arr.size)
        upper = min(na, nb) * int(a_arr.max()) * int(b_arr.max())
        if upper >= NTT_MODULUS_PRODUCT:
            raise OverflowError("Convolution coefficient bound exceeds 3-prime CRT modulus M")

        a_u64 = np.ascontiguousarray(a_arr, dtype=np.uint64)
        b_u64 = np.ascontiguousarray(b_arr, dtype=np.uint64)
        out_len = na + nb - 1
        m_pad = 1 if out_len <= 1 else (1 << (out_len - 1).bit_length())

        # Isolated per-call buffers (thread-safe!)
        r1 = self._convolve_mod(a_u64, b_u64, m_pad, NTT_P1)[:out_len]
        r2 = self._convolve_mod(a_u64, b_u64, m_pad, NTT_P2)[:out_len]
        r3 = self._convolve_mod(a_u64, b_u64, m_pad, NTT_P3)[:out_len]

        p1 = np.uint64(NTT_P1)
        p2 = np.uint64(NTT_P2)
        p3 = np.uint64(NTT_P3)
        p1p2 = np.full(out_len, np.uint64(NTT_P1 * NTT_P2), dtype=np.uint64)

        x1 = r1
        x1_m2 = x1 % p2
        d2 = np.where(r2 >= x1_m2, r2 - x1_m2, r2 + p2 - x1_m2)
        x2 = (d2 * self.inv_p1_p2) % p2
        t12 = x1 + p1 * x2

        t12_m3 = t12 % p3
        d3 = np.where(r3 >= t12_m3, r3 - t12_m3, r3 + p3 - t12_m3)
        x3 = (d3 * self.inv_p1p2_p3) % p3

        m_hi, m_lo = _mul_u64_to_u128_np(p1p2, x3)
        out_lo = m_lo + t12
        carry = (out_lo < m_lo).astype(np.uint64)
        out_hi = m_hi + carry
        return out_hi, out_lo

    def convolve_1t(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.convolve(a, b)


# ---------------------------------------------------------------------------
# 6. Freivalds Probabilistic Matrix-Product Verifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FreivaldsResult:
    """Result of probabilistic ``A @ B == C`` verification."""

    ok: bool
    k_rounds: int
    fp_bound: float
    epistemic_tag: str
    exact_integer_regime: Optional[bool]
    max_abs_diff: float
    caveat: str

    @property
    def passed(self) -> bool:
        return self.ok


class FreivaldsVerifier:
    """Immutable-per-call Freivalds verifier tagged ``[PROB-VERIFIED]``."""

    def __init__(self, k_rounds: int = 20) -> None:
        if k_rounds < 1:
            raise ValueError("k_rounds must be >= 1")
        self.k_rounds = int(k_rounds)
        self.fp_bound = float(2.0 ** (-self.k_rounds))

    def should_use(self, n: int, *, k_rounds: int | None = None) -> bool:
        k = self.k_rounds if k_rounds is None else int(k_rounds)
        return int(n) > 3 * k

    @staticmethod
    def is_exact_integer_fp64(A: np.ndarray, B: np.ndarray) -> bool:
        if A.dtype != np.float64 or B.dtype != np.float64:
            return False
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            return False
        if not (np.all(A == np.floor(A)) and np.all(B == np.floor(B))):
            return False
        max_a = float(np.max(np.abs(A))) if A.size else 0.0
        max_b = float(np.max(np.abs(B))) if B.size else 0.0
        return (float(A.shape[1]) * float(B.shape[1]) * max_a * max_b) <= float(1 << 53)

    def verify(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        *,
        k_rounds: int | None = None,
        rng: np.random.Generator | None = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        check_exact_regime: bool = False,
    ) -> FreivaldsResult:
        """Verify ``a @ b == c`` without mutating ``self.k_rounds``."""
        k = self.k_rounds if k_rounds is None else int(k_rounds)
        if k < 1:
            raise ValueError("k_rounds must be >= 1")
        gen = rng if rng is not None else np.random.default_rng()
        m = int(b.shape[1])
        r_mat = gen.integers(0, 2, size=(m, k)).astype(a.dtype, copy=False)
        lhs = a @ (b @ r_mat)
        rhs = c @ r_mat
        diff = lhs - rhs
        max_diff = float(np.max(np.abs(diff))) if diff.size else 0.0
        if rtol == 0.0 and atol == 0.0:
            ok = bool(max_diff == 0.0)
        else:
            ok = bool(np.allclose(lhs, rhs, rtol=rtol, atol=atol))
        fp_b = float(2.0 ** (-k))
        exact_int = self.is_exact_integer_fp64(a, b) if check_exact_regime else None
        caveat = (
            f"Probabilistic check <= 2^-{k} ({fp_b:.3e}); exact integer regime verified."
            if exact_int is True
            else f"Probabilistic check <= 2^-{k} ({fp_b:.3e}) with floating-point rounding tolerance."
        )
        return FreivaldsResult(
            ok=ok,
            k_rounds=k,
            fp_bound=fp_b,
            epistemic_tag="[PROB-VERIFIED]",
            exact_integer_regime=exact_int,
            max_abs_diff=max_diff,
            caveat=caveat,
        )

    def verify_batched(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        rng: np.random.Generator | None = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        check_exact_regime: bool = False,
    ) -> FreivaldsResult:
        return self.verify(
            A, B, C, k_rounds=self.k_rounds, rng=rng, rtol=rtol, atol=atol, check_exact_regime=check_exact_regime
        )


# ---------------------------------------------------------------------------
# 7. Landau Multi-Coset Parseval SVD Unitarity Auditor
# ---------------------------------------------------------------------------
class LandauUnitaryReconstructor:
    """Multi-coset sub-Nyquist reconstructor with exact Parseval unitarity auditing."""

    def __init__(self, unitary_tol: float = 1e-12) -> None:
        self.unitary_tol = float(unitary_tol)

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
        sv_norm = sv / (math.sqrt(float(p)) / float(l_bands))
        rho_var = float(np.mean(1.0 / (sv_norm ** 2)))
        rho_rms = float(math.sqrt(rho_var))
        noise_db = float(10.0 * math.log10(rho_var))
        is_unitary = (
            (p == k_act)
            and (abs(cond - 1.0) <= self.unitary_tol)
            and (abs(rho_var - 1.0) <= self.unitary_tol)
        )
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
        p = len(cosets)
        k_act = len(active_bands)
        if p < k_act:
            return {"status": "REFUSED_BELOW_LANDAU", "rank": 0, "cond": None}
        geom = self.analyze_geometry(cosets, active_bands, l_bands)
        if geom["rank"] < k_act or geom["cond"] is None or geom["cond"] > 1e6:
            return {"status": "REFUSED_SINGULAR_GEOMETRY", "rank": geom["rank"], "cond": None}
        if require_unitary and not geom["is_unitary"]:
            return {"status": "REFUSED_NON_UNITARY_COSET", **geom}

        a_mat = self.build_mixing_matrix(cosets, active_bands, l_bands)
        c_arr = np.asarray(cosets, dtype=np.float64)[:, None]
        n_sig = l_bands * m_frames
        y_fft = np.fft.fft(y_cosets, axis=1)
        r_idx = np.arange(m_frames, dtype=np.float64)[None, :]
        y_comp = y_fft * np.exp(-2j * np.pi * c_arr * r_idx / float(n_sig))
        x_bands = np.linalg.solve(a_mat, y_comp) if p == k_act else np.linalg.lstsq(a_mat, y_comp, rcond=None)[0]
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
                return {"status": "REFUSED_OUT_OF_BAND_ALIASING", **geom, "alias_rel_res": rel_res, "certified": False}
        return {"status": "LANDAU_MULTICOSET_EXACT", **geom, "alias_rel_res": rel_res, "certified": certified, "x_rec": x_rec}


# ---------------------------------------------------------------------------
# 8. Structured Telemetry Codec (mod-2^w delta + byte-plane + optional zstd/zlib)
# ---------------------------------------------------------------------------
class StructuredTelemetryCodec:
    """Bit-exact mod-``2^w`` delta + byte-plane shuffle codec (zlib/zstd)."""

    def __init__(self, level: int = 3, *, prefer_zstd: bool = True) -> None:
        self.level = int(level)
        self.prefer_zstd = bool(prefer_zstd) and (_zstd is not None)

    def _compress(self, data: bytes) -> bytes:
        if self.prefer_zstd and _zstd is not None:
            comp = _zstd.ZstdCompressor(level=self.level).compress(data)
            if len(comp) < len(data):
                return _TELEM_HDR.pack(2) + comp
        comp = zlib.compress(data, level=min(9, max(1, self.level)))
        if len(comp) < len(data):
            return _TELEM_HDR.pack(1) + comp
        return _TELEM_HDR.pack(0) + data

    @staticmethod
    def _decompress(blob: bytes, max_size: int) -> bytes:
        if len(blob) < 1:
            raise ValueError("Empty telemetry payload")
        tag = blob[0]
        body = blob[1:]
        if tag == 0:
            return body
        if tag == 1:
            return zlib.decompress(body)
        if tag == 2:
            if _zstd is None:
                raise RuntimeError("zstandard required to decode tag=2 telemetry payload")
            return _zstd.ZstdDecompressor().decompress(body, max_output_size=max_size)
        raise ValueError(f"Unknown telemetry codec tag={tag}")

    @staticmethod
    def _delta_byteplane_encode(mat_u: np.ndarray, width_bytes: int) -> bytes:
        n_frames, n_ch = mat_u.shape
        deltas = np.empty_like(mat_u)
        if n_frames > 0:
            deltas[0] = mat_u[0]
        if n_frames > 1:
            deltas[1:] = mat_u[1:] - mat_u[:-1]
        # Transpose to channel-major (n_ch, n_frames) and split byte planes
        ch_major = np.ascontiguousarray(deltas.T)
        raw_bytes = ch_major.view(np.uint8).reshape(n_ch * n_frames, width_bytes)
        return np.ascontiguousarray(raw_bytes.T).tobytes()

    @staticmethod
    def _delta_byteplane_decode(bp_bytes: bytes, n_frames: int, n_ch: int, dtype: np.dtype, width_bytes: int) -> bytes:
        total = n_frames * n_ch
        planes = np.frombuffer(bp_bytes, dtype=np.uint8).reshape(width_bytes, total)
        inter = np.ascontiguousarray(planes.T).view(dtype).reshape(n_ch, n_frames)
        mat = np.cumsum(inter, axis=1, dtype=dtype).T
        return np.ascontiguousarray(mat).tobytes()

    def encode_i16(self, raw: bytes, n_ch: int) -> bytes:
        arr = np.frombuffer(raw, dtype=np.uint16)
        if n_ch <= 0 or arr.size % n_ch != 0:
            raise ValueError("raw byte length not divisible by n_ch * 2")
        return self._compress(self._delta_byteplane_encode(arr.reshape(-1, n_ch), 2))

    def decode_i16(self, comp: bytes, n_frames: int, n_ch: int) -> bytes:
        bp = self._decompress(comp, n_frames * n_ch * 2)
        return self._delta_byteplane_decode(bp, n_frames, n_ch, np.dtype(np.uint16), 2)

    def encode_f32(self, raw: bytes, n_ch: int) -> bytes:
        arr = np.frombuffer(raw, dtype=np.uint32)
        if n_ch <= 0 or arr.size % n_ch != 0:
            raise ValueError("raw byte length not divisible by n_ch * 4")
        return self._compress(self._delta_byteplane_encode(arr.reshape(-1, n_ch), 4))

    def decode_f32(self, comp: bytes, n_frames: int, n_ch: int) -> bytes:
        bp = self._decompress(comp, n_frames * n_ch * 4)
        return self._delta_byteplane_decode(bp, n_frames, n_ch, np.dtype(np.uint32), 4)


__all__ = [
    "BitmapRankSelect",
    "CRTNTTConvolver",
    "EliasFano",
    "FreivaldsResult",
    "FreivaldsVerifier",
    "LSDRadixSorter",
    "LandauUnitaryReconstructor",
    "NTT_G",
    "NTT_MODULUS_PRODUCT",
    "NTT_P1",
    "NTT_P2",
    "NTT_P3",
    "SparseCSRDispatcher",
    "StructuredTelemetryCodec",
]
