"""Zero-copy ctypes FFI bindings to koliti_nexus.dll (C++20 AVX2+FMA) + ZEXP-SM Cold Codec."""
from __future__ import annotations

import ctypes
import os
import struct
import threading
import zlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
import zstandard as zstd

NEXUS_MODE_X4 = 4
NEXUS_MODE_X6 = 6
NEXUS_MODE_X8 = 8
NEXUS_MODE_X12 = 12

_DLL_DEFAULT = str(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "bin", "koliti_nexus.dll")
)
_LIB: Optional[ctypes.CDLL] = None


class NexusMatrixStatsC(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("raw_bf16_bytes", ctypes.c_uint64),
        ("plane_a_bytes", ctypes.c_uint64),
        ("plane_b_low_bytes", ctypes.c_uint64),
        ("plane_b_esc_bytes", ctypes.c_uint64),
        ("total_exact_bytes", ctypes.c_uint64),
        ("num_escapes", ctypes.c_uint64),
        ("core_bpw", ctypes.c_double),
        ("total_bpw", ctypes.c_double),
        ("core_w_cos", ctypes.c_double),
    ]


class NexusHeadStatsC(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("survivors", ctypes.c_uint32),
        ("topk", ctypes.c_uint32),
        ("pruned_pct", ctypes.c_double),
        ("stage1_ms", ctypes.c_double),
        ("stage2_ms", ctypes.c_double),
    ]


def load_nexus_dll(dll_path: str = _DLL_DEFAULT) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not os.path.exists(dll_path):
        raise FileNotFoundError(f"koliti_nexus.dll not found at {dll_path}; run build_nexus.bat first.")
    lib = ctypes.CDLL(dll_path)

    lib.nexus_set_num_threads.argtypes = [ctypes.c_int32]
    lib.nexus_set_num_threads.restype = None
    lib.nexus_get_num_threads.argtypes = []
    lib.nexus_get_num_threads.restype = ctypes.c_int32
    lib.nexus_has_avx2.argtypes = []
    lib.nexus_has_avx2.restype = ctypes.c_int32
    lib.nexus_isa_name.argtypes = []
    lib.nexus_isa_name.restype = ctypes.c_char_p

    lib.nexus_attn_cert_prune_pages_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p
    ]
    lib.nexus_attn_cert_prune_pages_f32.restype = ctypes.c_int32

    lib.nexus_matrix_encode_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32
    ]
    lib.nexus_matrix_encode_bf16.restype = ctypes.c_void_p

    lib.nexus_matrix_serialized_size.argtypes = [ctypes.c_void_p]
    lib.nexus_matrix_serialized_size.restype = ctypes.c_uint64

    lib.nexus_matrix_serialize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.nexus_matrix_serialize.restype = ctypes.c_int32

    lib.nexus_matrix_deserialize.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nexus_matrix_deserialize.restype = ctypes.c_void_p

    lib.nexus_matrix_free.argtypes = [ctypes.c_void_p]
    lib.nexus_matrix_free.restype = None

    lib.nexus_matrix_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(NexusMatrixStatsC)]
    lib.nexus_matrix_get_stats.restype = None

    lib.nexus_matrix_decode_exact_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nexus_matrix_decode_exact_bf16.restype = ctypes.c_int32

    lib.nexus_matrix_decode_core_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nexus_matrix_decode_core_f32.restype = ctypes.c_int32

    lib.nexus_gemm_exact_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    lib.nexus_gemm_exact_f32.restype = ctypes.c_int32

    lib.nexus_gemm_core_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    lib.nexus_gemm_core_f32.restype = ctypes.c_int32

    lib.nexus_gemm_raw_bf16_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32
    ]
    lib.nexus_gemm_raw_bf16_f32.restype = ctypes.c_int32

    lib.nexus_head_certified_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NexusHeadStatsC)
    ]
    lib.nexus_head_certified_topk.restype = ctypes.c_int32

    lib.nexus_eval_rows_exact_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_eval_rows_exact_f32.restype = ctypes.c_int32

    lib.nexus_head_stage1_bounds_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.nexus_head_stage1_bounds_f32.restype = ctypes.c_int32

    lib.nexus_kv_compact_inplace.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32
    ]
    lib.nexus_kv_compact_inplace.restype = ctypes.c_int32

    if hasattr(lib, "nexus_zexp_split_bf16"):
        lib.nexus_zexp_split_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p
        ]
        lib.nexus_zexp_split_bf16.restype = ctypes.c_int32
        lib.nexus_zexp_merge_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p
        ]
        lib.nexus_zexp_merge_bf16.restype = ctypes.c_int32

    if hasattr(lib, "nexus_rans_lohi_encode_bf16"):
        lib.nexus_rans_lohi_encode_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64
        ]
        lib.nexus_rans_lohi_encode_bf16.restype = ctypes.c_int64
        lib.nexus_rans_lohi_decode_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
        ]
        lib.nexus_rans_lohi_decode_bf16.restype = ctypes.c_int32

    lib.nexus_swiglu_exact_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_int32
    ]
    lib.nexus_swiglu_exact_f32.restype = ctypes.c_int32

    _LIB = lib
    return lib


@dataclass(slots=True)
class MatrixStats:
    rows: int
    cols: int
    mode: int
    raw_bf16_bytes: int
    plane_a_bytes: int
    plane_b_low_bytes: int
    plane_b_esc_bytes: int
    total_exact_bytes: int
    num_escapes: int
    core_bpw: float
    total_bpw: float
    core_w_cos: float


class NexusMatrix:
    """RAII wrapper around a C++20 BF16-XPLANE matrix handle."""

    def __init__(self, handle: int, rows: int, cols: int, mode: int, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self.rows = rows
        self.cols = cols
        self.mode = mode
        self._lib = lib

    @classmethod
    def from_bf16_u16(
        cls,
        w_u16: np.ndarray,
        mode: int = NEXUS_MODE_X8,
        compute_row_res_l2: bool = False,
    ) -> NexusMatrix:
        lib = load_nexus_dll()
        arr = np.ascontiguousarray(w_u16, dtype=np.uint16)
        assert arr.ndim == 2, f"Expected 2D matrix, got shape {arr.shape}"
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        h = lib.nexus_matrix_encode_bf16(arr.ctypes.data, rows, cols, int(mode), 1 if compute_row_res_l2 else 0)
        if not h:
            raise RuntimeError(f"nexus_matrix_encode_bf16 failed for shape=({rows},{cols}) mode={mode}")
        return cls(h, rows, cols, mode, lib)

    @classmethod
    def from_bytes(cls, blob: bytes | bytearray | memoryview) -> NexusMatrix:
        lib = load_nexus_dll()
        buf = np.frombuffer(blob, dtype=np.uint8)
        h = lib.nexus_matrix_deserialize(buf.ctypes.data, int(buf.size))
        if not h:
            raise ValueError("nexus_matrix_deserialize failed (bad magic or CRC32 mismatch)")
        st = NexusMatrixStatsC()
        lib.nexus_matrix_get_stats(h, ctypes.byref(st))
        return cls(h, int(st.rows), int(st.cols), int(st.mode), lib)

    def to_bytes(self) -> bytes:
        sz = int(self._lib.nexus_matrix_serialized_size(self._handle))
        out = np.empty(sz, dtype=np.uint8)
        rc = self._lib.nexus_matrix_serialize(self._handle, out.ctypes.data, sz)
        if rc != 0:
            raise RuntimeError(f"nexus_matrix_serialize failed rc={rc}")
        return out.tobytes()

    def stats(self) -> MatrixStats:
        st = NexusMatrixStatsC()
        self._lib.nexus_matrix_get_stats(self._handle, ctypes.byref(st))
        return MatrixStats(
            rows=int(st.rows),
            cols=int(st.cols),
            mode=int(st.mode),
            raw_bf16_bytes=int(st.raw_bf16_bytes),
            plane_a_bytes=int(st.plane_a_bytes),
            plane_b_low_bytes=int(st.plane_b_low_bytes),
            plane_b_esc_bytes=int(st.plane_b_esc_bytes),
            total_exact_bytes=int(st.total_exact_bytes),
            num_escapes=int(st.num_escapes),
            core_bpw=float(st.core_bpw),
            total_bpw=float(st.total_bpw),
            core_w_cos=float(st.core_w_cos),
        )

    def decode_exact_bf16(self) -> np.ndarray:
        out = np.empty((self.rows, self.cols), dtype=np.uint16)
        rc = self._lib.nexus_matrix_decode_exact_bf16(self._handle, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"decode_exact_bf16 failed rc={rc}")
        return out

    def decode_core_f32(self) -> np.ndarray:
        out = np.empty((self.rows, self.cols), dtype=np.float32)
        rc = self._lib.nexus_matrix_decode_core_f32(self._handle, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"decode_core_f32 failed rc={rc}")
        return out

    def gemm_exact(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        assert x2.shape[1] == self.cols, f"Shape mismatch: X={x2.shape}, W=({self.rows},{self.cols})"
        y = np.empty((M, self.rows), dtype=np.float32)
        rc = self._lib.nexus_gemm_exact_f32(self._handle, x2.ctypes.data, y.ctypes.data, M)
        if rc != 0:
            raise RuntimeError(f"nexus_gemm_exact_f32 failed rc={rc}")
        return y[0] if is_1d else y

    def gemm_core(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        assert x2.shape[1] == self.cols
        y = np.empty((M, self.rows), dtype=np.float32)
        rc = self._lib.nexus_gemm_core_f32(self._handle, x2.ctypes.data, y.ctypes.data, M)
        if rc != 0:
            raise RuntimeError(f"nexus_gemm_core_f32 failed rc={rc}")
        return y[0] if is_1d else y

    def certified_head_topk(self, x_f32: np.ndarray, topk: int = 16) -> tuple[np.ndarray, np.ndarray, dict]:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        idx = np.empty((M, topk), dtype=np.int32)
        logits = np.empty((M, topk), dtype=np.float32)
        hst = NexusHeadStatsC()
        rc = self._lib.nexus_head_certified_topk(
            self._handle, x2.ctypes.data, M, int(topk), idx.ctypes.data, logits.ctypes.data, ctypes.byref(hst)
        )
        if rc != 0:
            raise RuntimeError(f"nexus_head_certified_topk failed rc={rc}")
        info = {
            "vocab_size": int(hst.vocab_size),
            "survivors": int(hst.survivors),
            "topk": int(hst.topk),
            "pruned_pct": float(hst.pruned_pct),
            "stage1_ms": float(hst.stage1_ms),
            "stage2_ms": float(hst.stage2_ms),
        }
        return (idx[0], logits[0], info) if is_1d else (idx, logits, info)

    def head_stage1_bounds(self, x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        yc = np.empty((M, self.rows), dtype=np.float32)
        ub = np.empty((M, self.rows), dtype=np.float32)
        rc = self._lib.nexus_head_stage1_bounds_f32(self._handle, x2.ctypes.data, M, yc.ctypes.data, ub.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"nexus_head_stage1_bounds_f32 failed rc={rc}")
        return (yc[0], ub[0]) if is_1d else (yc, ub)

    def eval_rows_exact(self, x_f32_1d: np.ndarray, row_indices: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32_1d, dtype=np.float32).ravel()
        idx = np.ascontiguousarray(row_indices, dtype=np.uint32).ravel()
        out = np.empty(idx.size, dtype=np.float32)
        if idx.size == 0:
            return out
        rc = self._lib.nexus_eval_rows_exact_f32(self._handle, x.ctypes.data, idx.ctypes.data, int(idx.size), out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"nexus_eval_rows_exact_f32 failed rc={rc}")
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nexus_matrix_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()


def get_isa_name() -> str:
    lib = load_nexus_dll()
    return lib.nexus_isa_name().decode("utf-8")


def attn_cert_prune_pages(
    q_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    *,
    page_size: int = 64,
    eps_mass: float = 1e-4,
) -> np.ndarray:
    """Certified Exact Bounding-Sphere + Jensen's Inequality KV-Page Pruning (C++20 AVX2)."""
    lib = load_nexus_dll()
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel()
    num_pages, head_dim = int(km.shape[0]), int(km.shape[1])
    assert q.size == head_dim and rp.size == num_pages
    out_keep = np.empty(num_pages, dtype=np.uint32)
    inv_sqrt_d = float(1.0 / np.sqrt(head_dim))
    kept = int(
        lib.nexus_attn_cert_prune_pages_f32(
            q.ctypes.data, km.ctypes.data, rp.ctypes.data,
            num_pages, head_dim, int(page_size),
            inv_sqrt_d, float(eps_mass), out_keep.ctypes.data,
        )
    )
    if kept < 0:
        raise RuntimeError(f"nexus_attn_cert_prune_pages_f32 failed rc={kept}")
    return out_keep[:kept].copy()


def gemm_raw_bf16(w_bf16_u16: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    lib = load_nexus_dll()
    w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x
    M = int(x2.shape[0])
    rows, cols = int(w.shape[0]), int(w.shape[1])
    y = np.empty((M, rows), dtype=np.float32)
    rc = lib.nexus_gemm_raw_bf16_f32(w.ctypes.data, rows, cols, x2.ctypes.data, y.ctypes.data, M)
    if rc != 0:
        raise RuntimeError(f"nexus_gemm_raw_bf16_f32 failed rc={rc}")
    return y[0] if is_1d else y


def swiglu_exact(
    w_gate: NexusMatrix,
    w_up: NexusMatrix,
    w_down: NexusMatrix,
    x_f32: np.ndarray,
    weights: np.ndarray | None = None,
    out_accum: np.ndarray | None = None,
) -> np.ndarray:
    lib = load_nexus_dll()
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x
    M = int(x2.shape[0])
    H = w_down.rows
    if out_accum is not None:
        y = out_accum
        accum_flag = 1
    else:
        y = np.zeros((M, H), dtype=np.float32)
        accum_flag = 0
    w_ptr = 0
    w_arr = None
    if weights is not None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float32)
        w_ptr = w_arr.ctypes.data
    rc = lib.nexus_swiglu_exact_f32(
        w_gate._handle, w_up._handle, w_down._handle,
        x2.ctypes.data, y.ctypes.data, M, w_ptr, accum_flag
    )
    if rc != 0:
        raise RuntimeError(f"nexus_swiglu_exact_f32 failed rc={rc}")
    return y[0] if is_1d else y


# ---------------------------------------------------------------------------
# Cold-Tier ZEXP-SM Lossless Codec (~10.87 bpw, 100% bit-exact BF16, thread-safe!)
# ---------------------------------------------------------------------------
_ZEXP_HDR = struct.Struct("<4sIIIIII")  # magic="ZXSM", rows, cols, z_exp_len, sm_len, crc32, reserved
_ZSTD_TLS = threading.local()


def _get_zstd_c() -> zstd.ZstdCompressor:
    c = getattr(_ZSTD_TLS, "c", None)
    if c is None:
        c = zstd.ZstdCompressor(level=1)
        _ZSTD_TLS.c = c
    return c


def _get_zstd_d() -> zstd.ZstdDecompressor:
    d = getattr(_ZSTD_TLS, "d", None)
    if d is None:
        d = zstd.ZstdDecompressor()
        _ZSTD_TLS.d = d
    return d


def zexp_sm_encode(w_bf16_u16: np.ndarray) -> bytes:
    """Encode BF16 uint16[R, C] into Cold-Tier ZEXP-SM (~10.9 bpw, bit-exact, AVX2-accelerated)."""
    arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    rows, cols = (arr.shape[0], arr.shape[1]) if arr.ndim == 2 else (1, arr.size)
    count = int(rows) * int(cols)
    flat = arr.ravel()
    lib = None
    try:
        lib = load_nexus_dll()
    except Exception:
        lib = None
    if lib is not None and hasattr(lib, "nexus_zexp_split_bf16"):
        exp_buf = np.empty(count, dtype=np.uint8)
        sm_buf = np.empty(count, dtype=np.uint8)
        rc = lib.nexus_zexp_split_bf16(flat.ctypes.data, count, exp_buf.ctypes.data, sm_buf.ctypes.data)
        if rc == 0:
            z_exp = _get_zstd_c().compress(memoryview(exp_buf))
            sm_b = sm_buf.tobytes()
            payload = z_exp + sm_b
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            hdr = _ZEXP_HDR.pack(b"ZXSM", int(rows), int(cols), len(z_exp), len(sm_b), crc, 0)
            return hdr + payload
    exp_b = ((flat >> 7) & 0xFF).astype(np.uint8).tobytes()
    sm_b = (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.uint8).tobytes()
    z_exp = _get_zstd_c().compress(exp_b)
    payload = z_exp + sm_b
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = _ZEXP_HDR.pack(b"ZXSM", int(rows), int(cols), len(z_exp), len(sm_b), crc, 0)
    return hdr + payload


def zexp_sm_decode(blob: bytes | memoryview) -> np.ndarray:
    """Bit-exact decode ZEXP-SM back into BF16 uint16[R, C] (AVX2-accelerated)."""
    magic, rows, cols, z_len, sm_len, crc_exp, _ = _ZEXP_HDR.unpack_from(blob, 0)
    if magic != b"ZXSM":
        raise ValueError(f"Bad ZEXP-SM magic {magic!r}")
    off = _ZEXP_HDR.size
    payload = blob[off : off + z_len + sm_len]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("ZEXP-SM CRC32 mismatch")
    count = int(rows) * int(cols)
    exp_raw = _get_zstd_d().decompress(payload[:z_len], max_output_size=count)
    sm_slice = payload[z_len : z_len + sm_len]
    lib = None
    try:
        lib = load_nexus_dll()
    except Exception:
        lib = None
    if lib is not None and hasattr(lib, "nexus_zexp_merge_bf16"):
        e_u8 = np.frombuffer(exp_raw, dtype=np.uint8)
        s_u8 = np.frombuffer(sm_slice, dtype=np.uint8)
        out_u16 = np.empty(count, dtype=np.uint16)
        rc = lib.nexus_zexp_merge_bf16(e_u8.ctypes.data, s_u8.ctypes.data, count, out_u16.ctypes.data)
        if rc == 0:
            return out_u16.reshape(rows, cols)
    e = np.frombuffer(exp_raw, dtype=np.uint8).astype(np.uint16)
    sm = np.frombuffer(sm_slice, dtype=np.uint8).astype(np.uint16)
    u16 = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
    return u16.reshape(rows, cols)


def rans_lohi_encode(w_bf16_u16: np.ndarray) -> bytes | None:
    """Multi-threaded C++20 4-way interleaved conditional rANS(lo|hi) encoder ("NXAR").

    Returns compressed bytes on success, or None if incompressible (caller should RAW_BYPASS)
    or if native DLL is unavailable. Guarantees memcmp == 0 across all 65,536 BF16 patterns!
    """
    lib = load_nexus_dll()
    if not hasattr(lib, "nexus_rans_lohi_encode_bf16"):
        return None
    arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    count = int(arr.size)
    if count == 0:
        return None
    out_cap = int(count * 2 + 65536)
    out_buf = np.empty(out_cap, dtype=np.uint8)
    n_bytes = int(lib.nexus_rans_lohi_encode_bf16(arr.ctypes.data, count, out_buf.ctypes.data, out_cap))
    if n_bytes == 0:
        return None  # incompressible
    if n_bytes < 0:
        raise RuntimeError(f"nexus_rans_lohi_encode_bf16 failed rc={n_bytes}")
    return out_buf[:n_bytes].tobytes()


def rans_lohi_decode(blob: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Bit-exact decode NXAR conditional rANS(lo|hi) back into BF16 uint16[R, C]."""
    lib = load_nexus_dll()
    if not hasattr(lib, "nexus_rans_lohi_decode_bf16"):
        raise RuntimeError("Native DLL lacks nexus_rans_lohi_decode_bf16; rebuild koliti_nexus.dll")
    b_arr = np.frombuffer(blob, dtype=np.uint8)
    count = int(rows) * int(cols)
    out_u16 = np.empty(count, dtype=np.uint16)
    got_cnt = ctypes.c_uint64(0)
    rc = int(lib.nexus_rans_lohi_decode_bf16(
        b_arr.ctypes.data, int(b_arr.size), out_u16.ctypes.data, count, ctypes.byref(got_cnt)
    ))
    if rc != 0 or int(got_cnt.value) != count:
        raise RuntimeError(f"nexus_rans_lohi_decode_bf16 failed rc={rc} got={got_cnt.value} expected={count}")
    return out_u16.reshape(rows, cols)
