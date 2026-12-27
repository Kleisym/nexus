"""Zero-copy ctypes FFI bindings for NEXUS v25.0 OMNI-CORE native libraries.

Locates `nexus_core` and `nexus_cloud` shared libraries dynamically across:
  - `NEXUS_LIB_PATH` / `NEXUS_CLOUD_LIB_PATH` environment variables
  - `<repo>/native/build`, `<repo>/omni_cloud/build`, `<repo>/build` (incl. Release/Debug)
  - `<repo>/native/bin` and this package directory (`nexus/`)

Missing native binaries NEVER raise on import: check `native_available` and
`cloud_available`, and all high-level helpers provide exact pure-NumPy fallbacks.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

# BF16 progressive lossless modes
NEXUS_MODE_X4 = 4
NEXUS_MODE_X6 = 6
NEXUS_MODE_X8 = 8
NEXUS_MODE_X12 = 12

# GGML quantization type IDs
NEXUS_QTYPE_Q4_0 = 2
NEXUS_QTYPE_Q8_0 = 8
NEXUS_QTYPE_Q4_K = 12
NEXUS_QTYPE_IQ4_XS = 23

# Quantization block geometry: (block_elems, block_bytes)
_QUANT_GEOM: dict[int, tuple[int, int]] = {
    NEXUS_QTYPE_Q4_0: (32, 18),
    NEXUS_QTYPE_Q8_0: (32, 34),
    NEXUS_QTYPE_Q4_K: (256, 144),
    NEXUS_QTYPE_IQ4_XS: (256, 136),
}

_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_CORE_LIB: Optional[ctypes.CDLL] = None
_CORE_LIB_PATH: Optional[str] = None
_CLOUD_LIB: Optional[ctypes.CDLL] = None
_CLOUD_LIB_PATH: Optional[str] = None

native_available: bool = False
cloud_available: bool = False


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


@dataclass(slots=True)
class MatrixStats:
    rows: int
    cols: int
    mode: int
    group_size: int
    raw_bf16_bytes: int
    plane_a_bytes: int
    plane_b_low_bytes: int
    plane_b_esc_bytes: int
    total_exact_bytes: int
    num_escapes: int
    core_bpw: float
    total_bpw: float
    core_w_cos: float


# ---------------------------------------------------------------------------
# Portable BF16 <-> FP32 conversion helpers (round-to-nearest-even)
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 (or float-convertible) array to IEEE-754 BF16 uint16 (RNE)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    # Preserve NaNs by avoiding overflow into infinity on quiet/signaling NaN payloads.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return out


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact zero-loss widening of IEEE-754 BF16 uint16 to float32."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _pad_cols(arr: np.ndarray, align: int) -> tuple[np.ndarray, int, int]:
    """Pad trailing dimension of a 2D array with zeros to a multiple of `align`."""
    cols = int(arr.shape[-1])
    if align <= 1 or (cols % align) == 0:
        return np.ascontiguousarray(arr), cols, cols
    padded = ((cols + align - 1) // align) * align
    pad_w = padded - cols
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_w)]
    return np.ascontiguousarray(np.pad(arr, pad_spec, mode="constant")), cols, padded


# ---------------------------------------------------------------------------
# Dynamic shared library discovery
# ---------------------------------------------------------------------------
def _lib_filenames(stem: str) -> list[str]:
    if os.name == "nt":
        return [f"{stem}.dll", f"lib{stem}.dll"]
    if platform.system() == "Darwin":
        return [f"lib{stem}.dylib", f"{stem}.dylib", f"lib{stem}.so"]
    return [f"lib{stem}.so", f"{stem}.so"]


def _search_dirs() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    dirs: list[Path] = []
    env_lib = os.environ.get("NEXUS_LIB_PATH", "").strip()
    if env_lib:
        p = Path(env_lib)
        dirs.append(p.parent if p.is_file() else p)
    for rel in (
        Path("native/build"),
        Path("native/build/Release"),
        Path("native/build/Debug"),
        Path("native/bin"),
        Path("omni_cloud/build"),
        Path("omni_cloud/build/Release"),
        Path("omni_cloud/build/Debug"),
        Path("build"),
        Path("build/Release"),
        Path("build/Debug"),
    ):
        dirs.append(repo_root / rel)
    dirs.append(pkg_dir)
    return dirs


def _find_library(stem: str, explicit_path: Optional[str] = None, env_var: str = "") -> Optional[str]:
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            vp = Path(val)
            if vp.is_file():
                candidates.append(vp)
            elif vp.is_dir():
                for fn in _lib_filenames(stem):
                    candidates.append(vp / fn)
    env_generic = os.environ.get("NEXUS_LIB_PATH", "").strip()
    if env_generic:
        gp = Path(env_generic)
        if gp.is_file() and stem in gp.name.lower():
            candidates.append(gp)
    for d in _search_dirs():
        for fn in _lib_filenames(stem):
            candidates.append(d / fn)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _bind_opt(lib: ctypes.CDLL, name: str, argtypes: list, restype) -> bool:
    fn = getattr(lib, name, None)
    if fn is None:
        return False
    fn.argtypes = argtypes
    fn.restype = restype
    return True


def _bind_core_symbols(lib: ctypes.CDLL) -> None:
    _bind_opt(lib, "nexus_set_num_threads", [ctypes.c_int32], None)
    _bind_opt(lib, "nexus_get_num_threads", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_has_avx2", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_has_neon", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_has_dotprod", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_isa_name", [], ctypes.c_char_p)

    _bind_opt(
        lib,
        "nexus_attn_cert_prune_pages_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )

    _bind_opt(
        lib,
        "nexus_matrix_encode_bf16",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_matrix_serialized_size", [ctypes.c_void_p], ctypes.c_uint64)
    _bind_opt(lib, "nexus_matrix_serialize", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int32)
    _bind_opt(lib, "nexus_matrix_deserialize", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_void_p)
    _bind_opt(lib, "nexus_matrix_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_matrix_get_stats", [ctypes.c_void_p, ctypes.POINTER(NexusMatrixStatsC)], None)
    _bind_opt(lib, "nexus_matrix_decode_exact_bf16", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(lib, "nexus_matrix_decode_core_f32", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int32)

    _bind_opt(
        lib,
        "nexus_gemm_exact_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gemm_core_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_eval_rows_exact_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_head_stage1_bounds_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gemm_raw_bf16_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_head_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(NexusHeadStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_swiglu_exact_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_compact_inplace",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )

    # Quantized GGML kernels (v25)
    _bind_opt(lib, "nexus_quant_row_bytes", [ctypes.c_int32, ctypes.c_uint32], ctypes.c_uint64)
    _bind_opt(
        lib,
        "nexus_quant_pack_f32",
        [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_dequant_f32",
        [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_gemm_f32",
        [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )

    # Activation-sparse SwiGLU FFN kernels (v25)
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )


def _bind_cloud_symbols(lib: ctypes.CDLL) -> None:
    _bind_opt(lib, "nexus_cloud_create", [ctypes.c_char_p, ctypes.c_uint32], ctypes.c_void_p)
    _bind_opt(lib, "nexus_cloud_destroy", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_cloud_workers_alive", [ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_cloud_put_tensor_bf16",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_put_tensor_omni_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_put_tensor_nx12",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_put_tensor_quant",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_linear_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_linear_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_linear_quant_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_linear_bf16_io",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_set_bias_f32",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_cloud_stats_json", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int32)
    _bind_opt(lib, "nexus_cloud_get_omni_stats", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int32)
    _bind_opt(lib, "nexus_gpu_get_info", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int32)


def load_core_lib(lib_path: Optional[str] = None, force: bool = False) -> Optional[ctypes.CDLL]:
    """Load `nexus_core` shared library if present; returns None without raising."""
    global _CORE_LIB, _CORE_LIB_PATH, native_available
    if _CORE_LIB is not None and not force and lib_path is None:
        return _CORE_LIB
    path = _find_library("nexus_core", explicit_path=lib_path, env_var="NEXUS_CORE_LIB")
    if path is None:
        if force or lib_path is not None:
            native_available = False
        return None
    try:
        lib = ctypes.CDLL(path)
        _bind_core_symbols(lib)
    except OSError:
        return None
    _CORE_LIB = lib
    _CORE_LIB_PATH = path
    native_available = True
    return lib


def load_cloud_lib(lib_path: Optional[str] = None, force: bool = False) -> Optional[ctypes.CDLL]:
    """Load `nexus_cloud` shared library if present; returns None without raising."""
    global _CLOUD_LIB, _CLOUD_LIB_PATH, cloud_available
    if _CLOUD_LIB is not None and not force and lib_path is None:
        return _CLOUD_LIB
    path = _find_library("nexus_cloud", explicit_path=lib_path, env_var="NEXUS_CLOUD_LIB")
    if path is None:
        if force or lib_path is not None:
            cloud_available = False
        return None
    try:
        lib = ctypes.CDLL(path)
        _bind_cloud_symbols(lib)
    except OSError:
        return None
    _CLOUD_LIB = lib
    _CLOUD_LIB_PATH = path
    cloud_available = True
    return lib


# Probe once on module import (never raises when libraries are not yet built)
load_core_lib()
load_cloud_lib()


def core_lib_path() -> Optional[str]:
    return _CORE_LIB_PATH


def cloud_lib_path() -> Optional[str]:
    return _CLOUD_LIB_PATH


def set_num_threads(n_threads: int) -> None:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_set_num_threads"):
        lib.nexus_set_num_threads(int(n_threads))


def get_num_threads() -> int:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_get_num_threads"):
        return int(lib.nexus_get_num_threads())
    return max(1, os.cpu_count() or 1)


def has_avx2() -> bool:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_has_avx2"):
        return bool(lib.nexus_has_avx2())
    return False


def has_neon() -> bool:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_has_neon"):
        return bool(lib.nexus_has_neon())
    return False


def has_dotprod() -> bool:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_has_dotprod"):
        return bool(lib.nexus_has_dotprod())
    return False


def isa_name() -> str:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_isa_name"):
        raw = lib.nexus_isa_name()
        if raw:
            return raw.decode("utf-8", errors="replace")
    return "Portable-Scalar"


# ---------------------------------------------------------------------------
# Pure-NumPy GGML quantization fallback (exact layout match with C++ kernels)
# ---------------------------------------------------------------------------
def quant_row_bytes(qtype: int, cols: int) -> int:
    """Return packed byte size of one row of `cols` elements for `qtype`."""
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_quant_row_bytes"):
        return int(lib.nexus_quant_row_bytes(int(qtype), int(cols)))
    if qtype not in _QUANT_GEOM:
        raise ValueError(f"Unsupported qtype={qtype}")
    blk_elems, blk_bytes = _QUANT_GEOM[qtype]
    if cols % blk_elems != 0:
        raise ValueError(f"cols={cols} must be a multiple of block size {blk_elems} for qtype={qtype}")
    return (cols // blk_elems) * blk_bytes


def _pack_q4_0_np(w_f32: np.ndarray) -> bytes:
    rows, cols = w_f32.shape
    blocks = w_f32.reshape(rows * (cols // 32), 32)
    idx_max = np.argmax(np.abs(blocks), axis=1)
    max_val = blocks[np.arange(blocks.shape[0]), idx_max]
    d = (max_val / np.float32(-8.0)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=(d != 0.0))
    q = np.clip(np.trunc(blocks * inv_d[:, None] + np.float32(8.5)), 0, 15).astype(np.uint8)
    qs = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)
    d_bytes = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, qs], axis=1).tobytes()


def _dequant_q4_0_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    n_blk = rows * (cols // 32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 18).reshape(n_blk, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blk, 1]
    qs = raw[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - np.float32(8.0)
    hi = (qs >> 4).astype(np.float32) - np.float32(8.0)
    vals = np.concatenate([lo, hi], axis=1) * d
    return vals.reshape(rows, cols)


def _pack_q8_0_np(w_f32: np.ndarray) -> bytes:
    rows, cols = w_f32.shape
    blocks = w_f32.reshape(rows * (cols // 32), 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=(d != 0.0))
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8).view(np.uint8)
    d_bytes = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, qs], axis=1).tobytes()


def _dequant_q8_0_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    n_blk = rows * (cols // 32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 34).reshape(n_blk, 34)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, cols)


def _pack_q4_k_np(w_f32: np.ndarray) -> bytes:
    """GGML Q4_K (256 elements / 144 bytes: fp16 d, fp16 dmin, 12B scales, 128B qs)."""
    rows, cols = w_f32.shape
    n_blk = rows * (cols // 256)
    blocks = w_f32.reshape(n_blk, 8, 32)
    sub_min = np.minimum(np.min(blocks, axis=2), np.float32(0.0))
    sub_max = np.max(blocks, axis=2)
    sub_range = sub_max - sub_min
    sub_scale = sub_range / np.float32(15.0)
    sub_m = -sub_min

    d_super = (np.max(sub_scale, axis=1) / np.float32(63.0)).astype(np.float32)
    dm_super = (np.max(sub_m, axis=1) / np.float32(63.0)).astype(np.float32)
    sc = np.where(
        d_super[:, None] > 0.0,
        np.clip(np.rint(sub_scale / np.maximum(d_super[:, None], np.float32(1e-30))), 0, 63),
        0,
    ).astype(np.uint8)
    mn = np.where(
        dm_super[:, None] > 0.0,
        np.clip(np.rint(sub_m / np.maximum(dm_super[:, None], np.float32(1e-30))), 0, 63),
        0,
    ).astype(np.uint8)

    d_f16 = d_super.astype(np.float16).astype(np.float32)
    dm_f16 = dm_super.astype(np.float16).astype(np.float32)
    eff_d = d_f16[:, None] * sc.astype(np.float32)
    eff_m = dm_f16[:, None] * mn.astype(np.float32)
    inv_eff_d = np.divide(np.float32(1.0), eff_d, out=np.zeros_like(eff_d), where=(eff_d > 0.0))
    q = np.clip(np.rint((blocks + eff_m[:, :, None]) * inv_eff_d[:, :, None]), 0, 15).astype(np.uint8)

    # Pack 12-byte scales/mins (standard GGML Q4_K layout)
    scales12 = np.zeros((n_blk, 12), dtype=np.uint8)
    scales12[:, 0:4] = sc[:, 0:4]
    scales12[:, 4:8] = mn[:, 0:4]
    scales12[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    scales12[:, 0:4] |= ((sc[:, 4:8] >> 4) & 0x03) << 6
    scales12[:, 4:8] |= ((mn[:, 4:8] >> 4) & 0x03) << 6

    # Pack 128-byte qs: 4 pairs of 32 elements (low nibble even sub-block, high nibble odd sub-block)
    q_pairs = q.reshape(n_blk, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(n_blk, 128)
    d_b = d_super.astype(np.float16).view(np.uint8).reshape(n_blk, 2)
    dm_b = dm_super.astype(np.float16).view(np.uint8).reshape(n_blk, 2)
    return np.concatenate([d_b, dm_b, scales12, qs], axis=1).tobytes()


def _dequant_q4_k_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    n_blk = rows * (cols // 256)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 144).reshape(n_blk, 144)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float32)
    s = raw[:, 4:16]
    qs = raw[:, 16:144].reshape(n_blk, 4, 32)

    sc = np.empty((n_blk, 8), dtype=np.float32)
    mn = np.empty((n_blk, 8), dtype=np.float32)
    sc[:, 0:4] = (s[:, 0:4] & 63).astype(np.float32)
    mn[:, 0:4] = (s[:, 4:8] & 63).astype(np.float32)
    sc[:, 4:8] = ((s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)).astype(np.float32)

    out = np.empty((n_blk, 4, 2, 32), dtype=np.float32)
    for g in range(4):
        d1 = (d * sc[:, 2 * g : 2 * g + 1])
        m1 = (dmin * mn[:, 2 * g : 2 * g + 1])
        d2 = (d * sc[:, 2 * g + 1 : 2 * g + 2])
        m2 = (dmin * mn[:, 2 * g + 1 : 2 * g + 2])
        out[:, g, 0, :] = d1 * (qs[:, g, :] & 0x0F).astype(np.float32) - m1
        out[:, g, 1, :] = d2 * (qs[:, g, :] >> 4).astype(np.float32) - m2
    return out.reshape(rows, cols)


def _pack_iq4_xs_np(w_f32: np.ndarray) -> bytes:
    """GGML IQ4_XS (256 elements / 136 bytes: fp16 d, uint16 scales_h, 4B scales_l, 128B qs)."""
    rows, cols = w_f32.shape
    n_blk = rows * (cols // 256)
    blocks = w_f32.reshape(n_blk, 8, 32)
    # Use non-linear 16-entry LUT; per-sub-block scale = amax / 127.
    sub_amax = np.max(np.abs(blocks), axis=2)
    sub_sc = sub_amax / np.float32(127.0)
    d_super = (np.max(sub_sc, axis=1) / np.float32(31.0)).astype(np.float32)
    d_f16 = d_super.astype(np.float16).astype(np.float32)
    # Signed 6-bit integer scale offset by +32 in [0..63]
    ls = np.where(
        d_f16[:, None] > 0.0,
        np.clip(np.rint(sub_sc / np.maximum(d_f16[:, None], np.float32(1e-30))) + 32.0, 32.0, 63.0),
        32.0,
    ).astype(np.uint8)

    eff_dl = d_f16[:, None] * (ls.astype(np.float32) - np.float32(32.0))
    normed = np.where(
        eff_dl[:, :, None] > 0.0,
        blocks / np.maximum(eff_dl[:, :, None], np.float32(1e-30)),
        np.float32(0.0),
    )
    # Nearest entry in _IQ4_NL_LUT
    idx = np.argmin(np.abs(normed[:, :, :, None] - _IQ4_NL_LUT[None, None, None, :]), axis=-1).astype(np.uint8)
    idx_pairs = idx.reshape(n_blk, 4, 2, 32)
    qs = (idx_pairs[:, :, 0, :] | (idx_pairs[:, :, 1, :] << np.uint8(4))).reshape(n_blk, 128)

    scales_l = np.empty((n_blk, 4), dtype=np.uint8)
    for j in range(4):
        scales_l[:, j] = (ls[:, 2 * j] & 0x0F) | ((ls[:, 2 * j + 1] & 0x0F) << 4)
    scales_h = np.zeros(n_blk, dtype=np.uint16)
    for j in range(8):
        scales_h |= ((ls[:, j] >> 4) & 0x03).astype(np.uint16) << np.uint16(2 * j)

    d_b = d_super.astype(np.float16).view(np.uint8).reshape(n_blk, 2)
    sh_b = scales_h.view(np.uint8).reshape(n_blk, 2)
    return np.concatenate([d_b, sh_b, scales_l, qs], axis=1).tobytes()


def _dequant_iq4_xs_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    n_blk = rows * (cols // 256)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 136).reshape(n_blk, 136)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
    scales_h = raw[:, 2:4].copy().view(np.uint16).reshape(n_blk)
    scales_l = raw[:, 4:8]
    qs = raw[:, 8:136].reshape(n_blk, 4, 32)

    ls = np.empty((n_blk, 8), dtype=np.float32)
    for j in range(8):
        lo = (scales_l[:, j // 2] >> (4 * (j & 1))) & 0x0F
        hi = (scales_h >> np.uint16(2 * j)) & np.uint16(0x03)
        ls[:, j] = (lo.astype(np.int32) | (hi.astype(np.int32) << 4)) - 32

    out = np.empty((n_blk, 4, 2, 32), dtype=np.float32)
    for g in range(4):
        dl1 = d * ls[:, 2 * g : 2 * g + 1]
        dl2 = d * ls[:, 2 * g + 1 : 2 * g + 2]
        out[:, g, 0, :] = dl1 * _IQ4_NL_LUT[qs[:, g, :] & 0x0F]
        out[:, g, 1, :] = dl2 * _IQ4_NL_LUT[qs[:, g, :] >> 4]
    return out.reshape(rows, cols)


def _pack_np(qtype: int, w_f32: np.ndarray) -> bytes:
    if qtype == NEXUS_QTYPE_Q4_0:
        return _pack_q4_0_np(w_f32)
    if qtype == NEXUS_QTYPE_Q8_0:
        return _pack_q8_0_np(w_f32)
    if qtype == NEXUS_QTYPE_Q4_K:
        return _pack_q4_k_np(w_f32)
    if qtype == NEXUS_QTYPE_IQ4_XS:
        return _pack_iq4_xs_np(w_f32)
    raise ValueError(f"Unsupported qtype={qtype}")


def _dequant_np(qtype: int, buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    if qtype == NEXUS_QTYPE_Q4_0:
        return _dequant_q4_0_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_Q8_0:
        return _dequant_q8_0_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_Q4_K:
        return _dequant_q4_k_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_IQ4_XS:
        return _dequant_iq4_xs_np(buf, rows, cols)
    raise ValueError(f"Unsupported qtype={qtype}")


# ---------------------------------------------------------------------------
# RAII Wrapper: BF16 Progressive Lossless Matrix
# ---------------------------------------------------------------------------
class NexusMatrix:
    """RAII wrapper around a native BF16-X{4,6,8,12} handle (with NumPy fallback)."""

    def __init__(
        self,
        handle: int,
        rows: int,
        cols: int,
        mode: int,
        lib: Optional[ctypes.CDLL],
        *,
        fallback_bf16_u16: Optional[np.ndarray] = None,
    ) -> None:
        self._handle = handle
        self.rows = int(rows)
        self.cols = int(cols)
        self.mode = int(mode)
        self._lib = lib
        self._fallback_u16 = fallback_bf16_u16

    @property
    def is_native(self) -> bool:
        return bool(self._handle and self._lib is not None)

    @classmethod
    def from_bf16_u16(
        cls,
        w_u16: np.ndarray,
        mode: int = NEXUS_MODE_X12,
        compute_row_res_l2: bool = False,
    ) -> NexusMatrix:
        arr = np.ascontiguousarray(w_u16, dtype=np.uint16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        lib = load_core_lib()
        if lib is not None and hasattr(lib, "nexus_matrix_encode_bf16"):
            h = lib.nexus_matrix_encode_bf16(
                arr.ctypes.data, rows, cols, int(mode), 1 if compute_row_res_l2 else 0
            )
            if not h:
                raise RuntimeError(
                    f"nexus_matrix_encode_bf16 failed for shape=({rows},{cols}) mode={mode}"
                )
            return cls(int(h), rows, cols, mode, lib)
        return cls(0, rows, cols, mode, None, fallback_bf16_u16=arr.copy())

    @classmethod
    def from_f32(
        cls,
        w_f32: np.ndarray,
        mode: int = NEXUS_MODE_X12,
        compute_row_res_l2: bool = False,
    ) -> NexusMatrix:
        return cls.from_bf16_u16(f32_to_bf16_u16(w_f32), mode=mode, compute_row_res_l2=compute_row_res_l2)

    @classmethod
    def from_bytes(cls, blob: bytes | bytearray | memoryview) -> NexusMatrix:
        lib = load_core_lib()
        if lib is None or not hasattr(lib, "nexus_matrix_deserialize"):
            raise RuntimeError("Native nexus_core library required to deserialize BF16-X matrix")
        buf = np.frombuffer(blob, dtype=np.uint8)
        h = lib.nexus_matrix_deserialize(buf.ctypes.data, int(buf.size))
        if not h:
            raise ValueError("nexus_matrix_deserialize failed (bad header or checksum)")
        st = NexusMatrixStatsC()
        lib.nexus_matrix_get_stats(h, ctypes.byref(st))
        return cls(int(h), int(st.rows), int(st.cols), int(st.mode), lib)

    def to_bytes(self) -> bytes:
        if not self.is_native:
            raise RuntimeError("Native nexus_core library required to serialize BF16-X matrix")
        sz = int(self._lib.nexus_matrix_serialized_size(self._handle))
        out = np.empty(sz, dtype=np.uint8)
        rc = self._lib.nexus_matrix_serialize(self._handle, out.ctypes.data, sz)
        if rc != 0:
            raise RuntimeError(f"nexus_matrix_serialize failed rc={rc}")
        return out.tobytes()

    def stats(self) -> MatrixStats:
        if self.is_native:
            st = NexusMatrixStatsC()
            self._lib.nexus_matrix_get_stats(self._handle, ctypes.byref(st))
            return MatrixStats(
                rows=int(st.rows),
                cols=int(st.cols),
                mode=int(st.mode),
                group_size=int(st.group_size),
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
        raw_b = self.rows * self.cols * 2
        est_exact = int(round(self.rows * self.cols * 1.502))
        return MatrixStats(
            rows=self.rows,
            cols=self.cols,
            mode=self.mode,
            group_size=32,
            raw_bf16_bytes=raw_b,
            plane_a_bytes=self.rows * self.cols,
            plane_b_low_bytes=(self.rows * self.cols) // 2,
            plane_b_esc_bytes=max(0, est_exact - (self.rows * self.cols * 3) // 2),
            total_exact_bytes=raw_b,  # fallback stores raw uint16 BF16 in RAM
            num_escapes=0,
            core_bpw=8.0,
            total_bpw=16.0,
            core_w_cos=1.0,
        )

    def decode_exact_bf16(self) -> np.ndarray:
        if self.is_native:
            out = np.empty((self.rows, self.cols), dtype=np.uint16)
            rc = self._lib.nexus_matrix_decode_exact_bf16(self._handle, out.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"nexus_matrix_decode_exact_bf16 failed rc={rc}")
            return out
        assert self._fallback_u16 is not None
        return self._fallback_u16.copy()

    def decode_core_f32(self) -> np.ndarray:
        if self.is_native:
            out = np.empty((self.rows, self.cols), dtype=np.float32)
            rc = self._lib.nexus_matrix_decode_core_f32(self._handle, out.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"nexus_matrix_decode_core_f32 failed rc={rc}")
            return out
        assert self._fallback_u16 is not None
        return bf16_u16_to_f32(self._fallback_u16)

    def gemm_exact(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        if orig_shape[-1] != self.cols:
            raise ValueError(f"Shape mismatch: X={orig_shape}, W=({self.rows},{self.cols})")
        x2 = x.reshape(-1, self.cols)
        if self.is_native:
            y = np.empty((x2.shape[0], self.rows), dtype=np.float32)
            rc = self._lib.nexus_gemm_exact_f32(self._handle, x2.ctypes.data, y.ctypes.data, x2.shape[0])
            if rc != 0:
                raise RuntimeError(f"nexus_gemm_exact_f32 failed rc={rc}")
        else:
            assert self._fallback_u16 is not None
            y = x2 @ bf16_u16_to_f32(self._fallback_u16).T
        return y.reshape(*orig_shape[:-1], self.rows)

    def gemm_core(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        if orig_shape[-1] != self.cols:
            raise ValueError(f"Shape mismatch: X={orig_shape}, W=({self.rows},{self.cols})")
        x2 = x.reshape(-1, self.cols)
        if self.is_native:
            y = np.empty((x2.shape[0], self.rows), dtype=np.float32)
            rc = self._lib.nexus_gemm_core_f32(self._handle, x2.ctypes.data, y.ctypes.data, x2.shape[0])
            if rc != 0:
                raise RuntimeError(f"nexus_gemm_core_f32 failed rc={rc}")
        else:
            assert self._fallback_u16 is not None
            y = x2 @ bf16_u16_to_f32(self._fallback_u16).T
        return y.reshape(*orig_shape[:-1], self.rows)

    def head_stage1_bounds(self, x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        if self.is_native:
            yc = np.empty((M, self.rows), dtype=np.float32)
            ub = np.empty((M, self.rows), dtype=np.float32)
            rc = self._lib.nexus_head_stage1_bounds_f32(
                self._handle, x2.ctypes.data, M, yc.ctypes.data, ub.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"nexus_head_stage1_bounds_f32 failed rc={rc}")
        else:
            yc = self.gemm_exact(x2)
            ub = np.zeros_like(yc)
        return (yc[0], ub[0]) if is_1d else (yc, ub)

    def eval_rows_exact(self, x_f32_1d: np.ndarray, row_indices: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32_1d, dtype=np.float32).ravel()
        idx = np.ascontiguousarray(row_indices, dtype=np.uint32).ravel()
        if idx.size == 0:
            return np.empty(0, dtype=np.float32)
        if self.is_native:
            out = np.empty(idx.size, dtype=np.float32)
            rc = self._lib.nexus_eval_rows_exact_f32(
                self._handle, x.ctypes.data, idx.ctypes.data, int(idx.size), out.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"nexus_eval_rows_exact_f32 failed rc={rc}")
            return out
        assert self._fallback_u16 is not None
        return bf16_u16_to_f32(self._fallback_u16[idx]) @ x

    def certified_head_topk(self, x_f32: np.ndarray, topk: int = 16) -> tuple[np.ndarray, np.ndarray, dict]:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x
        M = int(x2.shape[0])
        k = min(int(topk), self.rows)
        if self.is_native:
            idx = np.empty((M, k), dtype=np.int32)
            logits = np.empty((M, k), dtype=np.float32)
            hst = NexusHeadStatsC()
            rc = self._lib.nexus_head_certified_topk(
                self._handle, x2.ctypes.data, M, k, idx.ctypes.data, logits.ctypes.data, ctypes.byref(hst)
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
        else:
            full = self.gemm_exact(x2)
            order = np.argsort(-full, axis=1)[:, :k]
            idx = order.astype(np.int32)
            logits = np.take_along_axis(full, order, axis=1).astype(np.float32)
            info = {
                "vocab_size": self.rows,
                "survivors": self.rows,
                "topk": k,
                "pruned_pct": 0.0,
                "stage1_ms": 0.0,
                "stage2_ms": 0.0,
            }
        return (idx[0], logits[0], info) if is_1d else (idx, logits, info)

    def gemm(self, x_f32: np.ndarray) -> np.ndarray:
        return self.gemm_exact(x_f32)

    def close(self) -> None:
        handle = getattr(self, "_handle", 0)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None and hasattr(lib, "nexus_matrix_free"):
            lib.nexus_matrix_free(handle)
        self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Quantized GGML Matrix Wrapper (Q4_0, Q8_0, Q4_K, IQ4_XS)
# ---------------------------------------------------------------------------
class QuantMatrix:
    """Stores packed GGML quantized weight bytes + shape + qtype with native/NumPy GEMM."""

    def __init__(
        self,
        data: bytes,
        rows: int,
        cols: int,
        qtype: int,
        *,
        orig_cols: Optional[int] = None,
    ) -> None:
        if qtype not in _QUANT_GEOM:
            raise ValueError(f"Unsupported qtype={qtype}")
        self.data = bytes(data)
        self.rows = int(rows)
        self.cols = int(cols)
        self.orig_cols = int(cols if orig_cols is None else orig_cols)
        self.qtype = int(qtype)
        self._buf = np.frombuffer(self.data, dtype=np.uint8)

    @property
    def nbytes(self) -> int:
        return len(self.data)

    @classmethod
    def from_f32(cls, w_f32: np.ndarray, qtype: int = NEXUS_QTYPE_Q4_0) -> QuantMatrix:
        if qtype not in _QUANT_GEOM:
            raise ValueError(f"Unsupported qtype={qtype}")
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
        blk_elems, _ = _QUANT_GEOM[qtype]
        w_pad, orig_cols, padded_cols = _pad_cols(w, blk_elems)
        rows = int(w_pad.shape[0])
        lib = load_core_lib()
        if lib is not None and hasattr(lib, "nexus_quant_pack_f32") and hasattr(lib, "nexus_quant_row_bytes"):
            row_b = int(lib.nexus_quant_row_bytes(int(qtype), padded_cols))
            out = np.empty(rows * row_b, dtype=np.uint8)
            rc = lib.nexus_quant_pack_f32(int(qtype), w_pad.ctypes.data, rows, padded_cols, out.ctypes.data)
            if rc == 0:
                return cls(out.tobytes(), rows, padded_cols, qtype, orig_cols=orig_cols)
        packed = _pack_np(qtype, w_pad)
        return cls(packed, rows, padded_cols, qtype, orig_cols=orig_cols)

    def dequant_f32(self, *, strip_pad: bool = False) -> np.ndarray:
        lib = load_core_lib()
        if lib is not None and hasattr(lib, "nexus_quant_dequant_f32"):
            out = np.empty((self.rows, self.cols), dtype=np.float32)
            rc = lib.nexus_quant_dequant_f32(
                self.qtype, self._buf.ctypes.data, self.rows, self.cols, out.ctypes.data
            )
            if rc == 0:
                return out[:, : self.orig_cols] if strip_pad else out
        out = _dequant_np(self.qtype, self.data, self.rows, self.cols)
        return out[:, : self.orig_cols] if strip_pad else out

    def gemm(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        last = int(orig_shape[-1])
        if last == self.orig_cols and self.orig_cols != self.cols:
            x, _, _ = _pad_cols(x.reshape(-1, last), self.cols)
        elif last == self.cols:
            x = x.reshape(-1, self.cols)
        else:
            raise ValueError(
                f"Input last dim {last} != QuantMatrix cols {self.orig_cols} (padded {self.cols})"
            )
        M = int(x.shape[0])
        lib = load_core_lib()
        if lib is not None and hasattr(lib, "nexus_quant_gemm_f32"):
            y = np.empty((M, self.rows), dtype=np.float32)
            rc = lib.nexus_quant_gemm_f32(
                self.qtype,
                self._buf.ctypes.data,
                self.rows,
                self.cols,
                x.ctypes.data,
                y.ctypes.data,
                M,
            )
            if rc == 0:
                return y.reshape(*orig_shape[:-1], self.rows)
        w = _dequant_np(self.qtype, self.data, self.rows, self.cols)
        y = x @ w.T
        return y.reshape(*orig_shape[:-1], self.rows)


# ---------------------------------------------------------------------------
# Functional wrappers (native dispatch + exact NumPy fallback)
# ---------------------------------------------------------------------------
def cert_prune_kv_pages(
    q_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    *,
    page_size: int = 64,
    eps_mass: float = 1e-3,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Certified bounding-sphere KV-page pruning.

    Returns sorted uint32 indices of pages whose exact softmax mass cannot be
    certified strictly below `eps_mass` (guaranteeing ||o_hat - o_exact||_inf
    <= eps_mass * 2 * V_max).
    """
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel()
    num_pages, head_dim = int(km.shape[0]), int(km.shape[1])
    if num_pages == 0:
        return np.empty(0, dtype=np.uint32)
    if q.size != head_dim or rp.size != num_pages:
        raise ValueError(f"Dimension mismatch: q={q.shape}, k_means={km.shape}, r_pages={rp.shape}")
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_attn_cert_prune_pages_f32"):
        out_keep = np.empty(num_pages, dtype=np.uint32)
        kept = int(
            lib.nexus_attn_cert_prune_pages_f32(
                q.ctypes.data,
                km.ctypes.data,
                rp.ctypes.data,
                num_pages,
                head_dim,
                int(page_size),
                scale,
                float(eps_mass),
                out_keep.ctypes.data,
            )
        )
        if kept >= 0:
            return out_keep[:kept].copy()

    # Exact deterministic Python/NumPy bounding-sphere + Jensen lower-bound fallback:
    # For page p, dot(q, k_i) in [dot(q, mean_p) - ||q||*r_p, dot(q, mean_p) + ||q||*r_p].
    q_norm = float(np.linalg.norm(q))
    dots = km @ q
    delta = q_norm * rp
    hi = (dots + delta) * scale
    lo = (dots - delta) * scale
    # Shift by max lower bound for numerical stability; Z >= page_size * exp(max(lo) - shift)
    # Wait: tighter lower bound on denominator sum_j sum_{i in j} exp(s_i) >= sum_j page_size * exp(dot_j*scale - shift)
    # by Jensen's inequality (mean of exp >= exp of mean).
    mean_s = dots * scale
    shift = float(np.max(mean_s))
    z_lb = float(page_size) * float(np.sum(np.exp(mean_s - shift)))
    # Upper bound on page p mass contribution: page_size * exp(hi_p - shift) / (z_lb)
    # Account for lo_p safety floor if needed (Jensen already strictly holds for centroids).
    ub_mass = (float(page_size) * np.exp(np.clip(hi - shift, -80.0, 80.0))) / max(z_lb, 1e-30)
    keep = np.flatnonzero(ub_mass >= float(eps_mass)).astype(np.uint32)
    if keep.size == 0:
        keep = np.array([int(np.argmax(hi))], dtype=np.uint32)
    return keep


def gemm_raw_bf16(w_bf16_u16: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x
    M = int(x2.shape[0])
    rows, cols = int(w.shape[0]), int(w.shape[1])
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_gemm_raw_bf16_f32"):
        y = np.empty((M, rows), dtype=np.float32)
        rc = lib.nexus_gemm_raw_bf16_f32(w.ctypes.data, rows, cols, x2.ctypes.data, y.ctypes.data, M)
        if rc == 0:
            return y[0] if is_1d else y
    y = x2 @ bf16_u16_to_f32(w).T
    return y[0] if is_1d else y


def swiglu_exact(
    w_gate: NexusMatrix,
    w_up: NexusMatrix,
    w_down: NexusMatrix,
    x_f32: np.ndarray,
    weights: Optional[np.ndarray] = None,
    out_accum: Optional[np.ndarray] = None,
) -> np.ndarray:
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x
    M = int(x2.shape[0])
    H = w_down.rows
    lib = load_core_lib()
    if (
        lib is not None
        and hasattr(lib, "nexus_swiglu_exact_f32")
        and w_gate.is_native
        and w_up.is_native
        and w_down.is_native
    ):
        y = out_accum if out_accum is not None else np.zeros((M, H), dtype=np.float32)
        accum_flag = 1 if out_accum is not None else 0
        w_arr = np.ascontiguousarray(weights, dtype=np.float32) if weights is not None else None
        w_ptr = w_arr.ctypes.data if w_arr is not None else 0
        rc = lib.nexus_swiglu_exact_f32(
            w_gate._handle, w_up._handle, w_down._handle, x2.ctypes.data, y.ctypes.data, M, w_ptr, accum_flag
        )
        if rc == 0:
            return y[0] if is_1d else y

    g = w_gate.gemm_exact(x2)
    u = w_up.gemm_exact(x2)
    silu_g = g / (np.float32(1.0) + np.exp(-np.clip(g, -60.0, 60.0)))
    h = silu_g * u
    y_part = w_down.gemm_exact(h)
    if weights is not None:
        y_part = y_part * np.ascontiguousarray(weights, dtype=np.float32).reshape(M, 1)
    if out_accum is not None:
        out_accum += y_part
        y = out_accum
    else:
        y = y_part
    return y[0] if is_1d else y


def kv_compact_inplace(
    kv_buf: np.ndarray,
    slot_stride_bytes: int,
    prefix_len: int,
    accepted_nodes: Sequence[int],
) -> None:
    """In-place O(a) tree KV compaction (requires topological accepted_nodes[k] >= k)."""
    acc = np.ascontiguousarray(accepted_nodes, dtype=np.uint32)
    if acc.size == 0:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_compact_inplace"):
        rc = lib.nexus_kv_compact_inplace(
            kv_buf.ctypes.data, int(slot_stride_bytes), int(prefix_len), acc.ctypes.data, int(acc.size)
        )
        if rc == 0:
            return
    raw = kv_buf.view(np.uint8).ravel()
    stride = int(slot_stride_bytes)
    for k, node_idx in enumerate(acc.tolist()):
        if node_idx < k:
            raise ValueError("Topological invariant violated: accepted_nodes[k] must be >= k")
        if node_idx != k:
            src0 = (prefix_len + node_idx) * stride
            dst0 = (prefix_len + k) * stride
            raw[dst0 : dst0 + stride] = raw[src0 : src0 + stride]


def _silu_f32(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-np.clip(x, -60.0, 60.0)))


def sparse_ffn_q4_0(
    w_gate_q4: bytes | np.ndarray,
    w_up_q4: bytes | np.ndarray,
    w_down_cols_q4: bytes | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    tau: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Dynamic activation-sparse SwiGLU FFN over Q4_0 packed rows `[inter, hidden]`.

    Returns `(y, active_neurons)`.
    """
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    g_buf = np.frombuffer(w_gate_q4, dtype=np.uint8) if isinstance(w_gate_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_gate_q4, dtype=np.uint8)
    u_buf = np.frombuffer(w_up_q4, dtype=np.uint8) if isinstance(w_up_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_up_q4, dtype=np.uint8)
    d_buf = np.frombuffer(w_down_cols_q4, dtype=np.uint8) if isinstance(w_down_cols_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_down_cols_q4, dtype=np.uint8)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_sparse_ffn_q4_0"):
        y = np.zeros((M, int(hidden)), dtype=np.float32)
        active = ctypes.c_uint64(0)
        rc = lib.nexus_sparse_ffn_q4_0(
            g_buf.ctypes.data,
            u_buf.ctypes.data,
            d_buf.ctypes.data,
            int(hidden),
            int(inter),
            x2.ctypes.data,
            y.ctypes.data,
            M,
            float(tau),
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    w_g = _dequant_q4_0_np(g_buf.tobytes(), int(inter), int(hidden))
    w_u = _dequant_q4_0_np(u_buf.tobytes(), int(inter), int(hidden))
    w_d = _dequant_q4_0_np(d_buf.tobytes(), int(inter), int(hidden))
    return sparse_ffn_f32(w_g, w_u, w_d, x_f32, tau=tau)


def sparse_ffn_f32(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down_cols: np.ndarray,
    x_f32: np.ndarray,
    tau: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Dynamic activation-sparse SwiGLU FFN over float32 `[inter, hidden]` rows.

    Returns `(y, active_neurons)`.
    """
    wg = np.ascontiguousarray(w_gate, dtype=np.float32)
    wu = np.ascontiguousarray(w_up, dtype=np.float32)
    wd = np.ascontiguousarray(w_down_cols, dtype=np.float32)
    inter, hidden = int(wg.shape[0]), int(wg.shape[1])
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x.reshape(-1, hidden)
    M = int(x2.shape[0])

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_sparse_ffn_f32"):
        y = np.zeros((M, hidden), dtype=np.float32)
        active = ctypes.c_uint64(0)
        rc = lib.nexus_sparse_ffn_f32(
            wg.ctypes.data,
            wu.ctypes.data,
            wd.ctypes.data,
            hidden,
            inter,
            x2.ctypes.data,
            y.ctypes.data,
            M,
            float(tau),
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    h = _silu_f32(x2 @ wg.T) * (x2 @ wu.T)
    y = np.zeros((M, hidden), dtype=np.float32)
    active_cnt = 0
    thr = float(tau)
    for m in range(M):
        mask = np.abs(h[m]) > thr
        idx = np.flatnonzero(mask)
        active_cnt += int(idx.size)
        if idx.size:
            y[m] = h[m, idx] @ wd[idx]
    return (y[0] if is_1d else y), active_cnt


# ---------------------------------------------------------------------------
# Cloud / Multi-Tier Handle Wrapper (`nexus_cloud`)
# ---------------------------------------------------------------------------
class NexusCloudHandle:
    """Wrapper over `nexus_cloud` C-ABI; gracefully handles optional symbols."""

    def __init__(
        self,
        endpoints: Iterable[str] | str,
        timeout_ms: int = 5000,
        lib_path: Optional[str] = None,
    ) -> None:
        lib = load_cloud_lib(lib_path=lib_path)
        if lib is None or not hasattr(lib, "nexus_cloud_create"):
            raise RuntimeError("nexus_cloud shared library is not available")
        self._lib = lib
        if isinstance(endpoints, str):
            csv = endpoints.strip()
        else:
            csv = ",".join(str(e).strip() for e in endpoints if str(e).strip())
        self._handle = lib.nexus_cloud_create(csv.encode("utf-8"), int(timeout_ms))
        if not self._handle:
            raise RuntimeError(f"nexus_cloud_create failed for endpoints: {csv!r}")
        self._next_tid = 1

    @property
    def workers_alive(self) -> int:
        if not self._handle or not hasattr(self._lib, "nexus_cloud_workers_alive"):
            return 0
        return int(self._lib.nexus_cloud_workers_alive(self._handle))

    @property
    def supports_quant(self) -> bool:
        return hasattr(self._lib, "nexus_cloud_put_tensor_quant") and hasattr(
            self._lib, "nexus_cloud_linear_quant_f32"
        )

    def _alloc_tid(self, tensor_id: Optional[int]) -> int:
        tid = int(tensor_id) if tensor_id is not None else self._next_tid
        self._next_tid = max(self._next_tid, tid) + 1
        return tid

    def put_tensor_bf16(self, w_bf16_u16: np.ndarray, tensor_id: Optional[int] = None) -> int:
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        tid = self._alloc_tid(tensor_id)
        rc = int(self._lib.nexus_cloud_put_tensor_bf16(self._handle, tid, arr.ctypes.data, rows, cols))
        if rc == 0:
            raise RuntimeError(f"nexus_cloud_put_tensor_bf16 failed tid={tid} ({rows}x{cols})")
        return tid

    def put_tensor_nx12(
        self,
        blob: bytes,
        rows: int,
        cols: int,
        tensor_id: Optional[int] = None,
    ) -> int:
        tid = self._alloc_tid(tensor_id)
        if not hasattr(self._lib, "nexus_cloud_put_tensor_nx12"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_cloud_put_tensor_nx12")
        buf = np.frombuffer(blob, dtype=np.uint8)
        rc = int(
            self._lib.nexus_cloud_put_tensor_nx12(
                self._handle, tid, buf.ctypes.data, int(buf.size), int(rows), int(cols)
            )
        )
        if rc == 0:
            raise RuntimeError(f"nexus_cloud_put_tensor_nx12 failed tid={tid}")
        return tid

    def put_tensor_quant(
        self,
        qtype: int,
        blob: bytes,
        rows: int,
        cols: int,
        tensor_id: Optional[int] = None,
    ) -> int:
        tid = self._alloc_tid(tensor_id)
        if not hasattr(self._lib, "nexus_cloud_put_tensor_quant"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_cloud_put_tensor_quant")
        buf = np.frombuffer(blob, dtype=np.uint8)
        rc = int(
            self._lib.nexus_cloud_put_tensor_quant(
                self._handle, tid, int(qtype), buf.ctypes.data, int(buf.size), int(rows), int(cols)
            )
        )
        if rc == 0:
            raise RuntimeError(f"nexus_cloud_put_tensor_quant failed tid={tid} qtype={qtype}")
        return tid

    def set_bias_f32(self, tensor_id: int, bias_f32: np.ndarray) -> bool:
        if not hasattr(self._lib, "nexus_cloud_set_bias_f32"):
            return False
        arr = np.ascontiguousarray(bias_f32, dtype=np.float32).ravel()
        return bool(self._lib.nexus_cloud_set_bias_f32(self._handle, int(tensor_id), arr.ctypes.data, int(arr.size)))

    def linear_f32(self, tensor_id: int, x_f32: np.ndarray, rows: int, cols: int) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(cols))
        M = int(x2.shape[0])
        y = np.empty((M, int(rows)), dtype=np.float32)
        fn = getattr(self._lib, "nexus_cloud_linear_f32", None) or getattr(
            self._lib, "nexus_cloud_linear_bf16", None
        )
        if fn is None:
            raise NotImplementedError("Loaded nexus_cloud library lacks linear_f32/linear_bf16")
        ok = fn(self._handle, int(tensor_id), x2.ctypes.data, y.ctypes.data, M, int(rows), int(cols))
        if not ok:
            raise RuntimeError(f"cloud linear failed tid={tensor_id} M={M} ({rows}x{cols})")
        return y.reshape(*orig_shape[:-1], int(rows))

    def linear_quant_f32(
        self,
        tensor_id: int,
        qtype: int,
        x_f32: np.ndarray,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        if not hasattr(self._lib, "nexus_cloud_linear_quant_f32"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_cloud_linear_quant_f32")
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(cols))
        M = int(x2.shape[0])
        y = np.empty((M, int(rows)), dtype=np.float32)
        ok = self._lib.nexus_cloud_linear_quant_f32(
            self._handle, int(tensor_id), x2.ctypes.data, y.ctypes.data, M, int(rows), int(cols)
        )
        if not ok:
            raise RuntimeError(f"nexus_cloud_linear_quant_f32 failed tid={tensor_id} qtype={qtype}")
        return y.reshape(*orig_shape[:-1], int(rows))

    def stats_json(self) -> dict:
        fn = getattr(self._lib, "nexus_cloud_stats_json", None) or getattr(
            self._lib, "nexus_cloud_get_omni_stats", None
        )
        if fn is None or not self._handle:
            return {"workers_alive": self.workers_alive}
        buf = ctypes.create_string_buffer(4096)
        fn(self._handle, buf, 4096)
        raw = buf.value.decode("utf-8", errors="replace").strip()
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}

    def gpu_info(self) -> dict:
        fn = getattr(self._lib, "nexus_gpu_get_info", None)
        if fn is None or not self._handle:
            return {}
        buf = ctypes.create_string_buffer(2048)
        fn(self._handle, buf, 2048)
        raw = buf.value.decode("utf-8", errors="replace").strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle and hasattr(self._lib, "nexus_cloud_destroy"):
            self._lib.nexus_cloud_destroy(handle)
        self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
