"""Zero-copy ctypes FFI bindings for NEXUS v28.0 OMNI-SINGULARITY native libraries.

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
import struct
import zlib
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
NEXUS_QTYPE_Q2_0 = 42

# KV cache storage format IDs (exact locked ABI enum)
NEXUS_KV_F32 = 0
NEXUS_KV_BF16 = 1
NEXUS_KV_Q4_G32 = 2
NEXUS_KV_K8V4 = 3
NEXUS_KV_Q8_G32 = 4

# Quantization block geometry: (block_elems, block_bytes)
_QUANT_GEOM: dict[int, tuple[int, int]] = {
    NEXUS_QTYPE_Q4_0: (32, 18),
    NEXUS_QTYPE_Q8_0: (32, 34),
    NEXUS_QTYPE_Q4_K: (256, 144),
    NEXUS_QTYPE_IQ4_XS: (256, 136),
    NEXUS_QTYPE_Q2_0: (64, 18),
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

    # v28 ZEXP / rANS lo-hi / entropy / radix / bitmap / Elias-Fano
    _bind_opt(
        lib,
        "nexus_zexp_split_bf16",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_zexp_merge_bf16",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_encode_bf16",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_decode_bf16",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_entropy_probe_bytes",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_lsd_radix_sort_u64",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_bitmap_popcount",
        [ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_uint64,
    )
    _bind_opt(
        lib,
        "nexus_bitmap_rank_select_batch",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_elias_fano_next_geq_batch",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )

    # v28 Gate-First Early-Exit sparse FFN kernels (13 args matching nexus_c_api.h)
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0_v2",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_f32_v2",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )

    # v28 T-MAC Q2_0 kernels
    _bind_opt(lib, "nexus_tmac_q2_bytes", [ctypes.c_uint32, ctypes.c_uint32], ctypes.c_uint64)
    _bind_opt(
        lib,
        "nexus_tmac_pack_q2_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_tmac_gemm_q2_f32",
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

    # v28 FWHT + Q4 KV page quant + Hybrid certified pruning + paged attention (exact nexus_c_api.h signatures)
    _bind_opt(
        lib,
        "nexus_fwht_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_quant_page_q4_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_attn_cert_prune_pages_hybrid_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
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
        "nexus_kv_paged_attn_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attn_quant_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )

    # v29.0 APEX exact KV stats, BF16 exact paged attn & multi-head KV/pruning kernels
    _bind_opt(
        lib,
        "nexus_kv_page_stats_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attn_bf16_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attn_multihead_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_attn_cert_prune_multihead_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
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
    _bind_opt(
        lib,
        "nexus_gpu_linear_quant_dev",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    # v29.0 APEX OMNI quant placement (1=ok / 0=fail) & fused FFN blocks (0=ok / neg=err)
    _bind_opt(
        lib,
        "nexus_cloud_put_tensor_omni_quant",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_block_quant_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_block_bf16_x12_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_block_bf16_x12_bf16io",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_block_quant_dev",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_block_bf16_x12_dev_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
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


def _pack_q2_0_np(w_f32: np.ndarray) -> bytes:
    """GGML Q2_0 (64 elements / 18 bytes: fp16 d + 16B 2-bit codes LSB-first).

    Wire layout matches `BlockQ2_0`: code c in {0,1,2,3} maps to (c - 1) * d.
    """
    rows, cols = w_f32.shape
    blocks = w_f32.reshape(rows * (cols // 64), 64)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / np.float32(2.0)).astype(np.float32)
    d_f16 = d.astype(np.float16).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d_f16, out=np.zeros_like(d_f16), where=(d_f16 != 0.0))
    q = np.clip(np.rint(blocks * inv_d[:, None]) + np.float32(1.0), 0, 3).astype(np.uint8)
    q4 = q.reshape(-1, 16, 4)
    qs = (
        q4[:, :, 0]
        | (q4[:, :, 1] << np.uint8(2))
        | (q4[:, :, 2] << np.uint8(4))
        | (q4[:, :, 3] << np.uint8(6))
    ).astype(np.uint8)
    d_bytes = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, qs], axis=1).tobytes()


def _dequant_q2_0_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    n_blk = rows * (cols // 64)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 18).reshape(n_blk, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    out = np.empty((n_blk, 16, 4), dtype=np.float32)
    out[:, :, 0] = ((qs >> 0) & 0x03).astype(np.float32) - np.float32(1.0)
    out[:, :, 1] = ((qs >> 2) & 0x03).astype(np.float32) - np.float32(1.0)
    out[:, :, 2] = ((qs >> 4) & 0x03).astype(np.float32) - np.float32(1.0)
    out[:, :, 3] = ((qs >> 6) & 0x03).astype(np.float32) - np.float32(1.0)
    return (out.reshape(n_blk, 64) * d).reshape(rows, cols)


def _pack_np(qtype: int, w_f32: np.ndarray) -> bytes:
    if qtype == NEXUS_QTYPE_Q2_0:
        return _pack_q2_0_np(w_f32)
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
    if qtype == NEXUS_QTYPE_Q2_0:
        return _dequant_q2_0_np(buf, rows, cols)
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
# T-MAC Q2_0 Matrix Wrapper (64 elements / 18 bytes, 2.25 bpw)
# ---------------------------------------------------------------------------
class TmacQ2Matrix:
    """Packed Q2_0 matrix using native T-MAC LUT kernels with exact NumPy fallback."""

    def __init__(
        self,
        data: bytes,
        rows: int,
        cols: int,
        *,
        orig_cols: Optional[int] = None,
        native_packed: bool = False,
    ) -> None:
        self.data = bytes(data)
        self.rows = int(rows)
        self.cols = int(cols)
        self.orig_cols = int(cols if orig_cols is None else orig_cols)
        self._native_packed = bool(native_packed)
        self._buf = np.frombuffer(self.data, dtype=np.uint8)

    @property
    def nbytes(self) -> int:
        return len(self.data)

    @property
    def is_native(self) -> bool:
        lib = load_core_lib()
        return bool(self._native_packed and lib is not None and hasattr(lib, "nexus_tmac_gemm_q2_f32"))

    @classmethod
    def from_f32(cls, w_f32: np.ndarray) -> TmacQ2Matrix:
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
        w_pad, orig_cols, padded_cols = _pad_cols(w, 64)
        rows = int(w_pad.shape[0])
        lib = load_core_lib()
        if (
            lib is not None
            and hasattr(lib, "nexus_tmac_q2_bytes")
            and hasattr(lib, "nexus_tmac_pack_q2_f32")
        ):
            sz = int(lib.nexus_tmac_q2_bytes(rows, padded_cols))
            if sz > 0:
                out = np.empty(sz, dtype=np.uint8)
                rc = lib.nexus_tmac_pack_q2_f32(w_pad.ctypes.data, rows, padded_cols, out.ctypes.data)
                if rc == 0:
                    return cls(out.tobytes(), rows, padded_cols, orig_cols=orig_cols, native_packed=True)
        packed = _pack_q2_0_np(w_pad)
        return cls(packed, rows, padded_cols, orig_cols=orig_cols, native_packed=False)

    def dequant_f32(self, *, strip_pad: bool = False) -> np.ndarray:
        out = _dequant_q2_0_np(self.data, self.rows, self.cols)
        return out[:, : self.orig_cols] if strip_pad else out

    def gemm(self, x_f32: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        last = int(orig_shape[-1])
        if last == self.orig_cols and self.orig_cols != self.cols:
            x2, _, _ = _pad_cols(x.reshape(-1, last), 64)
        elif last == self.cols:
            x2 = x.reshape(-1, self.cols)
        else:
            raise ValueError(
                f"Input last dim {last} != TmacQ2Matrix cols {self.orig_cols} (padded {self.cols})"
            )
        M = int(x2.shape[0])
        lib = load_core_lib()
        if (
            self._native_packed
            and lib is not None
            and hasattr(lib, "nexus_tmac_gemm_q2_f32")
        ):
            y = np.empty((M, self.rows), dtype=np.float32)
            rc = lib.nexus_tmac_gemm_q2_f32(
                self._buf.ctypes.data,
                self.rows,
                self.cols,
                x2.ctypes.data,
                y.ctypes.data,
                M,
            )
            if rc == 0:
                return y.reshape(*orig_shape[:-1], self.rows)
        w = _dequant_q2_0_np(self.data, self.rows, self.cols)
        y = x2 @ w.T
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

    # Exact deterministic Python/NumPy bounding-sphere + cumulative skipped-mass check:
    # Sort ascending by upper-bound unnormalized page mass ub_m[p] and skip the
    # lowest-mass pages ONLY while sum(skipped ub_m) <= eps_mass * z_lb.
    q_norm = float(np.linalg.norm(q))
    dots = km @ q
    delta = q_norm * rp
    hi = (dots + delta) * scale
    mean_s = dots * scale
    shift = float(np.max(hi))
    z_lb = float(page_size) * float(np.sum(np.exp(np.clip(mean_s - shift, -80.0, 80.0))))
    ub_m = float(page_size) * np.exp(np.clip(hi - shift, -80.0, 80.0))
    order = np.argsort(ub_m, kind="stable")
    budget = max(0.0, float(eps_mass)) * max(z_lb, 1e-30)
    accum = 0.0
    skip_cnt = 0
    for idx in order.tolist():
        val = float(ub_m[idx])
        if skip_cnt < num_pages - 1 and (accum + val) <= budget:
            accum += val
            skip_cnt += 1
        else:
            break
    keep = np.sort(order[skip_cnt:]).astype(np.uint32)
    return keep


def cert_prune_kv_pages_hybrid(
    q_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    k_min_f32: np.ndarray,
    k_max_f32: np.ndarray,
    *,
    page_size: int = 64,
    eps_mass: float = 1e-3,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Hybrid Bounding-Sphere + Axis-Aligned Bounding-Box (AABB) certified KV-page pruning.

    Uses `min(sphere_ub, aabb_ub)` per page and exact cumulative skipped-mass check:
    total skipped softmax mass <= `eps_mass`.
    """
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel()
    kmin = np.ascontiguousarray(k_min_f32, dtype=np.float32)
    kmax = np.ascontiguousarray(k_max_f32, dtype=np.float32)
    num_pages, head_dim = int(km.shape[0]), int(km.shape[1])
    if num_pages == 0:
        return np.empty(0, dtype=np.uint32)
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_attn_cert_prune_pages_hybrid_f32"):
        out_keep = np.empty(num_pages, dtype=np.uint32)
        kept = int(
            lib.nexus_attn_cert_prune_pages_hybrid_f32(
                q.ctypes.data,
                km.ctypes.data,
                rp.ctypes.data,
                kmin.ctypes.data,
                kmax.ctypes.data,
                num_pages,
                head_dim,
                int(page_size),
                scale,
                float(eps_mass),
                out_keep.ctypes.data,
            )
        )
        if kept > 0:
            return out_keep[:kept].copy()

    # Exact hybrid sphere + AABB upper bound with cumulative skipped-mass budget.
    q_norm = float(np.linalg.norm(q))
    dots = km @ q
    sphere_hi = dots + q_norm * rp
    q_pos = np.maximum(q, 0.0)
    q_neg = np.minimum(q, 0.0)
    aabb_hi = (kmax @ q_pos) + (kmin @ q_neg)
    hi = np.minimum(sphere_hi, aabb_hi) * scale
    mean_s = dots * scale
    shift = float(np.max(hi))
    z_lb = float(page_size) * float(np.sum(np.exp(np.clip(mean_s - shift, -80.0, 80.0))))
    ub_m = float(page_size) * np.exp(np.clip(hi - shift, -80.0, 80.0))
    order = np.argsort(ub_m, kind="stable")
    budget = max(0.0, float(eps_mass)) * max(z_lb, 1e-30)
    accum = 0.0
    skip_cnt = 0
    for idx in order.tolist():
        val = float(ub_m[idx])
        if skip_cnt < num_pages - 1 and (accum + val) <= budget:
            accum += val
            skip_cnt += 1
        else:
            break
    return np.sort(order[skip_cnt:]).astype(np.uint32)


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
# v28.0 Native-Dispatched Primitives (+ exact pure-NumPy fallbacks)
# ---------------------------------------------------------------------------
_RANS_FALLBACK_MAGIC = b"NXRANS01"


def zexp_split_bf16(bf16_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split BF16 uint16 values into `(exp_hi_u8, sm_lo_u8)` planes losslessly."""
    arr = np.ascontiguousarray(bf16_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_zexp_split_bf16"):
        exp_hi = np.empty(n, dtype=np.uint8)
        sm_lo = np.empty(n, dtype=np.uint8)
        rc = lib.nexus_zexp_split_bf16(arr.ctypes.data, n, exp_hi.ctypes.data, sm_lo.ctypes.data)
        if rc == 0:
            return exp_hi, sm_lo
    exp_hi = ((arr >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    sm_lo = (((arr >> np.uint16(8)) & np.uint16(0x80)) | (arr & np.uint16(0x7F))).astype(np.uint8)
    return exp_hi, sm_lo


def zexp_merge_bf16(exp_hi_u8: np.ndarray, sm_lo_u8: np.ndarray) -> np.ndarray:
    """Losslessly recombine `(exp_hi_u8, sm_lo_u8)` planes back into BF16 uint16."""
    e = np.ascontiguousarray(exp_hi_u8, dtype=np.uint8).ravel()
    sm = np.ascontiguousarray(sm_lo_u8, dtype=np.uint8).ravel()
    if e.size != sm.size:
        raise ValueError(f"Plane length mismatch: exp={e.size}, sm={sm.size}")
    n = int(e.size)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_zexp_merge_bf16"):
        out = np.empty(n, dtype=np.uint16)
        rc = lib.nexus_zexp_merge_bf16(e.ctypes.data, sm.ctypes.data, n, out.ctypes.data)
        if rc == 0:
            return out
    sign = ((sm.astype(np.uint16) & np.uint16(0x80)) << np.uint16(8))
    exp = (e.astype(np.uint16) << np.uint16(7))
    mant = (sm.astype(np.uint16) & np.uint16(0x7F))
    return (sign | exp | mant).astype(np.uint16)


def rans_lohi_encode_bf16(bf16_u16: np.ndarray, *, allow_fallback: bool = True) -> bytes:
    """Encode BF16 uint16 stream losslessly via C++20 NXAR v2 Barrett rANS(lo|hi).

    Returns b"" if native NXAR refuses an incompressible stream (`RAW_BYPASS`) when `allow_fallback=False`.
    """
    arr = np.ascontiguousarray(bf16_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rans_lohi_encode_bf16"):
        cap = max(512, n * 4 + 512)
        out = np.empty(cap, dtype=np.uint8)
        nbytes = int(lib.nexus_rans_lohi_encode_bf16(arr.ctypes.data, n, out.ctypes.data, cap))
        if nbytes > 0:
            return out[:nbytes].tobytes()
        if nbytes == 0 and not allow_fallback:
            return b""
        if nbytes == 0:
            return b""
    exp_hi, sm_lo = zexp_split_bf16(arr)
    c_hi = zlib.compress(exp_hi.tobytes(), level=3)
    c_lo = zlib.compress(sm_lo.tobytes(), level=1)
    return _RANS_FALLBACK_MAGIC + struct.pack("<QQQ", n, len(c_hi), len(c_lo)) + c_hi + c_lo


def rans_lohi_decode_bf16(blob: bytes | bytearray | memoryview, n: int) -> np.ndarray:
    """Decode lossless hi/lo entropy-coded BF16 blob back to exact uint16 array."""
    raw = bytes(blob)
    n_i = int(n)
    if raw.startswith(_RANS_FALLBACK_MAGIC):
        n_hdr, len_hi, len_lo = struct.unpack_from("<QQQ", raw, 8)
        if int(n_hdr) != n_i:
            raise ValueError(f"rANS blob length mismatch: expected {n_i}, got {n_hdr}")
        off = 32
        hi = np.frombuffer(zlib.decompress(raw[off : off + len_hi]), dtype=np.uint8)
        off += len_hi
        lo = np.frombuffer(zlib.decompress(raw[off : off + len_lo]), dtype=np.uint8)
        return zexp_merge_bf16(hi, lo)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rans_lohi_decode_bf16"):
        buf = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty(n_i, dtype=np.uint16)
        out_cnt = ctypes.c_uint64(0)
        rc = int(lib.nexus_rans_lohi_decode_bf16(buf.ctypes.data, int(buf.size), out.ctypes.data, n_i, ctypes.byref(out_cnt)))
        if rc == 0 and int(out_cnt.value) == n_i:
            return out
        raise ValueError(f"Native NXAR decode failed (rc={rc}, out_cnt={out_cnt.value}, expected={n_i})")
    raise RuntimeError("Unable to decode BF16 rANS stream (native library unavailable or unknown header)")


def entropy_probe_bytes(
    data: bytes | bytearray | memoryview,
    *,
    sample_bytes: int = 32_768,
    strides: Sequence[int] = (1, 2, 4, 8, 16),
) -> tuple[float, float, int]:
    """Return `(h_raw_bpb, h_delta_best_bpb, best_stride)` via native SIMD or NumPy."""
    arr = np.frombuffer(data, dtype=np.uint8)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0, int(strides[0]) if strides else 1
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_entropy_probe_bytes"):
        h_raw = ctypes.c_float(0.0)
        h_delta = ctypes.c_float(0.0)
        best_s = ctypes.c_int32(1)
        rc = lib.nexus_entropy_probe_bytes(
            arr.ctypes.data, n, ctypes.byref(h_raw), ctypes.byref(h_delta), ctypes.byref(best_s)
        )
        if rc == 0:
            return float(h_raw.value), float(h_delta.value), int(best_s.value)

    if n > sample_bytes:
        chunk = 256
        n_chunks = max(1, min(sample_bytes // chunk, n // chunk))
        step = max(1, (n - chunk) // max(1, n_chunks))
        sample = np.concatenate([arr[i * step : i * step + chunk] for i in range(n_chunks)])
    else:
        sample = arr

    def _h(buf: np.ndarray) -> float:
        cnt = np.bincount(buf, minlength=256)
        nz = cnt[cnt > 0].astype(np.float64)
        p = nz / float(buf.size)
        return float(-np.sum(p * np.log2(p)))

    h0 = _h(sample)
    best_h = h0
    best_stride = int(strides[0]) if strides else 1
    for s in strides:
        si = int(s)
        if sample.size > si:
            hd = _h((sample[si:] - sample[:-si]).astype(np.uint8))
            if hd < best_h:
                best_h = hd
                best_stride = si
    return h0, best_h, best_stride


def lsd_radix_sort_u64(keys: np.ndarray) -> np.ndarray:
    """Stable ascending sort of uint64 keys (native LSD radix sort or NumPy fallback)."""
    arr = np.ascontiguousarray(keys, dtype=np.uint64).ravel()
    n = int(arr.size)
    if n <= 1:
        return arr.copy()
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_lsd_radix_sort_u64"):
        out = np.empty(n, dtype=np.uint64)
        rc = lib.nexus_lsd_radix_sort_u64(arr.ctypes.data, out.ctypes.data, n)
        if rc == 0:
            return out
    return np.sort(arr, kind="stable")


def bitmap_popcount(words: np.ndarray) -> int:
    """Return total set-bit count across a uint64 bitmap word array."""
    arr = np.ascontiguousarray(words, dtype=np.uint64).ravel()
    if arr.size == 0:
        return 0
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_bitmap_popcount"):
        return int(lib.nexus_bitmap_popcount(arr.ctypes.data, int(arr.size)))
    u8 = arr.view(np.uint8)
    bits = np.unpackbits(u8)
    return int(np.sum(bits))


def bitmap_rank_select_batch(
    words: np.ndarray,
    queries: Sequence[int] | np.ndarray,
    *,
    mode: str = "rank",
    rank_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Batch rank (set bits in `[0, q)`) or select (0-based bit pos of q-th set bit)."""
    w = np.ascontiguousarray(words, dtype=np.uint64).ravel()
    q = np.ascontiguousarray(queries, dtype=np.uint64).ravel()
    mode_id = 0 if str(mode).lower() == "rank" else 1
    out = np.empty(q.size, dtype=np.uint64)
    if q.size == 0:
        return out
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_bitmap_rank_select_batch"):
        nw = int(w.size)
        if rank_dir is not None:
            rd = np.ascontiguousarray(rank_dir, dtype=np.uint64).ravel()
            rd_ptr = rd.ctypes.data
        else:
            rd = None
            rd_ptr = 0  # C++ kernel builds 512-bit dir via hardware std::popcount
        rc = lib.nexus_bitmap_rank_select_batch(
            w.ctypes.data, nw, rd_ptr, q.ctypes.data, int(q.size), mode_id, out.ctypes.data
        )
        if rc == 0:
            return out
    bits = np.unpackbits(w.view(np.uint8), bitorder="little")
    if mode_id == 0:
        csum = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(bits, dtype=np.uint64)])
        clipped = np.minimum(q, np.uint64(bits.size))
        return csum[clipped]
    ones = np.flatnonzero(bits).astype(np.uint64)
    for i, qi in enumerate(q.tolist()):
        out[i] = ones[qi] if qi < ones.size else np.uint64(0xFFFFFFFFFFFFFFFF)
    return out


def elias_fano_next_geq_batch(
    sorted_vals: np.ndarray,
    queries: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch predecessor/next-GEQ search over monotone sorted uint64 array.

    Returns `(values_u64, positions_i64)` where position is `-1` if no value `>= q`.
    """
    sv = np.ascontiguousarray(sorted_vals, dtype=np.uint64).ravel()
    q = np.ascontiguousarray(queries, dtype=np.uint64).ravel()
    out_vals = np.zeros(q.size, dtype=np.uint64)
    out_pos = np.full(q.size, -1, dtype=np.int64)
    if q.size == 0 or sv.size == 0:
        return out_vals, out_pos
    # Elias-Fano native kernel takes (high_bits, hb_words, low_bits, n, low_width, base, queries, num_q, out_vals, out_idxs).
    # Keep fast exact NumPy searchsorted when callers supply plain sorted uint64 array.
    pos = np.searchsorted(sv, q, side="left")
    valid = pos < sv.size
    out_pos[valid] = pos[valid].astype(np.int64)
    out_vals[valid] = sv[pos[valid]]
    return out_vals, out_pos


def sparse_ffn_q4_0_v2(
    w_gate_q4: bytes | np.ndarray,
    w_up_q4: bytes | np.ndarray,
    w_down_cols_q4: bytes | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    tau: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Gate-First Early-Exit activation-sparse SwiGLU FFN over Q4_0 `[inter, hidden]`."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    g_buf = np.frombuffer(w_gate_q4, dtype=np.uint8) if isinstance(w_gate_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_gate_q4, dtype=np.uint8)
    u_buf = np.frombuffer(w_up_q4, dtype=np.uint8) if isinstance(w_up_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_up_q4, dtype=np.uint8)
    d_buf = np.frombuffer(w_down_cols_q4, dtype=np.uint8) if isinstance(w_down_cols_q4, (bytes, bytearray, memoryview)) else np.ascontiguousarray(w_down_cols_q4, dtype=np.uint8)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_sparse_ffn_q4_0_v2"):
        y = np.zeros((M, int(hidden)), dtype=np.float32)
        active = ctypes.c_uint64(0)
        rc = lib.nexus_sparse_ffn_q4_0_v2(
            g_buf.ctypes.data,
            u_buf.ctypes.data,
            d_buf.ctypes.data,
            0,  # up_row_norms_or_null
            int(hidden),
            int(inter),
            x2.ctypes.data,
            y.ctypes.data,
            M,
            ctypes.c_float(-1.0),  # auto-calibrated tau_gate
            ctypes.c_float(float(tau)),
            0,  # out_gate_passed_or_null
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    w_g = _dequant_q4_0_np(g_buf.tobytes(), int(inter), int(hidden))
    w_u = _dequant_q4_0_np(u_buf.tobytes(), int(inter), int(hidden))
    w_d = _dequant_q4_0_np(d_buf.tobytes(), int(inter), int(hidden))
    return sparse_ffn_f32_v2(w_g, w_u, w_d, x_f32, tau=tau)


def sparse_ffn_f32_v2(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down_cols: np.ndarray,
    x_f32: np.ndarray,
    tau: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Gate-First Early-Exit activation-sparse SwiGLU FFN over float32 `[inter, hidden]`."""
    wg = np.ascontiguousarray(w_gate, dtype=np.float32)
    wu = np.ascontiguousarray(w_up, dtype=np.float32)
    wd = np.ascontiguousarray(w_down_cols, dtype=np.float32)
    inter, hidden = int(wg.shape[0]), int(wg.shape[1])
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x.reshape(-1, hidden)
    M = int(x2.shape[0])

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_sparse_ffn_f32_v2"):
        y = np.zeros((M, hidden), dtype=np.float32)
        active = ctypes.c_uint64(0)
        rc = lib.nexus_sparse_ffn_f32_v2(
            wg.ctypes.data,
            wu.ctypes.data,
            wd.ctypes.data,
            0,  # up_row_norms_or_null
            hidden,
            inter,
            x2.ctypes.data,
            y.ctypes.data,
            M,
            ctypes.c_float(-1.0),  # auto-calibrated tau_gate
            ctypes.c_float(float(tau)),
            0,  # out_gate_passed_or_null
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    # Gate-First early exit: only evaluate W_up rows where |silu(gate)| > 0 (or gate active)
    y = np.zeros((M, hidden), dtype=np.float32)
    active_cnt = 0
    thr = float(tau)
    gate_act = _silu_f32(x2 @ wg.T)
    gate_thr = np.float32(thr * 0.25) if thr > 0.0 else np.float32(-1.0)
    for m in range(M):
        cand = np.flatnonzero(np.abs(gate_act[m]) > gate_thr)
        if cand.size == 0:
            continue
        u_sub = wu[cand] @ x2[m]
        h_sub = gate_act[m, cand] * u_sub
        keep = np.flatnonzero(np.abs(h_sub) > thr)
        if keep.size:
            active_cnt += int(keep.size)
            sel = cand[keep]
            y[m] = h_sub[keep] @ wd[sel]
    return (y[0] if is_1d else y), active_cnt


def fwht_f32(x: np.ndarray) -> np.ndarray:
    """Normalized orthonormal Fast Walsh-Hadamard Transform along last axis."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    d = int(orig_shape[-1])
    d_pad = 1
    while d_pad < d:
        d_pad <<= 1
    if d_pad != d:
        pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, d_pad - d)]
        arr = np.pad(arr, pad_spec, mode="constant")
    flat = np.ascontiguousarray(arr.reshape(-1, d_pad), dtype=np.float32).copy()
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_fwht_f32"):
        rc = lib.nexus_fwht_f32(flat.ctypes.data, flat.ctypes.data, int(flat.shape[0]), d_pad)
        if rc == 0:
            return flat.reshape(*orig_shape[:-1], d_pad)
    h = 1
    while h < d_pad:
        view = flat.reshape(-1, d_pad // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h <<= 1
    flat *= np.float32(1.0 / np.sqrt(float(d_pad)))
    return flat.reshape(*orig_shape[:-1], d_pad)


def kv_quant_page_q4_f32(k_f32: np.ndarray, v_f32: np.ndarray) -> dict[str, np.ndarray]:
    """FWHT-rotate and symmetrically group-32 INT4 quantize one KV page `[T, D]`.

    Returns dict with `k_q4`, `k_scales`, `v_q4`, `v_scales`, `k_mean`, `r_sphere`,
    `k_min`, `k_max`, and exact measured dequant error radius `r_quant`.
    """
    k = np.ascontiguousarray(k_f32, dtype=np.float32)
    v = np.ascontiguousarray(v_f32, dtype=np.float32)
    if k.ndim != 2 or v.ndim != 2 or k.shape != v.shape:
        raise ValueError(f"Expected matching 2D [T, D] K/V tensors, got {k.shape} and {v.shape}")
    n_tok, head_dim = int(k.shape[0]), int(k.shape[1])
    enc_dim = 1
    while enc_dim < head_dim:
        enc_dim <<= 1
    enc_dim = max(32, ((enc_dim + 31) // 32) * 32)
    n_groups = enc_dim // 32

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_quant_page_q4_f32") and head_dim == enc_dim:
        k_q4 = np.empty((n_tok, enc_dim // 2), dtype=np.uint8)
        k_sc = np.empty((n_tok, n_groups), dtype=np.uint16)
        v_q4 = np.empty((n_tok, enc_dim // 2), dtype=np.uint8)
        v_sc = np.empty((n_tok, n_groups), dtype=np.uint16)
        k_mean = np.empty(head_dim, dtype=np.float32)
        r_sphere = np.empty(1, dtype=np.float32)
        k_min = np.empty(head_dim, dtype=np.float32)
        k_max = np.empty(head_dim, dtype=np.float32)
        rc = lib.nexus_kv_quant_page_q4_f32(
            k.ctypes.data,
            v.ctypes.data,
            n_tok,
            head_dim,
            1,  # apply_fwht
            k_q4.ctypes.data,
            k_sc.ctypes.data,
            v_q4.ctypes.data,
            v_sc.ctypes.data,
            k_mean.ctypes.data,
            r_sphere.ctypes.data,
            k_min.ctypes.data,
            k_max.ctypes.data,
        )
        if rc == 0:
            # Measure exact worst-case dequantization L2 error radius on this page
            lo = ((k_q4 & 0x0F).astype(np.float32) - np.float32(8.0)).reshape(n_tok, n_groups, 16)
            hi = ((k_q4 >> 4).astype(np.float32) - np.float32(8.0)).reshape(n_tok, n_groups, 16)
            sf = k_sc.view(np.float16).astype(np.float32).reshape(n_tok, n_groups, 1)
            rec_rot = (np.concatenate([lo, hi], axis=-1) * sf).reshape(n_tok, enc_dim)
            k_rec = fwht_f32(rec_rot)[:, :head_dim]
            q_err = k_rec - k
            r_quant = np.float32(np.sqrt(float(np.max(np.sum(q_err * q_err, axis=-1)))))
            return {
                "k_q4": k_q4,
                "k_scales": k_sc.view(np.float16),
                "v_q4": v_q4,
                "v_scales": v_sc.view(np.float16),
                "k_mean": k_mean,
                "r_sphere": r_sphere[0],
                "k_min": k_min,
                "k_max": k_max,
                "r_quant": r_quant,
            }

    def _q4_pack(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rot = fwht_f32(mat)
        if rot.shape[1] < enc_dim:
            rot = np.pad(rot, ((0, 0), (0, enc_dim - rot.shape[1])), mode="constant")
        grp = rot.reshape(n_tok, n_groups, 32)
        amax = np.max(np.abs(grp), axis=-1)
        sc = (amax / np.float32(7.0)).astype(np.float16)
        sf = sc.astype(np.float32)
        inv_s = np.divide(np.float32(1.0), sf, out=np.zeros_like(sf), where=(sf > 0.0))
        q = (np.clip(np.rint(grp * inv_s[..., None]), -7, 7).astype(np.int32) + 8).astype(np.uint8)
        packed = (q[:, :, :16] | (q[:, :, 16:] << np.uint8(4))).reshape(n_tok, enc_dim // 2)
        # Exact dequantized vector in rotated domain for measured r_quant
        lo = (q[:, :, :16].astype(np.float32) - np.float32(8.0))
        hi = (q[:, :, 16:].astype(np.float32) - np.float32(8.0))
        rec_rot = (np.concatenate([lo, hi], axis=-1) * sf[..., None]).reshape(n_tok, enc_dim)
        return packed, sc, rec_rot

    k_q4, k_sc, k_rec_rot = _q4_pack(k)
    v_q4, v_sc, _ = _q4_pack(v)
    k_rec = fwht_f32(k_rec_rot)[:, :head_dim]
    k_mean = k.mean(axis=0).astype(np.float32)
    diff = k - k_mean[None, :]
    r_sphere = np.float32(np.sqrt(float(np.max(np.sum(diff * diff, axis=-1)))))
    q_err = k_rec - k
    r_quant = np.float32(np.sqrt(float(np.max(np.sum(q_err * q_err, axis=-1)))))
    return {
        "k_q4": k_q4,
        "k_scales": k_sc,
        "v_q4": v_q4,
        "v_scales": v_sc,
        "k_mean": k_mean,
        "r_sphere": r_sphere,
        "k_min": np.min(k, axis=0).astype(np.float32),
        "k_max": np.max(k, axis=0).astype(np.float32),
        "r_quant": r_quant,
    }


def kv_paged_attn_f32(
    q_f32: np.ndarray,
    k_pages_f32: np.ndarray,
    v_pages_f32: np.ndarray,
    page_lens: np.ndarray,
    keep_pages: np.ndarray,
    *,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Scaled dot-product attention across selected FP32 KV pages `[P, page_size, D]`."""
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    kp = np.ascontiguousarray(k_pages_f32, dtype=np.float32)
    vp = np.ascontiguousarray(v_pages_f32, dtype=np.float32)
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    keep = np.ascontiguousarray(keep_pages, dtype=np.uint32).ravel()
    page_size, head_dim = int(kp.shape[1]), int(kp.shape[2])
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)
    if keep.size == 0:
        return np.zeros(head_dim, dtype=np.float32)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_f32"):
        if keep.size < int(kp.shape[0]):
            # Gather only surviving pages so pruned calls still hit native C++20 SIMD.
            kp_c = np.ascontiguousarray(kp[keep], dtype=np.float32)
            vp_c = np.ascontiguousarray(vp[keep], dtype=np.float32)
            pl_c = np.ascontiguousarray(pl[keep], dtype=np.uint32)
            n_p = int(keep.size)
        else:
            kp_c, vp_c, pl_c, n_p = kp, vp, pl, int(kp.shape[0])
        out = np.empty(head_dim, dtype=np.float32)
        kept = ctypes.c_uint32(0)
        rc = lib.nexus_kv_paged_attn_f32(
            q.ctypes.data,
            kp_c.ctypes.data,
            vp_c.ctypes.data,
            0,  # k_means_or_null
            0,  # r_pages_or_null
            0,  # k_mins_or_null
            0,  # k_maxs_or_null
            pl_c.ctypes.data,
            n_p,
            page_size,
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(0.0),  # eps_mass <= 0 -> exact over gathered pool
            out.ctypes.data,
            ctypes.byref(kept),
        )
        if rc == 0:
            return out

    ks = [kp[pi, : int(pl[pi])] for pi in keep.tolist() if int(pl[pi]) > 0]
    vs = [vp[pi, : int(pl[pi])] for pi in keep.tolist() if int(pl[pi]) > 0]
    if not ks:
        return np.zeros(head_dim, dtype=np.float32)
    k_cat = np.concatenate(ks, axis=0)
    v_cat = np.concatenate(vs, axis=0)
    scores = (k_cat @ q) * scale
    scores -= np.max(scores)
    w = np.exp(np.clip(scores, -80.0, 0.0))
    w /= np.maximum(np.sum(w), 1e-30)
    return (w @ v_cat).astype(np.float32)


def kv_paged_attn_quant_f32(
    q_rot_f32: np.ndarray,
    k_q4: np.ndarray,
    k_scales_f16: np.ndarray,
    v_q4: np.ndarray,
    v_scales_f16: np.ndarray,
    page_lens: np.ndarray,
    keep_pages: np.ndarray,
    enc_dim: int,
    *,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Orthogonality-trick attention directly in the rotated Hadamard Q4 domain.

    Caller passes `q_rot_f32 = fwht_f32(q)` and applies `fwht_f32` to the output.
    """
    q = np.ascontiguousarray(q_rot_f32, dtype=np.float32).ravel()
    kq = np.ascontiguousarray(k_q4, dtype=np.uint8)
    ks = np.ascontiguousarray(k_scales_f16, dtype=np.float16)
    vq = np.ascontiguousarray(v_q4, dtype=np.uint8)
    vs = np.ascontiguousarray(v_scales_f16, dtype=np.float16)
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    keep = np.ascontiguousarray(keep_pages, dtype=np.uint32).ravel()
    page_size = int(kq.shape[1])
    d = int(enc_dim)
    scale = float(1.0 / np.sqrt(d)) if inv_sqrt_d is None else float(inv_sqrt_d)
    if keep.size == 0:
        return np.zeros(d, dtype=np.float32)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_quant_f32"):
        if keep.size < int(kq.shape[0]):
            # Gather only surviving pages so pruned calls still hit native C++20 SIMD.
            kq_c = np.ascontiguousarray(kq[keep], dtype=np.uint8)
            ks_c = np.ascontiguousarray(ks[keep], dtype=np.float16)
            vq_c = np.ascontiguousarray(vq[keep], dtype=np.uint8)
            vs_c = np.ascontiguousarray(vs[keep], dtype=np.float16)
            pl_c = np.ascontiguousarray(pl[keep], dtype=np.uint32)
            n_p = int(keep.size)
        else:
            kq_c, ks_c, vq_c, vs_c, pl_c, n_p = kq, ks, vq, vs, pl, int(kq.shape[0])
        out = np.empty(d, dtype=np.float32)
        kept = ctypes.c_uint32(0)
        rc = lib.nexus_kv_paged_attn_quant_f32(
            q.ctypes.data,
            kq_c.ctypes.data,
            ks_c.view(np.uint16).ctypes.data,
            vq_c.ctypes.data,
            vs_c.view(np.uint16).ctypes.data,
            0,  # kv_mode: Q4_K + Q4_V
            0,  # is_fwht=0 because caller already passes q_rot and applies final fwht
            0,  # k_means_or_null
            0,  # r_pages_or_null
            0,  # k_mins_or_null
            0,  # k_maxs_or_null
            pl_c.ctypes.data,
            n_p,
            page_size,
            d,
            ctypes.c_float(scale),
            ctypes.c_float(0.0),
            out.ctypes.data,
            ctypes.byref(kept),
        )
        if rc == 0:
            return out

    n_groups = d // 32
    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    for pi in keep.tolist():
        nt = int(pl[pi])
        if nt <= 0:
            continue
        pk = kq[pi, :nt].reshape(nt, n_groups, 16)
        sk = ks[pi, :nt].astype(np.float32).reshape(nt, n_groups, 1)
        k_blk = np.concatenate([(pk & 0x0F).astype(np.float32) - 8.0, (pk >> 4).astype(np.float32) - 8.0], axis=-1) * sk
        k_list.append(k_blk.reshape(nt, d))

        pv = vq[pi, :nt].reshape(nt, n_groups, 16)
        sv = vs[pi, :nt].astype(np.float32).reshape(nt, n_groups, 1)
        v_blk = np.concatenate([(pv & 0x0F).astype(np.float32) - 8.0, (pv >> 4).astype(np.float32) - 8.0], axis=-1) * sv
        v_list.append(v_blk.reshape(nt, d))

    if not k_list:
        return np.zeros(d, dtype=np.float32)
    k_cat = np.concatenate(k_list, axis=0)
    v_cat = np.concatenate(v_list, axis=0)
    scores = (k_cat @ q) * scale
    scores -= np.max(scores)
    w = np.exp(np.clip(scores, -80.0, 0.0))
    w /= np.maximum(np.sum(w), 1e-30)
    return (w @ v_cat).astype(np.float32)


def kv_paged_attn_certified_f32(
    q_f32: np.ndarray,
    k_pool_f32: np.ndarray,
    v_pool_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    k_mins_f32: Optional[np.ndarray],
    k_maxs_f32: Optional[np.ndarray],
    page_lens: Optional[np.ndarray],
    *,
    eps_mass: float = 1e-3,
    inv_sqrt_d: Optional[float] = None,
) -> tuple[np.ndarray, int]:
    """Single-pass zero-copy C++20 Flash-Paged FP32 attention with inline Hybrid Sphere+AABB pruning."""
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    kp = np.ascontiguousarray(k_pool_f32, dtype=np.float32)
    vp = np.ascontiguousarray(v_pool_f32, dtype=np.float32)
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel()
    kmin = np.ascontiguousarray(k_mins_f32, dtype=np.float32) if k_mins_f32 is not None else None
    kmax = np.ascontiguousarray(k_maxs_f32, dtype=np.float32) if k_maxs_f32 is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    num_pages, page_size, head_dim = int(kp.shape[0]), int(kp.shape[1]), int(kp.shape[2])
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_f32"):
        out = np.empty(head_dim, dtype=np.float32)
        kept = ctypes.c_uint32(0)
        rc = lib.nexus_kv_paged_attn_f32(
            q.ctypes.data,
            kp.ctypes.data,
            vp.ctypes.data,
            km.ctypes.data,
            rp.ctypes.data,
            kmin.ctypes.data if kmin is not None else 0,
            kmax.ctypes.data if kmax is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            num_pages,
            page_size,
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(eps_mass),
            out.ctypes.data,
            ctypes.byref(kept),
        )
        if rc == 0:
            return out, int(kept.value)

    if kmin is not None and kmax is not None:
        keep = cert_prune_kv_pages_hybrid(q, km, rp, kmin, kmax, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
    else:
        keep = cert_prune_kv_pages(q, km, rp, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
    pl_eff = pl if pl is not None else np.full(num_pages, page_size, dtype=np.uint32)
    return kv_paged_attn_f32(q, kp, vp, pl_eff, keep, inv_sqrt_d=scale), int(keep.size)


def kv_paged_attn_certified_quant_f32(
    q_f32: np.ndarray,
    k_pool_q: np.ndarray,
    k_scales_f16: np.ndarray,
    v_pool_q: np.ndarray,
    v_scales_f16: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    k_mins_f32: Optional[np.ndarray],
    k_maxs_f32: Optional[np.ndarray],
    page_lens: Optional[np.ndarray],
    *,
    kv_mode: int = 0,
    is_fwht: bool = True,
    eps_mass: float = 1e-3,
    inv_sqrt_d: Optional[float] = None,
) -> tuple[np.ndarray, int]:
    """Single-pass zero-copy C++20 Flash-Paged FWHT-Q4/K8V4/INT8 attention (Orthogonality Trick + inline pruning)."""
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    kq = np.ascontiguousarray(k_pool_q, dtype=np.uint8)
    ks = np.ascontiguousarray(k_scales_f16, dtype=np.float16)
    vq = np.ascontiguousarray(v_pool_q, dtype=np.uint8)
    vs = np.ascontiguousarray(v_scales_f16, dtype=np.float16)
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel()
    kmin = np.ascontiguousarray(k_mins_f32, dtype=np.float32) if k_mins_f32 is not None else None
    kmax = np.ascontiguousarray(k_maxs_f32, dtype=np.float32) if k_maxs_f32 is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    num_pages, page_size = int(kq.shape[0]), int(kq.shape[1])
    head_dim = int(q.size)
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_quant_f32"):
        out = np.empty(head_dim, dtype=np.float32)
        kept = ctypes.c_uint32(0)
        rc = lib.nexus_kv_paged_attn_quant_f32(
            q.ctypes.data,
            kq.ctypes.data,
            ks.view(np.uint16).ctypes.data,
            vq.ctypes.data,
            vs.view(np.uint16).ctypes.data,
            int(kv_mode),
            1 if is_fwht else 0,
            km.ctypes.data,
            rp.ctypes.data,
            kmin.ctypes.data if kmin is not None else 0,
            kmax.ctypes.data if kmax is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            num_pages,
            page_size,
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(eps_mass),
            out.ctypes.data,
            ctypes.byref(kept),
        )
        if rc == 0:
            return out, int(kept.value)

    if kmin is not None and kmax is not None:
        keep = cert_prune_kv_pages_hybrid(q, km, rp, kmin, kmax, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
    else:
        keep = cert_prune_kv_pages(q, km, rp, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
    pl_eff = pl if pl is not None else np.full(num_pages, page_size, dtype=np.uint32)
    q_rot = fwht_f32(q) if is_fwht else q
    out_rot = kv_paged_attn_quant_f32(q_rot, kq, ks, vq, vs, pl_eff, keep, head_dim, inv_sqrt_d=scale)
    return (fwht_f32(out_rot) if is_fwht else out_rot), int(keep.size)


# ---------------------------------------------------------------------------
# v29.0 APEX KV Stats, Exact BF16 Paged Attention & Multi-Head Wrappers
# ---------------------------------------------------------------------------
_KV_MODE_STR_TO_ID = {
    "fp32": NEXUS_KV_F32,
    "fp32_exact": NEXUS_KV_F32,
    "bf16": NEXUS_KV_BF16,
    "bf16_exact": NEXUS_KV_BF16,
    "fwht_q4": NEXUS_KV_Q4_G32,
    "q4_g32": NEXUS_KV_Q4_G32,
    "k8v4": NEXUS_KV_K8V4,
    "q8": NEXUS_KV_Q8_G32,
    "int8": NEXUS_KV_Q8_G32,
}


def kv_page_stats_f32(
    k_f32: np.ndarray,
    v_f32: Optional[np.ndarray] = None,
    *,
    return_bf16: bool = False,
    return_crc32: bool = False,
) -> Any:
    """Compute exact `(k_mean, r_page, k_min, k_max)` (or dict w/ BF16+CRC32 when requested) for `[T, D]`."""
    k_arr = np.asarray(k_f32)
    is_bf16_in = k_arr.dtype == np.uint16
    k = bf16_u16_to_f32(k_arr) if is_bf16_in else np.ascontiguousarray(k_arr, dtype=np.float32)
    v_is_bf16_in = v_f32 is not None and np.asarray(v_f32).dtype == np.uint16
    v = (
        None
        if v_f32 is None
        else (bf16_u16_to_f32(v_f32) if v_is_bf16_in else np.ascontiguousarray(v_f32, dtype=np.float32))
    )
    if k.ndim != 2:
        raise ValueError(f"Expected 2D [T, D] keys, got {k.shape}")
    n_tok, head_dim = int(k.shape[0]), int(k.shape[1])
    want_dict = (v_f32 is not None) or return_bf16 or return_crc32
    want_bf16 = return_bf16 or is_bf16_in or v_is_bf16_in

    if n_tok == 0:
        z = np.zeros(head_dim, dtype=np.float32)
        if want_dict:
            return {
                "k_mean": z,
                "r_sphere": np.float32(0.0),
                "k_min": z.copy(),
                "k_max": z.copy(),
                "k_bf16": np.zeros((0, head_dim), dtype=np.uint16),
                "v_bf16": np.zeros((0, head_dim), dtype=np.uint16) if v is not None else None,
                "crc32": 0,
            }
        return z, 0.0, z.copy(), z.copy()

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_page_stats_f32"):
        k_mean = np.empty(head_dim, dtype=np.float32)
        r_page = ctypes.c_float(0.0)
        k_min = np.empty(head_dim, dtype=np.float32)
        k_max = np.empty(head_dim, dtype=np.float32)
        k_bf16 = np.empty((n_tok, head_dim), dtype=np.uint16) if want_bf16 else None
        v_bf16 = np.empty((n_tok, head_dim), dtype=np.uint16) if (want_bf16 and v is not None) else None
        crc_out = ctypes.c_uint32(0)
        rc = lib.nexus_kv_page_stats_f32(
            k.ctypes.data,
            v.ctypes.data if v is not None else 0,
            n_tok,
            head_dim,
            k_mean.ctypes.data,
            ctypes.byref(r_page),
            k_min.ctypes.data,
            k_max.ctypes.data,
            k_bf16.ctypes.data if k_bf16 is not None else 0,
            v_bf16.ctypes.data if v_bf16 is not None else 0,
            ctypes.byref(crc_out) if (return_crc32 or want_dict) else 0,
        )
        if rc == 0:
            if want_dict:
                return {
                    "k_mean": k_mean,
                    "r_sphere": np.float32(r_page.value),
                    "k_min": k_min,
                    "k_max": k_max,
                    "k_bf16": k_bf16,
                    "v_bf16": v_bf16,
                    "crc32": int(crc_out.value),
                }
            return k_mean, float(r_page.value), k_min, k_max

    k_bf16 = f32_to_bf16_u16(k) if want_bf16 else None
    v_bf16 = f32_to_bf16_u16(v) if (want_bf16 and v is not None) else None
    k_stat = bf16_u16_to_f32(k_bf16) if k_bf16 is not None else k
    k_mean = k_stat.mean(axis=0).astype(np.float32)
    diff = k_stat - k_mean[None, :]
    r_page_f = float(np.sqrt(float(np.max(np.sum(diff * diff, axis=-1)))))
    k_min = np.min(k_stat, axis=0).astype(np.float32)
    k_max = np.max(k_stat, axis=0).astype(np.float32)
    if want_dict:
        import zlib as _zlib

        kb = k_bf16.tobytes() if k_bf16 is not None else k.tobytes()
        vb = (v_bf16.tobytes() if v_bf16 is not None else v.tobytes()) if v is not None else b""
        return {
            "k_mean": k_mean,
            "r_sphere": np.float32(r_page_f),
            "k_min": k_min,
            "k_max": k_max,
            "k_bf16": k_bf16,
            "v_bf16": v_bf16,
            "crc32": int(_zlib.crc32(kb + vb) & 0xFFFFFFFF),
        }
    return k_mean, r_page_f, k_min, k_max


def kv_paged_attn_bf16_f32(
    q_f32: np.ndarray,
    k_pool_bf16_u16: np.ndarray,
    v_pool_bf16_u16: np.ndarray,
    k_means_f32: Optional[np.ndarray] = None,
    r_pages_f32: Optional[np.ndarray] = None,
    k_mins_f32: Optional[np.ndarray] = None,
    k_maxs_f32: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    *,
    page_table: Optional[np.ndarray] = None,
    eps_mass: float = 0.0,
    inv_sqrt_d: Optional[float] = None,
) -> tuple[np.ndarray, int]:
    """Exact BF16 paged attention `[P_phys, page_size, D]` with optional indirect `page_table` & pruning."""
    q = np.ascontiguousarray(q_f32, dtype=np.float32).ravel()
    kp = np.ascontiguousarray(k_pool_bf16_u16, dtype=np.uint16)
    vp = np.ascontiguousarray(v_pool_bf16_u16, dtype=np.uint16)
    num_phys_pages, page_size, head_dim = int(kp.shape[0]), int(kp.shape[1]), int(kp.shape[2])
    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    num_pages = int(pt.size) if pt is not None else num_phys_pages
    if num_pages == 0 or num_phys_pages == 0:
        return np.zeros(head_dim, dtype=np.float32), 0
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32) if k_means_f32 is not None else None
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32).ravel() if r_pages_f32 is not None else None
    kmin = np.ascontiguousarray(k_mins_f32, dtype=np.float32) if k_mins_f32 is not None else None
    kmax = np.ascontiguousarray(k_maxs_f32, dtype=np.float32) if k_maxs_f32 is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    if pl is not None and pl.size > num_pages and pt is not None:
        pl_log = np.ascontiguousarray(pl[pt], dtype=np.uint32)
    else:
        pl_log = pl

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_bf16_f32"):
        out = np.empty(head_dim, dtype=np.float32)
        kept = ctypes.c_uint32(0)
        rc = lib.nexus_kv_paged_attn_bf16_f32(
            q.ctypes.data,
            kp.ctypes.data,
            vp.ctypes.data,
            pt.ctypes.data if pt is not None else 0,
            km.ctypes.data if km is not None else 0,
            rp.ctypes.data if rp is not None else 0,
            kmin.ctypes.data if kmin is not None else 0,
            kmax.ctypes.data if kmax is not None else 0,
            pl_log.ctypes.data if pl_log is not None else 0,
            num_pages,
            num_phys_pages,
            page_size,
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(eps_mass),
            out.ctypes.data,
            ctypes.byref(kept),
        )
        if rc == 0:
            return out, int(kept.value)

    idx_log = pt if pt is not None else np.arange(num_pages, dtype=np.uint32)
    pl_eff = pl_log if pl_log is not None else np.full(num_pages, page_size, dtype=np.uint32)
    kp_log = kp[idx_log]
    vp_log = vp[idx_log]
    if float(eps_mass) > 0.0 and km is not None and rp is not None:
        km_l = km[idx_log] if km.shape[0] >= num_phys_pages and pt is not None else km
        rp_l = rp[idx_log] if rp.shape[0] >= num_phys_pages and pt is not None else rp
        kmin_l = (kmin[idx_log] if kmin.shape[0] >= num_phys_pages and pt is not None else kmin) if kmin is not None else None
        kmax_l = (kmax[idx_log] if kmax.shape[0] >= num_phys_pages and pt is not None else kmax) if kmax is not None else None
        if kmin_l is not None and kmax_l is not None:
            keep = cert_prune_kv_pages_hybrid(q, km_l, rp_l, kmin_l, kmax_l, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
        else:
            keep = cert_prune_kv_pages(q, km_l, rp_l, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
        if keep.size == 0:
            keep = np.arange(num_pages, dtype=np.uint32)
    else:
        keep = np.arange(num_pages, dtype=np.uint32)
    return kv_paged_attn_f32(q, bf16_u16_to_f32(kp_log[keep]), bf16_u16_to_f32(vp_log[keep]), pl_eff[keep], np.arange(int(keep.size), dtype=np.uint32), inv_sqrt_d=scale), int(keep.size)


def cert_prune_multihead_f32(
    q_f32: np.ndarray,
    k_means_f32: np.ndarray,
    r_pages_f32: np.ndarray,
    k_mins_f32: Optional[np.ndarray] = None,
    k_maxs_f32: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    *,
    page_table: Optional[np.ndarray] = None,
    page_size: int = 64,
    eps_mass: float = 1e-3,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Multi-head GQA certified page pruning returning uint64 bitmask `[H_kv, (num_pages + 63) // 64]`."""
    q_in = np.ascontiguousarray(q_f32, dtype=np.float32)
    if q_in.ndim == 2:
        q = q_in[:, None, :]
    elif q_in.ndim == 3:
        q = q_in
    else:
        raise ValueError(f"Expected 2D [Hq, D] or 3D [Hq, T, D] query, got {q_in.shape}")
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32)
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32)
    kmin = np.ascontiguousarray(k_mins_f32, dtype=np.float32) if k_mins_f32 is not None else None
    kmax = np.ascontiguousarray(k_maxs_f32, dtype=np.float32) if k_maxs_f32 is not None else None
    if page_table is not None:
        pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel()
        km = np.ascontiguousarray(km[:, pt, :], dtype=np.float32)
        rp = np.ascontiguousarray(rp[:, pt], dtype=np.float32)
        if kmin is not None:
            kmin = np.ascontiguousarray(kmin[:, pt, :], dtype=np.float32)
        if kmax is not None:
            kmax = np.ascontiguousarray(kmax[:, pt, :], dtype=np.float32)
    num_q_heads, num_q_tokens, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads, num_pages = int(km.shape[0]), int(km.shape[1])
    n_words = max(1, (num_pages + 63) // 64)
    mask = np.zeros((num_kv_heads, n_words), dtype=np.uint64)
    if num_pages == 0:
        return mask
    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    if pl is not None and pl.size > num_pages and page_table is not None:
        pl = np.ascontiguousarray(pl[np.ascontiguousarray(page_table, dtype=np.uint32).ravel()], dtype=np.uint32)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_attn_cert_prune_multihead_f32"):
        total_kept = ctypes.c_uint64(0)
        rc = lib.nexus_attn_cert_prune_multihead_f32(
            q.ctypes.data,
            km.ctypes.data,
            rp.ctypes.data,
            kmin.ctypes.data if kmin is not None else 0,
            kmax.ctypes.data if kmax is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            num_q_heads,
            num_kv_heads,
            num_q_tokens,
            num_pages,
            int(page_size),
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(eps_mass),
            mask.ctypes.data,
            ctypes.byref(total_kept),
        )
        if rc == 0:
            return mask

    gqa = max(1, num_q_heads // max(1, num_kv_heads))
    for hq in range(num_q_heads):
        hkv = min(hq // gqa, num_kv_heads - 1)
        for ti in range(num_q_tokens):
            if float(eps_mass) <= 0.0:
                keep = np.arange(num_pages, dtype=np.uint32)
            elif kmin is not None and kmax is not None:
                keep = cert_prune_kv_pages_hybrid(q[hq, ti], km[hkv], rp[hkv], kmin[hkv], kmax[hkv], page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
            else:
                keep = cert_prune_kv_pages(q[hq, ti], km[hkv], rp[hkv], page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=scale)
            for p_id in keep.tolist():
                mask[hkv, p_id >> 6] |= np.uint64(1) << np.uint64(p_id & 63)
    return mask


def kv_paged_attn_multihead_f32(
    q_f32: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    k_means_f32: Optional[np.ndarray] = None,
    r_pages_f32: Optional[np.ndarray] = None,
    k_mins_f32: Optional[np.ndarray] = None,
    k_maxs_f32: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    *,
    k_scales: Optional[np.ndarray] = None,
    v_scales: Optional[np.ndarray] = None,
    page_table: Optional[np.ndarray] = None,
    kv_format: Optional[int] = None,
    mode: Optional[str] = None,
    is_fwht: Optional[bool] = None,
    eps_mass: float = 0.0,
    inv_sqrt_d: Optional[float] = None,
    return_kept: Optional[bool] = None,
) -> Any:
    """Multi-head GQA paged attention `[Hq, D]` or `[Hq, T, D]` over `[Hkv, P_phys, page_size, ...]`."""
    q_in = np.ascontiguousarray(q_f32, dtype=np.float32)
    squeeze_t = False
    if q_in.ndim == 2:
        q = q_in[:, None, :]
        squeeze_t = True
    elif q_in.ndim == 3:
        q = q_in
    else:
        raise ValueError(f"Expected 2D [Hq, D] or 3D [Hq, T, D] query, got {q_in.shape}")

    kp = np.ascontiguousarray(k_pool)
    vp = np.ascontiguousarray(v_pool)
    num_q_heads, num_q_tokens, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads, num_phys_pages, page_size = int(kp.shape[0]), int(kp.shape[1]), int(kp.shape[2])
    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    num_pages = int(pt.size) if pt is not None else num_phys_pages
    if kv_format is None:
        if mode is not None:
            kv_dtype = _KV_MODE_STR_TO_ID[str(mode).lower()]
        else:
            kv_dtype = NEXUS_KV_BF16 if kp.dtype == np.uint16 else NEXUS_KV_F32
    else:
        kv_dtype = int(kv_format)
    fwht_flag = (mode == "fwht_q4") if is_fwht is None else bool(is_fwht)
    want_kept = (return_kept is True) or (return_kept is None and squeeze_t)

    if num_pages == 0 or num_phys_pages == 0:
        z = np.zeros((num_q_heads, head_dim) if squeeze_t else (num_q_heads, num_q_tokens, head_dim), dtype=np.float32)
        return (z, 0) if want_kept else z

    scale = float(1.0 / np.sqrt(head_dim)) if inv_sqrt_d is None else float(inv_sqrt_d)
    km = np.ascontiguousarray(k_means_f32, dtype=np.float32) if k_means_f32 is not None else None
    rp = np.ascontiguousarray(r_pages_f32, dtype=np.float32) if r_pages_f32 is not None else None
    kmin = np.ascontiguousarray(k_mins_f32, dtype=np.float32) if k_mins_f32 is not None else None
    kmax = np.ascontiguousarray(k_maxs_f32, dtype=np.float32) if k_maxs_f32 is not None else None
    ksc = np.ascontiguousarray(k_scales, dtype=np.float16).view(np.uint16) if k_scales is not None else None
    vsc = np.ascontiguousarray(v_scales, dtype=np.float16).view(np.uint16) if v_scales is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    if pl is not None and pl.size > num_pages and pt is not None:
        pl_log = np.ascontiguousarray(pl[pt], dtype=np.uint32)
    else:
        pl_log = pl

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_multihead_f32"):
        out = np.empty((num_q_heads, num_q_tokens, head_dim), dtype=np.float32)
        kept_total = ctypes.c_uint64(0)
        rc = lib.nexus_kv_paged_attn_multihead_f32(
            q.ctypes.data,
            kp.ctypes.data,
            ksc.ctypes.data if ksc is not None else 0,
            vp.ctypes.data,
            vsc.ctypes.data if vsc is not None else 0,
            kv_dtype,
            1 if fwht_flag else 0,
            pt.ctypes.data if pt is not None else 0,
            km.ctypes.data if km is not None else 0,
            rp.ctypes.data if rp is not None else 0,
            kmin.ctypes.data if kmin is not None else 0,
            kmax.ctypes.data if kmax is not None else 0,
            pl_log.ctypes.data if pl_log is not None else 0,
            num_q_heads,
            num_kv_heads,
            num_q_tokens,
            num_pages,
            num_phys_pages,
            page_size,
            head_dim,
            ctypes.c_float(scale),
            ctypes.c_float(eps_mass),
            out.ctypes.data,
            ctypes.byref(kept_total),
        )
        if rc == 0:
            res = out[:, 0, :] if squeeze_t else out
            return (res, int(kept_total.value)) if want_kept else res

    gqa = max(1, num_q_heads // max(1, num_kv_heads))
    pl_eff = pl_log if pl_log is not None else np.full(num_pages, page_size, dtype=np.uint32)
    out = np.empty((num_q_heads, num_q_tokens, head_dim), dtype=np.float32)
    total_kept = 0
    for h in range(num_q_heads):
        kv_h = min(h // gqa, num_kv_heads - 1)
        for ti in range(num_q_tokens):
            if kv_dtype == NEXUS_KV_BF16:
                o_h, k_cnt = kv_paged_attn_bf16_f32(
                    q[h, ti], kp[kv_h], vp[kv_h],
                    km[kv_h] if km is not None else None,
                    rp[kv_h] if rp is not None else None,
                    kmin[kv_h] if kmin is not None else None,
                    kmax[kv_h] if kmax is not None else None,
                    pl_eff, page_table=pt, eps_mass=eps_mass, inv_sqrt_d=scale,
                )
            elif kv_dtype == NEXUS_KV_Q4_G32 and k_scales is not None and v_scales is not None:
                idx_l = pt if pt is not None else np.arange(num_pages, dtype=np.uint32)
                o_h, k_cnt = kv_paged_attn_certified_quant_f32(
                    q[h, ti], kp[kv_h, idx_l], k_scales[kv_h, idx_l], vp[kv_h, idx_l], v_scales[kv_h, idx_l],
                    km[kv_h, idx_l] if km is not None else np.zeros((num_pages, head_dim), dtype=np.float32),
                    rp[kv_h, idx_l] if rp is not None else np.zeros((num_pages,), dtype=np.float32),
                    kmin[kv_h, idx_l] if kmin is not None else None,
                    kmax[kv_h, idx_l] if kmax is not None else None,
                    pl_eff, kv_mode=0, is_fwht=fwht_flag, eps_mass=eps_mass, inv_sqrt_d=scale,
                )
            else:
                idx_l = pt if pt is not None else np.arange(num_pages, dtype=np.uint32)
                o_h, k_cnt = kv_paged_attn_certified_f32(
                    q[h, ti], kp[kv_h, idx_l], vp[kv_h, idx_l],
                    km[kv_h, idx_l] if km is not None else np.zeros((num_pages, head_dim), dtype=np.float32),
                    rp[kv_h, idx_l] if rp is not None else np.zeros((num_pages,), dtype=np.float32),
                    kmin[kv_h, idx_l] if kmin is not None else None,
                    kmax[kv_h, idx_l] if kmax is not None else None,
                    pl_eff, eps_mass=eps_mass, inv_sqrt_d=scale,
                )
            out[h, ti] = o_h
            total_kept += k_cnt
    res = out[:, 0, :] if squeeze_t else out
    return (res, total_kept) if want_kept else res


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

    def gpu_linear_quant_dev(
        self,
        tensor_id: int,
        d_x: int,
        d_y: int,
        M: int,
        rows: int,
        cols: int,
        *,
        d_bias: int = 0,
        add_to_y: bool = False,
    ) -> bool:
        if not hasattr(self._lib, "nexus_gpu_linear_quant_dev"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_gpu_linear_quant_dev")
        return bool(
            self._lib.nexus_gpu_linear_quant_dev(
                self._handle,
                int(tensor_id),
                int(d_x),
                int(d_y),
                int(M),
                int(rows),
                int(cols),
                int(d_bias),
                1 if add_to_y else 0,
            )
        )

    def put_tensor_omni_quant(
        self,
        qtype: int,
        blob: bytes,
        rows: int,
        cols: int,
        *,
        gpu_pct: int = 0,
        tensor_id: Optional[int] = None,
    ) -> int:
        tid = self._alloc_tid(tensor_id)
        if not hasattr(self._lib, "nexus_cloud_put_tensor_omni_quant"):
            return self.put_tensor_quant(qtype, blob, rows, cols, tensor_id=tid)
        buf = np.frombuffer(blob, dtype=np.uint8)
        rc = int(
            self._lib.nexus_cloud_put_tensor_omni_quant(
                self._handle,
                tid,
                int(qtype),
                buf.ctypes.data,
                int(buf.size),
                int(rows),
                int(cols),
                int(gpu_pct),
            )
        )
        if rc == 0:
            raise RuntimeError(f"nexus_cloud_put_tensor_omni_quant failed tid={tid} qtype={qtype}")
        return tid

    def ffn_block_quant_f32(
        self,
        tid_gate: int,
        tid_up: int,
        tid_down: int,
        rms_w_f32: Optional[np.ndarray],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_buf: int = 0,
        eps: float = 1e-6,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        nw = np.ascontiguousarray(rms_w_f32, dtype=np.float32).ravel() if rms_w_f32 is not None else None
        if hasattr(self._lib, "nexus_gpu_ffn_block_quant_f32"):
            y = np.empty((M, int(hidden_dim)), dtype=np.float32)
            rc = int(
                self._lib.nexus_gpu_ffn_block_quant_f32(
                    self._handle,
                    int(d_norm_w_buf),
                    nw.ctypes.data if nw is not None else 0,
                    int(tid_gate),
                    int(tid_up),
                    int(tid_down),
                    x2.ctypes.data,
                    y.ctypes.data,
                    M,
                    int(hidden_dim),
                    int(inter_dim),
                    ctypes.c_float(eps),
                )
            )
            if rc < 0:
                raise RuntimeError(f"nexus_gpu_ffn_block_quant_f32 failed rc={rc}")
            return y.reshape(*orig_shape[:-1], int(hidden_dim))
        h = x2 / np.sqrt(np.mean(x2 * x2, axis=-1, keepdims=True) + np.float32(eps))
        if nw is not None:
            h = h * nw[None, :]
        g = self.linear_quant_f32(tid_gate, NEXUS_QTYPE_Q4_0, h, int(inter_dim), int(hidden_dim))
        u = self.linear_quant_f32(tid_up, NEXUS_QTYPE_Q4_0, h, int(inter_dim), int(hidden_dim))
        y = x2 + self.linear_quant_f32(tid_down, NEXUS_QTYPE_Q4_0, _silu_f32(g) * u, int(hidden_dim), int(inter_dim))
        return y.reshape(*orig_shape[:-1], int(hidden_dim))

    def ffn_block_bf16_x12_f32(
        self,
        tid_gate: int,
        tid_up: int,
        tid_down: int,
        rms_w_f32: Optional[np.ndarray],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_buf: int = 0,
        eps: float = 1e-6,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        nw = np.ascontiguousarray(rms_w_f32, dtype=np.float32).ravel() if rms_w_f32 is not None else None
        if hasattr(self._lib, "nexus_gpu_ffn_block_bf16_x12_f32"):
            y = np.empty((M, int(hidden_dim)), dtype=np.float32)
            rc = int(
                self._lib.nexus_gpu_ffn_block_bf16_x12_f32(
                    self._handle,
                    int(d_norm_w_buf),
                    nw.ctypes.data if nw is not None else 0,
                    int(tid_gate),
                    int(tid_up),
                    int(tid_down),
                    x2.ctypes.data,
                    y.ctypes.data,
                    M,
                    int(hidden_dim),
                    int(inter_dim),
                    ctypes.c_float(eps),
                )
            )
            if rc < 0:
                raise RuntimeError(f"nexus_gpu_ffn_block_bf16_x12_f32 failed rc={rc}")
            return y.reshape(*orig_shape[:-1], int(hidden_dim))
        h = x2 / np.sqrt(np.mean(x2 * x2, axis=-1, keepdims=True) + np.float32(eps))
        if nw is not None:
            h = h * nw[None, :]
        g = self.linear_f32(tid_gate, h, int(inter_dim), int(hidden_dim))
        u = self.linear_f32(tid_up, h, int(inter_dim), int(hidden_dim))
        y = x2 + self.linear_f32(tid_down, _silu_f32(g) * u, int(hidden_dim), int(inter_dim))
        return y.reshape(*orig_shape[:-1], int(hidden_dim))

    def ffn_block_bf16_x12_bf16io(
        self,
        tid_gate: int,
        tid_up: int,
        tid_down: int,
        rms_w_f32: Optional[np.ndarray],
        x_bf16_u16: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_buf: int = 0,
        eps: float = 1e-6,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        nw = np.ascontiguousarray(rms_w_f32, dtype=np.float32).ravel() if rms_w_f32 is not None else None
        if hasattr(self._lib, "nexus_gpu_ffn_block_bf16_x12_bf16io"):
            y = np.empty((M, int(hidden_dim)), dtype=np.uint16)
            rc = int(
                self._lib.nexus_gpu_ffn_block_bf16_x12_bf16io(
                    self._handle,
                    int(d_norm_w_buf),
                    nw.ctypes.data if nw is not None else 0,
                    int(tid_gate),
                    int(tid_up),
                    int(tid_down),
                    x2.ctypes.data,
                    y.ctypes.data,
                    M,
                    int(hidden_dim),
                    int(inter_dim),
                    ctypes.c_float(eps),
                )
            )
            if rc < 0:
                raise RuntimeError(f"nexus_gpu_ffn_block_bf16_x12_bf16io failed rc={rc}")
            return y.reshape(*orig_shape[:-1], int(hidden_dim))
        y_f32 = self.ffn_block_bf16_x12_f32(
            tid_gate, tid_up, tid_down, rms_w_f32, bf16_u16_to_f32(x2), hidden_dim, inter_dim, d_norm_w_buf=d_norm_w_buf, eps=eps
        )
        return f32_to_bf16_u16(y_f32).reshape(*orig_shape[:-1], int(hidden_dim))

    def ffn_block_quant_dev(
        self,
        d_norm_w_buf: int,
        tid_gate: int,
        tid_up: int,
        tid_down: int,
        d_x: int,
        d_y: int,
        M: int,
        hidden_dim: int,
        inter_dim: int,
        *,
        eps: float = 1e-6,
    ) -> None:
        if not hasattr(self._lib, "nexus_gpu_ffn_block_quant_dev"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_gpu_ffn_block_quant_dev")
        rc = int(
            self._lib.nexus_gpu_ffn_block_quant_dev(
                self._handle,
                int(d_norm_w_buf),
                int(tid_gate),
                int(tid_up),
                int(tid_down),
                int(d_x),
                int(d_y),
                int(M),
                int(hidden_dim),
                int(inter_dim),
                ctypes.c_float(eps),
            )
        )
        if rc < 0:
            raise RuntimeError(f"nexus_gpu_ffn_block_quant_dev failed rc={rc}")

    def ffn_block_bf16_x12_dev_bf16(
        self,
        d_norm_w_buf: int,
        tid_gate: int,
        tid_up: int,
        tid_down: int,
        d_x: int,
        d_y: int,
        M: int,
        hidden_dim: int,
        inter_dim: int,
        *,
        eps: float = 1e-6,
    ) -> None:
        if not hasattr(self._lib, "nexus_gpu_ffn_block_bf16_x12_dev_bf16"):
            raise NotImplementedError(
                "Loaded nexus_cloud library does not export nexus_gpu_ffn_block_bf16_x12_dev_bf16"
            )
        rc = int(
            self._lib.nexus_gpu_ffn_block_bf16_x12_dev_bf16(
                self._handle,
                int(d_norm_w_buf),
                int(tid_gate),
                int(tid_up),
                int(tid_down),
                int(d_x),
                int(d_y),
                int(M),
                int(hidden_dim),
                int(inter_dim),
                ctypes.c_float(eps),
            )
        )
        if rc < 0:
            raise RuntimeError(f"nexus_gpu_ffn_block_bf16_x12_dev_bf16 failed rc={rc}")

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
