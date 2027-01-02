"""Zero-copy ctypes FFI bindings for NEXUS v44.0 SINGULARITY native libraries.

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
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

# BF16 progressive lossless modes
NEXUS_MODE_X4 = 4
NEXUS_MODE_X6 = 6
NEXUS_MODE_X8 = 8
NEXUS_MODE_X12 = 12

# GGML quantization type IDs
NEXUS_QTYPE_Q4_0 = 2
NEXUS_QTYPE_Q8_0 = 8
NEXUS_QTYPE_Q2_K = 10
NEXUS_QTYPE_Q3_K = 11
NEXUS_QTYPE_Q4_K = 12
NEXUS_QTYPE_Q5_K = 13
NEXUS_QTYPE_Q6_K = 14
NEXUS_QTYPE_IQ2_XXS = 16
NEXUS_QTYPE_IQ2_XS = 17
NEXUS_QTYPE_IQ1_S = 19
NEXUS_QTYPE_IQ4_NL = 20
NEXUS_QTYPE_IQ3_S = 21
NEXUS_QTYPE_IQ2_S = 22
NEXUS_QTYPE_IQ4_XS = 23
NEXUS_QTYPE_MXFP4 = 39
NEXUS_QTYPE_NXQ4_H = 40
NEXUS_QTYPE_NXQ2_H = 41
NEXUS_QTYPE_Q2_0 = 42
NEXUS_QTYPE_NXQ2_E8 = 43
NEXUS_QTYPE_NXQ_MIX = 44
NEXUS_QTYPE_Q4_0_4X4 = 100

NEXUS_NXQ_OUTLIER_VAL_F32 = 0
NEXUS_NXQ_OUTLIER_VAL_F16 = 1

_NXQ_FWHT32_INV_SQRT = np.float32(0.17677669529663688)
_NXQ4_LUT_I8 = np.array(
    [-104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104],
    dtype=np.float32,
)
_NXQ4_INV_SCALE = np.float32(1.0 / 38.2)
_NXQ4_LEVELS = (_NXQ4_LUT_I8 * _NXQ4_INV_SCALE).astype(np.float32)
_NXQ2_LUT_I8 = np.array([-100, -30, 30, 100], dtype=np.float32)
_NXQ2_INV_SCALE = np.float32(1.5104176 / 100.0)
_NXQ2_LEVELS = (_NXQ2_LUT_I8 * _NXQ2_INV_SCALE).astype(np.float32)

_NXQ2_E8_INV_SCALE = np.float32(1.0 / 64.0)
_NXQ2_E8_ALPHA2 = np.float32(19.0 / 32.0)
_NXQ_MIX_MAGIC = 0x584D584E  # "NXMX" LE
_NXQ_MIX_VERSION = 1
_NXQ_MIX_HDR_STRUCT = struct.Struct("<IIIIIIII")  # 32B header: magic,ver,rows,cols,flags,n4,n2,rsv0
_NXQ_MIX_FLAG_FWHT = 1
_NXQ_MIX_FLAG_EXACT_DD = 2
_NXQ_SIGN_SEED = np.uint64(0x4E58514841443332)
_NXQ_SIGN_CACHE: dict[int, np.ndarray] = {}

_E8_C1_I8: Optional[np.ndarray] = None
_E8_C2_I8: Optional[np.ndarray] = None
_E8_C1_F32: Optional[np.ndarray] = None
_E8_C2_F32: Optional[np.ndarray] = None
_E8_T1_IDX_LUT: Optional[np.ndarray] = None

# KV cache storage format IDs (exact locked ABI enum)
NEXUS_KV_F32 = 0
NEXUS_KV_BF16 = 1
NEXUS_KV_Q4_G32 = 2
NEXUS_KV_K8V4 = 3
NEXUS_KV_Q8_G32 = 4
NEXUS_KV_NXQ4_H = 5
NEXUS_KV_NXQ2_H = 6
NEXUS_KV_NXQ2_E8 = 7

# v49.0 SOVEREIGN C-ABI constants
NEXUS_TOK_MODE_BPE = 0
NEXUS_TOK_MODE_BYTE_BPE = 1
NEXUS_TOK_MODE_UNIGRAM = 2

NEXUS_RT_KV_FP32 = 0
NEXUS_RT_KV_NXQ4_PARSEVAL = 1
NEXUS_RT_KV_NXQ2_E8_PARS = 2
NEXUS_RT_KV_DISK_PAGED = 3

# Quantization block geometry: (block_elems, block_bytes)
_QUANT_GEOM: dict[int, tuple[int, int]] = {
    NEXUS_QTYPE_Q4_0: (32, 18),
    NEXUS_QTYPE_Q8_0: (32, 34),
    NEXUS_QTYPE_Q4_K: (256, 144),
    NEXUS_QTYPE_Q5_K: (256, 176),
    NEXUS_QTYPE_Q6_K: (256, 210),
    NEXUS_QTYPE_IQ2_XXS: (256, 66),
    NEXUS_QTYPE_IQ2_XS: (256, 74),
    NEXUS_QTYPE_IQ1_S: (256, 50),
    NEXUS_QTYPE_IQ4_NL: (32, 18),
    NEXUS_QTYPE_IQ3_S: (256, 110),
    NEXUS_QTYPE_IQ2_S: (256, 82),
    NEXUS_QTYPE_IQ4_XS: (256, 136),
    NEXUS_QTYPE_MXFP4: (32, 17),
    NEXUS_QTYPE_NXQ4_H: (32, 18),
    NEXUS_QTYPE_NXQ2_H: (32, 10),
    NEXUS_QTYPE_Q2_0: (64, 18),
    NEXUS_QTYPE_NXQ2_E8: (32, 10),
    NEXUS_QTYPE_Q4_0_4X4: (32, 18),
}

_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_CORE_LIB: Optional[ctypes.CDLL] = None
_CORE_LIB_PATH: Optional[str] = None
_CORE_LIB_PROBED: bool = False
_CORE_LIB_GEN: int = 0
_FN_F32_TO_BF16_U16 = None
_FN_GGML_MUL_MAT = None
_FN_SAM_PROPOSE = None
_FN_SAM_EXTEND_BATCH = None
_FN_SAM_EXTEND_ONE = None
_SAM_TLS = threading.local()
_CLOUD_LIB: Optional[ctypes.CDLL] = None
_CLOUD_LIB_PATH: Optional[str] = None

# v38.0 HELIOS C-ABI constants
NEXUS_Q4_HEAD_MODE_ORTHO = 1
NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS = 2
NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE = 8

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


class NexusVaultCopyCursorC(ctypes.Structure):
    _fields_ = [
        ("next_unique_idx", ctypes.c_uint64),
        ("tmp_write_offset", ctypes.c_uint64),
        ("max_chunk_bytes", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
    ]


class NexusSpecTreeBufC(ctypes.Structure):
    _fields_ = [
        ("token_ids", ctypes.c_int32 * 64),
        ("parents", ctypes.c_int32 * 64),
        ("depths", ctypes.c_uint8 * 64),
        ("is_sam", ctypes.c_uint8 * 64),
        ("src_mask", ctypes.c_uint8 * 64),
        ("pad", ctypes.c_uint8 * 64),
        ("anc_masks", ctypes.c_uint64 * 64),
        ("node_probs", ctypes.c_float * 64),
        ("num_nodes", ctypes.c_uint32),
        ("sam_period", ctypes.c_uint32),
        ("sam_match_len", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


NEXUS_POOL_FLAG_DECODE = 1
NEXUS_POOL_FLAG_GUIDED = 2
NEXUS_POOL_FLAG_ALLOW_STEAL = 4
NEXUS_POOL_FLAG_TAIL_FETCHADD = 8
NEXUS_FFN_ACT_EXACT_SILU = 0
NEXUS_FFN_ACT_FAST_SILU = 1
NEXUS_FFN_SPARSE_CLUSTER_TOKENS = 1
NEXUS_NXAR_ENC_FORCE_V8 = 1
NEXUS_NXAR_ENC_FAST_HIST = 2
NEXUS_NXAR_ENC_FORCE_V9 = 4
NEXUS_DB_PRED_MASK_P3 = 1 << 3
NEXUS_DB_PRED_MASK_P4 = 1 << 4
NEXUS_DB_PRED_MASK_P5 = 1 << 5
NEXUS_COMPACT_FLAG_COPY_ONLY = 16
NEXUS_TREE_SRC_SAM = 1 << 0
NEXUS_TREE_SRC_HYPER_NG = 1 << 1
NEXUS_TREE_SRC_JACOBI = 1 << 2
NEXUS_TREE_SRC_HEAD_TOPK = 1 << 3
NEXUS_TREE_SRC_NGRAM_K4V = 1 << 4


class NexusGpuTransformerLayerDescC(ctypes.Structure):
    _fields_ = [
        ("ln1_buf", ctypes.c_uint64),
        ("ln2_buf", ctypes.c_uint64),
        ("qkv_tid", ctypes.c_uint64),
        ("qkv_bias_buf", ctypes.c_uint64),
        ("q_tid", ctypes.c_uint64),
        ("k_tid", ctypes.c_uint64),
        ("v_tid", ctypes.c_uint64),
        ("o_tid", ctypes.c_uint64),
        ("qb_buf", ctypes.c_uint64),
        ("kb_buf", ctypes.c_uint64),
        ("vb_buf", ctypes.c_uint64),
        ("gate_up_tid", ctypes.c_uint64),
        ("gate_tid", ctypes.c_uint64),
        ("up_tid", ctypes.c_uint64),
        ("down_tid", ctypes.c_uint64),
        ("kc_buf", ctypes.c_uint64),
        ("vc_buf", ctypes.c_uint64),
    ]


class NexusGpuTransformerWorkDescC(ctypes.Structure):
    _fields_ = [
        ("d_x", ctypes.c_uint64),
        ("d_norm", ctypes.c_uint64),
        ("d_q", ctypes.c_uint64),
        ("d_k", ctypes.c_uint64),
        ("d_v", ctypes.c_uint64),
        ("d_attn", ctypes.c_uint64),
        ("d_gate", ctypes.c_uint64),
        ("d_up", ctypes.c_uint64),
        ("d_logits", ctypes.c_uint64),
        ("final_norm_buf", ctypes.c_uint64),
        ("lm_head_tid", ctypes.c_uint64),
        ("H", ctypes.c_uint32),
        ("F", ctypes.c_uint32),
        ("V", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
    ]


_SPEC_TLS = threading.local()


class NexusHeadStatsC(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("survivors", ctypes.c_uint32),
        ("topk", ctypes.c_uint32),
        ("pruned_pct", ctypes.c_double),
        ("stage1_ms", ctypes.c_double),
        ("stage2_ms", ctypes.c_double),
    ]


# v30.0 HYPERION DegenerationGuard reason codes (locked C-ABI enum)
NEXUS_GUARD_OK = 0
NEXUS_GUARD_REPEAT_SINGLE = 1
NEXUS_GUARD_REPEAT_SHORT = 2
NEXUS_GUARD_REPEAT_LONG = 3
NEXUS_GUARD_REPEAT_NGRAM16 = 4
NEXUS_GUARD_WS_COLLAPSE = 5
NEXUS_GUARD_NL_COLLAPSE = 6
NEXUS_GUARD_TABLE_STRUCT = 7
NEXUS_GUARD_EMPTY_TABLE_ROWS = 8
NEXUS_GUARD_PIPE_DENSITY = 9
NEXUS_GUARD_EMPTY_LOGITS = 10
NEXUS_GUARD_NAN_INF_LOGITS = 11
NEXUS_GUARD_CONST_LOGITS = 12

# v30.0 HYPERION Disk-KV descriptor flags
NEXUS_DISK_FLAG_VERIFY_HDR_CRC = 1

# v33.0 NOVA Core Policy & GGML Bridge enums (exact locked C-ABI)
NEXUS_CORE_POLICY_AUTO = 0
NEXUS_CORE_POLICY_BIG_ONLY = 1
NEXUS_CORE_POLICY_ALL = 2

NEXUS_GGML_F32 = 0
NEXUS_GGML_Q4_0 = 2
NEXUS_GGML_Q8_0 = 8
NEXUS_GGML_Q4_K = 12
NEXUS_GGML_Q6_K = 14
NEXUS_GGML_IQ2_XXS = 16
NEXUS_GGML_IQ2_XS = 17
NEXUS_GGML_IQ1_S = 19
NEXUS_GGML_IQ3_S = 21
NEXUS_GGML_IQ4_XS = 23
NEXUS_GGML_BF16 = 30

_NXST_MAGIC_V33 = b"NXST3301"
_NXST_HDR_V33 = struct.Struct("<8sB3sQI")  # 24B: magic, flags, rsv[3], orig_bytes, body_crc32

_tl_nxar_enc_buf = threading.local()


def _get_core_lib() -> Optional[ctypes.CDLL]:
    lib = _CORE_LIB
    if lib is not None:
        return lib
    if _CORE_LIB_PROBED:
        return None
    return load_core_lib()


def _get_nxar_enc_buf(cap: int) -> np.ndarray:
    buf = getattr(_tl_nxar_enc_buf, "buf", None)
    if buf is None or int(buf.size) < cap:
        new_cap = cap if buf is None else max(cap, int(buf.size) * 2)
        buf = np.empty(new_cap, dtype=np.uint8)
        _tl_nxar_enc_buf.buf = buf
    return buf


class NexusPleReaderStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusPleReaderStats`."""

    _fields_ = [
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("n_rows", ctypes.c_uint32),
        ("row_elems", ctypes.c_uint32),
        ("ggml_type", ctypes.c_uint32),
        ("cache_slots", ctypes.c_uint32),
    ]


class NexusSparseOutliersC(ctypes.Structure):
    """Exact 48-byte C-ABI mirror of `NexusSparseOutliers`."""

    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("nnz", ctypes.c_uint32),
        ("val_type", ctypes.c_uint32),
        ("row_ptr", ctypes.c_void_p),
        ("col_idx", ctypes.c_void_p),
        ("val_f32", ctypes.c_void_p),
        ("val_f16", ctypes.c_void_p),
    ]


class NexusNxqMixInfoC(ctypes.Structure):
    """Exact C-ABI mirror of `NexusNxqMixInfo`."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n4_blocks", ctypes.c_uint32),
        ("n2_blocks", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint64),
        ("eff_bpw", ctypes.c_double),
    ]


class NexusNxqShadowLayerDescC(ctypes.Structure):
    """Exact C-ABI mirror of `NexusNxqShadowLayerDesc` (16 ptrs + 2x int32 = 136B)."""

    _fields_ = [
        ("attn_norm_f32", ctypes.c_void_p),
        ("ffn_norm_f32", ctypes.c_void_p),
        ("wq_q", ctypes.c_void_p),
        ("wk_q", ctypes.c_void_p),
        ("wv_q", ctypes.c_void_p),
        ("wo_q", ctypes.c_void_p),
        ("wgate_q", ctypes.c_void_p),
        ("wup_q", ctypes.c_void_p),
        ("wdown_q", ctypes.c_void_p),
        ("oq", ctypes.POINTER(NexusSparseOutliersC)),
        ("ok", ctypes.POINTER(NexusSparseOutliersC)),
        ("ov", ctypes.POINTER(NexusSparseOutliersC)),
        ("oo", ctypes.POINTER(NexusSparseOutliersC)),
        ("ogate", ctypes.POINTER(NexusSparseOutliersC)),
        ("oup", ctypes.POINTER(NexusSparseOutliersC)),
        ("odown", ctypes.POINTER(NexusSparseOutliersC)),
        ("qtype", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class NexusCpuTopologyC(ctypes.Structure):
    """Exact ABI mirror of C `NexusCpuTopology` (`<IIIIIIiI`, 32 bytes)."""

    _fields_ = [
        ("total_cores", ctypes.c_uint32),
        ("big_cores", ctypes.c_uint32),
        ("little_cores", ctypes.c_uint32),
        ("is_heterogeneous", ctypes.c_uint32),
        ("max_freq_mhz", ctypes.c_uint32),
        ("min_freq_mhz", ctypes.c_uint32),
        ("active_policy", ctypes.c_int32),
        ("decode_threads", ctypes.c_uint32),
    ]


class NexusAsyncVaultStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusAsyncVaultStats` (9 x uint64 = 72 bytes)."""

    _fields_ = [
        ("l1_hits", ctypes.c_uint64),
        ("disk_hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("async_writes_queued", ctypes.c_uint64),
        ("async_writes_completed", ctypes.c_uint64),
        ("l1_bytes_used", ctypes.c_uint64),
        ("l1_budget_bytes", ctypes.c_uint64),
        ("raw_bypass_count", ctypes.c_uint64),
        ("compressed_count", ctypes.c_uint64),
    ]


class NexusSpecGateConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusSpecGateConfig` (24 bytes with natural 8B align)."""

    _fields_ = [
        ("has_recurrent_state", ctypes.c_uint32),
        ("ssm_state_bytes", ctypes.c_uint64),
        ("max_draft_len", ctypes.c_uint32),
        ("min_net_speedup", ctypes.c_float),
    ]


NexusCpuTopology = NexusCpuTopologyC
NexusAsyncVaultStats = NexusAsyncVaultStatsC
NexusSpecGateConfig = NexusSpecGateConfigC


class NexusGuardResultC(ctypes.Structure):
    """Exact ABI mirror of C `NexusGuardResult` (40 bytes on x64/ARM64)."""

    _fields_ = [
        ("ok", ctypes.c_int32),
        ("reason_code", ctypes.c_int32),
        ("trigger_index", ctypes.c_uint32),
        ("trim_chars", ctypes.c_uint32),
        ("trim_tokens", ctypes.c_uint32),
        ("detail_a", ctypes.c_int64),
        ("detail_b", ctypes.c_int64),
    ]


class NexusDiskPageDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusDiskPageDesc` (32 bytes on x64/ARM64)."""

    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("physical_bytes", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("start_tok", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("mode_id", ctypes.c_uint8),
        ("codec_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    ]


NexusGuardResult = NexusGuardResultC
NexusDiskPageDesc = NexusDiskPageDescC


# ---------------------------------------------------------------------------
# v37.0 SOLARIS C-ABI Structs
# ---------------------------------------------------------------------------
NEXUS_COMPACT_FLAG_VERIFY_CRC = 1
NEXUS_COMPACT_FLAG_FSYNC = 2
NEXUS_COMPACT_FLAG_COMMIT = 4


class NexusSamProposalC(ctypes.Structure):
    _fields_ = [
        ("out_len", ctypes.c_uint32),
        ("matched_len", ctypes.c_uint32),
        ("period", ctypes.c_uint32),
        ("rollovers", ctypes.c_uint32),
    ]


class NexusVaultLiveEntryC(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("page_id", ctypes.c_uint64),
        ("old_offset", ctypes.c_uint64),
        ("layer_idx", ctypes.c_uint32),
        ("logical_bytes", ctypes.c_uint32),
        ("physical_bytes", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint16),
        ("pin_count", ctypes.c_uint16),
        ("mode_id", ctypes.c_uint8),
        ("codec_id", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
    ]


class NexusVaultCompactStatsC(ctypes.Structure):
    _fields_ = [
        ("old_slab_bytes", ctypes.c_uint64),
        ("new_slab_bytes", ctypes.c_uint64),
        ("new_wal_bytes", ctypes.c_uint64),
        ("reclaimed_bytes", ctypes.c_uint64),
        ("dedup_frames", ctypes.c_uint64),
        ("wal_crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("fail_page_id", ctypes.c_uint64),
    ]


class NexusDiskPageDesc64C(ctypes.Structure):
    """Exact ABI mirror of C `NexusDiskPageDesc64` (32 bytes, zero padding)."""

    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("start_tok", ctypes.c_uint64),
        ("physical_bytes", ctypes.c_uint32),
        ("num_tokens", ctypes.c_uint32),
        ("payload_crc32", ctypes.c_uint32),
        ("mode_id", ctypes.c_uint8),
        ("codec_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    ]


NexusSamProposal = NexusSamProposalC
NexusVaultLiveEntry = NexusVaultLiveEntryC
NexusVaultCompactStats = NexusVaultCompactStatsC
NexusDiskPageDesc64 = NexusDiskPageDesc64C

# ---- NEXUS v41.0 TITAN Constants & C-ABI Structs ----
NEXUS_MOE_FLAG_EXACT_SILU = 0
NEXUS_MOE_FLAG_FAST_SILU = 1 << 0
NEXUS_MOE_FLAG_ACCUMULATE = 1 << 1
NEXUS_MOE_FLAG_BF16X_CORE_ONLY = 1 << 2
NEXUS_MOE_FLAG_BF16X_SKIM_50 = 1 << 3

NEXUS_MLA_MASK_NONE = 0
NEXUS_MLA_MASK_CAUSAL = 1
NEXUS_MLA_MASK_TREE = 2
NEXUS_DISK_MODE_MLA_LATENT_BF16 = 7

NEXUS_DRAFT_VIEW_X8_CORE = 0
NEXUS_DRAFT_VIEW_X8_SKIM_BLOCKS = 1

NEXUS_SPEC_REGIME_BYPASS = 0
NEXUS_SPEC_REGIME_LINEAR_ONLY = 1
NEXUS_SPEC_REGIME_FULL_TREE = 2

NEXUS_MOE_FMT_Q4_0 = 2
NEXUS_MOE_FMT_Q8_0 = 8
NEXUS_MOE_FMT_Q2_K = 10
NEXUS_MOE_FMT_Q3_K = 11
NEXUS_MOE_FMT_Q4_K = 12
NEXUS_MOE_FMT_Q5_K = 13
NEXUS_MOE_FMT_Q6_K = 14
NEXUS_MOE_FMT_IQ2_XXS = 16
NEXUS_MOE_FMT_IQ2_XS = 17
NEXUS_MOE_FMT_IQ1_S = 19
NEXUS_MOE_FMT_IQ4_NL = 20
NEXUS_MOE_FMT_IQ3_S = 21
NEXUS_MOE_FMT_IQ2_S = 22
NEXUS_MOE_FMT_IQ4_XS = 23
NEXUS_MOE_FMT_NXQ4_H = 40
NEXUS_MOE_FMT_NXQ2_H = 41
NEXUS_MOE_FMT_NXQ2_E8 = 43
NEXUS_MOE_FMT_Q4_0_4X4 = 100
NEXUS_MOE_FMT_BF16_X12 = 112

# v51.0 INFINITY GPU plugin capability flags (omni_cloud nexus_gpu_plugin_abi.h)
NEXUS_GPU_CAP_IQ4_NL = 1 << 23
NEXUS_GPU_CAP_FUSED_Q5K_IQ2S_FFN = 1 << 24
NEXUS_GPU_CAP_STREAM_FFN = 1 << 25
# v52.0 OMNIVERSAL GPU plugin capability flags & streaming layer dtype tags
NEXUS_GPU_CAP_RAW_BF16_KQUANTS = 1 << 26
NEXUS_LAYER_DTYPE_Q2_K = 24
NEXUS_LAYER_DTYPE_Q3_K = 25

NEXUS_MOE_TIER_VRAM = 0
NEXUS_MOE_TIER_RAM = 1
NEXUS_MOE_TIER_DISK = 2

NEXUS_MOE_DESC_PIN_SHARED = 1 << 0
NEXUS_MOE_DESC_VERIFY_CRC32 = 1 << 1
NEXUS_MOE_DESC_PRE_REPACKED = 1 << 2
NEXUS_MOE_SHARED_EXPERT_ID = 0xFFFFFFFF


class NexusMoeGemmStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeGemmStats` (24 bytes)."""

    _fields_ = [
        ("active_experts", ctypes.c_uint32),
        ("total_slots", ctypes.c_uint32),
        ("max_tokens_expert", ctypes.c_uint32),
        ("outer_parallel", ctypes.c_uint32),
        ("weight_bytes_read", ctypes.c_uint64),
    ]


class NexusSpecTreeV2BufC(ctypes.Structure):
    """Exact ABI mirror of C `NexusSpecTreeV2Buf`."""

    _fields_ = [
        ("base", NexusSpecTreeBufC),
        ("is_sparse_dist", ctypes.c_uint8 * 64),
        ("top_s", ctypes.c_uint16 * 64),
        ("draft_top_ids", ctypes.c_int32 * (64 * 64)),
        ("draft_top_probs", ctypes.c_float * (64 * 64)),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("reserved_v2", ctypes.c_uint32),
    ]


class NexusMoeExpertDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeExpertDesc` (64 bytes)."""

    _fields_ = [
        ("layer_id", ctypes.c_uint32),
        ("expert_id", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("fmt", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("gate_rel_off", ctypes.c_uint64),
        ("up_rel_off", ctypes.c_uint64),
        ("down_rel_off", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
    ]


class NexusMoeConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeConfig` (56 bytes)."""

    _fields_ = [
        ("vram_budget_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("num_layers", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("io_workers", ctypes.c_uint32),
        ("use_direct_io", ctypes.c_uint32),
        ("pin_host_memory", ctypes.c_uint32),
        ("lookahead_extra", ctypes.c_uint32),
        ("lookahead_min_prob", ctypes.c_float),
        ("wtinylfu_window_pct", ctypes.c_uint32),
        ("vram_promo_hysteresis", ctypes.c_uint32),
    ]


class NexusMoeHypervisorStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeHypervisorStats` (104 bytes)."""

    _fields_ = [
        ("tier0_vram_hits", ctypes.c_uint64),
        ("tier1_ram_hits", ctypes.c_uint64),
        ("tier2_disk_faults", ctypes.c_uint64),
        ("prefetch_submitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("prefetch_inflight_join", ctypes.c_uint64),
        ("prefetch_cancelled", ctypes.c_uint64),
        ("wtinylfu_rejections", ctypes.c_uint64),
        ("vram_promotions", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("disk_stall_ms", ctypes.c_double),
        ("tier0_bytes_used", ctypes.c_uint64),
        ("tier1_bytes_used", ctypes.c_uint64),
    ]


NexusMoeGemmStats = NexusMoeGemmStatsC
NexusSpecTreeV2Buf = NexusSpecTreeV2BufC
NexusMoeExpertDesc = NexusMoeExpertDescC
NexusMoeConfig = NexusMoeConfigC
NexusMoeHypervisorStats = NexusMoeHypervisorStatsC

# ---- NEXUS v42.0 OMEGA Constants & C-ABI Structs ----
NEXUS_FA_OUT_LAYOUT_HQ_NQ_D = 0
NEXUS_FA_OUT_LAYOUT_NQ_HQ_D = 1

NEXUS_SSM_MODE_HYBRID_EXACT = 0
NEXUS_SSM_MODE_BIT_EXACT_COW = 1
NEXUS_SSM_MODE_INVERSE_ONLY = 2
NEXUS_SSM_RC_OK = 0
NEXUS_SSM_RC_COW_BUDGET_FULL = 1
NEXUS_SSM_RC_SINGULAR_ALPHA = -3

NEXUS_SPEC_STRAT_BYPASS = 0
NEXUS_SPEC_STRAT_NGRAM_K4V = 1
NEXUS_SPEC_STRAT_SAM = 2
NEXUS_SPEC_STRAT_SELF_SPEC_MTP_TREE = 3
NEXUS_SPEC_STRAT_QUANT_SHADOW = 4

NEXUS_HW_TIER_AUTO = 0
NEXUS_HW_TIER_WEAK_CPU_EDGE = 1
NEXUS_HW_TIER_DESKTOP_CPU = 2
NEXUS_HW_TIER_GPU_OR_HIGH_BW = 3

NEXUS_ARCH_DENSE = 0
NEXUS_ARCH_MOE = 1
NEXUS_ARCH_HYBRID_SSM_NO_ROLLBACK = 2
NEXUS_ARCH_HYBRID_SSM_REVERSIBLE = 3
NEXUS_ARCH_HYBRID_SSM_RING_TREE = 4

NEXUS_PS_CODEC_RAW = 0
NEXUS_PS_CODEC_NXST3301 = 1
NEXUS_PS_CODEC_DELTA_BP_P5 = 4
NEXUS_PS_CODEC_NXAR_V9 = 5


class NexusNgramK4VTop4C(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_int32 * 4),
        ("counts", ctypes.c_uint16 * 4),
        ("total_cnt", ctypes.c_uint16),
        ("recency", ctypes.c_uint32 * 4),
        ("used", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


class NexusNgramK4VStatsC(ctypes.Structure):
    _fields_ = [
        ("num_slots", ctypes.c_uint32),
        ("slots_used", ctypes.c_uint32),
        ("table_bytes", ctypes.c_uint64),
        ("updates", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
    ]


class NexusSsmSpecConfigC(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_uint32),
        ("num_heads", ctypes.c_uint32),
        ("d_k", ctypes.c_uint32),
        ("d_v", ctypes.c_uint32),
        ("conv_dim", ctypes.c_uint32),
        ("conv_width", ctypes.c_uint32),
        ("max_draft_k", ctypes.c_uint32),
        ("alpha_is_vector", ctypes.c_uint32),
        ("mode", ctypes.c_int32),
        ("alpha_min", ctypes.c_float),
        ("prod_alpha_min", ctypes.c_float),
        ("cow_budget_bytes", ctypes.c_uint64),
    ]


class NexusSsmSpecStatsC(ctypes.Structure):
    _fields_ = [
        ("full_state_bytes", ctypes.c_uint64),
        ("delta_log_bytes", ctypes.c_uint64),
        ("cow_bytes_used", ctypes.c_uint64),
        ("cow_bytes_peak", ctypes.c_uint64),
        ("waves_total", ctypes.c_uint64),
        ("inv_head_rollbacks", ctypes.c_uint64),
        ("cow_head_rollbacks", ctypes.c_uint64),
        ("replay_head_rollbacks", ctypes.c_uint64),
        ("zero_copy_commits", ctypes.c_uint64),
        ("max_cond_amp", ctypes.c_float),
        ("mem_reduction_ratio", ctypes.c_float),
    ]


class NexusSpecRouterConfigC(ctypes.Structure):
    _fields_ = [
        ("hw_tier", ctypes.c_int32),
        ("arch_class", ctypes.c_int32),
        ("has_mtp_or_self_drafter", ctypes.c_uint32),
        ("ssm_state_bytes", ctypes.c_uint64),
        ("max_draft_k", ctypes.c_uint32),
        ("min_net_speedup", ctypes.c_float),
        ("ema_decay", ctypes.c_float),
        ("canary_base_cooldown", ctypes.c_uint32),
        ("canary_max_cooldown", ctypes.c_uint32),
    ]


class NexusSpecRouterDecisionC(ctypes.Structure):
    _fields_ = [
        ("strategy", ctypes.c_int32),
        ("recommended_k", ctypes.c_uint32),
        ("regime", ctypes.c_int32),
        ("is_probe", ctypes.c_int32),
        ("expected_speedup", ctypes.c_float),
        ("ema_t_ar_m1_ms", ctypes.c_float),
        ("ema_accept_len", ctypes.c_float),
    ]


class NexusSpecArmTelemetryC(ctypes.Structure):
    _fields_ = [
        ("ema_t_draft_ms", ctypes.c_float),
        ("ema_t_verify_ms", ctypes.c_float),
        ("ema_t_rollback_ms", ctypes.c_float),
        ("ema_accept_len", ctypes.c_float),
        ("net_speedup", ctypes.c_float),
        ("pulls", ctypes.c_uint32),
        ("blacklisted", ctypes.c_uint32),
    ]


class NexusSpecRouterTelemetryC(ctypes.Structure):
    _fields_ = [
        ("arms", NexusSpecArmTelemetryC * 4),
        ("active_strategy", ctypes.c_int32),
        ("detected_hw_tier", ctypes.c_int32),
        ("ema_t_ar_m1_ms", ctypes.c_float),
        ("demotions", ctypes.c_uint32),
        ("promotions", ctypes.c_uint32),
        ("bypass_steps", ctypes.c_uint32),
    ]


class NexusPrefixSlotHeaderC(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("page_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("kv_mode_id", ctypes.c_uint8),
        ("ssm_codec_id", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("slot_hash", ctypes.c_uint8 * 16),
        ("parent_hash", ctypes.c_uint8 * 16),
        ("model_fp_hash", ctypes.c_uint8 * 16),
        ("prefix_tokens", ctypes.c_uint64),
        ("parent_tokens", ctypes.c_uint64),
        ("delta_blocks", ctypes.c_uint32),
        ("tail_tokens", ctypes.c_uint32),
        ("ssm_raw_bytes", ctypes.c_uint64),
        ("ssm_comp_bytes", ctypes.c_uint64),
        ("ssm_slab_off", ctypes.c_uint64),
        ("ssm_crc32", ctypes.c_uint32),
        ("header_crc32", ctypes.c_uint32),
        ("body_crc32", ctypes.c_uint32),
        ("body_bytes", ctypes.c_uint32),
    ]


NexusNgramK4VTop4 = NexusNgramK4VTop4C
NexusNgramK4VStats = NexusNgramK4VStatsC
NexusSsmSpecConfig = NexusSsmSpecConfigC
NexusSsmSpecStats = NexusSsmSpecStatsC
NexusSpecRouterConfig = NexusSpecRouterConfigC
NexusSpecRouterDecision = NexusSpecRouterDecisionC
NexusSpecArmTelemetry = NexusSpecArmTelemetryC
NexusSpecRouterTelemetry = NexusSpecRouterTelemetryC
NexusPrefixSlotHeader = NexusPrefixSlotHeaderC

# ---- NEXUS v43.0 SUPERNOVA Constants & C-ABI Structs ----
NXLS_MAGIC_V43 = b"NXLS4300"
NXLS_VERSION_V43 = 1
NXLS_HEADER_SIZE = 64
NXLS_CODEC_RAW = 0
NXLS_CODEC_NXAR = 1
NXLS_CODEC_ZLIB = 2

NXLS_DTYPE_F32 = 0
NXLS_DTYPE_BF16 = 1
NXLS_DTYPE_BF16_X12 = 2
NXLS_DTYPE_Q4_0 = 3
NXLS_DTYPE_Q4_0_4X4 = 4
NXLS_DTYPE_Q8_0 = 5
NXLS_DTYPE_Q6_K = 6
NXLS_DTYPE_IQ3_S = 7
NXLS_DTYPE_IQ2_XXS = 8
NXLS_DTYPE_IQ2_XS = 9
NXLS_DTYPE_IQ1_S = 10
NXLS_DTYPE_RAW = 11
NXLS_DTYPE_Q4_K = 12
NXLS_DTYPE_Q5_K = 13
NXLS_DTYPE_IQ4_NL = 20
NXLS_DTYPE_IQ2_S = 22
NXLS_DTYPE_IQ4_XS = 23
NXLS_DTYPE_NXQ4_H = 40
NXLS_DTYPE_NXQ2_H = 41
NXLS_DTYPE_NXQ2_E8 = 43
NXLS_DTYPE_NXQ_MIX = 44

_NXLS_HDR_V43 = struct.Struct("<8sIIQQQQIIII")   # 64 B exact
_NXLS_DESC_V43 = struct.Struct("<QIIIIQQQIIQ")   # 64 B exact


class NexusLayerRecordDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusLayerRecordDesc` (64 bytes)."""

    _fields_ = [
        ("record_id", ctypes.c_uint64),
        ("codec", ctypes.c_uint32),
        ("dtype_tag", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("disk_bytes", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_uint64),
        ("crc32", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64),
    ]


class NexusLayerStreamerStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusLayerStreamerStats` (128 bytes)."""

    _fields_ = [
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_bytes_peak", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("slab_disk_bytes", ctypes.c_uint64),
        ("slab_raw_bytes", ctypes.c_uint64),
        ("num_records", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("raw_bytes_served", ctypes.c_uint64),
        ("prefetch_submitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("hot_hits", ctypes.c_uint64),
        ("cold_faults", ctypes.c_uint64),
        ("crc_checks", ctypes.c_uint64),
        ("crc_errors", ctypes.c_uint64),
        ("io_wait_ms", ctypes.c_double),
        ("nxar_decode_ms", ctypes.c_double),
    ]


NexusLayerRecordDesc = NexusLayerRecordDescC
NexusLayerStreamerStats = NexusLayerStreamerStatsC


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
    lib = _get_core_lib()
    fn = _FN_F32_TO_BF16_U16
    if lib is not None and fn is not None:
        out = np.empty(x.shape, dtype=np.uint16)
        if x.size == 0:
            return out
        rc = int(fn(x.ctypes.data, int(x.size), out.ctypes.data))
        if rc == 0:
            return out
    u32 = x.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    # Preserve NaNs by avoiding overflow into infinity on quiet/signaling NaN payloads.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return np.ascontiguousarray(out, dtype=np.uint16)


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


class _NexusWeightViewC(ctypes.Structure):
    """Exact ABI mirror of C `NexusWeightView` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("qtype", ctypes.c_int32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint64),
        ("outliers_or_null", ctypes.POINTER(NexusSparseOutliersC)),
    ]


class _NexusRuntimeDenseLayerDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusRuntimeDenseLayerDesc` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("attn_norm", ctypes.c_void_p),
        ("ffn_norm", ctypes.c_void_p),
        ("w_qkv", _NexusWeightViewC),
        ("w_q", _NexusWeightViewC),
        ("w_k", _NexusWeightViewC),
        ("w_v", _NexusWeightViewC),
        ("w_o", _NexusWeightViewC),
        ("w_gate", _NexusWeightViewC),
        ("w_up", _NexusWeightViewC),
        ("w_down", _NexusWeightViewC),
    ]


class _NexusRuntimeDenseConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusRuntimeDenseConfig` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("kv_mode", ctypes.c_int32),
    ]


class _NexusGenerateParamsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusGenerateParams` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("eos_token_id", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("enable_guard", ctypes.c_int32),
        ("enable_spec_ngram", ctypes.c_int32),
        ("max_draft_len", ctypes.c_uint32),
    ]


class _NexusGenerateStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusGenerateStats` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("prompt_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("verify_calls", ctypes.c_uint32),
        ("accepted_draft_tokens", ctypes.c_uint32),
        ("guard_stopped", ctypes.c_uint32),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
    ]


class _NexusHybridLayerDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusHybridLayerDesc` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("layer_kind", ctypes.c_uint32),
        ("attn_norm", ctypes.c_void_p),
        ("ffn_norm", ctypes.c_void_p),
        ("hc_attn_alpha", ctypes.c_void_p),
        ("hc_attn_beta", ctypes.c_void_p),
        ("hc_attn_hres", ctypes.c_void_p),
        ("hc_ffn_alpha", ctypes.c_void_p),
        ("hc_ffn_beta", ctypes.c_void_p),
        ("hc_ffn_hres", ctypes.c_void_p),
        ("w_q", _NexusWeightViewC),
        ("w_k", _NexusWeightViewC),
        ("w_v", _NexusWeightViewC),
        ("w_o", _NexusWeightViewC),
        ("n_idx_heads", ctypes.c_uint32),
        ("idx_dim", ctypes.c_uint32),
        ("budget_k", ctypes.c_uint32),
        ("sink_tokens", ctypes.c_uint32),
        ("local_window", ctypes.c_uint32),
        ("w_q_idx", ctypes.c_void_p),
        ("w_k_idx", ctypes.c_void_p),
        ("w_idx", ctypes.c_void_p),
        ("dn_heads", ctypes.c_uint32),
        ("dn_dk", ctypes.c_uint32),
        ("dn_dv", ctypes.c_uint32),
        ("dn_conv_w", ctypes.c_uint32),
        ("dn_w_fused", ctypes.c_void_p),
        ("dn_conv_w_ptr", ctypes.c_void_p),
        ("dn_a_log", ctypes.c_void_p),
        ("dn_dt_bias", ctypes.c_void_p),
        ("dn_norm_w", ctypes.c_void_p),
        ("dn_w_out", ctypes.c_void_p),
        ("w_gate", _NexusWeightViewC),
        ("w_up", _NexusWeightViewC),
        ("w_down", _NexusWeightViewC),
        ("moe_num_experts", ctypes.c_uint32),
        ("moe_top_k", ctypes.c_uint32),
        ("moe_inter_dim", ctypes.c_uint32),
        ("moe_shared_inter", ctypes.c_uint32),
        ("moe_norm_topk", ctypes.c_int32),
        ("moe_w_router", ctypes.c_void_p),
        ("moe_w_gate", ctypes.c_void_p),
        ("moe_w_up", ctypes.c_void_p),
        ("moe_w_down", ctypes.c_void_p),
        ("moe_sh_gate", ctypes.c_void_p),
        ("moe_sh_up", ctypes.c_void_p),
        ("moe_sh_down", ctypes.c_void_p),
        ("ple_dim", ctypes.c_uint32),
        ("ple_gate", ctypes.c_void_p),
        ("ple_proj", ctypes.c_void_p),
        ("ple_norm", ctypes.c_void_p),
    ]


class _NexusHybridConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusHybridConfig` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("hc_streams", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
    ]


class _NexusElasticLayerMetaC(ctypes.Structure):
    """Exact ABI mirror of C `NexusElasticLayerMeta` (v49.0 SOVEREIGN)."""

    _fields_ = [
        ("record_id", ctypes.c_uint64),
        ("qtype", ctypes.c_int32),
        ("qkv_off", ctypes.c_uint32),
        ("qkv_bytes", ctypes.c_uint32),
        ("qkv_rows", ctypes.c_uint32),
        ("qkv_cols", ctypes.c_uint32),
        ("o_off", ctypes.c_uint32),
        ("o_bytes", ctypes.c_uint32),
        ("o_rows", ctypes.c_uint32),
        ("o_cols", ctypes.c_uint32),
        ("gate_off", ctypes.c_uint32),
        ("gate_bytes", ctypes.c_uint32),
        ("gate_rows", ctypes.c_uint32),
        ("gate_cols", ctypes.c_uint32),
        ("up_off", ctypes.c_uint32),
        ("up_bytes", ctypes.c_uint32),
        ("up_rows", ctypes.c_uint32),
        ("up_cols", ctypes.c_uint32),
        ("down_off", ctypes.c_uint32),
        ("down_bytes", ctypes.c_uint32),
        ("down_rows", ctypes.c_uint32),
        ("down_cols", ctypes.c_uint32),
        ("attn_norm", ctypes.c_void_p),
        ("ffn_norm", ctypes.c_void_p),
    ]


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
    # v38.0 HELIOS C-ABI bindings
    _bind_opt(lib, "nexus_pool_set_idle_spin_us_v1", [ctypes.c_uint64], None)
    _bind_opt(lib, "nexus_pool_park_v1", [], None)
    # v39.0 ECLIPSE C-ABI bindings
    _bind_opt(lib, "nexus_pool_get_idle_spin_us_v1", [], ctypes.c_uint64)
    _bind_opt(lib, "nexus_pool_decode_threads_v2", [], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_gate_up_swiglu_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_qkv_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_repack_q4_0_to_4x4_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_unpack_4x4_to_q4_0_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0_4x4_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_4x4_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk_v2",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(NexusHeadStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_encode_bf16_ex",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_encode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_decode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_copy_step",
        [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(NexusVaultCopyCursorC), ctypes.c_void_p,
            ctypes.POINTER(NexusVaultCompactStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_kv_attend64_masked_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_jacobi_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_ngram_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_build_tree",
        [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(NexusSpecTreeBufC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_f32",
        [
            ctypes.POINTER(NexusSpecTreeBufC), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_ggml_try_head_topk_q4_0_4x4",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_spec_verify_tree_greedy_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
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
    # v38.0 HELIOS C-ABI bindings
    _bind_opt(lib, "nexus_pool_set_idle_spin_us_v1", [ctypes.c_uint64], None)
    _bind_opt(lib, "nexus_pool_park_v1", [], None)
    # v39.0 ECLIPSE C-ABI bindings
    _bind_opt(lib, "nexus_pool_get_idle_spin_us_v1", [], ctypes.c_uint64)
    _bind_opt(lib, "nexus_pool_decode_threads_v2", [], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_gate_up_swiglu_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_qkv_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_repack_q4_0_to_4x4_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_unpack_4x4_to_q4_0_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0_4x4_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_4x4_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk_v2",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(NexusHeadStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_encode_bf16_ex",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_encode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_decode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_copy_step",
        [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(NexusVaultCopyCursorC), ctypes.c_void_p,
            ctypes.POINTER(NexusVaultCompactStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_kv_attend64_masked_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_jacobi_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_ngram_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_build_tree",
        [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(NexusSpecTreeBufC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_f32",
        [
            ctypes.POINTER(NexusSpecTreeBufC), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_ggml_try_head_topk_q4_0_4x4",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_spec_verify_tree_greedy_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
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

    # v30.0 HYPERION C-ABI extensions (optional/lazy-bound for older DLL compatibility)
    _bind_opt(
        lib,
        "nexus_rans_lohi_decode_bf16_ex",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_zexp_compact_encode_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_zexp_compact_decode_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_bitmap_build_rank9_dir",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_bitmap_contains_and_rank_batch",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_guard_create",
        [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_guard_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_guard_reset", [ctypes.c_void_p, ctypes.c_int32], None)
    _bind_opt(
        lib,
        "nexus_guard_observe_one",
        [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(NexusGuardResultC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_guard_observe_batch",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(NexusGuardResultC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_guard_check_logits_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(NexusGuardResultC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_disk_slab_open", [ctypes.c_char_p, ctypes.c_int32], ctypes.c_void_p)
    _bind_opt(lib, "nexus_disk_slab_close", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_disk_kv_attend_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )


    # v32.0 AETHER locked C-ABI extensions (optional/lazy-bound for older DLL compatibility)
    _bind_opt(
        lib,
        "nexus_crc32_ieee_update_fast",
        [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t],
        ctypes.c_uint32,
    )
    _bind_opt(
        lib,
        "nexus_gemm_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rmsnorm_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rope_inplace_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_swiglu_act_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_encode_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_decode_bf16",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )

    # v33.0 NOVA locked C-ABI extensions (optional/lazy-bound for older DLL compatibility)
    _bind_opt(lib, "nexus_get_cpu_topology", [ctypes.POINTER(NexusCpuTopologyC)], ctypes.c_int32)
    _bind_opt(lib, "nexus_set_core_policy", [ctypes.c_int32], ctypes.c_int32)
    _bind_opt(lib, "nexus_get_core_policy", [], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_zexp_compact_attend_page_bf16_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v38.0 HELIOS C-ABI bindings
    _bind_opt(lib, "nexus_pool_set_idle_spin_us_v1", [ctypes.c_uint64], None)
    _bind_opt(lib, "nexus_pool_park_v1", [], None)
    # v39.0 ECLIPSE C-ABI bindings
    _bind_opt(lib, "nexus_pool_get_idle_spin_us_v1", [], ctypes.c_uint64)
    _bind_opt(lib, "nexus_pool_decode_threads_v2", [], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_gate_up_swiglu_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_qkv_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_repack_q4_0_to_4x4_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_unpack_4x4_to_q4_0_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0_4x4_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_4x4_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk_v2",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(NexusHeadStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_encode_bf16_ex",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_encode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_decode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_copy_step",
        [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(NexusVaultCopyCursorC), ctypes.c_void_p,
            ctypes.POINTER(NexusVaultCompactStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_kv_attend64_masked_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_jacobi_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_ngram_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_build_tree",
        [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(NexusSpecTreeBufC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_f32",
        [
            ctypes.POINTER(NexusSpecTreeBufC), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_ggml_try_head_topk_q4_0_4x4",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_spec_verify_tree_greedy_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_state_compress_fast",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_state_decompress_fast",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_nexter_trim_scratch", [], None)
    _bind_opt(
        lib,
        "nexus_ggml_try_mul_mat_f32",
        [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_rms_norm_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_swiglu_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_sparse_ffn_q4_0_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_ggml_supports_type", [ctypes.c_int32], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_async_vault_open",
        [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_async_vault_close", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_async_vault_put_async",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_async_vault_get",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
        ],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_async_vault_flush",
        [ctypes.c_void_p, ctypes.c_int32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_async_vault_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusAsyncVaultStatsC)],
        None,
    )
    # v35.0 QUASAR C-ABI extensions (optional/guarded for older DLL compatibility)
    global _FN_F32_TO_BF16_U16, _FN_GGML_MUL_MAT
    _FN_F32_TO_BF16_U16 = None
    if hasattr(lib, "nexus_f32_to_bf16_u16"):
        if _bind_opt(
            lib,
            "nexus_f32_to_bf16_u16",
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
            ctypes.c_int32,
        ):
            _FN_F32_TO_BF16_U16 = lib.nexus_f32_to_bf16_u16
    _FN_GGML_MUL_MAT = getattr(lib, "nexus_ggml_try_mul_mat_f32", None)
    _bind_opt(
        lib,
        "nexus_spec_recommend_draft_len",
        [
            ctypes.POINTER(NexusSpecGateConfigC),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    # v36.0 HYPERION C-ABI extensions (optional/lazy-bound for older DLL compatibility)
    _bind_opt(
        lib,
        "nexus_quant_mat_bytes",
        [ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_size_t,
    )
    _bind_opt(
        lib,
        "nexus_quant_repack_q4_0_to_4x4",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_unpack_4x4_to_q4_0",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attn_multihead_ex_f32",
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
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_head_topk_bf16x",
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
    _bind_opt(lib, "nexus_set_decode_max_m", [ctypes.c_uint32], ctypes.c_int32)
    _bind_opt(lib, "nexus_get_decode_max_m", [], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_bitmap_contains_and_rank_batch_u64",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v37.0 SOLARIS bindings
    _bind_opt(lib, "nexus_pool_num_threads_v1", [], ctypes.c_uint32)
    _bind_opt(lib, "nexus_isa_has_avx_vnni", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_isa_has_avx512_vnni", [], ctypes.c_int32)
    _bind_opt(lib, "nexus_isa_has_i8mm", [], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_q4_head_index_build",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_q4_head_index_free", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_head_q4_0_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_ggml_try_head_topk_q4_0",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
    _bind_opt(lib, "nexus_sam_create", [ctypes.c_uint32], ctypes.c_void_p)
    _bind_opt(lib, "nexus_sam_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_sam_reset", [ctypes.c_void_p, ctypes.c_int32], None)
    _bind_opt(
        lib,
        "nexus_sam_extend_one",
        [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sam_extend_batch",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sam_propose_with_period",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusSamProposalC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_sam_len", [ctypes.c_void_p], ctypes.c_uint32)
    _bind_opt(lib, "nexus_sam_rollovers", [ctypes.c_void_p], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_sam_get_tail",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_uint32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_slab",
        [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusVaultCompactStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_kv_attend64_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_zexp_compact_attend_page_bf16_f32_u64",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v38.0 HELIOS C-ABI bindings
    _bind_opt(lib, "nexus_pool_set_idle_spin_us_v1", [ctypes.c_uint64], None)
    _bind_opt(lib, "nexus_pool_park_v1", [], None)
    # v39.0 ECLIPSE C-ABI bindings
    _bind_opt(lib, "nexus_pool_get_idle_spin_us_v1", [], ctypes.c_uint64)
    _bind_opt(lib, "nexus_pool_decode_threads_v2", [], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_gate_up_swiglu_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_qkv_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_repack_q4_0_to_4x4_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_quant_unpack_4x4_to_q4_0_inplace",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_q4_0_4x4_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_4x4_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk_v2",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(NexusHeadStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_rans_lohi_encode_bf16_ex",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_encode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_delta_bp_decode_bf16_ex",
        [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_copy_step",
        [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(NexusVaultCopyCursorC), ctypes.c_void_p,
            ctypes.POINTER(NexusVaultCompactStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_kv_attend64_masked_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_jacobi_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_ngram_record",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_build_tree",
        [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(NexusSpecTreeBufC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_f32",
        [
            ctypes.POINTER(NexusSpecTreeBufC), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_q4_head_index_build_v2",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_head_q4_0_4x4_certified_topk",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_ggml_try_head_topk_q4_0_4x4",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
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
        "nexus_spec_verify_tree_greedy_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    # v40.0 CHRONOS core extensions
    _bind_opt(lib, "nexus_pool_set_barrier_spin_us_v2", [ctypes.c_uint64], None)
    _bind_opt(lib, "nexus_pool_set_cooldown_enabled_v2", [ctypes.c_int32], None)
    _bind_opt(
        lib,
        "nexus_q4_0_4x4_ffn_full_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_ffn_f32_v3",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_tome_bipartite_merge_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_visionzip_pool_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_temporal_dedup_mask_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_session_open",
        [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_session_step",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_vault_compact_session_finish",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NexusVaultCompactStatsC)],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_vault_compact_session_close", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_spec_ngram_load_kv",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_batch_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v41.0 TITAN core extensions
    _bind_opt(
        lib,
        "nexus_moe_grouped_gemm_q4_0_4x4_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(NexusMoeGemmStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_grouped_gemm_quant_f32",
        [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(NexusMoeGemmStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_grouped_gemm_bf16x_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(NexusMoeGemmStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_mla_absorbed_attn_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_mla_absorbed_attn_bf16_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_mla_attn_bf16_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_disk_mla_attend64_masked_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attn_tree_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gemm_draft_view_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_swiglu_draft_view_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_matrix_view_from_buf", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_void_p)
    _bind_opt(
        lib,
        "nexus_spec_self_draft_select_layers",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_v2_f32",
        [
            ctypes.POINTER(NexusSpecTreeV2BufC), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_verify_tree_exact_v2_batch_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_recommend_regime_v2",
        [ctypes.POINTER(NexusSpecGateConfigC), ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_hypervisor_create",
        [ctypes.c_char_p, ctypes.POINTER(NexusMoeConfigC), ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_moe_hypervisor_destroy", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_moe_register_router_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_prefetch_lookahead_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_prefetch_experts",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_forward_layer_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_get_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusMoeHypervisorStatsC)],
        None,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_q4_0_4x4_ffn_full_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_moe_grouped_f32",
        [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(NexusMoeGemmStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_mla_absorbed_attn_f32",
        [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v42.0 OMEGA core extensions
    _bind_opt(
        lib,
        "nexus_ggml_try_mul_mat_id_f32",
        [
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_flash_attn_disk_kv_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_flash_attn_disk_mla_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_flash_attn_paged_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_ngram_k4v_create", [ctypes.c_uint32], ctypes.c_void_p)
    _bind_opt(lib, "nexus_ngram_k4v_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_ngram_k4v_reset", [ctypes.c_void_p, ctypes.c_int32], None)
    _bind_opt(lib, "nexus_ngram_k4v_extend_one", [ctypes.c_void_p, ctypes.c_int64], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_ngram_k4v_extend_batch",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ngram_k4v_lookup_top4",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NexusNgramK4VTop4C)],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ngram_k4v_propose",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ngram_k4v_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusNgramK4VStatsC)],
        None,
    )
    _bind_opt(lib, "nexus_ssm_spec_create", [ctypes.POINTER(NexusSsmSpecConfigC)], ctypes.c_void_p)
    _bind_opt(lib, "nexus_ssm_spec_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_ssm_spec_begin_wave", [ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_ssm_spec_step_rank1_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ssm_spec_step_deltanet_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ssm_spec_rollback_layer_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_ssm_spec_commit", [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_ssm_spec_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusSsmSpecStatsC)],
        None,
    )
    _bind_opt(lib, "nexus_spec_router_create", [ctypes.POINTER(NexusSpecRouterConfigC)], ctypes.c_void_p)
    _bind_opt(lib, "nexus_spec_router_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_spec_router_reset", [ctypes.c_void_p, ctypes.c_int32], None)
    _bind_opt(
        lib,
        "nexus_spec_router_decide",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(NexusSpecRouterDecisionC)],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_router_observe",
        [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_spec_router_telemetry",
        [ctypes.c_void_p, ctypes.POINTER(NexusSpecRouterTelemetryC)],
        None,
    )
    _bind_opt(
        lib,
        "nexus_prefix_slot_encode_state",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_prefix_slot_decode_state",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_prefix_chain_blake2b128",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_superblock_build_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_attn_cert_prune_hierarchical_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v43.0 SUPERNOVA core extensions (exact C-ABI match with native/nexus_c_api.h)
    _v43_fa_sig = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    _bind_opt(lib, "nexus_kv_prefill_flash_causal_f32", _v43_fa_sig, ctypes.c_int32)
    _bind_opt(lib, "nexus_ggml_try_flash_attn_prefill_f32", _v43_fa_sig, ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_sparse_ffn_prefill_q4_0_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_layer_slab_writer_create", [ctypes.c_char_p], ctypes.c_void_p)
    _bind_opt(
        lib,
        "nexus_layer_slab_writer_append",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_layer_slab_writer_finalize",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_layer_slab_writer_free", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_layer_streamer_open",
        [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_layer_streamer_prefetch", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_layer_streamer_prefetch_batch",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_layer_streamer_acquire",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_layer_streamer_release", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int32)
    _bind_opt(lib, "nexus_layer_streamer_record_count", [ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_layer_streamer_get_record_desc",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(NexusLayerRecordDescC)],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_layer_streamer_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusLayerStreamerStatsC)],
        None,
    )
    _bind_opt(lib, "nexus_layer_streamer_close", [ctypes.c_void_p], None)
    # v44.0 SINGULARITY hybrid frontier kernels
    _bind_opt(
        lib,
        "nexus_hc_sinkhorn_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_hc_pre_mix_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_hc_post_mix_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_sparse_indexer_topk_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_iq4_nl_dequant_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ple_reader_open",
        [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_ple_reader_read_rows_f32",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ple_reader_stats",
        [ctypes.c_void_p, ctypes.POINTER(NexusPleReaderStatsC)],
        None,
    )
    _bind_opt(lib, "nexus_ple_reader_close", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_lora_add_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float,
        ],
        ctypes.c_int32,
    )
    # v45.0 HYPERNOVA: Rotated Lloyd-Max NXQ4-H / NXQ2-H & CSR Sparse Outlier Kernels
    _bind_opt(
        lib,
        "nexus_fwht32_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_extract_outliers_csr_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq4_h_pack_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq4_h_dequant_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq4_h_gemm_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq2_h_pack_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq2_h_dequant_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq2_h_gemm_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_mul_mat_nxq_f32",
        [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v46.0 TRANSCENDENCE: E8 Lattice NXQ2_E8, Mixed-Precision NXQ_MIX & Parseval KV Attention
    _bind_opt(lib, "nexus_e8_get_codebook_i8", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_nxq2_e8_pack_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq2_e8_dequant_f32",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq2_e8_gemm_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC), ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_mix_calc_bytes",
        [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_uint64,
    )
    _bind_opt(
        lib,
        "nexus_nxq_mix_pack_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_mix_dequant_f32",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_int32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_mix_gemm_f32",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC), ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_mix_get_info",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(NexusNxqMixInfoC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_attend_nxq_parseval_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_kv_paged_attend_nxq_parseval_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v47.0 APOTHEOSIS: Fused NXQ QKV, Gate-First SwiGLU, Shadow Forward & GGML Bridge
    _bind_opt(
        lib,
        "nexus_nxq_qkv_proj_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_ffn_swiglu_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_shadow_forward_f32",
        [
            ctypes.POINTER(NexusNxqShadowLayerDescC),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ggml_try_ffn_swiglu_nxq_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    # v48.0 OMNISCIENCE C-ABI bindings
    _bind_opt(
        lib,
        "nexus_nxq_shadow_create",
        [
            ctypes.POINTER(NexusNxqShadowLayerDescC),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(NexusSparseOutliersC),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_uint32,
        ],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_nxq_shadow_destroy", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_nxq_shadow_forward_handle_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxq_shadow_draft_tree_f32",
        [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_nxar_quant_encode",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
        ],
        ctypes.c_int64,
    )
    _bind_opt(
        lib,
        "nexus_nxar_quant_decode",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_wire_pack_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_wire_unpack_f32",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ssm_spec_enable_ring_slots",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ssm_spec_wave_deltanet_f32",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_ssm_spec_commit_slot",
        [ctypes.c_void_p, ctypes.c_int32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_hc_pre_rmsnorm_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_hc_post_mix_mean_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_deltanet_forward_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_moe_ffn_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_taylor_forecast_add_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_uint64, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_diffusion_drift_gate_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cache3d_classify_bf16_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cache3d_forecast_bf16_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_visionzip_compress_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_fastv_prune_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_tome_hierarchical_merge_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_temporal_dedup_pack_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_video_select_keyframes_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_layer_streamer_open_ex",
        [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_layer_streamer_acquire_ptr",
        [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ],
        ctypes.c_int32,
    )
    # v49.0 SOVEREIGN standalone tokenizer, dense/hybrid runtimes & elastic wave runner
    _bind_opt(
        lib,
        "nexus_tokenizer_create",
        [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_tokenizer_load_gguf", [ctypes.c_char_p], ctypes.c_void_p)
    _bind_opt(lib, "nexus_tokenizer_load_hf_json", [ctypes.c_char_p], ctypes.c_void_p)
    _bind_opt(lib, "nexus_tokenizer_destroy", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_tokenizer_vocab_size", [ctypes.c_void_p], ctypes.c_uint32)
    _bind_opt(
        lib,
        "nexus_tokenizer_special_ids",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_tokenizer_encode",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_tokenizer_decode",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_runtime_create_dense",
        [
            ctypes.POINTER(_NexusRuntimeDenseConfigC),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_NexusWeightViewC),
            ctypes.POINTER(_NexusRuntimeDenseLayerDescC),
            ctypes.c_uint32,
        ],
        ctypes.c_void_p,
    )
    _bind_opt(
        lib,
        "nexus_runtime_load_gguf",
        [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_runtime_destroy", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_runtime_reset_cache", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_runtime_get_info",
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusRuntimeDenseConfigC),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_runtime_forward_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_runtime_generate_tokens",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateParamsC),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateStatsC),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_hybrid_runtime_create",
        [
            ctypes.POINTER(_NexusHybridConfigC),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_NexusWeightViewC),
            ctypes.POINTER(_NexusHybridLayerDescC),
            ctypes.c_uint32,
        ],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_hybrid_runtime_destroy", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_hybrid_runtime_reset", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_hybrid_runtime_forward_f32",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_runtime_elastic_wave_f32",
        [
            ctypes.c_void_p,
            ctypes.POINTER(_NexusElasticLayerMetaC),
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
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v55.0 TITAN hardware bus bandwidth prober
    _bind_opt(
        lib,
        "nexus_probe_hardware_bus_bw",
        [ctypes.c_char_p, ctypes.c_void_p],
        ctypes.c_int32,
    )


def _env_pos_int(name: str) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def apply_env_threads(n_threads: Optional[int] = None) -> int:
    """Apply explicit thread count or `NEXUS_CPU_THREADS` env var (explicit always wins)."""
    chosen = int(n_threads) if (n_threads is not None and int(n_threads) > 0) else _env_pos_int("NEXUS_CPU_THREADS")
    if chosen is not None:
        set_num_threads(chosen)
        return chosen
    return get_num_threads()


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
        "nexus_gpu_create_buf",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_uint64,
    )
    _bind_opt(
        lib,
        "nexus_gpu_destroy_buf",
        [ctypes.c_void_p, ctypes.c_uint64],
        None,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_chain_quant_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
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
    # v36.0 HYPERION Multi-GPU OpenCL & BF16-X12 FFN Chain extensions
    _bind_opt(lib, "nexus_gpu_get_device_count", [ctypes.c_void_p], ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_gpu_get_device_info",
        [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_get_max_spill",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_ffn_chain_bf16_x12_f32",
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
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    # v38.0 HELIOS OpenCL BF16-IO / u64 chain & C++20 NXC2 worker C-ABI bindings
    _chain_sig = [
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
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _bind_opt(lib, "nexus_gpu_ffn_chain_bf16_x12_f32_u64", _chain_sig, ctypes.c_int32)
    _bind_opt(lib, "nexus_gpu_ffn_chain_bf16_x12_bf16io", _chain_sig, ctypes.c_int32)
    _bind_opt(lib, "nexus_gpu_ffn_chain_quant_bf16io", _chain_sig, ctypes.c_int32)
    _bind_opt(
        lib,
        "nexus_cpp_worker_create",
        [ctypes.c_char_p, ctypes.c_uint16, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_uint32],
        ctypes.c_void_p,
    )
    _bind_opt(lib, "nexus_cpp_worker_start", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16)], ctypes.c_int32)
    _bind_opt(lib, "nexus_cpp_worker_stop", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_cpp_worker_free", [ctypes.c_void_p], None)
    _bind_opt(lib, "nexus_cpp_worker_stats", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int32)
    # v39.0 ECLIPSE optional GPU cloud extensions
    _bind_opt(
        lib,
        "nexus_cloud_linear_quant_bf16io",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    # v40.0 CHRONOS GPU decode layer, transformer/pipeline forward, P2P, and BF16 buffer bindings
    _bind_opt(
        lib,
        "nexus_gpu_decode_layer_dev",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_decode_layers_dev",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_transformer_forward",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_pipeline_forward",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_can_access_peer",
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_p2p_copy_buf",
        [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_create_bf16_buf",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_uint64,
    )
    _bind_opt(
        lib,
        "nexus_gpu_write_bf16_buf",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_read_bf16_buf",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_gpu_destroy_bf16_buf", [ctypes.c_void_p, ctypes.c_uint64], None)
    # v41.0 TITAN cloud extensions
    _bind_opt(lib, "nexus_gpu_finish", [ctypes.c_void_p], None)
    _bind_opt(
        lib,
        "nexus_gpu_create_u32_buffer",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_uint64,
    )
    _bind_opt(
        lib,
        "nexus_gpu_write_u32_buffer",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64],
        ctypes.c_int32,
    )
    _bind_opt(lib, "nexus_gpu_destroy_u32_buffer", [ctypes.c_void_p, ctypes.c_uint64], None)
    _bind_opt(
        lib,
        "nexus_gpu_decode_layers_batch_dev",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_spec_verify_forward",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_mla_attend_dev",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_gpu_moe_grouped_ffn_dev",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    # v43.0 SUPERNOVA cloud extensions (exact C-ABI match with omni_cloud/src/tools/nexus_cloud_c_api.cpp)
    _bind_opt(
        lib,
        "nexus_gpu_gqa_prefill_flash_causal_f32",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_prefill_m_split_quant_f32",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_prefill_m_split_bf16_x12_f32",
        [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int32,
    )
    # v49.0 SOVEREIGN GPU-resident greedy decode binding
    _bind_opt(
        lib,
        "nexus_gpu_transformer_generate_greedy",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    # v52.0 OMNIVERSAL runtime GPU offload hooks bridge
    _bind_opt(
        lib,
        "nexus_cloud_fill_stream_gpu_hooks",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_int32,
    )
    # v53.0 HYPERION fused GPU hooks v2 bridge
    _bind_opt(
        lib,
        "nexus_cloud_fill_stream_gpu_hooks_v2",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_int32,
    )
    # v54.0 AETHER full-graph resident GPU hooks v3 bridge
    _bind_opt(
        lib,
        "nexus_cloud_fill_stream_gpu_hooks_v3",
        [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p],
        ctypes.c_int32,
    )
    # v55.0 TITAN GPU VRAM/PCIe bandwidth probe
    _bind_opt(
        lib,
        "nexus_cloud_probe_gpu_bandwidth",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int32,
    )
    # v56.0 OLYMPUS GPU RO/D2D/PCIe bandwidth probe v2
    _bind_opt(
        lib,
        "nexus_cloud_probe_gpu_bandwidth_v2",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int32,
    )
    # v57.0 HYPERBUS V4 GPU hook exports
    _bind_opt(
        lib,
        "nexus_cloud_linear_argmax_f32",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_set_resident_ple_proj",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_set_resident_mtp",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_propose_mtp_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_get_kquant_soa_count",
        [ctypes.c_void_p],
        ctypes.c_uint64,
    )
    # v58.0 SUPERNOVA V5 GPU hook exports
    _bind_opt(
        lib,
        "nexus_cloud_set_resident_mtp_block",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_sync_mtp_kv_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_propose_mtp_chain_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_set_resident_kv_mode",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    # v59.0 FRONTIER V6 GPU hook exports
    _bind_opt(
        lib,
        "nexus_cloud_mla_kv_pack_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_mla_attend_paged_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_sparse_indexer_scores_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_moe_expert_cache_init_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_moe_expert_exec_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    # v60.0 ABSOLUTE V7 GPU hook exports (6 hooks)
    _bind_opt(
        lib,
        "nexus_cloud_q4_k_gemv_m1_v2_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_soa_gemm_prefill_v2_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_deltanet_chunk_wy_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_tree_spec_attend_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_flash_mla_decode_fp4_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )
    _bind_opt(
        lib,
        "nexus_cloud_lora_delta_add_gpu",
        [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ],
        ctypes.c_int32,
    )


def load_core_lib(
    lib_path: Optional[str] = None,
    force: bool = False,
    reload: bool = False,
) -> Optional[ctypes.CDLL]:
    """Load `nexus_core` shared library if present; negative-caches absent DLLs."""
    global _CORE_LIB, _CORE_LIB_PATH, _CORE_LIB_PROBED, _CORE_LIB_GEN
    global _FN_F32_TO_BF16_U16, _FN_GGML_MUL_MAT
    global _FN_SAM_PROPOSE, _FN_SAM_EXTEND_BATCH, _FN_SAM_EXTEND_ONE, native_available
    eff_force = bool(force or reload)
    if eff_force:
        _CORE_LIB_PROBED = False
    if not eff_force and lib_path is None:
        if _CORE_LIB is not None:
            return _CORE_LIB
        if _CORE_LIB_PROBED:
            return None
    path = _find_library("nexus_core", explicit_path=lib_path, env_var="NEXUS_CORE_LIB")
    if path is None:
        if eff_force or lib_path is not None:
            _CORE_LIB = None
            _CORE_LIB_PATH = None
            _FN_F32_TO_BF16_U16 = None
            _FN_GGML_MUL_MAT = None
            _FN_SAM_PROPOSE = None
            _FN_SAM_EXTEND_BATCH = None
            _FN_SAM_EXTEND_ONE = None
            native_available = False
            _CORE_LIB_GEN += 1
        if lib_path is None:
            _CORE_LIB_PROBED = True
        return None
    try:
        lib = ctypes.CDLL(path)
        _bind_core_symbols(lib)
    except OSError:
        if lib_path is None:
            _CORE_LIB_PROBED = True
        return None
    _CORE_LIB = lib
    _CORE_LIB_PATH = path
    _CORE_LIB_PROBED = True
    _CORE_LIB_GEN += 1
    _FN_SAM_PROPOSE = getattr(lib, "nexus_sam_propose_with_period", None)
    _FN_SAM_EXTEND_BATCH = getattr(lib, "nexus_sam_extend_batch", None)
    _FN_SAM_EXTEND_ONE = getattr(lib, "nexus_sam_extend_one", None)
    native_available = True
    env_threads = _env_pos_int("NEXUS_CPU_THREADS")
    if env_threads is not None and hasattr(lib, "nexus_set_num_threads"):
        lib.nexus_set_num_threads(env_threads)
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
    env_threads = _env_pos_int("NEXUS_CPU_THREADS")
    if env_threads is not None:
        return env_threads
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


def _repack_q4_0_to_4x4_np(src_q4_0: bytes | memoryview, rows: int, cols: int) -> bytes:
    """Lossless pure-NumPy repack from row-wise Q4_0 to 4-row SoA Q4_0_4X4."""
    r_i, c_i = int(rows), int(cols)
    if r_i <= 0 or c_i <= 0 or (c_i % 32) != 0:
        raise ValueError(f"Invalid Q4_0_4X4 shape ({r_i}, {c_i})")
    nb = c_i // 32
    row_bytes = nb * 18
    grp_bytes = nb * 72
    total_bytes = r_i * row_bytes
    raw = np.frombuffer(src_q4_0, dtype=np.uint8, count=total_bytes)
    n_full = r_i // 4
    tail = r_i % 4
    parts: list[np.ndarray] = []
    if n_full > 0:
        full_bytes = n_full * grp_bytes
        grp = raw[:full_bytes].reshape(n_full, 4, nb, 18)
        d_soa = np.transpose(grp[:, :, :, :2], (0, 2, 1, 3)).reshape(n_full, nb * 8)
        qs_soa = np.transpose(grp[:, :, :, 2:], (0, 2, 1, 3)).reshape(n_full, nb * 64)
        parts.append(np.concatenate([d_soa, qs_soa], axis=1).reshape(-1))
    if tail > 0:
        parts.append(raw[n_full * 4 * row_bytes : total_bytes])
    return np.concatenate(parts).tobytes() if len(parts) > 1 else parts[0].tobytes()


def _unpack_4x4_to_q4_0_np(src_4x4: bytes | memoryview, rows: int, cols: int) -> bytes:
    """Lossless pure-NumPy unpack from 4-row SoA Q4_0_4X4 back to row-wise Q4_0."""
    r_i, c_i = int(rows), int(cols)
    if r_i <= 0 or c_i <= 0 or (c_i % 32) != 0:
        raise ValueError(f"Invalid Q4_0_4X4 shape ({r_i}, {c_i})")
    nb = c_i // 32
    row_bytes = nb * 18
    grp_bytes = nb * 72
    total_bytes = r_i * row_bytes
    raw = np.frombuffer(src_4x4, dtype=np.uint8, count=total_bytes)
    n_full = r_i // 4
    tail = r_i % 4
    parts: list[np.ndarray] = []
    if n_full > 0:
        full_bytes = n_full * grp_bytes
        grp = raw[:full_bytes].reshape(n_full, grp_bytes)
        d_aos = np.transpose(grp[:, : nb * 8].reshape(n_full, nb, 4, 2), (0, 2, 1, 3))
        qs_aos = np.transpose(grp[:, nb * 8 :].reshape(n_full, nb, 4, 16), (0, 2, 1, 3))
        parts.append(np.concatenate([d_aos, qs_aos], axis=3).reshape(-1))
    if tail > 0:
        parts.append(raw[n_full * grp_bytes : n_full * grp_bytes + tail * row_bytes])
    return np.concatenate(parts).tobytes() if len(parts) > 1 else parts[0].tobytes()


def _pack_iq4_nl_np(w_f32: np.ndarray) -> bytes:
    """Clean-room NumPy IQ4_NL encoder (32 elems -> 18B block: fp16 d + 16B nibbles)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"IQ4_NL cols={cols} must be divisible by 32")
    nb = cols // 32
    wb = w.reshape(rows * nb, 32)
    amax = np.max(np.abs(wb), axis=1, keepdims=True)
    # Match largest magnitude codebook entry (-127)
    idx_max = np.argmax(np.abs(wb), axis=1)
    v_max = wb[np.arange(wb.shape[0]), idx_max][:, None]
    d_f32 = np.where(amax > 0.0, v_max / np.float32(-127.0), np.float32(0.0)).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv_d = np.where(d_eff != 0.0, np.float32(1.0) / d_eff, np.float32(0.0))
    scaled = wb * inv_d  # [N, 32]
    diff = np.abs(scaled[:, :, None] - _IQ4_NL_LUT[None, None, :])
    q = np.argmin(diff, axis=2).astype(np.uint8)
    packed_qs = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)
    d_bytes = d_f16.view(np.uint8).reshape(wb.shape[0], 2)
    return np.concatenate([d_bytes, packed_qs], axis=1).reshape(-1).tobytes()


def _dequant_iq4_nl_np(buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Clean-room NumPy IQ4_NL decoder (32 elems / 18B block)."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"IQ4_NL cols={c_i} must be divisible by 32")
    nb = c_i // 32
    raw = np.frombuffer(buf, dtype=np.uint8, count=r_i * nb * 18).reshape(r_i * nb, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [N, 1]
    qs = raw[:, 2:]
    lo = _IQ4_NL_LUT[qs & 0x0F]
    hi = _IQ4_NL_LUT[qs >> 4]
    return (np.concatenate([lo, hi], axis=1) * d).reshape(r_i, c_i).astype(np.float32, copy=False)


def _fwht32_np(x_f32: np.ndarray) -> np.ndarray:
    """Orthonormal Sylvester FWHT-32 along the last axis (`H32^2 = I32`)."""
    arr = np.asarray(x_f32, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if (int(arr.shape[-1]) % 32) != 0:
        raise ValueError(f"FWHT-32 last dim {arr.shape[-1]} must be divisible by 32")
    flat = arr.reshape(-1, 32).astype(np.float32, copy=True)
    h = 1
    while h < 32:
        view = flat.reshape(-1, 32 // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h <<= 1
    flat *= _NXQ_FWHT32_INV_SQRT
    return flat.reshape(arr.shape)


def fwht32_f32(x_f32: np.ndarray) -> np.ndarray:
    """Block-32 orthonormal Sylvester FWHT using native SIMD kernel or exact NumPy fallback."""
    arr = np.ascontiguousarray(x_f32, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if (int(arr.shape[-1]) % 32) != 0:
        raise ValueError(f"fwht32_f32 last dim {arr.shape[-1]} must be divisible by 32")
    n_blocks = int(arr.size // 32)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_fwht32_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty_like(arr)
        if int(fn(arr.ctypes.data, n_blocks, out.ctypes.data)) == 0:
            return out
    return _fwht32_np(arr)


def _nxq_quantize_blocks_np(w_f32: np.ndarray, levels: np.ndarray, *, apply_fwht: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """RMS init -> assign nearest -> 2-iter LS scale refit -> FP16 round -> final assign."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ cols={cols} must be divisible by 32")
    wb = _fwht32_np(w).reshape(rows * (cols // 32), 32) if apply_fwht else w.reshape(rows * (cols // 32), 32)
    # 1. RMS init (never pre-divide d by 38.2 or 66.2!).
    d = np.sqrt(np.mean(wb * wb, axis=1, keepdims=True)).astype(np.float32)
    d = np.where(np.isfinite(d), d, np.float32(0.0))
    lv = np.asarray(levels, dtype=np.float32)
    n_blk = wb.shape[0]
    # 2. Initial nearest assignment.
    inv_d = np.where(d > np.float32(0.0), np.float32(1.0) / np.maximum(d, np.float32(1e-30)), np.float32(0.0))
    q = np.argmin(np.abs((wb * inv_d)[:, :, None] - lv[None, None, :]), axis=2).astype(np.uint8)
    # 3. 2-iteration least-squares scale refit.
    for _ in range(2):
        c = lv[q]
        denom = np.sum(c * c, axis=1, keepdims=True)
        num = np.sum(wb * c, axis=1, keepdims=True)
        d = np.where(denom > np.float32(0.0), np.maximum(num / np.maximum(denom, np.float32(1e-30)), np.float32(0.0)), np.float32(0.0)).astype(np.float32)
        d = np.where(np.isfinite(d), d, np.float32(0.0))
        inv_d = np.where(d > np.float32(0.0), np.float32(1.0) / np.maximum(d, np.float32(1e-30)), np.float32(0.0))
        q = np.argmin(np.abs((wb * inv_d)[:, :, None] - lv[None, None, :]), axis=2).astype(np.uint8)
    # 4. Round d to FP16.
    d_f16 = d.astype(np.float16)
    d_dec = d_f16.astype(np.float32)
    # 5. Final assignment using decoded FP16 d.
    inv_dec = np.where(d_dec > np.float32(0.0), np.float32(1.0) / np.maximum(d_dec, np.float32(1e-30)), np.float32(0.0))
    q = np.argmin(np.abs((wb * inv_dec)[:, :, None] - lv[None, None, :]), axis=2).astype(np.uint8)
    q = np.where(d_dec > np.float32(0.0), q, np.uint8(0))
    return d_f16.reshape(n_blk, 1), q


def _pack_nxq4_h_np(w_f32: np.ndarray, *, apply_fwht: bool = True) -> bytes:
    """Pack NXQ4-H (32 elems / 18B: FP16 d + 16B split-nibble lo=0..15, hi=16..31)."""
    d_f16, q = _nxq_quantize_blocks_np(w_f32, _NXQ4_LEVELS, apply_fwht=apply_fwht)
    qs = ((q[:, :16] & np.uint8(0x0F)) | ((q[:, 16:] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    d_bytes = d_f16.view(np.uint8).reshape(d_f16.shape[0], 2)
    return np.concatenate([d_bytes, qs], axis=1).reshape(-1).tobytes()


def _dequant_nxq4_h_np(buf: bytes | bytearray | memoryview, rows: int, cols: int, *, inverse_fwht: bool = True) -> np.ndarray:
    """Dequantize NXQ4-H (32 elems / 18B split-nibble) with optional inverse FWHT-32."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ4-H cols={c_i} must be divisible by 32")
    n_blk = r_i * (c_i // 32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 18).reshape(n_blk, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    lo = _NXQ4_LEVELS[qs & 0x0F]
    hi = _NXQ4_LEVELS[qs >> 4]
    out = (np.concatenate([lo, hi], axis=1) * d).reshape(r_i, c_i).astype(np.float32, copy=False)
    return _fwht32_np(out) if inverse_fwht else out


def _pack_nxq2_h_np(w_f32: np.ndarray, *, apply_fwht: bool = True) -> bytes:
    """Pack NXQ2-H (32 elems / 10B: FP16 d + 8B 4-plane split-crumb)."""
    d_f16, q = _nxq_quantize_blocks_np(w_f32, _NXQ2_LEVELS, apply_fwht=apply_fwht)
    qs = (
        (q[:, 0:8] & np.uint8(0x03))
        | ((q[:, 8:16] & np.uint8(0x03)) << np.uint8(2))
        | ((q[:, 16:24] & np.uint8(0x03)) << np.uint8(4))
        | ((q[:, 24:32] & np.uint8(0x03)) << np.uint8(6))
    ).astype(np.uint8)
    d_bytes = d_f16.view(np.uint8).reshape(d_f16.shape[0], 2)
    return np.concatenate([d_bytes, qs], axis=1).reshape(-1).tobytes()


def _dequant_nxq2_h_np(buf: bytes | bytearray | memoryview, rows: int, cols: int, *, inverse_fwht: bool = True) -> np.ndarray:
    """Dequantize NXQ2-H (32 elems / 10B 4-plane split-crumb) with optional inverse FWHT-32."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ2-H cols={c_i} must be divisible by 32")
    n_blk = r_i * (c_i // 32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 10).reshape(n_blk, 10)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    p0 = _NXQ2_LEVELS[(qs >> 0) & 0x03]
    p1 = _NXQ2_LEVELS[(qs >> 2) & 0x03]
    p2 = _NXQ2_LEVELS[(qs >> 4) & 0x03]
    p3 = _NXQ2_LEVELS[(qs >> 6) & 0x03]
    out = (np.concatenate([p0, p1, p2, p3], axis=1) * d).reshape(r_i, c_i).astype(np.float32, copy=False)
    return _fwht32_np(out) if inverse_fwht else out


def _pack_np(qtype: int, w_f32: np.ndarray) -> bytes:
    if qtype == NEXUS_QTYPE_NXQ4_H:
        return _pack_nxq4_h_np(w_f32, apply_fwht=True)
    if qtype == NEXUS_QTYPE_NXQ2_H:
        return _pack_nxq2_h_np(w_f32, apply_fwht=True)
    if qtype == NEXUS_QTYPE_NXQ2_E8:
        return _pack_nxq2_e8_np(w_f32, apply_fwht=True)
    if qtype == NEXUS_QTYPE_Q2_0:
        return _pack_q2_0_np(w_f32)
    if qtype == NEXUS_QTYPE_Q4_0:
        return _pack_q4_0_np(w_f32)
    if qtype == NEXUS_QTYPE_Q4_0_4X4:
        q4 = _pack_q4_0_np(w_f32)
        return _repack_q4_0_to_4x4_np(q4, int(w_f32.shape[0]), int(w_f32.shape[1]))
    if qtype == NEXUS_QTYPE_Q8_0:
        return _pack_q8_0_np(w_f32)
    if qtype == NEXUS_QTYPE_Q4_K:
        return _pack_q4_k_np(w_f32)
    if qtype == NEXUS_QTYPE_Q5_K:
        return _pack_q5_k_np(w_f32)
    if qtype == NEXUS_QTYPE_IQ4_NL:
        return _pack_iq4_nl_np(w_f32)
    if qtype == NEXUS_QTYPE_IQ2_S:
        return _pack_iq2_s_np(w_f32)
    if qtype == NEXUS_QTYPE_IQ4_XS:
        return _pack_iq4_xs_np(w_f32)
    raise ValueError(f"Unsupported qtype={qtype}")


def _pack_q5_k_np(w_f32: np.ndarray) -> bytes:
    """Clean-room NumPy Q5_K encoder (256 elems -> 176 B/block)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 256) != 0:
        raise ValueError(f"Q5_K cols={cols} must be divisible by 256")
    nb = (rows * cols) // 256
    blks = w.reshape(nb, 8, 32)
    vmin = np.minimum(np.min(blks, axis=2), np.float32(0.0))
    vmax = np.max(blks, axis=2)
    g_mn = -vmin
    g_sc = (vmax - vmin) / np.float32(31.0)
    max_sc = np.max(g_sc, axis=1, keepdims=True)
    max_mn = np.max(g_mn, axis=1, keepdims=True)
    d_f16 = (max_sc / np.float32(63.0)).astype(np.float16)
    dmin_f16 = (max_mn / np.float32(63.0)).astype(np.float16)
    d_real = d_f16.astype(np.float32)
    dmin_real = dmin_f16.astype(np.float32)
    inv_d = np.where(d_real > 0.0, np.float32(1.0) / d_real, np.float32(0.0))
    inv_dmin = np.where(dmin_real > 0.0, np.float32(1.0) / dmin_real, np.float32(0.0))
    sc_u = np.clip(np.rint(g_sc * inv_d), 0, 63).astype(np.uint8)
    mn_u = np.clip(np.rint(g_mn * inv_dmin), 0, 63).astype(np.uint8)
    scales = np.zeros((nb, 12), dtype=np.uint8)
    for i in range(4):
        scales[:, i] = (sc_u[:, i] & 63) | ((sc_u[:, i + 4] >> 4) << 6)
        scales[:, i + 4] = (mn_u[:, i] & 63) | ((mn_u[:, i + 4] >> 4) << 6)
        scales[:, i + 8] = (sc_u[:, i + 4] & 0x0F) | ((mn_u[:, i + 4] & 0x0F) << 4)
    d_eff = d_real * sc_u.astype(np.float32)
    m_eff = dmin_real * mn_u.astype(np.float32)
    inv_eff = np.where(d_eff > 0.0, np.float32(1.0) / d_eff, np.float32(0.0))
    q = np.clip(np.rint((blks + m_eff[:, :, None]) * inv_eff[:, :, None]), 0, 31).astype(np.uint8)
    qh = np.zeros((nb, 32), dtype=np.uint8)
    qs = np.zeros((nb, 128), dtype=np.uint8)
    for c in range(4):
        u1 = np.uint8(1 << (2 * c))
        u2 = np.uint8(2 << (2 * c))
        q0 = q[:, 2 * c, :]
        q1 = q[:, 2 * c + 1, :]
        qs[:, c * 32 : (c + 1) * 32] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        qh |= np.where((q0 & 16) != 0, u1, np.uint8(0))
        qh |= np.where((q1 & 16) != 0, u2, np.uint8(0))
    d_b = d_f16.view(np.uint8).reshape(nb, 2)
    dm_b = dmin_f16.view(np.uint8).reshape(nb, 2)
    return np.concatenate([d_b, dm_b, scales, qh, qs], axis=1).reshape(-1).tobytes()


def _pack_iq2_s_np(w_f32: np.ndarray) -> bytes:
    """Clean-room NumPy IQ2_S encoder matching native quant_blk_iq2_s (256 elems -> 82 B/block)."""
    from .core import iq_tables as _iqt

    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 256) != 0:
        raise ValueError(f"IQ2_S cols={cols} must be divisible by 256")
    nb = (rows * cols) // 256
    blks = w.reshape(nb, 256)
    grid_f = _iqt.IQ2S_GRID.view(np.uint8).reshape(1024, 8).astype(np.float32)
    out = np.zeros((nb, 82), dtype=np.uint8)
    ls_arr = np.arange(16, dtype=np.float32)
    for b in range(nb):
        src = blks[b]
        max_amax = float(np.max(np.abs(src)))
        if max_amax == 0.0:
            continue
        d_f16 = np.float16(max_amax / (43.0 * 0.125 * 31.0))
        out[b, 0:2] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8)
        unit = float(np.float32(d_f16)) * 0.125
        if unit <= 0.0:
            continue
        dbs = unit * (2.0 * ls_arr + 1.0)
        for ib32 in range(8):
            seg = np.abs(src[ib32 * 32 : (ib32 + 1) * 32])
            s0 = seg[:16][:, None]
            s1 = seg[16:][:, None]
            e0 = np.sum(
                np.minimum(np.minimum((s0 - dbs * 8.0) ** 2, (s0 - dbs * 25.0) ** 2), (s0 - dbs * 43.0) ** 2),
                axis=0,
            )
            e1 = np.sum(
                np.minimum(np.minimum((s1 - dbs * 8.0) ** 2, (s1 - dbs * 25.0) ** 2), (s1 - dbs * 43.0) ** 2),
                axis=0,
            )
            ls0 = int(np.argmin(e0))
            ls1 = int(np.argmin(e1))
            out[b, 74 + ib32] = np.uint8(ls0 | (ls1 << 4))
            qh_b = 0
            for l in range(4):
                db = float(dbs[ls0 if l < 2 else ls1])
                v = src[ib32 * 32 + l * 8 : ib32 * 32 + (l + 1) * 8]
                s8 = int(np.sum((v < 0.0).astype(np.uint8) << np.arange(8, dtype=np.uint8)))
                av = np.abs(v) / db
                diff = grid_f - av[None, :]
                best_idx = int(np.argmin(np.sum(diff * diff, axis=1)))
                g_idx = ib32 * 4 + l
                out[b, 2 + g_idx] = np.uint8(best_idx & 0xFF)
                out[b, 34 + g_idx] = np.uint8(s8)
                qh_b |= ((best_idx >> 8) & 0x03) << (2 * l)
            out[b, 66 + ib32] = np.uint8(qh_b)
    return out.reshape(-1).tobytes()


def _dequant_np(qtype: int, buf: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    if qtype == NEXUS_QTYPE_NXQ4_H:
        return _dequant_nxq4_h_np(buf, rows, cols, inverse_fwht=True)
    if qtype == NEXUS_QTYPE_NXQ2_H:
        return _dequant_nxq2_h_np(buf, rows, cols, inverse_fwht=True)
    if qtype == NEXUS_QTYPE_NXQ2_E8:
        return _dequant_nxq2_e8_np(buf, rows, cols, inverse_fwht=True)
    if qtype == NEXUS_QTYPE_Q2_0:
        return _dequant_q2_0_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_Q4_0:
        return _dequant_q4_0_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_Q4_0_4X4:
        q4 = _unpack_4x4_to_q4_0_np(buf, rows, cols)
        return _dequant_q4_0_np(q4, rows, cols)
    if qtype == NEXUS_QTYPE_Q8_0:
        return _dequant_q8_0_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_Q4_K:
        return _dequant_q4_k_np(buf, rows, cols)
    if qtype == NEXUS_QTYPE_IQ4_NL:
        return iq4_nl_dequant_f32(buf, rows, cols)
    if qtype == NEXUS_QTYPE_IQ4_XS:
        return _dequant_iq4_xs_np(buf, rows, cols)
    if qtype in (
        NEXUS_QTYPE_Q5_K,
        NEXUS_QTYPE_Q6_K,
        NEXUS_QTYPE_IQ2_XXS,
        NEXUS_QTYPE_IQ2_XS,
        NEXUS_QTYPE_IQ1_S,
        NEXUS_QTYPE_IQ3_S,
        NEXUS_QTYPE_IQ2_S,
    ):
        from .core import iq_tables as _iqt

        _fn_map = {
            NEXUS_QTYPE_Q5_K: _iqt.dequant_q5_k_np,
            NEXUS_QTYPE_Q6_K: _iqt.dequant_q6_k,
            NEXUS_QTYPE_IQ2_XXS: _iqt.dequant_iq2_xxs,
            NEXUS_QTYPE_IQ2_XS: _iqt.dequant_iq2_xs,
            NEXUS_QTYPE_IQ1_S: _iqt.dequant_iq1_s,
            NEXUS_QTYPE_IQ3_S: _iqt.dequant_iq3_s,
            NEXUS_QTYPE_IQ2_S: _iqt.dequant_iq2_s_np,
        }
        return _fn_map[qtype](buf, rows, cols)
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

    def gemm_draft_view(
        self,
        x_f32: np.ndarray,
        *,
        draft_mode: int = NEXUS_DRAFT_VIEW_X8_CORE,
        block_keep_frac: float = 0.5,
    ) -> np.ndarray:
        """Zero-extra-RAM BF16-X4/X8 draft-only GEMM view over this matrix."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        if orig_shape[-1] != self.cols:
            raise ValueError(f"Shape mismatch: X={orig_shape}, W=({self.rows},{self.cols})")
        x2 = x.reshape(-1, self.cols)
        if self.is_native:
            out = gemm_draft_view_f32(
                self._handle,
                x2,
                draft_mode=int(draft_mode),
                block_keep_frac=float(block_keep_frac),
            )
            if out is not None:
                return out.reshape(*orig_shape[:-1], self.rows)
        return self.gemm_core(x_f32)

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

    @classmethod
    def moe_grouped_gemm(
        cls,
        w_gate_experts: Sequence["QuantMatrix"],
        w_up_experts: Sequence["QuantMatrix"],
        w_down_experts: Sequence["QuantMatrix"],
        x_f32: np.ndarray,
        expert_ids: np.ndarray,
        expert_weights: np.ndarray,
        *,
        flags: int = NEXUS_MOE_FLAG_EXACT_SILU,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, Optional[dict[str, int]]]:
        """Run grouped MoE SwiGLU across aligned `QuantMatrix` experts."""
        if not w_gate_experts:
            raise ValueError("w_gate_experts must be non-empty")
        q0 = int(w_gate_experts[0].qtype)
        inter = int(w_gate_experts[0].rows)
        hidden = int(w_gate_experts[0].cols)
        g_bufs = [m.data for m in w_gate_experts]
        u_bufs = [m.data for m in w_up_experts]
        d_bufs = [m.data for m in w_down_experts]
        if q0 == NEXUS_QTYPE_Q4_0_4X4:
            res = moe_grouped_gemm_q4_0_4x4_f32(
                g_bufs, u_bufs, d_bufs, inter, hidden, x_f32, expert_ids, expert_weights,
                flags=flags, return_stats=True,
            )
        else:
            res = moe_grouped_gemm_quant_f32(
                q0, g_bufs, u_bufs, d_bufs, inter, hidden, x_f32, expert_ids, expert_weights,
                flags=flags, return_stats=True,
            )
        if res is not None:
            y_nat, st = res
            return (y_nat, st) if return_stats else y_nat
        # Pure-NumPy fallback when native symbol is unavailable.
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        e_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
        e_w = np.ascontiguousarray(expert_weights, dtype=np.float32)
        M, top_k = int(e_ids.shape[0]), int(e_ids.shape[1])
        y = np.zeros((M, hidden), dtype=np.float32)
        for t in range(M):
            xt = x[t : t + 1]
            for s in range(top_k):
                eid = int(e_ids[t, s])
                if eid < 0 or eid >= len(w_gate_experts):
                    continue
                g = w_gate_experts[eid].gemm(xt)
                u = w_up_experts[eid].gemm(xt)
                act = (g / (np.float32(1.0) + np.exp(-np.clip(g, -60.0, 60.0)))) * u
                y[t] += np.float32(e_w[t, s]) * w_down_experts[eid].gemm(act)[0]
        return (y, None) if return_stats else y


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


def rans_lohi_encode_bf16(
    bf16_u16: np.ndarray,
    *,
    allow_fallback: bool = True,
    out: Optional[bytearray | np.ndarray] = None,
) -> bytes | int:
    """Encode BF16 uint16 stream losslessly via C++20 NXAR v8/v6/v4 rANS/tANS(lo|hi).

    When ``out`` is provided (writeable ``bytearray`` or C-contiguous ``uint8`` ``ndarray``),
    writes directly into ``out`` and returns the written byte count (``int``); otherwise
    returns ``bytes``. Returns ``b""`` (or ``0`` with ``out``) if incompressible and
    ``allow_fallback=False``.
    """
    arr = np.ascontiguousarray(bf16_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    out_buf: Optional[np.ndarray] = None
    if out is not None:
        if isinstance(out, bytearray):
            out_buf = np.frombuffer(out, dtype=np.uint8)
        elif isinstance(out, np.ndarray):
            if out.dtype != np.uint8 or not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError("out must be a bytearray or writeable C-contiguous uint8 ndarray")
            out_buf = out.ravel()
        else:
            raise TypeError(f"out must be bytearray, uint8 ndarray, or None, got {type(out).__name__}")
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rans_lohi_encode_bf16"):
        cap = int(out_buf.size) if out_buf is not None else max(512, n * 2 + 512)
        buf = out_buf if out_buf is not None else _get_nxar_enc_buf(cap)
        nbytes = int(lib.nexus_rans_lohi_encode_bf16(arr.ctypes.data, n, buf.ctypes.data, cap))
        if nbytes > 0:
            if out is not None:
                return nbytes
            return bytes(memoryview(buf)[:nbytes])
        if nbytes == 0:
            return 0 if out is not None else b""
    exp_hi, sm_lo = zexp_split_bf16(arr)
    c_hi = zlib.compress(exp_hi.tobytes(), level=3)
    c_lo = zlib.compress(sm_lo.tobytes(), level=1)
    blob = _RANS_FALLBACK_MAGIC + struct.pack("<QQQ", n, len(c_hi), len(c_lo)) + c_hi + c_lo
    if out is not None:
        assert out_buf is not None
        if int(out_buf.size) < len(blob):
            raise ValueError(f"out buffer too small: {int(out_buf.size)} < {len(blob)}")
        out_buf[: len(blob)] = np.frombuffer(blob, dtype=np.uint8)
        return len(blob)
    return blob


def rans_lohi_decode_bf16(
    blob: bytes | bytearray | memoryview,
    n: int,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Decode lossless hi/lo entropy-coded BF16 blob back to exact uint16 array."""
    n_i = int(n)
    if n_i < 0:
        raise ValueError(f"Expected n >= 0, got {n_i}")
    if out is not None:
        if (
            not isinstance(out, np.ndarray)
            or out.dtype != np.uint16
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or int(out.size) < n_i
        ):
            raise ValueError("out must be a writeable C-contiguous uint16 ndarray with size >= n")
        dst = out.ravel()
    else:
        dst = None

    buf = _as_readonly_u8(blob)
    if buf.size >= len(_RANS_FALLBACK_MAGIC) and buf[: len(_RANS_FALLBACK_MAGIC)].tobytes() == _RANS_FALLBACK_MAGIC:
        raw = buf.tobytes()
        n_hdr, len_hi, len_lo = struct.unpack_from("<QQQ", raw, 8)
        if int(n_hdr) != n_i:
            raise ValueError(f"rANS blob length mismatch: expected {n_i}, got {n_hdr}")
        off = 32
        hi = np.frombuffer(zlib.decompress(raw[off : off + len_hi]), dtype=np.uint8)
        off += len_hi
        lo = np.frombuffer(zlib.decompress(raw[off : off + len_lo]), dtype=np.uint8)
        merged = zexp_merge_bf16(hi, lo)
        if out is None:
            return merged
        assert dst is not None
        dst[:n_i] = merged
        return out if out.size == n_i else dst[:n_i]
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_rans_lohi_decode_bf16"):
        if dst is None:
            dst = np.empty(n_i, dtype=np.uint16)
        out_cnt = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_rans_lohi_decode_bf16(
                buf.ctypes.data,
                int(buf.size),
                dst.ctypes.data if n_i > 0 else 0,
                n_i,
                ctypes.byref(out_cnt),
            )
        )
        if rc == 0 and int(out_cnt.value) == n_i:
            if out is None:
                return dst
            return out if out.size == n_i else dst[:n_i]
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


def lsd_radix_sort_u64(
    keys: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Stable ascending sort of uint64 keys (native LSD radix sort or NumPy fallback)."""
    arr = np.ascontiguousarray(keys, dtype=np.uint64).ravel()
    n = int(arr.size)
    if out is not None:
        if (
            not isinstance(out, np.ndarray)
            or out.dtype != np.uint64
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or int(out.size) < n
        ):
            raise ValueError("out must be a writeable C-contiguous uint64 ndarray with size >= len(keys)")
        dst = out.ravel()
    else:
        dst = None

    if n <= 1:
        if out is None:
            return arr.copy()
        assert dst is not None
        if n == 1:
            dst[0] = arr[0]
        return out if out.size == n else dst[:n]

    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_lsd_radix_sort_u64"):
        if dst is None:
            dst = np.empty(n, dtype=np.uint64)
            src = arr
        else:
            src = arr.copy() if np.shares_memory(arr, dst) else arr
        rc = lib.nexus_lsd_radix_sort_u64(src.ctypes.data, dst.ctypes.data, n)
        if rc == 0:
            if out is None:
                return dst
            return out if out.size == n else dst[:n]
    sorted_arr = np.sort(arr, kind="stable")
    if out is None:
        return sorted_arr
    assert dst is not None
    dst[:n] = sorted_arr
    return out if out.size == n else dst[:n]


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


def elias_fano_next_geq_compressed_batch(
    high_words: np.ndarray,
    low_words: np.ndarray,
    n: int,
    low_bits: int,
    base: int,
    queries: Sequence[int] | np.ndarray,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Query compressed Elias-Fano `(high_words, low_words)` via native `nexus_elias_fano_next_geq_batch`.

    Returns `(out_vals_u64, out_idxs_i64)` on success, or `None` if native kernel
    is unavailable or returns an error code.
    """
    n_i = int(n)
    lb_i = int(low_bits)
    base_i = int(base)
    if n_i < 0 or not (0 <= lb_i <= 64) or base_i < 0:
        return None
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_elias_fano_next_geq_batch"):
        return None
    hw = np.ascontiguousarray(high_words, dtype=np.uint64).ravel()
    lw = np.ascontiguousarray(low_words, dtype=np.uint64).ravel()
    q = np.ascontiguousarray(queries, dtype=np.uint64).ravel()
    nq = int(q.size)
    out_vals = np.empty(nq, dtype=np.uint64)
    if nq == 0:
        return out_vals, np.empty(0, dtype=np.int64)
    out_idxs_u64 = np.empty(nq, dtype=np.uint64)
    rc = int(
        lib.nexus_elias_fano_next_geq_batch(
            hw.ctypes.data if hw.size > 0 else 0,
            int(hw.size),
            lw.ctypes.data if lw.size > 0 else 0,
            n_i,
            lb_i,
            base_i,
            q.ctypes.data,
            nq,
            out_vals.ctypes.data,
            out_idxs_u64.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return out_vals, out_idxs_u64.astype(np.int64)


def sparse_ffn_q4_0_v2(
    w_gate_q4: bytes | np.ndarray,
    w_up_q4: bytes | np.ndarray,
    w_down_cols_q4: bytes | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    tau: float = 0.05,
    tau_gate: float = -1.0,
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
            ctypes.c_float(float(tau_gate)),
            ctypes.c_float(float(tau)),
            0,  # out_gate_passed_or_null
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    w_g = _dequant_q4_0_np(g_buf.tobytes(), int(inter), int(hidden))
    w_u = _dequant_q4_0_np(u_buf.tobytes(), int(inter), int(hidden))
    w_d = _dequant_q4_0_np(d_buf.tobytes(), int(inter), int(hidden))
    return sparse_ffn_f32_v2(w_g, w_u, w_d, x_f32, tau=tau, tau_gate=tau_gate)


def sparse_ffn_f32_v2(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down_cols: np.ndarray,
    x_f32: np.ndarray,
    tau: float = 0.05,
    tau_gate: float = -1.0,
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
            ctypes.c_float(float(tau_gate)),
            ctypes.c_float(float(tau)),
            0,  # out_gate_passed_or_null
            ctypes.byref(active),
        )
        if rc == 0:
            return (y[0] if is_1d else y), int(active.value)

    # Gate-First early exit: only evaluate W_up rows where |silu(gate)| > gate_thr
    y = np.zeros((M, hidden), dtype=np.float32)
    active_cnt = 0
    thr = float(tau)
    gate_act = _silu_f32(x2 @ wg.T)
    if float(tau_gate) >= 0.0:
        gate_thr = np.float32(float(tau_gate))
    else:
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
    "nxq4_parseval": NEXUS_KV_NXQ4_H,
    "nxq2_parseval": NEXUS_KV_NXQ2_H,
    "nxq2_e8_parseval": NEXUS_KV_NXQ2_E8,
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
# v30.0 HYPERION Native Bindings (NXAR v4, ZEXP-COMPACT, Rank9, Guard, Disk-KV)
# ---------------------------------------------------------------------------
_ZEXP_COMPACT_MAGIC = b"NXZC3001"
_ZEXP_COMPACT_FB_MAGIC = b"NXZCPY01"
_ZEXP_COMPACT_HDR = struct.Struct("<8sBBBBQIII")  # 32B header


def _as_readonly_u8(buf: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf).view(np.uint8).ravel()
    return np.frombuffer(buf, dtype=np.uint8)


def rans_lohi_decode_bf16_ex(
    src: bytes | bytearray | memoryview | np.ndarray,
    dst_u16_or_count: int | np.ndarray,
    verify_crc: bool = True,
    single_thread: bool = False,
) -> np.ndarray:
    """Decode NXAR v1/v2/v3/v4 BF16 stream with optional CRC skip & single-thread mode."""
    buf = _as_readonly_u8(src)
    if buf.size == 0:
        raise ValueError("Empty NXAR buffer")

    is_count = isinstance(dst_u16_or_count, (int, np.integer))
    if is_count:
        max_elems = int(dst_u16_or_count)
        if max_elems < 0:
            raise ValueError(f"dst count must be >= 0, got {max_elems}")
        out = np.empty(max_elems, dtype=np.uint16)
    else:
        arr = np.asarray(dst_u16_or_count)
        if arr.dtype != np.uint16 or not arr.flags.c_contiguous or not arr.flags.writeable:
            raise ValueError("dst_u16 must be a writeable C-contiguous uint16 ndarray")
        out = arr.ravel()
        max_elems = int(out.size)

    if buf.size >= 8 and buf[:8].tobytes() == _RANS_FALLBACK_MAGIC:
        dec = rans_lohi_decode_bf16(buf.tobytes(), max_elems)
        if is_count:
            return dec
        out[: dec.size] = dec
        return dst_u16_or_count if dec.size == max_elems else out[: dec.size]

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rans_lohi_decode_bf16_ex"):
        out_cnt = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_rans_lohi_decode_bf16_ex(
                buf.ctypes.data,
                int(buf.size),
                out.ctypes.data if max_elems > 0 else 0,
                max_elems,
                ctypes.byref(out_cnt),
                1 if verify_crc else 0,
                1 if single_thread else 0,
            )
        )
        got = int(out_cnt.value)
        if rc != 0:
            raise ValueError(f"Native NXAR ex decode failed (rc={rc}, out_cnt={got}, max_elems={max_elems})")
        if is_count and got != max_elems:
            raise ValueError(f"Native NXAR ex decode length mismatch (out_cnt={got}, expected={max_elems})")
        if is_count:
            return out
        return dst_u16_or_count if got == max_elems else out[:got]

    if lib is not None and hasattr(lib, "nexus_rans_lohi_decode_bf16"):
        out_cnt = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_rans_lohi_decode_bf16(
                buf.ctypes.data,
                int(buf.size),
                out.ctypes.data if max_elems > 0 else 0,
                max_elems,
                ctypes.byref(out_cnt),
            )
        )
        got = int(out_cnt.value)
        if rc != 0 or (is_count and got != max_elems):
            raise ValueError(f"Native NXAR decode failed (rc={rc}, out_cnt={got}, expected={max_elems})")
        if is_count:
            return out
        return dst_u16_or_count if got == max_elems else out[:got]

    raise RuntimeError("Unable to decode BF16 NXAR stream (native library unavailable)")


def zexp_compact_encode_bf16(src_u16: np.ndarray) -> bytes:
    """Encode BF16 uint16 values via compact 1-table ZEXP-COMPACT codec (0 bit flips).

    Returns `b""` when the stream is incompressible (`RAW_BYPASS`).
    """
    arr = np.ascontiguousarray(src_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    if n == 0:
        return b""

    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_zexp_compact_encode_bf16"):
        cap = max(512, n * 4 + 512)
        out = _get_nxar_enc_buf(cap)
        out_bytes = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_zexp_compact_encode_bf16(
                arr.ctypes.data,
                n,
                out.ctypes.data,
                cap,
                ctypes.byref(out_bytes),
            )
        )
        if rc == 0:
            return b""
        if rc < 0:
            raise ValueError(f"nexus_zexp_compact_encode_bf16 failed rc={rc}")
        written = int(out_bytes.value) if int(out_bytes.value) > 0 else rc
        return bytes(memoryview(out)[:written])

    exp_hi, sm_lo = zexp_split_bf16(arr)
    exp_raw = exp_hi.tobytes()
    sm_raw = sm_lo.tobytes()
    exp_c = zlib.compress(exp_raw, level=3)
    sm_c = zlib.compress(sm_raw, level=1)
    exp_codec, exp_body = (1, exp_c) if len(exp_c) < len(exp_raw) else (0, exp_raw)
    sm_codec, sm_body = (1, sm_c) if len(sm_c) < len(sm_raw) else (0, sm_raw)
    body = exp_body + sm_body
    if _ZEXP_COMPACT_HDR.size + len(body) >= arr.nbytes:
        return b""
    crc = zlib.crc32(body) & 0xFFFFFFFF
    hdr = _ZEXP_COMPACT_HDR.pack(
        _ZEXP_COMPACT_FB_MAGIC, 0, exp_codec, sm_codec, 0, n, len(exp_body), len(sm_body), crc
    )
    return hdr + body


def zexp_compact_decode_bf16(
    src: bytes | bytearray | memoryview | np.ndarray,
    out_count_cap: Optional[int] = None,
    verify_crc: bool = True,
) -> np.ndarray:
    """Decode ZEXP-COMPACT BF16 blob (`NXZC3001` native or `NXZCPY01` fallback) to uint16."""
    buf = _as_readonly_u8(src)
    if buf.size == 0:
        raise ValueError("Empty ZEXP-COMPACT buffer")

    if buf.size >= _ZEXP_COMPACT_HDR.size and buf[:8].tobytes() == _ZEXP_COMPACT_FB_MAGIC:
        raw = buf.tobytes()
        _magic, _flags, exp_codec, sm_codec, _rsv, count, exp_bytes, sm_bytes, body_crc = (
            _ZEXP_COMPACT_HDR.unpack_from(raw, 0)
        )
        if out_count_cap is not None and int(count) > int(out_count_cap):
            raise ValueError(f"ZEXP-COMPACT count {count} exceeds cap {out_count_cap}")
        body_start = _ZEXP_COMPACT_HDR.size
        body_end = body_start + int(exp_bytes) + int(sm_bytes)
        if body_end != len(raw):
            raise ValueError(f"ZEXP-COMPACT length mismatch: expected {body_end}, got {len(raw)}")
        body = raw[body_start:body_end]
        if verify_crc and (zlib.crc32(body) & 0xFFFFFFFF) != int(body_crc):
            raise ValueError("ZEXP-COMPACT CRC32 mismatch")
        exp_part = body[: int(exp_bytes)]
        sm_part = body[int(exp_bytes) :]
        exp_raw = zlib.decompress(exp_part) if exp_codec == 1 else exp_part
        sm_raw = zlib.decompress(sm_part) if sm_codec == 1 else sm_part
        if len(exp_raw) != int(count) or len(sm_raw) != int(count):
            raise ValueError("ZEXP-COMPACT decoded plane size mismatch")
        return zexp_merge_bf16(
            np.frombuffer(exp_raw, dtype=np.uint8),
            np.frombuffer(sm_raw, dtype=np.uint8),
        )

    if out_count_cap is not None:
        max_elems = int(out_count_cap)
        if max_elems < 0:
            raise ValueError(f"out_count_cap must be >= 0, got {max_elems}")
    else:
        if buf.size < _ZEXP_COMPACT_HDR.size:
            raise ValueError(f"Truncated ZEXP-COMPACT header ({buf.size} bytes)")
        if buf[:8].tobytes() != _ZEXP_COMPACT_MAGIC:
            raise ValueError("Invalid ZEXP-COMPACT magic")
        (max_elems,) = struct.unpack_from("<Q", buf.tobytes(), 12)
        if max_elems > (1 << 28):
            raise ValueError(f"ZEXP-COMPACT header count too large: {max_elems}")

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_zexp_compact_decode_bf16"):
        out = np.empty(max_elems, dtype=np.uint16)
        out_cnt = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_zexp_compact_decode_bf16(
                buf.ctypes.data,
                int(buf.size),
                out.ctypes.data if max_elems > 0 else 0,
                max_elems,
                ctypes.byref(out_cnt),
                1 if verify_crc else 0,
            )
        )
        got = int(out_cnt.value)
        if rc != 0:
            raise ValueError(f"Native ZEXP-COMPACT decode failed (rc={rc}, out_cnt={got}, cap={max_elems})")
        return out if got == max_elems else out[:got]

    raise RuntimeError("Unable to decode native NXZC3001 stream (native library unavailable)")


def _popcount_u64_arr_np(words: np.ndarray) -> np.ndarray:
    v = words.astype(np.uint64, copy=True)
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    v = v - ((v >> np.uint64(1)) & m1)
    v = (v & m2) + ((v >> np.uint64(2)) & m2)
    v = (v + (v >> np.uint64(4))) & m4
    return ((v * h01) >> np.uint64(56)).astype(np.uint64)


def bitmap_build_rank9_dir(words: np.ndarray) -> np.ndarray:
    """Build 2-level Rank9 directory (`((num_words + 7) // 8) * 2` uint64 entries)."""
    w = np.ascontiguousarray(words, dtype=np.uint64).ravel()
    nw = int(w.size)
    if nw == 0:
        return np.empty(0, dtype=np.uint64)
    n_blocks = (nw + 7) >> 3
    dir_len = n_blocks * 2

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_bitmap_build_rank9_dir"):
        out = np.empty(dir_len, dtype=np.uint64)
        written = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_bitmap_build_rank9_dir(
                w.ctypes.data,
                nw,
                out.ctypes.data,
                dir_len,
                ctypes.byref(written),
            )
        )
        if rc == 0:
            return out[: int(written.value)]
        raise ValueError(f"nexus_bitmap_build_rank9_dir failed rc={rc}")

    counts = _popcount_u64_arr_np(w)
    out = np.zeros(dir_len, dtype=np.uint64)
    running = 0
    for bi in range(n_blocks):
        w0 = bi << 3
        w1 = min(nw, w0 + 8)
        out[bi * 2] = np.uint64(running)
        sub = 0
        rel_packed = 0
        for j in range(1, 8):
            idx = w0 + j - 1
            if idx < w1:
                sub += int(counts[idx])
            rel_packed |= (sub & 0x1FF) << ((j - 1) * 9)
        out[bi * 2 + 1] = np.uint64(rel_packed)
        running += int(np.sum(counts[w0:w1]))
    return out


def bitmap_contains_and_rank_batch(
    words: np.ndarray,
    universe_bits: int,
    rank9_dir_or_none: Optional[np.ndarray],
    queries: np.ndarray | Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fused parallel contains + inclusive rank returning `(hits_u8, inc_ranks_u32)`.

    Raises `ValueError` if any query is `>= universe_bits` (native `rc == -2`).
    """
    w = np.ascontiguousarray(words, dtype=np.uint64).ravel()
    q = np.ascontiguousarray(queries, dtype=np.uint64).ravel()
    u_bits = int(universe_bits)
    nq = int(q.size)
    if nq == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint32)

    r9 = (
        np.ascontiguousarray(rank9_dir_or_none, dtype=np.uint64).ravel()
        if rank9_dir_or_none is not None
        else None
    )
    out_hits = np.empty(nq, dtype=np.uint8)
    out_ranks = np.empty(nq, dtype=np.uint32)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_bitmap_contains_and_rank_batch"):
        rc = int(
            lib.nexus_bitmap_contains_and_rank_batch(
                w.ctypes.data if w.size > 0 else 0,
                int(w.size),
                u_bits,
                r9.ctypes.data if r9 is not None and r9.size > 0 else 0,
                int(r9.size) if r9 is not None else 0,
                q.ctypes.data,
                nq,
                out_hits.ctypes.data,
                out_ranks.ctypes.data,
            )
        )
        if rc == -2:
            raise ValueError(f"Query out of [0, {u_bits}) bounds")
        if rc != 0:
            raise ValueError(f"nexus_bitmap_contains_and_rank_batch failed rc={rc}")
        return out_hits, out_ranks

    if int(q.max()) >= u_bits:
        raise ValueError(f"Query out of [0, {u_bits}) bounds")
    dir_use = r9 if (r9 is not None and r9.size >= ((w.size + 7) >> 3) * 2) else bitmap_build_rank9_dir(w)
    w_idx = q >> np.uint64(6)
    bit_off = q & np.uint64(63)
    all_ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    for i in range(nq):
        wi = int(w_idx[i])
        bo = bit_off[i]
        bi = wi >> 3
        word = w[wi]
        out_hits[i] = np.uint8((word >> bo) & np.uint64(1))
        base = int(dir_use[bi * 2])
        sub_j = wi & 7
        rel = int((dir_use[bi * 2 + 1] >> np.uint64((sub_j - 1) * 9)) & np.uint64(0x1FF)) if sub_j > 0 else 0
        mask = ((np.uint64(2) << bo) - np.uint64(1)) if bo < np.uint64(63) else all_ones
        out_ranks[i] = np.uint32(base + rel + int(word & mask).bit_count())
    return out_hits, out_ranks


# ---------------------------------------------------------------------------
# v36.0 HYPERION Zero-Extra-RAM Q4_0_4X4, Decode Max-M, Causal KV & Head Bridge
# ---------------------------------------------------------------------------


def quant_mat_bytes(qtype: int, rows: int, cols: int) -> int:
    """Exact serialized weight byte size (Q4_0_4X4 guarantees 0 extra bytes vs Q4_0)."""
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_quant_mat_bytes"):
        return int(lib.nexus_quant_mat_bytes(int(qtype), int(rows), int(cols)))
    qt = int(qtype)
    if qt == NEXUS_QTYPE_Q4_0_4X4:
        qt = NEXUS_QTYPE_Q4_0
    return int(quant_row_bytes(qt, int(cols))) * int(rows)


def quant_repack_q4_0_to_4x4(
    src_q4_0: bytes | bytearray | memoryview | np.ndarray,
    rows: int,
    cols: int,
) -> bytes:
    """Lossless zero-extra-RAM repack from row-wise Q4_0 to 4-row SoA Q4_0_4X4."""
    r_i, c_i = int(rows), int(cols)
    need = quant_mat_bytes(NEXUS_QTYPE_Q4_0_4X4, r_i, c_i)
    src = _as_readonly_u8(src_q4_0)
    if src.size < need:
        raise ValueError(f"Q4_0 buffer too small: {src.size} < {need}")
    dst = np.empty(need, dtype=np.uint8)
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_quant_repack_q4_0_to_4x4"):
        raise RuntimeError("nexus_quant_repack_q4_0_to_4x4 is unavailable")
    rc = int(lib.nexus_quant_repack_q4_0_to_4x4(src.ctypes.data, r_i, c_i, dst.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_quant_repack_q4_0_to_4x4 failed rc={rc}")
    return dst.tobytes()


def quant_unpack_4x4_to_q4_0(
    src_4x4: bytes | bytearray | memoryview | np.ndarray,
    rows: int,
    cols: int,
) -> bytes:
    """Lossless inverse unpack from 4-row SoA Q4_0_4X4 back to row-wise Q4_0."""
    r_i, c_i = int(rows), int(cols)
    need = quant_mat_bytes(NEXUS_QTYPE_Q4_0, r_i, c_i)
    src = _as_readonly_u8(src_4x4)
    if src.size < need:
        raise ValueError(f"Q4_0_4X4 buffer too small: {src.size} < {need}")
    dst = np.empty(need, dtype=np.uint8)
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_quant_unpack_4x4_to_q4_0"):
        raise RuntimeError("nexus_quant_unpack_4x4_to_q4_0 is unavailable")
    rc = int(lib.nexus_quant_unpack_4x4_to_q4_0(src.ctypes.data, r_i, c_i, dst.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_quant_unpack_4x4_to_q4_0 failed rc={rc}")
    return dst.tobytes()


def set_decode_max_m(max_m: int) -> int:
    """Configure heterogeneous big-core decode threshold M (default 8, clamped [1, 64])."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_set_decode_max_m"):
        raise RuntimeError("nexus_set_decode_max_m is unavailable")
    return int(lib.nexus_set_decode_max_m(int(max_m)))


def get_decode_max_m() -> int:
    """Query active heterogeneous big-core decode threshold M."""
    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_get_decode_max_m"):
        return int(lib.nexus_get_decode_max_m())
    return 8


def bitmap_contains_and_rank_batch_u64(
    words: np.ndarray,
    rank9_dir_or_none: Optional[np.ndarray],
    queries: np.ndarray | Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Server-scale 64-bit fused contains + inclusive rank returning `(hits_u8, inc_ranks_u64)`."""
    w = np.ascontiguousarray(words, dtype=np.uint64).ravel()
    q = np.ascontiguousarray(queries, dtype=np.uint64).ravel()
    nq = int(q.size)
    if nq == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint64)
    r9 = (
        np.ascontiguousarray(rank9_dir_or_none, dtype=np.uint64).ravel()
        if rank9_dir_or_none is not None
        else None
    )
    out_hits = np.empty(nq, dtype=np.uint8)
    out_ranks = np.empty(nq, dtype=np.uint64)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_bitmap_contains_and_rank_batch_u64"):
        rc = int(
            lib.nexus_bitmap_contains_and_rank_batch_u64(
                w.ctypes.data if w.size > 0 else 0,
                int(w.size),
                r9.ctypes.data if r9 is not None and r9.size > 0 else 0,
                q.ctypes.data,
                nq,
                out_hits.ctypes.data,
                out_ranks.ctypes.data,
            )
        )
        if rc == -2:
            raise ValueError("Query out of bitmap bounds")
        if rc != 0:
            raise RuntimeError(f"nexus_bitmap_contains_and_rank_batch_u64 failed rc={rc}")
        return out_hits, out_ranks
    h_u32, r_u32 = bitmap_contains_and_rank_batch(w, int(w.size) * 64, r9, q)
    return h_u32, r_u32.astype(np.uint64)


def kv_paged_attn_multihead_ex_f32(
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
    q_positions: Optional[np.ndarray] = None,
    causal: bool = False,
    return_kept: Optional[bool] = None,
) -> Any:
    """Multi-head GQA paged attention with optional exact causal masking and `q_positions`."""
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
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_kv_paged_attn_multihead_ex_f32"):
        out = np.empty((num_q_heads, num_q_tokens, head_dim), dtype=np.float32)
        kept_total = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_kv_paged_attn_multihead_ex_f32(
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
                qp.ctypes.data if qp is not None else 0,
                1 if causal else 0,
                out.ctypes.data,
                ctypes.byref(kept_total),
            )
        )
        if rc == 0:
            res = out[:, 0, :] if squeeze_t else out
            return (res, int(kept_total.value)) if want_kept else res
        raise RuntimeError(f"nexus_kv_paged_attn_multihead_ex_f32 failed rc={rc}")
    if causal or qp is not None:
        raise RuntimeError("nexus_kv_paged_attn_multihead_ex_f32 is required for causal masking")
    return kv_paged_attn_multihead_f32(
        q_f32, k_pool, v_pool, k_means_f32, r_pages_f32, k_mins_f32, k_maxs_f32, page_lens,
        k_scales=k_scales, v_scales=v_scales, page_table=page_table, kv_format=kv_format,
        mode=mode, is_fwht=is_fwht, eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d, return_kept=return_kept,
    )


def ggml_try_head_topk_bf16x(
    lm_head: "NexusMatrix",
    x_f32: np.ndarray,
    topk: int,
) -> tuple[int, np.ndarray, np.ndarray, Optional[dict[str, float]]]:
    """Certified exact LM-head Top-K bridge (`rc=1` ok, `0` fallback, `<0` err)."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(1, -1) if x.ndim == 1 else x
    m_i = int(x2.shape[0])
    k_i = int(topk)
    out_ids = np.empty((m_i, k_i), dtype=np.int32)
    out_scores = np.empty((m_i, k_i), dtype=np.float32)
    lib = _get_core_lib()
    if lib is None or not hasattr(lib, "nexus_ggml_try_head_topk_bf16x") or getattr(lm_head, "_handle", None) is None:
        return 0, out_ids, out_scores, None
    st = NexusHeadStatsC()
    rc = int(
        lib.nexus_ggml_try_head_topk_bf16x(
            lm_head._handle,
            x2.ctypes.data,
            m_i,
            k_i,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
            ctypes.byref(st),
        )
    )
    stats = (
        {
            "vocab_size": int(st.vocab_size),
            "survivors": int(st.survivors),
            "topk": int(st.topk),
            "pruned_pct": float(st.pruned_pct),
            "stage1_ms": float(st.stage1_ms),
            "stage2_ms": float(st.stage2_ms),
        }
        if rc == 1
        else None
    )
    return rc, out_ids, out_scores, stats


def guard_create(
    max_rep_single: int = 16,
    max_rep_short: int = 8,
    max_rep_long: int = 4,
    max_consec_ws: int = 96,
    max_empty_table_rows: int = 6,
) -> Optional[int]:
    """Allocate a native C++20 `NexusGuardHandle`, or return `None` if unavailable."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_guard_create"):
        return None
    handle = lib.nexus_guard_create(
        int(max_rep_single),
        int(max_rep_short),
        int(max_rep_long),
        int(max_consec_ws),
        int(max_empty_table_rows),
    )
    return int(handle) if handle else None


def guard_free(handle: Optional[int]) -> None:
    """Release a native `NexusGuardHandle`."""
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_guard_free"):
        lib.nexus_guard_free(int(handle))


def guard_reset(handle: Optional[int], reset_stats: bool = False) -> None:
    """Reset per-turn ring buffers and FSM state on a native `NexusGuardHandle`."""
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_guard_reset"):
        lib.nexus_guard_reset(int(handle), 1 if reset_stats else 0)


def guard_observe_one(
    handle: int,
    token_id: Optional[int],
    text_delta: str | bytes = "",
) -> NexusGuardResultC:
    """Observe one token and/or UTF-8 delta through native `DegenerationGuard`."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_guard_observe_one"):
        raise RuntimeError("nexus_guard_observe_one is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusGuardHandle")
    if isinstance(text_delta, (bytes, bytearray, memoryview)):
        raw = bytes(text_delta)
    else:
        raw = str(text_delta).encode("utf-8", errors="replace") if text_delta else b""
    u8_buf = np.frombuffer(raw, dtype=np.uint8) if raw else None
    out = NexusGuardResultC()
    rc = int(
        lib.nexus_guard_observe_one(
            int(handle),
            int(token_id) if token_id is not None else 0,
            1 if token_id is not None else 0,
            u8_buf.ctypes.data if u8_buf is not None else 0,
            int(len(raw)),
            ctypes.byref(out),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_guard_observe_one failed rc={rc}")
    return out


def guard_observe_batch(
    handle: int,
    token_ids_or_none: Optional[np.ndarray | Sequence[int]],
    utf8_concat_or_none: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
    utf8_offsets_or_none: Optional[np.ndarray | Sequence[int]] = None,
    num_tokens: Optional[int] = None,
) -> NexusGuardResultC:
    """Batch-observe token IDs and/or concatenated UTF-8 deltas via native `DegenerationGuard`."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_guard_observe_batch"):
        raise RuntimeError("nexus_guard_observe_batch is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusGuardHandle")

    toks = (
        np.ascontiguousarray(token_ids_or_none, dtype=np.int64).ravel()
        if token_ids_or_none is not None
        else None
    )
    offs = (
        np.ascontiguousarray(utf8_offsets_or_none, dtype=np.uint32).ravel()
        if utf8_offsets_or_none is not None
        else None
    )
    u8 = _as_readonly_u8(utf8_concat_or_none) if utf8_concat_or_none is not None else None

    if num_tokens is None:
        if toks is not None:
            n_tok = int(toks.size)
        elif offs is not None and offs.size > 0:
            n_tok = int(offs.size) - 1
        else:
            n_tok = 0
    else:
        n_tok = int(num_tokens)

    if u8 is not None and (offs is None or int(offs.size) != n_tok + 1):
        raise ValueError(f"utf8_offsets must have length num_tokens + 1 ({n_tok + 1})")
    if toks is not None and int(toks.size) < n_tok:
        raise ValueError(f"token_ids length {toks.size} < num_tokens {n_tok}")

    out = NexusGuardResultC()
    rc = int(
        lib.nexus_guard_observe_batch(
            int(handle),
            toks.ctypes.data if toks is not None and toks.size > 0 else 0,
            u8.ctypes.data if u8 is not None and u8.size > 0 else 0,
            offs.ctypes.data if offs is not None and offs.size > 0 else 0,
            n_tok,
            ctypes.byref(out),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_guard_observe_batch failed rc={rc}")
    return out


def guard_check_logits_f32(logits: np.ndarray) -> NexusGuardResultC:
    """Validate float32 logits `[vocab]` or `[num_rows, vocab]` via native C++20 guard."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_guard_check_logits_f32"):
        raise RuntimeError("nexus_guard_check_logits_f32 is unavailable")
    arr = np.ascontiguousarray(logits, dtype=np.float32)
    if arr.size == 0:
        num_rows, vocab, ptr = 0, 0, 0
    elif arr.ndim == 1:
        num_rows, vocab, ptr = 1, int(arr.shape[0]), arr.ctypes.data
    else:
        vocab = int(arr.shape[-1])
        num_rows = int(arr.size // max(1, vocab))
        ptr = arr.ctypes.data
    out = NexusGuardResultC()
    rc = int(lib.nexus_guard_check_logits_f32(ptr, num_rows, vocab, ctypes.byref(out)))
    if rc != 0:
        raise RuntimeError(f"nexus_guard_check_logits_f32 failed rc={rc}")
    return out


def disk_slab_open(
    slab_path: str | os.PathLike[str],
    prefer_direct: bool = False,
) -> Optional[int]:
    """Open a KV29 `context.nxkv` slab file for native O(1)-RAM streaming attention."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_disk_slab_open"):
        return None
    path_bytes = os.fspath(slab_path)
    if isinstance(path_bytes, str):
        path_bytes = path_bytes.encode("utf-8")
    handle = lib.nexus_disk_slab_open(path_bytes, 1 if prefer_direct else 0)
    return int(handle) if handle else None


def disk_slab_close(handle: Optional[int]) -> None:
    """Close a native `NexusDiskSlabHandle`."""
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_disk_slab_close"):
        lib.nexus_disk_slab_close(int(handle))


def disk_kv_attend_f32(
    handle: Optional[int],
    page_descs_bytes_or_array: bytes | bytearray | memoryview | np.ndarray | Sequence[NexusDiskPageDescC],
    q_f32: np.ndarray,
    q_positions_or_none: Optional[np.ndarray | Sequence[int]],
    num_q_heads: int,
    num_kv_heads: int,
    num_q_tokens: int,
    head_dim: int,
    inv_sqrt_d: float,
    causal: bool = False,
) -> tuple[int, Optional[np.ndarray], int, int, int]:
    """Run native O(1)-RAM disk-KV streaming FlashAttention-2.

    Returns `(rc, out_f32, bytes_read, crc_checks, fail_page)`:
      - `rc == 0`: success, `out_f32` has shape `[num_q_heads, num_q_tokens, head_dim]`.
      - `rc == -2`: CRC32/header integrity failure at 1-based `fail_page`.
      - `rc == -4`: unsupported `mode_id`/`codec_id` or missing native symbol (fall back to Python).
      - `rc == -1`: invalid arguments or I/O error.
    """
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_disk_kv_attend_f32"):
        return (-4, None, 0, 0, 0)

    desc_size = ctypes.sizeof(NexusDiskPageDescC)
    if isinstance(page_descs_bytes_or_array, (bytes, bytearray, memoryview)):
        p_buf = np.frombuffer(page_descs_bytes_or_array, dtype=np.uint8)
        if p_buf.size % desc_size != 0:
            raise ValueError(f"page_descs byte length {p_buf.size} not divisible by {desc_size}")
        num_pages = int(p_buf.size // desc_size)
        p_ptr = p_buf.ctypes.data if num_pages > 0 else 0
    elif isinstance(page_descs_bytes_or_array, np.ndarray):
        p_buf = np.ascontiguousarray(page_descs_bytes_or_array).view(np.uint8).ravel()
        if p_buf.size % desc_size != 0:
            raise ValueError(f"page_descs byte length {p_buf.size} not divisible by {desc_size}")
        num_pages = int(p_buf.size // desc_size)
        p_ptr = p_buf.ctypes.data if num_pages > 0 else 0
    elif isinstance(page_descs_bytes_or_array, ctypes.Array):
        num_pages = int(len(page_descs_bytes_or_array))
        p_buf = None
        p_ptr = ctypes.addressof(page_descs_bytes_or_array) if num_pages > 0 else 0
    else:
        seq = list(page_descs_bytes_or_array)
        num_pages = len(seq)
        if num_pages > 0:
            arr_c = (NexusDiskPageDescC * num_pages)(*seq)
            p_buf = arr_c  # keep alive during C call
            p_ptr = ctypes.addressof(arr_c)
        else:
            p_buf = None
            p_ptr = 0

    hq = int(num_q_heads)
    hkv = int(num_kv_heads)
    qt = int(num_q_tokens)
    hd = int(head_dim)
    if num_pages == 0:
        return (0, np.zeros((hq, qt, hd), dtype=np.float32), 0, 0, 0)

    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    q_pos = (
        np.ascontiguousarray(q_positions_or_none, dtype=np.int64).ravel()
        if q_positions_or_none is not None
        else None
    )
    out = np.empty((hq, qt, hd), dtype=np.float32)
    bytes_read = ctypes.c_uint64(0)
    crc_checks = ctypes.c_uint64(0)
    fail_page = ctypes.c_uint64(0)

    rc = int(
        lib.nexus_disk_kv_attend_f32(
            int(handle),
            p_ptr,
            num_pages,
            q.ctypes.data,
            q_pos.ctypes.data if q_pos is not None and q_pos.size > 0 else 0,
            hq,
            hkv,
            qt,
            hd,
            ctypes.c_float(float(inv_sqrt_d)),
            1 if causal else 0,
            out.ctypes.data,
            ctypes.byref(bytes_read),
            ctypes.byref(crc_checks),
            ctypes.byref(fail_page),
        )
    )
    del p_buf
    if rc != 0:
        return (rc, None, int(bytes_read.value), int(crc_checks.value), int(fail_page.value))
    return (0, out, int(bytes_read.value), int(crc_checks.value), 0)


# ---------------------------------------------------------------------------
# v32.0 AETHER Native Bindings (CRC32, GEMM, RMSNorm, RoPE, SwiGLU, Delta-BP)
# ---------------------------------------------------------------------------
_DELTA_BP_MAGIC_V32 = b"NXDB3001"
_DELTA_BP_PY_MAGIC = b"NXDBPY32"
_DELTA_BP_PY_HDR = struct.Struct("<8sBBBB4BIIII")  # 32B header aligned with NXDB3001


def crc32_ieee_update_fast(
    seed_crc: int,
    data: bytes | bytearray | memoryview | np.ndarray,
) -> int:
    """Rolling IEEE 802.3 CRC32 update via native SIMD kernel or `zlib.crc32`."""
    seed = int(seed_crc) & 0xFFFFFFFF
    buf = _as_readonly_u8(data)
    if buf.size == 0:
        return seed
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_crc32_ieee_update_fast"):
        return int(
            lib.nexus_crc32_ieee_update_fast(
                ctypes.c_uint32(seed),
                buf.ctypes.data,
                ctypes.c_size_t(int(buf.size)),
            )
        ) & 0xFFFFFFFF
    return int(zlib.crc32(buf.tobytes(), seed)) & 0xFFFFFFFF


def gemm_f32(w_f32: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    """Compute float32 `x @ w.T` for `w [rows, cols]`, `x [..., cols]` via native kernel or NumPy."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    if orig_shape[-1] != cols:
        raise ValueError(f"Shape mismatch: X={orig_shape}, W=({rows},{cols})")
    x2 = x.reshape(-1, cols)
    M = int(x2.shape[0])
    if M == 0 or rows == 0:
        return np.empty((*orig_shape[:-1], rows), dtype=np.float32)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_gemm_f32"):
        y = np.empty((M, rows), dtype=np.float32)
        rc = int(lib.nexus_gemm_f32(w.ctypes.data, rows, cols, x2.ctypes.data, M, y.ctypes.data))
        if rc == 0:
            return y.reshape(*orig_shape[:-1], rows)
    return (x2 @ w.T).astype(np.float32, copy=False).reshape(*orig_shape[:-1], rows)


def rmsnorm_f32(
    x: np.ndarray,
    weight: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """RMSNorm over trailing axis `dim` via native kernel or NumPy."""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = x_arr.shape
    dim = int(orig_shape[-1])
    if x_arr.size == 0 or dim == 0:
        return x_arr.copy()
    x2 = x_arr.reshape(-1, dim)
    M = int(x2.shape[0])
    w = (
        np.ones(dim, dtype=np.float32)
        if weight is None
        else np.ascontiguousarray(weight, dtype=np.float32).ravel()
    )
    if w.size != dim:
        raise ValueError(f"RMSNorm weight length {w.size} != dim {dim}")
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rmsnorm_f32"):
        out = np.empty((M, dim), dtype=np.float32)
        rc = int(
            lib.nexus_rmsnorm_f32(
                x2.ctypes.data,
                w.ctypes.data,
                M,
                dim,
                ctypes.c_float(float(eps)),
                out.ctypes.data,
            )
        )
        if rc == 0:
            return out.reshape(orig_shape)
    ms = np.mean(x2 * x2, axis=-1, keepdims=True)
    return ((x2 * np.reciprocal(np.sqrt(ms + np.float32(eps)))) * w).reshape(orig_shape)


def rope_inplace_f32(
    x: np.ndarray,
    pos_offset: int = 0,
    theta_base: float = 10000.0,
) -> np.ndarray:
    """Apply half-split NeoX RoPE in place to `[n_heads, seq_len, head_dim]` float32 tensor."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [n_heads, seq_len, head_dim] tensor, got {x.shape}")
    in_place = x.dtype == np.float32 and x.flags.c_contiguous and x.flags.writeable
    arr = x if in_place else np.ascontiguousarray(x, dtype=np.float32).copy()
    n_heads, seq_len, head_dim = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    half = head_dim // 2
    if n_heads == 0 or seq_len == 0 or half == 0:
        return arr

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_rope_inplace_f32"):
        rc = int(
            lib.nexus_rope_inplace_f32(
                arr.ctypes.data,
                n_heads,
                seq_len,
                head_dim,
                int(pos_offset),
                ctypes.c_float(float(theta_base)),
            )
        )
        if rc == 0:
            if not in_place and x.flags.writeable and x.dtype == np.float32:
                x[...] = arr
                return x
            return arr

    pos_ids = np.arange(int(pos_offset), int(pos_offset) + seq_len, dtype=np.float32)
    freqs = np.float32(1.0) / (
        np.float32(theta_base) ** (np.arange(0, half, dtype=np.float32) * np.float32(2.0) / np.float32(head_dim))
    )
    angles = pos_ids[:, None] * freqs[None, :]
    cos = np.cos(angles)[None, :, :]
    sin = np.sin(angles)[None, :, :]
    x1 = arr[:, :, :half].copy()
    x2 = arr[:, :, half : half * 2].copy()
    arr[:, :, :half] = x1 * cos - x2 * sin
    arr[:, :, half : half * 2] = x1 * sin + x2 * cos
    if not in_place and x.flags.writeable and x.dtype == np.float32:
        x[...] = arr
        return x
    return arr


def swiglu_act_f32(
    gate: np.ndarray,
    up: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute fused elementwise `silu(gate) * up` via native kernel or NumPy."""
    g = np.ascontiguousarray(gate, dtype=np.float32)
    u = np.ascontiguousarray(up, dtype=np.float32)
    if g.shape != u.shape:
        raise ValueError(f"gate shape {g.shape} != up shape {u.shape}")
    orig_shape = g.shape
    n = int(g.size)
    if out is not None:
        if out.dtype != np.float32 or not out.flags.c_contiguous or not out.flags.writeable or out.size != n:
            raise ValueError("out must be a writeable C-contiguous float32 array matching gate shape")
        y = out.ravel()
    else:
        y = np.empty(n, dtype=np.float32)
    if n == 0:
        return y.reshape(orig_shape)
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_swiglu_act_f32"):
        rc = int(lib.nexus_swiglu_act_f32(g.ravel().ctypes.data, u.ravel().ctypes.data, ctypes.c_size_t(n), y.ctypes.data))
        if rc == 0:
            return y.reshape(orig_shape)
    gf = g.ravel()
    uf = u.ravel()
    np.multiply(gf / (np.float32(1.0) + np.exp(-np.clip(gf, -60.0, 60.0))), uf, out=y)
    return y.reshape(orig_shape)


def delta_bp_encode_bf16(
    src_bf16: np.ndarray,
    n_heads: Optional[int] = None,
    seq_len: Optional[int] = None,
    head_dim: Optional[int] = None,
) -> bytes:
    """Encode BF16 `[n_heads, seq_len, head_dim]` tensor losslessly via native delta-byte-plane codec.

    Returns `b""` when the native codec signals incompressible fallback (`rc == -4`).
    """
    arr = np.ascontiguousarray(src_bf16, dtype=np.uint16)
    if arr.ndim == 3:
        h, t, d = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    elif arr.ndim == 2:
        h, t, d = 1, int(arr.shape[0]), int(arr.shape[1])
    elif arr.ndim == 1 and n_heads is not None and seq_len is not None and head_dim is not None:
        h, t, d = int(n_heads), int(seq_len), int(head_dim)
        if h * t * d != int(arr.size):
            raise ValueError(f"Element count {arr.size} != {h}*{t}*{d}")
    else:
        raise ValueError(f"Expected 3D [H,T,D] BF16 array or explicit (n_heads, seq_len, head_dim), got shape {arr.shape}")

    if h == 0 or t == 0 or d == 0:
        return b""

    flat = arr.ravel()
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_delta_bp_encode_bf16"):
        cap = max(512, flat.nbytes * 2 + 512)
        dst = np.empty(cap, dtype=np.uint8)
        out_bytes = ctypes.c_size_t(0)
        rc = int(
            lib.nexus_delta_bp_encode_bf16(
                flat.ctypes.data,
                h,
                t,
                d,
                dst.ctypes.data,
                ctypes.c_size_t(cap),
                ctypes.byref(out_bytes),
            )
        )
        if rc == -4:
            return b""
        if rc == 0:
            written = int(out_bytes.value)
            return dst[:written].tobytes() if written > 0 else b""
        raise ValueError(f"nexus_delta_bp_encode_bf16 failed rc={rc}")

    # Pure-NumPy lossless fallback (XOR along T on [H,D,T], split byte planes, zlib/raw race).
    hdt = np.ascontiguousarray(np.transpose(flat.reshape(h, t, d), (0, 2, 1)))
    delta = np.empty_like(hdt)
    delta[:, :, 0] = hdt[:, :, 0]
    if t > 1:
        delta[:, :, 1:] = hdt[:, :, 1:] ^ hdt[:, :, :-1]
    d_flat = delta.ravel()
    hi_raw = ((d_flat >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8).tobytes()
    lo_raw = (d_flat & np.uint16(0xFF)).astype(np.uint8).tobytes()
    hi_z = zlib.compress(hi_raw, level=3)
    lo_z = zlib.compress(lo_raw, level=3)
    c0, b0 = (1, hi_z) if len(hi_z) < len(hi_raw) else (0, hi_raw)
    c1, b1 = (1, lo_z) if len(lo_z) < len(lo_raw) else (0, lo_raw)
    lens = struct.pack("<II", len(b0), len(b1))
    body = b0 + b1
    if _DELTA_BP_PY_HDR.size + len(lens) + len(body) >= flat.nbytes:
        return b""
    crc = zlib.crc32(body) & 0xFFFFFFFF
    hdr = _DELTA_BP_PY_HDR.pack(_DELTA_BP_PY_MAGIC, 3, 2, 2, 1, c0, c1, 0, 0, h, t, d, crc)
    return hdr + lens + body


def delta_bp_decode_bf16(
    src: bytes | bytearray | memoryview | np.ndarray,
    dst_elems: Optional[int] = None,
) -> tuple[np.ndarray, int, int, int]:
    """Decode delta-byte-plane BF16 blob returning `(data_u16, n_heads, seq_len, head_dim)`."""
    buf = _as_readonly_u8(src)
    if buf.size < _DELTA_BP_PY_HDR.size:
        raise ValueError(f"Truncated delta_bp buffer ({buf.size} bytes)")

    magic = buf[:8].tobytes()
    if magic == _DELTA_BP_PY_MAGIC:
        raw = buf.tobytes()
        _m, _pred, elem_b, n_planes, _flags, c0, c1, _c2, _c3, h, t, d, body_crc = (
            _DELTA_BP_PY_HDR.unpack_from(raw, 0)
        )
        if elem_b != 2 or n_planes != 2:
            raise ValueError(f"Unsupported NXDBPY32 descriptor elem={elem_b}, planes={n_planes}")
        l0, l1 = struct.unpack_from("<II", raw, _DELTA_BP_PY_HDR.size)
        off = _DELTA_BP_PY_HDR.size + 8
        if off + l0 + l1 != len(raw):
            raise ValueError("NXDBPY32 length mismatch")
        b0 = raw[off : off + l0]
        b1 = raw[off + l0 : off + l0 + l1]
        if (zlib.crc32(b0 + b1) & 0xFFFFFFFF) != int(body_crc):
            raise ValueError("NXDBPY32 body CRC32 mismatch")
        hi_raw = zlib.decompress(b0) if c0 == 1 else b0
        lo_raw = zlib.decompress(b1) if c1 == 1 else b1
        expected = int(h) * int(t) * int(d)
        if len(hi_raw) != expected or len(lo_raw) != expected:
            raise ValueError("NXDBPY32 plane size mismatch")
        if dst_elems is not None and expected > int(dst_elems):
            raise ValueError(f"NXDBPY32 element count {expected} exceeds dst_elems {dst_elems}")
        hi = np.frombuffer(hi_raw, dtype=np.uint8).astype(np.uint16)
        lo = np.frombuffer(lo_raw, dtype=np.uint8).astype(np.uint16)
        delta = ((hi << np.uint16(8)) | lo).reshape(int(h), int(d), int(t))
        hdt = np.bitwise_xor.accumulate(delta, axis=-1)
        out = np.ascontiguousarray(np.transpose(hdt, (0, 2, 1)), dtype=np.uint16)
        return out, int(h), int(t), int(d)

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_delta_bp_decode_bf16"):
        cap_elems = int(dst_elems) if dst_elems is not None else 0
        if cap_elems <= 0 and magic == _DELTA_BP_MAGIC_V32:
            hdr_h, hdr_t, hdr_d = struct.unpack_from("<III", buf[:32].tobytes(), 16)
            cap_elems = int(hdr_h) * int(hdr_t) * int(hdr_d)
        if cap_elems <= 0:
            raise ValueError("dst_elems must be provided to decode native delta_bp payload")
        dst = np.empty(cap_elems, dtype=np.uint16)
        out_h = ctypes.c_uint32(0)
        out_t = ctypes.c_uint32(0)
        out_d = ctypes.c_uint32(0)
        rc = int(
            lib.nexus_delta_bp_decode_bf16(
                buf.ctypes.data,
                ctypes.c_size_t(int(buf.size)),
                dst.ctypes.data,
                ctypes.c_size_t(cap_elems),
                ctypes.byref(out_h),
                ctypes.byref(out_t),
                ctypes.byref(out_d),
            )
        )
        if rc != 0:
            raise ValueError(f"nexus_delta_bp_decode_bf16 failed rc={rc}")
        h, t, d = int(out_h.value), int(out_t.value), int(out_d.value)
        total = h * t * d
        return dst[:total].reshape(h, t, d).copy(), h, t, d

    raise RuntimeError("Unable to decode delta_bp BF16 payload (native library unavailable)")


# ---------------------------------------------------------------------------
# v33.0 NOVA Native Bindings (big.LITTLE Topology, State Codec, GGML Bridge,
# Async L1 Vault, Spec Auto-Gate, Fused ZEXP-COMPACT Page Attention)
# ---------------------------------------------------------------------------
def get_cpu_topology() -> dict[str, int]:
    """Query host CPU heterogeneous core topology and active scheduling policy."""
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_get_cpu_topology"):
        topo = NexusCpuTopologyC()
        rc = int(lib.nexus_get_cpu_topology(ctypes.byref(topo)))
        if rc == 0:
            return {
                "total_cores": int(topo.total_cores),
                "big_cores": int(topo.big_cores),
                "little_cores": int(topo.little_cores),
                "is_heterogeneous": int(topo.is_heterogeneous),
                "max_freq_mhz": int(topo.max_freq_mhz),
                "min_freq_mhz": int(topo.min_freq_mhz),
                "active_policy": int(topo.active_policy),
                "decode_threads": int(topo.decode_threads),
            }
    ncpu = max(1, int(os.cpu_count() or 1))
    return {
        "total_cores": ncpu,
        "big_cores": ncpu,
        "little_cores": 0,
        "is_heterogeneous": 0,
        "max_freq_mhz": 0,
        "min_freq_mhz": 0,
        "active_policy": NEXUS_CORE_POLICY_AUTO,
        "decode_threads": get_num_threads(),
    }


def set_core_policy(policy: int | str) -> int:
    """Set heterogeneous core scheduling policy (0=AUTO, 1=BIG_ONLY, 2=ALL)."""
    if isinstance(policy, str):
        p_map = {
            "auto": NEXUS_CORE_POLICY_AUTO,
            "big_only": NEXUS_CORE_POLICY_BIG_ONLY,
            "all": NEXUS_CORE_POLICY_ALL,
        }
        key = policy.strip().lower()
        if key not in p_map:
            return -1
        pol_i = p_map[key]
    else:
        pol_i = int(policy)
    if pol_i not in (NEXUS_CORE_POLICY_AUTO, NEXUS_CORE_POLICY_BIG_ONLY, NEXUS_CORE_POLICY_ALL):
        return -1
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_set_core_policy"):
        return int(lib.nexus_set_core_policy(pol_i))
    return 0


def get_core_policy() -> int:
    """Return active core policy ID (0=AUTO, 1=BIG_ONLY, 2=ALL)."""
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_get_core_policy"):
        return int(lib.nexus_get_core_policy())
    return NEXUS_CORE_POLICY_AUTO


def zexp_compact_attend_page_bf16_f32(
    payload: bytes | bytearray | memoryview | np.ndarray,
    q_scaled_f32: np.ndarray,
    q_positions_or_null: Optional[np.ndarray | Sequence[int]],
    num_q_heads: int,
    num_kv_heads: int,
    num_q_tokens: int,
    page_tokens: int,
    start_tok: int,
    head_dim: int,
    causal: bool,
    io_m: np.ndarray,
    io_l: np.ndarray,
    io_o: np.ndarray,
) -> int:
    """Fused online-softmax attention over one `NXZC3001` BF16 KV page (`io_m`/`io_l` float64, `io_o` float32)."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_zexp_compact_attend_page_bf16_f32"):
        return -4
    p_buf = _as_readonly_u8(payload)
    q = np.ascontiguousarray(q_scaled_f32, dtype=np.float32)
    q_pos = (
        np.ascontiguousarray(q_positions_or_null, dtype=np.int64).ravel()
        if q_positions_or_null is not None
        else None
    )
    if io_m.dtype != np.float64 or not io_m.flags.c_contiguous or not io_m.flags.writeable:
        raise ValueError("io_m must be a writeable C-contiguous float64 array")
    if io_l.dtype != np.float64 or not io_l.flags.c_contiguous or not io_l.flags.writeable:
        raise ValueError("io_l must be a writeable C-contiguous float64 array")
    if io_o.dtype != np.float32 or not io_o.flags.c_contiguous or not io_o.flags.writeable:
        raise ValueError("io_o must be a writeable C-contiguous float32 array")
    return int(
        lib.nexus_zexp_compact_attend_page_bf16_f32(
            p_buf.ctypes.data if p_buf.size > 0 else 0,
            int(p_buf.size),
            q.ctypes.data,
            q_pos.ctypes.data if q_pos is not None and q_pos.size > 0 else 0,
            int(num_q_heads),
            int(num_kv_heads),
            int(num_q_tokens),
            int(page_tokens),
            int(start_tok),
            int(head_dim),
            1 if causal else 0,
            io_m.ctypes.data,
            io_l.ctypes.data,
            io_o.ctypes.data,
        )
    )


def state_compress_fast(
    src: bytes | bytearray | memoryview | np.ndarray,
    *,
    min_gain_pct: int = 5,
    out: Optional[bytearray | np.ndarray] = None,
) -> bytes | memoryview:
    """Fast ROI-gated state compression returning `"NXST3301"` framed bytes (`flags=0` RAW or `1` TILED_ZEXP).

    When ``out`` (writeable ``bytearray`` or C-contiguous ``uint8`` ``ndarray``)
    is supplied, writes directly into ``out`` and returns a zero-copy
    ``memoryview`` slice of the written payload; otherwise reuses a grow-only
    thread-local scratch buffer and returns ``bytes``.
    """
    buf = _as_readonly_u8(src)
    n = int(buf.size)
    dst: Optional[np.ndarray]
    if out is not None:
        if isinstance(out, bytearray):
            dst = np.frombuffer(out, dtype=np.uint8)
        elif isinstance(out, np.ndarray):
            if out.dtype != np.uint8 or not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError("out must be a bytearray or writeable C-contiguous uint8 ndarray")
            dst = out.ravel()
        else:
            raise TypeError(f"out must be bytearray, uint8 ndarray, or None, got {type(out).__name__}")
        cap = int(dst.size)
        if cap > 0 and n > 0 and np.shares_memory(buf, dst):
            buf = buf.copy()
    else:
        dst = None
        cap = max(512, n + 256)

    lib = _get_core_lib()
    if lib is not None and hasattr(lib, "nexus_state_compress_fast"):
        if dst is None and n >= 65536 and platform.python_implementation() == "CPython":
            try:
                _py_from = ctypes.pythonapi.PyBytes_FromStringAndSize
                _py_from.argtypes = [ctypes.c_char_p, ctypes.c_ssize_t]
                _py_from.restype = ctypes.py_object
                _py_as = ctypes.pythonapi.PyBytes_AsString
                _py_as.argtypes = [ctypes.py_object]
                _py_as.restype = ctypes.c_void_p
                _py_resize = ctypes.pythonapi._PyBytes_Resize
                _py_resize.argtypes = [ctypes.POINTER(ctypes.py_object), ctypes.c_ssize_t]
                _py_resize.restype = ctypes.c_int
                py_buf = _py_from(None, cap)
                raw_ptr = _py_as(py_buf)
                if raw_ptr:
                    out_bytes = ctypes.c_uint64(0)
                    rc = int(
                        lib.nexus_state_compress_fast(
                            buf.ctypes.data if n > 0 else 0,
                            n,
                            raw_ptr,
                            cap,
                            max(0, min(100, int(min_gain_pct))),
                            ctypes.byref(out_bytes),
                        )
                    )
                    if rc >= 0:
                        written = int(out_bytes.value) if int(out_bytes.value) > 0 else rc
                        if written == cap:
                            return py_buf
                        holder = ctypes.py_object(py_buf)
                        del py_buf
                        if _py_resize(ctypes.byref(holder), written) == 0:
                            return holder.value
                        return holder.value[:written]
                    del py_buf
            except Exception:
                pass
        if dst is None:
            dst = _get_nxar_enc_buf(cap)
        out_bytes = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_state_compress_fast(
                buf.ctypes.data if n > 0 else 0,
                n,
                dst.ctypes.data if cap > 0 else 0,
                cap,
                max(0, min(100, int(min_gain_pct))),
                ctypes.byref(out_bytes),
            )
        )
        if rc >= 0:
            written = int(out_bytes.value) if int(out_bytes.value) > 0 else rc
            if out is None:
                return bytes(memoryview(dst)[:written])
            if isinstance(out, bytearray):
                del dst
                return memoryview(out)[:written]
            return memoryview(dst)[:written]
        raise ValueError(f"nexus_state_compress_fast failed rc={rc}")
    raw = buf.tobytes()
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    hdr = _NXST_HDR_V33.pack(_NXST_MAGIC_V33, 0, b"\x00\x00\x00", n, crc)
    if out is not None:
        assert dst is not None
        written = len(hdr) + len(raw)
        if cap < written:
            raise ValueError(f"out buffer too small: {cap} < {written}")
        if isinstance(out, bytearray):
            del dst
            out[: len(hdr)] = hdr
            out[len(hdr) : written] = raw
            return memoryview(out)[:written]
        dst[: len(hdr)] = np.frombuffer(hdr, dtype=np.uint8)
        dst[len(hdr) : written] = np.frombuffer(raw, dtype=np.uint8)
        return memoryview(dst)[:written]
    return hdr + raw


def state_decompress_fast(
    src: bytes | bytearray | memoryview | np.ndarray,
    *,
    out_cap: Optional[int] = None,
    verify_crc: bool = True,
) -> bytes:
    """Decompress `"NXST3301"` state blob produced by `state_compress_fast`."""
    buf = _as_readonly_u8(src)
    n = int(buf.size)
    if n < _NXST_HDR_V33.size:
        raise ValueError(f"Truncated NXST3301 buffer ({n} bytes)")
    magic, flags, _rsv, orig_bytes, body_crc = _NXST_HDR_V33.unpack_from(buf.tobytes(), 0)
    if magic != _NXST_MAGIC_V33:
        raise ValueError(f"Invalid NXST3301 magic: {magic!r}")
    cap = int(orig_bytes) if out_cap is None else int(out_cap)
    if cap < int(orig_bytes):
        raise ValueError(f"NXST3301 orig_bytes={orig_bytes} exceeds out_cap={cap}")

    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_state_decompress_fast"):
        dst = np.empty(cap, dtype=np.uint8)
        out_bytes = ctypes.c_uint64(0)
        rc = int(
            lib.nexus_state_decompress_fast(
                buf.ctypes.data,
                n,
                dst.ctypes.data if cap > 0 else 0,
                cap,
                ctypes.byref(out_bytes),
                1 if verify_crc else 0,
            )
        )
        if rc != 0:
            raise ValueError(f"nexus_state_decompress_fast failed rc={rc}")
        return bytes(memoryview(dst)[: int(out_bytes.value)])

    if flags != 0:
        raise RuntimeError("Native nexus_core library required to decode compressed NXST3301 flags=1 payload")
    body = buf.tobytes()[_NXST_HDR_V33.size :]
    if len(body) != int(orig_bytes):
        raise ValueError(f"NXST3301 raw body length mismatch: {len(body)} != {orig_bytes}")
    if verify_crc and (zlib.crc32(body) & 0xFFFFFFFF) != int(body_crc):
        raise ValueError("NXST3301 body CRC32 mismatch")
    return body


def nexter_trim_scratch() -> None:
    """Release thread-local compression scratch buffers in Python and native `nexus_core`."""
    if hasattr(_tl_nxar_enc_buf, "buf"):
        _tl_nxar_enc_buf.buf = None
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_nexter_trim_scratch"):
        lib.nexus_nexter_trim_scratch()


def ggml_supports_type(ggml_w_type: int) -> bool:
    """Return True if the native GGML bridge supports `ggml_w_type`."""
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_ggml_supports_type"):
        return bool(lib.nexus_ggml_supports_type(int(ggml_w_type)))
    return False


def ggml_try_mul_mat_f32(
    ggml_w_type: int,
    w_data: bytes | bytearray | memoryview | np.ndarray,
    N: int,
    K: int,
    x_f32: np.ndarray,
    M: Optional[int] = None,
    y_f32: Optional[np.ndarray] = None,
) -> int | tuple[int, np.ndarray]:
    """Dispatch `y[M, N] = x[M, K] @ w[N, K].T` through native GGML bridge.

    Returns `rc` (`1`=executed, `0`=unsupported fallback, `<0`=error) when `y_f32`
    is provided, else `(rc, y_out)`.
    """
    n_i = int(N)
    k_i = int(K)
    x = (
        x_f32
        if (isinstance(x_f32, np.ndarray) and x_f32.dtype == np.float32 and x_f32.flags.c_contiguous)
        else np.ascontiguousarray(x_f32, dtype=np.float32)
    )
    m_i = int(x.size // max(1, k_i)) if M is None else int(M)
    in_place = y_f32 is not None
    y = y_f32 if in_place else np.empty((m_i, n_i), dtype=np.float32)
    assert y is not None
    if in_place and (y.dtype != np.float32 or not y.flags.c_contiguous or not y.flags.writeable):
        raise ValueError("y_f32 must be a writeable C-contiguous float32 array")
    lib = _get_core_lib()
    fn = _FN_GGML_MUL_MAT
    if lib is None or fn is None:
        return 0 if in_place else (0, y)
    w_buf = _as_readonly_u8(w_data)
    rc = int(
        fn(
            int(ggml_w_type),
            w_buf.ctypes.data if w_buf.size > 0 else 0,
            n_i,
            k_i,
            x.ctypes.data if x.size > 0 else 0,
            m_i,
            y.ctypes.data if y.size > 0 else 0,
        )
    )
    return rc if in_place else (rc, y)


def ggml_try_rms_norm_f32(
    x_f32: np.ndarray,
    weight_or_none: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    out_f32: Optional[np.ndarray] = None,
) -> int | tuple[int, np.ndarray]:
    """Dispatch RMSNorm through native GGML bridge (`1`=executed, `0`=fallback, `<0`=error)."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    dim = int(x.shape[-1])
    M = int(x.size // max(1, dim))
    in_place = out_f32 is not None
    out = out_f32 if in_place else np.empty_like(x)
    assert out is not None
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_ggml_try_rms_norm_f32"):
        return 0 if in_place else (0, out)
    w = np.ascontiguousarray(weight_or_none, dtype=np.float32).ravel() if weight_or_none is not None else None
    rc = int(
        lib.nexus_ggml_try_rms_norm_f32(
            x.ctypes.data if x.size > 0 else 0,
            w.ctypes.data if w is not None and w.size > 0 else 0,
            M,
            dim,
            ctypes.c_float(float(eps)),
            out.ctypes.data if out.size > 0 else 0,
        )
    )
    return rc if in_place else (rc, out)


def ggml_try_swiglu_f32(
    gate_f32: np.ndarray,
    up_f32: np.ndarray,
    out_f32: Optional[np.ndarray] = None,
) -> int | tuple[int, np.ndarray]:
    """Dispatch SwiGLU activation through native GGML bridge (`1`=executed, `0`=fallback, `<0`=error)."""
    g = np.ascontiguousarray(gate_f32, dtype=np.float32)
    u = np.ascontiguousarray(up_f32, dtype=np.float32)
    if g.shape != u.shape:
        raise ValueError(f"gate shape {g.shape} != up shape {u.shape}")
    in_place = out_f32 is not None
    out = out_f32 if in_place else np.empty_like(g)
    assert out is not None
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_ggml_try_swiglu_f32"):
        return 0 if in_place else (0, out)
    rc = int(
        lib.nexus_ggml_try_swiglu_f32(
            g.ctypes.data if g.size > 0 else 0,
            u.ctypes.data if u.size > 0 else 0,
            int(g.size),
            out.ctypes.data if out.size > 0 else 0,
        )
    )
    return rc if in_place else (rc, out)


def ggml_try_sparse_ffn_q4_0_f32(
    w_gate_q4: bytes | bytearray | memoryview | np.ndarray,
    w_up_q4: bytes | bytearray | memoryview | np.ndarray,
    w_down_cols_q4: bytes | bytearray | memoryview | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    *,
    up_row_norms: Optional[np.ndarray] = None,
    tau_gate: float = -1.0,
    tau_out: float = 0.0,
    y_f32: Optional[np.ndarray] = None,
) -> tuple[int, np.ndarray, int]:
    """Dispatch gate-first sparse Q4_0 SwiGLU FFN through native GGML bridge.

    Returns `(rc, y_out, active_neurons)` where `rc=1` executed, `rc=0` fallback, `<0` error.
    """
    h_i = int(hidden)
    f_i = int(inter)
    x = (
        x_f32
        if (isinstance(x_f32, np.ndarray) and x_f32.dtype == np.float32 and x_f32.flags.c_contiguous)
        else np.ascontiguousarray(x_f32, dtype=np.float32)
    )
    orig_shape = x.shape
    x2 = x.reshape(-1, h_i)
    m_i = int(x2.shape[0])
    y = y_f32 if y_f32 is not None else np.empty((m_i, h_i), dtype=np.float32)
    lib = _get_core_lib()
    if lib is None or not hasattr(lib, "nexus_ggml_try_sparse_ffn_q4_0_f32"):
        return 0, y.reshape(*orig_shape[:-1], h_i), 0
    g_buf = _as_readonly_u8(w_gate_q4)
    u_buf = _as_readonly_u8(w_up_q4)
    d_buf = _as_readonly_u8(w_down_cols_q4)
    norms = (
        np.ascontiguousarray(up_row_norms, dtype=np.float32).ravel()
        if up_row_norms is not None
        else None
    )
    active_c = ctypes.c_uint64(0)
    rc = int(
        lib.nexus_ggml_try_sparse_ffn_q4_0_f32(
            g_buf.ctypes.data if g_buf.size > 0 else 0,
            u_buf.ctypes.data if u_buf.size > 0 else 0,
            d_buf.ctypes.data if d_buf.size > 0 else 0,
            norms.ctypes.data if (norms is not None and norms.size > 0) else 0,
            h_i,
            f_i,
            x2.ctypes.data if x2.size > 0 else 0,
            m_i,
            ctypes.c_float(float(tau_gate)),
            ctypes.c_float(float(tau_out)),
            y.ctypes.data if y.size > 0 else 0,
            ctypes.byref(active_c),
        )
    )
    out_y = y if y_f32 is not None else y.reshape(*orig_shape[:-1], h_i)
    return rc, out_y, int(active_c.value)


def async_vault_open(
    dir_path: str | os.PathLike[str],
    l1_budget_bytes: int = 64 * 1024 * 1024,
    min_compress_gain_pct: int = 5,
) -> Optional[int]:
    """Open a native async L1-cached disk vault handle, or return `None` if unavailable."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_async_vault_open"):
        return None
    dir_b = os.fspath(dir_path)
    if isinstance(dir_b, str):
        dir_b = dir_b.encode("utf-8")
    handle = lib.nexus_async_vault_open(
        dir_b,
        max(0, int(l1_budget_bytes)),
        max(0, min(100, int(min_compress_gain_pct))),
    )
    return int(handle) if handle else None


def async_vault_close(handle: Optional[int]) -> None:
    """Close a native `NexusAsyncVaultHandle`."""
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_async_vault_close"):
        lib.nexus_async_vault_close(int(handle))


def async_vault_put_async(
    handle: int,
    key_id: int,
    data: bytes | bytearray | memoryview | np.ndarray,
) -> int:
    """Queue an asynchronous write into the native L1 vault."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_async_vault_put_async"):
        raise RuntimeError("nexus_async_vault_put_async is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusAsyncVaultHandle")
    buf = _as_readonly_u8(data)
    return int(
        lib.nexus_async_vault_put_async(
            int(handle),
            int(key_id) & 0xFFFFFFFFFFFFFFFF,
            buf.ctypes.data if buf.size > 0 else 0,
            int(buf.size),
        )
    )


def async_vault_get(
    handle: int,
    key_id: int,
    dst_cap_or_buf: int | np.ndarray,
) -> tuple[int, Optional[bytes], int]:
    """Read `key_id` from native L1 vault returning `(nbytes_or_rc, bytes_or_none, from_l1)`."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_async_vault_get"):
        raise RuntimeError("nexus_async_vault_get is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusAsyncVaultHandle")
    is_cap = isinstance(dst_cap_or_buf, (int, np.integer))
    if is_cap:
        cap = max(0, int(dst_cap_or_buf))
        dst = np.empty(cap, dtype=np.uint8)
    else:
        dst = np.ascontiguousarray(dst_cap_or_buf).view(np.uint8).ravel()
        cap = int(dst.size)
    from_l1 = ctypes.c_int32(0)
    nbytes = int(
        lib.nexus_async_vault_get(
            int(handle),
            int(key_id) & 0xFFFFFFFFFFFFFFFF,
            dst.ctypes.data if cap > 0 else 0,
            cap,
            ctypes.byref(from_l1),
        )
    )
    if nbytes < 0:
        return nbytes, None, int(from_l1.value)
    return nbytes, (bytes(memoryview(dst)[:nbytes]) if is_cap else None), int(from_l1.value)


def async_vault_flush(handle: int, do_fsync: bool = True) -> int:
    """Drain pending async vault writes and optionally fsync."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_async_vault_flush"):
        raise RuntimeError("nexus_async_vault_flush is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusAsyncVaultHandle")
    return int(lib.nexus_async_vault_flush(int(handle), 1 if do_fsync else 0))


def async_vault_stats(handle: int) -> dict[str, int]:
    """Read all 9 counters from a native `NexusAsyncVaultHandle`."""
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_async_vault_stats"):
        raise RuntimeError("nexus_async_vault_stats is unavailable")
    if not handle:
        raise ValueError("Invalid NULL NexusAsyncVaultHandle")
    st = NexusAsyncVaultStatsC()
    lib.nexus_async_vault_stats(int(handle), ctypes.byref(st))
    return {
        "l1_hits": int(st.l1_hits),
        "disk_hits": int(st.disk_hits),
        "misses": int(st.misses),
        "async_writes_queued": int(st.async_writes_queued),
        "async_writes_completed": int(st.async_writes_completed),
        "l1_bytes_used": int(st.l1_bytes_used),
        "l1_budget_bytes": int(st.l1_budget_bytes),
        "raw_bypass_count": int(st.raw_bypass_count),
        "compressed_count": int(st.compressed_count),
    }


def spec_recommend_draft_len(
    *,
    has_recurrent_state: bool = False,
    ssm_state_bytes: int = 0,
    max_draft_len: int = 8,
    min_net_speedup: float = 1.04,
    ema_m1_ms: float = 0.0,
    ema_verify_ms: float = 0.0,
    ema_emitted_tokens: float = 1.0,
) -> int:
    """Recommend optimal draft horizon via native speculative auto-gate (`0` = bypass spec)."""
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_spec_recommend_draft_len"):
        cfg = NexusSpecGateConfigC(
            has_recurrent_state=1 if has_recurrent_state else 0,
            ssm_state_bytes=max(0, int(ssm_state_bytes)),
            max_draft_len=max(0, int(max_draft_len)),
            min_net_speedup=float(min_net_speedup),
        )
        return int(
            lib.nexus_spec_recommend_draft_len(
                ctypes.byref(cfg),
                ctypes.c_float(float(ema_m1_ms)),
                ctypes.c_float(float(ema_verify_ms)),
                ctypes.c_float(float(ema_emitted_tokens)),
            )
        )
    if has_recurrent_state or int(ssm_state_bytes) >= (16 * 1024 * 1024) or int(max_draft_len) <= 0:
        return 0
    m1 = float(ema_m1_ms)
    ver = float(ema_verify_ms)
    emit = max(1.0, float(ema_emitted_tokens))
    if m1 > 0.0 and ver > 0.0:
        net_speedup = (m1 * emit) / ver
        if net_speedup < max(1.0, float(min_net_speedup)):
            return 0
    return int(max_draft_len)


# ---------------------------------------------------------------------------
# v37.0 SOLARIS Python Wrappers
# ---------------------------------------------------------------------------
def pool_num_threads_v1() -> int:
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_pool_num_threads_v1"):
        return int(lib.nexus_pool_num_threads_v1())
    return get_num_threads()


def isa_has_avx_vnni() -> bool:
    lib = load_core_lib()
    return bool(lib is not None and hasattr(lib, "nexus_isa_has_avx_vnni") and lib.nexus_isa_has_avx_vnni())


def isa_has_avx512_vnni() -> bool:
    lib = load_core_lib()
    return bool(lib is not None and hasattr(lib, "nexus_isa_has_avx512_vnni") and lib.nexus_isa_has_avx512_vnni())


def isa_has_i8mm() -> bool:
    lib = load_core_lib()
    return bool(lib is not None and hasattr(lib, "nexus_isa_has_i8mm") and lib.nexus_isa_has_i8mm())


def q4_head_index_build(
    w_q4_0: bytes | bytearray | memoryview | np.ndarray,
    vocab_size: int,
    cols: int,
    low_rank_r: int = 0,
) -> Optional[int]:
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_q4_head_index_build"):
        return None
    buf = _as_readonly_u8(w_q4_0)
    h = lib.nexus_q4_head_index_build(buf.ctypes.data, int(vocab_size), int(cols), int(low_rank_r))
    return int(h) if h else None


def q4_head_index_free(handle: Optional[int]) -> None:
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_q4_head_index_free"):
        lib.nexus_q4_head_index_free(int(handle))


def head_q4_0_certified_topk(
    w_q4_0: bytes | bytearray | memoryview | np.ndarray,
    vocab_size: int,
    cols: int,
    x_f32: np.ndarray,
    topk: int,
    index_handle: Optional[int] = None,
    *,
    via_ggml_bridge: bool = False,
) -> tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[dict[str, float | int]]]:
    lib = load_core_lib()
    fn_name = "nexus_ggml_try_head_topk_q4_0" if via_ggml_bridge else "nexus_head_q4_0_certified_topk"
    if lib is None or not hasattr(lib, fn_name):
        return (0, None, None, None)
    fn = getattr(lib, fn_name)
    w_buf = _as_readonly_u8(w_q4_0)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    M = 1 if x.ndim == 1 else int(x.shape[0])
    k = int(topk)
    out_ids = np.empty((M, k), dtype=np.int32)
    out_scores = np.empty((M, k), dtype=np.float32)
    stats = NexusHeadStatsC()
    rc = int(
        fn(
            w_buf.ctypes.data,
            int(vocab_size),
            int(cols),
            int(index_handle) if index_handle else 0,
            x.ctypes.data,
            M,
            k,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
            ctypes.byref(stats),
        )
    )
    ok_rc = 1 if via_ggml_bridge else 0
    if rc != ok_rc:
        return (rc, None, None, None)
    info = {
        "survivors": int(stats.survivors),
        "vocab_size": int(stats.vocab_size),
        "pruned_pct": float(stats.pruned_pct),
    }
    return (rc, out_ids, out_scores, info)


def ggml_try_head_topk_q4_0(
    w_q4_0: bytes | bytearray | memoryview | np.ndarray,
    vocab_size: int,
    cols: int,
    x_f32: np.ndarray,
    topk: int,
    index_handle: Optional[int] = None,
) -> tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[dict[str, float | int]]]:
    return head_q4_0_certified_topk(
        w_q4_0, vocab_size, cols, x_f32, topk, index_handle=index_handle, via_ggml_bridge=True
    )


def sam_create(max_tokens: int = 131072) -> Optional[int]:
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_sam_create"):
        return None
    h = lib.nexus_sam_create(int(max_tokens))
    return int(h) if h else None


def sam_free(handle: Optional[int]) -> None:
    if not handle:
        return
    lib = load_core_lib()
    if lib is not None and hasattr(lib, "nexus_sam_free"):
        lib.nexus_sam_free(int(handle))


def sam_reset(handle: int, reset_rollovers: bool = False) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_sam_reset"):
        lib.nexus_sam_reset(int(handle), 1 if reset_rollovers else 0)


def _get_sam_scratch():
    sc = getattr(_SAM_TLS, "scratch", None)
    if sc is None:
        sc = ((ctypes.c_int64 * 64)(), NexusSamProposalC())
        _SAM_TLS.scratch = sc
    return sc


def sam_extend_one(handle: int, tok: int, max_ep_steps: int = 16) -> int:
    fn = _FN_SAM_EXTEND_ONE
    if not handle or fn is None:
        return -1
    return int(fn(int(handle), int(tok), int(max_ep_steps)))


def sam_extend_batch(handle: int, toks: Sequence[int] | np.ndarray) -> int:
    fn = _FN_SAM_EXTEND_BATCH
    if not handle or fn is None:
        return -1
    if isinstance(toks, np.ndarray) and toks.dtype == np.int64 and toks.flags.c_contiguous:
        arr = toks.ravel()
    else:
        arr = np.ascontiguousarray(toks, dtype=np.int64).ravel()
    if arr.size == 0:
        return 0
    return int(fn(int(handle), arr.ctypes.data, int(arr.size)))


def sam_propose_with_period(
    handle: int,
    suffix: Optional[Sequence[int] | np.ndarray],
    max_len: int = 8,
    min_match: int = 1,
    is_live_tail: bool = False,
) -> tuple[list[int], int, int, int]:
    fn = _FN_SAM_PROPOSE
    if not handle or fn is None:
        return ([], 0, 0, 0)
    ml = max(0, int(max_len))
    if ml == 0:
        return ([], 0, 0, sam_rollovers(handle))
    if ml <= 64:
        out_c, meta = _get_sam_scratch()
        out_ptr = ctypes.addressof(out_c)
        out_np = None
    else:
        out_np = np.empty(ml, dtype=np.int64)
        out_c = None
        out_ptr = out_np.ctypes.data
        meta = NexusSamProposalC()
    if suffix is None:
        s_ptr = 0
        s_len = 0
        s_arr = None
    elif isinstance(suffix, np.ndarray) and suffix.dtype == np.int64 and suffix.flags.c_contiguous:
        s_arr = suffix.ravel()
        s_ptr = s_arr.ctypes.data if s_arr.size > 0 else 0
        s_len = int(s_arr.size)
    else:
        s_arr = np.ascontiguousarray(suffix, dtype=np.int64).ravel()
        s_ptr = s_arr.ctypes.data if s_arr.size > 0 else 0
        s_len = int(s_arr.size)
    rc = int(
        fn(
            int(handle),
            s_ptr,
            s_len,
            ml,
            1 if min_match <= 1 else int(min_match),
            1 if is_live_tail else 0,
            out_ptr,
            ctypes.byref(meta),
        )
    )
    if s_arr is not None:
        del s_arr
    if rc < 0:
        return ([], 0, 0, int(meta.rollovers))
    n = min(ml, int(meta.out_len))
    toks_out = [out_c[i] for i in range(n)] if out_c is not None else out_np[:n].tolist()
    return (toks_out, int(meta.matched_len), int(meta.period), int(meta.rollovers))


# v38.0 HELIOS native wrappers
def pool_set_idle_spin_us_v1(spin_us: int) -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_set_idle_spin_us_v1", None) if lib is not None else None
    if fn is not None:
        fn(max(0, int(spin_us)))


def pool_park_v1() -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_park_v1", None) if lib is not None else None
    if fn is not None:
        fn()


def q4_head_index_build_v2(
    w_q4_0: np.ndarray,
    vocab_size: int,
    cols: int,
    low_rank_r: int = 32,
    mode_flags: int = NEXUS_Q4_HEAD_MODE_ORTHO,
) -> Optional[int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_q4_head_index_build_v2", None) if lib is not None else None
    if fn is None:
        return None
    w = _as_readonly_u8(w_q4_0)
    h = fn(w.ctypes.data, int(vocab_size), int(cols), int(low_rank_r), int(mode_flags))
    return int(h) if h else None


def head_q4_0_4x4_certified_topk(
    w_q4_0_4x4: np.ndarray,
    vocab_size: int,
    cols: int,
    x_f32: np.ndarray,
    topk: int = 16,
) -> Optional[tuple[np.ndarray, np.ndarray, dict]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_head_q4_0_4x4_certified_topk", None) if lib is not None else None
    if fn is None:
        return None
    w = _as_readonly_u8(w_q4_0_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, int(cols))
    M = int(x2.shape[0])
    k = min(int(topk), int(vocab_size))
    out_ids = np.empty((M, k), dtype=np.int32)
    out_scores = np.empty((M, k), dtype=np.float32)
    stats = NexusHeadStatsC()
    rc = int(
        fn(
            w.ctypes.data,
            int(vocab_size),
            int(cols),
            x2.ctypes.data,
            M,
            k,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
            ctypes.byref(stats),
        )
    )
    if rc != 0:
        return None
    return (
        out_ids,
        out_scores,
        {
            "vocab_size": int(stats.vocab_size),
            "survivors": int(stats.survivors),
            "topk": int(stats.topk),
            "pruned_pct": float(stats.pruned_pct),
            "stage1_ms": float(stats.stage1_ms),
            "stage2_ms": float(stats.stage2_ms),
        },
    )


def spec_verify_tree_greedy_f32(
    parents: Sequence[int] | np.ndarray,
    token_ids: Sequence[int] | np.ndarray,
    logits_f32: np.ndarray,
) -> Optional[tuple[list[int], list[int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_verify_tree_greedy_f32", None) if lib is not None else None
    if fn is None:
        return None
    p_arr = np.ascontiguousarray(parents, dtype=np.int32).ravel()
    t_arr = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
    lg = np.ascontiguousarray(logits_f32, dtype=np.float32)
    if lg.ndim != 2:
        raise ValueError(f"Expected 2D logits [num_nodes, vocab], got {lg.shape}")
    num_nodes, vocab = int(lg.shape[0]), int(lg.shape[1])
    if p_arr.size < num_nodes or t_arr.size < num_nodes or num_nodes <= 0:
        return None
    out_em = np.empty(num_nodes + 1, dtype=np.int32)
    out_acc = np.empty(num_nodes, dtype=np.int32)
    em_len = ctypes.c_uint32(0)
    acc_len = ctypes.c_uint32(0)
    rc = int(
        fn(
            p_arr.ctypes.data,
            t_arr.ctypes.data,
            num_nodes,
            lg.ctypes.data,
            vocab,
            out_em.ctypes.data,
            ctypes.byref(em_len),
            out_acc.ctypes.data,
            ctypes.byref(acc_len),
        )
    )
    if rc != 0:
        return None
    return (out_em[: int(em_len.value)].tolist(), out_acc[: int(acc_len.value)].tolist())


# v39.0 ECLIPSE native wrappers
def pool_get_idle_spin_us_v1() -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_get_idle_spin_us_v1", None) if lib is not None else None
    return int(fn()) if fn is not None else 0


def pool_decode_threads_v2() -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_decode_threads_v2", None) if lib is not None else None
    return int(fn()) if fn is not None else 1


def q4_0_4x4_gate_up_swiglu_f32(
    w_gate_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_up_4x4: bytes | bytearray | memoryview | np.ndarray,
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    *,
    fast_silu: bool = True,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_q4_0_4x4_gate_up_swiglu_f32", None) if lib is not None else None
    if fn is None:
        return None
    wg = _as_readonly_u8(w_gate_4x4)
    wu = _as_readonly_u8(w_up_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    out = np.empty((M, int(inter)), dtype=np.float32)
    rc = int(
        fn(
            wg.ctypes.data, wu.ctypes.data, int(inter), int(hidden),
            x2.ctypes.data, M, NEXUS_FFN_ACT_FAST_SILU if fast_silu else NEXUS_FFN_ACT_EXACT_SILU,
            out.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return out.reshape(*orig_shape[:-1], int(inter)) if x.ndim > 1 else out.reshape(int(inter))


def q4_0_4x4_qkv_f32(
    w_q_4x4: bytes | bytearray | memoryview | np.ndarray,
    n_q: int,
    w_k_4x4: bytes | bytearray | memoryview | np.ndarray,
    n_k: int,
    w_v_4x4: bytes | bytearray | memoryview | np.ndarray,
    n_v: int,
    hidden: int,
    x_f32: np.ndarray,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_q4_0_4x4_qkv_f32", None) if lib is not None else None
    if fn is None:
        return None
    wq = _as_readonly_u8(w_q_4x4)
    wk = _as_readonly_u8(w_k_4x4)
    wv = _as_readonly_u8(w_v_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    oq = np.empty((M, int(n_q)), dtype=np.float32)
    ok = np.empty((M, int(n_k)), dtype=np.float32)
    ov = np.empty((M, int(n_v)), dtype=np.float32)
    rc = int(
        fn(
            wq.ctypes.data, int(n_q), wk.ctypes.data, int(n_k), wv.ctypes.data, int(n_v),
            int(hidden), x2.ctypes.data, M, oq.ctypes.data, ok.ctypes.data, ov.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return (oq, ok, ov)


def quant_repack_q4_0_to_4x4_inplace(buf: np.ndarray | bytearray, rows: int, cols: int) -> bool:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_quant_repack_q4_0_to_4x4_inplace", None) if lib is not None else None
    if fn is None:
        return False
    arr = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, bytearray) else buf
    if not arr.flags.writeable or not arr.flags.c_contiguous:
        raise ValueError("inplace repack requires writable contiguous buffer")
    return int(fn(arr.ctypes.data, int(rows), int(cols))) == 0


def quant_unpack_4x4_to_q4_0_inplace(buf: np.ndarray | bytearray, rows: int, cols: int) -> bool:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_quant_unpack_4x4_to_q4_0_inplace", None) if lib is not None else None
    if fn is None:
        return False
    arr = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, bytearray) else buf
    if not arr.flags.writeable or not arr.flags.c_contiguous:
        raise ValueError("inplace unpack requires writable contiguous buffer")
    return int(fn(arr.ctypes.data, int(rows), int(cols))) == 0


def sparse_ffn_q4_0_4x4_v2(
    w_gate_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_up_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_down_cols_q4_0: bytes | bytearray | memoryview | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    *,
    up_row_norms: Optional[np.ndarray] = None,
    tau_gate: float = 0.08,
    tau_out: float = 0.08,
) -> Optional[tuple[np.ndarray, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_sparse_ffn_q4_0_4x4_v2", None) if lib is not None else None
    if fn is None:
        return None
    wg = _as_readonly_u8(w_gate_4x4)
    wu = _as_readonly_u8(w_up_4x4)
    wd = _as_readonly_u8(w_down_cols_q4_0)
    urn = np.ascontiguousarray(up_row_norms, dtype=np.float32) if up_row_norms is not None else None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    y = np.empty((M, int(hidden)), dtype=np.float32)
    act = ctypes.c_uint64(0)
    rc = int(
        fn(
            wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            urn.ctypes.data if urn is not None else None,
            int(hidden), int(inter), x2.ctypes.data, M,
            ctypes.c_float(tau_gate), ctypes.c_float(tau_out),
            y.ctypes.data, ctypes.byref(act),
        )
    )
    if rc != 0:
        return None
    return (y.reshape(x.shape), int(act.value))


def q4_head_index_build_4x4_v2(
    w_q4_0_4x4: bytes | bytearray | memoryview | np.ndarray,
    vocab_size: int,
    cols: int,
    low_rank_r: int = 32,
    mode_flags: int = NEXUS_Q4_HEAD_MODE_ORTHO | NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS,
) -> Optional[int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_q4_head_index_build_4x4_v2", None) if lib is not None else None
    if fn is None:
        return None
    w = _as_readonly_u8(w_q4_0_4x4)
    h = fn(w.ctypes.data, int(vocab_size), int(cols), int(low_rank_r), int(mode_flags))
    return int(h) if h else None


def head_q4_0_4x4_certified_topk_v2(
    w_q4_0_4x4: bytes | bytearray | memoryview | np.ndarray,
    vocab_size: int,
    cols: int,
    x_f32: np.ndarray,
    topk: int = 16,
    index_handle: Optional[int] = None,
) -> Optional[tuple[np.ndarray, np.ndarray, dict]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_head_q4_0_4x4_certified_topk_v2", None) if lib is not None else None
    if fn is None:
        return None
    w = _as_readonly_u8(w_q4_0_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, int(cols))
    M = int(x2.shape[0])
    k = min(int(topk), int(vocab_size))
    out_ids = np.empty((M, k), dtype=np.int32)
    out_scores = np.empty((M, k), dtype=np.float32)
    stats = NexusHeadStatsC()
    rc = int(
        fn(
            w.ctypes.data, int(vocab_size), int(cols),
            int(index_handle) if index_handle else 0,
            x2.ctypes.data, M, k, out_ids.ctypes.data, out_scores.ctypes.data, ctypes.byref(stats),
        )
    )
    if rc != 0:
        return None
    return (
        out_ids,
        out_scores,
        {
            "vocab_size": int(stats.vocab_size),
            "survivors": int(stats.survivors),
            "topk": int(stats.topk),
            "pruned_pct": float(stats.pruned_pct),
            "stage1_ms": float(stats.stage1_ms),
            "stage2_ms": float(stats.stage2_ms),
        },
    )


def rans_lohi_encode_bf16_ex(
    src_bf16_u16: np.ndarray,
    *,
    flags: int = NEXUS_NXAR_ENC_FORCE_V8,
    out: Optional[bytearray | memoryview | np.ndarray] = None,
) -> Optional[bytes | int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_rans_lohi_encode_bf16_ex", None) if lib is not None else None
    if fn is None:
        return None
    arr = np.ascontiguousarray(src_bf16_u16, dtype=np.uint16).ravel()
    cap = int(arr.size * 2 + 4096)
    if out is not None:
        mv = out if isinstance(out, np.ndarray) else np.frombuffer(out, dtype=np.uint8)
        if mv.nbytes < cap:
            raise ValueError(f"out buffer too small: {mv.nbytes} < {cap}")
        n = int(fn(arr.ctypes.data, arr.size, mv.ctypes.data, mv.nbytes, int(flags)))
        return n if n >= 0 else None
    dst = np.empty(cap, dtype=np.uint8)
    n = int(fn(arr.ctypes.data, arr.size, dst.ctypes.data, cap, int(flags)))
    if n < 0:
        return None
    return dst[:n].tobytes()


def delta_bp_encode_bf16_ex(
    k_bf16_u16: np.ndarray,
    v_bf16_u16: Optional[np.ndarray],
    n_heads_k: int,
    seq_len: int,
    head_dim: int,
    pred_mask: int = NEXUS_DB_PRED_MASK_P3 | NEXUS_DB_PRED_MASK_P4,
    *,
    out: Optional[bytearray | memoryview | np.ndarray] = None,
) -> Optional[bytes | int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_delta_bp_encode_bf16_ex", None) if lib is not None else None
    if fn is None:
        return None
    ka = np.ascontiguousarray(k_bf16_u16, dtype=np.uint16)
    va = np.ascontiguousarray(v_bf16_u16, dtype=np.uint16) if v_bf16_u16 is not None else None
    raw_len = (ka.nbytes + (va.nbytes if va is not None else 0))
    cap = max(512, raw_len + 512)
    out_b = ctypes.c_size_t(0)
    if out is not None:
        mv = out if isinstance(out, np.ndarray) else np.frombuffer(out, dtype=np.uint8)
        if mv.nbytes < cap:
            raise ValueError(f"out buffer too small: {mv.nbytes} < {cap}")
        rc = int(
            fn(
                ka.ctypes.data, va.ctypes.data if va is not None else None,
                int(n_heads_k), int(seq_len), int(head_dim), int(pred_mask),
                mv.ctypes.data, mv.nbytes, ctypes.byref(out_b),
            )
        )
        return int(out_b.value) if rc == 0 else None
    dst = np.empty(cap, dtype=np.uint8)
    rc = int(
        fn(
            ka.ctypes.data, va.ctypes.data if va is not None else None,
            int(n_heads_k), int(seq_len), int(head_dim), int(pred_mask),
            dst.ctypes.data, cap, ctypes.byref(out_b),
        )
    )
    if rc != 0:
        return None
    return dst[: int(out_b.value)].tobytes()


def delta_bp_decode_bf16_ex(
    payload: bytes | bytearray | memoryview | np.ndarray,
    n_heads_k: int,
    seq_len: int,
    head_dim: int,
    *,
    split_kv: bool = True,
    verify_crc: bool = True,
    out_k: Optional[np.ndarray] = None,
    out_v: Optional[np.ndarray] = None,
) -> Optional[tuple[np.ndarray, Optional[np.ndarray]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_delta_bp_decode_bf16_ex", None) if lib is not None else None
    if fn is None:
        return None
    src = _as_readonly_u8(payload)
    per = int(n_heads_k) * int(seq_len) * int(head_dim)
    shape = (int(n_heads_k), int(seq_len), int(head_dim))
    if out_k is None:
        dk = np.empty(shape, dtype=np.uint16)
    else:
        if out_k.dtype != np.uint16 or not out_k.flags.c_contiguous or out_k.size < per:
            raise ValueError("out_k must be C-contiguous uint16 with size >= n_heads_k*seq_len*head_dim")
        dk = out_k
    if not split_kv:
        dv = None
    elif out_v is None:
        dv = np.empty(shape, dtype=np.uint16)
    else:
        if out_v.dtype != np.uint16 or not out_v.flags.c_contiguous or out_v.size < per:
            raise ValueError("out_v must be C-contiguous uint16 with size >= n_heads_k*seq_len*head_dim")
        dv = out_v
    total = per * (2 if split_kv else 1)
    oh, ot, od = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    rc = int(
        fn(
            src.ctypes.data, src.nbytes,
            dk.ctypes.data, dv.ctypes.data if dv is not None else None,
            total, 1 if verify_crc else 0,
            ctypes.byref(oh), ctypes.byref(ot), ctypes.byref(od),
        )
    )
    if rc != 0:
        return None
    return (dk, dv)


def spec_jacobi_record(handle: int, toks: Sequence[int] | np.ndarray, max_win: int = 16) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_jacobi_record", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    arr = np.ascontiguousarray(toks, dtype=np.int64).ravel()
    return int(fn(int(handle), arr.ctypes.data, arr.size, int(max_win)))


def spec_ngram_record(handle: int, toks: Sequence[int] | np.ndarray) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_ngram_record", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    arr = np.ascontiguousarray(toks, dtype=np.int64).ravel()
    return int(fn(int(handle), arr.ctypes.data, arr.size))


def _get_spec_tls():
    buf = getattr(_SPEC_TLS, "tree_buf", None)
    if buf is None:
        buf = NexusSpecTreeBufC()
        _SPEC_TLS.tree_buf = buf
        _SPEC_TLS.out_em = np.empty(65, dtype=np.int32)
        _SPEC_TLS.out_acc = np.empty(64, dtype=np.int32)
        _SPEC_TLS.em_len = ctypes.c_uint32(0)
        _SPEC_TLS.acc_len = ctypes.c_uint32(0)
    return _SPEC_TLS


def spec_build_tree(
    handle: int,
    root_tok: int,
    *,
    suffix: Optional[Sequence[int] | np.ndarray] = None,
    is_live_tail: bool = True,
    max_nodes: int = 32,
    max_depth: int = 31,
    cyclic_jump_nodes: int = 0,
    cyclic_jump_depth: int = 0,
    head_topk_ids: Optional[Sequence[int] | np.ndarray] = None,
    head_topk_probs: Optional[Sequence[float] | np.ndarray] = None,
    out_buf: Optional[NexusSpecTreeBufC] = None,
) -> Optional[NexusSpecTreeBufC]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_build_tree", None) if lib is not None else None
    if not handle or fn is None:
        return None
    suf_arr = np.ascontiguousarray(suffix, dtype=np.int64).ravel() if (suffix is not None and not is_live_tail) else None
    hk_ids = np.ascontiguousarray(head_topk_ids, dtype=np.int32).ravel() if head_topk_ids is not None else None
    hk_pr = np.ascontiguousarray(head_topk_probs, dtype=np.float32).ravel() if head_topk_probs is not None else None
    hk_len = min(int(hk_ids.size), int(hk_pr.size)) if (hk_ids is not None and hk_pr is not None) else 0
    buf = out_buf if out_buf is not None else NexusSpecTreeBufC()
    rc = int(
        fn(
            int(handle), int(root_tok),
            suf_arr.ctypes.data if suf_arr is not None else None,
            int(suf_arr.size) if suf_arr is not None else 0,
            1 if is_live_tail else 0,
            int(max_nodes), int(max_depth),
            int(cyclic_jump_nodes), int(cyclic_jump_depth),
            hk_ids.ctypes.data if hk_len > 0 else None,
            hk_pr.ctypes.data if hk_len > 0 else None,
            hk_len,
            ctypes.byref(buf),
        )
    )
    return buf if rc == 0 else None


def spec_verify_tree_exact_f32(
    tree_buf: NexusSpecTreeBufC,
    logits_f32: np.ndarray,
    *,
    temperature: float = 0.0,
    rng_seed: int = 0,
) -> Optional[tuple[list[int], list[int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_verify_tree_exact_f32", None) if lib is not None else None
    if fn is None:
        return None
    lg = np.ascontiguousarray(logits_f32, dtype=np.float32)
    if lg.ndim != 2 or int(lg.shape[0]) != int(tree_buf.num_nodes):
        return None
    tls = _get_spec_tls()
    out_em = tls.out_em
    out_acc = tls.out_acc
    em_len = tls.em_len
    acc_len = tls.acc_len
    em_len.value = 0
    acc_len.value = 0
    rc = int(
        fn(
            ctypes.byref(tree_buf), lg.ctypes.data, int(lg.shape[1]),
            ctypes.c_float(temperature), ctypes.c_uint64(rng_seed),
            out_em.ctypes.data, ctypes.byref(em_len),
            out_acc.ctypes.data, ctypes.byref(acc_len),
        )
    )
    if rc != 0:
        return None
    return (out_em[: int(em_len.value)].tolist(), out_acc[: int(acc_len.value)].tolist())


def pool_set_barrier_spin_us_v2(spin_us: int) -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_set_barrier_spin_us_v2", None) if lib is not None else None
    if fn is not None:
        fn(int(spin_us))


def pool_set_cooldown_enabled_v2(enabled: bool) -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_pool_set_cooldown_enabled_v2", None) if lib is not None else None
    if fn is not None:
        fn(1 if enabled else 0)


def q4_0_4x4_ffn_full_f32(
    w_gate_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_up_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_down_4x4: bytes | bytearray | memoryview | np.ndarray,
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    *,
    act_flags: int = NEXUS_FFN_ACT_FAST_SILU,
    out: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_q4_0_4x4_ffn_full_f32", None) if lib is not None else None
    if fn is None:
        return None
    wg = _as_readonly_u8(w_gate_4x4)
    wu = _as_readonly_u8(w_up_4x4)
    wd = _as_readonly_u8(w_down_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    y = out if (out is not None and out.dtype == np.float32 and out.flags.c_contiguous and out.size >= M * int(hidden)) else np.empty((M, int(hidden)), dtype=np.float32)
    rc = int(
        fn(
            wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            int(inter), int(hidden), x2.ctypes.data, M, int(act_flags), y.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return y if out is not None else y.reshape(*orig_shape[:-1], int(hidden))


def sparse_ffn_f32_v3(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down_cols: np.ndarray,
    x_f32: np.ndarray,
    *,
    up_row_norms: Optional[np.ndarray] = None,
    down_col_norms: Optional[np.ndarray] = None,
    gate_shadow_q: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
    gate_shadow_qtype: int = 0,
    tau_gate: float = 0.0,
    tau_out: float = 0.0,
    flags: int = 0,
) -> Optional[tuple[np.ndarray, int, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_sparse_ffn_f32_v3", None) if lib is not None else None
    if fn is None:
        return None
    wg = np.ascontiguousarray(w_gate, dtype=np.float32)
    wu = np.ascontiguousarray(w_up, dtype=np.float32)
    wd = np.ascontiguousarray(w_down_cols, dtype=np.float32)
    inter, hidden = int(wg.shape[0]), int(wg.shape[1])
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, hidden)
    M = int(x2.shape[0])
    un = np.ascontiguousarray(up_row_norms, dtype=np.float32).ravel() if up_row_norms is not None else None
    dn = np.ascontiguousarray(down_col_norms, dtype=np.float32).ravel() if down_col_norms is not None else None
    gs = _as_readonly_u8(gate_shadow_q) if gate_shadow_q is not None else None
    y = np.empty((M, hidden), dtype=np.float32)
    gate_passed = ctypes.c_uint64(0)
    active = ctypes.c_uint64(0)
    rc = int(
        fn(
            wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
            un.ctypes.data if un is not None else None,
            dn.ctypes.data if dn is not None else None,
            gs.ctypes.data if gs is not None else None,
            int(gate_shadow_qtype),
            hidden, inter, x2.ctypes.data, y.ctypes.data, M,
            ctypes.c_float(tau_gate), ctypes.c_float(tau_out), int(flags),
            ctypes.byref(gate_passed), ctypes.byref(active),
        )
    )
    if rc != 0:
        return None
    return (y.reshape(*orig_shape[:-1], hidden), int(gate_passed.value), int(active.value))


def tome_bipartite_merge_f32(
    x_f32: np.ndarray,
    metric_f32: np.ndarray,
    r: int,
    *,
    size_f32: Optional[np.ndarray] = None,
    emit_merged_metric: bool = False,
) -> Optional[tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_tome_bipartite_merge_f32", None) if lib is not None else None
    if fn is None:
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    m = np.ascontiguousarray(metric_f32, dtype=np.float32)
    N, D = int(x.shape[0]), int(x.shape[1])
    D_m = int(m.shape[1])
    s = np.ascontiguousarray(size_f32, dtype=np.float32).ravel() if size_f32 is not None else None
    r_clamped = max(0, min(int(r), N // 2))
    out_cap = N - r_clamped
    out_x = np.empty((out_cap, D), dtype=np.float32)
    out_s = np.empty(out_cap, dtype=np.float32)
    out_m = np.empty((out_cap, D_m), dtype=np.float32) if emit_merged_metric else None
    out_n = ctypes.c_uint32(0)
    rc = int(
        fn(
            x.ctypes.data, m.ctypes.data, s.ctypes.data if s is not None else None,
            N, D, D_m, r_clamped, 1 if emit_merged_metric else 0,
            out_x.ctypes.data, out_s.ctypes.data,
            out_m.ctypes.data if out_m is not None else None,
            ctypes.byref(out_n),
        )
    )
    if rc != 0:
        return None
    n_res = int(out_n.value)
    return (out_x[:n_res], out_s[:n_res], out_m[:n_res] if out_m is not None else None)


def visionzip_pool_f32(
    rem_x_f32: np.ndarray,
    rem_norm_f32: np.ndarray,
    ctx_norm_f32: np.ndarray,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_visionzip_pool_f32", None) if lib is not None else None
    if fn is None:
        return None
    rx = np.ascontiguousarray(rem_x_f32, dtype=np.float32)
    rn = np.ascontiguousarray(rem_norm_f32, dtype=np.float32)
    cn = np.ascontiguousarray(ctx_norm_f32, dtype=np.float32)
    n_rem, D = int(rx.shape[0]), int(rx.shape[1])
    k_ctx = int(cn.shape[0])
    out = np.empty((k_ctx, D), dtype=np.float32)
    rc = int(fn(rx.ctypes.data, rn.ctypes.data, n_rem, cn.ctypes.data, k_ctx, D, out.ctypes.data))
    return out if rc == 0 else None


def temporal_dedup_mask_f32(
    cur_f32: np.ndarray,
    ref_f32: np.ndarray,
    threshold: float,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_temporal_dedup_mask_f32", None) if lib is not None else None
    if fn is None:
        return None
    cur = np.ascontiguousarray(cur_f32, dtype=np.float32)
    ref = np.ascontiguousarray(ref_f32, dtype=np.float32)
    T, N, D = int(cur.shape[0]), int(cur.shape[1]), int(cur.shape[2])
    mask = np.empty((T, N), dtype=np.uint8)
    rc = int(fn(cur.ctypes.data, ref.ctypes.data, T, N, D, ctypes.c_float(threshold), mask.ctypes.data))
    return mask.astype(bool) if rc == 0 else None


def vault_compact_session_open(
    vault_dir: str | os.PathLike[str],
    entries_buf: bytes | bytearray | memoryview | np.ndarray,
    num_entries: int,
    flags: int = NEXUS_COMPACT_FLAG_VERIFY_CRC | NEXUS_COMPACT_FLAG_COMMIT,
) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_vault_compact_session_open", None) if lib is not None else None
    if fn is None:
        return 0
    e_buf = _as_readonly_u8(entries_buf)
    n = int(num_entries)
    if e_buf.size < n * ctypes.sizeof(NexusVaultLiveEntryC):
        raise ValueError("entries buffer too small for NexusVaultLiveEntryC array")
    return int(fn(os.fspath(vault_dir).encode("utf-8"), e_buf.ctypes.data if n > 0 else 0, n, int(flags)) or 0)


def vault_compact_session_step(sess: int, max_chunk_bytes: int) -> tuple[int, bool, int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_vault_compact_session_step", None) if lib is not None else None
    if not sess or fn is None:
        return (-4, False, 0)
    done = ctypes.c_uint64(0)
    copied = ctypes.c_uint64(0)
    rc = int(fn(int(sess), int(max_chunk_bytes), ctypes.byref(done), ctypes.byref(copied)))
    return (rc, bool(done.value), int(copied.value))


def vault_compact_session_finish(
    sess: int,
    num_entries: int,
) -> tuple[int, Optional[np.ndarray], Optional[dict[str, int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_vault_compact_session_finish", None) if lib is not None else None
    if not sess or fn is None:
        return (-4, None, None)
    n = int(num_entries)
    new_offsets = np.empty(n, dtype=np.uint64)
    stats = NexusVaultCompactStatsC()
    rc = int(fn(int(sess), new_offsets.ctypes.data if n > 0 else 0, ctypes.byref(stats)))
    info = {
        "old_slab_bytes": int(stats.old_slab_bytes),
        "new_slab_bytes": int(stats.new_slab_bytes),
        "new_wal_bytes": int(stats.new_wal_bytes),
        "reclaimed_bytes": int(stats.reclaimed_bytes),
        "dedup_frames": int(stats.dedup_frames),
        "wal_crc32": int(stats.wal_crc32),
        "fail_page_id": int(stats.fail_page_id),
    }
    return (rc, new_offsets if rc == 0 else None, info)


def vault_compact_session_close(sess: int) -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_vault_compact_session_close", None) if lib is not None else None
    if sess and fn is not None:
        fn(int(sess))


def spec_ngram_load_kv(
    handle: int,
    keys_flat: Sequence[int] | np.ndarray,
    key_len: int,
    vals: Sequence[int] | np.ndarray,
    counts: Sequence[int] | np.ndarray,
) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_ngram_load_kv", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    k = np.ascontiguousarray(keys_flat, dtype=np.int64).ravel()
    v = np.ascontiguousarray(vals, dtype=np.int32).ravel()
    c = np.ascontiguousarray(counts, dtype=np.uint32).ravel()
    kl = int(key_len)
    n = int(v.size)
    if kl <= 0 or k.size != n * kl or c.size != n:
        return -1
    return int(fn(int(handle), k.ctypes.data if n else 0, kl, v.ctypes.data if n else 0, c.ctypes.data if n else 0, n))


def spec_verify_tree_exact_batch_f32(
    tree_bufs: Sequence[NexusSpecTreeBufC],
    logits_list: Sequence[np.ndarray],
    *,
    temperature: float = 0.0,
    rng_seeds: Optional[Sequence[int] | np.ndarray] = None,
) -> Optional[list[tuple[list[int], list[int]]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_verify_tree_exact_batch_f32", None) if lib is not None else None
    if fn is None:
        return None
    B = len(tree_bufs)
    if B == 0 or len(logits_list) != B:
        return None
    t_ptrs = (ctypes.POINTER(NexusSpecTreeBufC) * B)()
    l_ptrs = (ctypes.c_void_p * B)()
    keep_lg: list[np.ndarray] = []
    vocab = int(logits_list[0].shape[1])
    for i in range(B):
        t_ptrs[i] = ctypes.pointer(tree_bufs[i])
        lg = np.ascontiguousarray(logits_list[i], dtype=np.float32)
        if lg.ndim != 2 or int(lg.shape[0]) != int(tree_bufs[i].num_nodes) or int(lg.shape[1]) != vocab:
            return None
        keep_lg.append(lg)
        l_ptrs[i] = ctypes.c_void_p(lg.ctypes.data)
    seeds_arr = (
        np.ascontiguousarray(rng_seeds, dtype=np.uint64).ravel()
        if rng_seeds is not None
        else np.zeros(B, dtype=np.uint64)
    )
    stride = 65
    out_em = np.empty((B, stride), dtype=np.int32)
    out_em_len = np.empty(B, dtype=np.uint32)
    out_acc = np.empty((B, 64), dtype=np.int32)
    out_acc_len = np.empty(B, dtype=np.uint32)
    rc = int(
        fn(
            ctypes.byref(t_ptrs), ctypes.byref(l_ptrs), B, vocab,
            ctypes.c_float(temperature), seeds_arr.ctypes.data,
            out_em.ctypes.data, stride, out_em_len.ctypes.data,
            out_acc.ctypes.data, out_acc_len.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return [
        (out_em[i, : int(out_em_len[i])].tolist(), out_acc[i, : int(out_acc_len[i])].tolist())
        for i in range(B)
    ]


# ---------------------------------------------------------------------------
# NEXUS v41.0 TITAN Core FFI Wrappers (graceful None fallback on older DLLs)
# ---------------------------------------------------------------------------
def _unpack_moe_stats(st: NexusMoeGemmStatsC) -> dict[str, int]:
    return {
        "active_experts": int(st.active_experts),
        "total_slots": int(st.total_slots),
        "max_tokens_expert": int(st.max_tokens_expert),
        "outer_parallel": int(st.outer_parallel),
        "weight_bytes_read": int(st.weight_bytes_read),
    }


def _pack_ptr_array_u8(bufs: Sequence[bytes | bytearray | memoryview | np.ndarray | None]):
    n = len(bufs)
    ptrs = (ctypes.c_void_p * n)()
    keep: list[np.ndarray] = []
    for i, b in enumerate(bufs):
        if b is None:
            ptrs[i] = ctypes.c_void_p(0)
        else:
            arr = _as_readonly_u8(b)
            keep.append(arr)
            ptrs[i] = ctypes.c_void_p(arr.ctypes.data)
    return ptrs, keep


def moe_grouped_gemm_q4_0_4x4_f32(
    w_gate_4x4: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    w_up_4x4: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    w_down_4x4: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    expert_ids: np.ndarray,
    expert_weights: np.ndarray,
    *,
    flags: int = NEXUS_MOE_FLAG_EXACT_SILU,
    out_y: Optional[np.ndarray] = None,
    return_stats: bool = False,
) -> Optional[np.ndarray | tuple[np.ndarray, dict[str, int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_grouped_gemm_q4_0_4x4_f32", None) if lib is not None else None
    if fn is None:
        return None
    n_exp = len(w_gate_4x4)
    if n_exp == 0 or len(w_up_4x4) != n_exp or len(w_down_4x4) != n_exp:
        raise ValueError("Expert weight pointer lists must be non-empty and equal length")
    g_ptrs, g_keep = _pack_ptr_array_u8(w_gate_4x4)
    u_ptrs, u_keep = _pack_ptr_array_u8(w_up_4x4)
    d_ptrs, d_keep = _pack_ptr_array_u8(w_down_4x4)
    _ = (g_keep, u_keep, d_keep)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    e_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    e_w = np.ascontiguousarray(expert_weights, dtype=np.float32)
    M, top_k = int(e_ids.shape[0]), int(e_ids.shape[1])
    y = np.ascontiguousarray(out_y, dtype=np.float32) if out_y is not None else np.zeros((M, int(hidden)), dtype=np.float32)
    st = NexusMoeGemmStatsC()
    rc = int(
        fn(
            ctypes.byref(g_ptrs), ctypes.byref(u_ptrs), ctypes.byref(d_ptrs),
            n_exp, int(inter), int(hidden),
            x.ctypes.data, e_ids.ctypes.data, e_w.ctypes.data,
            M, top_k, int(flags), y.ctypes.data, ctypes.byref(st),
        )
    )
    if rc != 0:
        return None
    return (y, _unpack_moe_stats(st)) if return_stats else y


def moe_grouped_gemm_quant_f32(
    qtype: int,
    w_gate_q: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    w_up_q: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    w_down_q: Sequence[bytes | bytearray | memoryview | np.ndarray | None],
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    expert_ids: np.ndarray,
    expert_weights: np.ndarray,
    *,
    flags: int = NEXUS_MOE_FLAG_EXACT_SILU,
    out_y: Optional[np.ndarray] = None,
    return_stats: bool = False,
) -> Optional[np.ndarray | tuple[np.ndarray, dict[str, int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_grouped_gemm_quant_f32", None) if lib is not None else None
    if fn is None:
        return None
    n_exp = len(w_gate_q)
    if n_exp == 0 or len(w_up_q) != n_exp or len(w_down_q) != n_exp:
        raise ValueError("Expert weight pointer lists must be non-empty and equal length")
    g_ptrs, g_keep = _pack_ptr_array_u8(w_gate_q)
    u_ptrs, u_keep = _pack_ptr_array_u8(w_up_q)
    d_ptrs, d_keep = _pack_ptr_array_u8(w_down_q)
    _ = (g_keep, u_keep, d_keep)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    e_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    e_w = np.ascontiguousarray(expert_weights, dtype=np.float32)
    M, top_k = int(e_ids.shape[0]), int(e_ids.shape[1])
    y = np.ascontiguousarray(out_y, dtype=np.float32) if out_y is not None else np.zeros((M, int(hidden)), dtype=np.float32)
    st = NexusMoeGemmStatsC()
    rc = int(
        fn(
            int(qtype), ctypes.byref(g_ptrs), ctypes.byref(u_ptrs), ctypes.byref(d_ptrs),
            n_exp, int(inter), int(hidden),
            x.ctypes.data, e_ids.ctypes.data, e_w.ctypes.data,
            M, top_k, int(flags), y.ctypes.data, ctypes.byref(st),
        )
    )
    if rc != 0:
        return None
    return (y, _unpack_moe_stats(st)) if return_stats else y


def moe_grouped_gemm_bf16x_f32(
    w_gate_handles: Sequence[int],
    w_up_handles: Sequence[int],
    w_down_handles: Sequence[int],
    x_f32: np.ndarray,
    expert_ids: np.ndarray,
    expert_weights: np.ndarray,
    *,
    hidden: int,
    flags: int = NEXUS_MOE_FLAG_EXACT_SILU,
    out_y: Optional[np.ndarray] = None,
    return_stats: bool = False,
) -> Optional[np.ndarray | tuple[np.ndarray, dict[str, int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_grouped_gemm_bf16x_f32", None) if lib is not None else None
    if fn is None:
        return None
    n_exp = len(w_gate_handles)
    if n_exp == 0 or len(w_up_handles) != n_exp or len(w_down_handles) != n_exp:
        raise ValueError("Expert handle lists must be non-empty and equal length")
    g_ptrs = (ctypes.c_void_p * n_exp)(*(int(h) for h in w_gate_handles))
    u_ptrs = (ctypes.c_void_p * n_exp)(*(int(h) for h in w_up_handles))
    d_ptrs = (ctypes.c_void_p * n_exp)(*(int(h) for h in w_down_handles))
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    e_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    e_w = np.ascontiguousarray(expert_weights, dtype=np.float32)
    M, top_k = int(e_ids.shape[0]), int(e_ids.shape[1])
    y = np.ascontiguousarray(out_y, dtype=np.float32) if out_y is not None else np.zeros((M, int(hidden)), dtype=np.float32)
    st = NexusMoeGemmStatsC()
    rc = int(
        fn(
            ctypes.byref(g_ptrs), ctypes.byref(u_ptrs), ctypes.byref(d_ptrs),
            n_exp, x.ctypes.data, e_ids.ctypes.data, e_w.ctypes.data,
            M, top_k, int(flags), y.ctypes.data, ctypes.byref(st),
        )
    )
    if rc != 0:
        return None
    return (y, _unpack_moe_stats(st)) if return_stats else y


def mla_absorbed_attn_f32(
    q_nope_f32: np.ndarray,
    c_kv_f32: np.ndarray,
    *,
    q_pe_f32: Optional[np.ndarray] = None,
    k_pe_f32: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
    mask_mode: int = NEXUS_MLA_MASK_CAUSAL,
    q_positions: Optional[np.ndarray] = None,
    tree_prefix_len: int = 0,
    tree_anc_masks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_mla_absorbed_attn_f32", None) if lib is not None else None
    if fn is None:
        return None
    qn = np.ascontiguousarray(q_nope_f32, dtype=np.float32)
    ckv = np.ascontiguousarray(c_kv_f32, dtype=np.float32)
    num_heads, M, d_c = int(qn.shape[0]), int(qn.shape[1]), int(qn.shape[2])
    seq_len = int(ckv.shape[0])
    qp = np.ascontiguousarray(q_pe_f32, dtype=np.float32) if q_pe_f32 is not None else None
    kp = np.ascontiguousarray(k_pe_f32, dtype=np.float32) if k_pe_f32 is not None else None
    d_rope = int(qp.shape[2]) if qp is not None else (int(kp.shape[1]) if kp is not None else 0)
    eff_scale = float(scale) if scale is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
    qpos = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    anc = np.ascontiguousarray(tree_anc_masks, dtype=np.uint64).ravel() if tree_anc_masks is not None else None
    out = np.empty((num_heads, M, d_c), dtype=np.float32)
    rc = int(
        fn(
            qn.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            ckv.ctypes.data,
            kp.ctypes.data if kp is not None else 0,
            num_heads, M, seq_len, d_c, d_rope,
            ctypes.c_float(eff_scale), int(mask_mode),
            qpos.ctypes.data if qpos is not None else 0,
            int(tree_prefix_len),
            anc.ctypes.data if anc is not None else 0,
            out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def mla_absorbed_attn_bf16_f32(
    q_nope_f32: np.ndarray,
    c_kv_bf16: np.ndarray,
    *,
    q_pe_f32: Optional[np.ndarray] = None,
    k_pe_bf16: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
    mask_mode: int = NEXUS_MLA_MASK_CAUSAL,
    q_positions: Optional[np.ndarray] = None,
    tree_prefix_len: int = 0,
    tree_anc_masks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_mla_absorbed_attn_bf16_f32", None) if lib is not None else None
    if fn is None:
        return None
    qn = np.ascontiguousarray(q_nope_f32, dtype=np.float32)
    ckv = np.ascontiguousarray(c_kv_bf16, dtype=np.uint16)
    num_heads, M, d_c = int(qn.shape[0]), int(qn.shape[1]), int(qn.shape[2])
    seq_len = int(ckv.shape[0])
    qp = np.ascontiguousarray(q_pe_f32, dtype=np.float32) if q_pe_f32 is not None else None
    kp = np.ascontiguousarray(k_pe_bf16, dtype=np.uint16) if k_pe_bf16 is not None else None
    d_rope = int(qp.shape[2]) if qp is not None else (int(kp.shape[1]) if kp is not None else 0)
    eff_scale = float(scale) if scale is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
    qpos = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    anc = np.ascontiguousarray(tree_anc_masks, dtype=np.uint64).ravel() if tree_anc_masks is not None else None
    out = np.empty((num_heads, M, d_c), dtype=np.float32)
    rc = int(
        fn(
            qn.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            ckv.ctypes.data,
            kp.ctypes.data if kp is not None else 0,
            num_heads, M, seq_len, d_c, d_rope,
            ctypes.c_float(eff_scale), int(mask_mode),
            qpos.ctypes.data if qpos is not None else 0,
            int(tree_prefix_len),
            anc.ctypes.data if anc is not None else 0,
            out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def kv_paged_mla_attn_bf16_f32(
    q_abs_f32: np.ndarray,
    lat_pool_bf16: np.ndarray,
    *,
    page_table: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    q_positions: Optional[np.ndarray] = None,
    num_pages: Optional[int] = None,
    page_size: int = 64,
    d_c: int = 512,
    d_rope: int = 64,
    inv_sqrt_d: Optional[float] = None,
    causal: bool = True,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_kv_paged_mla_attn_bf16_f32", None) if lib is not None else None
    if fn is None:
        return None
    q = np.ascontiguousarray(q_abs_f32, dtype=np.float32)
    pool = np.ascontiguousarray(lat_pool_bf16, dtype=np.uint16)
    num_q_heads, num_q_tokens = int(q.shape[0]), int(q.shape[1])
    num_phys_pages = int(pool.shape[0])
    eff_npages = int(num_pages) if num_pages is not None else num_phys_pages
    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    scale = float(inv_sqrt_d) if inv_sqrt_d is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
    out = np.empty((num_q_heads, num_q_tokens, int(d_c)), dtype=np.float32)
    rc = int(
        fn(
            q.ctypes.data, pool.ctypes.data,
            pt.ctypes.data if pt is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            qp.ctypes.data if qp is not None else 0,
            num_q_heads, num_q_tokens, eff_npages, num_phys_pages,
            int(page_size), int(d_c), int(d_rope),
            ctypes.c_float(scale), 1 if causal else 0, out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def disk_mla_attend64_masked_f32(
    slab_handle: int,
    pages_buf: bytes | bytearray | memoryview | np.ndarray,
    num_pages: int,
    q_abs_f32: np.ndarray,
    *,
    page_q_mask: Optional[np.ndarray] = None,
    q_positions: Optional[np.ndarray] = None,
    d_c: int = 512,
    d_rope: int = 64,
    inv_sqrt_d: Optional[float] = None,
    causal: bool = True,
) -> Optional[tuple[np.ndarray, int, int, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_disk_mla_attend64_masked_f32", None) if lib is not None else None
    if fn is None or not slab_handle:
        return None
    pb = _as_readonly_u8(pages_buf)
    q = np.ascontiguousarray(q_abs_f32, dtype=np.float32)
    num_q_heads, num_q_tokens = int(q.shape[0]), int(q.shape[1])
    pm = np.ascontiguousarray(page_q_mask, dtype=np.uint64).ravel() if page_q_mask is not None else None
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    scale = float(inv_sqrt_d) if inv_sqrt_d is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
    out = np.empty((num_q_heads, num_q_tokens, int(d_c)), dtype=np.float32)
    bytes_read = ctypes.c_uint64(0)
    crc_checks = ctypes.c_uint64(0)
    crc_fail = ctypes.c_uint64(0)
    rc = int(
        fn(
            int(slab_handle), pb.ctypes.data, int(num_pages),
            pm.ctypes.data if pm is not None else 0,
            q.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            num_q_heads, num_q_tokens, int(d_c), int(d_rope),
            ctypes.c_float(scale), 1 if causal else 0, out.ctypes.data,
            ctypes.byref(bytes_read), ctypes.byref(crc_checks), ctypes.byref(crc_fail),
        )
    )
    if rc != 0:
        return None
    return (out, int(bytes_read.value), int(crc_checks.value), int(crc_fail.value))


def kv_paged_attn_tree_f32(
    q_f32: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    *,
    k_scales: Optional[np.ndarray] = None,
    v_scales: Optional[np.ndarray] = None,
    kv_dtype: int = NEXUS_KV_F32,
    is_fwht: bool = False,
    page_table: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    num_kv_heads: int = 1,
    num_pages: Optional[int] = None,
    page_size: int = 64,
    inv_sqrt_d: Optional[float] = None,
    tree_prefix_len: int = 0,
    tree_anc_masks: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_kv_paged_attn_tree_f32", None) if lib is not None else None
    if fn is None:
        return None
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    kp = np.ascontiguousarray(k_pool)
    vp = np.ascontiguousarray(v_pool)
    ks = np.ascontiguousarray(k_scales, dtype=np.uint16) if k_scales is not None else None
    vs = np.ascontiguousarray(v_scales, dtype=np.uint16) if v_scales is not None else None
    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    anc = np.ascontiguousarray(tree_anc_masks, dtype=np.uint64).ravel() if tree_anc_masks is not None else None
    num_q_heads, num_q_tokens, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_phys_pages = int(kp.shape[1]) if kp.ndim >= 3 else int(kp.shape[0])
    eff_npages = int(num_pages) if num_pages is not None else num_phys_pages
    scale = float(inv_sqrt_d) if inv_sqrt_d is not None else float(1.0 / np.sqrt(float(max(1, head_dim))))
    out = np.empty((num_q_heads, num_q_tokens, head_dim), dtype=np.float32)
    rc = int(
        fn(
            q.ctypes.data, kp.ctypes.data,
            ks.ctypes.data if ks is not None else 0,
            vp.ctypes.data,
            vs.ctypes.data if vs is not None else 0,
            int(kv_dtype), 1 if is_fwht else 0,
            pt.ctypes.data if pt is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            num_q_heads, int(num_kv_heads), num_q_tokens, eff_npages, num_phys_pages,
            int(page_size), head_dim, ctypes.c_float(scale),
            int(tree_prefix_len),
            anc.ctypes.data if anc is not None else 0,
            out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def gemm_draft_view_f32(
    handle: int,
    x_f32: np.ndarray,
    *,
    draft_mode: int = NEXUS_DRAFT_VIEW_X8_CORE,
    block_keep_frac: float = 0.5,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_gemm_draft_view_f32", None) if lib is not None else None
    if fn is None or not handle:
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, x.shape[-1])
    st = NexusMatrixStatsC()
    lib.nexus_matrix_get_stats(int(handle), ctypes.byref(st))
    y = np.empty((int(x2.shape[0]), int(st.rows)), dtype=np.float32)
    rc = int(
        fn(
            int(handle), x2.ctypes.data, y.ctypes.data,
            int(x2.shape[0]), int(draft_mode), ctypes.c_float(block_keep_frac),
        )
    )
    if rc != 0:
        return None
    return y.reshape(*x.shape[:-1], int(st.rows))


def swiglu_draft_view_f32(
    w_gate_handle: int,
    w_up_handle: int,
    w_down_handle: int,
    x_f32: np.ndarray,
    *,
    draft_mode: int = NEXUS_DRAFT_VIEW_X8_CORE,
    block_keep_frac: float = 0.5,
    tau_gate: float = 0.0,
    row_weights: Optional[np.ndarray] = None,
    accumulate: bool = False,
    out_y: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_swiglu_draft_view_f32", None) if lib is not None else None
    if fn is None or not (w_gate_handle and w_up_handle and w_down_handle):
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, x.shape[-1])
    M = int(x2.shape[0])
    rw = np.ascontiguousarray(row_weights, dtype=np.float32).ravel() if row_weights is not None else None
    y = np.ascontiguousarray(out_y, dtype=np.float32) if out_y is not None else np.zeros((M, int(x2.shape[1])), dtype=np.float32)
    rc = int(
        fn(
            int(w_gate_handle), int(w_up_handle), int(w_down_handle),
            x2.ctypes.data, y.ctypes.data, M,
            int(draft_mode), ctypes.c_float(block_keep_frac), ctypes.c_float(tau_gate),
            rw.ctypes.data if rw is not None else 0,
            1 if accumulate else 0,
        )
    )
    return y.reshape(x.shape) if rc == 0 else None


def matrix_view_from_buf(buf: bytes | bytearray | memoryview | np.ndarray) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_matrix_view_from_buf", None) if lib is not None else None
    if fn is None:
        return 0
    arr = _as_readonly_u8(buf)
    return int(fn(arr.ctypes.data, int(arr.size)) or 0)


def spec_self_draft_select_layers(
    layer_cos_drifts: Sequence[float] | np.ndarray,
    *,
    keep_ratio: float = 0.5,
    max_gap: int = 4,
) -> Optional[list[int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_self_draft_select_layers", None) if lib is not None else None
    if fn is None:
        return None
    drifts = np.ascontiguousarray(layer_cos_drifts, dtype=np.float32).ravel()
    n = int(drifts.size)
    if n == 0:
        return []
    out_sel = np.empty(n, dtype=np.uint32)
    out_cnt = ctypes.c_uint32(0)
    rc = int(
        fn(
            drifts.ctypes.data, n, ctypes.c_float(keep_ratio),
            int(max_gap), out_sel.ctypes.data, ctypes.byref(out_cnt),
        )
    )
    if rc != 0:
        return None
    return [int(x) for x in out_sel[: int(out_cnt.value)].tolist()]


def spec_verify_tree_exact_v2_f32(
    tree_buf: NexusSpecTreeV2BufC,
    logits_f32: np.ndarray,
    *,
    temperature: float = 0.0,
    rng_seed: int = 0,
) -> Optional[tuple[list[int], list[int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_verify_tree_exact_v2_f32", None) if lib is not None else None
    if fn is None:
        return None
    lg = np.ascontiguousarray(logits_f32, dtype=np.float32)
    if lg.ndim != 2 or int(lg.shape[0]) != int(tree_buf.base.num_nodes):
        return None
    tls = _get_spec_tls()
    out_em = tls.out_em
    out_acc = tls.out_acc
    em_len = tls.em_len
    acc_len = tls.acc_len
    em_len.value = 0
    acc_len.value = 0
    rc = int(
        fn(
            ctypes.byref(tree_buf), lg.ctypes.data, int(lg.shape[1]),
            ctypes.c_float(temperature), ctypes.c_uint64(rng_seed),
            out_em.ctypes.data, ctypes.byref(em_len),
            out_acc.ctypes.data, ctypes.byref(acc_len),
        )
    )
    if rc != 0:
        return None
    return (out_em[: int(em_len.value)].tolist(), out_acc[: int(acc_len.value)].tolist())


def spec_verify_tree_exact_v2_batch_f32(
    tree_bufs: Sequence[NexusSpecTreeV2BufC],
    logits_list: Sequence[np.ndarray],
    *,
    temperature: float = 0.0,
    rng_seeds: Optional[Sequence[int] | np.ndarray] = None,
) -> Optional[list[tuple[list[int], list[int]]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_verify_tree_exact_v2_batch_f32", None) if lib is not None else None
    if fn is None:
        return None
    B = len(tree_bufs)
    if B == 0 or len(logits_list) != B:
        return None
    t_ptrs = (ctypes.POINTER(NexusSpecTreeV2BufC) * B)()
    l_ptrs = (ctypes.c_void_p * B)()
    keep_lg: list[np.ndarray] = []
    vocab = int(logits_list[0].shape[1])
    for i in range(B):
        t_ptrs[i] = ctypes.pointer(tree_bufs[i])
        lg = np.ascontiguousarray(logits_list[i], dtype=np.float32)
        if lg.ndim != 2 or int(lg.shape[0]) != int(tree_bufs[i].base.num_nodes) or int(lg.shape[1]) != vocab:
            return None
        keep_lg.append(lg)
        l_ptrs[i] = ctypes.c_void_p(lg.ctypes.data)
    seeds_arr = (
        np.ascontiguousarray(rng_seeds, dtype=np.uint64).ravel()
        if rng_seeds is not None
        else np.zeros(B, dtype=np.uint64)
    )
    stride = 65
    out_em = np.empty((B, stride), dtype=np.int32)
    out_em_len = np.empty(B, dtype=np.uint32)
    out_acc = np.empty((B, 64), dtype=np.int32)
    out_acc_len = np.empty(B, dtype=np.uint32)
    rc = int(
        fn(
            ctypes.byref(t_ptrs), ctypes.byref(l_ptrs), B, vocab,
            ctypes.c_float(temperature), seeds_arr.ctypes.data,
            out_em.ctypes.data, stride, out_em_len.ctypes.data,
            out_acc.ctypes.data, out_acc_len.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return [
        (out_em[i, : int(out_em_len[i])].tolist(), out_acc[i, : int(out_acc_len[i])].tolist())
        for i in range(B)
    ]


def spec_recommend_regime_v2(
    cfg: NexusSpecGateConfigC,
    ema_m1_ms: float,
    ema_verify_ms: float,
    ema_emitted_tokens: float,
    *,
    is_ssm_rollback_capable: bool = False,
) -> Optional[int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_recommend_regime_v2", None) if lib is not None else None
    if fn is None:
        return None
    return int(
        fn(
            ctypes.byref(cfg),
            ctypes.c_float(ema_m1_ms),
            ctypes.c_float(ema_verify_ms),
            ctypes.c_float(ema_emitted_tokens),
            1 if is_ssm_rollback_capable else 0,
        )
    )


def moe_hypervisor_create(
    slab_path: str | os.PathLike[str],
    cfg: NexusMoeConfigC,
    experts: Sequence[NexusMoeExpertDescC],
    *,
    gpu_hooks_ptr: int = 0,
) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_hypervisor_create", None) if lib is not None else None
    if fn is None:
        return 0
    n_exp = len(experts)
    arr = (NexusMoeExpertDescC * n_exp)(*experts) if n_exp > 0 else None
    return int(
        fn(
            os.fspath(slab_path).encode("utf-8"),
            ctypes.byref(cfg),
            ctypes.byref(arr) if arr is not None else 0,
            n_exp,
            gpu_hooks_ptr or 0,
        )
        or 0
    )


def moe_hypervisor_destroy(handle: int) -> None:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_hypervisor_destroy", None) if lib is not None else None
    if handle and fn is not None:
        fn(int(handle))


def moe_register_router_f32(
    handle: int,
    layer_id: int,
    w_router_f32: np.ndarray,
    *,
    ffn_norm: Optional[np.ndarray] = None,
    rms_eps: float = 1e-6,
) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_register_router_f32", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    wr = np.ascontiguousarray(w_router_f32, dtype=np.float32)
    nm = np.ascontiguousarray(ffn_norm, dtype=np.float32).ravel() if ffn_norm is not None else None
    return int(
        fn(int(handle), int(layer_id), wr.ctypes.data, nm.ctypes.data if nm is not None else 0, ctypes.c_float(rms_eps))
    )


def moe_prefetch_lookahead_f32(
    handle: int,
    target_layer: int,
    step_id: int,
    h_mid_f32: np.ndarray,
    *,
    max_predicted: int = 16,
) -> Optional[list[int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_prefetch_lookahead_f32", None) if lib is not None else None
    if not handle or fn is None:
        return None
    hm = np.ascontiguousarray(h_mid_f32, dtype=np.float32)
    M = int(hm.shape[0]) if hm.ndim >= 2 else 1
    out_ids = np.empty(max(1, int(max_predicted)), dtype=np.uint32)
    out_n = ctypes.c_uint32(0)
    rc = int(
        fn(int(handle), int(target_layer), int(step_id), hm.ctypes.data, M, out_ids.ctypes.data, ctypes.byref(out_n))
    )
    if rc != 0:
        return None
    return [int(x) for x in out_ids[: min(int(out_n.value), out_ids.size)].tolist()]


def moe_prefetch_experts(
    handle: int,
    layer_id: int,
    step_id: int,
    expert_ids: Sequence[int] | np.ndarray,
) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_prefetch_experts", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    ids = np.ascontiguousarray(expert_ids, dtype=np.uint32).ravel()
    return int(fn(int(handle), int(layer_id), int(step_id), ids.ctypes.data if ids.size else 0, int(ids.size)))


def moe_forward_layer_f32(
    handle: int,
    layer_id: int,
    step_id: int,
    x_f32: np.ndarray,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    *,
    out_y: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_forward_layer_f32", None) if lib is not None else None
    if not handle or fn is None:
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    ids = np.ascontiguousarray(topk_ids, dtype=np.uint32)
    w = np.ascontiguousarray(topk_weights, dtype=np.float32)
    M, top_k = int(ids.shape[0]), int(ids.shape[1])
    y = np.ascontiguousarray(out_y, dtype=np.float32) if out_y is not None else np.zeros((M, int(x.shape[-1])), dtype=np.float32)
    rc = int(
        fn(int(handle), int(layer_id), int(step_id), x.ctypes.data, M, ids.ctypes.data, w.ctypes.data, top_k, y.ctypes.data)
    )
    return y if rc == 0 else None


def moe_get_stats(handle: int) -> Optional[dict[str, int | float]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_moe_get_stats", None) if lib is not None else None
    if not handle or fn is None:
        return None
    st = NexusMoeHypervisorStatsC()
    fn(int(handle), ctypes.byref(st))
    return {
        "tier0_vram_hits": int(st.tier0_vram_hits),
        "tier1_ram_hits": int(st.tier1_ram_hits),
        "tier2_disk_faults": int(st.tier2_disk_faults),
        "prefetch_submitted": int(st.prefetch_submitted),
        "prefetch_hits": int(st.prefetch_hits),
        "prefetch_inflight_join": int(st.prefetch_inflight_join),
        "prefetch_cancelled": int(st.prefetch_cancelled),
        "wtinylfu_rejections": int(st.wtinylfu_rejections),
        "vram_promotions": int(st.vram_promotions),
        "disk_bytes_read": int(st.disk_bytes_read),
        "disk_stall_ms": float(st.disk_stall_ms),
        "tier0_bytes_used": int(st.tier0_bytes_used),
        "tier1_bytes_used": int(st.tier1_bytes_used),
    }


def ggml_try_q4_0_4x4_ffn_full_f32(
    w_gate_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_up_4x4: bytes | bytearray | memoryview | np.ndarray,
    w_down_4x4: bytes | bytearray | memoryview | np.ndarray,
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    *,
    act_flags: int = NEXUS_FFN_ACT_FAST_SILU,
) -> tuple[int, Optional[np.ndarray]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_q4_0_4x4_ffn_full_f32", None) if lib is not None else None
    if fn is None:
        return (0, None)
    wg = _as_readonly_u8(w_gate_4x4)
    wu = _as_readonly_u8(w_up_4x4)
    wd = _as_readonly_u8(w_down_4x4)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    x2 = x.reshape(-1, int(hidden))
    y = np.empty((int(x2.shape[0]), int(hidden)), dtype=np.float32)
    rc = int(
        fn(wg.ctypes.data, wu.ctypes.data, wd.ctypes.data, int(inter), int(hidden), x2.ctypes.data, int(x2.shape[0]), int(act_flags), y.ctypes.data)
    )
    return (rc, y.reshape(x.shape) if rc == 1 else None)


def ggml_try_moe_grouped_f32(
    ggml_w_type: int,
    w_gate_3d: bytes | bytearray | memoryview | np.ndarray,
    gate_expert_stride_bytes: int,
    w_up_3d: bytes | bytearray | memoryview | np.ndarray,
    up_expert_stride_bytes: int,
    w_down_3d: bytes | bytearray | memoryview | np.ndarray,
    down_expert_stride_bytes: int,
    num_experts: int,
    inter: int,
    hidden: int,
    x_f32: np.ndarray,
    expert_ids: np.ndarray,
    expert_weights: np.ndarray,
    *,
    flags: int = NEXUS_MOE_FLAG_EXACT_SILU,
) -> tuple[int, Optional[np.ndarray], Optional[dict[str, int]]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_moe_grouped_f32", None) if lib is not None else None
    if fn is None:
        return (0, None, None)
    wg = _as_readonly_u8(w_gate_3d)
    wu = _as_readonly_u8(w_up_3d)
    wd = _as_readonly_u8(w_down_3d)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    e_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    e_w = np.ascontiguousarray(expert_weights, dtype=np.float32)
    M, top_k = int(e_ids.shape[0]), int(e_ids.shape[1])
    y = np.zeros((M, int(hidden)), dtype=np.float32)
    st = NexusMoeGemmStatsC()
    rc = int(
        fn(
            int(ggml_w_type),
            wg.ctypes.data, int(gate_expert_stride_bytes),
            wu.ctypes.data, int(up_expert_stride_bytes),
            wd.ctypes.data, int(down_expert_stride_bytes),
            int(num_experts), int(inter), int(hidden),
            x.ctypes.data, e_ids.ctypes.data, e_w.ctypes.data,
            M, top_k, int(flags), y.ctypes.data, ctypes.byref(st),
        )
    )
    return (rc, y if rc == 1 else None, _unpack_moe_stats(st) if rc == 1 else None)


def ggml_try_mla_absorbed_attn_f32(
    kv_dtype: int,
    q_nope_f32: np.ndarray,
    c_kv: np.ndarray,
    *,
    q_pe_f32: Optional[np.ndarray] = None,
    k_pe: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
    mask_mode: int = NEXUS_MLA_MASK_CAUSAL,
    q_positions: Optional[np.ndarray] = None,
    tree_prefix_len: int = 0,
    tree_anc_masks: Optional[np.ndarray] = None,
) -> tuple[int, Optional[np.ndarray]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_mla_absorbed_attn_f32", None) if lib is not None else None
    if fn is None:
        return (0, None)
    qn = np.ascontiguousarray(q_nope_f32, dtype=np.float32)
    ckv = np.ascontiguousarray(c_kv)
    num_heads, M, d_c = int(qn.shape[0]), int(qn.shape[1]), int(qn.shape[2])
    seq_len = int(ckv.shape[0])
    qp = np.ascontiguousarray(q_pe_f32, dtype=np.float32) if q_pe_f32 is not None else None
    kp = np.ascontiguousarray(k_pe) if k_pe is not None else None
    d_rope = int(qp.shape[2]) if qp is not None else (int(kp.shape[1]) if kp is not None else 0)
    eff_scale = float(scale) if scale is not None else float(1.0 / np.sqrt(float(max(1, d_c + d_rope))))
    qpos = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    anc = np.ascontiguousarray(tree_anc_masks, dtype=np.uint64).ravel() if tree_anc_masks is not None else None
    out = np.empty((num_heads, M, d_c), dtype=np.float32)
    rc = int(
        fn(
            int(kv_dtype),
            qn.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            ckv.ctypes.data,
            kp.ctypes.data if kp is not None else 0,
            num_heads, M, seq_len, d_c, d_rope,
            ctypes.c_float(eff_scale), int(mask_mode),
            qpos.ctypes.data if qpos is not None else 0,
            int(tree_prefix_len),
            anc.ctypes.data if anc is not None else 0,
            out.ctypes.data,
        )
    )
    return (rc, out if rc == 1 else None)


# ---------------------------------------------------------------------------
# NEXUS v42.0 OMEGA Python Wrappers
# ---------------------------------------------------------------------------


def ggml_try_mul_mat_id_f32(
    ggml_w_type: int,
    w_3d: bytes | bytearray | memoryview | np.ndarray,
    expert_stride_bytes: int,
    num_experts: int,
    N: int,
    K: int,
    x_f32: np.ndarray,
    ids: np.ndarray,
    *,
    x_n_expert: int = 1,
    top_k: int = 1,
    ids_row_stride_i32: int = 0,
    out_f32: Optional[np.ndarray] = None,
) -> tuple[int, Optional[np.ndarray]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_mul_mat_id_f32", None) if lib is not None else None
    if fn is None:
        return (0, None)
    w_u8 = np.frombuffer(w_3d, dtype=np.uint8) if not isinstance(w_3d, np.ndarray) else np.ascontiguousarray(w_3d.view(np.uint8).ravel())
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    idx = np.ascontiguousarray(ids, dtype=np.int32)
    M = int(idx.shape[0]) if idx.ndim >= 1 else 1
    stride = int(ids_row_stride_i32) if ids_row_stride_i32 > 0 else int(top_k)
    out = out_f32 if (out_f32 is not None and out_f32.flags.c_contiguous and out_f32.dtype == np.float32) else np.empty((M, int(top_k), int(N)), dtype=np.float32)
    rc = int(
        fn(
            int(ggml_w_type),
            w_u8.ctypes.data,
            int(expert_stride_bytes),
            int(num_experts),
            int(N),
            int(K),
            x.ctypes.data,
            int(x_n_expert),
            M,
            idx.ctypes.data,
            int(top_k),
            stride,
            out.ctypes.data,
        )
    )
    return (rc, out if rc == 1 else None)


def ggml_try_flash_attn_disk_kv_f32(
    slab_handle: int,
    pages_buf: np.ndarray | bytes | memoryview,
    num_pages: int,
    q_f32: np.ndarray,
    num_q_heads: int,
    num_kv_heads: int,
    num_q_tokens: int,
    head_dim: int,
    scale: float,
    *,
    page_q_mask: Optional[np.ndarray] = None,
    q_positions: Optional[np.ndarray] = None,
    max_bias: float = 0.0,
    logit_softcap: float = 0.0,
    causal: bool = True,
    out_layout: int = NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
    out_f32: Optional[np.ndarray] = None,
) -> tuple[int, Optional[np.ndarray], dict[str, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_flash_attn_disk_kv_f32", None) if lib is not None else None
    if fn is None or not slab_handle:
        return (0, None, {})
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    pg_u8 = np.frombuffer(pages_buf, dtype=np.uint8) if not isinstance(pages_buf, np.ndarray) else np.ascontiguousarray(pages_buf.view(np.uint8).ravel())
    mq = np.ascontiguousarray(page_q_mask, dtype=np.uint64).ravel() if page_q_mask is not None else None
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    shape = (int(num_q_heads), int(num_q_tokens), int(head_dim)) if out_layout == NEXUS_FA_OUT_LAYOUT_HQ_NQ_D else (int(num_q_tokens), int(num_q_heads), int(head_dim))
    out = out_f32 if (out_f32 is not None and out_f32.flags.c_contiguous and out_f32.dtype == np.float32) else np.empty(shape, dtype=np.float32)
    b_read = ctypes.c_uint64(0)
    crc_chk = ctypes.c_uint64(0)
    crc_fail = ctypes.c_uint64(0)
    rc = int(
        fn(
            ctypes.c_void_p(int(slab_handle)),
            pg_u8.ctypes.data,
            int(num_pages),
            mq.ctypes.data if mq is not None else 0,
            q.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            int(num_q_heads),
            int(num_kv_heads),
            int(num_q_tokens),
            int(head_dim),
            ctypes.c_float(scale),
            ctypes.c_float(max_bias),
            ctypes.c_float(logit_softcap),
            1 if causal else 0,
            int(out_layout),
            out.ctypes.data,
            ctypes.byref(b_read),
            ctypes.byref(crc_chk),
            ctypes.byref(crc_fail),
        )
    )
    meta = {
        "bytes_read": int(b_read.value),
        "crc_checks": int(crc_chk.value),
        "crc_fail_page": int(crc_fail.value),
    }
    return (rc, out if rc == 1 else None, meta)


def ggml_try_flash_attn_disk_mla_f32(
    slab_handle: int,
    pages_buf: np.ndarray | bytes | memoryview,
    num_pages: int,
    q_abs_f32: np.ndarray,
    num_q_heads: int,
    num_q_tokens: int,
    d_c: int,
    d_rope: int,
    scale: float,
    *,
    page_q_mask: Optional[np.ndarray] = None,
    q_positions: Optional[np.ndarray] = None,
    max_bias: float = 0.0,
    logit_softcap: float = 0.0,
    causal: bool = True,
    out_layout: int = NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
    out_lat_f32: Optional[np.ndarray] = None,
) -> tuple[int, Optional[np.ndarray], dict[str, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_flash_attn_disk_mla_f32", None) if lib is not None else None
    if fn is None or not slab_handle:
        return (0, None, {})
    q = np.ascontiguousarray(q_abs_f32, dtype=np.float32)
    pg_u8 = np.frombuffer(pages_buf, dtype=np.uint8) if not isinstance(pages_buf, np.ndarray) else np.ascontiguousarray(pages_buf.view(np.uint8).ravel())
    mq = np.ascontiguousarray(page_q_mask, dtype=np.uint64).ravel() if page_q_mask is not None else None
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    shape = (int(num_q_heads), int(num_q_tokens), int(d_c)) if out_layout == NEXUS_FA_OUT_LAYOUT_HQ_NQ_D else (int(num_q_tokens), int(num_q_heads), int(d_c))
    out = out_lat_f32 if (out_lat_f32 is not None and out_lat_f32.flags.c_contiguous and out_lat_f32.dtype == np.float32) else np.empty(shape, dtype=np.float32)
    b_read = ctypes.c_uint64(0)
    crc_chk = ctypes.c_uint64(0)
    crc_fail = ctypes.c_uint64(0)
    rc = int(
        fn(
            ctypes.c_void_p(int(slab_handle)),
            pg_u8.ctypes.data,
            int(num_pages),
            mq.ctypes.data if mq is not None else 0,
            q.ctypes.data,
            qp.ctypes.data if qp is not None else 0,
            int(num_q_heads),
            int(num_q_tokens),
            int(d_c),
            int(d_rope),
            ctypes.c_float(scale),
            ctypes.c_float(max_bias),
            ctypes.c_float(logit_softcap),
            1 if causal else 0,
            int(out_layout),
            out.ctypes.data,
            ctypes.byref(b_read),
            ctypes.byref(crc_chk),
            ctypes.byref(crc_fail),
        )
    )
    meta = {
        "bytes_read": int(b_read.value),
        "crc_checks": int(crc_chk.value),
        "crc_fail_page": int(crc_fail.value),
    }
    return (rc, out if rc == 1 else None, meta)


def ggml_try_flash_attn_paged_f32(
    q_f32: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    kv_dtype: int,
    *,
    k_scales_f16: Optional[np.ndarray] = None,
    v_scales_f16: Optional[np.ndarray] = None,
    is_fwht: bool = False,
    page_table: Optional[np.ndarray] = None,
    k_means: Optional[np.ndarray] = None,
    r_pages: Optional[np.ndarray] = None,
    k_mins: Optional[np.ndarray] = None,
    k_maxs: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    num_q_heads: int = 0,
    num_kv_heads: int = 0,
    num_q_tokens: int = 0,
    num_pages: int = 0,
    num_phys_pages: int = 0,
    page_size: int = 64,
    head_dim: int = 0,
    scale: float = 0.0,
    max_bias: float = 0.0,
    logit_softcap: float = 0.0,
    eps_mass: float = 0.0,
    q_positions: Optional[np.ndarray] = None,
    causal: bool = True,
    out_layout: int = NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
    out_f32: Optional[np.ndarray] = None,
) -> tuple[int, Optional[np.ndarray], int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_flash_attn_paged_f32", None) if lib is not None else None
    if fn is None:
        return (0, None, 0)
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    kp = np.ascontiguousarray(k_pool)
    vp = np.ascontiguousarray(v_pool)
    nh = int(num_q_heads or q.shape[0])
    nq = int(num_q_tokens or q.shape[1])
    hd = int(head_dim or q.shape[2])
    nkv = int(num_kv_heads or kp.shape[0])
    np_phys = int(num_phys_pages or kp.shape[1])
    np_log = int(num_pages or np_phys)
    sc = float(scale if scale > 0.0 else (1.0 / np.sqrt(float(max(1, hd)))))
    ks = np.ascontiguousarray(k_scales_f16, dtype=np.uint16) if k_scales_f16 is not None else None
    vs = np.ascontiguousarray(v_scales_f16, dtype=np.uint16) if v_scales_f16 is not None else None
    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    km = np.ascontiguousarray(k_means, dtype=np.float32) if k_means is not None else None
    rp = np.ascontiguousarray(r_pages, dtype=np.float32) if r_pages is not None else None
    kmn = np.ascontiguousarray(k_mins, dtype=np.float32) if k_mins is not None else None
    kmx = np.ascontiguousarray(k_maxs, dtype=np.float32) if k_maxs is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None
    shape = (nh, nq, hd) if out_layout == NEXUS_FA_OUT_LAYOUT_HQ_NQ_D else (nq, nh, hd)
    out = out_f32 if (out_f32 is not None and out_f32.flags.c_contiguous and out_f32.dtype == np.float32) else np.empty(shape, dtype=np.float32)
    kept = ctypes.c_uint64(0)
    rc = int(
        fn(
            q.ctypes.data,
            kp.ctypes.data,
            ks.ctypes.data if ks is not None else 0,
            vp.ctypes.data,
            vs.ctypes.data if vs is not None else 0,
            int(kv_dtype),
            1 if is_fwht else 0,
            pt.ctypes.data if pt is not None else 0,
            km.ctypes.data if km is not None else 0,
            rp.ctypes.data if rp is not None else 0,
            kmn.ctypes.data if kmn is not None else 0,
            kmx.ctypes.data if kmx is not None else 0,
            pl.ctypes.data if pl is not None else 0,
            nh, nkv, nq, np_log, np_phys, int(page_size), hd,
            ctypes.c_float(sc), ctypes.c_float(max_bias), ctypes.c_float(logit_softcap), ctypes.c_float(eps_mass),
            qp.ctypes.data if qp is not None else 0,
            1 if causal else 0, int(out_layout),
            out.ctypes.data, ctypes.byref(kept),
        )
    )
    return (rc, out if rc == 1 else None, int(kept.value))


def ngram_k4v_create(num_slots: int = 4096) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ngram_k4v_create", None) if lib is not None else None
    if fn is None:
        return 0
    return int(fn(int(num_slots)) or 0)


def ngram_k4v_free(handle: int) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_ngram_k4v_free"):
        lib.nexus_ngram_k4v_free(ctypes.c_void_p(int(handle)))


def ngram_k4v_reset(handle: int, clear_table: bool = True) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_ngram_k4v_reset"):
        lib.nexus_ngram_k4v_reset(ctypes.c_void_p(int(handle)), 1 if clear_table else 0)


def ngram_k4v_extend_one(handle: int, tok: int) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ngram_k4v_extend_one"):
        return -1
    return int(lib.nexus_ngram_k4v_extend_one(ctypes.c_void_p(int(handle)), int(tok)))


def ngram_k4v_extend_batch(handle: int, toks: Sequence[int] | np.ndarray) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ngram_k4v_extend_batch"):
        return -1
    arr = np.ascontiguousarray(toks, dtype=np.int64).ravel()
    if arr.size == 0:
        return 0
    return int(lib.nexus_ngram_k4v_extend_batch(ctypes.c_void_p(int(handle)), arr.ctypes.data, int(arr.size)))


def ngram_k4v_lookup_top4(handle: int, key4_or_none: Optional[Sequence[int]] = None) -> Optional[dict]:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ngram_k4v_lookup_top4"):
        return None
    k_ptr = 0
    k_arr = None
    if key4_or_none is not None:
        if len(key4_or_none) != 4:
            return None
        k_arr = np.ascontiguousarray(key4_or_none, dtype=np.int32).ravel()
        k_ptr = k_arr.ctypes.data
    top4 = NexusNgramK4VTop4C()
    rc = int(lib.nexus_ngram_k4v_lookup_top4(ctypes.c_void_p(int(handle)), k_ptr, ctypes.byref(top4)))
    if rc != 1 or int(top4.used) == 0:
        return None
    u = int(top4.used)
    return {
        "tokens": [int(top4.tokens[i]) for i in range(u)],
        "counts": [int(top4.counts[i]) for i in range(u)],
        "recency": [int(top4.recency[i]) for i in range(u)],
        "total_cnt": int(top4.total_cnt),
        "used": u,
    }


def ngram_k4v_propose(
    handle: int,
    suffix_or_none: Optional[Sequence[int]] = None,
    max_len: int = 8,
    min_count: int = 1,
    min_conf: float = 0.0,
) -> list[int]:
    lib = load_core_lib()
    ml = max(0, int(max_len))
    if not handle or ml == 0 or lib is None or not hasattr(lib, "nexus_ngram_k4v_propose"):
        return []
    s_arr = np.ascontiguousarray(suffix_or_none, dtype=np.int64).ravel() if (suffix_or_none is not None and len(suffix_or_none) > 0) else None
    out_arr = np.empty(ml, dtype=np.int64)
    out_len = ctypes.c_uint32(0)
    rc = int(
        lib.nexus_ngram_k4v_propose(
            ctypes.c_void_p(int(handle)),
            s_arr.ctypes.data if s_arr is not None else 0,
            int(s_arr.size) if s_arr is not None else 0,
            ml,
            max(1, int(min_count)),
            ctypes.c_float(min_conf),
            out_arr.ctypes.data,
            ctypes.byref(out_len),
        )
    )
    if rc < 0:
        return []
    return out_arr[: max(0, min(ml, int(out_len.value)))].tolist()


def ngram_k4v_stats(handle: int) -> dict:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ngram_k4v_stats"):
        return {}
    st = NexusNgramK4VStatsC()
    lib.nexus_ngram_k4v_stats(ctypes.c_void_p(int(handle)), ctypes.byref(st))
    return {
        "num_slots": int(st.num_slots),
        "slots_used": int(st.slots_used),
        "table_bytes": int(st.table_bytes),
        "updates": int(st.updates),
        "lookups": int(st.lookups),
        "hits": int(st.hits),
        "evictions": int(st.evictions),
    }


def _to_ssm_cfg_c(cfg) -> NexusSsmSpecConfigC:
    if isinstance(cfg, NexusSsmSpecConfigC):
        return cfg
    return NexusSsmSpecConfigC(
        num_layers=int(cfg.num_layers),
        num_heads=int(cfg.num_heads),
        d_k=int(cfg.d_k),
        d_v=int(cfg.d_v),
        conv_dim=int(getattr(cfg, "conv_dim", 0)),
        conv_width=int(getattr(cfg, "conv_width", 0)),
        max_draft_k=int(getattr(cfg, "max_draft_k", 8)),
        alpha_is_vector=1 if getattr(cfg, "alpha_is_vector", False) else 0,
        mode=int(getattr(cfg, "mode", NEXUS_SSM_MODE_HYBRID_EXACT)),
        alpha_min=float(getattr(cfg, "alpha_min", 0.25)),
        prod_alpha_min=float(getattr(cfg, "prod_alpha_min", 0.10)),
        cow_budget_bytes=int(getattr(cfg, "cow_budget_bytes", 16 * 1024 * 1024)),
    )


def ssm_spec_create(cfg) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ssm_spec_create", None) if lib is not None else None
    if fn is None:
        return 0
    cc = _to_ssm_cfg_c(cfg)
    return int(fn(ctypes.byref(cc)) or 0)


def ssm_spec_free(handle: int) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_ssm_spec_free"):
        lib.nexus_ssm_spec_free(ctypes.c_void_p(int(handle)))


def ssm_spec_begin_wave(handle: int) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_begin_wave"):
        return -1
    return int(lib.nexus_ssm_spec_begin_wave(ctypes.c_void_p(int(handle))))


def ssm_spec_step_rank1_f32(
    handle: int,
    layer_idx: int,
    state_h_dk_dv: np.ndarray,
    alpha_or_vec: np.ndarray,
    k_h_dk: np.ndarray,
    w_h_dv: np.ndarray,
    conv_state_or_null: Optional[np.ndarray] = None,
    conv_in_or_null: Optional[np.ndarray] = None,
) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_step_rank1_f32"):
        return -1
    st = state_h_dk_dv if (state_h_dk_dv.flags.c_contiguous and state_h_dk_dv.dtype == np.float32) else np.ascontiguousarray(state_h_dk_dv, dtype=np.float32)
    a = np.ascontiguousarray(alpha_or_vec, dtype=np.float32)
    k = np.ascontiguousarray(k_h_dk, dtype=np.float32)
    w = np.ascontiguousarray(w_h_dv, dtype=np.float32)
    cs = conv_state_or_null if (conv_state_or_null is not None and conv_state_or_null.flags.c_contiguous and conv_state_or_null.dtype == np.float32) else (np.ascontiguousarray(conv_state_or_null, dtype=np.float32) if conv_state_or_null is not None else None)
    ci = np.ascontiguousarray(conv_in_or_null, dtype=np.float32) if conv_in_or_null is not None else None
    rc = int(
        lib.nexus_ssm_spec_step_rank1_f32(
            ctypes.c_void_p(int(handle)), int(layer_idx), st.ctypes.data,
            a.ctypes.data, k.ctypes.data, w.ctypes.data,
            cs.ctypes.data if cs is not None else 0,
            ci.ctypes.data if ci is not None else 0,
        )
    )
    if st is not state_h_dk_dv:
        state_h_dk_dv[:] = st
    if cs is not None and cs is not conv_state_or_null:
        conv_state_or_null[:] = cs
    return rc


def ssm_spec_step_deltanet_f32(
    handle: int,
    layer_idx: int,
    state_h_dk_dv: np.ndarray,
    alpha_or_vec: np.ndarray,
    beta_h: np.ndarray,
    k_h_dk: np.ndarray,
    v_h_dv: np.ndarray,
    conv_state_or_null: Optional[np.ndarray] = None,
    conv_in_or_null: Optional[np.ndarray] = None,
    out_w_h_dv_or_null: Optional[np.ndarray] = None,
) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_step_deltanet_f32"):
        return -1
    st = state_h_dk_dv if (state_h_dk_dv.flags.c_contiguous and state_h_dk_dv.dtype == np.float32) else np.ascontiguousarray(state_h_dk_dv, dtype=np.float32)
    a = np.ascontiguousarray(alpha_or_vec, dtype=np.float32)
    b = np.ascontiguousarray(beta_h, dtype=np.float32)
    k = np.ascontiguousarray(k_h_dk, dtype=np.float32)
    v = np.ascontiguousarray(v_h_dv, dtype=np.float32)
    cs = conv_state_or_null if (conv_state_or_null is not None and conv_state_or_null.flags.c_contiguous and conv_state_or_null.dtype == np.float32) else (np.ascontiguousarray(conv_state_or_null, dtype=np.float32) if conv_state_or_null is not None else None)
    ci = np.ascontiguousarray(conv_in_or_null, dtype=np.float32) if conv_in_or_null is not None else None
    ow = out_w_h_dv_or_null if (out_w_h_dv_or_null is not None and out_w_h_dv_or_null.flags.c_contiguous and out_w_h_dv_or_null.dtype == np.float32) else (np.ascontiguousarray(out_w_h_dv_or_null, dtype=np.float32) if out_w_h_dv_or_null is not None else None)
    rc = int(
        lib.nexus_ssm_spec_step_deltanet_f32(
            ctypes.c_void_p(int(handle)), int(layer_idx), st.ctypes.data,
            a.ctypes.data, b.ctypes.data, k.ctypes.data, v.ctypes.data,
            cs.ctypes.data if cs is not None else 0,
            ci.ctypes.data if ci is not None else 0,
            ow.ctypes.data if ow is not None else 0,
        )
    )
    if st is not state_h_dk_dv:
        state_h_dk_dv[:] = st
    if cs is not None and cs is not conv_state_or_null:
        conv_state_or_null[:] = cs
    if ow is not None and ow is not out_w_h_dv_or_null:
        out_w_h_dv_or_null[:] = ow
    return rc


def ssm_spec_rollback_layer_f32(
    handle: int,
    layer_idx: int,
    target_step: int,
    state_h_dk_dv: np.ndarray,
    conv_state_or_null: Optional[np.ndarray] = None,
) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_rollback_layer_f32"):
        return -1
    st = state_h_dk_dv if (state_h_dk_dv.flags.c_contiguous and state_h_dk_dv.dtype == np.float32) else np.ascontiguousarray(state_h_dk_dv, dtype=np.float32)
    cs = conv_state_or_null if (conv_state_or_null is not None and conv_state_or_null.flags.c_contiguous and conv_state_or_null.dtype == np.float32) else (np.ascontiguousarray(conv_state_or_null, dtype=np.float32) if conv_state_or_null is not None else None)
    rc = int(
        lib.nexus_ssm_spec_rollback_layer_f32(
            ctypes.c_void_p(int(handle)), int(layer_idx), int(target_step),
            st.ctypes.data, cs.ctypes.data if cs is not None else 0,
        )
    )
    if st is not state_h_dk_dv:
        state_h_dk_dv[:] = st
    if cs is not None and cs is not conv_state_or_null:
        conv_state_or_null[:] = cs
    return rc


def ssm_spec_commit(handle: int, accepted_steps: int) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_commit"):
        return -1
    return int(lib.nexus_ssm_spec_commit(ctypes.c_void_p(int(handle)), int(accepted_steps)))


def ssm_spec_stats(handle: int) -> dict:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_ssm_spec_stats"):
        return {}
    st = NexusSsmSpecStatsC()
    lib.nexus_ssm_spec_stats(ctypes.c_void_p(int(handle)), ctypes.byref(st))
    return {
        "full_state_bytes": int(st.full_state_bytes),
        "delta_log_bytes": int(st.delta_log_bytes),
        "cow_bytes_used": int(st.cow_bytes_used),
        "cow_bytes_peak": int(st.cow_bytes_peak),
        "waves_total": int(st.waves_total),
        "inv_head_rollbacks": int(st.inv_head_rollbacks),
        "cow_head_rollbacks": int(st.cow_head_rollbacks),
        "replay_head_rollbacks": int(st.replay_head_rollbacks),
        "zero_copy_commits": int(st.zero_copy_commits),
        "max_cond_amp": float(st.max_cond_amp),
        "mem_reduction_ratio": float(st.mem_reduction_ratio),
    }


def _to_router_cfg_c(cfg) -> NexusSpecRouterConfigC:
    if isinstance(cfg, NexusSpecRouterConfigC):
        return cfg
    return NexusSpecRouterConfigC(
        hw_tier=int(getattr(cfg, "hw_tier", NEXUS_HW_TIER_AUTO)),
        arch_class=int(getattr(cfg, "arch_class", NEXUS_ARCH_DENSE)),
        has_mtp_or_self_drafter=1 if getattr(cfg, "has_mtp_or_self_drafter", False) else 0,
        ssm_state_bytes=int(getattr(cfg, "ssm_state_bytes", 0)),
        max_draft_k=int(getattr(cfg, "max_draft_k", 8)),
        min_net_speedup=float(getattr(cfg, "min_net_speedup", 1.04)),
        ema_decay=float(getattr(cfg, "ema_decay", 0.75)),
        canary_base_cooldown=int(getattr(cfg, "canary_base_cooldown", 32)),
        canary_max_cooldown=int(getattr(cfg, "canary_max_cooldown", 512)),
    )


def spec_router_create(cfg) -> int:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_spec_router_create", None) if lib is not None else None
    if fn is None:
        return 0
    cc = _to_router_cfg_c(cfg)
    return int(fn(ctypes.byref(cc)) or 0)


def spec_router_free(handle: int) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_spec_router_free"):
        lib.nexus_spec_router_free(ctypes.c_void_p(int(handle)))


def spec_router_reset(handle: int, keep_calibration: bool = True) -> None:
    lib = load_core_lib()
    if handle and lib is not None and hasattr(lib, "nexus_spec_router_reset"):
        lib.nexus_spec_router_reset(ctypes.c_void_p(int(handle)), 1 if keep_calibration else 0)


def spec_router_decide(handle: int, remaining_tokens: int) -> dict:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_spec_router_decide"):
        return {}
    dec = NexusSpecRouterDecisionC()
    rc = int(lib.nexus_spec_router_decide(ctypes.c_void_p(int(handle)), int(remaining_tokens), ctypes.byref(dec)))
    if rc < 0:
        return {}
    return {
        "strategy": int(dec.strategy),
        "recommended_k": int(dec.recommended_k),
        "regime": int(dec.regime),
        "is_probe": int(dec.is_probe) != 0,
        "expected_speedup": float(dec.expected_speedup),
        "ema_t_ar_m1_ms": float(dec.ema_t_ar_m1_ms),
        "ema_accept_len": float(dec.ema_accept_len),
    }


def spec_router_observe(
    handle: int,
    strategy: int,
    draft_k: int,
    accepted_k: int,
    emitted_tokens: int,
    t_draft_ms: float,
    t_verify_ms: float,
    t_rollback_ms: float = 0.0,
) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_spec_router_observe"):
        return -1
    return int(
        lib.nexus_spec_router_observe(
            ctypes.c_void_p(int(handle)),
            int(strategy),
            int(draft_k),
            int(accepted_k),
            int(emitted_tokens),
            ctypes.c_float(t_draft_ms),
            ctypes.c_float(t_verify_ms),
            ctypes.c_float(t_rollback_ms),
        )
    )


def spec_router_telemetry(handle: int) -> dict:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_spec_router_telemetry"):
        return {}
    tel = NexusSpecRouterTelemetryC()
    lib.nexus_spec_router_telemetry(ctypes.c_void_p(int(handle)), ctypes.byref(tel))
    return {
        "arms": [
            {
                "ema_t_draft_ms": float(tel.arms[i].ema_t_draft_ms),
                "ema_t_verify_ms": float(tel.arms[i].ema_t_verify_ms),
                "ema_t_rollback_ms": float(tel.arms[i].ema_t_rollback_ms),
                "ema_accept_len": float(tel.arms[i].ema_accept_len),
                "net_speedup": float(tel.arms[i].net_speedup),
                "pulls": int(tel.arms[i].pulls),
                "blacklisted": int(tel.arms[i].blacklisted),
            }
            for i in range(4)
        ],
        "active_strategy": int(tel.active_strategy),
        "detected_hw_tier": int(tel.detected_hw_tier),
        "ema_t_ar_m1_ms": float(tel.ema_t_ar_m1_ms),
        "demotions": int(tel.demotions),
        "promotions": int(tel.promotions),
        "bypass_steps": int(tel.bypass_steps),
    }


def prefix_slot_encode_state(
    src: bytes | bytearray | memoryview | np.ndarray,
    *,
    min_gain_pct: int = 5,
    allow_nxar_v9: bool = True,
) -> tuple[bytes, int, int]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_prefix_slot_encode_state", None) if lib is not None else None
    if fn is None:
        raise RuntimeError("nexus_prefix_slot_encode_state unavailable")
    s_u8 = np.frombuffer(src, dtype=np.uint8) if not isinstance(src, np.ndarray) else np.ascontiguousarray(src.view(np.uint8).ravel())
    cap = max(256, int(s_u8.size) + 4096)
    dst = np.empty(cap, dtype=np.uint8)
    cid = ctypes.c_uint8(0)
    crc = ctypes.c_uint32(0)
    n = int(
        fn(
            s_u8.ctypes.data, int(s_u8.size), int(min_gain_pct), 1 if allow_nxar_v9 else 0,
            dst.ctypes.data, cap, ctypes.byref(cid), ctypes.byref(crc),
        )
    )
    if n < 0:
        raise RuntimeError(f"nexus_prefix_slot_encode_state failed rc={n}")
    return (dst[:n].tobytes(), int(cid.value), int(crc.value))


def prefix_slot_decode_state(
    src: bytes | bytearray | memoryview | np.ndarray,
    codec_id: int,
    expected_raw_crc32: int,
    dst_cap: int,
    *,
    verify_crc: bool = True,
) -> tuple[int, Optional[bytes]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_prefix_slot_decode_state", None) if lib is not None else None
    if fn is None:
        return (-4, None)
    s_u8 = np.frombuffer(src, dtype=np.uint8) if not isinstance(src, np.ndarray) else np.ascontiguousarray(src.view(np.uint8).ravel())
    dst = np.empty(int(dst_cap), dtype=np.uint8)
    out_b = ctypes.c_uint64(0)
    rc = int(
        fn(
            s_u8.ctypes.data, int(s_u8.size), int(codec_id), int(expected_raw_crc32) & 0xFFFFFFFF,
            1 if verify_crc else 0, dst.ctypes.data, int(dst_cap), ctypes.byref(out_b),
        )
    )
    if rc != 0:
        return (rc, None)
    return (0, dst[: int(out_b.value)].tobytes())


def prefix_chain_blake2b128(
    root_hash: bytes,
    token_ids: Sequence[int] | np.ndarray,
    page_size: int,
) -> Optional[np.ndarray]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_prefix_chain_blake2b128", None) if lib is not None else None
    if fn is None or len(root_hash) != 16:
        return None
    rh = np.frombuffer(root_hash, dtype=np.uint8)
    toks = np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
    ps = max(1, int(page_size))
    n_blk = 0 if toks.size == 0 else (int(toks.size) + ps - 1) // ps
    if n_blk == 0:
        return np.empty((0, 16), dtype=np.uint8)
    out = np.empty((n_blk, 16), dtype=np.uint8)
    out_n = ctypes.c_uint32(0)
    rc = int(fn(rh.ctypes.data, toks.ctypes.data, int(toks.size), int(page_size), out.ctypes.data, ctypes.byref(out_n)))
    if rc != 0:
        return None
    return out[: int(out_n.value)]


def kv_superblock_build_f32(
    page_k_means: np.ndarray,
    page_r_eff: np.ndarray,
    page_k_mins: np.ndarray,
    page_k_maxs: np.ndarray,
    page_lens: np.ndarray,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_kv_superblock_build_f32", None) if lib is not None else None
    if fn is None:
        return None
    km = np.ascontiguousarray(page_k_means, dtype=np.float32)
    re = np.ascontiguousarray(page_r_eff, dtype=np.float32).ravel()
    mn = np.ascontiguousarray(page_k_mins, dtype=np.float32)
    mx = np.ascontiguousarray(page_k_maxs, dtype=np.float32)
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    n_pages, hd = int(km.shape[0]), int(km.shape[1])
    num_sb = (n_pages + 63) // 64
    sb_km = np.empty((num_sb, hd), dtype=np.float32)
    sb_re = np.empty((num_sb,), dtype=np.float32)
    sb_mn = np.empty((num_sb, hd), dtype=np.float32)
    sb_mx = np.empty((num_sb, hd), dtype=np.float32)
    sb_rk = np.empty((num_sb, hd), dtype=np.float32)
    sb_tok = np.empty((num_sb,), dtype=np.uint32)
    sb_rl = np.empty((num_sb,), dtype=np.uint32)
    rc = int(
        fn(
            km.ctypes.data, re.ctypes.data, mn.ctypes.data, mx.ctypes.data, pl.ctypes.data,
            n_pages, hd,
            sb_km.ctypes.data, sb_re.ctypes.data, sb_mn.ctypes.data, sb_mx.ctypes.data,
            sb_rk.ctypes.data, sb_tok.ctypes.data, sb_rl.ctypes.data,
        )
    )
    if rc != 0:
        return None
    return (sb_km, sb_re, sb_mn, sb_mx, sb_rk, sb_tok, sb_rl)


def attn_cert_prune_hierarchical_f32(
    q_f32: np.ndarray,
    sb_k_means: np.ndarray,
    sb_r_eff: np.ndarray,
    sb_k_mins: np.ndarray,
    sb_k_maxs: np.ndarray,
    sb_rep_k_or_null: Optional[np.ndarray],
    sb_tokens: np.ndarray,
    sb_rep_lens_or_null: Optional[np.ndarray],
    num_sb: int,
    sb_size: int,
    page_k_means: np.ndarray,
    page_r_eff: np.ndarray,
    page_k_mins: np.ndarray,
    page_k_maxs: np.ndarray,
    page_lens: np.ndarray,
    num_pages: int,
    page_vec_stride: int,
    page_scalar_stride: int,
    head_dim: int,
    page_size: int,
    inv_sqrt_d: float,
    eps_mass: float,
) -> Optional[tuple[np.ndarray, int]]:
    lib = load_core_lib()
    fn = getattr(lib, "nexus_attn_cert_prune_hierarchical_f32", None) if lib is not None else None
    if fn is None or num_pages <= 0:
        return None
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    sb_km = np.ascontiguousarray(sb_k_means, dtype=np.float32)
    sb_re = np.ascontiguousarray(sb_r_eff, dtype=np.float32).ravel()
    sb_mn = np.ascontiguousarray(sb_k_mins, dtype=np.float32)
    sb_mx = np.ascontiguousarray(sb_k_maxs, dtype=np.float32)
    sb_rk = np.ascontiguousarray(sb_rep_k_or_null, dtype=np.float32) if sb_rep_k_or_null is not None else None
    sb_tk = np.ascontiguousarray(sb_tokens, dtype=np.uint32).ravel()
    sb_rl = np.ascontiguousarray(sb_rep_lens_or_null, dtype=np.uint32).ravel() if sb_rep_lens_or_null is not None else None
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel()
    out_keep = np.empty(int(num_pages), dtype=np.uint32)
    sb_kept = ctypes.c_uint32(0)
    rc = int(
        fn(
            q.ctypes.data,
            sb_km.ctypes.data, sb_re.ctypes.data, sb_mn.ctypes.data, sb_mx.ctypes.data,
            sb_rk.ctypes.data if sb_rk is not None else 0,
            sb_tk.ctypes.data,
            sb_rl.ctypes.data if sb_rl is not None else 0,
            int(num_sb), int(sb_size),
            page_k_means.ctypes.data, page_r_eff.ctypes.data, page_k_mins.ctypes.data, page_k_maxs.ctypes.data,
            pl.ctypes.data, int(num_pages), int(page_vec_stride), int(page_scalar_stride),
            int(head_dim), int(page_size),
            ctypes.c_float(inv_sqrt_d), ctypes.c_float(eps_mass),
            out_keep.ctypes.data, ctypes.byref(sb_kept),
        )
    )
    if rc < 0:
        return None
    return (out_keep[:rc], int(sb_kept.value))


def sam_len(handle: int) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_sam_len"):
        return 0
    return int(lib.nexus_sam_len(int(handle)))


def sam_rollovers(handle: int) -> int:
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_sam_rollovers"):
        return 0
    return int(lib.nexus_sam_rollovers(int(handle)))


def sam_get_tail(handle: int, max_count: int = 3) -> list[int]:
    lib = load_core_lib()
    mc = max(0, int(max_count))
    if not handle or mc == 0 or lib is None or not hasattr(lib, "nexus_sam_get_tail"):
        return []
    out_arr = np.empty(mc, dtype=np.int64)
    n = int(lib.nexus_sam_get_tail(int(handle), out_arr.ctypes.data, mc))
    return out_arr[: max(0, min(mc, n))].tolist()


def vault_compact_slab(
    vault_dir: str | os.PathLike[str],
    entries_buf: bytes | bytearray | memoryview | np.ndarray,
    num_entries: int,
    flags: int = NEXUS_COMPACT_FLAG_VERIFY_CRC | NEXUS_COMPACT_FLAG_COMMIT,
) -> tuple[int, Optional[np.ndarray], Optional[dict[str, int]]]:
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_vault_compact_slab"):
        return (-4, None, None)
    e_buf = _as_readonly_u8(entries_buf)
    n = int(num_entries)
    if e_buf.size < n * ctypes.sizeof(NexusVaultLiveEntryC):
        raise ValueError("entries buffer too small for NexusVaultLiveEntryC array")
    new_offsets = np.empty(n, dtype=np.uint64)
    stats = NexusVaultCompactStatsC()
    rc = int(
        lib.nexus_vault_compact_slab(
            os.fspath(vault_dir).encode("utf-8"),
            e_buf.ctypes.data if n > 0 else 0,
            n,
            int(flags),
            new_offsets.ctypes.data if n > 0 else 0,
            ctypes.byref(stats),
        )
    )
    info = {
        "old_slab_bytes": int(stats.old_slab_bytes),
        "new_slab_bytes": int(stats.new_slab_bytes),
        "new_wal_bytes": int(stats.new_wal_bytes),
        "reclaimed_bytes": int(stats.reclaimed_bytes),
        "dedup_frames": int(stats.dedup_frames),
        "wal_crc32": int(stats.wal_crc32),
        "fail_page_id": int(stats.fail_page_id),
    }
    return (rc, new_offsets if rc == 0 else None, info)


def disk_kv_attend64_f32(
    handle: Optional[int],
    page_descs_bytes_or_array: bytes | bytearray | memoryview | np.ndarray | Sequence[NexusDiskPageDesc64C],
    q_f32: np.ndarray,
    q_positions_or_none: Optional[np.ndarray | Sequence[int]],
    num_q_heads: int,
    num_kv_heads: int,
    num_q_tokens: int,
    head_dim: int,
    inv_sqrt_d: float,
    causal: bool = False,
) -> tuple[int, Optional[np.ndarray], int, int, int]:
    """Run native O(1)-RAM 64-bit start_tok disk-KV streaming FlashAttention-2."""
    lib = load_core_lib()
    if not handle or lib is None or not hasattr(lib, "nexus_disk_kv_attend64_f32"):
        return (-4, None, 0, 0, 0)
    desc_size = ctypes.sizeof(NexusDiskPageDesc64C)
    if isinstance(page_descs_bytes_or_array, (bytes, bytearray, memoryview)):
        p_buf = np.frombuffer(page_descs_bytes_or_array, dtype=np.uint8)
        if p_buf.size % desc_size != 0:
            raise ValueError(f"page_descs64 byte length {p_buf.size} not divisible by {desc_size}")
        num_pages = int(p_buf.size // desc_size)
        p_ptr = p_buf.ctypes.data if num_pages > 0 else 0
    elif isinstance(page_descs_bytes_or_array, np.ndarray):
        p_buf = np.ascontiguousarray(page_descs_bytes_or_array).view(np.uint8).ravel()
        if p_buf.size % desc_size != 0:
            raise ValueError(f"page_descs64 byte length {p_buf.size} not divisible by {desc_size}")
        num_pages = int(p_buf.size // desc_size)
        p_ptr = p_buf.ctypes.data if num_pages > 0 else 0
    elif isinstance(page_descs_bytes_or_array, ctypes.Array):
        num_pages = int(len(page_descs_bytes_or_array))
        p_buf = None
        p_ptr = ctypes.addressof(page_descs_bytes_or_array) if num_pages > 0 else 0
    else:
        seq = list(page_descs_bytes_or_array)
        num_pages = len(seq)
        if num_pages > 0:
            arr_c = (NexusDiskPageDesc64C * num_pages)(*seq)
            p_buf = arr_c
            p_ptr = ctypes.addressof(arr_c)
        else:
            p_buf = None
            p_ptr = 0
    hq, hkv, qt, hd = int(num_q_heads), int(num_kv_heads), int(num_q_tokens), int(head_dim)
    if num_pages == 0:
        return (0, np.zeros((hq, qt, hd), dtype=np.float32), 0, 0, 0)
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    q_pos = (
        np.ascontiguousarray(q_positions_or_none, dtype=np.int64).ravel()
        if q_positions_or_none is not None
        else None
    )
    out = np.empty((hq, qt, hd), dtype=np.float32)
    bytes_read = ctypes.c_uint64(0)
    crc_checks = ctypes.c_uint64(0)
    fail_page = ctypes.c_uint64(0)
    rc = int(
        lib.nexus_disk_kv_attend64_f32(
            int(handle),
            p_ptr,
            num_pages,
            q.ctypes.data,
            q_pos.ctypes.data if q_pos is not None and q_pos.size > 0 else 0,
            hq,
            hkv,
            qt,
            hd,
            ctypes.c_float(float(inv_sqrt_d)),
            1 if causal else 0,
            out.ctypes.data,
            ctypes.byref(bytes_read),
            ctypes.byref(crc_checks),
            ctypes.byref(fail_page),
        )
    )
    del p_buf
    if rc != 0:
        return (rc, None, int(bytes_read.value), int(crc_checks.value), int(fail_page.value))
    return (0, out, int(bytes_read.value), int(crc_checks.value), 0)


def zexp_compact_attend_page_bf16_f32_u64(
    payload: bytes | bytearray | memoryview | np.ndarray,
    q_scaled_f32: np.ndarray,
    q_positions_or_none: Optional[np.ndarray | Sequence[int]],
    num_q_heads: int,
    num_kv_heads: int,
    num_q_tokens: int,
    page_tokens: int,
    start_tok: int,
    head_dim: int,
    causal: bool,
    io_m: np.ndarray,
    io_l: np.ndarray,
    io_o: np.ndarray,
) -> int:
    lib = load_core_lib()
    if lib is None or not hasattr(lib, "nexus_zexp_compact_attend_page_bf16_f32_u64"):
        return -4
    p_buf = _as_readonly_u8(payload)
    q = np.ascontiguousarray(q_scaled_f32, dtype=np.float32)
    q_pos = (
        np.ascontiguousarray(q_positions_or_none, dtype=np.int64).ravel()
        if q_positions_or_none is not None
        else None
    )
    return int(
        lib.nexus_zexp_compact_attend_page_bf16_f32_u64(
            p_buf.ctypes.data,
            int(p_buf.size),
            q.ctypes.data,
            q_pos.ctypes.data if q_pos is not None and q_pos.size > 0 else 0,
            int(num_q_heads),
            int(num_kv_heads),
            int(num_q_tokens),
            int(page_tokens),
            int(start_tok),
            int(head_dim),
            1 if causal else 0,
            io_m.ctypes.data,
            io_l.ctypes.data,
            io_o.ctypes.data,
        )
    )


# ---------------------------------------------------------------------------
# Cloud / Multi-Tier Handle Wrapper (`nexus_cloud`)
# ---------------------------------------------------------------------------
class NexusCloudHandle:
    """Wrapper over `nexus_cloud` C-ABI; gracefully handles optional symbols."""

    def __init__(
        self,
        endpoints: Iterable[str] | str | None = None,
        timeout_ms: int = 5000,
        lib_path: Optional[str] = None,
    ) -> None:
        lib = load_cloud_lib(lib_path=lib_path)
        if lib is None or not hasattr(lib, "nexus_cloud_create"):
            raise RuntimeError("nexus_cloud shared library is not available")
        self._lib = lib
        if endpoints is None:
            csv = os.environ.get("NEXUS_CLOUD_ENDPOINTS", "").strip()
        elif isinstance(endpoints, str):
            csv = endpoints.strip()
        else:
            csv = ",".join(str(e).strip() for e in endpoints if str(e).strip())
        if not csv:
            csv = "cpu://avx2:1"
        self._handle = lib.nexus_cloud_create(csv.encode("utf-8"), int(timeout_ms))
        if not self._handle:
            raise RuntimeError(f"nexus_cloud_create failed for endpoints: {csv!r}")
        self._fn_linear_f32 = getattr(lib, "nexus_cloud_linear_f32", None) or getattr(
            lib, "nexus_cloud_linear_bf16", None
        )
        self._fn_linear_quant_f32 = getattr(lib, "nexus_cloud_linear_quant_f32", None)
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
        fn = self._fn_linear_f32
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
        fn = self._fn_linear_quant_f32
        if fn is None:
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_cloud_linear_quant_f32")
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(cols))
        M = int(x2.shape[0])
        y = np.empty((M, int(rows)), dtype=np.float32)
        ok = fn(
            self._handle, int(tensor_id), x2.ctypes.data, y.ctypes.data, M, int(rows), int(cols)
        )
        if not ok:
            raise RuntimeError(f"nexus_cloud_linear_quant_f32 failed tid={tensor_id} qtype={qtype}")
        return y.reshape(*orig_shape[:-1], int(rows))

    def linear_quant_bf16io(
        self,
        tensor_id: int,
        qtype: int,
        x_bf16_u16: np.ndarray,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        """Execute quantized linear projection (Q4_0=2 / Q8_0=8) with BF16 host IO."""
        if not hasattr(self._lib, "nexus_cloud_linear_quant_bf16io"):
            raise NotImplementedError("Loaded nexus_cloud library does not export nexus_cloud_linear_quant_bf16io")
        x = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(cols))
        M = int(x2.shape[0])
        y = np.empty((M, int(rows)), dtype=np.uint16)
        ok = self._lib.nexus_cloud_linear_quant_bf16io(
            self._handle,
            int(tensor_id),
            int(qtype),
            x2.ctypes.data,
            y.ctypes.data,
            M,
            int(rows),
            int(cols),
        )
        if not ok:
            raise RuntimeError(f"nexus_cloud_linear_quant_bf16io failed tid={tensor_id} qtype={qtype}")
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

    def upload_f32_buf(self, arr: np.ndarray) -> int:
        """Upload a contiguous float32 array to device memory and return its buffer ID."""
        if not hasattr(self._lib, "nexus_gpu_create_buf"):
            raise RuntimeError("nexus_gpu_create_buf is unavailable")
        a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        bid = int(self._lib.nexus_gpu_create_buf(self._handle, int(a.size), a.ctypes.data))
        if bid == 0:
            raise RuntimeError("nexus_gpu_create_buf failed")
        return bid

    def free_f32_buf(self, buf_id: int) -> None:
        """Release a device float32 buffer created via `upload_f32_buf`."""
        if buf_id and hasattr(self._lib, "nexus_gpu_destroy_buf"):
            self._lib.nexus_gpu_destroy_buf(self._handle, int(buf_id))

    def ffn_chain_quant_f32(
        self,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Execute N chained quantized FFN layers with a single host<->device upload/download."""
        n_layers = len(gate_tids)
        if n_layers == 0 or len(up_tids) != n_layers or len(down_tids) != n_layers or len(rms_weights) != n_layers:
            raise ValueError("gate_tids, up_tids, down_tids, and rms_weights must be non-empty and equal length")
        if d_norm_w_bufs is not None and len(d_norm_w_bufs) != n_layers:
            raise ValueError("d_norm_w_bufs length must match gate_tids")
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        if (
            hasattr(self._lib, "nexus_gpu_ffn_chain_quant_f32")
            and (
                d_norm_w_bufs is not None
                or (hasattr(self._lib, "nexus_gpu_create_buf") and hasattr(self._lib, "nexus_gpu_destroy_buf"))
            )
        ):
            temp_bufs: list[int] = []
            try:
                if d_norm_w_bufs is not None:
                    norm_arr = np.ascontiguousarray(d_norm_w_bufs, dtype=np.uint64)
                else:
                    norm_arr = np.zeros(n_layers, dtype=np.uint64)
                    for i, rw in enumerate(rms_weights):
                        if rw is not None:
                            bid = self.upload_f32_buf(rw)
                            temp_bufs.append(bid)
                            norm_arr[i] = bid
                gate_arr = np.ascontiguousarray(gate_tids, dtype=np.uint64)
                up_arr = np.ascontiguousarray(up_tids, dtype=np.uint64)
                down_arr = np.ascontiguousarray(down_tids, dtype=np.uint64)
                y = np.empty((M, int(hidden_dim)), dtype=np.float32)
                rc = int(
                    self._lib.nexus_gpu_ffn_chain_quant_f32(
                        self._handle,
                        n_layers,
                        norm_arr.ctypes.data,
                        gate_arr.ctypes.data,
                        up_arr.ctypes.data,
                        down_arr.ctypes.data,
                        x2.ctypes.data,
                        y.ctypes.data,
                        M,
                        int(hidden_dim),
                        int(inter_dim),
                        ctypes.c_float(eps),
                    )
                )
                if rc < 0:
                    raise RuntimeError(f"nexus_gpu_ffn_chain_quant_f32 failed rc={rc}")
                return y.reshape(*orig_shape[:-1], int(hidden_dim))
            finally:
                for bid in temp_bufs:
                    self.free_f32_buf(bid)
        cur = x2
        for i in range(n_layers):
            cur = self.ffn_block_quant_f32(
                gate_tids[i], up_tids[i], down_tids[i], rms_weights[i], cur, hidden_dim, inter_dim, eps=eps
            )
        return cur.reshape(*orig_shape[:-1], int(hidden_dim))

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

    def get_device_count(self) -> int:
        fn = getattr(self._lib, "nexus_gpu_get_device_count", None)
        if fn is None:
            return 0
        return int(fn(self._handle))

    def get_device_info(self, gpu_idx: int = 0) -> dict:
        fn = getattr(self._lib, "nexus_gpu_get_device_info", None)
        if fn is None:
            return {}
        name_buf = ctypes.create_string_buffer(256)
        cus = ctypes.c_uint32(0)
        clk = ctypes.c_uint32(0)
        vram = ctypes.c_uint64(0)
        max_alloc = ctypes.c_uint64(0)
        rc = int(
            fn(
                self._handle,
                int(gpu_idx),
                name_buf,
                256,
                ctypes.byref(cus),
                ctypes.byref(clk),
                ctypes.byref(vram),
                ctypes.byref(max_alloc),
            )
        )
        if rc != 1:
            raise RuntimeError(f"nexus_gpu_get_device_info({gpu_idx}) failed rc={rc}")
        return {
            "index": int(gpu_idx),
            "name": name_buf.value.decode("utf-8", errors="replace"),
            "cus": int(cus.value),
            "clock_mhz": int(clk.value),
            "vram_bytes": int(vram.value),
            "max_alloc_bytes": int(max_alloc.value),
        }

    def get_max_spill(self) -> int:
        fn = getattr(self._lib, "nexus_gpu_get_max_spill", None)
        if fn is None or not self._handle:
            return 0
        spill = ctypes.c_uint64(0)
        rc = int(fn(self._handle, ctypes.byref(spill)))
        if rc != 1:
            raise RuntimeError(f"nexus_gpu_get_max_spill failed rc={rc}")
        return int(spill.value)

    def ffn_chain_bf16_x12_f32(
        self,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Execute N chained BF16-X12 FFN layers under one lock with persistent staging."""
        n_layers = len(gate_tids)
        if n_layers == 0 or len(up_tids) != n_layers or len(down_tids) != n_layers or len(rms_weights) != n_layers:
            raise ValueError("gate_tids, up_tids, down_tids, and rms_weights must be non-empty and equal length")
        if d_norm_w_bufs is not None and len(d_norm_w_bufs) != n_layers:
            raise ValueError("d_norm_w_bufs length must match gate_tids")
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        if hasattr(self._lib, "nexus_gpu_ffn_chain_bf16_x12_f32"):
            gate_arr = np.ascontiguousarray(gate_tids, dtype=np.uint32)
            up_arr = np.ascontiguousarray(up_tids, dtype=np.uint32)
            down_arr = np.ascontiguousarray(down_tids, dtype=np.uint32)
            d_nw_arr = np.ascontiguousarray(d_norm_w_bufs, dtype=np.uint64) if d_norm_w_bufs is not None else None
            keep_nw: list[np.ndarray] = []
            host_ptrs_c = None
            if d_nw_arr is None:
                ptr_arr = (ctypes.c_void_p * n_layers)()
                for i, rw in enumerate(rms_weights):
                    if rw is not None:
                        a = np.ascontiguousarray(rw, dtype=np.float32).ravel()
                        keep_nw.append(a)
                        ptr_arr[i] = ctypes.c_void_p(a.ctypes.data)
                    else:
                        ptr_arr[i] = ctypes.c_void_p(0)
                host_ptrs_c = ctypes.byref(ptr_arr)
            y = np.empty((M, int(hidden_dim)), dtype=np.float32)
            rc = int(
                self._lib.nexus_gpu_ffn_chain_bf16_x12_f32(
                    self._handle,
                    gate_arr.ctypes.data,
                    up_arr.ctypes.data,
                    down_arr.ctypes.data,
                    d_nw_arr.ctypes.data if d_nw_arr is not None else 0,
                    host_ptrs_c if host_ptrs_c is not None else 0,
                    n_layers,
                    M,
                    int(hidden_dim),
                    int(inter_dim),
                    ctypes.c_float(eps),
                    x2.ctypes.data,
                    y.ctypes.data,
                )
            )
            if rc < 0:
                raise RuntimeError(f"nexus_gpu_ffn_chain_bf16_x12_f32 failed rc={rc}")
            return y.reshape(*orig_shape[:-1], int(hidden_dim))
        cur = x2
        for i in range(n_layers):
            cur = self.ffn_block_bf16_x12_f32(
                gate_tids[i], up_tids[i], down_tids[i], rms_weights[i], cur, hidden_dim, inter_dim, eps=eps
            )
        return cur.reshape(*orig_shape[:-1], int(hidden_dim))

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

    def fill_stream_gpu_hooks(
        self,
        vram_budget_bytes: int,
        stream_vram_cap_bytes: int,
    ) -> Optional["NexusStreamGpuHooksC"]:
        """Populate a `NexusStreamGpuHooksC` struct bound to this cloud handle's primary GPU."""
        if not self._handle:
            return None
        fn = _cfunc(
            self._lib,
            "nexus_cloud_fill_stream_gpu_hooks",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        )
        if fn is None:
            return None
        hooks = NexusStreamGpuHooksC()
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                max(0, int(vram_budget_bytes)),
                max(0, int(stream_vram_cap_bytes)),
                ctypes.byref(hooks),
            )
        )
        if rc != 1:
            return None
        hooks._owner = self  # type: ignore[attr-defined]
        return hooks

    def fill_stream_gpu_hooks_v2(
        self,
        vram_budget_bytes: int,
        stream_vram_cap_bytes: int,
    ) -> Optional["NexusStreamGpuHooksV2C"]:
        """Populate a `NexusStreamGpuHooksV2C` struct bound to this cloud handle's primary GPU."""
        if not self._handle:
            return None
        fn = _cfunc(
            self._lib,
            "nexus_cloud_fill_stream_gpu_hooks_v2",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        )
        if fn is None:
            return None
        hooks = NexusStreamGpuHooksV2C()
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                max(0, int(vram_budget_bytes)),
                max(0, int(stream_vram_cap_bytes)),
                ctypes.byref(hooks),
            )
        )
        if rc != 1:
            return None
        hooks._owner = self  # type: ignore[attr-defined]
        return hooks

    @property
    def has_gpu_v3(self) -> bool:
        """True if `nexus_cloud` exports `nexus_cloud_fill_stream_gpu_hooks_v3`."""
        return bool(self._handle) and (
            getattr(self._lib, "nexus_cloud_fill_stream_gpu_hooks_v3", None) is not None
        )

    def fill_stream_gpu_hooks_v3(
        self,
        vram_budget_bytes: int,
        stream_vram_cap_bytes: int,
    ) -> Optional["NexusStreamGpuHooksV3C"]:
        """Populate a `NexusStreamGpuHooksV3C` struct bound to this cloud handle's primary GPU."""
        if not self._handle:
            return None
        fn = _cfunc(
            self._lib,
            "nexus_cloud_fill_stream_gpu_hooks_v3",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        )
        if fn is None:
            return None
        hooks = NexusStreamGpuHooksV3C()
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                max(0, int(vram_budget_bytes)),
                max(0, int(stream_vram_cap_bytes)),
                ctypes.byref(hooks),
            )
        )
        if rc != 1:
            return None
        hooks._owner = self  # type: ignore[attr-defined]
        return hooks

    @property
    def has_gpu_v4(self) -> bool:
        """True if `nexus_cloud` exports the v57.0 HYPERBUS V4 hook symbols."""
        if not self._handle:
            return False
        syms = (
            "nexus_cloud_linear_argmax_f32",
            "nexus_cloud_set_resident_ple_proj",
            "nexus_cloud_set_resident_mtp",
            "nexus_cloud_propose_mtp_gpu",
            "nexus_cloud_get_kquant_soa_count",
        )
        return any(getattr(self._lib, s, None) is not None for s in syms)

    def fill_stream_gpu_hooks_v4(self) -> Optional["NexusStreamGpuHooksV4C"]:
        """Populate a `NexusStreamGpuHooksV4C` struct bound to this cloud handle."""
        if not self._handle:
            return None
        return make_stream_gpu_hooks_v4(self)

    def linear_argmax_f32(
        self,
        tensor_id: int,
        qtype: int,
        x_f32: Any,
        rows: int,
        cols: int,
    ) -> tuple[bool, int, float]:
        """Compute argmax_v(x_row @ W[v]) directly on GPU without returning logits."""
        if not self._handle:
            return False, -1, 0.0
        fn = _cfunc(
            self._lib,
            "nexus_cloud_linear_argmax_f32",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        )
        if fn is None:
            return False, -1, 0.0
        x_ptr, _keep = _as_c_float_ptr(x_f32)
        out_id = ctypes.c_int32(-1)
        out_val = ctypes.c_float(0.0)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(tensor_id)),
                ctypes.c_int32(int(qtype)),
                x_ptr,
                ctypes.c_uint32(int(rows)),
                ctypes.c_uint32(int(cols)),
                ctypes.byref(out_id),
                ctypes.byref(out_val),
            )
        )
        if rc != 1:
            return False, -1, 0.0
        return True, int(out_id.value), float(out_val.value)

    def set_resident_ple_proj(
        self,
        session_id: int,
        tid_ple_model_proj: int,
        ple_proj_norm_f32: Any,
        ple_dim: int,
    ) -> bool:
        """Bind resident fused PLE projection norm/weight metadata to a GPU session."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_set_resident_ple_proj",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        )
        if fn is None:
            return False
        norm_ptr, _keep = _as_c_float_ptr(ple_proj_norm_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint64(int(tid_ple_model_proj)),
                norm_ptr,
                ctypes.c_uint32(int(ple_dim)),
            )
        )
        return rc == 1

    def set_resident_mtp(
        self,
        session_id: int,
        enorm_f32: Any,
        hnorm_f32: Any,
        shared_head_norm_f32: Any,
        tid_eh_proj: int,
        tid_lm_head: int,
        hidden_dim: int,
    ) -> bool:
        """Register GPU-resident NextN/MTP head norms and tensor IDs on a session."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_set_resident_mtp",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
        )
        if fn is None:
            return False
        e_ptr, _ke = _as_c_float_ptr(enorm_f32)
        h_ptr, _kh = _as_c_float_ptr(hnorm_f32)
        s_ptr, _ks = _as_c_float_ptr(shared_head_norm_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                e_ptr,
                h_ptr,
                s_ptr,
                ctypes.c_uint64(int(tid_eh_proj)),
                ctypes.c_uint64(int(tid_lm_head)),
                ctypes.c_uint32(int(hidden_dim)),
            )
        )
        return rc == 1

    def propose_mtp_gpu(
        self,
        session_id: int,
        emb_f32: Any,
    ) -> tuple[bool, int]:
        """Run 100% GPU-resident NextN/MTP draft token proposal for `session_id`."""
        if not self._handle:
            return False, -1
        fn = _cfunc(
            self._lib,
            "nexus_cloud_propose_mtp_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        )
        if fn is None:
            return False, -1
        emb_ptr, _keep = _as_c_float_ptr(emb_f32)
        out_tok = ctypes.c_int32(-1)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                emb_ptr,
                ctypes.byref(out_tok),
            )
        )
        if rc != 1:
            return False, -1
        return True, int(out_tok.value)

    def get_kquant_soa_count(self) -> int:
        """Return count of K-quant SoA tensors uploaded to the active GPU."""
        if not self._handle:
            return 0
        fn = _cfunc(
            self._lib,
            "nexus_cloud_get_kquant_soa_count",
            ctypes.c_uint64,
            ctypes.c_void_p,
        )
        if fn is None:
            return 0
        return int(fn(ctypes.c_void_p(_extract_raw_ptr(self._handle))))

    @property
    def has_gpu_v5(self) -> bool:
        """True if `nexus_cloud` exports the v58.0 SUPERNOVA V5 hook symbols."""
        if not self._handle:
            return False
        syms = (
            "nexus_cloud_set_resident_mtp_block",
            "nexus_cloud_sync_mtp_kv_gpu",
            "nexus_cloud_propose_mtp_chain_gpu",
            "nexus_cloud_set_resident_kv_mode",
        )
        return any(getattr(self._lib, s, None) is not None for s in syms)

    def fill_stream_gpu_hooks_v5(self) -> Optional["NexusStreamGpuHooksV5C"]:
        """Populate a `NexusStreamGpuHooksV5C` struct bound to this cloud handle."""
        if not self._handle:
            return None
        return make_stream_gpu_hooks_v5(self)

    def set_resident_mtp_block(
        self,
        session_id: int,
        enorm_f32: Any,
        hnorm_f32: Any,
        shared_head_norm_f32: Any,
        tid_eh_proj: int,
        tid_lm_head: int,
        hidden_dim: int,
        concat_order: int = 0,
        mtp_blk_desc_or_null: Any = None,
    ) -> bool:
        """Register GPU-resident full-block NextN/MTP weights/norms on a session."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_set_resident_mtp_block",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        if fn is None:
            return False
        e_ptr, _ke = _as_c_float_ptr(enorm_f32)
        h_ptr, _kh = _as_c_float_ptr(hnorm_f32)
        s_ptr, _ks = _as_c_float_ptr(shared_head_norm_f32)
        blk_ptr = ctypes.c_void_p()
        if mtp_blk_desc_or_null is not None:
            if isinstance(mtp_blk_desc_or_null, NexusGpuResidentLayerDescC):
                blk_ptr = ctypes.cast(ctypes.byref(mtp_blk_desc_or_null), ctypes.c_void_p)
            elif isinstance(mtp_blk_desc_or_null, int):
                blk_ptr = ctypes.c_void_p(int(mtp_blk_desc_or_null))
            else:
                blk_ptr = ctypes.cast(mtp_blk_desc_or_null, ctypes.c_void_p)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                e_ptr,
                h_ptr,
                s_ptr,
                ctypes.c_uint64(int(tid_eh_proj)),
                ctypes.c_uint64(int(tid_lm_head)),
                ctypes.c_uint32(int(hidden_dim)),
                ctypes.c_uint32(int(concat_order)),
                blk_ptr,
            )
        )
        return rc == 1

    def sync_mtp_kv_gpu(
        self,
        session_id: int,
        tok_embs_f32: Any,
        count: int,
        start_pos: int,
        h_offset: int = 0,
    ) -> bool:
        """Synchronize GPU-resident MTP KV state from token embeddings."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_sync_mtp_kv_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        )
        if fn is None:
            return False
        emb_ptr, _keep = _as_c_float_ptr(tok_embs_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                emb_ptr,
                ctypes.c_uint32(int(count)),
                ctypes.c_uint32(int(start_pos)),
                ctypes.c_uint32(int(h_offset)),
            )
        )
        return rc == 1

    def propose_mtp_chain_gpu(
        self,
        session_id: int,
        first_tok_emb_f32: Any,
        pos: int,
        max_k: int,
        min_prob: float = 0.5,
        embed_lookup_cb: Any = None,
        embed_cb_ctx: Any = None,
    ) -> tuple[bool, list[int], list[float]]:
        """Run GPU-resident multi-step NextN/MTP speculative chain proposal."""
        if not self._handle or int(max_k) <= 0:
            return False, [], []
        fn = _cfunc(
            self._lib,
            "nexus_cloud_propose_mtp_chain_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        )
        if fn is None:
            return False, [], []
        k_cap = max(1, int(max_k))
        emb_ptr, _ke = _as_c_float_ptr(first_tok_emb_f32)
        cb_keep: Any = None
        cb_ptr = ctypes.c_void_p()
        if embed_lookup_cb is not None:
            if isinstance(embed_lookup_cb, int):
                cb_ptr = ctypes.c_void_p(int(embed_lookup_cb))
            elif isinstance(embed_lookup_cb, ctypes.c_void_p):
                cb_ptr = embed_lookup_cb
            elif callable(embed_lookup_cb) and not isinstance(embed_lookup_cb, ctypes._CFuncPtr):
                cb_type = ctypes.CFUNCTYPE(
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                )
                cb_keep = cb_type(embed_lookup_cb)
                cb_ptr = ctypes.cast(cb_keep, ctypes.c_void_p)
            else:
                cb_keep = embed_lookup_cb
                cb_ptr = ctypes.cast(embed_lookup_cb, ctypes.c_void_p)
        ctx_ptr = ctypes.c_void_p()
        if embed_cb_ctx is not None:
            ctx_ptr = (
                ctypes.c_void_p(int(embed_cb_ctx))
                if isinstance(embed_cb_ctx, int)
                else ctypes.cast(embed_cb_ctx, ctypes.c_void_p)
            )
        out_ids = (ctypes.c_int32 * k_cap)()
        out_probs = (ctypes.c_float * k_cap)()
        out_k = ctypes.c_uint32(0)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                emb_ptr,
                ctypes.c_uint32(int(pos)),
                ctypes.c_uint32(k_cap),
                ctypes.c_float(float(min_prob)),
                cb_ptr,
                ctx_ptr,
                out_ids,
                out_probs,
                ctypes.byref(out_k),
            )
        )
        del cb_keep
        if rc != 1:
            return False, [], []
        n = min(k_cap, int(out_k.value))
        return (
            True,
            [int(out_ids[i]) for i in range(n)],
            [float(out_probs[i]) for i in range(n)],
        )

    def set_resident_kv_mode(
        self,
        session_id: int,
        kv_mode: int,
        stream_window_tokens: int = 0,
    ) -> bool:
        """Configure GPU-resident KV precision/streaming mode on `session_id`."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_set_resident_kv_mode",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        )
        if fn is None:
            return False
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(kv_mode)),
                ctypes.c_uint32(int(stream_window_tokens)),
            )
        )
        return rc == 1

    @property
    def has_gpu_v6(self) -> bool:
        """True if `nexus_cloud` exports any v59.0 FRONTIER V6 hook symbol."""
        if not self._handle:
            return False
        syms = (
            "nexus_cloud_mla_kv_pack_gpu",
            "nexus_cloud_mla_attend_paged_gpu",
            "nexus_cloud_sparse_indexer_scores_gpu",
            "nexus_cloud_moe_expert_cache_init_gpu",
            "nexus_cloud_moe_expert_exec_gpu",
        )
        return any(getattr(self._lib, s, None) is not None for s in syms)

    def fill_stream_gpu_hooks_v6(self) -> Optional["NexusStreamGpuHooksV6C"]:
        """Populate a `NexusStreamGpuHooksV6C` struct bound to this cloud handle."""
        if not self._handle:
            return None
        return make_stream_gpu_hooks_v6(self)

    def mla_kv_pack_gpu(
        self,
        session_id: int,
        layer_idx: int,
        latent_f32: Any,
        pos: int,
        latent_dim: int,
        kv_mode: int = 1,
    ) -> bool:
        """Pack compressed MLA latent KV vector on GPU (returns False if unavailable)."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_mla_kv_pack_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        )
        if fn is None:
            return False
        ptr, _keep = _as_c_float_ptr(latent_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(layer_idx)),
                ptr,
                ctypes.c_uint32(int(pos)),
                ctypes.c_uint32(int(latent_dim)),
                ctypes.c_uint32(int(kv_mode)),
            )
        )
        return rc == 1 or rc == 0

    def mla_attend_paged_gpu(
        self,
        session_id: int,
        layer_idx: int,
        q_f32: Any,
        seq_len: int,
        latent_dim: int,
        out_f32: Any,
    ) -> bool:
        """Run paged compressed MLA attention on GPU (returns False if unavailable)."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_mla_attend_paged_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        )
        if fn is None:
            return False
        q_ptr, _kq = _as_c_float_ptr(q_f32)
        out_ptr, _ko = _as_c_float_ptr(out_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(layer_idx)),
                q_ptr,
                ctypes.c_uint32(int(seq_len)),
                ctypes.c_uint32(int(latent_dim)),
                out_ptr,
            )
        )
        return rc == 1 or rc == 0

    def sparse_indexer_scores_gpu(
        self,
        session_id: int,
        layer_idx: int,
        q_f32: Any,
        seq_len: int,
        dim: int,
        out_scores_f32: Any,
    ) -> bool:
        """Compute sparse attention indexer scores on GPU (returns False if unavailable)."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_sparse_indexer_scores_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        )
        if fn is None:
            return False
        q_ptr, _kq = _as_c_float_ptr(q_f32)
        out_ptr, _ko = _as_c_float_ptr(out_scores_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(layer_idx)),
                q_ptr,
                ctypes.c_uint32(int(seq_len)),
                ctypes.c_uint32(int(dim)),
                out_ptr,
            )
        )
        return rc == 1 or rc == 0

    def moe_expert_cache_init_gpu(
        self,
        session_id: int,
        num_layers: int,
        max_slots: int,
        vram_bytes: int,
    ) -> bool:
        """Initialize GPU MoE hot-expert slot cache (returns False if unavailable)."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_moe_expert_cache_init_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        )
        if fn is None:
            return False
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(num_layers)),
                ctypes.c_uint32(int(max_slots)),
                ctypes.c_uint64(int(vram_bytes)),
            )
        )
        return rc == 1 or rc == 0

    def moe_expert_exec_gpu(
        self,
        session_id: int,
        layer_idx: int,
        expert_id: int,
        x_f32: Any,
        dim: int,
        out_f32: Any,
    ) -> bool:
        """Execute a cached GPU MoE expert forward pass (returns False if unavailable)."""
        if not self._handle:
            return False
        fn = _cfunc(
            self._lib,
            "nexus_cloud_moe_expert_exec_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        )
        if fn is None:
            return False
        x_ptr, _kx = _as_c_float_ptr(x_f32)
        out_ptr, _ko = _as_c_float_ptr(out_f32)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.c_uint64(int(session_id)),
                ctypes.c_uint32(int(layer_idx)),
                ctypes.c_uint32(int(expert_id)),
                x_ptr,
                ctypes.c_uint32(int(dim)),
                out_ptr,
            )
        )
        return rc == 1 or rc == 0

    @property
    def has_gpu_v7(self) -> bool:
        """True if `nexus_cloud` exports any v60.0 ABSOLUTE V7 hook symbol."""
        if not self._handle:
            return False
        syms = (
            "nexus_cloud_q4_k_gemv_m1_v2_gpu",
            "nexus_cloud_soa_gemm_prefill_v2_gpu",
            "nexus_cloud_deltanet_chunk_wy_gpu",
            "nexus_cloud_tree_spec_attend_gpu",
            "nexus_cloud_flash_mla_decode_fp4_gpu",
            "nexus_cloud_lora_delta_add_gpu",
        )
        return any(getattr(self._lib, s, None) is not None for s in syms)

    def fill_stream_gpu_hooks_v7(self) -> Optional["NexusStreamGpuHooksV7C"]:
        """Populate a `NexusStreamGpuHooksV7C` struct bound to this cloud handle."""
        if not self._handle:
            return None
        return make_stream_gpu_hooks_v7(self)

    def probe_gpu_bandwidth(self) -> dict[str, Any]:
        """Probe GPU VRAM and PCIe bandwidth via `nexus_cloud_probe_gpu_bandwidth`."""
        if not self._handle:
            return {"ok": False, "gpu_vram_bw_gbps": 0.0, "gpu_pcie_bw_gbps": 0.0}
        fn = _cfunc(
            self._lib,
            "nexus_cloud_probe_gpu_bandwidth",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        )
        if fn is None:
            return {"ok": False, "gpu_vram_bw_gbps": 0.0, "gpu_pcie_bw_gbps": 0.0}
        vram_gbps = ctypes.c_double(0.0)
        pcie_gbps = ctypes.c_double(0.0)
        rc = int(
            fn(
                ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                ctypes.byref(vram_gbps),
                ctypes.byref(pcie_gbps),
            )
        )
        if rc != 1:
            return {"ok": False, "gpu_vram_bw_gbps": 0.0, "gpu_pcie_bw_gbps": 0.0}
        return {
            "ok": True,
            "gpu_vram_bw_gbps": float(vram_gbps.value),
            "gpu_pcie_bw_gbps": float(pcie_gbps.value),
        }

    def probe_gpu_bandwidth_v2(self) -> dict[str, float]:
        """Probe GPU RO-VRAM, D2D-VRAM, and PCIe bandwidth via `nexus_cloud_probe_gpu_bandwidth_v2`.

        Falls back cleanly to `probe_gpu_bandwidth()` (with `ro_vram_gbps=0.0`)
        when the loaded cloud library does not export the v2 symbol.
        """
        if self._handle and hasattr(self._lib, "nexus_cloud_probe_gpu_bandwidth_v2"):
            fn = _cfunc(
                self._lib,
                "nexus_cloud_probe_gpu_bandwidth_v2",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            )
            if fn is not None:
                ro_gbps = ctypes.c_double(0.0)
                d2d_gbps = ctypes.c_double(0.0)
                pcie_gbps = ctypes.c_double(0.0)
                rc = int(
                    fn(
                        ctypes.c_void_p(_extract_raw_ptr(self._handle)),
                        ctypes.byref(ro_gbps),
                        ctypes.byref(d2d_gbps),
                        ctypes.byref(pcie_gbps),
                    )
                )
                if rc == 1:
                    return {
                        "ok": 1.0,
                        "ro_vram_gbps": float(ro_gbps.value),
                        "d2d_vram_gbps": float(d2d_gbps.value),
                        "pcie_bw_gbps": float(pcie_gbps.value),
                        "gpu_ro_vram_gbps": float(ro_gbps.value),
                        "gpu_d2d_vram_gbps": float(d2d_gbps.value),
                        "gpu_pcie_bw_gbps": float(pcie_gbps.value),
                    }
                return {
                    "ok": 0.0,
                    "ro_vram_gbps": 0.0,
                    "d2d_vram_gbps": 0.0,
                    "pcie_bw_gbps": 0.0,
                    "gpu_ro_vram_gbps": 0.0,
                    "gpu_d2d_vram_gbps": 0.0,
                    "gpu_pcie_bw_gbps": 0.0,
                }
        v1 = self.probe_gpu_bandwidth()
        d2d = float(v1.get("gpu_vram_bw_gbps", 0.0) or 0.0)
        pcie = float(v1.get("gpu_pcie_bw_gbps", 0.0) or 0.0)
        ok = 1.0 if bool(v1.get("ok", False)) else 0.0
        return {
            "ok": ok,
            "ro_vram_gbps": 0.0,
            "d2d_vram_gbps": d2d,
            "pcie_bw_gbps": pcie,
            "gpu_ro_vram_gbps": 0.0,
            "gpu_d2d_vram_gbps": d2d,
            "gpu_pcie_bw_gbps": pcie,
        }

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle and hasattr(self._lib, "nexus_cloud_destroy"):
            self._lib.nexus_cloud_destroy(handle)
        self._handle = None

    def _call_chain_fn(
        self,
        fn_name: str,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        n_layers = len(gate_tids)
        if n_layers == 0 or len(up_tids) != n_layers or len(down_tids) != n_layers or len(rms_weights) != n_layers:
            raise ValueError("gate_tids, up_tids, down_tids, and rms_weights must be non-empty and equal length")
        if d_norm_w_bufs is not None and len(d_norm_w_bufs) != n_layers:
            raise ValueError("d_norm_w_bufs length must match gate_tids")
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        x2 = x.reshape(-1, int(hidden_dim))
        M = int(x2.shape[0])
        fn = getattr(self._lib, fn_name, None)
        if fn is None:
            raise RuntimeError(f"{fn_name} not exported by nexus_cloud")
        gate_arr = np.ascontiguousarray(gate_tids, dtype=np.uint64)
        up_arr = np.ascontiguousarray(up_tids, dtype=np.uint64)
        down_arr = np.ascontiguousarray(down_tids, dtype=np.uint64)
        d_nw_arr = np.ascontiguousarray(d_norm_w_bufs, dtype=np.uint64) if d_norm_w_bufs is not None else None
        keep_nw: list[np.ndarray] = []
        host_ptrs_c = None
        if d_nw_arr is None:
            ptr_arr = (ctypes.c_void_p * n_layers)()
            for i, rw in enumerate(rms_weights):
                if rw is not None:
                    a = np.ascontiguousarray(rw, dtype=np.float32).ravel()
                    keep_nw.append(a)
                    ptr_arr[i] = ctypes.c_void_p(a.ctypes.data)
                else:
                    ptr_arr[i] = ctypes.c_void_p(0)
            host_ptrs_c = ctypes.byref(ptr_arr)
        y = np.empty((M, int(hidden_dim)), dtype=np.float32)
        rc = int(
            fn(
                self._handle,
                gate_arr.ctypes.data,
                up_arr.ctypes.data,
                down_arr.ctypes.data,
                d_nw_arr.ctypes.data if d_nw_arr is not None else 0,
                host_ptrs_c if host_ptrs_c is not None else 0,
                n_layers,
                M,
                int(hidden_dim),
                int(inter_dim),
                ctypes.c_float(eps),
                x2.ctypes.data,
                y.ctypes.data,
            )
        )
        if rc < 0:
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return y.reshape(*orig_shape[:-1], int(hidden_dim))

    def ffn_chain_bf16_x12_f32_u64(
        self,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        return self._call_chain_fn(
            "nexus_gpu_ffn_chain_bf16_x12_f32_u64",
            gate_tids, up_tids, down_tids, rms_weights, x_f32, hidden_dim, inter_dim,
            d_norm_w_bufs=d_norm_w_bufs, eps=eps,
        )

    def ffn_chain_bf16_x12_bf16io(
        self,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        return self._call_chain_fn(
            "nexus_gpu_ffn_chain_bf16_x12_bf16io",
            gate_tids, up_tids, down_tids, rms_weights, x_f32, hidden_dim, inter_dim,
            d_norm_w_bufs=d_norm_w_bufs, eps=eps,
        )

    def ffn_chain_quant_bf16io(
        self,
        gate_tids: Sequence[int],
        up_tids: Sequence[int],
        down_tids: Sequence[int],
        rms_weights: Sequence[Optional[np.ndarray]],
        x_f32: np.ndarray,
        hidden_dim: int,
        inter_dim: int,
        *,
        d_norm_w_bufs: Optional[Sequence[int]] = None,
        eps: float = 1e-6,
    ) -> np.ndarray:
        return self._call_chain_fn(
            "nexus_gpu_ffn_chain_quant_bf16io",
            gate_tids, up_tids, down_tids, rms_weights, x_f32, hidden_dim, inter_dim,
            d_norm_w_bufs=d_norm_w_bufs, eps=eps,
        )

    def upload_bf16_buf(self, arr_u16: np.ndarray) -> int:
        fn = getattr(self._lib, "nexus_gpu_create_bf16_buf", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_create_bf16_buf is unavailable")
        a = np.ascontiguousarray(arr_u16, dtype=np.uint16).ravel()
        bid = int(fn(self._handle, int(a.size), a.ctypes.data if a.size else 0))
        if bid == 0:
            raise RuntimeError("nexus_gpu_create_bf16_buf failed")
        return bid

    def write_bf16_buf(self, buf_id: int, arr_u16: np.ndarray, offset_elems: int = 0) -> bool:
        fn = getattr(self._lib, "nexus_gpu_write_bf16_buf", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_write_bf16_buf is unavailable")
        a = np.ascontiguousarray(arr_u16, dtype=np.uint16).ravel()
        return bool(fn(self._handle, int(buf_id), int(offset_elems), a.ctypes.data, int(a.size)))

    def read_bf16_buf(self, buf_id: int, count: int, offset_elems: int = 0) -> np.ndarray:
        fn = getattr(self._lib, "nexus_gpu_read_bf16_buf", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_read_bf16_buf is unavailable")
        dst = np.empty(int(count), dtype=np.uint16)
        if not fn(self._handle, int(buf_id), int(offset_elems), dst.ctypes.data, int(count)):
            raise RuntimeError(f"nexus_gpu_read_bf16_buf failed buf={buf_id}")
        return dst

    def free_bf16_buf(self, buf_id: int) -> None:
        fn = getattr(self._lib, "nexus_gpu_destroy_bf16_buf", None)
        if buf_id and fn is not None:
            fn(self._handle, int(buf_id))

    def decode_layer_dev(
        self,
        layer: NexusGpuTransformerLayerDescC,
        ws: NexusGpuTransformerWorkDescC,
        M: int,
        pos_start: int = 0,
        *,
        io_bf16: bool = False,
    ) -> bool:
        fn = getattr(self._lib, "nexus_gpu_decode_layer_dev", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_decode_layer_dev is unavailable")
        return bool(fn(self._handle, ctypes.byref(layer), ctypes.byref(ws), int(M), int(pos_start), 1 if io_bf16 else 0))

    def decode_layers_dev(
        self,
        layers: Sequence[NexusGpuTransformerLayerDescC],
        ws: NexusGpuTransformerWorkDescC,
        M: int,
        pos_start: int = 0,
        *,
        io_bf16: bool = False,
    ) -> bool:
        fn = getattr(self._lib, "nexus_gpu_decode_layers_dev", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_decode_layers_dev is unavailable")
        n = len(layers)
        if n == 0:
            return True
        arr = (NexusGpuTransformerLayerDescC * n)(*layers)
        return bool(fn(self._handle, ctypes.byref(arr), n, ctypes.byref(ws), int(M), int(pos_start), 1 if io_bf16 else 0))

    def transformer_forward(
        self,
        layers: Sequence[NexusGpuTransformerLayerDescC],
        ws: NexusGpuTransformerWorkDescC,
        x_host_f32: np.ndarray,
        pos_start: int = 0,
        *,
        only_last_logits: bool = True,
    ) -> np.ndarray:
        fn = getattr(self._lib, "nexus_gpu_transformer_forward", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_transformer_forward is unavailable")
        n = len(layers)
        arr = (NexusGpuTransformerLayerDescC * n)(*layers)
        x = np.ascontiguousarray(x_host_f32, dtype=np.float32)
        M = int(x.reshape(-1, int(ws.H)).shape[0])
        out_n = 1 if only_last_logits else M
        out_ids = np.empty(out_n, dtype=np.int32)
        ok = fn(
            self._handle, ctypes.byref(arr), n, ctypes.byref(ws),
            x.ctypes.data, M, int(pos_start), 1 if only_last_logits else 0, out_ids.ctypes.data,
        )
        if not ok:
            raise RuntimeError("nexus_gpu_transformer_forward failed")
        return out_ids

    def pipeline_forward(
        self,
        layers: Sequence[NexusGpuTransformerLayerDescC],
        stage_ws: Sequence[NexusGpuTransformerWorkDescC],
        x_host_f32: np.ndarray,
        pos_start: int = 0,
        *,
        only_last_logits: bool = True,
        return_hidden: bool = False,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        fn = getattr(self._lib, "nexus_gpu_pipeline_forward", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_pipeline_forward is unavailable")
        nl = len(layers)
        ns = len(stage_ws)
        l_arr = (NexusGpuTransformerLayerDescC * nl)(*layers)
        w_arr = (NexusGpuTransformerWorkDescC * ns)(*stage_ws)
        x = np.ascontiguousarray(x_host_f32, dtype=np.float32)
        H = int(stage_ws[0].H)
        M = int(x.reshape(-1, H).shape[0])
        out_h = np.empty((M, H), dtype=np.float32) if return_hidden else None
        out_n = 1 if only_last_logits else M
        out_ids = np.empty(out_n, dtype=np.int32)
        ok = fn(
            self._handle, ctypes.byref(l_arr), nl, ctypes.byref(w_arr), ns,
            x.ctypes.data, out_h.ctypes.data if out_h is not None else 0,
            M, int(pos_start), 1 if only_last_logits else 0, out_ids.ctypes.data,
        )
        if not ok:
            raise RuntimeError("nexus_gpu_pipeline_forward failed")
        return (out_ids, out_h)

    def can_access_peer(self, gpu_idx: int, peer_gpu_idx: int) -> bool:
        fn = getattr(self._lib, "nexus_gpu_can_access_peer", None)
        return bool(fn(self._handle, int(gpu_idx), int(peer_gpu_idx))) if fn is not None else False

    def p2p_copy_buf(
        self, dst_gpu_idx: int, dst_buf: int, src_gpu_idx: int, src_buf: int, nbytes: int
    ) -> bool:
        fn = getattr(self._lib, "nexus_gpu_p2p_copy_buf", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_p2p_copy_buf is unavailable")
        return bool(
            fn(self._handle, int(dst_gpu_idx), int(dst_buf), int(src_gpu_idx), int(src_buf), int(nbytes))
        )

    def gpu_finish(self) -> None:
        """Synchronize all active GPU command queues (wraps `nexus_gpu_finish`)."""
        fn = getattr(self._lib, "nexus_gpu_finish", None)
        if fn is not None and self._handle:
            fn(self._handle)

    def create_u32_buffer(
        self,
        count: int,
        init_or_null: Optional[Sequence[int] | np.ndarray] = None,
    ) -> int:
        fn = getattr(self._lib, "nexus_gpu_create_u32_buffer", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_create_u32_buffer is unavailable")
        arr = np.ascontiguousarray(init_or_null, dtype=np.uint32).ravel() if init_or_null is not None else None
        return int(fn(self._handle, int(count), arr.ctypes.data if (arr is not None and arr.size > 0) else 0))

    def write_u32_buffer(
        self,
        buf_id: int,
        offset: int,
        src: Sequence[int] | np.ndarray,
        count: Optional[int] = None,
    ) -> int:
        fn = getattr(self._lib, "nexus_gpu_write_u32_buffer", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_write_u32_buffer is unavailable")
        arr = np.ascontiguousarray(src, dtype=np.uint32).ravel()
        n = int(count) if count is not None else int(arr.size)
        return int(fn(self._handle, int(buf_id), int(offset), arr.ctypes.data if n > 0 else 0, n))

    def destroy_u32_buffer(self, buf_id: int) -> None:
        fn = getattr(self._lib, "nexus_gpu_destroy_u32_buffer", None)
        if fn is not None and self._handle and buf_id:
            fn(self._handle, int(buf_id))

    def decode_layers_batch_dev(
        self,
        layers: Sequence[NexusGpuTransformerLayerDescC],
        ws: NexusGpuTransformerWorkDescC,
        M_tokens: int,
        pos_start: int = 0,
        *,
        d_pos_ids_u32: int = 0,
        d_tree_mask_u32: int = 0,
        flags: int = 0,
    ) -> int:
        fn = getattr(self._lib, "nexus_gpu_decode_layers_batch_dev", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_decode_layers_batch_dev is unavailable")
        n = len(layers)
        if n == 0:
            return 0
        arr = (NexusGpuTransformerLayerDescC * n)(*layers)
        return int(
            fn(
                self._handle, ctypes.byref(arr), n, ctypes.byref(ws),
                int(M_tokens), int(pos_start), int(d_pos_ids_u32), int(d_tree_mask_u32), int(flags),
            )
        )

    def spec_verify_forward(
        self,
        layers: Sequence[NexusGpuTransformerLayerDescC],
        ws: NexusGpuTransformerWorkDescC,
        x_host_f32: np.ndarray,
        pos_start: int = 0,
        *,
        pos_ids: Optional[Sequence[int] | np.ndarray] = None,
        tree_mask: Optional[Sequence[int] | np.ndarray] = None,
        flags: int = 0,
        return_logits: bool = True,
        return_ids: bool = True,
    ) -> tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        fn = getattr(self._lib, "nexus_gpu_spec_verify_forward", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_spec_verify_forward is unavailable")
        n = len(layers)
        arr = (NexusGpuTransformerLayerDescC * n)(*layers)
        x = np.ascontiguousarray(x_host_f32, dtype=np.float32)
        M = int(x.reshape(-1, int(ws.H)).shape[0])
        p_arr = np.ascontiguousarray(pos_ids, dtype=np.uint32).ravel() if pos_ids is not None else None
        tm_arr = np.ascontiguousarray(tree_mask, dtype=np.uint32).ravel() if tree_mask is not None else None
        out_logits = np.empty((M, int(ws.V)), dtype=np.float32) if return_logits else None
        out_ids = np.empty(M, dtype=np.int32) if return_ids else None
        rc = int(
            fn(
                self._handle, ctypes.byref(arr), n, ctypes.byref(ws),
                M, int(pos_start), x.ctypes.data,
                p_arr.ctypes.data if p_arr is not None else 0,
                tm_arr.ctypes.data if tm_arr is not None else 0,
                int(flags),
                out_logits.ctypes.data if out_logits is not None else 0,
                out_ids.ctypes.data if out_ids is not None else 0,
            )
        )
        return (rc, out_logits, out_ids)

    def mla_attend_dev(
        self,
        d_q_nope: int,
        d_q_pe: int,
        d_ckv: int,
        d_kpe: int,
        d_out: int,
        M: int,
        pos_start: int,
        n_heads: int,
        d_latent: int,
        d_rope: int,
        max_seq: int,
        scale: float,
        *,
        d_tree_mask_u32: int = 0,
        io_bf16: bool = False,
    ) -> int:
        fn = getattr(self._lib, "nexus_gpu_mla_attend_dev", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_mla_attend_dev is unavailable")
        return int(
            fn(
                self._handle, int(d_q_nope), int(d_q_pe), int(d_ckv), int(d_kpe), int(d_out),
                int(M), int(pos_start), int(n_heads), int(d_latent), int(d_rope), int(max_seq),
                ctypes.c_float(scale), int(d_tree_mask_u32), 1 if io_bf16 else 0,
            )
        )

    def moe_grouped_ffn_dev(
        self,
        gate_stack_tid: int,
        up_stack_tid: int,
        down_stack_tid: int,
        d_x: int,
        d_y: int,
        d_expert_ids: int,
        d_expert_offsets: int,
        d_token_idx: int,
        d_tok_assign_idx: int,
        d_routing_weights: int,
        M: int,
        H: int,
        F: int,
        n_active_experts: int,
        top_k: int,
        max_toks_per_expert: int,
        *,
        add_to_y: bool = False,
    ) -> int:
        fn = getattr(self._lib, "nexus_gpu_moe_grouped_ffn_dev", None)
        if fn is None:
            raise RuntimeError("nexus_gpu_moe_grouped_ffn_dev is unavailable")
        return int(
            fn(
                self._handle, int(gate_stack_tid), int(up_stack_tid), int(down_stack_tid),
                int(d_x), int(d_y), int(d_expert_ids), int(d_expert_offsets),
                int(d_token_idx), int(d_tok_assign_idx), int(d_routing_weights),
                int(M), int(H), int(F), int(n_active_experts), int(top_k),
                int(max_toks_per_expert), 1 if add_to_y else 0,
            )
        )

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass



class NexusCppWorkerHandle:
    """In-process wrapper for C++20 Nxc2WorkerServer exported by nexus_cloud."""

    def __init__(
        self,
        bind_host: str = "127.0.0.1",
        port: int = 0,
        node_id: str = "nx-cpp-worker",
        cluster_secret: str = "",
        require_auth: bool = True,
        rpc_timeout_ms: int = 5000,
    ) -> None:
        lib = load_cloud_lib()
        if lib is None or not hasattr(lib, "nexus_cpp_worker_create"):
            raise RuntimeError("nexus_cpp_worker_create not available in nexus_cloud")
        self._lib = lib
        self._handle = lib.nexus_cpp_worker_create(
            bind_host.encode("utf-8"),
            int(port),
            node_id.encode("utf-8"),
            cluster_secret.encode("utf-8"),
            1 if require_auth else 0,
            int(rpc_timeout_ms),
        )
        if not self._handle:
            raise RuntimeError("nexus_cpp_worker_create returned NULL")
        self.port: int = int(port)

    def start(self) -> int:
        out_port = ctypes.c_uint16(0)
        rc = int(self._lib.nexus_cpp_worker_start(self._handle, ctypes.byref(out_port)))
        if rc != 0:
            raise RuntimeError(f"nexus_cpp_worker_start failed rc={rc}")
        self.port = int(out_port.value)
        return self.port

    def stats_json(self) -> dict:
        if not self._handle:
            return {}
        buf = ctypes.create_string_buffer(2048)
        rc = int(self._lib.nexus_cpp_worker_stats(self._handle, buf, 2048))
        if rc < 0:
            return {}
        raw = buf.value.decode("utf-8", errors="replace").strip()
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return {"raw": raw}

    def stop(self) -> None:
        if self._handle:
            self._lib.nexus_cpp_worker_stop(self._handle)

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._lib.nexus_cpp_worker_stop(h)
            self._lib.nexus_cpp_worker_free(h)
            self._handle = None

    def __enter__(self) -> "NexusCppWorkerHandle":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# NEXUS v43.0 SUPERNOVA: FlashAttention-2 Prefill, Sparse Prefill FFN,
# Hybrid M-Split Cloud Prefill, and NXLS4300 Elastic Layer Streamer
# ---------------------------------------------------------------------------
def _nxls_hdr_crc32(hdr64: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(hdr64[:60], 0) & 0xFFFFFFFF


def _nxls_desc_to_dict(d: NexusLayerRecordDescC) -> dict[str, int]:
    return {
        "record_id": int(getattr(d, "record_id", 0)),
        "codec": int(getattr(d, "codec", 0)),
        "dtype_tag": int(getattr(d, "dtype_tag", 0)),
        "rows": int(getattr(d, "rows", 0)),
        "cols": int(getattr(d, "cols", 0)),
        "file_offset": int(getattr(d, "file_offset", 0)),
        "disk_bytes": int(getattr(d, "disk_bytes", 0)),
        "raw_bytes": int(getattr(d, "raw_bytes", 0)),
        "crc32": int(getattr(d, "crc32", 0)) & 0xFFFFFFFF,
        "flags": int(getattr(d, "flags", 0)),
    }


def _nxls_stats_to_dict(s: NexusLayerStreamerStatsC, backend: str) -> dict[str, int | float | str]:
    return {
        "ram_bytes_current": int(getattr(s, "ram_bytes_current", 0)),
        "ram_bytes_peak": int(getattr(s, "ram_bytes_peak", 0)),
        "ram_budget_bytes": int(getattr(s, "ram_budget_bytes", 0)),
        "slab_disk_bytes": int(getattr(s, "slab_disk_bytes", 0)),
        "slab_raw_bytes": int(getattr(s, "slab_raw_bytes", 0)),
        "num_records": int(getattr(s, "num_records", 0)),
        "disk_bytes_read": int(getattr(s, "disk_bytes_read", 0)),
        "raw_bytes_served": int(getattr(s, "raw_bytes_served", 0)),
        "prefetch_submitted": int(getattr(s, "prefetch_submitted", 0)),
        "prefetch_hits": int(getattr(s, "prefetch_hits", 0)),
        "hot_hits": int(getattr(s, "hot_hits", 0)),
        "cold_faults": int(getattr(s, "cold_faults", 0)),
        "crc_checks": int(getattr(s, "crc_checks", 0)),
        "crc_errors": int(getattr(s, "crc_errors", 0)),
        "io_wait_ms": float(getattr(s, "io_wait_ms", 0.0)),
        "nxar_decode_ms": float(getattr(s, "nxar_decode_ms", 0.0)),
        "backend": backend,
    }


def _compute_kv_block_bounds_np(
    k_f32: np.ndarray,
    block_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized per-block `(k_means [H_kv, n_b, D], r_blocks [H_kv, n_b])`."""
    h_kv, kv_len, hd = int(k_f32.shape[0]), int(k_f32.shape[1]), int(k_f32.shape[2])
    bn = max(1, int(block_n))
    n_blocks = (kv_len + bn - 1) // bn
    k_means = np.empty((h_kv, n_blocks, hd), dtype=np.float32)
    r_blocks = np.empty((h_kv, n_blocks), dtype=np.float32)
    for b in range(n_blocks):
        k0 = b * bn
        k1 = min(kv_len, k0 + bn)
        blk = k_f32[:, k0:k1, :]
        mu = np.mean(blk, axis=1, dtype=np.float64).astype(np.float32)
        diff = blk - mu[:, None, :]
        rad = np.max(np.linalg.norm(diff, axis=-1), axis=1).astype(np.float32)
        k_means[:, b, :] = mu
        r_blocks[:, b] = rad
    return k_means, r_blocks


def kv_prefill_flash_causal_f32(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    pos_offset: int = 0,
    scale: Optional[float] = None,
    eps_mass: float = 0.0,
    k_means: Optional[np.ndarray] = None,
    r_blocks: Optional[np.ndarray] = None,
    block_m: int = 32,
    block_n: int = 64,
    causal: bool = True,
    use_native: bool = True,
) -> tuple[np.ndarray, int, int]:
    """2D-tiled causal FlashAttention-2 prefill (`[H_q, Q, D]`, `[H_kv, KV, D]`).

    Uses native `nexus_kv_prefill_flash_causal_f32` when available, else an exact
    pure-NumPy online-softmax FlashAttention-2 fallback (FP64 accumulators, FP32 out)
    with causal upper-triangle block skip and certified `eps_mass` block pruning.

    Returns `(out_f32, blocks_total, blocks_kept)`.
    """
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    k = np.ascontiguousarray(k_f32, dtype=np.float32)
    v = np.ascontiguousarray(v_f32, dtype=np.float32)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D Q/K/V tensors, got {q.shape}, {k.shape}, {v.shape}")
    hq, q_len, hd = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv, kv_len, hd_k = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if hd_k != hd or int(v.shape[0]) != hkv or int(v.shape[1]) != kv_len or int(v.shape[2]) != hd:
        raise ValueError(f"Mismatched Q/K/V shapes: {q.shape}, {k.shape}, {v.shape}")
    if hkv <= 0 or hq <= 0 or (hq % hkv) != 0:
        raise ValueError(f"num_q_heads ({hq}) must be divisible by num_kv_heads ({hkv})")
    if q_len == 0 or kv_len == 0:
        return np.zeros((hq, q_len, hd), dtype=np.float32), 0, 0

    sc = float(1.0 / np.sqrt(float(max(1, hd)))) if (scale is None or float(scale) <= 0.0) else float(scale)
    eps = max(0.0, float(eps_mass))
    bn = max(1, int(block_n))
    bm = max(1, int(block_m))
    poff = max(0, int(pos_offset))

    km_arr: Optional[np.ndarray] = None
    rb_arr: Optional[np.ndarray] = None
    if eps > 0.0:
        if k_means is not None and r_blocks is not None:
            km_arr = np.ascontiguousarray(k_means, dtype=np.float32)
            rb_arr = np.ascontiguousarray(r_blocks, dtype=np.float32)
        else:
            km_arr, rb_arr = _compute_kv_block_bounds_np(k, bn)

    if use_native:
        lib = load_core_lib()
        fn = getattr(lib, "nexus_kv_prefill_flash_causal_f32", None) if lib is not None else None
        if fn is not None and bn == 64:
            # W1 native layout: q/out [Q, H_q, D], k/v [KV, H_kv, D], k_means [H_kv, n_kb, D], r_blocks [H_kv, n_kb]
            q_n = np.ascontiguousarray(q.transpose(1, 0, 2), dtype=np.float32)
            k_n = np.ascontiguousarray(k.transpose(1, 0, 2), dtype=np.float32)
            v_n = np.ascontiguousarray(v.transpose(1, 0, 2), dtype=np.float32)
            out_n = np.empty((q_len, hq, hd), dtype=np.float32)
            bt = ctypes.c_uint64(0)
            bk = ctypes.c_uint64(0)
            rc = int(
                fn(
                    q_n.ctypes.data,
                    k_n.ctypes.data,
                    v_n.ctypes.data,
                    0,  # kv_dtype=0 (FP32)
                    None,
                    None,
                    hq,
                    hkv,
                    q_len,
                    kv_len,
                    hd,
                    poff,
                    None,
                    ctypes.c_float(sc),
                    ctypes.c_float(0.0),  # logit_softcap
                    1 if causal else 0,
                    ctypes.c_float(eps),
                    km_arr.ctypes.data if (eps > 0.0 and km_arr is not None) else None,
                    rb_arr.ctypes.data if (eps > 0.0 and rb_arr is not None) else None,
                    out_n.ctypes.data,
                    ctypes.byref(bt),
                    ctypes.byref(bk),
                )
            )
            if rc == 0:
                return np.ascontiguousarray(out_n.transpose(1, 0, 2)), int(bt.value), int(bk.value)

    # Exact 2D-tiled online softmax FlashAttention-2 (FP64 accumulators -> FP32 output)
    out = np.zeros((hq, q_len, hd), dtype=np.float32)
    group_sz = hq // hkv
    n_kb = (kv_len + bn - 1) // bn
    blocks_total = 0
    blocks_kept = 0
    sc_f64 = np.float64(sc)

    for head_q in range(hq):
        head_kv = head_q // group_sz
        k_h = k[head_kv]
        v_h = v[head_kv]
        for q0 in range(0, q_len, bm):
            q1 = min(q_len, q0 + bm)
            qt = q1 - q0
            q_tile = q[head_q, q0:q1].astype(np.float64)
            q_pos = np.arange(poff + q0, poff + q1, dtype=np.int64)
            q_norms = np.linalg.norm(q_tile, axis=1) if eps > 0.0 else None

            m_i = np.full(qt, -np.inf, dtype=np.float64)
            l_i = np.zeros(qt, dtype=np.float64)
            acc = np.zeros((qt, hd), dtype=np.float64)

            max_q_pos = poff + q1 - 1
            min_q_pos = poff + q0

            for b in range(n_kb):
                blocks_total += 1
                k0 = b * bn
                k1 = min(kv_len, k0 + bn)
                # Causal upper-triangle block skip
                if causal and k0 > max_q_pos:
                    continue

                # Certified eps_mass Cauchy-Schwarz upper-bound block skip
                if eps > 0.0 and km_arr is not None and rb_arr is not None and np.all(l_i > 0.0):
                    assert q_norms is not None
                    ub_dot = q_tile @ km_arr[head_kv, b].astype(np.float64) + q_norms * np.float64(rb_arr[head_kv, b])
                    ub_score = ub_dot * sc_f64
                    # Sum over all skipped blocks stays strictly <= eps * final_denom
                    blk_len_f = np.float64(k1 - k0)
                    ub_mass = blk_len_f * np.exp(np.clip(ub_score - m_i, -700.0, 80.0))
                    per_blk_cap = (np.float64(eps) / np.float64(max(1, n_kb))) * l_i
                    if bool(np.all(ub_mass <= per_blk_cap)):
                        continue

                blocks_kept += 1
                k_tile = k_h[k0:k1].astype(np.float64)
                v_tile = v_h[k0:k1].astype(np.float64)
                scores = (q_tile @ k_tile.T) * sc_f64

                if causal and (k1 - 1) > min_q_pos:
                    k_pos = np.arange(k0, k1, dtype=np.int64)
                    mask = k_pos[None, :] > q_pos[:, None]
                    scores = np.where(mask, -np.inf, scores)

                row_max = np.max(scores, axis=1)
                m_new = np.maximum(m_i, row_max)
                valid_m = np.isfinite(m_new)
                alpha = np.where(
                    valid_m & np.isfinite(m_i),
                    np.exp(np.where(valid_m & np.isfinite(m_i), m_i - m_new, 0.0)),
                    0.0,
                )
                s_shift = np.where(np.isfinite(scores), scores - m_new[:, None], -np.inf)
                p = np.where(np.isfinite(s_shift), np.exp(np.clip(s_shift, -700.0, 0.0)), 0.0)
                l_i = l_i * alpha + np.sum(p, axis=1)
                acc = acc * alpha[:, None] + (p @ v_tile)
                m_i = m_new

            safe_l = np.where(l_i > 0.0, l_i, 1.0)
            tile_out = np.where((l_i > 0.0)[:, None], acc / safe_l[:, None], 0.0)
            out[head_q, q0:q1] = tile_out.astype(np.float32)

    return out, int(blocks_total), int(blocks_kept)


def ggml_try_flash_attn_prefill_f32(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    pos_offset: int = 0,
    scale: Optional[float] = None,
    causal: bool = True,
    out_layout: int = NEXUS_FA_OUT_LAYOUT_HQ_NQ_D,
) -> tuple[int, Optional[np.ndarray]]:
    """Optional GGML bridge wrapper for `nexus_ggml_try_flash_attn_prefill_f32`."""
    lib = load_core_lib()
    fn = getattr(lib, "nexus_ggml_try_flash_attn_prefill_f32", None) if lib is not None else None
    if fn is None:
        return (0, None)
    q_n = np.ascontiguousarray(np.ascontiguousarray(q_f32, dtype=np.float32).transpose(1, 0, 2))
    k_n = np.ascontiguousarray(np.ascontiguousarray(k_f32, dtype=np.float32).transpose(1, 0, 2))
    v_n = np.ascontiguousarray(np.ascontiguousarray(v_f32, dtype=np.float32).transpose(1, 0, 2))
    q_len, hq, hd = int(q_n.shape[0]), int(q_n.shape[1]), int(q_n.shape[2])
    kv_len, hkv = int(k_n.shape[0]), int(k_n.shape[1])
    sc = float(1.0 / np.sqrt(float(max(1, hd)))) if (scale is None or float(scale) <= 0.0) else float(scale)
    out_n = np.empty((q_len, hq, hd), dtype=np.float32)
    rc = int(
        fn(
            q_n.ctypes.data, k_n.ctypes.data, v_n.ctypes.data, 0, None, None,
            hq, hkv, q_len, kv_len, hd, max(0, int(pos_offset)), None,
            ctypes.c_float(sc), ctypes.c_float(0.0), 1 if causal else 0, ctypes.c_float(0.0),
            None, None, out_n.ctypes.data, None, None,
        )
    )
    if rc != 1:
        return (rc, None)
    out = np.ascontiguousarray(out_n.transpose(1, 0, 2)) if out_layout == NEXUS_FA_OUT_LAYOUT_HQ_NQ_D else out_n
    return (rc, out)


def sparse_ffn_prefill_q4_0_f32(
    w_gate_q4: bytes | bytearray | memoryview | np.ndarray,
    w_up_q4: bytes | bytearray | memoryview | np.ndarray,
    w_down_q4: bytes | bytearray | memoryview | np.ndarray,
    hidden: int,
    inter: int,
    x_f32: np.ndarray,
    *,
    tau_gate: float = 0.05,
    tau_out: float = 0.05,
    w_down_is_rowmajor: bool = False,
    use_native: bool = True,
) -> tuple[np.ndarray, int]:
    """Activation-sparse SwiGLU prefill FFN over Q4_0 weights `[inter, hidden]`.

    When `w_down_is_rowmajor=True` (`w_down_q4` has standard row-major shape `[hidden, inter]`),
    calls native `nexus_sparse_ffn_prefill_q4_0_f32` directly. Otherwise falls back to
    `sparse_ffn_q4_0_v2` (transposed `w_down_cols_q4`).
    Returns `(y_f32, active_neurons)`.
    """
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x.ndim == 1
    x2 = x[None, :] if is_1d else x.reshape(-1, int(hidden))
    M = int(x2.shape[0])
    if use_native and w_down_is_rowmajor and (int(hidden) % 32 == 0) and (int(inter) % 32 == 0):
        lib = load_core_lib()
        fn = getattr(lib, "nexus_sparse_ffn_prefill_q4_0_f32", None) if lib is not None else None
        if fn is not None:
            g_buf = _as_readonly_u8(w_gate_q4)
            u_buf = _as_readonly_u8(w_up_q4)
            d_buf = _as_readonly_u8(w_down_q4)
            y = np.zeros((M, int(hidden)), dtype=np.float32)
            active = ctypes.c_uint64(0)
            total = ctypes.c_uint64(0)
            rc = int(
                fn(
                    g_buf.ctypes.data,
                    u_buf.ctypes.data,
                    d_buf.ctypes.data,
                    int(inter),
                    int(hidden),
                    x2.ctypes.data,
                    M,
                    ctypes.c_float(float(tau_out)),
                    y.ctypes.data,
                    ctypes.byref(active),
                    ctypes.byref(total),
                )
            )
            if rc == 0:
                return (y[0] if is_1d else y.reshape(x.shape)), int(active.value)
    if w_down_is_rowmajor:
        # Pure-NumPy exact row-major Q4_0 fallback when native disabled/unavailable
        wg = _dequant_q4_0_np(_as_readonly_u8(w_gate_q4), int(inter), int(hidden))
        wu = _dequant_q4_0_np(_as_readonly_u8(w_up_q4), int(inter), int(hidden))
        wd = _dequant_q4_0_np(_as_readonly_u8(w_down_q4), int(hidden), int(inter))
        g = x2 @ wg.T
        u = x2 @ wu.T
        act = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u
        thr = float(tau_out)
        if thr > 0.0:
            mask = np.max(np.abs(act), axis=0) > thr
            y = act[:, mask] @ wd[:, mask].T if np.any(mask) else np.zeros((M, int(hidden)), dtype=np.float32)
            active_n = int(M * int(np.sum(mask)))
        else:
            y = act @ wd.T
            active_n = int(M * int(inter))
        return (y[0] if is_1d else y.reshape(x.shape)).astype(np.float32), active_n
    y_fb, active_fb = sparse_ffn_q4_0_v2(
        w_gate_q4, w_up_q4, w_down_q4, int(hidden), int(inter), x, tau=float(tau_out), tau_gate=float(tau_gate)
    )
    return y_fb, int(active_fb)


def write_layer_slab(
    path: str | os.PathLike[str],
    records: Iterable[dict | tuple],
    *,
    codec: int = NXLS_CODEC_RAW,
    allow_zlib_fallback: bool = False,
    flags: int = 0,
    use_native: bool = True,
) -> dict[str, int | str]:
    """Write an `NXLS4300` elastic layer slab (native writer or exact pure-Python fallback).

    Each item in `records` may be:
      - a dict: `{"record_id": int, "data": bytes|ndarray, "codec": int, "dtype_tag": int, "rows": int, "cols": int, "flags": int}`
      - a tuple: `(record_id, data)`, `(record_id, data, dtype_tag, rows, cols)`,
        or `(record_id, data, codec, dtype_tag, rows, cols, flags)`.
    """
    dst_path = Path(path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    norm_records: list[tuple[int, bytes, int, int, int, int, int]] = []
    for item in records:
        if isinstance(item, dict):
            rid = int(item["record_id"])
            raw_obj = item["data"]
            rec_codec = int(item.get("codec", codec))
            dtype_tag = int(item.get("dtype_tag", NXLS_DTYPE_RAW))
            rows = int(item.get("rows", 0))
            cols = int(item.get("cols", 0))
            rflags = int(item.get("flags", 0))
        elif isinstance(item, tuple):
            if len(item) == 2:
                rid, raw_obj = int(item[0]), item[1]
                rec_codec, dtype_tag, rows, cols, rflags = int(codec), NXLS_DTYPE_RAW, 0, 0, 0
            elif len(item) == 5:
                rid, raw_obj, dtype_tag, rows, cols = (
                    int(item[0]), item[1], int(item[2]), int(item[3]), int(item[4])
                )
                rec_codec, rflags = int(codec), 0
            elif len(item) == 7:
                rid, raw_obj, rec_codec, dtype_tag, rows, cols, rflags = (
                    int(item[0]), item[1], int(item[2]), int(item[3]),
                    int(item[4]), int(item[5]), int(item[6]),
                )
            else:
                raise ValueError(f"Unsupported layer slab record tuple length {len(item)}")
        else:
            raise TypeError(f"Unsupported layer slab record type {type(item).__name__}")

        if isinstance(raw_obj, np.ndarray):
            raw_bytes = np.ascontiguousarray(raw_obj).tobytes()
        elif isinstance(raw_obj, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(raw_obj)
        else:
            raise TypeError(f"Record data must be bytes-like or ndarray, got {type(raw_obj).__name__}")
        norm_records.append((rid, raw_bytes, rec_codec, dtype_tag, rows, cols, rflags))

    if use_native and all(rc_item[2] in (NXLS_CODEC_RAW, NXLS_CODEC_NXAR) for rc_item in norm_records):
        lib = load_core_lib()
        req = (
            "nexus_layer_slab_writer_create",
            "nexus_layer_slab_writer_append",
            "nexus_layer_slab_writer_finalize",
            "nexus_layer_slab_writer_free",
        )
        if lib is not None and all(hasattr(lib, nm) for nm in req):
            w = lib.nexus_layer_slab_writer_create(os.fspath(dst_path).encode("utf-8"))
            if w:
                total_disk = ctypes.c_uint64(0)
                total_raw_c = ctypes.c_uint64(0)
                ok = True
                try:
                    for rid, raw_bytes, rec_codec, dtype_tag, rows, cols, rflags in norm_records:
                        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                        rc = int(
                            lib.nexus_layer_slab_writer_append(
                                w,
                                int(rid),
                                int(rec_codec),
                                int(dtype_tag),
                                int(rows),
                                int(cols),
                                buf.ctypes.data if buf.size else 0,
                                int(len(raw_bytes)),
                                int(rflags),
                            )
                        )
                        if rc != 0:
                            ok = False
                            break
                    if ok and int(
                        lib.nexus_layer_slab_writer_finalize(
                            w, ctypes.byref(total_disk), ctypes.byref(total_raw_c)
                        )
                    ) == 0:
                        return {
                            "path": str(dst_path),
                            "num_records": len(norm_records),
                            "slab_disk_bytes": int(dst_path.stat().st_size) if dst_path.is_file() else int(total_disk.value),
                            "slab_raw_bytes": int(total_raw_c.value),
                            "backend": "native",
                        }
                finally:
                    lib.nexus_layer_slab_writer_free(w)

    # Pure-Python NXLS4300 atomic writer matching W3 C++ layout (64B header + 64B-aligned payloads + 64B index)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    descs: list[bytes] = []
    total_raw = 0
    total_disk = 0
    try:
        with open(tmp_path, "wb") as f:
            f.write(b"\x00" * NXLS_HEADER_SIZE)
            cur_off = NXLS_HEADER_SIZE
            for rid, raw_bytes, rec_codec, dtype_tag, rows, cols, rflags in norm_records:
                raw_len = len(raw_bytes)
                eff_codec = NXLS_CODEC_RAW
                payload = raw_bytes
                eff_flags = int(rflags)
                if rec_codec == NXLS_CODEC_ZLIB or (rec_codec == NXLS_CODEC_NXAR and allow_zlib_fallback):
                    comp = zlib.compress(raw_bytes, level=1)
                    if len(comp) < raw_len:
                        payload = comp
                        eff_codec = NXLS_CODEC_ZLIB
                    else:
                        eff_flags |= 2  # NEXUS_LAYER_REC_FLAG_RAW_FALLBACK
                elif rec_codec == NXLS_CODEC_NXAR:
                    eff_flags |= 2
                pad_n = (64 - (cur_off & 63)) & 63
                if pad_n:
                    f.write(b"\x00" * pad_n)
                    cur_off += pad_n
                file_off = cur_off
                f.write(payload)
                disk_len = len(payload)
                crc = zlib.crc32(payload) & 0xFFFFFFFF
                cur_off += disk_len
                total_raw += raw_len
                total_disk += disk_len
                descs.append(
                    _NXLS_DESC_V43.pack(
                        int(rid),
                        int(eff_codec),
                        int(dtype_tag),
                        int(rows),
                        int(cols),
                        int(file_off),
                        int(disk_len),
                        int(raw_len),
                        int(crc),
                        int(eff_flags),
                        0,
                    )
                )
            pad_dir = (64 - (cur_off & 63)) & 63
            if pad_dir:
                f.write(b"\x00" * pad_dir)
                cur_off += pad_dir
            dir_offset = cur_off
            dir_blob = b"".join(descs)
            f.write(dir_blob)
            idx_crc = zlib.crc32(dir_blob) & 0xFFFFFFFF

            hdr_wo_crc = _NXLS_HDR_V43.pack(
                NXLS_MAGIC_V43,
                NXLS_VERSION_V43,
                int(flags),
                len(norm_records),
                int(dir_offset),
                int(total_disk),
                int(total_raw),
                int(idx_crc),
                0,
                0,
                0,
            )
            hcrc = _nxls_hdr_crc32(hdr_wo_crc)
            hdr = _NXLS_HDR_V43.pack(
                NXLS_MAGIC_V43,
                NXLS_VERSION_V43,
                int(flags),
                len(norm_records),
                int(dir_offset),
                int(total_disk),
                int(total_raw),
                int(idx_crc),
                0,
                0,
                int(hcrc),
            )
            f.seek(0)
            f.write(hdr)
            f.flush()
        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return {
        "path": str(dst_path),
        "num_records": len(norm_records),
        "slab_disk_bytes": int(dst_path.stat().st_size),
        "slab_raw_bytes": int(total_raw),
        "backend": "python",
    }


class NativeLayerStreamer:
    """Double-buffered, RAM-capped `NXLS4300` elastic layer streamer.

    Prefers native C++20 `nexus_layer_streamer_*` when present and compatible,
    otherwise runs an exact pure-Python `ThreadPoolExecutor` double-buffered ring
    enforcing `ram_bytes_peak <= ram_budget_bytes` and CRC32 integrity verification.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        ram_budget_bytes: int,
        *,
        num_slots: int = 2,
        io_threads: int = 1,
        verify_crc: bool = True,
        use_native: bool = True,
    ) -> None:
        self.path = str(path)
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.num_slots = max(1, int(num_slots))
        self.io_threads = max(1, int(io_threads))
        self.verify_crc = bool(verify_crc)
        self._closed = False
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._native_lib: Optional[ctypes.CDLL] = None
        self._native_handle: Optional[int] = None
        self._backend = "python"

        # Try native streamer if all required exports are bound and open succeeds.
        if use_native:
            lib = load_core_lib()
            req = (
                "nexus_layer_streamer_open",
                "nexus_layer_streamer_prefetch",
                "nexus_layer_streamer_prefetch_batch",
                "nexus_layer_streamer_acquire",
                "nexus_layer_streamer_release",
                "nexus_layer_streamer_record_count",
                "nexus_layer_streamer_get_record_desc",
                "nexus_layer_streamer_stats",
                "nexus_layer_streamer_close",
            )
            if lib is not None and all(hasattr(lib, nm) for nm in req):
                path_b = self.path.encode("utf-8")
                v_crc = 1 if self.verify_crc else 0
                h = None
                open_ex = getattr(lib, "nexus_layer_streamer_open_ex", None)
                if open_ex is not None:
                    h = open_ex(
                        path_b,
                        int(self.ram_budget_bytes),
                        int(self.num_slots),
                        int(self.io_threads),
                        v_crc,
                    )
                if not h:
                    h = lib.nexus_layer_streamer_open(
                        path_b,
                        int(self.ram_budget_bytes),
                        v_crc,
                    )
                if h:
                    self._native_lib = lib
                    self._native_handle = int(h)
                    self._backend = "native"
                    self._fn_acquire_ptr = getattr(lib, "nexus_layer_streamer_acquire_ptr", None)
                    return

        # Pure-Python NXLS4300 streamer fallback (exact W3 64B header + 64B index)
        self._fp = open(self.path, "rb")
        try:
            self._slab_file_bytes = int(os.fstat(self._fp.fileno()).st_size)
            if self._slab_file_bytes < NXLS_HEADER_SIZE:
                raise ValueError(f"NXLS4300 file too small: {self._slab_file_bytes} bytes")
            hdr = self._fp.read(NXLS_HEADER_SIZE)
            magic, ver, _flags, n_rec, dir_off, _tot_disk, _tot_raw, idx_crc, _r0, _r1, hcrc = (
                _NXLS_HDR_V43.unpack(hdr)
            )
            if magic != NXLS_MAGIC_V43:
                raise ValueError(f"Invalid NXLS magic {magic!r}, expected {NXLS_MAGIC_V43!r}")
            if ver != NXLS_VERSION_V43:
                raise ValueError(f"Unsupported NXLS version {ver}")
            if self.verify_crc and _nxls_hdr_crc32(hdr) != (hcrc & 0xFFFFFFFF):
                raise ValueError("NXLS4300 header CRC32 mismatch")
            dir_bytes = n_rec * _NXLS_DESC_V43.size
            if dir_off + dir_bytes > self._slab_file_bytes:
                raise ValueError("NXLS4300 directory bounds invalid")
            self._fp.seek(dir_off)
            dir_blob = self._fp.read(dir_bytes)
            if self.verify_crc and n_rec > 0 and (zlib.crc32(dir_blob) & 0xFFFFFFFF) != (idx_crc & 0xFFFFFFFF):
                raise ValueError("NXLS4300 index CRC32 mismatch")
            self._descs: list[dict[str, int]] = []
            self._by_id: dict[int, dict[str, int]] = {}
            self._slab_raw_bytes = 0
            for i in range(n_rec):
                vals = _NXLS_DESC_V43.unpack_from(dir_blob, i * _NXLS_DESC_V43.size)
                d = {
                    "record_id": int(vals[0]),
                    "codec": int(vals[1]),
                    "dtype_tag": int(vals[2]),
                    "rows": int(vals[3]),
                    "cols": int(vals[4]),
                    "file_offset": int(vals[5]),
                    "disk_bytes": int(vals[6]),
                    "raw_bytes": int(vals[7]),
                    "crc32": int(vals[8]) & 0xFFFFFFFF,
                    "flags": int(vals[9]),
                }
                self._descs.append(d)
                self._by_id[d["record_id"]] = d
                self._slab_raw_bytes += d["raw_bytes"]
        except Exception:
            self._fp.close()
            raise

        self._executor = ThreadPoolExecutor(max_workers=self.io_threads, thread_name_prefix="nxls-io")
        self._resident: OrderedDict[int, list] = OrderedDict()  # rid -> [raw_bytes, refcount]
        self._inflight: dict[int, tuple[Future, int]] = {}      # rid -> (future, reserved_bytes)
        self._ram_bytes_current = 0
        self._ram_bytes_peak = 0
        self._disk_bytes_read = 0
        self._raw_bytes_served = 0
        self._prefetch_submitted = 0
        self._prefetch_hits = 0
        self._hot_hits = 0
        self._cold_faults = 0
        self._crc_checks = 0
        self._crc_errors = 0
        self._io_wait_ms = 0.0
        self._nxar_decode_ms = 0.0

    @property
    def backend(self) -> str:
        return self._backend

    def __enter__(self) -> "NativeLayerStreamer":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def record_count(self) -> int:
        if self._native_handle is not None and self._native_lib is not None:
            return int(self._native_lib.nexus_layer_streamer_record_count(self._native_handle))
        return len(self._descs)

    def get_record_desc(self, index: int) -> dict[str, int]:
        if self._native_handle is not None and self._native_lib is not None:
            d = NexusLayerRecordDescC()
            rc = int(
                self._native_lib.nexus_layer_streamer_get_record_desc(
                    self._native_handle, int(index), ctypes.byref(d)
                )
            )
            if rc != 0:
                raise IndexError(f"Record index {index} out of range (rc={rc})")
            return _nxls_desc_to_dict(d)
        return dict(self._descs[int(index)])

    def find_record_desc(self, record_id: int) -> Optional[dict[str, int]]:
        rid = int(record_id)
        if self._native_handle is not None and self._native_lib is not None:
            n = self.record_count()
            for i in range(n):
                d = self.get_record_desc(i)
                if d["record_id"] == rid:
                    return d
            return None
        d = self._by_id.get(rid)
        return dict(d) if d is not None else None

    def _evict_locked(self, need_bytes: int, *, respect_slots: bool = False) -> None:
        while self._resident:
            over_budget = (self._ram_bytes_current + need_bytes) > self.ram_budget_bytes
            over_slots = respect_slots and (len(self._resident) + len(self._inflight)) >= self.num_slots
            if not over_budget and not over_slots:
                break
            evict_rid: Optional[int] = None
            for k, entry in self._resident.items():
                if entry[1] == 0:
                    evict_rid = k
                    break
            if evict_rid is None:
                break
            ev = self._resident.pop(evict_rid)
            self._ram_bytes_current -= len(ev[0])

    def _read_and_decode(self, d: dict[str, int]) -> tuple[bytes, float]:
        with self._io_lock:
            self._fp.seek(d["file_offset"])
            payload = self._fp.read(d["disk_bytes"])
        if len(payload) != d["disk_bytes"]:
            raise IOError(f"Short read for record_id={d['record_id']}: {len(payload)} != {d['disk_bytes']}")
        t_dec0 = time.perf_counter()
        if self.verify_crc:
            got_crc = zlib.crc32(payload) & 0xFFFFFFFF
            with self._lock:
                self._crc_checks += 1
                if got_crc != d["crc32"]:
                    self._crc_errors += 1
                    raise ValueError(
                        f"NXLS4300 CRC32 mismatch on record_id={d['record_id']}: "
                        f"got 0x{got_crc:08x} != expected 0x{d['crc32']:08x}"
                    )
        codec = d["codec"]
        if codec == NXLS_CODEC_RAW:
            raw = payload
        elif codec == NXLS_CODEC_ZLIB:
            raw = zlib.decompress(payload)
        elif codec == NXLS_CODEC_NXAR:
            raw_u8 = np.frombuffer(payload, dtype=np.uint8)
            lib = load_core_lib()
            fn = getattr(lib, "nexus_rans_lohi_decode_bf16_ex", None) if lib is not None else None
            if fn is None or (d["raw_bytes"] & 1) != 0:
                raise RuntimeError(f"NXAR decoder unavailable for record_id={d['record_id']}")
            out_u16 = np.empty(d["raw_bytes"] // 2, dtype=np.uint16)
            out_elems = ctypes.c_uint64(0)
            rc = int(
                fn(
                    raw_u8.ctypes.data, int(raw_u8.size),
                    out_u16.ctypes.data, int(out_u16.size),
                    ctypes.byref(out_elems), 0, 1,
                )
            )
            if rc != 0:
                raise ValueError(f"NXAR decode failed for record_id={d['record_id']} rc={rc}")
            raw = out_u16.tobytes()
        else:
            raise ValueError(f"Unsupported NXLS4300 codec={codec}")
        dec_ms = (time.perf_counter() - t_dec0) * 1e3 if codec != NXLS_CODEC_RAW else 0.0
        if len(raw) != d["raw_bytes"]:
            raise ValueError(
                f"NXLS4300 decoded size mismatch for record_id={d['record_id']}: {len(raw)} != {d['raw_bytes']}"
            )
        with self._lock:
            self._disk_bytes_read += d["disk_bytes"]
            self._nxar_decode_ms += dec_ms
        return raw, dec_ms

    def prefetch(self, record_id: int) -> bool:
        rid = int(record_id)
        if self._closed:
            return False
        if self._native_handle is not None and self._native_lib is not None:
            return int(self._native_lib.nexus_layer_streamer_prefetch(self._native_handle, rid)) == 0
        with self._lock:
            d = self._by_id.get(rid)
            if d is None:
                return False
            if rid in self._resident:
                self._resident.move_to_end(rid)
                return True
            if rid in self._inflight:
                return True
            need = d["raw_bytes"]
            if need > self.ram_budget_bytes:
                return False
            self._evict_locked(need, respect_slots=True)
            if self._ram_bytes_current + need > self.ram_budget_bytes:
                return False
            self._ram_bytes_current += need
            if self._ram_bytes_current > self._ram_bytes_peak:
                self._ram_bytes_peak = self._ram_bytes_current
            self._prefetch_submitted += 1
            fut = self._executor.submit(self._read_and_decode, d)
            self._inflight[rid] = (fut, need)
            return True

    def prefetch_batch(self, record_ids: Sequence[int]) -> int:
        if self._closed or not record_ids:
            return 0
        if self._native_handle is not None and self._native_lib is not None:
            arr = np.ascontiguousarray([int(r) for r in record_ids], dtype=np.uint64)
            rc = int(
                self._native_lib.nexus_layer_streamer_prefetch_batch(
                    self._native_handle, arr.ctypes.data, int(arr.size)
                )
            )
            return int(arr.size) if rc == 0 else 0
        ok = 0
        for rid in record_ids:
            if self.prefetch(int(rid)):
                ok += 1
        return ok

    def acquire(self, record_id: int) -> tuple[bytes, dict[str, int]]:
        rid = int(record_id)
        if self._closed:
            raise RuntimeError("NativeLayerStreamer is closed")
        if self._native_handle is not None and self._native_lib is not None:
            ptr = ctypes.c_void_p(0)
            out_bytes = ctypes.c_uint64(0)
            dtype_tag = ctypes.c_uint32(0)
            rows = ctypes.c_uint32(0)
            cols = ctypes.c_uint32(0)
            rc = int(
                self._native_lib.nexus_layer_streamer_acquire(
                    self._native_handle,
                    rid,
                    ctypes.byref(ptr),
                    ctypes.byref(out_bytes),
                    ctypes.byref(dtype_tag),
                    ctypes.byref(rows),
                    ctypes.byref(cols),
                )
            )
            if rc != 0:
                raise RuntimeError(f"nexus_layer_streamer_acquire({rid}) failed rc={rc}")
            nbytes = int(out_bytes.value)
            raw = ctypes.string_at(ptr.value, nbytes) if (ptr.value and nbytes > 0) else b""
            desc = {
                "record_id": rid,
                "codec": 0,
                "dtype_tag": int(dtype_tag.value),
                "rows": int(rows.value),
                "cols": int(cols.value),
                "file_offset": 0,
                "disk_bytes": nbytes,
                "raw_bytes": nbytes,
                "crc32": 0,
                "flags": 0,
            }
            return raw, desc

        with self._lock:
            d = self._by_id.get(rid)
            if d is None:
                raise KeyError(f"Unknown NXLS4300 record_id={rid}")
            ent = self._resident.get(rid)
            if ent is not None:
                ent[1] += 1
                self._resident.move_to_end(rid)
                self._hot_hits += 1
                self._raw_bytes_served += len(ent[0])
                return ent[0], dict(d)
            infl = self._inflight.pop(rid, None)

        if infl is not None:
            fut, reserved = infl
            t0 = time.perf_counter()
            try:
                raw, _dec_ms = fut.result()
            except Exception:
                with self._lock:
                    self._ram_bytes_current = max(0, self._ram_bytes_current - reserved)
                raise
            wait_ms = (time.perf_counter() - t0) * 1e3
            with self._lock:
                self._io_wait_ms += wait_ms
                self._prefetch_hits += 1
                self._raw_bytes_served += len(raw)
                # Reserved bytes already charged when prefetch was submitted
                self._resident[rid] = [raw, 1]
                self._resident.move_to_end(rid)
                return raw, dict(d)

        # Cold fault: evict LRU unpinned records before reading from disk
        with self._lock:
            need = d["raw_bytes"]
            if need > self.ram_budget_bytes:
                raise MemoryError(
                    f"NXLS4300 record_id={rid} ({need}B) exceeds ram_budget_bytes ({self.ram_budget_bytes}B)"
                )
            self._evict_locked(need, respect_slots=False)
            if self._ram_bytes_current + need > self.ram_budget_bytes:
                raise MemoryError(
                    f"Cannot fit record_id={rid} ({need}B) inside ram_budget_bytes "
                    f"({self.ram_budget_bytes}B; {self._ram_bytes_current}B pinned)"
                )
            self._ram_bytes_current += need
            if self._ram_bytes_current > self._ram_bytes_peak:
                self._ram_bytes_peak = self._ram_bytes_current

        t0 = time.perf_counter()
        try:
            raw, _dec_ms = self._read_and_decode(d)
        except Exception:
            with self._lock:
                self._ram_bytes_current = max(0, self._ram_bytes_current - need)
            raise
        wait_ms = (time.perf_counter() - t0) * 1e3
        with self._lock:
            self._io_wait_ms += wait_ms
            self._cold_faults += 1
            self._raw_bytes_served += len(raw)
            self._resident[rid] = [raw, 1]
            self._resident.move_to_end(rid)
            return raw, dict(d)

    def acquire_view(self, record_id: int) -> tuple[memoryview, int]:
        """Acquire a zero-copy `(memoryview, dtype_tag)` valid until `release(record_id)`."""
        rid = int(record_id)
        if self._closed:
            raise RuntimeError("NativeLayerStreamer is closed")
        if self._native_handle is not None and self._native_lib is not None:
            fn_ptr = getattr(self, "_fn_acquire_ptr", None)
            if fn_ptr is not None:
                ptr = ctypes.c_void_p(0)
                out_bytes = ctypes.c_uint64(0)
                out_dtype = ctypes.c_int32(0)
                rc = int(
                    fn_ptr(
                        self._native_handle,
                        rid,
                        ctypes.byref(ptr),
                        ctypes.byref(out_bytes),
                        ctypes.byref(out_dtype),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"nexus_layer_streamer_acquire_ptr({rid}) failed rc={rc}")
                nbytes = int(out_bytes.value)
                if ptr.value and nbytes > 0:
                    arr_c = (ctypes.c_uint8 * nbytes).from_address(int(ptr.value))
                    return memoryview(arr_c), int(out_dtype.value)
                return memoryview(b""), int(out_dtype.value)
        raw, desc = self.acquire(rid)
        return memoryview(raw), int(desc.get("dtype_tag", 0))

    def release(self, record_id: int) -> None:
        rid = int(record_id)
        if self._native_handle is not None and self._native_lib is not None:
            self._native_lib.nexus_layer_streamer_release(self._native_handle, rid)
            return
        with self._lock:
            ent = self._resident.get(rid)
            if ent is not None and ent[1] > 0:
                ent[1] -= 1

    def stats(self) -> dict[str, int | float | str]:
        if self._native_handle is not None and self._native_lib is not None:
            s = NexusLayerStreamerStatsC()
            self._native_lib.nexus_layer_streamer_stats(self._native_handle, ctypes.byref(s))
            return _nxls_stats_to_dict(s, "native")
        with self._lock:
            return {
                "ram_bytes_current": int(self._ram_bytes_current),
                "ram_bytes_peak": int(self._ram_bytes_peak),
                "ram_budget_bytes": int(self.ram_budget_bytes),
                "slab_disk_bytes": int(self._slab_file_bytes),
                "slab_raw_bytes": int(self._slab_raw_bytes),
                "num_records": len(self._descs),
                "disk_bytes_read": int(self._disk_bytes_read),
                "raw_bytes_served": int(self._raw_bytes_served),
                "prefetch_submitted": int(self._prefetch_submitted),
                "prefetch_hits": int(self._prefetch_hits),
                "hot_hits": int(self._hot_hits),
                "cold_faults": int(self._cold_faults),
                "crc_checks": int(self._crc_checks),
                "crc_errors": int(self._crc_errors),
                "io_wait_ms": float(self._io_wait_ms),
                "nxar_decode_ms": float(self._nxar_decode_ms),
                "backend": "python",
            }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._native_handle is not None and self._native_lib is not None:
            try:
                self._native_lib.nexus_layer_streamer_close(self._native_handle)
            finally:
                self._native_handle = None
                self._native_lib = None
            return
        with self._lock:
            infl = list(self._inflight.values())
            self._inflight.clear()
        for fut, _reserved in infl:
            fut.cancel()
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        with self._lock:
            self._resident.clear()
            self._ram_bytes_current = 0
        try:
            self._fp.close()
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _unwrap_cloud_handle(handle) -> int:
    if handle is None:
        return 0
    raw = getattr(handle, "_handle", handle)
    return int(raw) if raw else 0


def gpu_gqa_prefill_flash_causal_f32(
    cloud_handle,
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    pos_offset: int = 0,
    scale: Optional[float] = None,
    eps_mass: float = 0.0,
    logit_softcap: float = 0.0,
    causal: bool = True,
    use_bf16io: bool = False,
) -> Optional[np.ndarray]:
    """Optional GPU OpenCL Part34 causal GQA FlashAttention-2 prefill (`[H_q, Q, D]`)."""
    if float(eps_mass) > 0.0:
        return None
    h = _unwrap_cloud_handle(cloud_handle)
    lib = load_cloud_lib()
    fn = getattr(lib, "nexus_gpu_gqa_prefill_flash_causal_f32", None) if lib is not None else None
    if not h or fn is None:
        return None
    q_n = np.ascontiguousarray(np.ascontiguousarray(q_f32, dtype=np.float32).transpose(1, 0, 2))
    k_n = np.ascontiguousarray(np.ascontiguousarray(k_f32, dtype=np.float32).transpose(1, 0, 2))
    v_n = np.ascontiguousarray(np.ascontiguousarray(v_f32, dtype=np.float32).transpose(1, 0, 2))
    q_len, hq, hd = int(q_n.shape[0]), int(q_n.shape[1]), int(q_n.shape[2])
    kv_len, hkv = int(k_n.shape[0]), int(k_n.shape[1])
    sc = float(1.0 / np.sqrt(float(max(1, hd)))) if (scale is None or float(scale) <= 0.0) else float(scale)
    out_n = np.empty((q_len, hq, hd), dtype=np.float32)
    rc = int(
        fn(
            ctypes.c_void_p(h),
            q_n.ctypes.data, k_n.ctypes.data, v_n.ctypes.data, out_n.ctypes.data,
            q_len, kv_len, hq, hkv, hd, max(0, int(pos_offset)),
            ctypes.c_float(sc), ctypes.c_float(float(logit_softcap)),
            1 if causal else 0, 1 if use_bf16io else 0,
        )
    )
    return np.ascontiguousarray(out_n.transpose(1, 0, 2)) if rc == 1 else None


def cloud_prefill_m_split_quant_f32(
    cloud_handle,
    tensor_id: int,
    x_f32: np.ndarray,
    rows: int,
    cols: int,
    *,
    qtype: int = NEXUS_QTYPE_Q4_0,
    w_host: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
    bias: Optional[np.ndarray] = None,
    add_to_y: bool = False,
    use_bf16io: bool = False,
    gpu_frac: float = -1.0,
    return_stats: bool = False,
) -> Any:
    """Optional hybrid M-split CPU+GPU quantized prefill GEMM (`gpu_frac < 0` = auto EMA)."""
    h = _unwrap_cloud_handle(cloud_handle)
    lib = load_cloud_lib()
    fn = getattr(lib, "nexus_cloud_prefill_m_split_quant_f32", None) if lib is not None else None
    if not h or fn is None:
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, int(cols))
    M = int(x2.shape[0])
    y = np.zeros((M, int(rows)), dtype=np.float32)
    w_buf = _as_readonly_u8(w_host) if w_host is not None else None
    b_buf = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None
    mg = ctypes.c_uint32(0)
    mc = ctypes.c_uint32(0)
    gm = ctypes.c_double(0.0)
    cm = ctypes.c_double(0.0)
    fg = float(gpu_frac) if float(gpu_frac) < 0.0 else float(np.clip(gpu_frac, 0.0, 1.0))
    rc = int(
        fn(
            ctypes.c_void_p(h), int(tensor_id), int(qtype),
            w_buf.ctypes.data if w_buf is not None else None,
            x2.ctypes.data, y.ctypes.data,
            M, int(rows), int(cols),
            b_buf.ctypes.data if b_buf is not None else None,
            1 if add_to_y else 0, 1 if use_bf16io else 0, ctypes.c_float(fg),
            ctypes.byref(mg), ctypes.byref(mc), ctypes.byref(gm), ctypes.byref(cm),
        )
    )
    if rc != 1:
        return None
    out = y.reshape(*orig_shape[:-1], int(rows))
    if return_stats:
        return out, {"m_gpu": int(mg.value), "m_cpu": int(mc.value), "gpu_ms": float(gm.value), "cpu_ms": float(cm.value)}
    return out


# ---------------------------------------------------------------------------
# NEXUS v44.0 SINGULARITY: Hybrid Frontier Kernel Bindings + NumPy Fallbacks
# ---------------------------------------------------------------------------
def hc_sinkhorn_f32(log_h: np.ndarray, *, iters: int = 20) -> np.ndarray:
    """Project `[T, C, C]` log mixing matrices onto the doubly-stochastic manifold."""
    arr = np.ascontiguousarray(log_h, dtype=np.float32)
    if arr.ndim == 2:
        arr2 = arr[None, :, :]
        squeeze = True
    elif arr.ndim == 3:
        arr2 = arr
        squeeze = False
    else:
        raise ValueError(f"hc_sinkhorn_f32 expects 2D or 3D array, got {arr.shape}")
    T, C, C2 = int(arr2.shape[0]), int(arr2.shape[1]), int(arr2.shape[2])
    if C != C2 or C == 0 or T == 0:
        raise ValueError(f"Invalid Sinkhorn matrix shape {arr2.shape}")
    lib = load_core_lib()
    fn = getattr(lib, "nexus_hc_sinkhorn_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty_like(arr2)
        if int(fn(arr2.ctypes.data, out.ctypes.data, T, C, int(iters))) == 0:
            return out[0] if squeeze else out
    # Exact NumPy fallback
    n_it = max(1, int(iters))
    m = np.max(arr2, axis=(1, 2), keepdims=True)
    m = np.where(np.isfinite(m), m, np.float32(0.0))
    h = np.exp(np.maximum(arr2 - m, np.float32(-80.0))) + np.float32(1e-12)
    for _ in range(n_it):
        rs = np.sum(h, axis=2, keepdims=True)
        h = h / np.where(rs > 0.0, rs, np.float32(C))
        cs = np.sum(h, axis=1, keepdims=True)
        h = h / np.where(cs > 0.0, cs, np.float32(C))
    out = np.ascontiguousarray(h, dtype=np.float32)
    return out[0] if squeeze else out


def hc_pre_mix_f32(streams: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Mix `[T, C, H]` hyper-connection streams by `[T, C]` alpha weights -> `[T, H]`."""
    s = np.ascontiguousarray(streams, dtype=np.float32)
    a = np.ascontiguousarray(alpha, dtype=np.float32)
    if s.ndim != 3 or a.ndim != 2 or s.shape[:2] != a.shape:
        raise ValueError(f"hc_pre_mix_f32 shape mismatch: streams={s.shape}, alpha={a.shape}")
    T, C, H = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
    lib = load_core_lib()
    fn = getattr(lib, "nexus_hc_pre_mix_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty((T, H), dtype=np.float32)
        if int(fn(s.ctypes.data, a.ctypes.data, out.ctypes.data, T, C, H)) == 0:
            return out
    return np.ascontiguousarray(np.einsum("tc,tch->th", a, s), dtype=np.float32)


def hc_post_mix_f32(
    streams: np.ndarray,
    h_res: np.ndarray,
    beta: np.ndarray,
    sub_out: np.ndarray,
) -> np.ndarray:
    """Apply `[T, C, C]` residual mixing + `[T, C]` sublayer scatter -> `[T, C, H]`."""
    s = np.ascontiguousarray(streams, dtype=np.float32)
    hr = np.ascontiguousarray(h_res, dtype=np.float32)
    b = np.ascontiguousarray(beta, dtype=np.float32)
    sub = np.ascontiguousarray(sub_out, dtype=np.float32)
    T, C, H = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
    if hr.shape != (T, C, C) or b.shape != (T, C) or sub.shape != (T, H):
        raise ValueError(
            f"hc_post_mix_f32 shape mismatch: s={s.shape} hr={hr.shape} b={b.shape} sub={sub.shape}"
        )
    lib = load_core_lib()
    fn = getattr(lib, "nexus_hc_post_mix_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty((T, C, H), dtype=np.float32)
        if int(fn(s.ctypes.data, hr.ctypes.data, b.ctypes.data, sub.ctypes.data, out.ctypes.data, T, C, H)) == 0:
            return out
    mixed = np.einsum("tpc,tch->tph", hr, s) + b[:, :, None] * sub[:, None, :]
    return np.ascontiguousarray(mixed, dtype=np.float32)


def sparse_indexer_topk_f32(
    q_idx: np.ndarray,
    k_idx: np.ndarray,
    w_idx: np.ndarray,
    *,
    budget_k: int = 2048,
    sink_tokens: int = 4,
    local_window: int = 64,
    pos_offset: int = 0,
    q_positions: Optional[np.ndarray] = None,
    causal: bool = True,
    max_out_k: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select sorted causal token indices per query using ReLU multi-head indexer scoring."""
    qi = np.ascontiguousarray(q_idx, dtype=np.float32)
    ki = np.ascontiguousarray(k_idx, dtype=np.float32)
    wi = np.ascontiguousarray(w_idx, dtype=np.float32)
    n_q, n_h, d_i = int(qi.shape[0]), int(qi.shape[1]), int(qi.shape[2])
    seq_len = int(ki.shape[0])
    cap = int(max_out_k) if max_out_k is not None else min(seq_len, max(1, int(sink_tokens) + int(local_window) + int(budget_k)))
    cap = max(1, min(cap, seq_len))
    out_idx = np.full((n_q, cap), -1, dtype=np.int32)
    out_cnt = np.zeros((n_q,), dtype=np.uint32)
    qp = np.ascontiguousarray(q_positions, dtype=np.int64) if q_positions is not None else None
    lib = load_core_lib()
    fn = getattr(lib, "nexus_sparse_indexer_topk_f32", None) if lib is not None else None
    if fn is not None:
        rc = int(
            fn(
                qi.ctypes.data, ki.ctypes.data, wi.ctypes.data,
                qp.ctypes.data if qp is not None else None,
                n_q, seq_len, n_h, d_i,
                int(budget_k), int(sink_tokens), int(local_window), int(pos_offset),
                1 if causal else 0,
                out_idx.ctypes.data, out_cnt.ctypes.data, cap,
            )
        )
        if rc == 0:
            return out_idx, out_cnt
    # Exact pure-NumPy fallback
    for q in range(n_q):
        q_pos = int(qp[q]) if qp is not None else (int(pos_offset) + q)
        limit = min(seq_len, q_pos + 1) if causal else seq_len
        if limit <= 0:
            continue
        sink_hi = min(int(sink_tokens), limit)
        loc_lo = max(0, limit - int(local_window)) if int(local_window) > 0 else limit
        if limit <= cap and limit <= int(sink_tokens) + int(local_window) + int(budget_k):
            out_idx[q, :limit] = np.arange(limit, dtype=np.int32)
            out_cnt[q] = limit
            continue
        mand = [t for t in range(limit) if t < sink_hi or t >= loc_lo]
        if len(mand) >= cap:
            keep_s = min(sink_hi, cap)
            sel = list(range(keep_s))
            rem_m = cap - keep_s
            if rem_m > 0 and loc_lo < limit:
                s_loc = max(loc_lo, limit - rem_m, keep_s)
                sel.extend(range(s_loc, limit))
            sel.sort()
            out_idx[q, : len(sel)] = np.asarray(sel, dtype=np.int32)
            out_cnt[q] = len(sel)
            continue
        sel = list(mand)
        room = cap - len(sel)
        take = min(max(0, int(budget_k)), room, max(0, loc_lo - sink_hi))
        if take > 0:
            k_mid = ki[sink_hi:loc_lo]  # [M, H, D]
            dots = np.maximum(0.0, np.einsum("hd,mhd->mh", qi[q], k_mid))
            scores = dots @ wi[q]
            order = np.argsort(-scores, kind="stable")[:take]
            sel.extend(int(sink_hi + o) for o in order.tolist())
        sel.sort()
        out_idx[q, : len(sel)] = np.asarray(sel, dtype=np.int32)
        out_cnt[q] = len(sel)
    return out_idx, out_cnt


def iq4_nl_dequant_f32(buf: bytes | bytearray | memoryview, rows: int, cols: int) -> np.ndarray:
    """Dequantize GGML IQ4_NL packed bytes using native kernel or exact NumPy fallback."""
    r_i, c_i = int(rows), int(cols)
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_iq4_nl_dequant_f32", None) if lib is not None else None
    if fn is not None and (c_i % 32) == 0:
        out = np.empty((r_i, c_i), dtype=np.float32)
        if int(fn(raw.ctypes.data, r_i, c_i, out.ctypes.data)) == 0:
            return out
    return _dequant_iq4_nl_np(buf, r_i, c_i)


class NativePleReader:
    """RAII ctypes wrapper around native positional bounded-RAM `NexusPleReader`."""

    def __init__(self, handle: int, lib: ctypes.CDLL, row_elems: int) -> None:
        self._handle: Optional[int] = int(handle)
        self._lib: Optional[ctypes.CDLL] = lib
        self.row_elems = int(row_elems)

    @property
    def is_native(self) -> bool:
        return bool(self._handle and self._lib is not None)

    @classmethod
    def open(
        cls,
        path: str,
        *,
        data_offset: int,
        n_rows: int,
        row_elems: int,
        ggml_type: int,
        max_cache_bytes: int,
    ) -> Optional[NativePleReader]:
        lib = load_core_lib()
        fn = getattr(lib, "nexus_ple_reader_open", None) if lib is not None else None
        if fn is None:
            return None
        h = fn(
            str(path).encode("utf-8"),
            int(data_offset),
            int(n_rows),
            int(row_elems),
            int(ggml_type),
            int(max_cache_bytes),
        )
        if not h:
            return None
        return cls(int(h), lib, row_elems)

    def read_rows_f32(self, row_ids: np.ndarray) -> np.ndarray:
        if not self.is_native:
            raise RuntimeError("NativePleReader is closed")
        assert self._lib is not None and self._handle is not None
        ids = np.ascontiguousarray(row_ids, dtype=np.uint32).ravel()
        out = np.empty((int(ids.size), self.row_elems), dtype=np.float32)
        if ids.size == 0:
            return out
        rc = int(self._lib.nexus_ple_reader_read_rows_f32(self._handle, ids.ctypes.data, int(ids.size), out.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"nexus_ple_reader_read_rows_f32 failed rc={rc}")
        return out

    def stats(self) -> dict[str, int]:
        if not self.is_native:
            return {}
        assert self._lib is not None and self._handle is not None
        st = NexusPleReaderStatsC()
        self._lib.nexus_ple_reader_stats(self._handle, ctypes.byref(st))
        return {
            "cache_hits": int(st.cache_hits),
            "cache_misses": int(st.cache_misses),
            "disk_bytes_read": int(st.disk_bytes_read),
            "ram_bytes_current": int(st.ram_bytes_current),
            "ram_budget_bytes": int(st.ram_budget_bytes),
            "n_rows": int(st.n_rows),
            "row_elems": int(st.row_elems),
            "ggml_type": int(st.ggml_type),
            "cache_slots": int(st.cache_slots),
        }

    def close(self) -> None:
        if self._handle and self._lib is not None:
            try:
                self._lib.nexus_ple_reader_close(self._handle)
            finally:
                self._handle = None
                self._lib = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def lora_add_f32(
    x_f32: np.ndarray,
    lora_a_f32: np.ndarray,
    lora_b_f32: np.ndarray,
    y_f32: np.ndarray,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """In-place non-destructive LoRA update: `y += scale * (x @ A^T) @ B^T`."""
    if float(scale) == 0.0:
        return y_f32
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    a = np.ascontiguousarray(lora_a_f32, dtype=np.float32)
    b = np.ascontiguousarray(lora_b_f32, dtype=np.float32)
    y = np.ascontiguousarray(y_f32, dtype=np.float32)
    orig_shape = y.shape
    x2 = x.reshape(-1, int(a.shape[1]))
    y2 = y.reshape(-1, int(b.shape[0]))
    M, in_d = int(x2.shape[0]), int(a.shape[1])
    rank, out_d = int(a.shape[0]), int(b.shape[0])
    lib = load_core_lib()
    fn = getattr(lib, "nexus_lora_add_f32", None) if lib is not None else None
    if fn is not None:
        rc = int(
            fn(
                x2.ctypes.data, a.ctypes.data, b.ctypes.data, y2.ctypes.data,
                M, in_d, rank, out_d, ctypes.c_float(float(scale)),
            )
        )
        if rc == 0:
            if y is not y_f32:
                y_f32[...] = y.reshape(orig_shape)
                return y_f32
            return y
    delta = (x2 @ a.T) * np.float32(scale)
    y2 += delta @ b.T
    if y is not y_f32:
        y_f32[...] = y.reshape(orig_shape)
        return y_f32
    return y


def cloud_prefill_m_split_bf16_x12_f32(
    cloud_handle,
    tensor_id: int,
    x_f32: np.ndarray,
    rows: int,
    cols: int,
    *,
    nx12_host: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
    bias: Optional[np.ndarray] = None,
    add_to_y: bool = False,
    gpu_frac: float = -1.0,
    return_stats: bool = False,
) -> Any:
    """Optional hybrid M-split CPU+GPU BF16-X12 prefill GEMM (`gpu_frac < 0` = auto EMA)."""
    h = _unwrap_cloud_handle(cloud_handle)
    lib = load_cloud_lib()
    fn = getattr(lib, "nexus_cloud_prefill_m_split_bf16_x12_f32", None) if lib is not None else None
    if not h or fn is None:
        return None
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, int(cols))
    M = int(x2.shape[0])
    y = np.zeros((M, int(rows)), dtype=np.float32)
    w_buf = _as_readonly_u8(nx12_host) if nx12_host is not None else None
    b_buf = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None
    mg = ctypes.c_uint32(0)
    mc = ctypes.c_uint32(0)
    gm = ctypes.c_double(0.0)
    cm = ctypes.c_double(0.0)
    fg = float(gpu_frac) if float(gpu_frac) < 0.0 else float(np.clip(gpu_frac, 0.0, 1.0))
    rc = int(
        fn(
            ctypes.c_void_p(h), int(tensor_id),
            w_buf.ctypes.data if w_buf is not None else None,
            x2.ctypes.data, y.ctypes.data,
            M, int(rows), int(cols),
            b_buf.ctypes.data if b_buf is not None else None,
            1 if add_to_y else 0, ctypes.c_float(fg),
            ctypes.byref(mg), ctypes.byref(mc), ctypes.byref(gm), ctypes.byref(cm),
        )
    )
    if rc != 1:
        return None
    out = y.reshape(*orig_shape[:-1], int(rows))
    if return_stats:
        return out, {"m_gpu": int(mg.value), "m_cpu": int(mc.value), "gpu_ms": float(gm.value), "cpu_ms": float(cm.value)}
    return out


# ---------------------------------------------------------------------------
# NEXUS v46.0 TRANSCENDENCE: E8 Lattice (NXQ2_E8), NXQ_MIX & Parseval KV
# ---------------------------------------------------------------------------
def _nxq_rademacher_signs(n: int) -> np.ndarray:
    cached = _NXQ_SIGN_CACHE.get(n)
    if cached is not None:
        return cached
    with np.errstate(over="ignore"):
        x = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x ^= _NXQ_SIGN_SEED
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    signs = np.where((x & np.uint64(1)) == 0, np.float32(1.0), np.float32(-1.0)).astype(np.float32)
    signs.setflags(write=False)
    if len(_NXQ_SIGN_CACHE) < 64:
        _NXQ_SIGN_CACHE[n] = signs
    return signs


def _ensure_e8_codebooks_np() -> tuple[np.ndarray, np.ndarray]:
    """Build canonical kE8C1[256][8] and kE8C2[256][8] int8 codebooks (bit-exact with C++)."""
    global _E8_C1_I8, _E8_C2_I8, _E8_C1_F32, _E8_C2_F32, _E8_T1_IDX_LUT
    if _E8_C1_I8 is not None and _E8_C2_I8 is not None:
        return _E8_C1_I8, _E8_C2_I8
    c1 = np.zeros((256, 8), dtype=np.int8)
    t1_lut = np.zeros((8, 8, 4), dtype=np.uint8)
    idx = 0
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                c1[idx, i] = np.int8(-64 if (s & 2) else 64)
                c1[idx, j] = np.int8(-64 if (s & 1) else 64)
                t1_lut[i, j, s] = np.uint8(idx)
                t1_lut[j, i, ((s & 1) << 1) | ((s >> 1) & 1)] = np.uint8(idx)
                idx += 1
    for m7 in range(128):
        pop = m7.bit_count() if hasattr(int, "bit_count") else bin(m7).count("1")
        m8 = m7 | ((pop & 1) << 7)
        for k in range(8):
            c1[idx, k] = np.int8(-32 if ((m8 >> k) & 1) else 32)
        idx += 1
    for i in range(8):
        for neg in (0, 1):
            p = 240 + (i << 1) + neg
            c1[p, i] = np.int8(-64 if neg else 64)
    c2 = ((c1.astype(np.int32) * 19) // 32).astype(np.int8)
    c1.setflags(write=False)
    c2.setflags(write=False)
    c1_f = (c1.astype(np.float32) * _NXQ2_E8_INV_SCALE).astype(np.float32)
    c2_f = (c2.astype(np.float32) * _NXQ2_E8_INV_SCALE).astype(np.float32)
    c1_f.setflags(write=False)
    c2_f.setflags(write=False)
    _E8_C1_I8 = c1
    _E8_C2_I8 = c2
    _E8_C1_F32 = c1_f
    _E8_C2_F32 = c2_f
    _E8_T1_IDX_LUT = t1_lut
    return c1, c2


def e8_get_codebook_i8() -> tuple[np.ndarray, np.ndarray]:
    """Return `(kE8C1, kE8C2)` int8 `[256, 8]` canonical E8 lattice codebooks."""
    lib = load_core_lib()
    fn = getattr(lib, "nexus_e8_get_codebook_i8", None) if lib is not None else None
    if fn is not None:
        c1 = np.empty((256, 8), dtype=np.int8)
        c2 = np.empty((256, 8), dtype=np.int8)
        if int(fn(c1.ctypes.data, c2.ctypes.data)) == 0:
            return c1, c2
    c1_ref, c2_ref = _ensure_e8_codebooks_np()
    return c1_ref.copy(), c2_ref.copy()


def _e8_3cands_indices_np(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact O(8) Type-1/2/3 candidate indices and dots for `v [N, 8]`."""
    _ensure_e8_codebooks_np()
    assert _E8_T1_IDX_LUT is not None
    N = int(v.shape[0])
    rows_ar = np.arange(N, dtype=np.int64)
    av = np.abs(v)

    top2 = np.argpartition(av, -2, axis=1)[:, -2:]
    i1 = np.minimum(top2[:, 0], top2[:, 1])
    j1 = np.maximum(top2[:, 0], top2[:, 1])
    vi = v[rows_ar, i1]
    vj = v[rows_ar, j1]
    s1 = ((vi < np.float32(0.0)).astype(np.int32) << 1) | (vj < np.float32(0.0)).astype(np.int32)
    idx_t1 = _E8_T1_IDX_LUT[i1, j1, s1]
    dot_t1 = np.abs(vi) + np.abs(vj)

    neg = (v < np.float32(0.0)).astype(np.int32)
    bits_w = (1 << np.arange(8, dtype=np.int32))[None, :]
    m8 = np.sum(neg * bits_w, axis=1)
    odd = (np.sum(neg, axis=1) & 1) != 0
    kmin = np.argmin(av, axis=1)
    m8_even = m8 ^ np.where(odd, 1 << kmin, 0)
    idx_t2 = (112 + (m8_even & 0x7F)).astype(np.uint8)
    dot_t2 = np.float32(0.5) * (np.sum(av, axis=1) - np.where(odd, np.float32(2.0) * av[rows_ar, kmin], np.float32(0.0)))

    imax = np.argmax(av, axis=1)
    vimax = v[rows_ar, imax]
    idx_t3 = (240 + (imax << 1) + (vimax < np.float32(0.0)).astype(np.int32)).astype(np.uint8)
    dot_t3 = np.abs(vimax)

    return idx_t1, dot_t1, idx_t2, dot_t2, idx_t3, dot_t3


def _e8_nearest_3cand_np(v: np.ndarray, alpha: np.float32) -> np.ndarray:
    """Return best single-shell index in `kE8C1` minimizing `||v - alpha * c / 64||^2`."""
    idx_t1, dot_t1, idx_t2, dot_t2, idx_t3, dot_t3 = _e8_3cands_indices_np(v)
    a2 = np.float32(2.0) * alpha
    aa = alpha * alpha
    sc1 = a2 * dot_t1 - np.float32(2.0) * aa
    sc2 = a2 * dot_t2 - np.float32(2.0) * aa
    sc3 = a2 * dot_t3 - aa
    best = np.where(sc1 >= sc2, idx_t1, idx_t2)
    best_sc = np.maximum(sc1, sc2)
    return np.where(sc3 > best_sc, idx_t3, best).astype(np.uint8)


def _e8_encode_blocks_np(w_blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode `[N_blk, 32]` float32 blocks -> `(d_f16 [N_blk], idx1 [N_blk,4], idx2 [N_blk,4], mse [N_blk])`."""
    _ensure_e8_codebooks_np()
    assert _E8_C1_F32 is not None and _E8_C2_F32 is not None
    n_blk = int(w_blk.shape[0])
    if n_blk == 0:
        return (
            np.empty(0, dtype=np.float16),
            np.empty((0, 4), dtype=np.uint8),
            np.empty((0, 4), dtype=np.uint8),
            np.empty(0, dtype=np.float32),
        )
    alpha2 = _NXQ2_E8_ALPHA2
    inv_1pa2 = np.float32(1.0) / (np.float32(1.0) + alpha2)
    rms = np.sqrt(np.mean(w_blk * w_blk, axis=1)).astype(np.float32)
    rms = np.where(np.isfinite(rms), rms, np.float32(0.0))

    best_mse = np.full(n_blk, np.float32(np.inf), dtype=np.float32)
    best_d = np.zeros(n_blk, dtype=np.float16)
    best_i1 = np.zeros((n_blk, 4), dtype=np.uint8)
    best_i2 = np.zeros((n_blk, 4), dtype=np.uint8)
    u_g = w_blk.reshape(n_blk * 4, 8)
    zero_mask = rms <= np.float32(0.0)

    for s_mul in (np.float32(1.40), np.float32(1.65), np.float32(1.90)):
        d_init = rms * s_mul
        inv_d = np.divide(np.float32(1.0), d_init, out=np.zeros_like(d_init), where=(d_init > np.float32(0.0)))
        v = u_g * np.repeat(inv_d, 4)[:, None]

        # 5-candidate O(8) 2-shell initialization (3 single-shell on v + 2 scaled on v/(1+a2)).
        c_t1, _, c_t2, _, c_t3, _ = _e8_3cands_indices_np(v)
        cs_t1, _, cs_t2, _, _, _ = _e8_3cands_indices_np(v * inv_1pa2)
        cands1 = (c_t1, c_t2, c_t3, cs_t1, cs_t2)

        cur_err = np.full(n_blk * 4, np.float32(np.inf), dtype=np.float32)
        cur_i1 = np.zeros(n_blk * 4, dtype=np.uint8)
        cur_i2 = np.zeros(n_blk * 4, dtype=np.uint8)
        for ci1 in cands1:
            r = v - _E8_C1_F32[ci1]
            ci2 = _e8_nearest_3cand_np(r, alpha2)
            diff = r - _E8_C2_F32[ci2]
            err = np.sum(diff * diff, axis=1)
            better = err < cur_err
            cur_err = np.where(better, err, cur_err)
            cur_i1 = np.where(better, ci1, cur_i1)
            cur_i2 = np.where(better, ci2, cur_i2)

        # 1 coordinate-descent refinement step.
        cur_i1 = _e8_nearest_3cand_np(v - _E8_C2_F32[cur_i2], np.float32(1.0))
        cur_i2 = _e8_nearest_3cand_np(v - _E8_C1_F32[cur_i1], alpha2)

        # LS FP16 scale refit per 32-weight block.
        q_unit = (_E8_C1_F32[cur_i1] + _E8_C2_F32[cur_i2]).reshape(n_blk, 32)
        denom = np.sum(q_unit * q_unit, axis=1)
        num = np.sum(w_blk * q_unit, axis=1)
        d_ls = np.divide(num, denom, out=np.zeros_like(num), where=(denom > np.float32(0.0)))
        d_ls = np.maximum(np.where(np.isfinite(d_ls), d_ls, np.float32(0.0)), np.float32(0.0))
        d_f16 = d_ls.astype(np.float16)
        d_dec = d_f16.astype(np.float32)
        d_dec = np.where(np.isfinite(d_dec), d_dec, np.float32(0.0))
        rec = q_unit * d_dec[:, None]
        mse = np.sum((w_blk - rec) ** 2, axis=1).astype(np.float32)

        win = mse < best_mse
        best_mse = np.where(win, mse, best_mse)
        best_d = np.where(win, d_f16, best_d)
        best_i1 = np.where(win[:, None], cur_i1.reshape(n_blk, 4), best_i1)
        best_i2 = np.where(win[:, None], cur_i2.reshape(n_blk, 4), best_i2)

    if np.any(zero_mask):
        best_d = np.where(zero_mask, np.float16(0.0), best_d)
        best_i1 = np.where(zero_mask[:, None], np.uint8(0), best_i1)
        best_i2 = np.where(zero_mask[:, None], np.uint8(0), best_i2)
        best_mse = np.where(zero_mask, np.float32(0.0), best_mse)
    return best_d, best_i1, best_i2, best_mse


def _pack_nxq2_e8_np(w_f32: np.ndarray, *, apply_fwht: bool = True) -> bytes:
    """Pack FP32 `[rows, cols]` into canonical NXQ2_E8 (10B / 32 weights = 2.50 bpw)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ2_E8 cols={cols} must be divisible by 32")
    n_blk = rows * (cols // 32)
    if n_blk == 0:
        return b""
    wb = _fwht32_np(w).reshape(n_blk, 32) if apply_fwht else w.reshape(n_blk, 32)
    d_f16, idx1, idx2, _mse = _e8_encode_blocks_np(wb)
    out = np.empty((n_blk, 10), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2::2] = idx1
    out[:, 3::2] = idx2
    return out.reshape(-1).tobytes()


def _dequant_nxq2_e8_np(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    *,
    inverse_fwht: bool = True,
) -> np.ndarray:
    """Dequantize canonical NXQ2_E8 (10B / 32 weights) with optional inverse FWHT-32."""
    _ensure_e8_codebooks_np()
    assert _E8_C1_F32 is not None and _E8_C2_F32 is not None
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ2_E8 cols={c_i} must be divisible by 32")
    n_blk = r_i * (c_i // 32)
    if n_blk == 0:
        return np.zeros((r_i, c_i), dtype=np.float32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_blk * 10).reshape(n_blk, 10)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    idx1 = raw[:, 2::2]
    idx2 = raw[:, 3::2]
    vals = (_E8_C1_F32[idx1] + _E8_C2_F32[idx2]).reshape(n_blk, 32) * d
    out = vals.reshape(r_i, c_i).astype(np.float32, copy=False)
    return _fwht32_np(out) if inverse_fwht else out


def nxq2_e8_pack_f32(w_f32: np.ndarray, *, apply_fwht: bool = True) -> bytes:
    """Pack FP32 2D weight matrix into NXQ2_E8 (`qtype=43`, 10B/32w = 2.50 bpw)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ2_E8 cols={cols} must be divisible by 32")
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq2_e8_pack_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty(rows * (cols // 32) * 10, dtype=np.uint8)
        if int(fn(w.ctypes.data, rows, cols, 1 if apply_fwht else 0, out.ctypes.data)) == 0:
            return out.tobytes()
    return _pack_nxq2_e8_np(w, apply_fwht=apply_fwht)


def nxq2_e8_dequant_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    *,
    inverse_fwht: bool = True,
) -> np.ndarray:
    """Dequantize NXQ2_E8 (`qtype=43`) packed bytes to FP32 `[rows, cols]`."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ2_E8 cols={c_i} must be divisible by 32")
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq2_e8_dequant_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty((r_i, c_i), dtype=np.float32)
        if int(fn(raw.ctypes.data, r_i, c_i, 1 if inverse_fwht else 0, out.ctypes.data)) == 0:
            return out
    return _dequant_nxq2_e8_np(buf, r_i, c_i, inverse_fwht=inverse_fwht)


def nxq2_e8_gemm_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    x_f32: np.ndarray,
    *,
    x_is_rotated: bool = False,
    outliers: Optional[NexusSparseOutliersC] = None,
    x_unrot: Optional[np.ndarray] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute `x @ W_nxq2_e8^T` (with optional pre-rotated X and CSR outliers)."""
    return nxq_gemm_f32(
        buf,
        rows,
        cols,
        x_f32,
        qtype=NEXUS_QTYPE_NXQ2_E8,
        x_is_rotated=x_is_rotated,
        outliers=outliers,
        x_unrot=x_unrot,
        out=out,
    )


def _align8(n: int) -> int:
    return (int(n) + 7) & ~7


def nxq_mix_calc_bytes_f32(rows: int, cols: int, top_p_4bit: float = 0.30, *, n4_blocks: Optional[int] = None) -> int:
    """Compute exact flat byte size for an `NXQ_MIX` (`qtype=44`) buffer (matches C++ ABI)."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ_MIX cols={c_i} must be divisible by 32")
    nb = c_i // 32
    n_blk = r_i * nb
    if n4_blocks is None:
        tp = float(min(1.0, max(0.0, top_p_4bit)))
        n4 = int(round(n_blk * tp))
    else:
        n4 = max(0, min(n_blk, int(n4_blocks)))
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_mix_calc_bytes", None) if lib is not None else None
    if fn is not None:
        val = int(fn(r_i, c_i, n4))
        if val > 0:
            return val
    n2 = n_blk - n4
    row_bmp_bytes = (nb + 7) >> 3
    row_off_bytes = (r_i + 1) * 8
    bitmap_bytes = _align8(r_i * row_bmp_bytes)
    return 32 + row_off_bytes + bitmap_bytes + n4 * 18 + n2 * 10


def _nxq_mix_pack_np(
    w_f32: np.ndarray,
    *,
    top_p_4bit: float = 0.30,
    apply_fwht: bool = True,
    select_mode: int = 0,
) -> bytes:
    """Pack FP32 `[rows, cols]` into bit-exact `NXQ_MIX` (`NXMX` v1) bytes."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ_MIX cols={cols} must be divisible by 32")
    nb_row = cols // 32
    n_blk = rows * nb_row
    tp = float(min(1.0, max(0.0, top_p_4bit)))
    n4 = int(round(n_blk * tp))
    n2 = n_blk - n4
    wb = _fwht32_np(w).reshape(n_blk, 32) if apply_fwht else w.reshape(n_blk, 32)

    raw_4h = np.frombuffer(_pack_nxq4_h_np(wb, apply_fwht=False), dtype=np.uint8).reshape(n_blk, 18)
    raw_e8 = np.frombuffer(_pack_nxq2_e8_np(wb, apply_fwht=False), dtype=np.uint8).reshape(n_blk, 10)

    is_4bit = np.zeros(n_blk, dtype=bool)
    if n4 >= n_blk:
        is_4bit[:] = True
    elif n4 > 0:
        if int(select_mode) != 0:
            rec_4h = _dequant_nxq4_h_np(raw_4h.tobytes(), n_blk, 32, inverse_fwht=False)
            rec_e8 = _dequant_nxq2_e8_np(raw_e8.tobytes(), n_blk, 32, inverse_fwht=False)
            err_4h = np.sum((wb - rec_4h) ** 2, axis=1)
            err_e8 = np.sum((wb - rec_e8) ** 2, axis=1)
            scores = err_e8 - err_4h
        else:
            scores = np.sum(wb * wb, axis=1)
        top_idx = np.argpartition(scores, -n4)[-n4:]
        is_4bit[top_idx] = True

    row_off = np.zeros(rows + 1, dtype=np.uint64)
    row_bmp_bytes = (nb_row + 7) >> 3
    bitmap_len = _align8(rows * row_bmp_bytes)
    bitmap = np.zeros(bitmap_len, dtype=np.uint8)
    chunks: list[bytes] = []
    cursor = 0
    for r in range(rows):
        row_off[r] = np.uint64(cursor)
        base = r * nb_row
        bmp_base = r * row_bmp_bytes
        for bi in range(nb_row):
            gid = base + bi
            if is_4bit[gid]:
                bitmap[bmp_base + (bi >> 3)] |= np.uint8(1 << (bi & 7))
                chunks.append(raw_4h[gid].tobytes())
                cursor += 18
            else:
                chunks.append(raw_e8[gid].tobytes())
                cursor += 10
    row_off[rows] = np.uint64(cursor)
    flags = (_NXQ_MIX_FLAG_FWHT if apply_fwht else 0) | (_NXQ_MIX_FLAG_EXACT_DD if int(select_mode) != 0 else 0)
    hdr = _NXQ_MIX_HDR_STRUCT.pack(
        _NXQ_MIX_MAGIC,
        _NXQ_MIX_VERSION,
        rows,
        cols,
        flags,
        n4,
        n2,
        0,
    )
    return hdr + row_off.tobytes() + bitmap.tobytes() + b"".join(chunks)


def _nxq_mix_parse_np(buf: bytes | bytearray | memoryview) -> tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    raw = _as_readonly_u8(buf)
    if raw.size < 32:
        raise ValueError("NXQ_MIX buffer too small (< 32 bytes)")
    magic, ver, rows, cols, flags, n4, n2, rsv = _NXQ_MIX_HDR_STRUCT.unpack_from(raw.tobytes()[:32], 0)
    if magic != _NXQ_MIX_MAGIC or ver != _NXQ_MIX_VERSION or rsv != 0:
        raise ValueError(f"Invalid NXQ_MIX header magic=0x{magic:08X} version={ver} rsv={rsv}")
    nb_row = cols // 32
    n_blk = rows * nb_row
    if n4 + n2 != n_blk:
        raise ValueError(f"NXQ_MIX block count mismatch: {n4}+{n2} != {n_blk}")
    row_bmp_bytes = (nb_row + 7) >> 3
    row_off_end = 32 + (rows + 1) * 8
    bitmap_len = _align8(rows * row_bmp_bytes)
    payload_start = row_off_end + bitmap_len
    total_bytes = payload_start + n4 * 18 + n2 * 10
    if raw.size < total_bytes:
        raise ValueError(f"Truncated NXQ_MIX buffer: size={raw.size}, expected={total_bytes}")
    row_off = np.frombuffer(raw[32:row_off_end].tobytes(), dtype=np.uint64)
    bitmap = np.asarray(raw[row_off_end:payload_start], dtype=np.uint8)
    payload = raw[payload_start:total_bytes]
    return rows, cols, flags, n4, n2, row_bmp_bytes, int(total_bytes), row_off, bitmap, payload


def nxq_mix_get_info_f32(buf: bytes | bytearray | memoryview) -> dict[str, int]:
    """Return metadata dict for a packed `NXQ_MIX` (`qtype=44`) buffer."""
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_mix_get_info", None) if lib is not None else None
    if fn is not None:
        info_c = NexusNxqMixInfoC()
        rc = int(fn(raw.ctypes.data, ctypes.c_uint64(int(raw.size)), ctypes.byref(info_c)))
        if rc == 0:
            return {
                "rows": int(info_c.rows),
                "cols": int(info_c.cols),
                "flags": int(info_c.flags),
                "n_blocks_4bit": int(info_c.n4_blocks),
                "n_blocks_2bit": int(info_c.n2_blocks),
                "total_bytes": int(info_c.total_bytes),
            }
    rows, cols, flags, n4, n2, _rbb, total_bytes, _roff, _bm, _pl = _nxq_mix_parse_np(raw)
    return {
        "rows": rows,
        "cols": cols,
        "flags": flags,
        "n_blocks_4bit": n4,
        "n_blocks_2bit": n2,
        "total_bytes": total_bytes,
    }


def nxq_mix_pack_f32(
    w_f32: np.ndarray,
    *,
    top_p_4bit: float = 0.30,
    apply_fwht: bool = True,
    select_mode: int = 0,
) -> bytes:
    """Pack FP32 2D weight matrix into self-contained `NXQ_MIX` (`qtype=44`) bytes."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ_MIX cols={cols} must be divisible by 32")
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_mix_pack_f32", None) if lib is not None else None
    if fn is not None:
        cap = max(64, nxq_mix_calc_bytes_f32(rows, cols, top_p_4bit) + 128)
        out = np.empty(cap, dtype=np.uint8)
        written = ctypes.c_uint64(0)
        rc = int(
            fn(
                w.ctypes.data,
                rows,
                cols,
                1 if apply_fwht else 0,
                ctypes.c_float(float(top_p_4bit)),
                int(select_mode),
                out.ctypes.data,
                ctypes.c_uint64(cap),
                ctypes.byref(written),
            )
        )
        if rc == 0 and int(written.value) > 0:
            return out[: int(written.value)].tobytes()
    return _nxq_mix_pack_np(w, top_p_4bit=top_p_4bit, apply_fwht=apply_fwht, select_mode=select_mode)


def _nxq_mix_dequant_np(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    *,
    inverse_fwht: bool = True,
) -> np.ndarray:
    p_rows, p_cols, flags, _n4, _n2, row_bmp_bytes, _tb, row_off, bitmap, payload = _nxq_mix_parse_np(buf)
    if p_rows != int(rows) or p_cols != int(cols):
        raise ValueError(f"NXQ_MIX shape mismatch: header=({p_rows},{p_cols}), arg=({rows},{cols})")
    nb_row = p_cols // 32
    out = np.empty((p_rows, p_cols), dtype=np.float32)
    idx_4_r: list[int] = []
    idx_4_b: list[int] = []
    chunks_4: list[np.ndarray] = []
    idx_2_r: list[int] = []
    idx_2_b: list[int] = []
    chunks_2: list[np.ndarray] = []
    for r in range(p_rows):
        off = int(row_off[r])
        bmp_base = r * row_bmp_bytes
        for bi in range(nb_row):
            if (int(bitmap[bmp_base + (bi >> 3)]) >> (bi & 7)) & 1:
                idx_4_r.append(r)
                idx_4_b.append(bi)
                chunks_4.append(payload[off : off + 18])
                off += 18
            else:
                idx_2_r.append(r)
                idx_2_b.append(bi)
                chunks_2.append(payload[off : off + 10])
                off += 10
    if chunks_4:
        b4 = np.concatenate(chunks_4).tobytes()
        d4 = _dequant_nxq4_h_np(b4, len(chunks_4), 32, inverse_fwht=False)
        for k, (rr, bb) in enumerate(zip(idx_4_r, idx_4_b)):
            out[rr, bb * 32 : (bb + 1) * 32] = d4[k]
    if chunks_2:
        b2 = np.concatenate(chunks_2).tobytes()
        d2 = _dequant_nxq2_e8_np(b2, len(chunks_2), 32, inverse_fwht=False)
        for k, (rr, bb) in enumerate(zip(idx_2_r, idx_2_b)):
            out[rr, bb * 32 : (bb + 1) * 32] = d2[k]
    do_inv = bool(inverse_fwht) and bool(flags & _NXQ_MIX_FLAG_FWHT)
    return _fwht32_np(out) if do_inv else out


def nxq_mix_dequant_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    *,
    inverse_fwht: bool = True,
) -> np.ndarray:
    """Dequantize `NXQ_MIX` (`qtype=44`) buffer to FP32 `[rows, cols]`."""
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_mix_dequant_f32", None) if lib is not None else None
    if fn is not None:
        out = np.empty((int(rows), int(cols)), dtype=np.float32)
        rc = int(
            fn(
                raw.ctypes.data,
                ctypes.c_uint64(int(raw.size)),
                1 if inverse_fwht else 0,
                out.ctypes.data,
            )
        )
        if rc == 0:
            return out
    return _nxq_mix_dequant_np(raw, int(rows), int(cols), inverse_fwht=inverse_fwht)


def nxq_mix_gemm_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    x_f32: np.ndarray,
    *,
    x_is_rotated: bool = False,
    outliers: Optional[NexusSparseOutliersC] = None,
    x_unrot: Optional[np.ndarray] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute `x @ W_nxq_mix^T` directly via native kernel or rotated NumPy fallback."""
    raw = _as_readonly_u8(buf)
    r_i, c_i = int(rows), int(cols)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, c_i)
    M = int(x2.shape[0])
    xu: Optional[np.ndarray] = None
    if outliers is not None:
        if x_unrot is not None:
            xu = np.ascontiguousarray(x_unrot, dtype=np.float32).reshape(M, c_i)
        else:
            xu = fwht32_f32(x2) if x_is_rotated else x2
    use_out = out is not None and out.dtype == np.float32 and out.flags.c_contiguous and out.shape == (M, r_i)
    y = out if use_out else np.empty((M, r_i), dtype=np.float32)
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_mix_gemm_f32", None) if lib is not None else None
    if fn is not None:
        rc = int(
            fn(
                raw.ctypes.data,
                ctypes.c_uint64(int(raw.size)),
                x2.ctypes.data,
                M,
                1 if x_is_rotated else 0,
                ctypes.byref(outliers) if outliers is not None else None,
                xu.ctypes.data if xu is not None else None,
                y.ctypes.data,
            )
        )
        if rc == 0:
            return y if use_out else y.reshape(*orig_shape[:-1], r_i)
    x_rot = x2 if x_is_rotated else _fwht32_np(x2)
    w_rot = _nxq_mix_dequant_np(raw, r_i, c_i, inverse_fwht=False)
    np.matmul(x_rot, w_rot.T, out=y)
    return y if use_out else y.reshape(*orig_shape[:-1], r_i)


def _dequant_nxq_kv_rot_np(buf_u8: np.ndarray, enc_dim: int, nxq_bits: int) -> np.ndarray:
    """Dequantize packed NXQ4_H/NXQ2_H/NXQ2_E8 KV rows `[T, nb*blk_bytes]` in rotated domain."""
    T = int(buf_u8.shape[0])
    if T == 0:
        return np.zeros((0, enc_dim), dtype=np.float32)
    raw_b = buf_u8.tobytes()
    bits = int(nxq_bits)
    if bits == 4:
        return _dequant_nxq4_h_np(raw_b, T, enc_dim, inverse_fwht=False)
    if bits == 2:
        return _dequant_nxq2_h_np(raw_b, T, enc_dim, inverse_fwht=False)
    if bits == 28:
        return _dequant_nxq2_e8_np(raw_b, T, enc_dim, inverse_fwht=False)
    raise ValueError(f"Unsupported Parseval nxq_bits={nxq_bits}; expected 4, 2, or 28")


def kv_attend_nxq_parseval_f32(
    q_f32: np.ndarray,
    k_q: np.ndarray,
    v_q: np.ndarray,
    *,
    head_dim: int,
    enc_dim: int,
    nxq_bits: int = 4,
    use_rademacher: bool = False,
    causal: bool = False,
    q_positions: Optional[Sequence[int] | np.ndarray] = None,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Parseval-domain attention rotating ONLY Q and O once (matches C++ ABI)."""
    q_in = np.ascontiguousarray(q_f32, dtype=np.float32)
    orig_ndim = q_in.ndim
    if orig_ndim == 1:
        q = q_in[None, None, :]
    elif orig_ndim == 2:
        q = q_in[:, None, :]
    elif orig_ndim == 3:
        q = q_in
    else:
        raise ValueError(f"Expected 1D/2D/3D query for Parseval attention, got {q_in.shape}")

    kq_in = np.ascontiguousarray(k_q, dtype=np.uint8)
    vq_in = np.ascontiguousarray(v_q, dtype=np.uint8)
    if kq_in.ndim == 2:
        kq = kq_in[None, :, :]
        vq = vq_in[None, :, :]
    else:
        kq = kq_in
        vq = vq_in

    Hq, Q_len = int(q.shape[0]), int(q.shape[1])
    Hkv, seq_len, row_bytes = int(kq.shape[0]), int(kq.shape[1]), int(kq.shape[2])
    d = int(head_dim)
    ed = int(enc_dim)
    if seq_len == 0:
        z = np.zeros((Hq, Q_len, d), dtype=np.float32)
        return z[0, 0] if orig_ndim == 1 else (z[:, 0, :] if orig_ndim == 2 else z)
    scale = float(1.0 / np.sqrt(float(max(1, d)))) if inv_sqrt_d is None else float(inv_sqrt_d)
    bits = int(nxq_bits)
    rad = 1 if use_rademacher else 0
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None

    if q.shape[-1] < ed:
        q_pad = np.ascontiguousarray(np.pad(q, ((0, 0), (0, 0), (0, ed - q.shape[-1])), mode="constant"), dtype=np.float32)
    else:
        q_pad = np.ascontiguousarray(q[:, :, :ed], dtype=np.float32)

    lib = load_core_lib()
    fn = getattr(lib, "nexus_kv_attend_nxq_parseval_f32", None) if lib is not None else None
    if fn is not None and (ed % 32) == 0:
        out_ed = np.empty((Hq, Q_len, ed), dtype=np.float32)
        rc = int(
            fn(
                q_pad.ctypes.data,
                kq.ctypes.data,
                vq.ctypes.data,
                Hq,
                Hkv,
                Q_len,
                seq_len,
                ed,
                bits,
                rad,
                ctypes.c_float(scale),
                1 if causal else 0,
                qp.ctypes.data if qp is not None else 0,
                out_ed.ctypes.data,
            )
        )
        if rc == 0:
            out_d = out_ed[:, :, :d].astype(np.float32, copy=False)
            return out_d[0, 0] if orig_ndim == 1 else (out_d[:, 0, :] if orig_ndim == 2 else out_d)

    signs = _nxq_rademacher_signs(ed) if use_rademacher else None
    q_rot = _fwht32_np(q_pad * signs[None, None, :]) if signs is not None else _fwht32_np(q_pad)
    out_rot = np.zeros((Hq, Q_len, ed), dtype=np.float32)
    p_ids = np.arange(seq_len, dtype=np.int64)
    for h in range(Hq):
        kvh = (h * Hkv) // max(1, Hq) if Hkv > 0 else 0
        k_rot = _dequant_nxq_kv_rot_np(kq[kvh].reshape(seq_len, row_bytes), ed, bits)
        v_rot = _dequant_nxq_kv_rot_np(vq[kvh].reshape(seq_len, row_bytes), ed, bits)
        scores_all = (q_rot[h] @ k_rot.T) * np.float32(scale)
        for qi in range(Q_len):
            sc = scores_all[qi]
            if causal:
                qpos = int(qp[qi]) if qp is not None else int(seq_len - (Q_len - qi))
                sc = np.where(p_ids <= qpos, sc, np.float32(-1e9))
            sc = sc - np.max(sc)
            w = np.exp(np.clip(sc, -80.0, 0.0))
            denom = np.sum(w)
            if denom > 1e-30:
                w = w / denom
                out_rot[h, qi] = w @ v_rot
    out_unrot = _fwht32_np(out_rot)
    if signs is not None:
        out_unrot = out_unrot * signs[None, None, :]
    out_d = out_unrot[:, :, :d].astype(np.float32, copy=False)
    return out_d[0, 0] if orig_ndim == 1 else (out_d[:, 0, :] if orig_ndim == 2 else out_d)


def kv_paged_attend_nxq_parseval_f32(
    q_f32: np.ndarray,
    k_pool_q: np.ndarray,
    v_pool_q: np.ndarray,
    *,
    head_dim: int,
    enc_dim: int,
    nxq_bits: int = 4,
    use_rademacher: bool = False,
    page_table: Optional[np.ndarray] = None,
    page_lens: Optional[np.ndarray] = None,
    causal: bool = False,
    q_positions: Optional[Sequence[int] | np.ndarray] = None,
    inv_sqrt_d: Optional[float] = None,
) -> np.ndarray:
    """Multi-head GQA paged Parseval-domain attention rotating ONLY Q and O once."""
    q_in = np.ascontiguousarray(q_f32, dtype=np.float32)
    orig_ndim = q_in.ndim
    if orig_ndim == 1:
        q = q_in[None, None, :]
    elif orig_ndim == 2:
        q = q_in[:, None, :]
    elif orig_ndim == 3:
        q = q_in
    else:
        raise ValueError(f"Expected 1D/2D/3D query for Parseval paged attention, got {q_in.shape}")

    kp = np.ascontiguousarray(k_pool_q, dtype=np.uint8)
    vp = np.ascontiguousarray(v_pool_q, dtype=np.uint8)
    Hq, Q_len, _qd = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    Hkv, num_phys_pages, page_size, row_bytes = int(kp.shape[0]), int(kp.shape[1]), int(kp.shape[2]), int(kp.shape[3])
    d = int(head_dim)
    ed = int(enc_dim)
    bits = int(nxq_bits)
    rad = 1 if use_rademacher else 0
    scale = float(1.0 / np.sqrt(float(max(1, d)))) if inv_sqrt_d is None else float(inv_sqrt_d)

    pt = np.ascontiguousarray(page_table, dtype=np.uint32).ravel() if page_table is not None else None
    num_pages = int(pt.size) if pt is not None else num_phys_pages
    pl = np.ascontiguousarray(page_lens, dtype=np.uint32).ravel() if page_lens is not None else None
    # C++ indexes page_lens_or_null logically (0..num_pages-1).
    if pl is not None and pt is not None and pl.size >= num_phys_pages and pl.size > num_pages:
        pl_log = np.ascontiguousarray(pl[pt], dtype=np.uint32)
    else:
        pl_log = pl
    qp = np.ascontiguousarray(q_positions, dtype=np.int64).ravel() if q_positions is not None else None

    if num_pages == 0 or num_phys_pages == 0:
        z = np.zeros((Hq, Q_len, d), dtype=np.float32)
        return z[0, 0] if orig_ndim == 1 else (z[:, 0, :] if orig_ndim == 2 else z)

    if q.shape[-1] < ed:
        q_pad = np.ascontiguousarray(np.pad(q, ((0, 0), (0, 0), (0, ed - q.shape[-1])), mode="constant"), dtype=np.float32)
    else:
        q_pad = np.ascontiguousarray(q[:, :, :ed], dtype=np.float32)

    lib = load_core_lib()
    fn = getattr(lib, "nexus_kv_paged_attend_nxq_parseval_f32", None) if lib is not None else None
    if fn is not None and (ed % 32) == 0:
        out_ed = np.empty((Hq, Q_len, ed), dtype=np.float32)
        rc = int(
            fn(
                q_pad.ctypes.data,
                kp.ctypes.data,
                vp.ctypes.data,
                pt.ctypes.data if pt is not None else 0,
                pl_log.ctypes.data if pl_log is not None else 0,
                Hq,
                Hkv,
                Q_len,
                num_pages,
                num_phys_pages,
                page_size,
                ed,
                bits,
                rad,
                ctypes.c_float(scale),
                1 if causal else 0,
                qp.ctypes.data if qp is not None else 0,
                out_ed.ctypes.data,
            )
        )
        if rc == 0:
            out_d = out_ed[:, :, :d].astype(np.float32, copy=False)
            return out_d[0, 0] if orig_ndim == 1 else (out_d[:, 0, :] if orig_ndim == 2 else out_d)

    # Exact Parseval fallback: rotate Q once, compute in rotated packed domain, inverse-rotate O once.
    signs = _nxq_rademacher_signs(ed) if use_rademacher else None
    q_rot = _fwht32_np(q_pad * signs[None, None, :]) if signs is not None else _fwht32_np(q_pad)

    exec_pages = pt.tolist() if pt is not None else list(range(num_phys_pages))
    out_rot = np.zeros((Hq, Q_len, ed), dtype=np.float32)
    kv_cache_rot: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for h in range(Hq):
        kvh = (h * Hkv) // max(1, Hq) if Hkv > 0 else 0
        if kvh not in kv_cache_rot:
            k_parts: list[np.ndarray] = []
            v_parts: list[np.ndarray] = []
            pos_parts: list[np.ndarray] = []
            for log_i, phys_p in enumerate(exec_pages):
                nt = int(pl_log[log_i]) if (pl_log is not None and log_i < pl_log.size) else page_size
                if nt <= 0:
                    continue
                k_parts.append(_dequant_nxq_kv_rot_np(kp[kvh, phys_p, :nt, :].reshape(nt, row_bytes), ed, bits))
                v_parts.append(_dequant_nxq_kv_rot_np(vp[kvh, phys_p, :nt, :].reshape(nt, row_bytes), ed, bits))
                base_pos = log_i * page_size
                pos_parts.append(np.arange(base_pos, base_pos + nt, dtype=np.int64))
            if k_parts:
                kv_cache_rot[kvh] = (
                    np.concatenate(k_parts, axis=0),
                    np.concatenate(v_parts, axis=0),
                    np.concatenate(pos_parts, axis=0),
                )
            else:
                kv_cache_rot[kvh] = (
                    np.zeros((0, ed), dtype=np.float32),
                    np.zeros((0, ed), dtype=np.float32),
                    np.zeros(0, dtype=np.int64),
                )
        k_rot, v_rot, p_ids = kv_cache_rot[kvh]
        if k_rot.shape[0] == 0:
            continue
        scores_all = (q_rot[h] @ k_rot.T) * np.float32(scale)  # [Q, T]
        for qi in range(Q_len):
            sc = scores_all[qi]
            if causal:
                qpos = int(qp[qi]) if qp is not None else int(p_ids[-1] - (Q_len - 1 - qi))
                sc = np.where(p_ids <= qpos, sc, np.float32(-1e9))
            sc = sc - np.max(sc)
            w = np.exp(np.clip(sc, -80.0, 0.0))
            denom = np.sum(w)
            if denom > 1e-30:
                w = w / denom
                out_rot[h, qi] = w @ v_rot

    out_unrot = _fwht32_np(out_rot)
    if signs is not None:
        out_unrot = out_unrot * signs[None, None, :]
    out_d = out_unrot[:, :, :d].astype(np.float32, copy=False)
    if orig_ndim == 1:
        return out_d[0, 0]
    if orig_ndim == 2:
        return out_d[:, 0, :]
    return out_d


# ---------------------------------------------------------------------------
# NEXUS v45.0 HYPERNOVA: Rotated Lloyd-Max NXQ4-H / NXQ2-H & CSR Outliers
# ---------------------------------------------------------------------------
def nxq_extract_outliers_csr_f32(
    w_f32: np.ndarray,
    *,
    outlier_pct: float = 0.0025,
    k_sigma: float = 4.0,
    val_dtype: str = "f16",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract heavy-tail weight outliers into CSR and return `(row_ptr, col_idx, vals, w_bulk)`."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    rows, cols = int(w.shape[0]), int(w.shape[1])
    vd = str(val_dtype or "f16").strip().lower()
    if vd not in ("f16", "f32"):
        raise ValueError(f"Unsupported outlier val_dtype {val_dtype!r}; choose 'f16' or 'f32'")
    np_vdt = np.float16 if vd == "f16" else np.float32
    c_vtype = NEXUS_NXQ_OUTLIER_VAL_F16 if vd == "f16" else NEXUS_NXQ_OUTLIER_VAL_F32
    if float(outlier_pct) <= 0.0 or rows == 0 or cols == 0:
        return (
            np.zeros(rows + 1, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np_vdt),
            w.copy(),
        )
    max_nnz = int(rows * cols * min(1.0, float(outlier_pct)))
    if max_nnz <= 0:
        return (
            np.zeros(rows + 1, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np_vdt),
            w.copy(),
        )
    lib = load_core_lib()
    fn = getattr(lib, "nexus_nxq_extract_outliers_csr_f32", None) if lib is not None else None
    if fn is not None:
        rp = np.zeros(rows + 1, dtype=np.uint32)
        ci = np.empty(max_nnz, dtype=np.uint32)
        vv = np.empty(max_nnz, dtype=np_vdt)
        bulk = np.empty((rows, cols), dtype=np.float32)
        nnz_out = ctypes.c_uint32(0)
        rc = int(
            fn(
                w.ctypes.data,
                rows,
                cols,
                ctypes.c_float(float(k_sigma)),
                c_vtype,
                max_nnz,
                rp.ctypes.data,
                ci.ctypes.data,
                vv.ctypes.data,
                ctypes.byref(nnz_out),
                bulk.ctypes.data,
            )
        )
        if rc == 0:
            nnz = int(nnz_out.value)
            return rp, np.ascontiguousarray(ci[:nnz]), np.ascontiguousarray(vv[:nnz]), bulk

    # Exact NumPy fallback: detect |w| > k_sigma * row_rms, cap at max_nnz globally by |w|.
    abs_w = np.abs(w)
    row_rms = np.sqrt(np.mean(w * w, axis=1, keepdims=True)).astype(np.float32)
    thresh = np.float32(max(0.0, float(k_sigma))) * np.maximum(row_rms, np.float32(1e-12))
    mask = np.isfinite(w) & (abs_w > thresh)
    rr, cc = np.nonzero(mask)
    if rr.size > max_nnz:
        mags = abs_w[rr, cc]
        top = np.argpartition(-mags, kth=max_nnz - 1)[:max_nnz]
        rr = rr[top]
        cc = cc[top]
    if rr.size == 0:
        return (
            np.zeros(rows + 1, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np_vdt),
            w.copy(),
        )
    # Sort lexicographically by (row, col) for canonical monotonic CSR.
    order = np.lexsort((cc, rr))
    rr = rr[order]
    cc = cc[order]
    vals = w[rr, cc].astype(np_vdt)
    row_ptr = np.zeros(rows + 1, dtype=np.uint32)
    counts = np.bincount(rr, minlength=rows).astype(np.uint32)
    np.cumsum(counts, out=row_ptr[1:])
    bulk = w.copy()
    bulk[rr, cc] -= vals.astype(np.float32)
    return row_ptr, cc.astype(np.uint32), np.ascontiguousarray(vals), bulk


def _csr_spmm_add_np(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
    x_unrot_2d: np.ndarray,
    y_2d: np.ndarray,
) -> None:
    """Exact CSR sparse outlier contribution: `y_2d += x_unrot_2d @ S^T`."""
    if col_idx.size == 0:
        return
    vals_f32 = vals.astype(np.float32, copy=False)
    for r in range(int(row_ptr.size) - 1):
        s0 = int(row_ptr[r])
        s1 = int(row_ptr[r + 1])
        if s0 >= s1:
            continue
        cols_r = col_idx[s0:s1]
        y_2d[:, r] += x_unrot_2d[:, cols_r] @ vals_f32[s0:s1]


def _nxq_sym_for_qtype(qt: int) -> tuple[str, str, str, int]:
    if qt == NEXUS_QTYPE_NXQ4_H:
        return ("nexus_nxq4_h_pack_f32", "nexus_nxq4_h_dequant_f32", "nexus_nxq4_h_gemm_f32", 18)
    if qt == NEXUS_QTYPE_NXQ2_H:
        return ("nexus_nxq2_h_pack_f32", "nexus_nxq2_h_dequant_f32", "nexus_nxq2_h_gemm_f32", 10)
    if qt == NEXUS_QTYPE_NXQ2_E8:
        return ("nexus_nxq2_e8_pack_f32", "nexus_nxq2_e8_dequant_f32", "nexus_nxq2_e8_gemm_f32", 10)
    raise ValueError(f"Expected NXQ qtype 40, 41, or 43, got {qt}")


def nxq_pack_f32(w_f32: np.ndarray, qtype: int = NEXUS_QTYPE_NXQ4_H, *, apply_fwht: bool = True) -> bytes:
    """Pack FP32 2D weight matrix into NXQ4-H (40), NXQ2-H (41), or NXQ2-E8 (43)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if (cols % 32) != 0:
        raise ValueError(f"NXQ cols={cols} must be divisible by 32")
    qt = int(qtype)
    sym, _dsym, _gsym, blk_bytes = _nxq_sym_for_qtype(qt)
    lib = load_core_lib()
    fn = getattr(lib, sym, None) if lib is not None else None
    if fn is not None:
        out = np.empty(rows * (cols // 32) * blk_bytes, dtype=np.uint8)
        if int(fn(w.ctypes.data, rows, cols, 1 if apply_fwht else 0, out.ctypes.data)) == 0:
            return out.tobytes()
    if qt == NEXUS_QTYPE_NXQ4_H:
        return _pack_nxq4_h_np(w, apply_fwht=apply_fwht)
    if qt == NEXUS_QTYPE_NXQ2_H:
        return _pack_nxq2_h_np(w, apply_fwht=apply_fwht)
    return _pack_nxq2_e8_np(w, apply_fwht=apply_fwht)


def nxq_dequant_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    qtype: int = NEXUS_QTYPE_NXQ4_H,
    *,
    inverse_fwht: bool = True,
) -> np.ndarray:
    """Dequantize NXQ4-H (40), NXQ2-H (41), or NXQ2-E8 (43) packed bytes to FP32."""
    r_i, c_i = int(rows), int(cols)
    if (c_i % 32) != 0:
        raise ValueError(f"NXQ cols={c_i} must be divisible by 32")
    qt = int(qtype)
    _psym, sym, _gsym, _blk_bytes = _nxq_sym_for_qtype(qt)
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, sym, None) if lib is not None else None
    if fn is not None:
        out = np.empty((r_i, c_i), dtype=np.float32)
        if int(fn(raw.ctypes.data, r_i, c_i, 1 if inverse_fwht else 0, out.ctypes.data)) == 0:
            return out
    if qt == NEXUS_QTYPE_NXQ4_H:
        return _dequant_nxq4_h_np(buf, r_i, c_i, inverse_fwht=inverse_fwht)
    if qt == NEXUS_QTYPE_NXQ2_H:
        return _dequant_nxq2_h_np(buf, r_i, c_i, inverse_fwht=inverse_fwht)
    return _dequant_nxq2_e8_np(buf, r_i, c_i, inverse_fwht=inverse_fwht)


def nxq_gemm_f32(
    buf: bytes | bytearray | memoryview,
    rows: int,
    cols: int,
    x_f32: np.ndarray,
    qtype: int = NEXUS_QTYPE_NXQ4_H,
    *,
    x_is_rotated: bool = False,
    outliers: Optional[NexusSparseOutliersC] = None,
    x_unrot: Optional[np.ndarray] = None,
    row_ptr: Optional[np.ndarray] = None,
    col_idx: Optional[np.ndarray] = None,
    vals: Optional[np.ndarray] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute `x @ W^T` for NXQ4-H (40), NXQ2-H (41), or NXQ2-E8 (43) packed weights."""
    r_i, c_i = int(rows), int(cols)
    qt = int(qtype)
    _psym, _dsym, gsym, _blk_bytes = _nxq_sym_for_qtype(qt)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, c_i)
    M = int(x2.shape[0])
    use_out = out is not None and out.dtype == np.float32 and out.flags.c_contiguous and out.shape == (M, r_i)
    y = out if use_out else np.empty((M, r_i), dtype=np.float32)
    xu: Optional[np.ndarray] = None
    if outliers is not None:
        if x_unrot is not None:
            xu = np.ascontiguousarray(x_unrot, dtype=np.float32).reshape(M, c_i)
        else:
            xu = fwht32_f32(x2) if x_is_rotated else x2
    raw = _as_readonly_u8(buf)
    lib = load_core_lib()
    fn = getattr(lib, gsym, None) if lib is not None else None
    if fn is not None:
        rc = int(
            fn(
                raw.ctypes.data,
                r_i,
                c_i,
                x2.ctypes.data,
                M,
                1 if x_is_rotated else 0,
                ctypes.byref(outliers) if outliers is not None else None,
                xu.ctypes.data if xu is not None else None,
                y.ctypes.data,
            )
        )
        if rc == 0:
            return y if use_out else y.reshape(*orig_shape[:-1], r_i)
    x_rot = x2 if x_is_rotated else _fwht32_np(x2)
    if qt == NEXUS_QTYPE_NXQ4_H:
        w_rot = _dequant_nxq4_h_np(buf, r_i, c_i, inverse_fwht=False)
    elif qt == NEXUS_QTYPE_NXQ2_H:
        w_rot = _dequant_nxq2_h_np(buf, r_i, c_i, inverse_fwht=False)
    else:
        w_rot = _dequant_nxq2_e8_np(buf, r_i, c_i, inverse_fwht=False)
    np.matmul(x_rot, w_rot.T, out=y)
    if xu is not None and row_ptr is not None and col_idx is not None and vals is not None:
        _csr_spmm_add_np(row_ptr, col_idx, vals, xu, y)
    return y if use_out else y.reshape(*orig_shape[:-1], r_i)


class NxqMatrix:
    """Rotated NXQ4-H (40, 4.5 bpw), NXQ2-H (41, 2.5 bpw), or NXQ2-E8 (43, 2.5 bpw) matrix."""

    def __init__(
        self,
        data: bytes,
        rows: int,
        cols: int,
        qtype: int = NEXUS_QTYPE_NXQ4_H,
        *,
        orig_cols: Optional[int] = None,
        row_ptr: Optional[np.ndarray] = None,
        col_idx: Optional[np.ndarray] = None,
        vals: Optional[np.ndarray] = None,
        val_dtype: str = "f16",
    ) -> None:
        qt = int(qtype)
        if qt not in (NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8):
            raise ValueError(
                f"NxqMatrix expects qtype 40 (NXQ4_H), 41 (NXQ2_H), or 43 (NXQ2_E8), got {qtype}"
            )
        r_i, c_i = int(rows), int(cols)
        if (c_i % 32) != 0:
            raise ValueError(f"NxqMatrix cols={c_i} must be divisible by 32")
        self.data = bytes(data)
        self.rows = r_i
        self.cols = c_i
        self.orig_cols = int(c_i if orig_cols is None else orig_cols)
        self.qtype = qt
        vd = str(val_dtype or "f16").strip().lower()
        if vd not in ("f16", "f32"):
            raise ValueError(f"Unsupported val_dtype {val_dtype!r}; choose 'f16' or 'f32'")
        self.val_dtype = vd
        np_vdt = np.float16 if vd == "f16" else np.float32
        self._buf = np.frombuffer(self.data, dtype=np.uint8)
        self.row_ptr = (
            np.ascontiguousarray(row_ptr, dtype=np.uint32)
            if row_ptr is not None
            else np.zeros(r_i + 1, dtype=np.uint32)
        )
        self.col_idx = (
            np.ascontiguousarray(col_idx, dtype=np.uint32)
            if col_idx is not None
            else np.empty(0, dtype=np.uint32)
        )
        self.vals = (
            np.ascontiguousarray(vals, dtype=np_vdt)
            if vals is not None
            else np.empty(0, dtype=np_vdt)
        )
        self._cached_rp_id: int = 0
        self._cached_ci_id: int = 0
        self._cached_vv_id: int = 0
        self._outliers_c: Optional[NexusSparseOutliersC] = None
        self._outliers_ptr = None
        self._fn = None
        self._fn_gen: int = -1
        self._refresh_native_cache()

    def _refresh_native_cache(self) -> None:
        rp_id = id(self.row_ptr)
        ci_id = id(self.col_idx)
        vv_id = id(self.vals)
        if (
            self._cached_rp_id != rp_id
            or self._cached_ci_id != ci_id
            or self._cached_vv_id != vv_id
        ):
            self._cached_rp_id = rp_id
            self._cached_ci_id = ci_id
            self._cached_vv_id = vv_id
            if int(self.col_idx.size) > 0:
                is_f16 = self.val_dtype == "f16"
                oc = NexusSparseOutliersC(
                    rows=self.rows,
                    cols=self.cols,
                    nnz=int(self.col_idx.size),
                    val_type=NEXUS_NXQ_OUTLIER_VAL_F16 if is_f16 else NEXUS_NXQ_OUTLIER_VAL_F32,
                    row_ptr=self.row_ptr.ctypes.data,
                    col_idx=self.col_idx.ctypes.data,
                    val_f32=None if is_f16 else self.vals.ctypes.data,
                    val_f16=self.vals.ctypes.data if is_f16 else None,
                )
                self._outliers_c = oc
                self._outliers_ptr = ctypes.byref(oc)
            else:
                self._outliers_c = None
                self._outliers_ptr = None

        cur_gen = _CORE_LIB_GEN
        if self._fn_gen != cur_gen:
            lib = _get_core_lib()
            _psym, _dsym, gsym, _blk_bytes = _nxq_sym_for_qtype(self.qtype)
            self._fn = getattr(lib, gsym, None) if lib is not None else None
            self._fn_gen = _CORE_LIB_GEN

    @property
    def outlier_nnz(self) -> int:
        return int(self.col_idx.size)

    @property
    def nbytes(self) -> int:
        sparse_b = (
            int(self.row_ptr.nbytes + self.col_idx.nbytes + self.vals.nbytes)
            if self.outlier_nnz > 0
            else 0
        )
        return len(self.data) + sparse_b

    @property
    def effective_bpw(self) -> float:
        denom = float(max(1, self.rows * self.orig_cols))
        return (8.0 * float(self.nbytes)) / denom

    @property
    def is_native(self) -> bool:
        self._refresh_native_cache()
        return self._fn is not None

    @classmethod
    def from_f32(
        cls,
        w_f32: np.ndarray,
        qtype: int = NEXUS_QTYPE_NXQ4_H,
        *,
        outlier_pct: float = 0.0025,
        k_sigma: float = 4.0,
        val_dtype: str = "f16",
    ) -> NxqMatrix:
        qt = int(qtype)
        if qt not in (NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8):
            raise ValueError(
                f"NxqMatrix expects qtype 40 (NXQ4_H), 41 (NXQ2_H), or 43 (NXQ2_E8), got {qtype}"
            )
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
        w_pad, orig_cols, padded_cols = _pad_cols(w, 32)
        rows = int(w_pad.shape[0])
        if float(outlier_pct) <= 0.0:
            row_ptr = np.zeros(rows + 1, dtype=np.uint32)
            col_idx = np.empty(0, dtype=np.uint32)
            np_vdt = np.float16 if str(val_dtype).strip().lower() == "f16" else np.float32
            vals = np.empty(0, dtype=np_vdt)
            w_bulk = w_pad
        else:
            row_ptr, col_idx, vals, w_bulk = nxq_extract_outliers_csr_f32(
                w_pad, outlier_pct=outlier_pct, k_sigma=k_sigma, val_dtype=val_dtype
            )
        packed = nxq_pack_f32(w_bulk, qtype=qt, apply_fwht=True)
        return cls(
            packed,
            rows,
            padded_cols,
            qt,
            orig_cols=orig_cols,
            row_ptr=row_ptr,
            col_idx=col_idx,
            vals=vals,
            val_dtype=val_dtype,
        )

    def _build_outliers_c(self) -> Optional[NexusSparseOutliersC]:
        self._refresh_native_cache()
        return self._outliers_c

    def dequant_f32(self, *, strip_pad: bool = True) -> np.ndarray:
        out = nxq_dequant_f32(self.data, self.rows, self.cols, self.qtype, inverse_fwht=True)
        if self.outlier_nnz > 0:
            vals_f32 = self.vals.astype(np.float32, copy=False)
            for r in range(self.rows):
                s0 = int(self.row_ptr[r])
                s1 = int(self.row_ptr[r + 1])
                if s0 < s1:
                    out[r, self.col_idx[s0:s1]] += vals_f32[s0:s1]
        return out[:, : self.orig_cols] if strip_pad else out

    def gemm(
        self,
        x_f32: np.ndarray,
        *,
        x_is_rotated: bool = False,
        x_unrot: Optional[np.ndarray] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        last = int(orig_shape[-1])
        if last == self.orig_cols and self.orig_cols != self.cols:
            if x_is_rotated:
                raise ValueError("Cannot pad an already-rotated input; supply padded cols")
            x2, _, _ = _pad_cols(x.reshape(-1, last), 32)
        elif last == self.cols:
            x2 = x.reshape(-1, self.cols)
        else:
            raise ValueError(
                f"Input last dim {last} != NxqMatrix cols {self.orig_cols} (padded {self.cols})"
            )
        M = int(x2.shape[0])
        self._refresh_native_cache()
        outliers_ptr = self._outliers_ptr
        xu: Optional[np.ndarray] = None
        if outliers_ptr is not None:
            if x_unrot is not None:
                xu_in = np.ascontiguousarray(x_unrot, dtype=np.float32)
                xu_last = int(xu_in.shape[-1])
                if xu_last == self.orig_cols and self.orig_cols != self.cols:
                    xu, _, _ = _pad_cols(xu_in.reshape(-1, xu_last), 32)
                elif xu_last == self.cols:
                    xu = xu_in.reshape(M, self.cols)
                else:
                    raise ValueError(f"x_unrot last dim {xu_last} != cols {self.cols}")
            else:
                xu = fwht32_f32(x2) if x_is_rotated else x2
        use_out = (
            out is not None
            and out.dtype == np.float32
            and out.flags.c_contiguous
            and out.flags.writeable
            and out.shape == (M, self.rows)
        )
        y = out if use_out else np.empty((M, self.rows), dtype=np.float32)
        fn = self._fn
        if fn is not None:
            rc = int(
                fn(
                    self._buf.ctypes.data,
                    self.rows,
                    self.cols,
                    x2.ctypes.data,
                    M,
                    1 if x_is_rotated else 0,
                    outliers_ptr,
                    xu.ctypes.data if xu is not None else None,
                    y.ctypes.data,
                )
            )
            if rc == 0:
                return y if use_out else y.reshape(*orig_shape[:-1], self.rows)
        # Exact NumPy fallback in rotated domain + unrotated CSR sparse outliers.
        x_rot = x2 if x_is_rotated else _fwht32_np(x2)
        if self.qtype == NEXUS_QTYPE_NXQ4_H:
            w_rot = _dequant_nxq4_h_np(self.data, self.rows, self.cols, inverse_fwht=False)
        elif self.qtype == NEXUS_QTYPE_NXQ2_H:
            w_rot = _dequant_nxq2_h_np(self.data, self.rows, self.cols, inverse_fwht=False)
        else:
            w_rot = _dequant_nxq2_e8_np(self.data, self.rows, self.cols, inverse_fwht=False)
        np.matmul(x_rot, w_rot.T, out=y)
        if xu is not None:
            _csr_spmm_add_np(self.row_ptr, self.col_idx, self.vals, xu, y)
        return y if use_out else y.reshape(*orig_shape[:-1], self.rows)


class NxqMixMatrix:
    """Self-contained block-wise mixed-precision `NXQ_MIX` (`qtype=44`: NXQ2_E8 + NXQ4_H)."""

    qtype: int = NEXUS_QTYPE_NXQ_MIX

    def __init__(
        self,
        buf: bytes | bytearray | memoryview,
        rows: int,
        cols: int,
        *,
        orig_cols: Optional[int] = None,
        row_ptr: Optional[np.ndarray] = None,
        col_idx: Optional[np.ndarray] = None,
        vals: Optional[np.ndarray] = None,
        val_dtype: str = "f16",
    ) -> None:
        r_i, c_i = int(rows), int(cols)
        if (c_i % 32) != 0:
            raise ValueError(f"NxqMixMatrix cols={c_i} must be divisible by 32")
        self.buf = bytes(buf)
        self._buf_u8 = np.frombuffer(self.buf, dtype=np.uint8)
        self.rows = r_i
        self.cols = c_i
        self.orig_cols = int(c_i if orig_cols is None else orig_cols)
        info = nxq_mix_get_info_f32(self._buf_u8)
        self.n_blocks_4bit = int(info["n_blocks_4bit"])
        self.n_blocks_2bit = int(info["n_blocks_2bit"])
        self.total_bytes = int(info["total_bytes"])
        vd = str(val_dtype or "f16").strip().lower()
        self.val_dtype = vd if vd in ("f16", "f32") else "f16"
        np_vdt = np.float16 if self.val_dtype == "f16" else np.float32
        self.row_ptr = (
            np.ascontiguousarray(row_ptr, dtype=np.uint32)
            if row_ptr is not None
            else np.zeros(r_i + 1, dtype=np.uint32)
        )
        self.col_idx = (
            np.ascontiguousarray(col_idx, dtype=np.uint32)
            if col_idx is not None
            else np.empty(0, dtype=np.uint32)
        )
        self.vals = (
            np.ascontiguousarray(vals, dtype=np_vdt)
            if vals is not None
            else np.empty(0, dtype=np_vdt)
        )
        self.outliers: Optional[NexusSparseOutliersC] = None
        self._outliers_ptr = None
        if int(self.col_idx.size) > 0:
            is_f16 = self.val_dtype == "f16"
            self.outliers = NexusSparseOutliersC(
                rows=r_i,
                cols=c_i,
                nnz=int(self.col_idx.size),
                val_type=NEXUS_NXQ_OUTLIER_VAL_F16 if is_f16 else NEXUS_NXQ_OUTLIER_VAL_F32,
                row_ptr=self.row_ptr.ctypes.data,
                col_idx=self.col_idx.ctypes.data,
                val_f32=None if is_f16 else self.vals.ctypes.data,
                val_f16=self.vals.ctypes.data if is_f16 else None,
            )
            self._outliers_ptr = ctypes.byref(self.outliers)
        self._fn = None
        self._fn_gen = -1
        self._refresh_native_cache()

    def _refresh_native_cache(self) -> None:
        if self._fn_gen != _CORE_LIB_GEN:
            lib = _get_core_lib()
            self._fn = getattr(lib, "nexus_nxq_mix_gemm_f32", None) if lib is not None else None
            self._fn_gen = _CORE_LIB_GEN

    @property
    def data(self) -> bytes:
        return self.buf

    @property
    def outlier_nnz(self) -> int:
        return int(self.col_idx.size)

    @property
    def nbytes(self) -> int:
        sparse_b = (
            int(self.row_ptr.nbytes + self.col_idx.nbytes + self.vals.nbytes)
            if self.outlier_nnz > 0
            else 0
        )
        return self.total_bytes + sparse_b

    @property
    def effective_bpw(self) -> float:
        denom = float(max(1, self.rows * self.orig_cols))
        return (8.0 * float(self.nbytes)) / denom

    @property
    def is_native(self) -> bool:
        self._refresh_native_cache()
        return self._fn is not None

    @classmethod
    def from_f32(
        cls,
        w_f32: np.ndarray,
        *,
        top_p_4bit: float = 0.30,
        apply_fwht: bool = True,
        select_mode: int = 0,
        extract_outliers: bool = False,
        outlier_sigma: float = 4.25,
        max_outlier_frac: float = 0.01,
        val_dtype: str = "f16",
    ) -> NxqMixMatrix:
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
        w_pad, orig_cols, padded_cols = _pad_cols(w, 32)
        rows = int(w_pad.shape[0])
        if extract_outliers and float(max_outlier_frac) > 0.0:
            row_ptr, col_idx, vals, w_bulk = nxq_extract_outliers_csr_f32(
                w_pad,
                outlier_pct=float(max_outlier_frac),
                k_sigma=float(outlier_sigma),
                val_dtype=val_dtype,
            )
        else:
            row_ptr = np.zeros(rows + 1, dtype=np.uint32)
            col_idx = np.empty(0, dtype=np.uint32)
            np_vdt = np.float16 if str(val_dtype).strip().lower() == "f16" else np.float32
            vals = np.empty(0, dtype=np_vdt)
            w_bulk = w_pad
        buf = nxq_mix_pack_f32(
            w_bulk,
            top_p_4bit=float(top_p_4bit),
            apply_fwht=bool(apply_fwht),
            select_mode=int(select_mode),
        )
        return cls(
            buf,
            rows,
            padded_cols,
            orig_cols=orig_cols,
            row_ptr=row_ptr,
            col_idx=col_idx,
            vals=vals,
            val_dtype=val_dtype,
        )

    def dequant_f32(self, *, strip_pad: bool = True) -> np.ndarray:
        out = nxq_mix_dequant_f32(self._buf_u8, self.rows, self.cols, inverse_fwht=True)
        if self.outlier_nnz > 0:
            vals_f32 = self.vals.astype(np.float32, copy=False)
            for r in range(self.rows):
                s0 = int(self.row_ptr[r])
                s1 = int(self.row_ptr[r + 1])
                if s0 < s1:
                    out[r, self.col_idx[s0:s1]] += vals_f32[s0:s1]
        return out[:, : self.orig_cols] if strip_pad else out

    def gemm(
        self,
        x_f32: np.ndarray,
        *,
        x_is_rotated: bool = False,
        x_unrot: Optional[np.ndarray] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_shape = x.shape
        last = int(orig_shape[-1])
        if last == self.orig_cols and self.orig_cols != self.cols:
            if x_is_rotated:
                raise ValueError("Cannot pad an already-rotated input; supply padded cols")
            x2, _, _ = _pad_cols(x.reshape(-1, last), 32)
        elif last == self.cols:
            x2 = x.reshape(-1, self.cols)
        else:
            raise ValueError(
                f"Input last dim {last} != NxqMixMatrix cols {self.orig_cols} (padded {self.cols})"
            )
        M = int(x2.shape[0])
        xu: Optional[np.ndarray] = None
        if self.outliers is not None:
            if x_unrot is not None:
                xu_in = np.ascontiguousarray(x_unrot, dtype=np.float32)
                xu_last = int(xu_in.shape[-1])
                if xu_last == self.orig_cols and self.orig_cols != self.cols:
                    xu, _, _ = _pad_cols(xu_in.reshape(-1, xu_last), 32)
                elif xu_last == self.cols:
                    xu = xu_in.reshape(M, self.cols)
                else:
                    raise ValueError(f"x_unrot last dim {xu_last} != cols {self.cols}")
            else:
                xu = fwht32_f32(x2) if x_is_rotated else x2
        use_out = (
            out is not None
            and out.dtype == np.float32
            and out.flags.c_contiguous
            and out.flags.writeable
            and out.shape == (M, self.rows)
        )
        y = out if use_out else np.empty((M, self.rows), dtype=np.float32)
        self._refresh_native_cache()
        fn = self._fn
        if fn is not None:
            rc = int(
                fn(
                    self._buf_u8.ctypes.data,
                    ctypes.c_uint64(int(self._buf_u8.size)),
                    x2.ctypes.data,
                    M,
                    1 if x_is_rotated else 0,
                    self._outliers_ptr,
                    xu.ctypes.data if xu is not None else None,
                    y.ctypes.data,
                )
            )
            if rc == 0:
                return y if use_out else y.reshape(*orig_shape[:-1], self.rows)
        x_rot = x2 if x_is_rotated else _fwht32_np(x2)
        w_rot = _nxq_mix_dequant_np(self._buf_u8, self.rows, self.cols, inverse_fwht=False)
        np.matmul(x_rot, w_rot.T, out=y)
        if xu is not None:
            _csr_spmm_add_np(self.row_ptr, self.col_idx, self.vals, xu, y)
        return y if use_out else y.reshape(*orig_shape[:-1], self.rows)


# ---------------------------------------------------------------------------
# NEXUS v47.0 APOTHEOSIS: Fused NXQ QKV, Gate-First SwiGLU & Shadow Runner
# ---------------------------------------------------------------------------
def _dequant_nxq_rot_np(buf: bytes | bytearray | memoryview | np.ndarray, rows: int, cols: int, qtype: int) -> np.ndarray:
    qt = int(qtype)
    if qt == NEXUS_QTYPE_NXQ4_H:
        return _dequant_nxq4_h_np(buf, rows, cols, inverse_fwht=False)
    if qt == NEXUS_QTYPE_NXQ2_H:
        return _dequant_nxq2_h_np(buf, rows, cols, inverse_fwht=False)
    if qt == NEXUS_QTYPE_NXQ2_E8:
        return _dequant_nxq2_e8_np(buf, rows, cols, inverse_fwht=False)
    raise ValueError(f"Expected NXQ qtype in (40, 41, 43), got {qtype}")


def _ptr_or_null(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.ctypes.data) if obj.size else 0
    return int(obj)


def _nxq_csr_ptr(mat_or_csr: Any) -> Any:
    if mat_or_csr is None:
        return None
    if isinstance(mat_or_csr, NexusSparseOutliersC):
        return ctypes.byref(mat_or_csr) if int(mat_or_csr.nnz) > 0 else None
    return mat_or_csr


def _apply_csr_opt_np(
    csr: Optional[NexusSparseOutliersC],
    x_unrot_2d: np.ndarray,
    y_2d: np.ndarray,
    row_ptr: Optional[np.ndarray] = None,
    col_idx: Optional[np.ndarray] = None,
    vals: Optional[np.ndarray] = None,
) -> None:
    if row_ptr is not None and col_idx is not None and vals is not None:
        _csr_spmm_add_np(row_ptr, col_idx, vals, x_unrot_2d, y_2d)
        return
    if csr is None or int(csr.nnz) <= 0:
        return
    rows = int(csr.rows)
    nnz = int(csr.nnz)
    rp_arr = np.ctypeslib.as_array((ctypes.c_uint32 * (rows + 1)).from_address(int(csr.row_ptr)))
    ci_arr = np.ctypeslib.as_array((ctypes.c_uint32 * nnz).from_address(int(csr.col_idx)))
    if int(csr.val_type) == NEXUS_NXQ_OUTLIER_VAL_F16:
        va_arr = np.ctypeslib.as_array((ctypes.c_uint16 * nnz).from_address(int(csr.val_f16))).view(np.float16)
    else:
        va_arr = np.ctypeslib.as_array((ctypes.c_float * nnz).from_address(int(csr.val_f32)))
    _csr_spmm_add_np(rp_arr, ci_arr, va_arr, x_unrot_2d, y_2d)


def nxq_qkv_proj_f32(
    wq_q: bytes | bytearray | memoryview | np.ndarray,
    wk_q: bytes | bytearray | memoryview | np.ndarray,
    wv_q: bytes | bytearray | memoryview | np.ndarray,
    q_rows: int,
    k_rows: int,
    v_rows: int,
    cols: int,
    qtype: int,
    x_f32: np.ndarray,
    *,
    oq: Optional[NexusSparseOutliersC] = None,
    ok: Optional[NexusSparseOutliersC] = None,
    ov: Optional[NexusSparseOutliersC] = None,
    row_ptr_q: Optional[np.ndarray] = None,
    col_idx_q: Optional[np.ndarray] = None,
    vals_q: Optional[np.ndarray] = None,
    row_ptr_k: Optional[np.ndarray] = None,
    col_idx_k: Optional[np.ndarray] = None,
    vals_k: Optional[np.ndarray] = None,
    row_ptr_v: Optional[np.ndarray] = None,
    col_idx_v: Optional[np.ndarray] = None,
    vals_v: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused Q/K/V NXQ projection sharing one FWHT-32 + Q8_0 activation quant."""
    qr, kr, vr, c_i, qt = int(q_rows), int(k_rows), int(v_rows), int(cols), int(qtype)
    if (c_i % 32) != 0 or qt not in (NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8):
        raise ValueError(f"nxq_qkv_proj_f32 requires cols%32==0 and qtype in (40,41,43), got cols={c_i}, qtype={qt}")
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, c_i)
    M = int(x2.shape[0])
    yq = np.empty((M, qr), dtype=np.float32)
    yk = np.empty((M, kr), dtype=np.float32)
    yv = np.empty((M, vr), dtype=np.float32)
    if M == 0:
        return (
            yq.reshape(*orig_shape[:-1], qr),
            yk.reshape(*orig_shape[:-1], kr),
            yv.reshape(*orig_shape[:-1], vr),
        )
    bq = _as_readonly_u8(wq_q)
    bk = _as_readonly_u8(wk_q)
    bv = _as_readonly_u8(wv_q)
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxq_qkv_proj_f32", None) if lib is not None else None
    if fn is not None:
        rc = int(
            fn(
                bq.ctypes.data,
                bk.ctypes.data,
                bv.ctypes.data,
                qr,
                kr,
                vr,
                c_i,
                qt,
                x2.ctypes.data,
                M,
                _nxq_csr_ptr(oq),
                _nxq_csr_ptr(ok),
                _nxq_csr_ptr(ov),
                yq.ctypes.data,
                yk.ctypes.data,
                yv.ctypes.data,
            )
        )
        if rc == 0:
            return (
                yq.reshape(*orig_shape[:-1], qr),
                yk.reshape(*orig_shape[:-1], kr),
                yv.reshape(*orig_shape[:-1], vr),
            )
    x_rot = _fwht32_np(x2)
    np.matmul(x_rot, _dequant_nxq_rot_np(bq, qr, c_i, qt).T, out=yq)
    np.matmul(x_rot, _dequant_nxq_rot_np(bk, kr, c_i, qt).T, out=yk)
    np.matmul(x_rot, _dequant_nxq_rot_np(bv, vr, c_i, qt).T, out=yv)
    _apply_csr_opt_np(oq, x2, yq, row_ptr_q, col_idx_q, vals_q)
    _apply_csr_opt_np(ok, x2, yk, row_ptr_k, col_idx_k, vals_k)
    _apply_csr_opt_np(ov, x2, yv, row_ptr_v, col_idx_v, vals_v)
    return (
        yq.reshape(*orig_shape[:-1], qr),
        yk.reshape(*orig_shape[:-1], kr),
        yv.reshape(*orig_shape[:-1], vr),
    )


def nxq_ffn_swiglu_f32(
    wgate_q: bytes | bytearray | memoryview | np.ndarray,
    wup_q: bytes | bytearray | memoryview | np.ndarray,
    inter_dim: int,
    hidden_dim: int,
    qtype: int,
    x_f32: np.ndarray,
    *,
    gate_threshold: float = 0.0,
    ogate: Optional[NexusSparseOutliersC] = None,
    oup: Optional[NexusSparseOutliersC] = None,
    row_ptr_g: Optional[np.ndarray] = None,
    col_idx_g: Optional[np.ndarray] = None,
    vals_g: Optional[np.ndarray] = None,
    row_ptr_u: Optional[np.ndarray] = None,
    col_idx_u: Optional[np.ndarray] = None,
    vals_u: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Fused Gate+Up+SwiGLU NXQ projection with optional gate-first pruning."""
    i_d, h_d, qt = int(inter_dim), int(hidden_dim), int(qtype)
    if (h_d % 32) != 0 or qt not in (NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8):
        raise ValueError(f"nxq_ffn_swiglu_f32 requires hidden%32==0 and qtype in (40,41,43), got hidden={h_d}, qtype={qt}")
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, h_d)
    M = int(x2.shape[0])
    out = np.empty((M, i_d), dtype=np.float32)
    if M == 0:
        return out.reshape(*orig_shape[:-1], i_d), 0
    bg = _as_readonly_u8(wgate_q)
    bu = _as_readonly_u8(wup_q)
    thr = float(gate_threshold)
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxq_ffn_swiglu_f32", None) if lib is not None else None
    if fn is not None:
        active_c = ctypes.c_uint32(0)
        rc = int(
            fn(
                bg.ctypes.data,
                bu.ctypes.data,
                i_d,
                h_d,
                qt,
                x2.ctypes.data,
                M,
                ctypes.c_float(thr),
                _nxq_csr_ptr(ogate),
                _nxq_csr_ptr(oup),
                out.ctypes.data,
                ctypes.byref(active_c),
            )
        )
        if rc == 0:
            return out.reshape(*orig_shape[:-1], i_d), int(active_c.value)
    x_rot = _fwht32_np(x2)
    g = x_rot @ _dequant_nxq_rot_np(bg, i_d, h_d, qt).T
    _apply_csr_opt_np(ogate, x2, g, row_ptr_g, col_idx_g, vals_g)
    if thr > 0.0:
        active_mask = np.abs(g) >= np.float32(thr)
        active_count = int(np.count_nonzero(active_mask))
        out.fill(np.float32(0.0))
        if active_count > 0:
            u = x_rot @ _dequant_nxq_rot_np(bu, i_d, h_d, qt).T
            _apply_csr_opt_np(oup, x2, u, row_ptr_u, col_idx_u, vals_u)
            silu_g = g / (np.float32(1.0) + np.exp(-np.clip(g, -60.0, 60.0)))
            out[active_mask] = (silu_g * u)[active_mask]
    else:
        active_count = M * i_d
        u = x_rot @ _dequant_nxq_rot_np(bu, i_d, h_d, qt).T
        _apply_csr_opt_np(oup, x2, u, row_ptr_u, col_idx_u, vals_u)
        silu_g = g / (np.float32(1.0) + np.exp(-np.clip(g, -60.0, 60.0)))
        np.multiply(silu_g, u, out=out)
    return out.reshape(*orig_shape[:-1], i_d), active_count


def nxq_shadow_forward_f32(
    layers_desc: Any,
    num_layers: int,
    final_norm_f32: Optional[np.ndarray],
    lm_head_f32: Optional[np.ndarray],
    lm_head_q: Any,
    lm_head_qtype: int,
    lm_head_outliers: Any,
    vocab_size: int,
    hidden_dim: int,
    inter_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    x_in_f32: np.ndarray,
    M: int,
    pos_ids: Optional[np.ndarray],
    attn_mask: Optional[np.ndarray],
    kv_prefix_len: int,
    kv_max_seq: int,
    kv_k_f32: np.ndarray,
    kv_v_f32: np.ndarray,
    out_hidden: Optional[np.ndarray],
    out_logits: Optional[np.ndarray],
    *,
    _fn: Any = None,
) -> int:
    """Zero-overhead ctypes dispatch to native `nexus_nxq_shadow_forward_f32`."""
    fn = _fn
    if fn is None:
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_nxq_shadow_forward_f32", None) if lib is not None else None
        if fn is None:
            return -4
    if isinstance(layers_desc, Sequence) and not isinstance(layers_desc, ctypes.Array):
        layers_arg = (NexusNxqShadowLayerDescC * int(num_layers))(*layers_desc)
    else:
        layers_arg = layers_desc
    lm_q_ptr = _ptr_or_null(_as_readonly_u8(lm_head_q) if isinstance(lm_head_q, (bytes, bytearray, memoryview)) else lm_head_q)
    return int(
        fn(
            layers_arg,
            int(num_layers),
            _ptr_or_null(final_norm_f32),
            _ptr_or_null(lm_head_f32),
            lm_q_ptr,
            int(lm_head_qtype),
            _nxq_csr_ptr(lm_head_outliers),
            int(vocab_size),
            int(hidden_dim),
            int(inter_dim),
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            float(rms_eps),
            float(rope_theta),
            _ptr_or_null(x_in_f32),
            int(M),
            _ptr_or_null(pos_ids),
            _ptr_or_null(attn_mask),
            int(kv_prefix_len),
            int(kv_max_seq),
            _ptr_or_null(kv_k_f32),
            _ptr_or_null(kv_v_f32),
            _ptr_or_null(out_hidden),
            _ptr_or_null(out_logits),
        )
    )


def ggml_try_ffn_swiglu_nxq_f32(
    wgate_q: bytes | bytearray | memoryview | np.ndarray,
    wup_q: bytes | bytearray | memoryview | np.ndarray,
    inter_dim: int,
    hidden_dim: int,
    ggml_type: int,
    x_f32: np.ndarray,
    *,
    gate_threshold: float = 0.0,
    ogate: Optional[NexusSparseOutliersC] = None,
    oup: Optional[NexusSparseOutliersC] = None,
) -> tuple[int, np.ndarray, int]:
    """GGML fused NXQ Gate+Up+SwiGLU bridge: `(rc, out, active_count)` (`1`=handled, `0`=fallback, `<0`=err)."""
    i_d, h_d, qt = int(inter_dim), int(hidden_dim), int(ggml_type)
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    orig_shape = x.shape
    x2 = x.reshape(-1, h_d)
    M = int(x2.shape[0])
    out = np.empty((M, i_d), dtype=np.float32)
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_ggml_try_ffn_swiglu_nxq_f32", None) if lib is not None else None
    if fn is None or M == 0:
        return 0, out.reshape(*orig_shape[:-1], i_d), 0
    bg = _as_readonly_u8(wgate_q)
    bu = _as_readonly_u8(wup_q)
    active_c = ctypes.c_uint32(0)
    rc = int(
        fn(
            bg.ctypes.data,
            bu.ctypes.data,
            i_d,
            h_d,
            qt,
            x2.ctypes.data,
            M,
            ctypes.c_float(float(gate_threshold)),
            _nxq_csr_ptr(ogate),
            _nxq_csr_ptr(oup),
            out.ctypes.data,
            ctypes.byref(active_c),
        )
    )
    return rc, out.reshape(*orig_shape[:-1], i_d), int(active_c.value)


# ============================================================================
# NEXUS v48.0 OMNISCIENCE — Python FFI Wrappers
# ============================================================================

_NXAQ_MAGIC_V48 = b"NXAQ3101"
_NXAQ_HDR_V48_SIZE = 32
_NXAQ_BLOCK_SIZES: dict[int, int] = {
    NEXUS_QTYPE_Q4_0: 18,
    NEXUS_QTYPE_Q8_0: 34,
    NEXUS_QTYPE_NXQ4_H: 18,
    NEXUS_QTYPE_NXQ2_H: 10,
    NEXUS_QTYPE_NXQ2_E8: 10,
}


def nxq_shadow_create(
    layers_desc: Any,
    num_layers: int,
    embed_weight_f32: Optional[np.ndarray],
    final_norm_f32: Optional[np.ndarray],
    lm_head_f32: Optional[np.ndarray],
    lm_head_nxq: Any,
    lm_head_qtype: int,
    lm_head_outliers: Any,
    vocab_size: int,
    hidden_dim: int,
    inter_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    max_seq: int,
) -> int:
    """Create a persistent native `NexusNxqShadowRunnerHandle*` (returns int handle or 0)."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxq_shadow_create", None) if lib is not None else None
    if fn is None:
        return 0
    if isinstance(layers_desc, Sequence) and not isinstance(layers_desc, ctypes.Array):
        layers_arg = (NexusNxqShadowLayerDescC * int(num_layers))(*layers_desc)
    else:
        layers_arg = layers_desc
    lm_q_ptr = _ptr_or_null(
        _as_readonly_u8(lm_head_nxq) if isinstance(lm_head_nxq, (bytes, bytearray, memoryview)) else lm_head_nxq
    )
    h = fn(
        layers_arg,
        int(num_layers),
        _ptr_or_null(embed_weight_f32),
        _ptr_or_null(final_norm_f32),
        _ptr_or_null(lm_head_f32),
        lm_q_ptr,
        int(lm_head_qtype),
        _nxq_csr_ptr(lm_head_outliers),
        int(vocab_size),
        int(hidden_dim),
        int(inter_dim),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        float(rms_eps),
        float(rope_theta),
        int(max_seq),
    )
    return int(h or 0)


def nxq_shadow_destroy(handle: int) -> None:
    """Destroy a persistent `NexusNxqShadowRunnerHandle*`."""
    if not handle:
        return
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxq_shadow_destroy", None) if lib is not None else None
    if fn is not None:
        fn(ctypes.c_void_p(int(handle)))


def nxq_shadow_forward_handle_f32(
    handle: int,
    token_ids: Optional[np.ndarray],
    x_in_f32: Optional[np.ndarray],
    M: int,
    pos_ids: Optional[np.ndarray],
    attn_mask: Optional[np.ndarray],
    prefix_len: int,
    kv_k: np.ndarray,
    kv_v: np.ndarray,
    logits_last_only: bool,
    out_hidden: Optional[np.ndarray],
    out_logits: Optional[np.ndarray],
    *,
    _fn: Any = None,
) -> int:
    """Run forward pass on a persistent `NexusNxqShadowRunnerHandle*`."""
    if not handle:
        return -4
    fn = _fn
    if fn is None:
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_nxq_shadow_forward_handle_f32", None) if lib is not None else None
        if fn is None:
            return -4
    return int(
        fn(
            ctypes.c_void_p(int(handle)),
            _ptr_or_null(token_ids),
            _ptr_or_null(x_in_f32),
            int(M),
            _ptr_or_null(pos_ids),
            _ptr_or_null(attn_mask),
            int(prefix_len),
            _ptr_or_null(kv_k),
            _ptr_or_null(kv_v),
            1 if logits_last_only else 0,
            _ptr_or_null(out_hidden),
            _ptr_or_null(out_logits),
        )
    )


def nxq_shadow_draft_tree_f32(
    handle: int,
    root_token: int,
    prefix_len: int,
    d1_len: int,
    d2_len: int,
    kv_k: np.ndarray,
    kv_v: np.ndarray,
    *,
    _fn: Any = None,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Draft a depth-2 NXQ speculative tree `(tokens, parents, depths)` in 2 native calls."""
    if not handle or int(d1_len) <= 0:
        return None
    fn = _fn
    if fn is None:
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_nxq_shadow_draft_tree_f32", None) if lib is not None else None
        if fn is None:
            return None
    max_nodes = 1 + int(d1_len) + max(0, int(d2_len))
    out_toks = np.empty(max_nodes, dtype=np.int32)
    out_pars = np.empty(max_nodes, dtype=np.int32)
    out_deps = np.empty(max_nodes, dtype=np.int32)
    n_nodes_c = ctypes.c_uint32(0)
    rc = int(
        fn(
            ctypes.c_void_p(int(handle)),
            int(root_token),
            int(prefix_len),
            int(d1_len),
            max(0, int(d2_len)),
            _ptr_or_null(kv_k),
            _ptr_or_null(kv_v),
            out_toks.ctypes.data,
            out_pars.ctypes.data,
            out_deps.ctypes.data,
            ctypes.byref(n_nodes_c),
        )
    )
    if rc != 0:
        return None
    n = int(n_nodes_c.value)
    return out_toks[:n], out_pars[:n], out_deps[:n]


class NxqShadowRunner:
    """RAII wrapper around persistent `NexusNxqShadowRunnerHandle*`."""

    def __init__(
        self,
        layers_desc: Any,
        num_layers: int,
        embed_weight_f32: Optional[np.ndarray],
        final_norm_f32: Optional[np.ndarray],
        lm_head_f32: Optional[np.ndarray],
        lm_head_nxq: Any,
        lm_head_qtype: int,
        lm_head_outliers: Any,
        vocab_size: int,
        hidden_dim: int,
        inter_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        rope_theta: float,
        max_seq: int,
        *,
        keepalive: Optional[list[Any]] = None,
    ) -> None:
        if isinstance(layers_desc, Sequence) and not isinstance(layers_desc, ctypes.Array):
            layers_arr = (NexusNxqShadowLayerDescC * int(num_layers))(*layers_desc)
        else:
            layers_arr = layers_desc
        self._layers_arr = layers_arr
        self._embed_f32 = embed_weight_f32
        self._final_norm_f32 = final_norm_f32
        self._lm_head_f32 = lm_head_f32
        self._lm_head_nxq = lm_head_nxq
        self._lm_head_outliers = lm_head_outliers
        self._keepalive: list[Any] = list(keepalive) if keepalive is not None else []
        self.max_seq = int(max_seq)
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        lib = _get_core_lib()
        self._lib_gen = _CORE_LIB_GEN
        self._fn_fwd = getattr(lib, "nexus_nxq_shadow_forward_handle_f32", None) if lib is not None else None
        self._fn_draft = getattr(lib, "nexus_nxq_shadow_draft_tree_f32", None) if lib is not None else None
        self._fn_destroy = getattr(lib, "nexus_nxq_shadow_destroy", None) if lib is not None else None
        self._handle: int = nxq_shadow_create(
            layers_arr,
            num_layers,
            embed_weight_f32,
            final_norm_f32,
            lm_head_f32,
            lm_head_nxq,
            lm_head_qtype,
            lm_head_outliers,
            vocab_size,
            hidden_dim,
            inter_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rms_eps,
            rope_theta,
            max_seq,
        )

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def valid(self) -> bool:
        return bool(self._handle)

    def forward_handle_f32(
        self,
        token_ids: Optional[np.ndarray],
        x_in_f32: Optional[np.ndarray],
        M: int,
        pos_ids: Optional[np.ndarray],
        attn_mask: Optional[np.ndarray],
        prefix_len: int,
        kv_k: np.ndarray,
        kv_v: np.ndarray,
        logits_last_only: bool,
        out_hidden: Optional[np.ndarray],
        out_logits: Optional[np.ndarray],
    ) -> int:
        return nxq_shadow_forward_handle_f32(
            self._handle,
            token_ids,
            x_in_f32,
            M,
            pos_ids,
            attn_mask,
            prefix_len,
            kv_k,
            kv_v,
            logits_last_only,
            out_hidden,
            out_logits,
            _fn=self._fn_fwd,
        )

    def draft_tree_f32(
        self,
        root_token: int,
        prefix_len: int,
        d1_len: int,
        d2_len: int,
        kv_k: np.ndarray,
        kv_v: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return nxq_shadow_draft_tree_f32(
            self._handle,
            root_token,
            prefix_len,
            d1_len,
            d2_len,
            kv_k,
            kv_v,
            _fn=self._fn_draft,
        )

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(int(h)))
            else:
                nxq_shadow_destroy(h)

    def __enter__(self) -> "NxqShadowRunner":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def nxar_quant_encode(
    data: bytes | bytearray | memoryview | np.ndarray,
    qtype: int,
    enc_flags: int = 0,
) -> Optional[bytes]:
    """Encode quantized weight blocks with NXAR-Q (`NXAQ3101`).

    Returns compressed `bytes` if strictly smaller than `data`, or `None` on
    `RAW_BYPASS` (0 B bloat), unsupported qtype, or unavailable native codec.
    """
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxar_quant_encode", None) if lib is not None else None
    if fn is None:
        return None
    src = _as_readonly_u8(data)
    nbytes = int(src.size)
    if nbytes == 0:
        return None
    out_cap = nbytes + 64
    out_buf = np.empty(out_cap, dtype=np.uint8)
    rc = int(fn(src.ctypes.data, nbytes, int(qtype), out_buf.ctypes.data, out_cap, int(enc_flags)))
    if rc <= 0:
        return None
    return out_buf[:rc].tobytes()


def nxar_quant_decode(
    data: bytes | bytearray | memoryview | np.ndarray,
    expected_qtype: int,
    out_nbytes: Optional[int] = None,
    verify_crc: bool = True,
) -> bytes:
    """Decode an `NXAQ3101` blob back to exact original quantized weight bytes."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_nxar_quant_decode", None) if lib is not None else None
    if fn is None:
        raise RuntimeError("nexus_nxar_quant_decode is not available")
    src = _as_readonly_u8(data)
    src_bytes = int(src.size)
    if out_nbytes is None:
        if src_bytes < _NXAQ_HDR_V48_SIZE:
            raise ValueError(f"NXAQ3101 buffer too short: {src_bytes} bytes")
        hdr = src[:_NXAQ_HDR_V48_SIZE].tobytes()
        if hdr[:8] != _NXAQ_MAGIC_V48:
            raise ValueError(f"Invalid NXAQ3101 magic: {hdr[:8]!r}")
        qt = int(hdr[8])
        bsz = _NXAQ_BLOCK_SIZES.get(qt)
        if bsz is None:
            raise ValueError(f"Unsupported NXAQ3101 qtype={qt}")
        num_blocks = int(struct.unpack_from("<I", hdr, 16)[0])
        cap = num_blocks * bsz
    else:
        cap = max(0, int(out_nbytes))
    out_buf = np.empty(max(1, cap), dtype=np.uint8)
    out_c = ctypes.c_uint64(0)
    rc = int(
        fn(
            src.ctypes.data,
            src_bytes,
            int(expected_qtype),
            out_buf.ctypes.data,
            cap,
            ctypes.byref(out_c),
            1 if verify_crc else 0,
        )
    )
    if rc != 0:
        raise ValueError(f"nexus_nxar_quant_decode failed rc={rc}")
    return out_buf[: int(out_c.value)].tobytes()


def wire_pack_f32(
    x: np.ndarray,
    mode_id: int,
    prev: Optional[np.ndarray] = None,
    delta_rms_thresh: float = 0.05,
    seq_id: int = 0,
    key: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
) -> Optional[tuple[bytes, int]]:
    """Pack a 1D/2D FP32 activation into an authenticated `NXAC` wire packet."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_wire_pack_f32", None) if lib is not None else None
    if fn is None:
        return None
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr2 = arr.reshape(1, -1)
    elif arr.ndim == 2:
        arr2 = arr
    else:
        raise ValueError(f"wire_pack_f32 expects 1D or 2D array, got {arr.shape}")
    rows, cols = int(arr2.shape[0]), int(arr2.shape[1])
    prev_arr: Optional[np.ndarray] = None
    if prev is not None:
        prev_arr = np.ascontiguousarray(prev, dtype=np.float32).reshape(rows, cols)
    key_u8 = _as_readonly_u8(key) if key is not None else None
    if key_u8 is not None and int(key_u8.size) != 32:
        raise ValueError(f"wire_pack_f32 key must be 32 bytes, got {key_u8.size}")
    n_groups = (cols + 31) // 32
    n_blocks = rows * n_groups
    out_cap = max(256, rows * cols * 4 + n_blocks * 20 + 256)
    out_buf = np.empty(out_cap, dtype=np.uint8)
    out_bytes = ctypes.c_uint64(0)
    out_flags = ctypes.c_uint32(0)
    rc = int(
        fn(
            arr2.ctypes.data,
            prev_arr.ctypes.data if prev_arr is not None else 0,
            rows,
            cols,
            int(mode_id),
            float(delta_rms_thresh),
            int(seq_id) & 0xFFFFFFFFFFFFFFFF,
            key_u8.ctypes.data if key_u8 is not None else 0,
            out_buf.ctypes.data,
            out_cap,
            ctypes.byref(out_bytes),
            ctypes.byref(out_flags),
        )
    )
    if rc != 0:
        return None
    return out_buf[: int(out_bytes.value)].tobytes(), int(out_flags.value)


def wire_unpack_f32(
    pkt: bytes | bytearray | memoryview | np.ndarray,
    prev: Optional[np.ndarray] = None,
    key: Optional[bytes | bytearray | memoryview | np.ndarray] = None,
    max_rows: int = 0,
    max_cols: int = 0,
) -> Optional[tuple[np.ndarray, int, int, int]]:
    """Unpack & MAC-verify an `NXAC` wire packet into `(arr_f32, mode_id, seq_id, flags)`.

    Returns `None` only when native library lacks `nexus_wire_unpack_f32`.
    Raises `ValueError` on MAC mismatch, corruption, or any non-zero C error code.
    """
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_wire_unpack_f32", None) if lib is not None else None
    if fn is None:
        return None
    src = _as_readonly_u8(pkt)
    pkt_bytes = int(src.size)
    if max_rows > 0 and max_cols > 0:
        mr, mc = int(max_rows), int(max_cols)
    elif pkt_bytes >= 40:
        hdr_r, hdr_c = struct.unpack_from("<II", src[:16].tobytes(), 8)
        if hdr_r > 0 and hdr_c > 0 and (int(hdr_r) * int(hdr_c)) <= (64 * 1024 * 1024):
            mr, mc = int(hdr_r), int(hdr_c)
        else:
            mr, mc = 1, 1
    else:
        mr, mc = 1, 1
    out_arr = np.empty((mr, mc), dtype=np.float32)
    prev_arr = np.ascontiguousarray(prev, dtype=np.float32) if prev is not None else None
    key_u8 = _as_readonly_u8(key) if key is not None else None
    if key_u8 is not None and int(key_u8.size) != 32:
        raise ValueError(f"wire_unpack_f32 key must be 32 bytes, got {key_u8.size}")
    o_rows = ctypes.c_uint32(0)
    o_cols = ctypes.c_uint32(0)
    o_mode = ctypes.c_uint32(0)
    o_seq = ctypes.c_uint64(0)
    o_flags = ctypes.c_uint32(0)
    rc = int(
        fn(
            src.ctypes.data,
            pkt_bytes,
            prev_arr.ctypes.data if prev_arr is not None else 0,
            key_u8.ctypes.data if key_u8 is not None else 0,
            out_arr.ctypes.data,
            mr,
            mc,
            ctypes.byref(o_rows),
            ctypes.byref(o_cols),
            ctypes.byref(o_mode),
            ctypes.byref(o_seq),
            ctypes.byref(o_flags),
        )
    )
    if rc != 0:
        raise ValueError(f"nexus_wire_unpack_f32 failed rc={rc}")
    r = int(o_rows.value)
    c = int(o_cols.value)
    if r == mr and c == mc:
        res = out_arr
    else:
        res = np.ascontiguousarray(out_arr.ravel()[: r * c].reshape(r, c))
    return res, int(o_mode.value), int(o_seq.value), int(o_flags.value)


def ssm_spec_enable_ring_slots(handle: int, num_slots: int, max_ring_bytes: int) -> int:
    """Enable O(1) ring-slot SSM state buffering on a native `NexusSsmSpecHandle*`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_ssm_spec_enable_ring_slots", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    return int(fn(ctypes.c_void_p(int(handle)), int(num_slots), int(max_ring_bytes)))


def ssm_spec_wave_deltanet_f32(
    handle: int,
    layer_idx: int,
    x_qkv_in: np.ndarray,
    conv_w: Optional[np.ndarray],
    alpha: np.ndarray,
    beta: np.ndarray,
    num_heads: int,
    d_k: int,
    d_v: int,
    parents: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Run a ring-slot Gated DeltaNet speculative wave over `T` tokens/tree nodes."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_ssm_spec_wave_deltanet_f32", None) if lib is not None else None
    if not handle or fn is None:
        return None
    xq = np.ascontiguousarray(x_qkv_in, dtype=np.float32)
    T = int(xq.shape[0])
    qkv_dim = int(xq.shape[1]) if xq.ndim >= 2 else int(xq.size)
    cw_arr: Optional[np.ndarray] = None
    cw_width = 0
    if conv_w is not None:
        cw_arr = np.ascontiguousarray(conv_w, dtype=np.float32)
        cw_width = int(cw_arr.shape[-1]) if cw_arr.ndim >= 2 else int(cw_arr.size)
    a_arr = np.ascontiguousarray(alpha, dtype=np.float32)
    b_arr = np.ascontiguousarray(beta, dtype=np.float32)
    p_arr = np.ascontiguousarray(parents, dtype=np.int32) if parents is not None else None
    out_y = np.empty((T, int(num_heads), int(d_v)), dtype=np.float32)
    rc = int(
        fn(
            ctypes.c_void_p(int(handle)),
            int(layer_idx),
            T,
            p_arr.ctypes.data if p_arr is not None else 0,
            xq.ctypes.data,
            qkv_dim,
            cw_arr.ctypes.data if cw_arr is not None else 0,
            cw_width,
            a_arr.ctypes.data,
            b_arr.ctypes.data,
            int(num_heads),
            int(d_k),
            int(d_v),
            out_y.ctypes.data,
        )
    )
    return out_y if rc == 0 else None


def ssm_spec_commit_slot(handle: int, accepted_node_idx: int) -> int:
    """Commit accepted ring slot index (`<0` keeps active slot unchanged in O(1))."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_ssm_spec_commit_slot", None) if lib is not None else None
    if not handle or fn is None:
        return -1
    return int(fn(ctypes.c_void_p(int(handle)), int(accepted_node_idx)))


_HYBRID_FN_GEN: int = -1
_FN_HC_PRE_RMSNORM: Any = None
_FN_HC_POST_MIX_MEAN: Any = None
_FN_DELTANET_FWD: Any = None
_FN_MOE_FFN: Any = None


def _refresh_hybrid_fns() -> None:
    global _HYBRID_FN_GEN, _FN_HC_PRE_RMSNORM, _FN_HC_POST_MIX_MEAN, _FN_DELTANET_FWD, _FN_MOE_FFN
    lib = _get_core_lib()
    if _HYBRID_FN_GEN == _CORE_LIB_GEN:
        return
    if lib is not None:
        _FN_HC_PRE_RMSNORM = getattr(lib, "nexus_hc_pre_rmsnorm_f32", None)
        _FN_HC_POST_MIX_MEAN = getattr(lib, "nexus_hc_post_mix_mean_f32", None)
        _FN_DELTANET_FWD = getattr(lib, "nexus_deltanet_forward_f32", None)
        _FN_MOE_FFN = getattr(lib, "nexus_moe_ffn_f32", None)
    else:
        _FN_HC_PRE_RMSNORM = None
        _FN_HC_POST_MIX_MEAN = None
        _FN_DELTANET_FWD = None
        _FN_MOE_FFN = None
    _HYBRID_FN_GEN = _CORE_LIB_GEN


def _ensure_f32_c(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float32)


def hc_pre_rmsnorm_f32(
    streams_tcd: np.ndarray,
    alpha_c: np.ndarray,
    norm_w_d: Optional[np.ndarray],
    rms_eps: float = 1e-5,
) -> Optional[np.ndarray]:
    """Fused HC pre-mix + RMSNorm: `[T, C, D]` -> `[T, D]`."""
    if _HYBRID_FN_GEN != _CORE_LIB_GEN:
        _refresh_hybrid_fns()
    fn = _FN_HC_PRE_RMSNORM
    if fn is None:
        return None
    s = _ensure_f32_c(streams_tcd)
    a = _ensure_f32_c(alpha_c)
    nw = _ensure_f32_c(norm_w_d) if norm_w_d is not None else None
    T, C, D = s.shape
    out = np.empty((T, D), dtype=np.float32)
    rc = fn(s.ctypes.data, a.ctypes.data, nw.ctypes.data if nw is not None else 0, T, C, D, float(rms_eps), out.ctypes.data)
    return out if rc == 0 else None


def hc_post_mix_mean_f32(
    streams_tcd: np.ndarray,
    layer_out_td: np.ndarray,
    beta_c: np.ndarray,
    h_res_cc: np.ndarray,
    want_mean: bool = True,
) -> Optional[tuple[np.ndarray, Optional[np.ndarray]]]:
    """Fused HC post-mix + optional mean: returns `(out_streams_tcd, out_mean_td | None)`."""
    if _HYBRID_FN_GEN != _CORE_LIB_GEN:
        _refresh_hybrid_fns()
    fn = _FN_HC_POST_MIX_MEAN
    if fn is None:
        return None
    s = _ensure_f32_c(streams_tcd)
    lo = _ensure_f32_c(layer_out_td)
    b = _ensure_f32_c(beta_c)
    hr = _ensure_f32_c(h_res_cc)
    T, C, D = s.shape
    out_s = np.empty((T, C, D), dtype=np.float32)
    out_m = np.empty((T, D), dtype=np.float32) if want_mean else None
    rc = fn(
        s.ctypes.data,
        lo.ctypes.data,
        b.ctypes.data,
        hr.ctypes.data,
        T,
        C,
        D,
        out_s.ctypes.data,
        out_m.ctypes.data if out_m is not None else 0,
    )
    if rc != 0:
        return None
    return out_s, out_m


def deltanet_forward_f32(
    x_td: np.ndarray,
    num_heads: int,
    d_k: int,
    d_v: int,
    w_fused: np.ndarray,
    conv_w: Optional[np.ndarray],
    conv_state: Optional[np.ndarray],
    s_state: np.ndarray,
    a_log: Optional[np.ndarray] = None,
    dt_bias: Optional[np.ndarray] = None,
    norm_w: Optional[np.ndarray] = None,
    rms_eps: float = 1e-5,
    w_out: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Fused native Gated DeltaNet forward `[T, H]` -> `[T, H]` (updates `conv_state` & `s_state` in place)."""
    if w_out is None:
        raise ValueError("deltanet_forward_f32 requires w_out")
    if _HYBRID_FN_GEN != _CORE_LIB_GEN:
        _refresh_hybrid_fns()
    fn = _FN_DELTANET_FWD
    if fn is None:
        return None
    x = _ensure_f32_c(x_td)
    T, H = x.shape
    wf = _ensure_f32_c(w_fused)
    wo = _ensure_f32_c(w_out)
    cw_arr: Optional[np.ndarray] = None
    cw_w = 0
    cs_arr: Optional[np.ndarray] = None
    if conv_w is not None and conv_state is not None:
        cw_arr = _ensure_f32_c(conv_w)
        cw_w = cw_arr.shape[-1]
        cs_arr = _ensure_f32_c(conv_state)
    st_arr = _ensure_f32_c(s_state)
    al = _ensure_f32_c(a_log) if a_log is not None else None
    db = _ensure_f32_c(dt_bias) if dt_bias is not None else None
    nw = _ensure_f32_c(norm_w) if norm_w is not None else None
    out = np.empty((T, H), dtype=np.float32)
    rc = fn(
        x.ctypes.data,
        T,
        H,
        int(num_heads),
        int(d_k),
        int(d_v),
        wf.ctypes.data,
        cw_w,
        cw_arr.ctypes.data if cw_arr is not None else 0,
        cs_arr.ctypes.data if cs_arr is not None else 0,
        st_arr.ctypes.data,
        al.ctypes.data if al is not None else 0,
        db.ctypes.data if db is not None else 0,
        nw.ctypes.data if nw is not None else 0,
        float(rms_eps),
        wo.ctypes.data,
        out.ctypes.data,
    )
    if rc != 0:
        return None
    if st_arr is not s_state:
        s_state[...] = st_arr
    if cs_arr is not None and conv_state is not None and cs_arr is not conv_state:
        conv_state[...] = cs_arr
    return out


def moe_ffn_f32(
    x_th: np.ndarray,
    top_k: int,
    w_router_eh: np.ndarray,
    w_gate_eih: np.ndarray,
    w_up_eih: np.ndarray,
    w_down_ehi: np.ndarray,
    w_sh_gate: Optional[np.ndarray] = None,
    w_sh_up: Optional[np.ndarray] = None,
    w_sh_down: Optional[np.ndarray] = None,
    norm_topk_prob: bool = True,
) -> Optional[np.ndarray]:
    """Fused native sparse top-k MoE FFN `[T, H]` -> `[T, H]`."""
    if _HYBRID_FN_GEN != _CORE_LIB_GEN:
        _refresh_hybrid_fns()
    fn = _FN_MOE_FFN
    if fn is None:
        return None
    x = _ensure_f32_c(x_th)
    T, H = x.shape
    wr = _ensure_f32_c(w_router_eh)
    wg = _ensure_f32_c(w_gate_eih)
    wu = _ensure_f32_c(w_up_eih)
    wd = _ensure_f32_c(w_down_ehi)
    num_experts = wg.shape[0]
    inter_dim = wg.shape[1]
    sg = _ensure_f32_c(w_sh_gate) if w_sh_gate is not None else None
    su = _ensure_f32_c(w_sh_up) if w_sh_up is not None else None
    sd = _ensure_f32_c(w_sh_down) if w_sh_down is not None else None
    sh_inter = sg.shape[0] if (sg is not None and su is not None and sd is not None) else 0
    out = np.empty((T, H), dtype=np.float32)
    rc = fn(
        x.ctypes.data,
        T,
        H,
        num_experts,
        int(top_k),
        inter_dim,
        wr.ctypes.data,
        wg.ctypes.data,
        wu.ctypes.data,
        wd.ctypes.data,
        sg.ctypes.data if sh_inter > 0 and sg is not None else 0,
        su.ctypes.data if sh_inter > 0 and su is not None else 0,
        sd.ctypes.data if sh_inter > 0 and sd is not None else 0,
        sh_inter,
        1 if norm_topk_prob else 0,
        out.ctypes.data,
    )
    return out if rc == 0 else None


def taylor_forecast_add_f32(
    base: np.ndarray,
    d0: np.ndarray,
    d1: Optional[np.ndarray] = None,
    d2: Optional[np.ndarray] = None,
    d3: Optional[np.ndarray] = None,
    c1: float = 0.0,
    c2: float = 0.0,
    c3: float = 0.0,
) -> Optional[np.ndarray]:
    """SIMD Taylor forecast: `base + d0 + c1*d1 + c2*d2 + c3*d3` (returns `None` on non-finite or error)."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_taylor_forecast_add_f32", None) if lib is not None else None
    if fn is None:
        return None
    b = np.ascontiguousarray(base, dtype=np.float32)
    a0 = np.ascontiguousarray(d0, dtype=np.float32)
    a1 = np.ascontiguousarray(d1, dtype=np.float32) if d1 is not None else None
    a2 = np.ascontiguousarray(d2, dtype=np.float32) if d2 is not None else None
    a3 = np.ascontiguousarray(d3, dtype=np.float32) if d3 is not None else None
    out = np.empty_like(b)
    rc = int(
        fn(
            b.ctypes.data,
            a0.ctypes.data,
            a1.ctypes.data if a1 is not None else 0,
            a2.ctypes.data if a2 is not None else 0,
            a3.ctypes.data if a3 is not None else 0,
            float(c1),
            float(c2),
            float(c3),
            int(b.size),
            out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def diffusion_drift_gate_f32(
    cur: np.ndarray,
    prev: np.ndarray,
    prev_vel: Optional[np.ndarray] = None,
    dt: float = 1.0,
) -> Optional[tuple[float, float]]:
    """Compute `(l1_diff, l1_accel)` for diffusion drift gating via SIMD."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_diffusion_drift_gate_f32", None) if lib is not None else None
    if fn is None:
        return None
    c = np.ascontiguousarray(cur, dtype=np.float32)
    p = np.ascontiguousarray(prev, dtype=np.float32)
    pv = np.ascontiguousarray(prev_vel, dtype=np.float32) if prev_vel is not None else None
    l1_d = ctypes.c_double(0.0)
    l1_a = ctypes.c_double(0.0)
    rc = int(
        fn(
            c.ctypes.data,
            p.ctypes.data,
            pv.ctypes.data if pv is not None else 0,
            float(dt),
            int(c.size),
            ctypes.byref(l1_d),
            ctypes.byref(l1_a),
        )
    )
    if rc != 0:
        return None
    return float(l1_d.value), float(l1_a.value)


def cache3d_classify_bf16_f32(
    cur_bf16: np.ndarray,
    prev_bf16: np.ndarray,
    tile_bounds: np.ndarray,
    static_thresh: float,
    linear_thresh: float,
) -> Optional[np.ndarray]:
    """Classify BF16 `[B, C, T, H, W]` tiles into `{0=static, 1=linear, 2=dynamic}`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_cache3d_classify_bf16_f32", None) if lib is not None else None
    if fn is None:
        return None
    c = np.ascontiguousarray(cur_bf16, dtype=np.uint16)
    p = np.ascontiguousarray(prev_bf16, dtype=np.uint16)
    tb = np.ascontiguousarray(tile_bounds, dtype=np.int32)
    B, C, T, H, W = (int(x) for x in c.shape)
    num_tiles = int(tb.shape[0])
    out_cls = np.empty(num_tiles, dtype=np.int32)
    rc = int(
        fn(
            c.ctypes.data,
            p.ctypes.data,
            B, C, T, H, W,
            tb.ctypes.data,
            num_tiles,
            float(static_thresh),
            float(linear_thresh),
            out_cls.ctypes.data,
        )
    )
    return out_cls if rc == 0 else None


def cache3d_forecast_bf16_f32(
    k0_bf16: np.ndarray,
    k1_bf16: Optional[np.ndarray],
    k2_bf16: Optional[np.ndarray],
    c1: float,
    c2: float,
    tile_bounds: np.ndarray,
    tile_classes: np.ndarray,
) -> Optional[np.ndarray]:
    """Tiled BF16 Cache3D Taylor forecast -> FP32 `[B, C, T, H, W]`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_cache3d_forecast_bf16_f32", None) if lib is not None else None
    if fn is None:
        return None
    k0 = np.ascontiguousarray(k0_bf16, dtype=np.uint16)
    k1 = np.ascontiguousarray(k1_bf16, dtype=np.uint16) if k1_bf16 is not None else None
    k2 = np.ascontiguousarray(k2_bf16, dtype=np.uint16) if k2_bf16 is not None else None
    tb = np.ascontiguousarray(tile_bounds, dtype=np.int32)
    tc = np.ascontiguousarray(tile_classes, dtype=np.int32)
    B, C, T, H, W = (int(x) for x in k0.shape)
    num_tiles = int(tb.shape[0])
    out_f32 = np.empty(k0.shape, dtype=np.float32)
    rc = int(
        fn(
            k0.ctypes.data,
            k1.ctypes.data if k1 is not None else 0,
            k2.ctypes.data if k2 is not None else 0,
            float(c1),
            float(c2),
            B, C, T, H, W,
            tb.ctypes.data,
            tc.ctypes.data,
            num_tiles,
            out_f32.ctypes.data,
        )
    )
    return out_f32 if rc == 0 else None


def visionzip_compress_f32(
    tokens_bnd: np.ndarray,
    k_dom: int,
    k_ctx: int,
    scores_bn: Optional[np.ndarray] = None,
    preserve_cls: bool = True,
) -> Optional[np.ndarray]:
    """Compress `[B, N, D]` visual tokens via native VisionZip dominant + contextual merge."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_visionzip_compress_f32", None) if lib is not None else None
    if fn is None:
        return None
    tok = np.ascontiguousarray(tokens_bnd, dtype=np.float32)
    B, N, D = int(tok.shape[0]), int(tok.shape[1]), int(tok.shape[2])
    eff_dom = min(max(0, int(k_dom)), N)
    eff_ctx = min(max(0, int(k_ctx)), N - eff_dom)
    M = eff_dom + eff_ctx
    sc = np.ascontiguousarray(scores_bn, dtype=np.float32) if scores_bn is not None else None
    out = np.empty((B, M, D), dtype=np.float32)
    rc = int(
        fn(
            tok.ctypes.data,
            sc.ctypes.data if sc is not None else 0,
            B, N, D,
            int(k_dom),
            int(k_ctx),
            1 if preserve_cls else 0,
            out.ctypes.data,
        )
    )
    return out if rc == 0 else None


def fastv_prune_f32(
    tokens_bnd: np.ndarray,
    attn_bn: np.ndarray,
    k_keep: int,
    preserve_prefix: int = 1,
    preserve_tail: int = 0,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Prune `[B, N, D]` visual tokens by attention salience -> `(out_bkd, indices_bk)`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_fastv_prune_f32", None) if lib is not None else None
    if fn is None:
        return None
    tok = np.ascontiguousarray(tokens_bnd, dtype=np.float32)
    att = np.ascontiguousarray(attn_bn, dtype=np.float32)
    B, N, D = int(tok.shape[0]), int(tok.shape[1]), int(tok.shape[2])
    eff_k = min(max(1, int(k_keep)), N)
    out = np.empty((B, eff_k, D), dtype=np.float32)
    idx = np.empty((B, eff_k), dtype=np.int32)
    rc = int(
        fn(
            tok.ctypes.data,
            att.ctypes.data,
            B, N, D,
            int(k_keep),
            int(preserve_prefix),
            int(preserve_tail),
            out.ctypes.data,
            idx.ctypes.data,
        )
    )
    return (out, idx) if rc == 0 else None


def tome_hierarchical_merge_f32(
    tokens_bnd: np.ndarray,
    stage_targets: Sequence[int] | np.ndarray,
) -> Optional[np.ndarray]:
    """Hierarchical multi-stage ToMe token merging `[B, N, D]` -> `[B, M, D]`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_tome_hierarchical_merge_f32", None) if lib is not None else None
    if fn is None:
        return None
    tok = np.ascontiguousarray(tokens_bnd, dtype=np.float32)
    st = np.ascontiguousarray(stage_targets, dtype=np.uint32).ravel()
    if st.size == 0:
        return tok.copy()
    B, N, D = int(tok.shape[0]), int(tok.shape[1]), int(tok.shape[2])
    out_buf = np.empty((B, N, D), dtype=np.float32)
    out_m = ctypes.c_uint32(0)
    rc = int(
        fn(
            tok.ctypes.data,
            B, N, D,
            st.ctypes.data,
            int(st.size),
            out_buf.ctypes.data,
            ctypes.byref(out_m),
        )
    )
    if rc != 0:
        return None
    m = int(out_m.value)
    return np.ascontiguousarray(out_buf.ravel()[: B * m * D].reshape(B, m, D))


def temporal_dedup_pack_f32(
    frames_btnd: np.ndarray,
    sim_thresh: float,
    max_skip: int,
    pack_tokens: bool = True,
) -> Optional[tuple[np.ndarray, Optional[np.ndarray], np.ndarray, int]]:
    """Fused temporal dedup + token packing -> `(keep_mask_btn, packed | None, kept_per_batch, total_kept)`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_temporal_dedup_pack_f32", None) if lib is not None else None
    if fn is None:
        return None
    fr = np.ascontiguousarray(frames_btnd, dtype=np.float32)
    B, T, N, D = int(fr.shape[0]), int(fr.shape[1]), int(fr.shape[2]), int(fr.shape[3])
    mask = np.empty((B, T, N), dtype=np.uint8)
    packed = np.empty((B * T * N, D), dtype=np.float32) if pack_tokens else None
    kept_b = np.empty(B, dtype=np.uint32)
    total_k = ctypes.c_uint64(0)
    rc = int(
        fn(
            fr.ctypes.data,
            B, T, N, D,
            float(sim_thresh),
            int(max_skip),
            mask.ctypes.data,
            packed.ctypes.data if packed is not None else 0,
            kept_b.ctypes.data,
            ctypes.byref(total_k),
        )
    )
    if rc != 0:
        return None
    tk = int(total_k.value)
    packed_out = np.ascontiguousarray(packed[:tk]) if packed is not None else None
    return mask.astype(bool), packed_out, kept_b, tk


def video_select_keyframes_f32(
    frames_tnd: np.ndarray,
    sim_thresh: float,
    max_gap: int,
) -> Optional[np.ndarray]:
    """Select video keyframes `[T, N, D]` in a single native SIMD pass."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_video_select_keyframes_f32", None) if lib is not None else None
    if fn is None:
        return None
    fr = np.ascontiguousarray(frames_tnd, dtype=np.float32)
    T, N, D = int(fr.shape[0]), int(fr.shape[1]), int(fr.shape[2])
    out_idx = np.empty(max(1, T), dtype=np.int32)
    out_n = ctypes.c_uint32(0)
    rc = int(
        fn(
            fr.ctypes.data,
            T, N, D,
            float(sim_thresh),
            int(max_gap),
            out_idx.ctypes.data,
            ctypes.byref(out_n),
        )
    )
    if rc != 0:
        return None
    return out_idx[: int(out_n.value)].copy()


# ---------------------------------------------------------------------------
# NEXUS v49.0 SOVEREIGN Standalone Native Tokenizer, Runtimes & Wave Runner
# ---------------------------------------------------------------------------
def _get_cloud_lib() -> Optional[ctypes.CDLL]:
    lib = _CLOUD_LIB
    if lib is not None:
        return lib
    return load_cloud_lib()


def _keep_f32_ptr(arr: Optional[np.ndarray], keepalive: list[Any]) -> int:
    if arr is None:
        return 0
    c = _ensure_f32_c(np.asarray(arr))
    keepalive.append(c)
    return int(c.ctypes.data)


def _outliers_ptr_from_spec(outliers: Any, keepalive: list[Any]):
    if outliers is None:
        return None
    if isinstance(outliers, NexusSparseOutliersC):
        keepalive.append(outliers)
        return ctypes.pointer(outliers)
    if isinstance(outliers, ctypes._Pointer):
        keepalive.append(outliers)
        return outliers
    if hasattr(outliers, "_obj") and isinstance(outliers._obj, NexusSparseOutliersC):
        obj = outliers._obj
        keepalive.append(obj)
        return ctypes.pointer(obj)
    if isinstance(outliers, Mapping):
        rp = np.ascontiguousarray(outliers["row_ptr"], dtype=np.uint32)
        ci = np.ascontiguousarray(outliers["col_idx"], dtype=np.uint32)
        if ci.size == 0:
            return None
        keepalive.extend((rp, ci))
        if "val_f32" in outliers and outliers["val_f32"] is not None:
            vv = np.ascontiguousarray(outliers["val_f32"], dtype=np.float32)
            keepalive.append(vv)
            oc = NexusSparseOutliersC(
                rows=int(outliers.get("rows", max(0, int(rp.size) - 1))),
                cols=int(outliers.get("cols", 0)),
                nnz=int(ci.size),
                val_type=NEXUS_NXQ_OUTLIER_VAL_F32,
                row_ptr=rp.ctypes.data,
                col_idx=ci.ctypes.data,
                val_f32=vv.ctypes.data,
                val_f16=None,
            )
        elif "val_f16" in outliers and outliers["val_f16"] is not None:
            vv = np.ascontiguousarray(outliers["val_f16"], dtype=np.float16)
            keepalive.append(vv)
            oc = NexusSparseOutliersC(
                rows=int(outliers.get("rows", max(0, int(rp.size) - 1))),
                cols=int(outliers.get("cols", 0)),
                nnz=int(ci.size),
                val_type=NEXUS_NXQ_OUTLIER_VAL_F16,
                row_ptr=rp.ctypes.data,
                col_idx=ci.ctypes.data,
                val_f32=None,
                val_f16=vv.ctypes.data,
            )
        else:
            raw_v = outliers.get("vals")
            if raw_v is None:
                return None
            vd = str(outliers.get("val_dtype", "f16")).strip().lower()
            is_f16 = vd != "f32"
            vv = np.ascontiguousarray(raw_v, dtype=np.float16 if is_f16 else np.float32)
            keepalive.append(vv)
            oc = NexusSparseOutliersC(
                rows=int(outliers.get("rows", max(0, int(rp.size) - 1))),
                cols=int(outliers.get("cols", 0)),
                nnz=int(ci.size),
                val_type=NEXUS_NXQ_OUTLIER_VAL_F16 if is_f16 else NEXUS_NXQ_OUTLIER_VAL_F32,
                row_ptr=rp.ctypes.data,
                col_idx=ci.ctypes.data,
                val_f32=None if is_f16 else vv.ctypes.data,
                val_f16=vv.ctypes.data if is_f16 else None,
            )
        keepalive.append(oc)
        return ctypes.pointer(oc)
    return None


def _build_weight_view_c(spec: Any, keepalive: list[Any]) -> _NexusWeightViewC:
    if spec is None:
        return _NexusWeightViewC()
    if isinstance(spec, np.ndarray):
        arr = _ensure_f32_c(spec)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D float32 weight array, got shape {arr.shape}")
        keepalive.append(arr)
        return _NexusWeightViewC(
            qtype=0,
            rows=int(arr.shape[0]),
            cols=int(arr.shape[1]),
            data=arr.ctypes.data,
            nbytes=int(arr.nbytes),
            outliers_or_null=None,
        )
    if isinstance(spec, Mapping):
        raw = spec["data"]
        u8 = _as_readonly_u8(raw)
        keepalive.append(raw)
        keepalive.append(u8)
        out_ptr = _outliers_ptr_from_spec(spec.get("outliers"), keepalive)
        return _NexusWeightViewC(
            qtype=int(spec["qtype"]),
            rows=int(spec["rows"]),
            cols=int(spec["cols"]),
            data=u8.ctypes.data if int(u8.size) > 0 else 0,
            nbytes=int(u8.size),
            outliers_or_null=out_ptr,
        )
    raise TypeError(f"Unsupported weight spec type: {type(spec).__name__}")


def _pack_bytes_array_c(items: Sequence[str | bytes], keepalive: list[Any]) -> tuple[ctypes.Array, ctypes.Array]:
    n = len(items)
    ptrs = (ctypes.c_void_p * n)()
    lens = (ctypes.c_uint32 * n)()
    bufs: list[Any] = []
    for i, item in enumerate(items):
        b = item.encode("utf-8") if isinstance(item, str) else bytes(item)
        ln = len(b)
        lens[i] = ln
        if ln > 0:
            sb = ctypes.create_string_buffer(b, ln)
            bufs.append(sb)
            ptrs[i] = ctypes.cast(sb, ctypes.c_void_p).value
        else:
            ptrs[i] = 0
    keepalive.extend((bufs, ptrs, lens))
    return ptrs, lens


class NativeTokenizer:
    """Zero-dependency C++20 tokenizer wrapper (BPE, Byte-BPE, Unigram)."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self._fn_destroy = getattr(lib, "nexus_tokenizer_destroy", None)
        self._fn_vocab_size = getattr(lib, "nexus_tokenizer_vocab_size", None)
        self._fn_special_ids = getattr(lib, "nexus_tokenizer_special_ids", None)
        self._fn_encode = getattr(lib, "nexus_tokenizer_encode", None)
        self._fn_decode = getattr(lib, "nexus_tokenizer_decode", None)

    @classmethod
    def create(
        cls,
        mode: int,
        vocab: Sequence[str | bytes],
        merges: Sequence[str | bytes] | None = None,
        scores: Sequence[float] | None = None,
        bos_id: int = -1,
        eos_id: int = -1,
        unk_id: int = -1,
        pad_id: int = -1,
    ) -> "NativeTokenizer":
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_tokenizer_create", None) if lib is not None else None
        if lib is None or fn is None:
            raise RuntimeError("nexus_tokenizer_create is unavailable")
        if not vocab:
            raise ValueError("vocab must be non-empty")
        keep: list[Any] = []
        v_ptrs, v_lens = _pack_bytes_array_c(vocab, keep)
        m_list = list(merges) if merges else []
        if m_list:
            m_ptrs, m_lens = _pack_bytes_array_c(m_list, keep)
            m_ptr_arg = ctypes.cast(m_ptrs, ctypes.c_void_p)
            m_len_arg = ctypes.cast(m_lens, ctypes.c_void_p)
        else:
            m_ptr_arg = None
            m_len_arg = None
        scores_ptr = 0
        if scores is not None:
            sc_arr = np.ascontiguousarray(scores, dtype=np.float32)
            if int(sc_arr.size) != len(vocab):
                raise ValueError(f"scores length {sc_arr.size} != vocab_size {len(vocab)}")
            keep.append(sc_arr)
            scores_ptr = int(sc_arr.ctypes.data)
        h = fn(
            int(mode),
            ctypes.cast(v_ptrs, ctypes.c_void_p),
            ctypes.cast(v_lens, ctypes.c_void_p),
            len(vocab),
            m_ptr_arg,
            m_len_arg,
            len(m_list),
            scores_ptr,
            int(bos_id),
            int(eos_id),
            int(unk_id),
            int(pad_id),
        )
        if not h:
            raise RuntimeError("nexus_tokenizer_create failed")
        return cls(int(h), lib)

    @classmethod
    def from_gguf(cls, path: str | os.PathLike[str]) -> "NativeTokenizer":
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_tokenizer_load_gguf", None) if lib is not None else None
        if lib is None or fn is None:
            raise RuntimeError("nexus_tokenizer_load_gguf is unavailable")
        p_b = os.fspath(path).encode("utf-8")
        h = fn(p_b)
        if not h:
            raise RuntimeError(f"nexus_tokenizer_load_gguf failed for {path!r}")
        return cls(int(h), lib)

    @classmethod
    def load_hf_json(cls, path: str | os.PathLike[str]) -> "NativeTokenizer":
        """Load a tokenizer directly from a HuggingFace `tokenizer.json` file or directory."""
        lib = _get_core_lib()
        fn = _cfunc(lib, "nexus_tokenizer_load_hf_json", ctypes.c_void_p, ctypes.c_char_p)
        if lib is None or fn is None:
            raise RuntimeError("nexus_tokenizer_load_hf_json is unavailable")
        p_b = os.fspath(path).encode("utf-8")
        h = fn(p_b)
        if not h:
            raise RuntimeError(f"nexus_tokenizer_load_hf_json failed for {path!r}")
        return cls(int(h), lib)

    @property
    def vocab_size(self) -> int:
        if not self._handle or self._fn_vocab_size is None:
            return 0
        return int(self._fn_vocab_size(ctypes.c_void_p(self._handle)))

    def special_ids(self) -> dict[str, int]:
        if not self._handle or self._fn_special_ids is None:
            raise RuntimeError("NativeTokenizer is closed")
        bos = ctypes.c_int32(-1)
        eos = ctypes.c_int32(-1)
        unk = ctypes.c_int32(-1)
        pad = ctypes.c_int32(-1)
        rc = int(
            self._fn_special_ids(
                ctypes.c_void_p(self._handle),
                ctypes.byref(bos),
                ctypes.byref(eos),
                ctypes.byref(unk),
                ctypes.byref(pad),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_tokenizer_special_ids failed rc={rc}")
        return {
            "bos_id": int(bos.value),
            "eos_id": int(eos.value),
            "unk_id": int(unk.value),
            "pad_id": int(pad.value),
        }

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not self._handle or self._fn_encode is None:
            raise RuntimeError("NativeTokenizer is closed")
        tb = text.encode("utf-8")
        t_ptr = ctypes.c_char_p(tb) if tb else None
        cap = max(16, len(tb) + 4)
        out_len = ctypes.c_uint32(0)
        for _ in range(3):
            out = np.empty(cap, dtype=np.int32)
            rc = int(
                self._fn_encode(
                    ctypes.c_void_p(self._handle),
                    t_ptr,
                    len(tb),
                    1 if add_bos else 0,
                    1 if add_eos else 0,
                    out.ctypes.data,
                    cap,
                    ctypes.byref(out_len),
                )
            )
            if rc == 0:
                return [int(x) for x in out[: int(out_len.value)].tolist()]
            if rc == -2 and int(out_len.value) > cap:
                cap = int(out_len.value)
                continue
            raise RuntimeError(f"nexus_tokenizer_encode failed rc={rc}")
        raise RuntimeError("nexus_tokenizer_encode exceeded buffer retry limit")

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        if not self._handle or self._fn_decode is None:
            raise RuntimeError("NativeTokenizer is closed")
        arr = np.ascontiguousarray(ids, dtype=np.int32).ravel()
        if arr.size == 0:
            return ""
        cap = max(32, int(arr.size) * 8 + 16)
        out_len = ctypes.c_uint32(0)
        for _ in range(3):
            buf = ctypes.create_string_buffer(cap)
            rc = int(
                self._fn_decode(
                    ctypes.c_void_p(self._handle),
                    arr.ctypes.data,
                    int(arr.size),
                    1 if skip_special else 0,
                    ctypes.cast(buf, ctypes.c_void_p),
                    cap,
                    ctypes.byref(out_len),
                )
            )
            if rc == 0:
                return buf.raw[: int(out_len.value)].decode("utf-8", errors="replace")
            if rc == -2 and int(out_len.value) > cap:
                cap = int(out_len.value)
                continue
            raise RuntimeError(f"nexus_tokenizer_decode failed rc={rc}")
        raise RuntimeError("nexus_tokenizer_decode exceeded buffer retry limit")

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> "NativeTokenizer":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NativeDenseRuntime:
    """Standalone C++20 dense Transformer inference runtime (`NexusRuntime`)."""

    def __init__(self, handle: int, lib: ctypes.CDLL, vocab_size: int) -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self._vocab_size: int = int(vocab_size)
        self._fn_destroy = getattr(lib, "nexus_runtime_destroy", None)
        self._fn_reset = getattr(lib, "nexus_runtime_reset_cache", None)
        self._fn_info = getattr(lib, "nexus_runtime_get_info", None)
        self._fn_forward = getattr(lib, "nexus_runtime_forward_f32", None)
        self._fn_generate = getattr(lib, "nexus_runtime_generate_tokens", None)

    @classmethod
    def create(
        cls,
        cfg: Mapping[str, Any],
        embed: np.ndarray,
        final_norm: np.ndarray,
        lm_head: Any,
        layers: Sequence[Mapping[str, Any]],
    ) -> "NativeDenseRuntime":
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_runtime_create_dense", None) if lib is not None else None
        if lib is None or fn is None:
            raise RuntimeError("nexus_runtime_create_dense is unavailable")
        if not layers:
            raise ValueError("layers must be non-empty")
        keep: list[Any] = []
        n_layers = int(cfg.get("num_layers", len(layers)))
        c_cfg = _NexusRuntimeDenseConfigC(
            vocab_size=int(cfg["vocab_size"]),
            hidden_dim=int(cfg["hidden_dim"]),
            inter_dim=int(cfg["inter_dim"]),
            num_layers=n_layers,
            num_heads=int(cfg["num_heads"]),
            num_kv_heads=int(cfg["num_kv_heads"]),
            head_dim=int(cfg["head_dim"]),
            max_seq_len=int(cfg.get("max_seq_len", 512)),
            rms_eps=float(cfg.get("rms_eps", 1e-5)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            kv_mode=int(cfg.get("kv_mode", NEXUS_RT_KV_FP32)),
        )
        emb_c = _ensure_f32_c(embed)
        fn_c = _ensure_f32_c(final_norm)
        keep.extend((emb_c, fn_c))
        lm_view = _build_weight_view_c(lm_head, keep)
        layer_arr = (_NexusRuntimeDenseLayerDescC * len(layers))()
        for i, ld in enumerate(layers):
            desc = layer_arr[i]
            desc.attn_norm = _keep_f32_ptr(ld.get("attn_norm"), keep)
            desc.ffn_norm = _keep_f32_ptr(ld.get("ffn_norm"), keep)
            if ld.get("w_qkv") is not None:
                desc.w_qkv = _build_weight_view_c(ld["w_qkv"], keep)
            else:
                desc.w_q = _build_weight_view_c(ld["w_q"], keep)
                desc.w_k = _build_weight_view_c(ld["w_k"], keep)
                desc.w_v = _build_weight_view_c(ld["w_v"], keep)
            desc.w_o = _build_weight_view_c(ld["w_o"], keep)
            desc.w_gate = _build_weight_view_c(ld["w_gate"], keep)
            desc.w_up = _build_weight_view_c(ld["w_up"], keep)
            desc.w_down = _build_weight_view_c(ld["w_down"], keep)
        h = fn(
            ctypes.byref(c_cfg),
            emb_c.ctypes.data,
            fn_c.ctypes.data,
            ctypes.byref(lm_view),
            layer_arr,
            len(layers),
        )
        if not h:
            raise RuntimeError("nexus_runtime_create_dense failed")
        return cls(int(h), lib, int(c_cfg.vocab_size))

    @classmethod
    def from_gguf(
        cls,
        path: str | os.PathLike[str],
        max_seq_len: int = 512,
        kv_mode: int = 0,
    ) -> "NativeDenseRuntime":
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_runtime_load_gguf", None) if lib is not None else None
        if lib is None or fn is None:
            raise RuntimeError("nexus_runtime_load_gguf is unavailable")
        h = fn(os.fspath(path).encode("utf-8"), int(max_seq_len), int(kv_mode))
        if not h:
            raise RuntimeError(f"nexus_runtime_load_gguf failed for {path!r}")
        c_cfg = _NexusRuntimeDenseConfigC()
        pos = ctypes.c_uint32(0)
        fn_info = getattr(lib, "nexus_runtime_get_info", None)
        if fn_info is not None and int(fn_info(ctypes.c_void_p(int(h)), ctypes.byref(c_cfg), ctypes.byref(pos))) == 0:
            vsz = int(c_cfg.vocab_size)
        else:
            vsz = 0
        return cls(int(h), lib, vsz)

    def get_info(self) -> dict[str, Any]:
        if not self._handle or self._fn_info is None:
            raise RuntimeError("NativeDenseRuntime is closed")
        c_cfg = _NexusRuntimeDenseConfigC()
        pos = ctypes.c_uint32(0)
        rc = int(self._fn_info(ctypes.c_void_p(self._handle), ctypes.byref(c_cfg), ctypes.byref(pos)))
        if rc != 0:
            raise RuntimeError(f"nexus_runtime_get_info failed rc={rc}")
        return {
            "vocab_size": int(c_cfg.vocab_size),
            "hidden_dim": int(c_cfg.hidden_dim),
            "inter_dim": int(c_cfg.inter_dim),
            "num_layers": int(c_cfg.num_layers),
            "num_heads": int(c_cfg.num_heads),
            "num_kv_heads": int(c_cfg.num_kv_heads),
            "head_dim": int(c_cfg.head_dim),
            "max_seq_len": int(c_cfg.max_seq_len),
            "rms_eps": float(c_cfg.rms_eps),
            "rope_theta": float(c_cfg.rope_theta),
            "kv_mode": int(c_cfg.kv_mode),
            "pos": int(pos.value),
        }

    def attach_disk_kv(
        self,
        slab_dir: str | os.PathLike[str],
        *,
        page_size: int = 64,
        kv_codec_mode: int = 0,
        ram_cache_bytes: int = 0,
    ) -> int:
        if not self._handle:
            raise RuntimeError("NativeDenseRuntime is closed")
        return runtime_attach_disk_kv(
            self._handle,
            slab_dir,
            page_size=page_size,
            kv_codec_mode=kv_codec_mode,
            ram_cache_bytes=ram_cache_bytes,
        )

    def reset_cache(self) -> None:
        if self._handle and self._fn_reset is not None:
            self._fn_reset(ctypes.c_void_p(self._handle))

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        pos_offset: int = 0,
        update_kv: bool = True,
        only_last_logits: bool = True,
    ) -> np.ndarray:
        if not self._handle or self._fn_forward is None:
            raise RuntimeError("NativeDenseRuntime is closed")
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        if ids.size == 0:
            raise ValueError("token_ids must be non-empty")
        vsz = self._vocab_size or int(self.get_info()["vocab_size"])
        out_rows = 1 if only_last_logits else int(ids.size)
        out = np.empty((out_rows, vsz), dtype=np.float32)
        rc = int(
            self._fn_forward(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                int(ids.size),
                int(pos_offset),
                1 if update_kv else 0,
                1 if only_last_logits else 0,
                out.ctypes.data,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_runtime_forward_f32 failed rc={rc}")
        return out

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int = -1,
        seed: int = 0,
        enable_guard: bool = True,
        enable_spec_ngram: bool = False,
        max_draft_len: int = 4,
    ) -> tuple[list[int], dict[str, Any]]:
        if not self._handle or self._fn_generate is None:
            raise RuntimeError("NativeDenseRuntime is closed")
        ids = np.ascontiguousarray(prompt_ids, dtype=np.int32).ravel()
        if ids.size == 0:
            raise ValueError("prompt_ids must be non-empty")
        n_new = max(0, int(max_new_tokens))
        if n_new == 0:
            return [], {
                "prompt_tokens": int(ids.size),
                "generated_tokens": 0,
                "verify_calls": 0,
                "accepted_draft_tokens": 0,
                "guard_stopped": 0,
                "prefill_ms": 0.0,
                "decode_ms": 0.0,
            }
        params = _NexusGenerateParamsC(
            max_new_tokens=n_new,
            temperature=float(temperature),
            top_k=max(0, int(top_k)),
            top_p=float(top_p),
            min_p=float(min_p),
            repetition_penalty=float(repetition_penalty),
            eos_token_id=int(eos_token_id),
            seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
            enable_guard=1 if enable_guard else 0,
            enable_spec_ngram=1 if enable_spec_ngram else 0,
            max_draft_len=max(0, int(max_draft_len)),
        )
        out = np.empty(n_new, dtype=np.int32)
        stats_c = _NexusGenerateStatsC()
        rc = int(
            self._fn_generate(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                int(ids.size),
                ctypes.byref(params),
                out.ctypes.data,
                n_new,
                ctypes.byref(stats_c),
            )
        )
        if rc < 0:
            raise RuntimeError(f"nexus_runtime_generate_tokens failed rc={rc}")
        stats = {
            "prompt_tokens": int(stats_c.prompt_tokens),
            "generated_tokens": int(stats_c.generated_tokens),
            "verify_calls": int(stats_c.verify_calls),
            "accepted_draft_tokens": int(stats_c.accepted_draft_tokens),
            "guard_stopped": int(stats_c.guard_stopped),
            "prefill_ms": float(stats_c.prefill_ms),
            "decode_ms": float(stats_c.decode_ms),
        }
        return [int(x) for x in out[:rc].tolist()], stats

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> "NativeDenseRuntime":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NativeHybridRuntime:
    """Standalone C++20 hybrid runtime (HC + DeltaNet + SparseIdx + MoE + PLE)."""

    def __init__(
        self,
        handle: int,
        lib: ctypes.CDLL,
        hidden_dim: int,
        vocab_size: int,
        has_lm_head: bool,
    ) -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self._hidden_dim: int = int(hidden_dim)
        self._vocab_size: int = int(vocab_size)
        self._has_lm_head: bool = bool(has_lm_head)
        self._fn_destroy = getattr(lib, "nexus_hybrid_runtime_destroy", None)
        self._fn_reset = getattr(lib, "nexus_hybrid_runtime_reset", None)
        self._fn_forward = getattr(lib, "nexus_hybrid_runtime_forward_f32", None)

    @classmethod
    def create(
        cls,
        cfg: Mapping[str, Any],
        embed: np.ndarray,
        final_norm: np.ndarray,
        lm_head: Any | None,
        layers: Sequence[Mapping[str, Any]],
    ) -> "NativeHybridRuntime":
        lib = _get_core_lib()
        fn = getattr(lib, "nexus_hybrid_runtime_create", None) if lib is not None else None
        if lib is None or fn is None:
            raise RuntimeError("nexus_hybrid_runtime_create is unavailable")
        if not layers:
            raise ValueError("layers must be non-empty")
        keep: list[Any] = []
        c_cfg = _NexusHybridConfigC(
            vocab_size=int(cfg["vocab_size"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg.get("num_layers", len(layers))),
            num_heads=int(cfg["num_heads"]),
            num_kv_heads=int(cfg["num_kv_heads"]),
            head_dim=int(cfg["head_dim"]),
            hc_streams=max(1, int(cfg.get("hc_streams", 1))),
            max_seq_len=int(cfg.get("max_seq_len", 512)),
            rms_eps=float(cfg.get("rms_eps", 1e-5)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
        )
        emb_c = _ensure_f32_c(embed)
        fn_c = _ensure_f32_c(final_norm)
        keep.extend((emb_c, fn_c))
        lm_ptr = None
        if lm_head is not None:
            lm_view = _build_weight_view_c(lm_head, keep)
            keep.append(lm_view)
            lm_ptr = ctypes.byref(lm_view)
        layer_arr = (_NexusHybridLayerDescC * len(layers))()
        for i, ld in enumerate(layers):
            desc = layer_arr[i]
            desc.layer_kind = int(ld.get("layer_kind", 0))
            desc.attn_norm = _keep_f32_ptr(ld.get("attn_norm"), keep)
            desc.ffn_norm = _keep_f32_ptr(ld.get("ffn_norm"), keep)
            desc.hc_attn_alpha = _keep_f32_ptr(ld.get("hc_attn_alpha"), keep)
            desc.hc_attn_beta = _keep_f32_ptr(ld.get("hc_attn_beta"), keep)
            desc.hc_attn_hres = _keep_f32_ptr(ld.get("hc_attn_hres"), keep)
            desc.hc_ffn_alpha = _keep_f32_ptr(ld.get("hc_ffn_alpha"), keep)
            desc.hc_ffn_beta = _keep_f32_ptr(ld.get("hc_ffn_beta"), keep)
            desc.hc_ffn_hres = _keep_f32_ptr(ld.get("hc_ffn_hres"), keep)
            if desc.layer_kind == 1:
                desc.dn_heads = int(ld["dn_heads"])
                desc.dn_dk = int(ld["dn_dk"])
                desc.dn_dv = int(ld["dn_dv"])
                conv_w_arr = ld.get("dn_conv_w_ptr")
                if conv_w_arr is None:
                    conv_w_arr = ld.get("dn_conv_w_arr")
                cw_val = int(ld.get("dn_conv_w", 0))
                if cw_val == 0 and conv_w_arr is not None:
                    cw_val = int(np.asarray(conv_w_arr).shape[-1])
                desc.dn_conv_w = cw_val
                desc.dn_w_fused = _keep_f32_ptr(ld["dn_w_fused"], keep)
                desc.dn_conv_w_ptr = _keep_f32_ptr(conv_w_arr, keep)
                desc.dn_a_log = _keep_f32_ptr(ld.get("dn_a_log"), keep)
                desc.dn_dt_bias = _keep_f32_ptr(ld.get("dn_dt_bias"), keep)
                desc.dn_norm_w = _keep_f32_ptr(ld.get("dn_norm_w"), keep)
                desc.dn_w_out = _keep_f32_ptr(ld["dn_w_out"], keep)
            else:
                desc.w_q = _build_weight_view_c(ld["w_q"], keep)
                desc.w_k = _build_weight_view_c(ld["w_k"], keep)
                desc.w_v = _build_weight_view_c(ld["w_v"], keep)
                desc.w_o = _build_weight_view_c(ld["w_o"], keep)
                desc.n_idx_heads = int(ld.get("n_idx_heads", 0))
                desc.idx_dim = int(ld.get("idx_dim", 0))
                desc.budget_k = int(ld.get("budget_k", 0))
                desc.sink_tokens = int(ld.get("sink_tokens", 0))
                desc.local_window = int(ld.get("local_window", 0))
                desc.w_q_idx = _keep_f32_ptr(ld.get("w_q_idx"), keep)
                desc.w_k_idx = _keep_f32_ptr(ld.get("w_k_idx"), keep)
                desc.w_idx = _keep_f32_ptr(ld.get("w_idx"), keep)
            n_exp = int(ld.get("moe_num_experts", 0))
            if n_exp > 0:
                moe_wg = _ensure_f32_c(np.asarray(ld["moe_w_gate"]))
                moe_wu = _ensure_f32_c(np.asarray(ld["moe_w_up"]))
                moe_wd = _ensure_f32_c(np.asarray(ld["moe_w_down"]))
                moe_wr = _ensure_f32_c(np.asarray(ld["moe_w_router"]))
                keep.extend((moe_wr, moe_wg, moe_wu, moe_wd))
                desc.moe_num_experts = n_exp
                desc.moe_top_k = int(ld.get("moe_top_k", 1))
                desc.moe_inter_dim = int(ld.get("moe_inter_dim", moe_wg.shape[1] if moe_wg.ndim >= 2 else 0))
                desc.moe_norm_topk = 1 if ld.get("moe_norm_topk", True) else 0
                desc.moe_w_router = int(moe_wr.ctypes.data)
                desc.moe_w_gate = int(moe_wg.ctypes.data)
                desc.moe_w_up = int(moe_wu.ctypes.data)
                desc.moe_w_down = int(moe_wd.ctypes.data)
                sh_g = ld.get("moe_sh_gate")
                sh_u = ld.get("moe_sh_up")
                sh_d = ld.get("moe_sh_down")
                if sh_g is not None and sh_u is not None and sh_d is not None:
                    sg_c = _ensure_f32_c(np.asarray(sh_g))
                    su_c = _ensure_f32_c(np.asarray(sh_u))
                    sd_c = _ensure_f32_c(np.asarray(sh_d))
                    keep.extend((sg_c, su_c, sd_c))
                    desc.moe_shared_inter = int(ld.get("moe_shared_inter", sg_c.shape[0]))
                    desc.moe_sh_gate = int(sg_c.ctypes.data)
                    desc.moe_sh_up = int(su_c.ctypes.data)
                    desc.moe_sh_down = int(sd_c.ctypes.data)
            else:
                desc.w_gate = _build_weight_view_c(ld["w_gate"], keep)
                desc.w_up = _build_weight_view_c(ld["w_up"], keep)
                desc.w_down = _build_weight_view_c(ld["w_down"], keep)
            p_dim = int(ld.get("ple_dim", 0))
            if p_dim > 0 and ld.get("ple_gate") is not None and ld.get("ple_proj") is not None:
                desc.ple_dim = p_dim
                desc.ple_gate = _keep_f32_ptr(ld["ple_gate"], keep)
                desc.ple_proj = _keep_f32_ptr(ld["ple_proj"], keep)
                desc.ple_norm = _keep_f32_ptr(ld.get("ple_norm"), keep)
        h = fn(
            ctypes.byref(c_cfg),
            emb_c.ctypes.data,
            fn_c.ctypes.data,
            lm_ptr,
            layer_arr,
            len(layers),
        )
        if not h:
            raise RuntimeError("nexus_hybrid_runtime_create failed")
        return cls(
            int(h),
            lib,
            int(c_cfg.hidden_dim),
            int(c_cfg.vocab_size),
            lm_ptr is not None,
        )

    def reset(self) -> None:
        if self._handle and self._fn_reset is not None:
            self._fn_reset(ctypes.c_void_p(self._handle))

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        pos_offset: int = 0,
        update_state: bool = True,
        ple_rows: np.ndarray | None = None,
        ple_dim: int = 0,
        ple_num_layers: int = 0,
        return_logits: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not self._handle or self._fn_forward is None:
            raise RuntimeError("NativeHybridRuntime is closed")
        if return_logits and not self._has_lm_head:
            raise ValueError("return_logits=True requires lm_head at runtime creation")
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        T = int(ids.size)
        if T == 0:
            raise ValueError("token_ids must be non-empty")
        ple_arr: Optional[np.ndarray] = None
        ple_stride = 0
        eff_ple_dim = int(ple_dim)
        if ple_rows is not None:
            ple_arr = _ensure_f32_c(ple_rows)
            if ple_arr.ndim == 1:
                ple_arr = ple_arr.reshape(T, -1)
            ple_stride = int(ple_arr.shape[1])
            if eff_ple_dim <= 0:
                eff_ple_dim = ple_stride
        hidden = np.empty((T, self._hidden_dim), dtype=np.float32)
        logits = np.empty((T, self._vocab_size), dtype=np.float32) if return_logits else None
        rc = int(
            self._fn_forward(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                T,
                int(pos_offset),
                1 if update_state else 0,
                ple_arr.ctypes.data if ple_arr is not None else 0,
                ple_stride,
                eff_ple_dim,
                int(ple_num_layers),
                hidden.ctypes.data,
                logits.ctypes.data if logits is not None else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_hybrid_runtime_forward_f32 failed rc={rc}")
        return hidden, logits

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> "NativeHybridRuntime":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def runtime_elastic_wave_f32(
    streamer: Any,
    layers_meta: Sequence[Mapping[str, Any]],
    x_in_f32: np.ndarray,
    final_norm_f32: np.ndarray,
    *,
    hidden_dim: int,
    inter_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float = 1e-5,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    """Run an elastic NXLS wave directly in C++20 over a live `NativeLayerStreamer`."""
    lib = _get_core_lib()
    fn = getattr(lib, "nexus_runtime_elastic_wave_f32", None) if lib is not None else None
    if lib is None or fn is None:
        raise RuntimeError("nexus_runtime_elastic_wave_f32 is unavailable")
    raw_h = 0
    if isinstance(streamer, ctypes.c_void_p):
        raw_h = int(streamer.value or 0)
    elif isinstance(streamer, int):
        raw_h = streamer
    elif hasattr(streamer, "_native_handle") and streamer._native_handle:
        raw_h = int(streamer._native_handle)
    elif hasattr(streamer, "_h") and streamer._h:
        raw_h = int(streamer._h)
    elif hasattr(streamer, "handle") and streamer.handle:
        raw_h = int(streamer.handle)
    if not raw_h:
        raise ValueError("streamer does not expose a live native handle")
    if not layers_meta:
        raise ValueError("layers_meta must be non-empty")
    x_in = _ensure_f32_c(x_in_f32)
    if x_in.ndim != 2 or int(x_in.shape[1]) != int(hidden_dim):
        raise ValueError(f"Expected x_in_f32 shape [M, {hidden_dim}], got {x_in.shape}")
    fn_arr = _ensure_f32_c(final_norm_f32)
    M = int(x_in.shape[0])
    keep: list[Any] = [x_in, fn_arr]
    meta_arr = (_NexusElasticLayerMetaC * len(layers_meta))()
    for i, lm in enumerate(layers_meta):
        d = meta_arr[i]
        d.record_id = int(lm["record_id"])
        d.qtype = int(lm["qtype"])
        d.qkv_off = int(lm["qkv_off"])
        d.qkv_bytes = int(lm["qkv_bytes"])
        d.qkv_rows = int(lm["qkv_rows"])
        d.qkv_cols = int(lm["qkv_cols"])
        d.o_off = int(lm["o_off"])
        d.o_bytes = int(lm["o_bytes"])
        d.o_rows = int(lm["o_rows"])
        d.o_cols = int(lm["o_cols"])
        d.gate_off = int(lm["gate_off"])
        d.gate_bytes = int(lm["gate_bytes"])
        d.gate_rows = int(lm["gate_rows"])
        d.gate_cols = int(lm["gate_cols"])
        d.up_off = int(lm["up_off"])
        d.up_bytes = int(lm["up_bytes"])
        d.up_rows = int(lm["up_rows"])
        d.up_cols = int(lm["up_cols"])
        d.down_off = int(lm["down_off"])
        d.down_bytes = int(lm["down_bytes"])
        d.down_rows = int(lm["down_rows"])
        d.down_cols = int(lm["down_cols"])
        d.attn_norm = _keep_f32_ptr(lm["attn_norm"], keep)
        d.ffn_norm = _keep_f32_ptr(lm["ffn_norm"], keep)
    out = np.empty((M, int(hidden_dim)), dtype=np.float32)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            meta_arr,
            len(layers_meta),
            M,
            int(hidden_dim),
            int(inter_dim),
            int(num_heads),
            int(num_kv_heads),
            int(head_dim),
            float(rms_eps),
            float(rope_theta),
            x_in.ctypes.data,
            fn_arr.ctypes.data,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_runtime_elastic_wave_f32 failed rc={rc}")
    return out


def cloud_gpu_transformer_generate_greedy(
    cloud_handle: int | ctypes.c_void_p | Any,
    layers_desc: Any,
    ws_desc: Any,
    d_embed_f32_buf: int,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    eos_id: int = -1,
) -> list[int]:
    """Run GPU-resident greedy decode via `nexus_gpu_transformer_generate_greedy`."""
    lib = _get_cloud_lib()
    fn = getattr(lib, "nexus_gpu_transformer_generate_greedy", None) if lib is not None else None
    if lib is None or fn is None:
        raise RuntimeError("nexus_gpu_transformer_generate_greedy is unavailable")
    if isinstance(cloud_handle, ctypes.c_void_p):
        raw_h = int(cloud_handle.value or 0)
    elif isinstance(cloud_handle, int):
        raw_h = cloud_handle
    elif hasattr(cloud_handle, "_handle"):
        h_attr = cloud_handle._handle
        raw_h = int(h_attr.value or 0) if isinstance(h_attr, ctypes.c_void_p) else int(h_attr or 0)
    else:
        raw_h = 0
    if not raw_h:
        raise ValueError("Invalid cloud_handle")
    n_new = max(0, int(max_new_tokens))
    if n_new == 0:
        return []
    ids = np.ascontiguousarray(prompt_ids, dtype=np.int32).ravel()
    if ids.size == 0:
        raise ValueError("prompt_ids must be non-empty")
    if isinstance(layers_desc, ctypes.Array):
        l_arr = layers_desc
        n_layers = len(l_arr)
    else:
        l_seq = list(layers_desc)
        n_layers = len(l_seq)
        l_arr = (NexusGpuTransformerLayerDescC * n_layers)(*l_seq)
    out = np.empty(n_new, dtype=np.int32)
    out_n = ctypes.c_uint32(0)
    ok = int(
        fn(
            ctypes.c_void_p(raw_h),
            ctypes.byref(l_arr),
            n_layers,
            ctypes.byref(ws_desc),
            int(d_embed_f32_buf),
            ids.ctypes.data,
            int(ids.size),
            n_new,
            int(eos_id),
            out.ctypes.data,
            ctypes.byref(out_n),
        )
    )
    if ok != 1:
        raise RuntimeError("nexus_gpu_transformer_generate_greedy failed")
    return [int(x) for x in out[: int(out_n.value)].tolist()]


# ---------------------------------------------------------------------------
# NEXUS v50.0 APEX C-ABI Struct Mirrors & CFUNCTYPE-Isolated Wrappers
# ---------------------------------------------------------------------------
def _cfunc(lib: ctypes.CDLL | None, name: str, restype: Any, *argtypes: Any) -> Any:
    """Bind a C symbol via isolated CFUNCTYPE without mutating shared lib attrs."""
    if lib is None:
        return None
    try:
        return ctypes.CFUNCTYPE(restype, *argtypes)((name, lib))
    except (AttributeError, ValueError, OSError):
        return None


def _extract_raw_ptr(handle_or_obj: Any) -> int:
    if handle_or_obj is None:
        return 0
    if isinstance(handle_or_obj, ctypes.c_void_p):
        return int(handle_or_obj.value or 0)
    if isinstance(handle_or_obj, int):
        return int(handle_or_obj)
    h_attr = getattr(handle_or_obj, "_handle", None)
    if isinstance(h_attr, ctypes.c_void_p):
        return int(h_attr.value or 0)
    if isinstance(h_attr, int):
        return int(h_attr)
    return 0


class NexusWeight3DViewC(ctypes.Structure):
    """Exact ABI mirror of C `NexusWeight3DView` (v50.0 APEX)."""

    _fields_ = [
        ("qtype", ctypes.c_int32),
        ("num_experts", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("expert_stride_bytes", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint64),
    ]


class NexusHcLowRankDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusHcLowRankDesc` (v50.0 APEX).

    Shape contract:
      - `w_down`: `[rank, hidden_dim]` (cols == hidden_dim, NOT C * hidden_dim)
      - `w_up_alpha`: `[streams, rank]`
      - `w_up_beta`: `[streams, rank]`
      - `w_up_hres`: `[streams * streams, rank]`
    """

    _fields_ = [
        ("streams", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("apply_sinkhorn", ctypes.c_int32),
        ("sinkhorn_iters", ctypes.c_uint32),
        ("alpha_scale", ctypes.c_float),
        ("beta_scale", ctypes.c_float),
        ("res_scale", ctypes.c_float),
        ("w_down", _NexusWeightViewC),
        ("w_up_alpha", _NexusWeightViewC),
        ("w_up_beta", _NexusWeightViewC),
        ("w_up_hres", _NexusWeightViewC),
        ("bias_alpha_or_null", ctypes.c_void_p),
        ("bias_beta_or_null", ctypes.c_void_p),
        ("bias_hres_or_null", ctypes.c_void_p),
        ("static_alpha_or_null", ctypes.c_void_p),
        ("static_beta_or_null", ctypes.c_void_p),
        ("static_hres_or_null", ctypes.c_void_p),
    ]


class NexusMoeQuantDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeQuantDesc` (v50.0 APEX)."""

    _fields_ = [
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("shared_inter_dim", ctypes.c_uint32),
        ("norm_topk_prob", ctypes.c_int32),
        ("use_sigmoid_router", ctypes.c_int32),
        ("fused_gate_up", ctypes.c_int32),
        ("routed_scaling_factor", ctypes.c_float),
        ("w_router", _NexusWeightViewC),
        ("w_gate_exps", NexusWeight3DViewC),
        ("w_up_exps", NexusWeight3DViewC),
        ("w_down_exps", NexusWeight3DViewC),
        ("w_sh_gate", _NexusWeightViewC),
        ("w_sh_up", _NexusWeightViewC),
        ("w_sh_down", _NexusWeightViewC),
        ("router_bias_or_null", ctypes.c_void_p),
    ]


class NexusPleNgramConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusPleNgramConfig` (v50.0 APEX)."""

    _fields_ = [
        ("max_ngram", ctypes.c_uint32),
        ("n_rows", ctypes.c_uint64),
        ("row_elems", ctypes.c_uint32),
        ("ple_dim", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("ggml_type", ctypes.c_uint32),
        ("hash_seed", ctypes.c_uint64),
        ("hash_prime", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
    ]


class NexusVlSpatialMergerDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusVlSpatialMergerDesc` (v50.0 APEX)."""

    _fields_ = [
        ("grid_t", ctypes.c_uint32),
        ("grid_h", ctypes.c_uint32),
        ("grid_w", ctypes.c_uint32),
        ("in_dim", ctypes.c_uint32),
        ("merge_h", ctypes.c_uint32),
        ("merge_w", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("out_dim", ctypes.c_uint32),
        ("norm_kind", ctypes.c_int32),
        ("act_kind", ctypes.c_int32),
        ("norm_eps", ctypes.c_float),
        ("norm_w_or_null", ctypes.c_void_p),
        ("norm_b_or_null", ctypes.c_void_p),
        ("w_fc1", _NexusWeightViewC),
        ("b_fc1_or_null", ctypes.c_void_p),
        ("w_fc1_up", _NexusWeightViewC),
        ("b_fc1_up_or_null", ctypes.c_void_p),
        ("w_fc2", _NexusWeightViewC),
        ("b_fc2_or_null", ctypes.c_void_p),
    ]


class NexusHybridLayerDescV50C(ctypes.Structure):
    """Exact ABI mirror of C `NexusHybridLayerDescV50` (v50.0 APEX)."""

    _fields_ = [
        ("base", _NexusHybridLayerDescC),
        ("use_lowrank_hc_attn", ctypes.c_int32),
        ("lr_hc_attn", NexusHcLowRankDescC),
        ("use_lowrank_hc_ffn", ctypes.c_int32),
        ("lr_hc_ffn", NexusHcLowRankDescC),
        ("use_quant_moe", ctypes.c_int32),
        ("quant_moe", NexusMoeQuantDescC),
    ]


def _build_weight3d_view_c(spec: Any, keepalive: list[Any]) -> NexusWeight3DViewC:
    if spec is None:
        return NexusWeight3DViewC()
    if isinstance(spec, np.ndarray):
        arr = _ensure_f32_c(spec)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D float32 expert weight array, got shape {arr.shape}")
        keepalive.append(arr)
        stride = int(arr.shape[1]) * int(arr.shape[2]) * 4
        return NexusWeight3DViewC(
            qtype=0,
            num_experts=int(arr.shape[0]),
            rows=int(arr.shape[1]),
            cols=int(arr.shape[2]),
            expert_stride_bytes=stride,
            data=arr.ctypes.data,
            nbytes=int(arr.nbytes),
        )
    if isinstance(spec, Mapping):
        raw = spec["data"]
        u8 = _as_readonly_u8(raw)
        keepalive.append(raw)
        keepalive.append(u8)
        n_exp = int(spec["num_experts"])
        rows = int(spec["rows"])
        cols = int(spec["cols"])
        stride = int(spec.get("expert_stride_bytes", (int(u8.size) // max(1, n_exp))))
        return NexusWeight3DViewC(
            qtype=int(spec["qtype"]),
            num_experts=n_exp,
            rows=rows,
            cols=cols,
            expert_stride_bytes=stride,
            data=u8.ctypes.data if int(u8.size) > 0 else 0,
            nbytes=int(u8.size),
        )
    raise TypeError(f"Unsupported 3D weight spec type: {type(spec).__name__}")


def _build_hc_lowrank_desc_c(spec: Mapping[str, Any] | NexusHcLowRankDescC, keepalive: list[Any]) -> NexusHcLowRankDescC:
    if isinstance(spec, NexusHcLowRankDescC):
        return spec
    return NexusHcLowRankDescC(
        streams=int(spec["streams"]),
        hidden_dim=int(spec["hidden_dim"]),
        rank=int(spec["rank"]),
        apply_sinkhorn=1 if spec.get("apply_sinkhorn", True) else 0,
        sinkhorn_iters=int(spec.get("sinkhorn_iters", 4)),
        alpha_scale=float(spec.get("alpha_scale", 1.0)),
        beta_scale=float(spec.get("beta_scale", 1.0)),
        res_scale=float(spec.get("res_scale", 1.0)),
        w_down=_build_weight_view_c(spec["w_down"], keepalive),
        w_up_alpha=_build_weight_view_c(spec.get("w_up_alpha"), keepalive),
        w_up_beta=_build_weight_view_c(spec.get("w_up_beta"), keepalive),
        w_up_hres=_build_weight_view_c(spec.get("w_up_hres"), keepalive),
        bias_alpha_or_null=_keep_f32_ptr(spec.get("bias_alpha"), keepalive),
        bias_beta_or_null=_keep_f32_ptr(spec.get("bias_beta"), keepalive),
        bias_hres_or_null=_keep_f32_ptr(spec.get("bias_hres"), keepalive),
        static_alpha_or_null=_keep_f32_ptr(spec.get("static_alpha"), keepalive),
        static_beta_or_null=_keep_f32_ptr(spec.get("static_beta"), keepalive),
        static_hres_or_null=_keep_f32_ptr(spec.get("static_hres"), keepalive),
    )


def _build_moe_quant_desc_c(spec: Mapping[str, Any] | NexusMoeQuantDescC, keepalive: list[Any]) -> NexusMoeQuantDescC:
    if isinstance(spec, NexusMoeQuantDescC):
        return spec
    return NexusMoeQuantDescC(
        num_experts=int(spec["num_experts"]),
        top_k=int(spec["top_k"]),
        inter_dim=int(spec["inter_dim"]),
        shared_inter_dim=int(spec.get("shared_inter_dim", 0)),
        norm_topk_prob=1 if spec.get("norm_topk_prob", True) else 0,
        use_sigmoid_router=1 if spec.get("use_sigmoid_router", False) else 0,
        fused_gate_up=1 if spec.get("fused_gate_up", False) else 0,
        routed_scaling_factor=float(spec.get("routed_scaling_factor", 1.0)),
        w_router=_build_weight_view_c(spec["w_router"], keepalive),
        w_gate_exps=_build_weight3d_view_c(spec["w_gate_exps"], keepalive),
        w_up_exps=_build_weight3d_view_c(spec.get("w_up_exps"), keepalive),
        w_down_exps=_build_weight3d_view_c(spec["w_down_exps"], keepalive),
        w_sh_gate=_build_weight_view_c(spec.get("w_sh_gate"), keepalive),
        w_sh_up=_build_weight_view_c(spec.get("w_sh_up"), keepalive),
        w_sh_down=_build_weight_view_c(spec.get("w_sh_down"), keepalive),
        router_bias_or_null=_keep_f32_ptr(spec.get("router_bias"), keepalive),
    )


def hc_lowrank_project_f32(
    streams_tcd: np.ndarray,
    desc: Mapping[str, Any] | NexusHcLowRankDescC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `[T, C, D]` streams via low-rank dynamic HC (`w_down` shaped `[R, D]`)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_hc_lowrank_project_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusHcLowRankDescC),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    if fn is None:
        raise RuntimeError("nexus_hc_lowrank_project_f32 is unavailable")
    s_arr = _ensure_f32_c(streams_tcd)
    if s_arr.ndim != 3:
        raise ValueError(f"Expected streams_tcd shape [T, C, D], got {s_arr.shape}")
    T, C, _D = int(s_arr.shape[0]), int(s_arr.shape[1]), int(s_arr.shape[2])
    keep: list[Any] = [s_arr]
    c_desc = _build_hc_lowrank_desc_c(desc, keep)
    out_a = np.empty((T, C), dtype=np.float32)
    out_b = np.empty((T, C), dtype=np.float32)
    out_h = np.empty((T, C, C), dtype=np.float32)
    rc = int(fn(s_arr.ctypes.data, ctypes.byref(c_desc), T, out_a.ctypes.data, out_b.ctypes.data, out_h.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_hc_lowrank_project_f32 failed rc={rc}")
    return out_a, out_b, out_h


def hc_lowrank_step_f32(
    streams_tcd: np.ndarray,
    desc: Mapping[str, Any] | NexusHcLowRankDescC,
    *,
    sub_out_td: Optional[np.ndarray] = None,
    norm_w: Optional[np.ndarray] = None,
    rms_eps: float = 1e-6,
    phase: int = 0,
    return_mean: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run low-rank dynamic HC pre-RMSNorm (`phase=0`) or post-mix (`phase=1`)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_hc_lowrank_step_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(NexusHcLowRankDescC),
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    if fn is None:
        raise RuntimeError("nexus_hc_lowrank_step_f32 is unavailable")
    s_arr = _ensure_f32_c(streams_tcd)
    if s_arr.ndim != 3:
        raise ValueError(f"Expected streams_tcd shape [T, C, D], got {s_arr.shape}")
    T, C, D = int(s_arr.shape[0]), int(s_arr.shape[1]), int(s_arr.shape[2])
    keep: list[Any] = [s_arr]
    c_desc = _build_hc_lowrank_desc_c(desc, keep)
    sub_ptr = _keep_f32_ptr(sub_out_td, keep)
    nw_ptr = _keep_f32_ptr(norm_w, keep)
    out_buf = np.empty((T, D) if phase == 0 else (T, C, D), dtype=np.float32)
    out_mean = np.empty((T, D), dtype=np.float32) if return_mean else None
    rc = int(
        fn(
            s_arr.ctypes.data,
            sub_ptr,
            ctypes.byref(c_desc),
            nw_ptr,
            float(rms_eps),
            T,
            int(phase),
            out_buf.ctypes.data,
            out_mean.ctypes.data if out_mean is not None else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_hc_lowrank_step_f32 failed rc={rc}")
    return (out_buf, out_mean) if out_mean is not None else out_buf


def moe_ffn_quant_f32(
    x_th: np.ndarray,
    desc: Mapping[str, Any] | NexusMoeQuantDescC,
) -> np.ndarray:
    """Run quantized 3D expert MoE FFN via `nexus_moe_ffn_quant_f32`."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_moe_ffn_quant_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(NexusMoeQuantDescC),
        ctypes.c_void_p,
    )
    if fn is None:
        raise RuntimeError("nexus_moe_ffn_quant_f32 is unavailable")
    x = _ensure_f32_c(x_th)
    if x.ndim != 2:
        raise ValueError(f"Expected x_th shape [T, H], got {x.shape}")
    T, H = int(x.shape[0]), int(x.shape[1])
    keep: list[Any] = [x]
    c_desc = _build_moe_quant_desc_c(desc, keep)
    out = np.empty((T, H), dtype=np.float32)
    rc = int(fn(x.ctypes.data, T, H, ctypes.byref(c_desc), out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_moe_ffn_quant_f32 failed rc={rc}")
    return out


def ple_reader_open_u64(
    shard_path: str | os.PathLike[str],
    *,
    data_offset: int,
    n_rows: int,
    row_elems: int,
    ggml_type: int,
    max_cache_bytes: int = 16 * 1024 * 1024,
) -> Optional[int]:
    """Open a 64-bit indexed `NexusPleReader` handle (`CFUNCTYPE`-isolated)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_ple_reader_open_u64",
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
    )
    if fn is None:
        return None
    h = fn(
        os.fspath(shard_path).encode("utf-8"),
        int(data_offset),
        int(n_rows),
        int(row_elems),
        int(ggml_type),
        int(max_cache_bytes),
    )
    return int(h) if h else None


def ple_reader_read_rows_u64_f32(handle: int | ctypes.c_void_p, row_ids: Sequence[int] | np.ndarray, row_elems: int) -> np.ndarray:
    """Read 64-bit row IDs from a `NexusPleReader` handle into `[count, row_elems]` float32."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_ple_reader_read_rows_u64_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    if fn is None:
        raise RuntimeError("nexus_ple_reader_read_rows_u64_f32 is unavailable")
    raw_h = _extract_raw_ptr(handle)
    if not raw_h:
        raise ValueError("Invalid PLE reader handle")
    ids = np.ascontiguousarray(row_ids, dtype=np.uint64).ravel()
    out = np.empty((int(ids.size), int(row_elems)), dtype=np.float32)
    if ids.size == 0:
        return out
    rc = int(fn(ctypes.c_void_p(raw_h), ids.ctypes.data, int(ids.size), out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_ple_reader_read_rows_u64_f32 failed rc={rc}")
    return out


def ple_ngram_hash_u64(
    tokens: Sequence[int] | np.ndarray,
    n_rows: int,
    *,
    seed: int = 0x9E3779B97F4A7C15,
    prime: int = 1000003,
) -> int:
    """Compute exact 64-bit SplitMix64 polynomial rolling n-gram hash."""
    arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
    if arr.size == 0 or int(n_rows) <= 0:
        return 0
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_ple_ngram_hash_u64",
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    )
    if fn is not None:
        return int(fn(arr.ctypes.data, int(arr.size), int(n_rows), int(seed) & 0xFFFFFFFFFFFFFFFF, int(prime) & 0xFFFFFFFFFFFFFFFF))
    mask = 0xFFFFFFFFFFFFFFFF
    h = (int(seed) & mask) or 0x9E3779B97F4A7C15
    p = (int(prime) & mask) or 1000003
    for tok_i in arr.tolist():
        tok = (int(tok_i) & 0xFFFFFFFF) + 1
        h = (h * p + tok) & mask
    h = (h + 0x9E3779B97F4A7C15) & mask
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask
    h = (h ^ (h >> 31)) & mask
    return int(h % int(n_rows))


def ple_ngram_lookup_f32(
    handle: int | ctypes.c_void_p,
    token_ids: Sequence[int] | np.ndarray,
    row_elems: int,
    *,
    max_ngram: int = 3,
    hash_seed: int = 0x9E3779B97F4A7C15,
    hash_prime: int = 1000003,
    combine_mode: int = 0,
) -> np.ndarray:
    """Lookup n-gram hashed PLE rows straight from disk shard via `NexusPleReader`."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_ple_ngram_lookup_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_void_p,
    )
    if fn is None:
        raise RuntimeError("nexus_ple_ngram_lookup_f32 is unavailable")
    raw_h = _extract_raw_ptr(handle)
    if not raw_h:
        raise ValueError("Invalid PLE reader handle")
    ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
    T = int(ids.size)
    out = np.empty((T, int(row_elems)), dtype=np.float32)
    if T == 0:
        return out
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            ids.ctypes.data,
            T,
            max(1, int(max_ngram)),
            int(hash_seed) & 0xFFFFFFFFFFFFFFFF,
            int(hash_prime) & 0xFFFFFFFFFFFFFFFF,
            int(combine_mode),
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_ple_ngram_lookup_f32 failed rc={rc}")
    return out


def vl_spatial_merge_f32(
    patches_nd: np.ndarray,
    *,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    merge_h: int,
    merge_w: int,
    w_fc1: Any,
    w_fc2: Any,
    b_fc1: Optional[np.ndarray] = None,
    b_fc2: Optional[np.ndarray] = None,
    w_fc1_up: Any = None,
    b_fc1_up: Optional[np.ndarray] = None,
    norm_kind: int = 1,
    act_kind: int = 0,
    norm_eps: float = 1e-6,
    norm_w: Optional[np.ndarray] = None,
    norm_b: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Run native VL spatial patch merger (`nexus_vl_spatial_merge_f32`), or None if unavailable."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_vl_spatial_merge_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusVlSpatialMergerDescC),
        ctypes.c_void_p,
    )
    if fn is None:
        return None
    x = _ensure_f32_c(patches_nd)
    if x.ndim != 2:
        raise ValueError(f"Expected patches_nd shape [N, D], got {x.shape}")
    in_dim = int(x.shape[1])
    keep: list[Any] = [x]
    c_fc1 = _build_weight_view_c(w_fc1, keep)
    c_fc2 = _build_weight_view_c(w_fc2, keep)
    c_fc1_up = _build_weight_view_c(w_fc1_up, keep) if w_fc1_up is not None else _NexusWeightViewC()
    hidden_dim = int(c_fc1.rows)
    out_dim = int(c_fc2.rows)
    out_m = int(grid_t) * (int(grid_h) // int(merge_h)) * (int(grid_w) // int(merge_w))
    desc = NexusVlSpatialMergerDescC(
        grid_t=int(grid_t),
        grid_h=int(grid_h),
        grid_w=int(grid_w),
        in_dim=in_dim,
        merge_h=int(merge_h),
        merge_w=int(merge_w),
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        norm_kind=int(norm_kind),
        act_kind=int(act_kind),
        norm_eps=float(norm_eps),
        norm_w_or_null=_keep_f32_ptr(norm_w, keep),
        norm_b_or_null=_keep_f32_ptr(norm_b, keep),
        w_fc1=c_fc1,
        b_fc1_or_null=_keep_f32_ptr(b_fc1, keep),
        w_fc1_up=c_fc1_up,
        b_fc1_up_or_null=_keep_f32_ptr(b_fc1_up, keep),
        w_fc2=c_fc2,
        b_fc2_or_null=_keep_f32_ptr(b_fc2, keep),
    )
    out = np.empty((out_m, out_dim), dtype=np.float32)
    rc = int(fn(x.ctypes.data, ctypes.byref(desc), out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_vl_spatial_merge_f32 failed rc={rc}")
    return out


def vl_vit_block_f32(
    x_nd: np.ndarray,
    num_heads: int,
    eps: float,
    ln1_w: np.ndarray,
    ln1_b: Optional[np.ndarray],
    w_qkv: Any,
    b_qkv: Optional[np.ndarray],
    w_out: Any,
    b_out: Optional[np.ndarray],
    ln2_w: np.ndarray,
    ln2_b: Optional[np.ndarray],
    w_up: Any,
    b_up: Optional[np.ndarray],
    w_down: Any,
    b_down: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Run native bidirectional ViT block (`nexus_vl_vit_block_f32`), or None if unavailable."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_vl_vit_block_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_NexusWeightViewC),
        ctypes.c_void_p,
        ctypes.POINTER(_NexusWeightViewC),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_NexusWeightViewC),
        ctypes.c_void_p,
        ctypes.POINTER(_NexusWeightViewC),
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    if fn is None:
        return None
    x = _ensure_f32_c(x_nd)
    if x.ndim != 2:
        raise ValueError(f"Expected x_nd shape [N, D], got {x.shape}")
    N, D = int(x.shape[0]), int(x.shape[1])
    keep: list[Any] = [x]
    c_qkv = _build_weight_view_c(w_qkv, keep)
    c_out = _build_weight_view_c(w_out, keep)
    c_up = _build_weight_view_c(w_up, keep)
    c_down = _build_weight_view_c(w_down, keep)
    out = np.empty((N, D), dtype=np.float32)
    rc = int(
        fn(
            x.ctypes.data,
            N,
            D,
            int(num_heads),
            float(eps),
            _keep_f32_ptr(ln1_w, keep),
            _keep_f32_ptr(ln1_b, keep),
            ctypes.byref(c_qkv),
            _keep_f32_ptr(b_qkv, keep),
            ctypes.byref(c_out),
            _keep_f32_ptr(b_out, keep),
            _keep_f32_ptr(ln2_w, keep),
            _keep_f32_ptr(ln2_b, keep),
            ctypes.byref(c_up),
            _keep_f32_ptr(b_up, keep),
            ctypes.byref(c_down),
            _keep_f32_ptr(b_down, keep),
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_vl_vit_block_f32 failed rc={rc}")
    return out


def runtime_attach_disk_kv(
    rt_handle: int | ctypes.c_void_p | Any,
    slab_dir: str | os.PathLike[str],
    page_size: int = 64,
    kv_codec_mode: int = 0,
    ram_cache_bytes: int = 0,
) -> int:
    """Attach disk-paged KV slab directory to a live `NexusRuntime`."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_runtime_attach_disk_kv",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint64,
    )
    if fn is None:
        raise RuntimeError("nexus_runtime_attach_disk_kv is unavailable")
    raw_h = _extract_raw_ptr(rt_handle)
    if not raw_h:
        raise ValueError("Invalid runtime handle")
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            os.fspath(slab_dir).encode("utf-8"),
            int(page_size),
            int(kv_codec_mode),
            int(ram_cache_bytes),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_runtime_attach_disk_kv failed rc={rc}")
    return rc


def hybrid_runtime_create_v50(
    cfg: Mapping[str, Any],
    embed: np.ndarray,
    final_norm: np.ndarray,
    lm_head: Any | None,
    layers: Sequence[Mapping[str, Any]],
) -> NativeHybridRuntime:
    """Create a v50 `NativeHybridRuntime` supporting low-rank HC and quantized 3D MoE."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_hybrid_runtime_create_v50",
        ctypes.c_void_p,
        ctypes.POINTER(_NexusHybridConfigC),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_NexusWeightViewC),
        ctypes.POINTER(NexusHybridLayerDescV50C),
        ctypes.c_uint32,
    )
    if lib is None or fn is None:
        raise RuntimeError("nexus_hybrid_runtime_create_v50 is unavailable")
    if not layers:
        raise ValueError("layers must be non-empty")
    keep: list[Any] = []
    c_cfg = _NexusHybridConfigC(
        vocab_size=int(cfg["vocab_size"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg.get("num_layers", len(layers))),
        num_heads=int(cfg["num_heads"]),
        num_kv_heads=int(cfg["num_kv_heads"]),
        head_dim=int(cfg["head_dim"]),
        hc_streams=max(1, int(cfg.get("hc_streams", 1))),
        max_seq_len=int(cfg.get("max_seq_len", 512)),
        rms_eps=float(cfg.get("rms_eps", 1e-5)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
    )
    emb_c = _ensure_f32_c(embed)
    fn_c = _ensure_f32_c(final_norm)
    keep.extend((emb_c, fn_c))
    lm_ptr = None
    if lm_head is not None:
        lm_view = _build_weight_view_c(lm_head, keep)
        keep.append(lm_view)
        lm_ptr = ctypes.byref(lm_view)
    arr = (NexusHybridLayerDescV50C * len(layers))()
    for i, ld in enumerate(layers):
        v50 = arr[i]
        desc = v50.base
        desc.layer_kind = int(ld.get("layer_kind", 0))
        desc.attn_norm = _keep_f32_ptr(ld.get("attn_norm"), keep)
        desc.ffn_norm = _keep_f32_ptr(ld.get("ffn_norm"), keep)
        desc.hc_attn_alpha = _keep_f32_ptr(ld.get("hc_attn_alpha"), keep)
        desc.hc_attn_beta = _keep_f32_ptr(ld.get("hc_attn_beta"), keep)
        desc.hc_attn_hres = _keep_f32_ptr(ld.get("hc_attn_hres"), keep)
        desc.hc_ffn_alpha = _keep_f32_ptr(ld.get("hc_ffn_alpha"), keep)
        desc.hc_ffn_beta = _keep_f32_ptr(ld.get("hc_ffn_beta"), keep)
        desc.hc_ffn_hres = _keep_f32_ptr(ld.get("hc_ffn_hres"), keep)
        if desc.layer_kind == 1:
            desc.dn_heads = int(ld["dn_heads"])
            desc.dn_dk = int(ld["dn_dk"])
            desc.dn_dv = int(ld["dn_dv"])
            conv_w_arr = ld.get("dn_conv_w_ptr")
            if conv_w_arr is None:
                conv_w_arr = ld.get("dn_conv_w_arr")
            cw_val = int(ld.get("dn_conv_w", 0))
            if cw_val == 0 and conv_w_arr is not None:
                cw_val = int(np.asarray(conv_w_arr).shape[-1])
            desc.dn_conv_w = cw_val
            desc.dn_w_fused = _keep_f32_ptr(ld["dn_w_fused"], keep)
            desc.dn_conv_w_ptr = _keep_f32_ptr(conv_w_arr, keep)
            desc.dn_a_log = _keep_f32_ptr(ld.get("dn_a_log"), keep)
            desc.dn_dt_bias = _keep_f32_ptr(ld.get("dn_dt_bias"), keep)
            desc.dn_norm_w = _keep_f32_ptr(ld.get("dn_norm_w"), keep)
            desc.dn_w_out = _keep_f32_ptr(ld["dn_w_out"], keep)
        else:
            desc.w_q = _build_weight_view_c(ld["w_q"], keep)
            desc.w_k = _build_weight_view_c(ld["w_k"], keep)
            desc.w_v = _build_weight_view_c(ld["w_v"], keep)
            desc.w_o = _build_weight_view_c(ld["w_o"], keep)
            desc.n_idx_heads = int(ld.get("n_idx_heads", 0))
            desc.idx_dim = int(ld.get("idx_dim", 0))
            desc.budget_k = int(ld.get("budget_k", 0))
            desc.sink_tokens = int(ld.get("sink_tokens", 0))
            desc.local_window = int(ld.get("local_window", 0))
            desc.w_q_idx = _keep_f32_ptr(ld.get("w_q_idx"), keep)
            desc.w_k_idx = _keep_f32_ptr(ld.get("w_k_idx"), keep)
            desc.w_idx = _keep_f32_ptr(ld.get("w_idx"), keep)
        if ld.get("lr_hc_attn") is not None:
            v50.use_lowrank_hc_attn = 1
            v50.lr_hc_attn = _build_hc_lowrank_desc_c(ld["lr_hc_attn"], keep)
        if ld.get("lr_hc_ffn") is not None:
            v50.use_lowrank_hc_ffn = 1
            v50.lr_hc_ffn = _build_hc_lowrank_desc_c(ld["lr_hc_ffn"], keep)
        if ld.get("quant_moe") is not None:
            v50.use_quant_moe = 1
            v50.quant_moe = _build_moe_quant_desc_c(ld["quant_moe"], keep)
        elif int(ld.get("moe_num_experts", 0)) > 0:
            desc.moe_num_experts = int(ld["moe_num_experts"])
            desc.moe_top_k = int(ld.get("moe_top_k", 1))
            moe_wg = _ensure_f32_c(np.asarray(ld["moe_w_gate"]))
            moe_wu = _ensure_f32_c(np.asarray(ld["moe_w_up"]))
            moe_wd = _ensure_f32_c(np.asarray(ld["moe_w_down"]))
            moe_wr = _ensure_f32_c(np.asarray(ld["moe_w_router"]))
            keep.extend((moe_wr, moe_wg, moe_wu, moe_wd))
            desc.moe_inter_dim = int(ld.get("moe_inter_dim", moe_wg.shape[1] if moe_wg.ndim >= 2 else 0))
            desc.moe_norm_topk = 1 if ld.get("moe_norm_topk", True) else 0
            desc.moe_w_router = int(moe_wr.ctypes.data)
            desc.moe_w_gate = int(moe_wg.ctypes.data)
            desc.moe_w_up = int(moe_wu.ctypes.data)
            desc.moe_w_down = int(moe_wd.ctypes.data)
        else:
            desc.w_gate = _build_weight_view_c(ld["w_gate"], keep)
            desc.w_up = _build_weight_view_c(ld["w_up"], keep)
            desc.w_down = _build_weight_view_c(ld["w_down"], keep)
        p_dim = int(ld.get("ple_dim", 0))
        if p_dim > 0 and ld.get("ple_gate") is not None and ld.get("ple_proj") is not None:
            desc.ple_dim = p_dim
            desc.ple_gate = _keep_f32_ptr(ld["ple_gate"], keep)
            desc.ple_proj = _keep_f32_ptr(ld["ple_proj"], keep)
            desc.ple_norm = _keep_f32_ptr(ld.get("ple_norm"), keep)
    h = fn(ctypes.byref(c_cfg), emb_c.ctypes.data, fn_c.ctypes.data, lm_ptr, arr, len(layers))
    if not h:
        raise RuntimeError("nexus_hybrid_runtime_create_v50 failed")
    return NativeHybridRuntime(int(h), lib, int(c_cfg.hidden_dim), int(c_cfg.vocab_size), lm_ptr is not None)


def universal_runtime_load_gguf(
    path: str | os.PathLike[str],
    max_seq_len: int = 512,
    ple_ram_budget_bytes: int = 16 * 1024 * 1024,
) -> NativeHybridRuntime:
    """Load any single or multi-shard GGUF structurally into a `NativeHybridRuntime`."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_universal_runtime_load_gguf",
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
    )
    if lib is None or fn is None:
        raise RuntimeError("nexus_universal_runtime_load_gguf is unavailable")
    p = Path(path)
    h = fn(os.fspath(p).encode("utf-8"), int(max_seq_len), int(ple_ram_budget_bytes))
    if not h:
        raise RuntimeError(f"nexus_universal_runtime_load_gguf failed for {p}")
    hidden_dim = 0
    vocab_size = 0
    has_lm_head = False
    try:
        from .gguf_loader import GGUFReader

        with GGUFReader.open_auto(p, use_mmap=False) as reader:
            meta = reader.metadata
            arch = str(meta.get("general.architecture", ""))
            hidden_dim = int(meta.get(f"{arch}.embedding_length", meta.get(f"{arch}.hidden_dim", 0))) if arch else 0
            toks = meta.get("tokenizer.ggml.tokens")
            if isinstance(toks, list) and toks:
                vocab_size = len(toks)
            elif "token_embd.weight" in reader.tensors:
                te = reader.read_tensor_info("token_embd.weight")
                if len(te.dims) >= 2:
                    hidden_dim = hidden_dim or int(te.dims[0])
                    vocab_size = int(te.dims[1])
            has_lm_head = ("output.weight" in reader.tensors) or ("token_embd.weight" in reader.tensors)
    except Exception:
        pass
    return NativeHybridRuntime(int(h), lib, hidden_dim, vocab_size, has_lm_head)


def cloud_gpu_stream_linear_quant_f32(
    handle: int | ctypes.c_void_p | Any,
    qtype: int,
    w_data: bytes | bytearray | memoryview | np.ndarray,
    x_f32: np.ndarray,
    M: int,
    N: int,
    K: int,
    max_vram_staging_bytes: int = 16 * 1024 * 1024,
) -> tuple[Optional[np.ndarray], int, int]:
    """Stream quantized matrix-matrix multiply on GPU within bounded VRAM staging budget.

    Returns `(y_f32, peak_vram_bytes, rc)` where `rc == 1` indicates GPU success.
    """
    lib = _get_cloud_lib()
    fn = _cfunc(
        lib,
        "nexus_gpu_stream_linear_quant_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    )
    if fn is None:
        return None, 0, -100
    raw_h = _extract_raw_ptr(handle)
    if not raw_h:
        return None, 0, -1
    w_u8 = _as_readonly_u8(w_data)
    x_arr = _ensure_f32_c(x_f32)
    y_arr = np.empty((int(M), int(N)), dtype=np.float32)
    peak = ctypes.c_uint64(0)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            int(qtype),
            w_u8.ctypes.data,
            int(w_u8.size),
            x_arr.ctypes.data,
            y_arr.ctypes.data,
            int(M),
            int(N),
            int(K),
            int(max_vram_staging_bytes),
            ctypes.byref(peak),
        )
    )
    if rc != 1:
        return None, int(peak.value), rc
    return y_arr, int(peak.value), rc


# ---------------------------------------------------------------------------
# NEXUS v51.0 INFINITY C-ABI Struct Mirrors & CFUNCTYPE-Isolated Wrappers
# ---------------------------------------------------------------------------
NexusGenerateParamsC = _NexusGenerateParamsC


class NexusStreamingConfigC(ctypes.Structure):
    """Exact ABI mirror of C `NexusStreamingConfig` (v51.0 INFINITY)."""

    _fields_ = [
        ("max_seq_len", ctypes.c_uint32),
        ("ring_slots", ctypes.c_uint32),
        ("kv_mode", ctypes.c_int32),
        ("kv_codec_mode", ctypes.c_int32),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("kv_ram_cache_bytes", ctypes.c_uint64),
        ("kv_disk_dir_utf8", ctypes.c_char_p),
        ("pinned_hot_layers", ctypes.c_uint32),
        ("head_tile_rows", ctypes.c_uint32),
        ("enable_ngram_draft", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


# v53.0 HYPERION streaming GPU offload constants
NEXUS_STREAM_GPU_FLAG_UNIFIED_MEMORY = 1
NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR = 2
NEXUS_GPU_CAP_COALESCED_FUSED_STREAM = 1 << 27
NEXUS_GPU_CAP_UNIFIED_MEMORY = 1 << 28
NEXUS_GGML_TYPE_F16 = 1


class NexusStreamGpuHooksC(ctypes.Structure):
    """Exact ABI mirror of C `NexusStreamGpuHooks` (v52.0 OMNIVERSAL)."""

    _fields_ = [
        ("user_ctx", ctypes.c_void_p),
        ("put_tensor", ctypes.c_void_p),
        ("linear_f32", ctypes.c_void_p),
        ("stream_linear_f32", ctypes.c_void_p),
        ("remove_tensor", ctypes.c_void_p),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("stream_vram_cap_bytes", ctypes.c_uint64),
    ]


class NexusStreamGpuHooksV2C(ctypes.Structure):
    """Exact 96 B 64-bit ABI mirror of C `NexusStreamGpuHooksV2` (v53.0 HYPERION)."""

    _fields_ = [
        ("base", NexusStreamGpuHooksC),
        ("multi_linear_shared_x_f32", ctypes.c_void_p),
        ("ffn_act_down_f32", ctypes.c_void_p),
        ("argmax_linear_f32", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("min_gpu_m", ctypes.c_uint32),
        ("put_tensor_zerocopy", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV2C(ctypes.Structure):
    """Exact 112 B ABI mirror of C `NexusStreamGpuStatsV2` (v53.0 HYPERION)."""

    _fields_ = [
        ("vram_layers", ctypes.c_uint64),
        ("vram_bytes_used", ctypes.c_uint64),
        ("gpu_calls", ctypes.c_uint64),
        ("cpu_calls", ctypes.c_uint64),
        ("fused_gpu_calls", ctypes.c_uint64),
        ("fused_projections_saved", ctypes.c_uint64),
        ("ram_reclaimed_bytes", ctypes.c_uint64),
        ("ple_cached_bytes", ctypes.c_uint64),
        ("promoted_layers", ctypes.c_uint64),
        ("gpu_argmax_calls", ctypes.c_uint64),
        ("zero_copy_bytes", ctypes.c_uint64),
        ("uma_cpu_routed_calls", ctypes.c_uint64),
        ("moe_hot_cache_hits", ctypes.c_uint64),
        ("moe_prefetch_calls", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert ctypes.sizeof(NexusStreamGpuHooksC) == 56, "NexusStreamGpuHooksC must be 56 B"
    assert ctypes.sizeof(NexusStreamGpuHooksV2C) == 96, "NexusStreamGpuHooksV2C must be 96 B"
assert ctypes.sizeof(NexusStreamGpuStatsV2C) == 112, "NexusStreamGpuStatsV2C must be 112 B"


_STREAM_GPU_STATS_V2_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV2C._fields_
)


def _stream_gpu_stats_v2_to_dict(st: Optional[NexusStreamGpuStatsV2C] = None) -> dict[str, int]:
    if st is None:
        return {name: 0 for name in _STREAM_GPU_STATS_V2_FIELDS}
    return {name: int(getattr(st, name)) for name in _STREAM_GPU_STATS_V2_FIELDS}


# v54.0 AETHER GPU plugin capability flags & embedding pool modes
NEXUS_GPU_CAP_F16_RAW = 1 << 29
NEXUS_GPU_CAP_FUSED_KQUANT_FFN = 1 << 30
NEXUS_GPU_CAP_RESIDENT_FULL_GRAPH = 1 << 31

NEXUS_EMBED_POOL_LAST = 0
NEXUS_EMBED_POOL_MEAN = 1
NEXUS_EMBED_POOL_CLS = 2

_EMBED_POOL_MODES: dict[str, int] = {
    "mean": NEXUS_EMBED_POOL_MEAN,
    "last": NEXUS_EMBED_POOL_LAST,
    "cls": NEXUS_EMBED_POOL_CLS,
}


def _resolve_embed_pooling_mode(pooling_mode: int | str) -> int:
    if isinstance(pooling_mode, str):
        key = pooling_mode.strip().lower()
        if key not in _EMBED_POOL_MODES:
            raise ValueError(
                f"Unsupported pooling_mode {pooling_mode!r} (expected 'mean', 'last', or 'cls')"
            )
        return _EMBED_POOL_MODES[key]
    mode = int(pooling_mode)
    if mode not in (NEXUS_EMBED_POOL_MEAN, NEXUS_EMBED_POOL_LAST, NEXUS_EMBED_POOL_CLS):
        raise ValueError(f"Unsupported pooling_mode {pooling_mode!r} (expected 0, 1, or 2)")
    return mode


class NexusGpuResidentLayerDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusGpuResidentLayerDescC` (v54.0 AETHER)."""

    _fields_ = [
        ("is_ssm", ctypes.c_uint32),
        ("is_swa", ctypes.c_uint32),
        ("is_gated_q", ctypes.c_uint32),
        ("use_v_norm", ctypes.c_uint32),
        ("has_fused_qkv", ctypes.c_uint32),
        ("ssm_fused_qkv_gate", ctypes.c_uint32),
        ("ssm_fused_beta_alpha", ctypes.c_uint32),
        ("ssm_a_is_log", ctypes.c_uint32),
        ("kv_src_layer", ctypes.c_int32),
        ("layer_hd", ctypes.c_uint32),
        ("layer_inter_dim", ctypes.c_uint32),
        ("layer_rope_dim", ctypes.c_uint32),
        ("sliding_window", ctypes.c_uint32),
        ("use_geglu", ctypes.c_uint32),
        ("has_ple_layer", ctypes.c_uint32),
        ("attn_inv_sqrt_d", ctypes.c_float),
        ("layer_output_scale", ctypes.c_float),
        ("has_layer_output_scale", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("tid_q", ctypes.c_uint64),
        ("tid_k", ctypes.c_uint64),
        ("tid_v", ctypes.c_uint64),
        ("tid_o", ctypes.c_uint64),
        ("tid_gate", ctypes.c_uint64),
        ("tid_up", ctypes.c_uint64),
        ("tid_down", ctypes.c_uint64),
        ("tid_ple_inp_gate", ctypes.c_uint64),
        ("tid_ple_proj_l", ctypes.c_uint64),
        ("tid_ssm_qkv", ctypes.c_uint64),
        ("tid_ssm_gate", ctypes.c_uint64),
        ("tid_ssm_alpha", ctypes.c_uint64),
        ("tid_ssm_beta", ctypes.c_uint64),
        ("tid_ssm_qkv_gate", ctypes.c_uint64),
        ("tid_ssm_beta_alpha", ctypes.c_uint64),
        ("tid_ssm_out", ctypes.c_uint64),
        ("attn_norm_f32", ctypes.c_void_p),
        ("post_attn_norm_f32", ctypes.c_void_p),
        ("ffn_norm_f32", ctypes.c_void_p),
        ("post_ffw_norm_f32", ctypes.c_void_p),
        ("q_bias_f32", ctypes.c_void_p),
        ("k_bias_f32", ctypes.c_void_p),
        ("v_bias_f32", ctypes.c_void_p),
        ("o_bias_f32", ctypes.c_void_p),
        ("q_norm_f32", ctypes.c_void_p),
        ("k_norm_f32", ctypes.c_void_p),
        ("ple_post_norm_f32", ctypes.c_void_p),
        ("ssm_conv_w_f32", ctypes.c_void_p),
        ("ssm_a_f32", ctypes.c_void_p),
        ("ssm_dt_bias_f32", ctypes.c_void_p),
        ("ssm_norm_f32", ctypes.c_void_p),
        ("q_bias_len", ctypes.c_uint32),
        ("k_bias_len", ctypes.c_uint32),
        ("v_bias_len", ctypes.c_uint32),
        ("o_bias_len", ctypes.c_uint32),
    ]


class NexusGpuResidentModelDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusGpuResidentModelDescC` (v54.0 AETHER)."""

    _fields_ = [
        ("num_resident_layers", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("num_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("max_hd", ctypes.c_uint32),
        ("max_inter_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("max_batch_m", ctypes.c_uint32),
        ("rope_interleaved", ctypes.c_uint32),
        ("rope_table_elems", ctypes.c_uint32),
        ("swa_rope_table_elems", ctypes.c_uint32),
        ("has_ple", ctypes.c_uint32),
        ("ple_dim", ctypes.c_uint32),
        ("has_ssm", ctypes.c_uint32),
        ("ssm_conv_w", ctypes.c_uint32),
        ("ssm_n_qk_heads", ctypes.c_uint32),
        ("ssm_n_v_heads", ctypes.c_uint32),
        ("ssm_d_k", ctypes.c_uint32),
        ("ssm_d_v", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("final_logit_softcapping", ctypes.c_float),
        ("tid_lm_head", ctypes.c_uint64),
        ("cos_tbl_f32", ctypes.c_void_p),
        ("sin_tbl_f32", ctypes.c_void_p),
        ("swa_cos_tbl_f32", ctypes.c_void_p),
        ("swa_sin_tbl_f32", ctypes.c_void_p),
        ("final_norm_f32", ctypes.c_void_p),
        ("rope_stride", ctypes.c_uint64),
        ("swa_rope_stride", ctypes.c_uint64),
    ]


class NexusStreamGpuHooksV3C(ctypes.Structure):
    """Exact 160 B 64-bit ABI mirror of C `NexusStreamGpuHooksV3` (v54.0 AETHER)."""

    _fields_ = [
        ("v2", NexusStreamGpuHooksV2C),
        ("create_resident_session", ctypes.c_void_p),
        ("destroy_resident_session", ctypes.c_void_p),
        ("run_resident_graph_f32", ctypes.c_void_p),
        ("sync_resident_state_to_host", ctypes.c_void_p),
        ("sync_resident_state_from_host", ctypes.c_void_p),
        ("reset_resident_state", ctypes.c_void_p),
        ("snapshot_resident_ssm", ctypes.c_void_p),
        ("restore_resident_ssm", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV3C(ctypes.Structure):
    """Exact 192 B ABI mirror of C `NexusStreamGpuStatsV3` (v54.0 AETHER)."""

    _fields_ = [
        ("v2", NexusStreamGpuStatsV2C),
        ("resident_graph_layers", ctypes.c_uint64),
        ("resident_graph_calls", ctypes.c_uint64),
        ("resident_syncs_saved", ctypes.c_uint64),
        ("mmap_sliding_unmaps", ctypes.c_uint64),
        ("vram_moe_hits", ctypes.c_uint64),
        ("vram_moe_misses", ctypes.c_uint64),
        ("vram_moe_evictions", ctypes.c_uint64),
        ("vram_moe_slots_used", ctypes.c_uint64),
        ("engram_direct_io_bytes", ctypes.c_uint64),
        ("engram_ram_saved_bytes", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert NexusGpuResidentLayerDescC.tid_q.offset == 80, "NexusGpuResidentLayerDescC.tid_q must be at offset 80"
    assert NexusGpuResidentLayerDescC.attn_norm_f32.offset == 208, "NexusGpuResidentLayerDescC.attn_norm_f32 must be at offset 208"
    assert ctypes.sizeof(NexusGpuResidentLayerDescC) == 344, "NexusGpuResidentLayerDescC must be 344 B"
    assert NexusGpuResidentModelDescC.tid_lm_head.offset == 88, "NexusGpuResidentModelDescC.tid_lm_head must be at offset 88"
    assert ctypes.sizeof(NexusGpuResidentModelDescC) == 152, "NexusGpuResidentModelDescC must be 152 B"
    assert NexusStreamGpuHooksV3C.v2.offset == 0, "V3 v2 offset must be 0"
    assert NexusStreamGpuHooksV3C.create_resident_session.offset == 96, "V3 create offset must be 96"
    assert NexusStreamGpuHooksV3C.destroy_resident_session.offset == 104, "V3 destroy offset must be 104"
    assert NexusStreamGpuHooksV3C.run_resident_graph_f32.offset == 112, "V3 run offset must be 112"
    assert NexusStreamGpuHooksV3C.sync_resident_state_to_host.offset == 120, "V3 sync_to offset must be 120"
    assert NexusStreamGpuHooksV3C.sync_resident_state_from_host.offset == 128, "V3 sync_from offset must be 128"
    assert NexusStreamGpuHooksV3C.reset_resident_state.offset == 136, "V3 reset offset must be 136"
    assert NexusStreamGpuHooksV3C.snapshot_resident_ssm.offset == 144, "V3 snap offset must be 144"
    assert NexusStreamGpuHooksV3C.restore_resident_ssm.offset == 152, "V3 restore offset must be 152"
    assert ctypes.sizeof(NexusStreamGpuHooksV3C) == 160, "NexusStreamGpuHooksV3C must be 160 B"
assert ctypes.sizeof(NexusStreamGpuStatsV3C) == 192, "NexusStreamGpuStatsV3C must be 192 B"


_STREAM_GPU_STATS_V3_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV3C._fields_ if name != "v2"
)


def _stream_gpu_stats_v3_to_dict(
    st: Optional[NexusStreamGpuStatsV3C] = None,
    *,
    v2_base: Optional[Mapping[str, int]] = None,
) -> dict[str, int]:
    if st is None:
        out = dict(v2_base) if v2_base is not None else _stream_gpu_stats_v2_to_dict(None)
        for name in _STREAM_GPU_STATS_V2_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
            out[name] = 0
        return out
    out = _stream_gpu_stats_v2_to_dict(st.v2)
    for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    return out


class NexusHardwareBusProfileC(ctypes.Structure):
    """Exact 48 B ABI mirror of C `NexusHardwareBusProfile` (v55.0 TITAN)."""

    _fields_ = [
        ("ram_bw_gbps", ctypes.c_double),
        ("disk_seq_bw_gbps", ctypes.c_double),
        ("gpu_vram_bw_gbps", ctypes.c_double),
        ("gpu_pcie_bw_gbps", ctypes.c_double),
        ("recommended_stream_gpu_min_m", ctypes.c_uint32),
        ("recommended_ring_slots", ctypes.c_uint32),
        ("probe_ms", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class NexusStreamGpuStatsV4C(ctypes.Structure):
    """Exact 240 B ABI mirror of C `NexusStreamGpuStatsV4` (v55.0 TITAN)."""

    _fields_ = [
        ("v3", NexusStreamGpuStatsV3C),
        ("multi_bus_cpu_stream_calls", ctypes.c_uint64),
        ("pcie_bytes_avoided", ctypes.c_uint64),
        ("mtp_layers_loaded", ctypes.c_uint64),
        ("mtp_draft_proposed", ctypes.c_uint64),
        ("mtp_draft_accepted", ctypes.c_uint64),
        ("active_stream_gpu_min_m", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


assert ctypes.sizeof(NexusHardwareBusProfileC) == 48, "NexusHardwareBusProfileC must be 48 B"
assert NexusStreamGpuStatsV4C.v3.offset == 0, "NexusStreamGpuStatsV4C.v3 must be at offset 0"
assert NexusStreamGpuStatsV4C.multi_bus_cpu_stream_calls.offset == 192, "multi_bus_cpu_stream_calls must be at offset 192"
assert ctypes.sizeof(NexusStreamGpuStatsV4C) == 240, "NexusStreamGpuStatsV4C must be 240 B"


_STREAM_GPU_STATS_V4_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV4C._fields_ if name != "v3"
)


def _stream_gpu_stats_v4_to_dict(
    st: Optional[NexusStreamGpuStatsV4C] = None,
    *,
    v3_base: Optional[Mapping[str, int]] = None,
) -> dict[str, int]:
    if st is None:
        out = dict(v3_base) if v3_base is not None else _stream_gpu_stats_v3_to_dict(None)
        for name in _STREAM_GPU_STATS_V2_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V4_EXT_FIELDS:
            out[name] = 0
        return out
    out = _stream_gpu_stats_v3_to_dict(st.v3)
    for name in _STREAM_GPU_STATS_V4_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    return out


class NexusStreamGpuStatsV5C(ctypes.Structure):
    """Exact 304 B ABI mirror of C `NexusStreamGpuStatsV5` (v56.0 OLYMPUS)."""

    _fields_ = [
        ("v4", NexusStreamGpuStatsV4C),
        ("dual_bus_split_calls", ctypes.c_uint64),
        ("dual_bus_gpu_bytes", ctypes.c_uint64),
        ("dual_bus_cpu_bytes", ctypes.c_uint64),
        ("batched_gpu_argmax_waves", ctypes.c_uint64),
        ("pcie_logits_bytes_saved", ctypes.c_uint64),
        ("gpu_sparse_ffn_blocks_skipped", ctypes.c_uint64),
        ("gpu_sparse_ffn_blocks_total", ctypes.c_uint64),
        ("gpu_ro_vram_gbps_x100", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


assert NexusStreamGpuStatsV5C.v4.offset == 0, "NexusStreamGpuStatsV5C.v4 must be at offset 0"
assert NexusStreamGpuStatsV5C.dual_bus_split_calls.offset == 240, "dual_bus_split_calls must be at offset 240"
assert NexusStreamGpuStatsV5C.gpu_ro_vram_gbps_x100.offset == 296, "gpu_ro_vram_gbps_x100 must be at offset 296"
assert ctypes.sizeof(NexusStreamGpuStatsV5C) == 304, "NexusStreamGpuStatsV5C must be 304 B"


_STREAM_GPU_STATS_V5_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV5C._fields_ if name != "v4"
)


def _stream_gpu_stats_v5_to_dict(
    st: Optional[NexusStreamGpuStatsV5C] = None,
    *,
    v4_base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if st is None:
        out: dict[str, Any] = dict(v4_base) if v4_base is not None else _stream_gpu_stats_v4_to_dict(None)
        for name in _STREAM_GPU_STATS_V2_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V4_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V5_EXT_FIELDS:
            out[name] = 0
        out["gpu_ro_vram_gbps"] = 0.0
        return out
    out = dict(_stream_gpu_stats_v4_to_dict(st.v4))
    for name in _STREAM_GPU_STATS_V5_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    out["gpu_ro_vram_gbps"] = round(float(st.gpu_ro_vram_gbps_x100) / 100.0, 2)
    return out


class NexusStreamGpuHooksV4C(ctypes.Structure):
    """Exact 40 B 64-bit ABI mirror of C `NexusStreamGpuHooksV4` (v57.0 HYPERBUS)."""

    _fields_ = [
        ("linear_argmax_f32", ctypes.c_void_p),
        ("set_resident_ple_proj", ctypes.c_void_p),
        ("set_resident_mtp", ctypes.c_void_p),
        ("propose_mtp_gpu", ctypes.c_void_p),
        ("get_kquant_soa_count", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV6C(ctypes.Structure):
    """Exact 368 B ABI mirror of C `NexusStreamGpuStatsV6` (v57.0 HYPERBUS)."""

    _fields_ = [
        ("v5", NexusStreamGpuStatsV5C),
        ("bus_partition_mode", ctypes.c_uint64),
        ("pcie_pingpong_prevented", ctypes.c_uint64),
        ("dual_bus_ffn_split_calls", ctypes.c_uint64),
        ("dual_bus_argmax_pcie_saved_bytes", ctypes.c_uint64),
        ("gpu_mtp_calls", ctypes.c_uint64),
        ("ple_fused_resident_calls", ctypes.c_uint64),
        ("mt_ram_ro_bw_gbps_x100", ctypes.c_uint64),
        ("kquant_soa_tensors_uploaded", ctypes.c_uint64),
    ]


if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert NexusStreamGpuHooksV4C.linear_argmax_f32.offset == 0, "V4 linear_argmax_f32 offset must be 0"
    assert NexusStreamGpuHooksV4C.set_resident_ple_proj.offset == 8, "V4 set_resident_ple_proj offset must be 8"
    assert NexusStreamGpuHooksV4C.set_resident_mtp.offset == 16, "V4 set_resident_mtp offset must be 16"
    assert NexusStreamGpuHooksV4C.propose_mtp_gpu.offset == 24, "V4 propose_mtp_gpu offset must be 24"
    assert NexusStreamGpuHooksV4C.get_kquant_soa_count.offset == 32, "V4 get_kquant_soa_count offset must be 32"
    assert ctypes.sizeof(NexusStreamGpuHooksV4C) == 40, "NexusStreamGpuHooksV4C must be 40 B"
assert NexusStreamGpuStatsV6C.v5.offset == 0, "NexusStreamGpuStatsV6C.v5 must be at offset 0"
assert NexusStreamGpuStatsV6C.bus_partition_mode.offset == 304, "bus_partition_mode must be at offset 304"
assert NexusStreamGpuStatsV6C.kquant_soa_tensors_uploaded.offset == 360, "kquant_soa_tensors_uploaded must be at offset 360"
assert ctypes.sizeof(NexusStreamGpuStatsV6C) == 368, "NexusStreamGpuStatsV6C must be 368 B"


_STREAM_GPU_STATS_V6_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV6C._fields_ if name != "v5"
)


def _stream_gpu_stats_v6_to_dict(
    st: Optional[NexusStreamGpuStatsV6C] = None,
    *,
    v5_base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if st is None:
        out: dict[str, Any] = dict(v5_base) if v5_base is not None else _stream_gpu_stats_v5_to_dict(None)
        for name in _STREAM_GPU_STATS_V2_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V4_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V5_EXT_FIELDS:
            out.setdefault(name, 0)
        out.setdefault("gpu_ro_vram_gbps", 0.0)
        for name in _STREAM_GPU_STATS_V6_EXT_FIELDS:
            out[name] = 0
        out["mt_ram_ro_bw_gbps"] = 0.0
        return out
    out = dict(_stream_gpu_stats_v5_to_dict(st.v5))
    for name in _STREAM_GPU_STATS_V6_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    out["mt_ram_ro_bw_gbps"] = round(float(st.mt_ram_ro_bw_gbps_x100) / 100.0, 2)
    return out


def _as_c_float_ptr(val: Any) -> tuple[Any, Any]:
    """Convert a float32 NumPy array or ctypes pointer into `(POINTER(c_float), keepalive)`."""
    if val is None:
        return ctypes.POINTER(ctypes.c_float)(), None
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val, dtype=np.float32)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr
    if isinstance(val, (list, tuple)):
        arr = np.ascontiguousarray(val, dtype=np.float32)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr
    return ctypes.cast(val, ctypes.POINTER(ctypes.c_float)), val


def _fn_ptr_addr(fn_or_ptr: Any) -> int:
    if fn_or_ptr is None:
        return 0
    if isinstance(fn_or_ptr, int):
        return int(fn_or_ptr)
    if isinstance(fn_or_ptr, ctypes.c_void_p):
        return int(fn_or_ptr.value or 0)
    try:
        return int(ctypes.cast(fn_or_ptr, ctypes.c_void_p).value or 0)
    except Exception:
        return 0


def make_stream_gpu_hooks_v4(
    cloud_handle_or_lib: Any = None,
    *,
    linear_argmax_f32: Any = None,
    set_resident_ple_proj: Any = None,
    set_resident_mtp: Any = None,
    propose_mtp_gpu: Any = None,
    get_kquant_soa_count: Any = None,
) -> Optional[NexusStreamGpuHooksV4C]:
    """Build a `NexusStreamGpuHooksV4C` struct from a cloud handle, CDLL, or explicit callbacks."""
    lib: Any = None
    owner: Any = None
    if cloud_handle_or_lib is not None:
        if hasattr(cloud_handle_or_lib, "_lib"):
            lib = getattr(cloud_handle_or_lib, "_lib")
            owner = cloud_handle_or_lib
        else:
            lib = cloud_handle_or_lib
            owner = cloud_handle_or_lib
    elif all(
        x is None
        for x in (
            linear_argmax_f32,
            set_resident_ple_proj,
            set_resident_mtp,
            propose_mtp_gpu,
            get_kquant_soa_count,
        )
    ):
        lib = _get_cloud_lib()
        owner = lib

    def _resolve(override: Any, sym_name: str) -> int:
        if override is not None:
            return _fn_ptr_addr(override)
        if lib is None:
            return 0
        sym = getattr(lib, sym_name, None)
        return _fn_ptr_addr(sym) if sym is not None else 0

    addrs = {
        "linear_argmax_f32": _resolve(linear_argmax_f32, "nexus_cloud_linear_argmax_f32"),
        "set_resident_ple_proj": _resolve(set_resident_ple_proj, "nexus_cloud_set_resident_ple_proj"),
        "set_resident_mtp": _resolve(set_resident_mtp, "nexus_cloud_set_resident_mtp"),
        "propose_mtp_gpu": _resolve(propose_mtp_gpu, "nexus_cloud_propose_mtp_gpu"),
        "get_kquant_soa_count": _resolve(get_kquant_soa_count, "nexus_cloud_get_kquant_soa_count"),
    }
    if not any(addrs.values()):
        return None
    hooks = NexusStreamGpuHooksV4C(
        linear_argmax_f32=ctypes.c_void_p(addrs["linear_argmax_f32"]),
        set_resident_ple_proj=ctypes.c_void_p(addrs["set_resident_ple_proj"]),
        set_resident_mtp=ctypes.c_void_p(addrs["set_resident_mtp"]),
        propose_mtp_gpu=ctypes.c_void_p(addrs["propose_mtp_gpu"]),
        get_kquant_soa_count=ctypes.c_void_p(addrs["get_kquant_soa_count"]),
    )
    hooks._owner = owner  # type: ignore[attr-defined]
    hooks._keepalive = (  # type: ignore[attr-defined]
        linear_argmax_f32,
        set_resident_ple_proj,
        set_resident_mtp,
        propose_mtp_gpu,
        get_kquant_soa_count,
    )
    return hooks


class NexusStreamGpuHooksV5C(ctypes.Structure):
    """Exact 32 B 64-bit ABI mirror of C `NexusStreamGpuHooksV5` (v58.0 SUPERNOVA)."""

    _fields_ = [
        ("set_resident_mtp_block", ctypes.c_void_p),
        ("sync_mtp_kv_gpu", ctypes.c_void_p),
        ("propose_mtp_chain_gpu", ctypes.c_void_p),
        ("set_resident_kv_mode", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV7C(ctypes.Structure):
    """Exact 456 B ABI mirror of C `NexusStreamGpuStatsV7` (v58.0 SUPERNOVA)."""

    _fields_ = [
        ("v6", NexusStreamGpuStatsV6C),
        ("mtp_full_block_loaded", ctypes.c_uint64),
        ("mtp_chain_proposals", ctypes.c_uint64),
        ("mtp_chain_accepted", ctypes.c_uint64),
        ("mtp_early_stops_conf", ctypes.c_uint64),
        ("kv_gpu_mode", ctypes.c_uint64),
        ("kv_vram_saved_bytes", ctypes.c_uint64),
        ("kv_stream_prefetch_pages", ctypes.c_uint64),
        ("moe_dual_bus_parallel_calls", ctypes.c_uint64),
        ("moe_lookahead_prefetch_hits", ctypes.c_uint64),
        ("dual_bus_pool_dispatches", ctypes.c_uint64),
        ("effective_bus_multiplier_x100", ctypes.c_uint64),
    ]


NexusStreamGpuHooksV5 = NexusStreamGpuHooksV5C
NexusStreamGpuStatsV7 = NexusStreamGpuStatsV7C

if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert NexusStreamGpuHooksV5C.set_resident_mtp_block.offset == 0, "V5 set_resident_mtp_block offset must be 0"
    assert NexusStreamGpuHooksV5C.sync_mtp_kv_gpu.offset == 8, "V5 sync_mtp_kv_gpu offset must be 8"
    assert NexusStreamGpuHooksV5C.propose_mtp_chain_gpu.offset == 16, "V5 propose_mtp_chain_gpu offset must be 16"
    assert NexusStreamGpuHooksV5C.set_resident_kv_mode.offset == 24, "V5 set_resident_kv_mode offset must be 24"
    assert ctypes.sizeof(NexusStreamGpuHooksV5C) == 32, "NexusStreamGpuHooksV5C must be 32 B"
assert NexusStreamGpuStatsV7C.v6.offset == 0, "NexusStreamGpuStatsV7C.v6 must be at offset 0"
assert NexusStreamGpuStatsV7C.mtp_full_block_loaded.offset == 368, "mtp_full_block_loaded must be at offset 368"
assert NexusStreamGpuStatsV7C.effective_bus_multiplier_x100.offset == 448, "effective_bus_multiplier_x100 must be at offset 448"
assert ctypes.sizeof(NexusStreamGpuStatsV7C) == 456, "NexusStreamGpuStatsV7C must be 456 B"


_STREAM_GPU_STATS_V7_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV7C._fields_ if name != "v6"
)


def _stream_gpu_stats_v7_to_dict(
    st: Optional[NexusStreamGpuStatsV7C] = None,
    *,
    v6_base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if st is None:
        out: dict[str, Any] = dict(v6_base) if v6_base is not None else _stream_gpu_stats_v6_to_dict(None)
        for name in _STREAM_GPU_STATS_V2_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V3_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V4_EXT_FIELDS:
            out.setdefault(name, 0)
        for name in _STREAM_GPU_STATS_V5_EXT_FIELDS:
            out.setdefault(name, 0)
        out.setdefault("gpu_ro_vram_gbps", 0.0)
        for name in _STREAM_GPU_STATS_V6_EXT_FIELDS:
            out.setdefault(name, 0)
        out.setdefault("mt_ram_ro_bw_gbps", 0.0)
        for name in _STREAM_GPU_STATS_V7_EXT_FIELDS:
            out[name] = 0
        out["effective_bus_multiplier_x"] = 0.0
        return out
    out = dict(_stream_gpu_stats_v6_to_dict(st.v6))
    for name in _STREAM_GPU_STATS_V7_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    out["effective_bus_multiplier_x"] = round(float(st.effective_bus_multiplier_x100) / 100.0, 2)
    return out


def make_stream_gpu_hooks_v5(
    cloud_handle_or_lib: Any = None,
    *,
    set_resident_mtp_block: Any = None,
    sync_mtp_kv_gpu: Any = None,
    propose_mtp_chain_gpu: Any = None,
    set_resident_kv_mode: Any = None,
) -> Optional[NexusStreamGpuHooksV5C]:
    """Build a `NexusStreamGpuHooksV5C` struct from a cloud handle, CDLL, or explicit callbacks."""
    lib: Any = None
    owner: Any = None
    if cloud_handle_or_lib is not None:
        if hasattr(cloud_handle_or_lib, "_lib"):
            lib = getattr(cloud_handle_or_lib, "_lib")
            owner = cloud_handle_or_lib
        else:
            lib = cloud_handle_or_lib
            owner = cloud_handle_or_lib
    elif all(
        x is None
        for x in (
            set_resident_mtp_block,
            sync_mtp_kv_gpu,
            propose_mtp_chain_gpu,
            set_resident_kv_mode,
        )
    ):
        lib = _get_cloud_lib()
        owner = lib

    def _resolve(override: Any, sym_name: str) -> int:
        if override is not None:
            return _fn_ptr_addr(override)
        if lib is None:
            return 0
        sym = getattr(lib, sym_name, None)
        return _fn_ptr_addr(sym) if sym is not None else 0

    addrs = {
        "set_resident_mtp_block": _resolve(set_resident_mtp_block, "nexus_cloud_set_resident_mtp_block"),
        "sync_mtp_kv_gpu": _resolve(sync_mtp_kv_gpu, "nexus_cloud_sync_mtp_kv_gpu"),
        "propose_mtp_chain_gpu": _resolve(propose_mtp_chain_gpu, "nexus_cloud_propose_mtp_chain_gpu"),
        "set_resident_kv_mode": _resolve(set_resident_kv_mode, "nexus_cloud_set_resident_kv_mode"),
    }
    if not any(addrs.values()):
        return None
    hooks = NexusStreamGpuHooksV5C(
        set_resident_mtp_block=ctypes.c_void_p(addrs["set_resident_mtp_block"]),
        sync_mtp_kv_gpu=ctypes.c_void_p(addrs["sync_mtp_kv_gpu"]),
        propose_mtp_chain_gpu=ctypes.c_void_p(addrs["propose_mtp_chain_gpu"]),
        set_resident_kv_mode=ctypes.c_void_p(addrs["set_resident_kv_mode"]),
    )
    hooks._owner = owner  # type: ignore[attr-defined]
    hooks._keepalive = (  # type: ignore[attr-defined]
        set_resident_mtp_block,
        sync_mtp_kv_gpu,
        propose_mtp_chain_gpu,
        set_resident_kv_mode,
    )
    return hooks


class NexusStreamGpuHooksV6C(ctypes.Structure):
    """Exact 40 B 64-bit ABI mirror of C `NexusStreamGpuHooksV6` (v59.0 FRONTIER)."""

    _fields_ = [
        ("mla_kv_pack_gpu", ctypes.c_void_p),
        ("mla_attend_paged_gpu", ctypes.c_void_p),
        ("sparse_indexer_scores_gpu", ctypes.c_void_p),
        ("moe_expert_cache_init_gpu", ctypes.c_void_p),
        ("moe_expert_exec_gpu", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV8C(ctypes.Structure):
    """Exact 552 B ABI mirror of C `NexusStreamGpuStatsV8` (v59.0 FRONTIER)."""

    _fields_ = [
        ("v7", NexusStreamGpuStatsV7C),
        ("mla_kv_mode", ctypes.c_uint64),
        ("mla_kv_bytes_allocated", ctypes.c_uint64),
        ("mla_kv_bytes_saved_vs_fp32", ctypes.c_uint64),
        ("mla_kv_pages_active", ctypes.c_uint64),
        ("engram_direct_io_lookups", ctypes.c_uint64),
        ("engram_direct_io_bytes_v59", ctypes.c_uint64),
        ("engram_ram_saved_bytes_v59", ctypes.c_uint64),
        ("expert_profile_prewarmed_slots", ctypes.c_uint64),
        ("companion_draft_proposals", ctypes.c_uint64),
        ("companion_draft_accepted", ctypes.c_uint64),
        ("vision_mmproj_calls", ctypes.c_uint64),
        ("vision_vram_bytes_used", ctypes.c_uint64),
    ]


class NexusVisionMmprojStatsC(ctypes.Structure):
    """Exact 56 B ABI mirror of C `NexusVisionMmprojStats` (v59.0 FRONTIER)."""

    _fields_ = [
        ("loaded", ctypes.c_uint32),
        ("vision_mode", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("proj_hidden_dim", ctypes.c_uint32),
        ("ram_bytes_used", ctypes.c_uint64),
        ("vram_bytes_used", ctypes.c_uint64),
        ("encode_calls", ctypes.c_uint64),
        ("total_tokens_emitted", ctypes.c_uint64),
    ]


NexusStreamGpuHooksV6 = NexusStreamGpuHooksV6C
NexusStreamGpuStatsV8 = NexusStreamGpuStatsV8C

if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert NexusStreamGpuHooksV6C.mla_kv_pack_gpu.offset == 0
    assert NexusStreamGpuHooksV6C.mla_attend_paged_gpu.offset == 8
    assert NexusStreamGpuHooksV6C.sparse_indexer_scores_gpu.offset == 16
    assert NexusStreamGpuHooksV6C.moe_expert_cache_init_gpu.offset == 24
    assert NexusStreamGpuHooksV6C.moe_expert_exec_gpu.offset == 32
    assert ctypes.sizeof(NexusStreamGpuHooksV6C) == 40, "NexusStreamGpuHooksV6C must be 40 B"
assert NexusStreamGpuStatsV8C.v7.offset == 0, "NexusStreamGpuStatsV8C.v7 must be at offset 0"
assert NexusStreamGpuStatsV8C.mla_kv_mode.offset == 456, "mla_kv_mode must be at offset 456"
assert NexusStreamGpuStatsV8C.vision_vram_bytes_used.offset == 544, "vision_vram_bytes_used must be at offset 544"
assert ctypes.sizeof(NexusStreamGpuStatsV8C) == 552, "NexusStreamGpuStatsV8C must be 552 B"
assert ctypes.sizeof(NexusVisionMmprojStatsC) == 56, "NexusVisionMmprojStatsC must be 56 B"

_STREAM_GPU_STATS_V8_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV8C._fields_ if name != "v7"
)


def _stream_gpu_stats_v8_to_dict(
    st: Optional[NexusStreamGpuStatsV8C] = None,
    *,
    v7_base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if st is None:
        out: dict[str, Any] = dict(v7_base) if v7_base is not None else _stream_gpu_stats_v7_to_dict(None)
        for name in _STREAM_GPU_STATS_V8_EXT_FIELDS:
            out[name] = 0
        return out
    out = dict(_stream_gpu_stats_v7_to_dict(st.v7))
    for name in _STREAM_GPU_STATS_V8_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    return out


def make_stream_gpu_hooks_v6(
    cloud_handle_or_lib: Any = None,
    *,
    mla_kv_pack_gpu: Any = None,
    mla_attend_paged_gpu: Any = None,
    sparse_indexer_scores_gpu: Any = None,
    moe_expert_cache_init_gpu: Any = None,
    moe_expert_exec_gpu: Any = None,
) -> Optional[NexusStreamGpuHooksV6C]:
    """Build a `NexusStreamGpuHooksV6C` struct from a cloud handle, CDLL, or explicit callbacks."""
    lib: Any = None
    owner: Any = None
    if cloud_handle_or_lib is not None:
        if hasattr(cloud_handle_or_lib, "_lib"):
            lib = getattr(cloud_handle_or_lib, "_lib")
            owner = cloud_handle_or_lib
        else:
            lib = cloud_handle_or_lib
            owner = cloud_handle_or_lib
    elif all(
        x is None
        for x in (
            mla_kv_pack_gpu,
            mla_attend_paged_gpu,
            sparse_indexer_scores_gpu,
            moe_expert_cache_init_gpu,
            moe_expert_exec_gpu,
        )
    ):
        lib = _get_cloud_lib()
        owner = lib

    def _resolve(override: Any, sym_name: str) -> int:
        if override is not None:
            return _fn_ptr_addr(override)
        if lib is None:
            return 0
        sym = getattr(lib, sym_name, None)
        return _fn_ptr_addr(sym) if sym is not None else 0

    addrs = {
        "mla_kv_pack_gpu": _resolve(mla_kv_pack_gpu, "nexus_cloud_mla_kv_pack_gpu"),
        "mla_attend_paged_gpu": _resolve(mla_attend_paged_gpu, "nexus_cloud_mla_attend_paged_gpu"),
        "sparse_indexer_scores_gpu": _resolve(sparse_indexer_scores_gpu, "nexus_cloud_sparse_indexer_scores_gpu"),
        "moe_expert_cache_init_gpu": _resolve(moe_expert_cache_init_gpu, "nexus_cloud_moe_expert_cache_init_gpu"),
        "moe_expert_exec_gpu": _resolve(moe_expert_exec_gpu, "nexus_cloud_moe_expert_exec_gpu"),
    }
    if not any(addrs.values()):
        return None
    hooks = NexusStreamGpuHooksV6C(
        mla_kv_pack_gpu=ctypes.c_void_p(addrs["mla_kv_pack_gpu"]),
        mla_attend_paged_gpu=ctypes.c_void_p(addrs["mla_attend_paged_gpu"]),
        sparse_indexer_scores_gpu=ctypes.c_void_p(addrs["sparse_indexer_scores_gpu"]),
        moe_expert_cache_init_gpu=ctypes.c_void_p(addrs["moe_expert_cache_init_gpu"]),
        moe_expert_exec_gpu=ctypes.c_void_p(addrs["moe_expert_exec_gpu"]),
    )
    hooks._owner = owner  # type: ignore[attr-defined]
    hooks._keepalive = (  # type: ignore[attr-defined]
        mla_kv_pack_gpu,
        mla_attend_paged_gpu,
        sparse_indexer_scores_gpu,
        moe_expert_cache_init_gpu,
        moe_expert_exec_gpu,
    )
    return hooks


class NexusStreamGpuHooksV7C(ctypes.Structure):
    """Exact 48 B 64-bit ABI mirror of C `NexusStreamGpuHooksV7` (v60.0 ABSOLUTE)."""

    _fields_ = [
        ("q4_k_gemv_m1_v2_gpu", ctypes.c_void_p),
        ("soa_gemm_prefill_v2_gpu", ctypes.c_void_p),
        ("deltanet_chunk_wy_gpu", ctypes.c_void_p),
        ("tree_spec_attend_gpu", ctypes.c_void_p),
        ("flash_mla_decode_fp4_gpu", ctypes.c_void_p),
        ("lora_delta_add_gpu", ctypes.c_void_p),
    ]


class NexusStreamGpuStatsV9C(ctypes.Structure):
    """Exact 648 B ABI mirror of C `NexusStreamGpuStatsV9` (v60.0 ABSOLUTE)."""

    _fields_ = [
        ("v8", NexusStreamGpuStatsV8C),
        ("q8k_prefill_calls", ctypes.c_uint64),
        ("mxfp4_gemm_calls", ctypes.c_uint64),
        ("deltanet_wy_calls", ctypes.c_uint64),
        ("tree_spec_waves", ctypes.c_uint64),
        ("tree_spec_accepted_tokens", ctypes.c_uint64),
        ("lora_adapters_loaded", ctypes.c_uint64),
        ("lora_apply_calls", ctypes.c_uint64),
        ("prefix_checkpoints_saved", ctypes.c_uint64),
        ("prefix_checkpoints_resumed", ctypes.c_uint64),
        ("mtp_dynamic_k_avg_x100", ctypes.c_uint64),
        ("opencl_prefill_v2_calls", ctypes.c_uint64),
        ("self_draft_pauses", ctypes.c_uint64),
    ]


NexusStreamGpuHooksV7 = NexusStreamGpuHooksV7C
NexusStreamGpuStatsV9 = NexusStreamGpuStatsV9C

if ctypes.sizeof(ctypes.c_void_p) == 8:
    assert NexusStreamGpuHooksV7C.q4_k_gemv_m1_v2_gpu.offset == 0
    assert NexusStreamGpuHooksV7C.soa_gemm_prefill_v2_gpu.offset == 8
    assert NexusStreamGpuHooksV7C.deltanet_chunk_wy_gpu.offset == 16
    assert NexusStreamGpuHooksV7C.tree_spec_attend_gpu.offset == 24
    assert NexusStreamGpuHooksV7C.flash_mla_decode_fp4_gpu.offset == 32
    assert NexusStreamGpuHooksV7C.lora_delta_add_gpu.offset == 40
    assert ctypes.sizeof(NexusStreamGpuHooksV7C) == 48, "NexusStreamGpuHooksV7C must be 48 B"
assert NexusStreamGpuStatsV9C.v8.offset == 0, "NexusStreamGpuStatsV9C.v8 must be at offset 0"
assert NexusStreamGpuStatsV9C.q8k_prefill_calls.offset == 552, "q8k_prefill_calls must be at offset 552"
assert NexusStreamGpuStatsV9C.self_draft_pauses.offset == 640, "self_draft_pauses must be at offset 640"
assert ctypes.sizeof(NexusStreamGpuStatsV9C) == 648, "NexusStreamGpuStatsV9C must be 648 B"

_STREAM_GPU_STATS_V9_EXT_FIELDS: tuple[str, ...] = tuple(
    name for name, _ctype in NexusStreamGpuStatsV9C._fields_ if name != "v8"
)


def _stream_gpu_stats_v9_to_dict(
    st: Optional[NexusStreamGpuStatsV9C] = None,
    *,
    v8_base: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if st is None:
        out: dict[str, Any] = dict(v8_base) if v8_base is not None else _stream_gpu_stats_v8_to_dict(None)
        for name in _STREAM_GPU_STATS_V9_EXT_FIELDS:
            out[name] = 0
        return out
    out = dict(_stream_gpu_stats_v8_to_dict(st.v8))
    for name in _STREAM_GPU_STATS_V9_EXT_FIELDS:
        out[name] = int(getattr(st, name))
    return out


def make_stream_gpu_hooks_v7(
    cloud_handle_or_lib: Any = None,
    *,
    q4_k_gemv_m1_v2_gpu: Any = None,
    soa_gemm_prefill_v2_gpu: Any = None,
    deltanet_chunk_wy_gpu: Any = None,
    tree_spec_attend_gpu: Any = None,
    flash_mla_decode_fp4_gpu: Any = None,
    lora_delta_add_gpu: Any = None,
) -> Optional[NexusStreamGpuHooksV7C]:
    """Build a `NexusStreamGpuHooksV7C` struct from a cloud handle, CDLL, or explicit callbacks."""
    lib: Any = None
    owner: Any = None
    if cloud_handle_or_lib is not None:
        if hasattr(cloud_handle_or_lib, "_lib"):
            lib = getattr(cloud_handle_or_lib, "_lib")
            owner = cloud_handle_or_lib
        else:
            lib = cloud_handle_or_lib
            owner = cloud_handle_or_lib
    elif all(
        x is None
        for x in (
            q4_k_gemv_m1_v2_gpu,
            soa_gemm_prefill_v2_gpu,
            deltanet_chunk_wy_gpu,
            tree_spec_attend_gpu,
            flash_mla_decode_fp4_gpu,
            lora_delta_add_gpu,
        )
    ):
        lib = _get_cloud_lib()
        owner = lib

    def _resolve(override: Any, sym_name: str) -> int:
        if override is not None:
            return _fn_ptr_addr(override)
        if lib is None:
            return 0
        sym = getattr(lib, sym_name, None)
        return _fn_ptr_addr(sym) if sym is not None else 0

    addrs = {
        "q4_k_gemv_m1_v2_gpu": _resolve(q4_k_gemv_m1_v2_gpu, "nexus_cloud_q4_k_gemv_m1_v2_gpu"),
        "soa_gemm_prefill_v2_gpu": _resolve(soa_gemm_prefill_v2_gpu, "nexus_cloud_soa_gemm_prefill_v2_gpu"),
        "deltanet_chunk_wy_gpu": _resolve(deltanet_chunk_wy_gpu, "nexus_cloud_deltanet_chunk_wy_gpu"),
        "tree_spec_attend_gpu": _resolve(tree_spec_attend_gpu, "nexus_cloud_tree_spec_attend_gpu"),
        "flash_mla_decode_fp4_gpu": _resolve(flash_mla_decode_fp4_gpu, "nexus_cloud_flash_mla_decode_fp4_gpu"),
        "lora_delta_add_gpu": _resolve(lora_delta_add_gpu, "nexus_cloud_lora_delta_add_gpu"),
    }
    if not any(addrs.values()):
        return None
    hooks = NexusStreamGpuHooksV7C(
        q4_k_gemv_m1_v2_gpu=ctypes.c_void_p(addrs["q4_k_gemv_m1_v2_gpu"]),
        soa_gemm_prefill_v2_gpu=ctypes.c_void_p(addrs["soa_gemm_prefill_v2_gpu"]),
        deltanet_chunk_wy_gpu=ctypes.c_void_p(addrs["deltanet_chunk_wy_gpu"]),
        tree_spec_attend_gpu=ctypes.c_void_p(addrs["tree_spec_attend_gpu"]),
        flash_mla_decode_fp4_gpu=ctypes.c_void_p(addrs["flash_mla_decode_fp4_gpu"]),
        lora_delta_add_gpu=ctypes.c_void_p(addrs["lora_delta_add_gpu"]),
    )
    hooks._owner = owner  # type: ignore[attr-defined]
    hooks._keepalive = (  # type: ignore[attr-defined]
        q4_k_gemv_m1_v2_gpu,
        soa_gemm_prefill_v2_gpu,
        deltanet_chunk_wy_gpu,
        tree_spec_attend_gpu,
        flash_mla_decode_fp4_gpu,
        lora_delta_add_gpu,
    )
    return hooks


class NativeVisionMmproj:
    """Native C++20 multimodal vision projector (`mmproj`) wrapper with CPU/GPU placement."""

    _MODE_MAP: dict[str, int] = {"cpu": 0, "gpu": 1, "auto": 2}

    def __init__(self, handle: int, lib: ctypes.CDLL, path: str = "") -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self.path: str = str(path)
        self._fn_destroy = _cfunc(lib, "nexus_vision_mmproj_destroy", None, ctypes.c_void_p)
        self._fn_encode = _cfunc(
            lib,
            "nexus_vision_mmproj_encode_rgb_f32",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        )
        self._fn_stats = _cfunc(
            lib,
            "nexus_vision_mmproj_get_stats",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusVisionMmprojStatsC),
        )

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        vision_mode: str | int = "cpu",
        vram_budget_bytes: int = 0,
    ) -> "NativeVisionMmproj":
        lib = _get_core_lib()
        if lib is None:
            raise RuntimeError("nexus_core library is unavailable for NativeVisionMmproj")
        fn_open = _cfunc(
            lib,
            "nexus_vision_mmproj_open",
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint64,
        )
        if fn_open is None:
            raise RuntimeError("nexus_vision_mmproj_open is unavailable in loaded core library")
        if isinstance(vision_mode, str):
            mode_id = cls._MODE_MAP.get(vision_mode.strip().lower(), 0)
        else:
            mode_id = int(vision_mode)
        path_s = os.fspath(path)
        h = fn_open(
            path_s.encode("utf-8"),
            ctypes.c_uint32(mode_id),
            ctypes.c_uint64(max(0, int(vram_budget_bytes))),
        )
        if not h:
            raise RuntimeError(f"nexus_vision_mmproj_open failed for {path_s!r}")
        return cls(int(h), lib, path=path_s)

    def encode_rgb_f32(
        self,
        rgb_f32: Any,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Encode an HxWx3 float32 RGB image into projected multimodal embedding tokens."""
        if not self._handle:
            raise RuntimeError("NativeVisionMmproj is closed")
        if self._fn_encode is None:
            raise RuntimeError("nexus_vision_mmproj_encode_rgb_f32 is unavailable")
        arr = np.ascontiguousarray(rgb_f32, dtype=np.float32)
        st = self.stats()
        proj_dim = max(1, int(st.get("proj_hidden_dim") or st.get("hidden_dim") or 1))
        patch = max(1, int(st.get("patch_size") or 14))
        est_tokens = max(1, ((int(height) + patch - 1) // patch) * ((int(width) + patch - 1) // patch))
        cap_elems = est_tokens * proj_dim
        out = np.empty(cap_elems, dtype=np.float32)
        out_tokens = ctypes.c_uint32(0)
        rc = int(
            self._fn_encode(
                ctypes.c_void_p(self._handle),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(int(width)),
                ctypes.c_uint32(int(height)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(cap_elems),
                ctypes.byref(out_tokens),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_vision_mmproj_encode_rgb_f32 failed rc={rc}")
        n_tok = int(out_tokens.value)
        if n_tok <= 0:
            return np.empty((0, proj_dim), dtype=np.float32)
        return out[: n_tok * proj_dim].reshape(n_tok, proj_dim).copy()

    def stats(self) -> dict[str, Any]:
        """Return `NexusVisionMmprojStatsC` fields as a dictionary."""
        if not self._handle or self._fn_stats is None:
            return {
                "loaded": 0,
                "vision_mode": 0,
                "hidden_dim": 0,
                "patch_size": 0,
                "num_layers": 0,
                "proj_hidden_dim": 0,
                "ram_bytes_used": 0,
                "vram_bytes_used": 0,
                "encode_calls": 0,
                "total_tokens_emitted": 0,
            }
        st = NexusVisionMmprojStatsC()
        rc = int(self._fn_stats(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_vision_mmproj_get_stats failed rc={rc}")
        return {name: int(getattr(st, name)) for name, _ct in NexusVisionMmprojStatsC._fields_}

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> "NativeVisionMmproj":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NexusStreamingStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusStreamingStats` (v51.0 INFINITY)."""

    _fields_ = [
        ("num_layers", ctypes.c_uint32),
        ("pinned_layers", ctypes.c_uint32),
        ("streamed_layers", ctypes.c_uint32),
        ("cur_pos", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("total_model_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_bytes_peak", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("disk_reads", ctypes.c_uint64),
        ("verify_waves", ctypes.c_uint64),
        ("draft_proposed", ctypes.c_uint64),
        ("draft_accepted", ctypes.c_uint64),
        ("tokens_emitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
    ]


class NexusMoeDiskLayerDescC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeDiskLayerDesc` (v51.0 INFINITY)."""

    _fields_ = [
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("shared_inter_dim", ctypes.c_uint32),
        ("norm_topk_prob", ctypes.c_int32),
        ("use_sigmoid_router", ctypes.c_int32),
        ("fused_gate_up", ctypes.c_int32),
        ("routed_scaling_factor", ctypes.c_float),
        ("w_router", _NexusWeightViewC),
        ("router_bias_or_null", ctypes.c_void_p),
        ("gate_shard_idx", ctypes.c_uint32),
        ("gate_qtype", ctypes.c_int32),
        ("gate_base_offset", ctypes.c_uint64),
        ("gate_expert_stride_bytes", ctypes.c_uint64),
        ("up_shard_idx", ctypes.c_uint32),
        ("up_qtype", ctypes.c_int32),
        ("up_base_offset", ctypes.c_uint64),
        ("up_expert_stride_bytes", ctypes.c_uint64),
        ("down_shard_idx", ctypes.c_uint32),
        ("down_qtype", ctypes.c_int32),
        ("down_base_offset", ctypes.c_uint64),
        ("down_expert_stride_bytes", ctypes.c_uint64),
        ("w_sh_gate", _NexusWeightViewC),
        ("w_sh_up", _NexusWeightViewC),
        ("w_sh_down", _NexusWeightViewC),
    ]


class NexusMoeDiskStatsC(ctypes.Structure):
    """Exact ABI mirror of C `NexusMoeDiskStats` (v51.0 INFINITY)."""

    _fields_ = [
        ("ram_budget_bytes", ctypes.c_uint64),
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_bytes_peak", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("full_layer_equiv_bytes", ctypes.c_uint64),
        ("expert_hits", ctypes.c_uint64),
        ("expert_misses", ctypes.c_uint64),
        ("expert_evictions", ctypes.c_uint64),
        ("coalesced_reads", ctypes.c_uint64),
    ]


def _streaming_stats_to_dict(st: NexusStreamingStatsC) -> dict[str, Any]:
    return {
        "num_layers": int(st.num_layers),
        "pinned_layers": int(st.pinned_layers),
        "streamed_layers": int(st.streamed_layers),
        "cur_pos": int(st.cur_pos),
        "vocab_size": int(st.vocab_size),
        "hidden_dim": int(st.hidden_dim),
        "total_model_bytes": int(st.total_model_bytes),
        "ram_budget_bytes": int(st.ram_budget_bytes),
        "ram_bytes_current": int(st.ram_bytes_current),
        "ram_bytes_peak": int(st.ram_bytes_peak),
        "disk_bytes_read": int(st.disk_bytes_read),
        "disk_reads": int(st.disk_reads),
        "verify_waves": int(st.verify_waves),
        "draft_proposed": int(st.draft_proposed),
        "draft_accepted": int(st.draft_accepted),
        "tokens_emitted": int(st.tokens_emitted),
        "prefetch_hits": int(st.prefetch_hits),
        "cache_hits": int(st.cache_hits),
    }


def _moe_disk_stats_to_dict(st: NexusMoeDiskStatsC) -> dict[str, Any]:
    return {
        "ram_budget_bytes": int(st.ram_budget_bytes),
        "ram_bytes_current": int(st.ram_bytes_current),
        "ram_bytes_peak": int(st.ram_bytes_peak),
        "disk_bytes_read": int(st.disk_bytes_read),
        "full_layer_equiv_bytes": int(st.full_layer_equiv_bytes),
        "expert_hits": int(st.expert_hits),
        "expert_misses": int(st.expert_misses),
        "expert_evictions": int(st.expert_evictions),
        "coalesced_reads": int(st.coalesced_reads),
    }


def _build_moe_disk_layer_desc_c(
    spec: Mapping[str, Any] | NexusMoeDiskLayerDescC,
    keepalive: list[Any],
) -> NexusMoeDiskLayerDescC:
    if isinstance(spec, NexusMoeDiskLayerDescC):
        return spec
    return NexusMoeDiskLayerDescC(
        num_experts=int(spec["num_experts"]),
        top_k=int(spec["top_k"]),
        hidden_dim=int(spec["hidden_dim"]),
        inter_dim=int(spec["inter_dim"]),
        shared_inter_dim=int(spec.get("shared_inter_dim", 0)),
        norm_topk_prob=1 if spec.get("norm_topk_prob", True) else 0,
        use_sigmoid_router=1 if spec.get("use_sigmoid_router", False) else 0,
        fused_gate_up=1 if spec.get("fused_gate_up", False) else 0,
        routed_scaling_factor=float(spec.get("routed_scaling_factor", 1.0)),
        w_router=_build_weight_view_c(spec["w_router"], keepalive),
        router_bias_or_null=_keep_f32_ptr(spec.get("router_bias"), keepalive),
        gate_shard_idx=int(spec.get("gate_shard_idx", 0)),
        gate_qtype=int(spec.get("gate_qtype", 0)),
        gate_base_offset=int(spec.get("gate_base_offset", 0)),
        gate_expert_stride_bytes=int(spec.get("gate_expert_stride_bytes", 0)),
        up_shard_idx=int(spec.get("up_shard_idx", 0)),
        up_qtype=int(spec.get("up_qtype", 0)),
        up_base_offset=int(spec.get("up_base_offset", 0)),
        up_expert_stride_bytes=int(spec.get("up_expert_stride_bytes", 0)),
        down_shard_idx=int(spec.get("down_shard_idx", 0)),
        down_qtype=int(spec.get("down_qtype", 0)),
        down_base_offset=int(spec.get("down_base_offset", 0)),
        down_expert_stride_bytes=int(spec.get("down_expert_stride_bytes", 0)),
        w_sh_gate=_build_weight_view_c(spec.get("w_sh_gate"), keepalive),
        w_sh_up=_build_weight_view_c(spec.get("w_sh_up"), keepalive),
        w_sh_down=_build_weight_view_c(spec.get("w_sh_down"), keepalive),
    )


class NexusCancelledError(RuntimeError):
    """Raised when a native streaming runtime call is aborted via set_cancel(1) (rc=-2)."""


class NativeStreamingRuntime:
    """Bounded-RAM C++20 sharded GGUF streaming runtime (`NexusStreamingRuntime`)."""

    def __init__(
        self,
        handle: int,
        lib: ctypes.CDLL,
        vocab_size: int = 0,
        hidden_dim: int = 0,
    ) -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self._vocab_size: int = int(vocab_size)
        self._hidden_dim: int = int(hidden_dim)
        self._attached_hooks: Optional[NexusStreamGpuHooksC] = None
        self._attached_hooks_v2: Optional[NexusStreamGpuHooksV2C] = None
        self._attached_hooks_v3: Optional[NexusStreamGpuHooksV3C] = None
        self._attached_hooks_v4: Optional[NexusStreamGpuHooksV4C] = None
        self._attached_hooks_v5: Optional[NexusStreamGpuHooksV5C] = None
        self._attached_hooks_v6: Optional[NexusStreamGpuHooksV6C] = None
        self._attached_hooks_v7: Optional[NexusStreamGpuHooksV7C] = None
        self._attached_cloud: Any = None
        self._fn_destroy = _cfunc(lib, "nexus_streaming_runtime_destroy", None, ctypes.c_void_p)
        self._fn_reset = _cfunc(lib, "nexus_streaming_runtime_reset", None, ctypes.c_void_p)
        self._fn_stats = _cfunc(
            lib,
            "nexus_streaming_runtime_get_stats",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusStreamingStatsC),
        )
        self._fn_forward = _cfunc(
            lib,
            "nexus_streaming_runtime_forward_f32",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
        )
        self._fn_generate_wave = _cfunc(
            lib,
            "nexus_streaming_runtime_generate_wave",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_NexusGenerateParamsC),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        )
        self._fn_attach_gpu = _cfunc(
            lib,
            "nexus_streaming_runtime_attach_gpu",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusStreamGpuHooksC),
        )
        self._fn_get_gpu_stats = _cfunc(
            lib,
            "nexus_streaming_runtime_get_gpu_stats",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        )
        # v53.0 HYPERION optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v2 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v2",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksV2C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v2", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v2 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v2",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV2C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v2", None) is not None
            else None
        )
        self._fn_forward_last = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_forward_last_f32",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_forward_last_f32", None) is not None
            else None
        )
        self._fn_prefill_chunk = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_prefill_chunk_f32",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_prefill_chunk_f32", None) is not None
            else None
        )
        self._fn_embed_tokens = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_embed_tokens_f32",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_embed_tokens_f32", None) is not None
            else None
        )
        self._fn_forward_embeds_last = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_forward_embeds_last_f32",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_forward_embeds_last_f32", None) is not None
            else None
        )
        self._fn_save_state_file = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_save_state_file",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
            )
            if getattr(lib, "nexus_streaming_runtime_save_state_file", None) is not None
            else None
        )
        self._fn_load_state_file = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_load_state_file",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
            )
            if getattr(lib, "nexus_streaming_runtime_load_state_file", None) is not None
            else None
        )
        self._fn_save_state_mem = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_save_state_mem",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
            )
            if getattr(lib, "nexus_streaming_runtime_save_state_mem", None) is not None
            else None
        )
        self._fn_load_state_mem = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_load_state_mem",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
            )
            if getattr(lib, "nexus_streaming_runtime_load_state_mem", None) is not None
            else None
        )
        self._fn_rewind_to_pos = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_rewind_to_pos",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_uint32,
            )
            if getattr(lib, "nexus_streaming_runtime_rewind_to_pos", None) is not None
            else None
        )
        self._fn_set_cancel = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_set_cancel",
                None,
                ctypes.c_void_p,
                ctypes.c_int32,
            )
            if getattr(lib, "nexus_streaming_runtime_set_cancel", None) is not None
            else None
        )
        # v54.0 AETHER optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v3 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v3",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksV3C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v3", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v3 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v3",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV3C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v3", None) is not None
            else None
        )
        # v55.0 TITAN optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_get_gpu_stats_v4 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v4",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV4C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v4", None) is not None
            else None
        )
        # v56.0 OLYMPUS optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_get_gpu_stats_v5 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v5",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV5C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v5", None) is not None
            else None
        )
        # v57.0 HYPERBUS optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v4 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v4",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksC),
                ctypes.POINTER(NexusStreamGpuHooksV2C),
                ctypes.POINTER(NexusStreamGpuHooksV3C),
                ctypes.POINTER(NexusStreamGpuHooksV4C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v4", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v6 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v6",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV6C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v6", None) is not None
            else None
        )
        # v58.0 SUPERNOVA optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v5 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v5",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksC),
                ctypes.POINTER(NexusStreamGpuHooksV2C),
                ctypes.POINTER(NexusStreamGpuHooksV3C),
                ctypes.POINTER(NexusStreamGpuHooksV4C),
                ctypes.POINTER(NexusStreamGpuHooksV5C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v5", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v7 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v7",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV7C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v7", None) is not None
            else None
        )
        # v59.0 FRONTIER optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v6 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v6",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksC),
                ctypes.POINTER(NexusStreamGpuHooksV2C),
                ctypes.POINTER(NexusStreamGpuHooksV3C),
                ctypes.POINTER(NexusStreamGpuHooksV4C),
                ctypes.POINTER(NexusStreamGpuHooksV5C),
                ctypes.POINTER(NexusStreamGpuHooksV6C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v6", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v8 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v8",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV8C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v8", None) is not None
            else None
        )
        self._fn_load_expert_profile = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_load_expert_profile",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
            )
            if getattr(lib, "nexus_streaming_runtime_load_expert_profile", None) is not None
            else None
        )
        self._fn_save_expert_profile = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_save_expert_profile",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
            )
            if getattr(lib, "nexus_streaming_runtime_save_expert_profile", None) is not None
            else None
        )
        self._fn_attach_companion_draft = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_companion_draft",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_float,
            )
            if getattr(lib, "nexus_streaming_runtime_attach_companion_draft", None) is not None
            else None
        )
        self._fn_attach_engram_source = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_engram_source",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
            )
            if getattr(lib, "nexus_streaming_runtime_attach_engram_source", None) is not None
            else None
        )
        self._fn_extract_embedding = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_extract_embedding_f32",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_extract_embedding_f32", None) is not None
            else None
        )
        # v60.0 ABSOLUTE optional C-ABI bindings (degrade cleanly on older DLLs)
        self._fn_attach_gpu_v7 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_gpu_v7",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuHooksC),
                ctypes.POINTER(NexusStreamGpuHooksV2C),
                ctypes.POINTER(NexusStreamGpuHooksV3C),
                ctypes.POINTER(NexusStreamGpuHooksV4C),
                ctypes.POINTER(NexusStreamGpuHooksV5C),
                ctypes.POINTER(NexusStreamGpuHooksV6C),
                ctypes.POINTER(NexusStreamGpuHooksV7C),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_gpu_v7", None) is not None
            else None
        )
        self._fn_get_gpu_stats_v9 = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_get_gpu_stats_v9",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(NexusStreamGpuStatsV9C),
            )
            if getattr(lib, "nexus_streaming_runtime_get_gpu_stats_v9", None) is not None
            else None
        )
        self._fn_attach_lora = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_attach_lora",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            )
            if getattr(lib, "nexus_streaming_runtime_attach_lora", None) is not None
            else None
        )
        self._fn_detach_lora = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_detach_lora",
                ctypes.c_int32,
                ctypes.c_void_p,
            )
            if getattr(lib, "nexus_streaming_runtime_detach_lora", None) is not None
            else None
        )
        self._fn_checkpoint_prefix = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_checkpoint_prefix",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            )
            if getattr(lib, "nexus_streaming_runtime_checkpoint_prefix", None) is not None
            else None
        )
        self._fn_resume_prefix = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_resume_prefix",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_uint32),
            )
            if getattr(lib, "nexus_streaming_runtime_resume_prefix", None) is not None
            else None
        )
        self._fn_set_tree_spec_config = (
            _cfunc(
                lib,
                "nexus_streaming_runtime_set_tree_spec_config",
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_float,
            )
            if getattr(lib, "nexus_streaming_runtime_set_tree_spec_config", None) is not None
            else None
        )

    @property
    def has_gpu_v7_hooks(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_attach_gpu_v7`."""
        return self._fn_attach_gpu_v7 is not None

    @property
    def has_gpu_v9(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v9`."""
        return self._fn_get_gpu_stats_v9 is not None

    @property
    def has_gpu_v3(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_attach_gpu_v3`."""
        return self._fn_attach_gpu_v3 is not None

    @property
    def has_gpu_v4(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v4`."""
        return self._fn_get_gpu_stats_v4 is not None

    @property
    def has_gpu_v5(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v5`."""
        return self._fn_get_gpu_stats_v5 is not None

    @property
    def has_gpu_v4_hooks(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_attach_gpu_v4`."""
        return self._fn_attach_gpu_v4 is not None

    @property
    def has_gpu_v6(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v6`."""
        return self._fn_get_gpu_stats_v6 is not None

    @property
    def has_gpu_v5_hooks(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_attach_gpu_v5`."""
        return self._fn_attach_gpu_v5 is not None

    @property
    def has_gpu_v7(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v7`."""
        return self._fn_get_gpu_stats_v7 is not None

    @property
    def has_gpu_v6_hooks(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_attach_gpu_v6`."""
        return self._fn_attach_gpu_v6 is not None

    @property
    def has_gpu_v8(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_get_gpu_stats_v8`."""
        return self._fn_get_gpu_stats_v8 is not None

    @property
    def has_extract_embedding(self) -> bool:
        """True if the loaded core library exports `nexus_streaming_runtime_extract_embedding_f32`."""
        return self._fn_extract_embedding is not None

    @classmethod
    def open_gguf(
        cls,
        path: str | os.PathLike[str],
        *,
        max_seq_len: int = 4096,
        ring_slots: int = 2,
        kv_mode: int = NEXUS_RT_KV_DISK_PAGED,
        kv_codec_mode: int = 0,
        ram_budget_bytes: int = 0,
        kv_ram_cache_bytes: int = 0,
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        pinned_hot_layers: int = 0,
        head_tile_rows: int = 0,
        enable_ngram_draft: bool = True,
    ) -> "NativeStreamingRuntime":
        lib = _get_core_lib()
        fn_open = _cfunc(
            lib,
            "nexus_streaming_runtime_open_gguf",
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(NexusStreamingConfigC),
        )
        if lib is None or fn_open is None:
            raise RuntimeError("nexus_streaming_runtime_open_gguf is unavailable")
        kv_dir_bytes = os.fspath(kv_disk_dir).encode("utf-8") if kv_disk_dir is not None else None
        cfg = NexusStreamingConfigC(
            max_seq_len=max(1, int(max_seq_len)),
            ring_slots=max(1, int(ring_slots)),
            kv_mode=int(kv_mode),
            kv_codec_mode=int(kv_codec_mode),
            ram_budget_bytes=max(0, int(ram_budget_bytes)),
            kv_ram_cache_bytes=max(0, int(kv_ram_cache_bytes)),
            kv_disk_dir_utf8=kv_dir_bytes,
            pinned_hot_layers=max(0, int(pinned_hot_layers)),
            head_tile_rows=max(0, int(head_tile_rows)),
            enable_ngram_draft=1 if enable_ngram_draft else 0,
            reserved=0,
        )
        h = fn_open(os.fspath(path).encode("utf-8"), ctypes.byref(cfg))
        if not h:
            raise RuntimeError(f"nexus_streaming_runtime_open_gguf failed for {path!r}")
        rt = cls(int(h), lib)
        try:
            st = rt.get_stats()
            rt._vocab_size = int(st["vocab_size"])
            rt._hidden_dim = int(st["hidden_dim"])
        except Exception:
            pass
        return rt

    @classmethod
    def open_safetensors(
        cls,
        path: str | os.PathLike[str],
        cfg: Optional[NexusStreamingConfigC] = None,
        *,
        max_seq_len: int = 4096,
        ring_slots: int = 2,
        kv_mode: int = NEXUS_RT_KV_DISK_PAGED,
        kv_codec_mode: int = 0,
        ram_budget_bytes: int = 0,
        kv_ram_cache_bytes: int = 0,
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        pinned_hot_layers: int = 0,
        head_tile_rows: int = 0,
        enable_ngram_draft: bool = True,
    ) -> "NativeStreamingRuntime":
        """Open a `.safetensors` file, `.safetensors.index.json`, or HF directory natively."""
        lib = _get_core_lib()
        fn_open = _cfunc(
            lib,
            "nexus_streaming_runtime_open_safetensors",
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(NexusStreamingConfigC),
        )
        if lib is None or fn_open is None:
            raise RuntimeError("nexus_streaming_runtime_open_safetensors is unavailable")
        kv_dir_bytes: Optional[bytes] = None
        if cfg is not None:
            if not isinstance(cfg, NexusStreamingConfigC):
                raise TypeError(f"Expected NexusStreamingConfigC or None, got {type(cfg).__name__}")
            c_cfg = cfg
        else:
            kv_dir_bytes = os.fspath(kv_disk_dir).encode("utf-8") if kv_disk_dir is not None else None
            c_cfg = NexusStreamingConfigC(
                max_seq_len=max(1, int(max_seq_len)),
                ring_slots=max(1, int(ring_slots)),
                kv_mode=int(kv_mode),
                kv_codec_mode=int(kv_codec_mode),
                ram_budget_bytes=max(0, int(ram_budget_bytes)),
                kv_ram_cache_bytes=max(0, int(kv_ram_cache_bytes)),
                kv_disk_dir_utf8=kv_dir_bytes,
                pinned_hot_layers=max(0, int(pinned_hot_layers)),
                head_tile_rows=max(0, int(head_tile_rows)),
                enable_ngram_draft=1 if enable_ngram_draft else 0,
                reserved=0,
            )
        h = fn_open(os.fspath(path).encode("utf-8"), ctypes.byref(c_cfg))
        if not h:
            raise RuntimeError(f"nexus_streaming_runtime_open_safetensors failed for {path!r}")
        rt = cls(int(h), lib)
        try:
            st = rt.get_stats()
            rt._vocab_size = int(st["vocab_size"])
            rt._hidden_dim = int(st["hidden_dim"])
        except Exception:
            pass
        return rt

    def attach_gpu(
        self,
        hooks_or_none: Optional[NexusStreamGpuHooksC],
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach GPU offload hooks. Retains hook and cloud owner references until detach/close."""
        if not self._handle or self._fn_attach_gpu is None:
            raise RuntimeError("NativeStreamingRuntime is closed or attach_gpu is unavailable")
        prev_hooks = self._attached_hooks
        prev_hooks_v2 = self._attached_hooks_v2
        prev_hooks_v3 = self._attached_hooks_v3
        prev_cloud = self._attached_cloud
        try:
            if hooks_or_none is None:
                rc = int(self._fn_attach_gpu(ctypes.c_void_p(self._handle), None))
                if rc != 0:
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu(detach) failed rc={rc}")
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                return rc
            if not isinstance(hooks_or_none, NexusStreamGpuHooksC):
                raise TypeError(f"Expected NexusStreamGpuHooksC or None, got {type(hooks_or_none).__name__}")
            rc = int(self._fn_attach_gpu(ctypes.c_void_p(self._handle), ctypes.byref(hooks_or_none)))
            if rc != 0:
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                raise RuntimeError(f"nexus_streaming_runtime_attach_gpu failed rc={rc}")
            self._attached_hooks = hooks_or_none
            self._attached_hooks_v2 = None
            self._attached_hooks_v3 = None
            self._attached_cloud = cloud_owner if cloud_owner is not None else getattr(hooks_or_none, "_owner", None)
            return rc
        finally:
            del prev_hooks, prev_hooks_v2, prev_hooks_v3, prev_cloud

    def get_gpu_stats(self) -> dict[str, int]:
        """Query attached GPU offload counters."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats is None:
            return {"vram_layers": 0, "vram_bytes_used": 0, "gpu_calls": 0, "cpu_calls": 0}
        vram_layers = ctypes.c_uint64(0)
        vram_bytes_used = ctypes.c_uint64(0)
        gpu_calls = ctypes.c_uint64(0)
        cpu_calls = ctypes.c_uint64(0)
        rc = int(
            self._fn_get_gpu_stats(
                ctypes.c_void_p(self._handle),
                ctypes.byref(vram_layers),
                ctypes.byref(vram_bytes_used),
                ctypes.byref(gpu_calls),
                ctypes.byref(cpu_calls),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats failed rc={rc}")
        return {
            "vram_layers": int(vram_layers.value),
            "vram_bytes_used": int(vram_bytes_used.value),
            "gpu_calls": int(gpu_calls.value),
            "cpu_calls": int(cpu_calls.value),
        }

    def attach_gpu_v2(
        self,
        hooks_or_none: Optional[NexusStreamGpuHooksV2C],
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v53.0 fused GPU V2 offload hooks."""
        if not self._handle or self._fn_attach_gpu_v2 is None:
            raise RuntimeError("NativeStreamingRuntime is closed or attach_gpu_v2 is unavailable")
        prev_hooks = self._attached_hooks
        prev_hooks_v2 = self._attached_hooks_v2
        prev_hooks_v3 = self._attached_hooks_v3
        prev_cloud = self._attached_cloud
        try:
            if hooks_or_none is None:
                rc = int(self._fn_attach_gpu_v2(ctypes.c_void_p(self._handle), None))
                if rc != 0:
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v2(detach) failed rc={rc}")
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                return rc
            if not isinstance(hooks_or_none, NexusStreamGpuHooksV2C):
                raise TypeError(f"Expected NexusStreamGpuHooksV2C or None, got {type(hooks_or_none).__name__}")
            rc = int(self._fn_attach_gpu_v2(ctypes.c_void_p(self._handle), ctypes.byref(hooks_or_none)))
            if rc != 0:
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v2 failed rc={rc}")
            self._attached_hooks = None
            self._attached_hooks_v2 = hooks_or_none
            self._attached_hooks_v3 = None
            self._attached_cloud = cloud_owner if cloud_owner is not None else getattr(hooks_or_none, "_owner", None)
            return rc
        finally:
            del prev_hooks, prev_hooks_v2, prev_hooks_v3, prev_cloud

    def get_gpu_stats_v2(self) -> dict[str, int]:
        """Query all 14 v53.0 GPU V2 offload counters."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v2 is None:
            return _stream_gpu_stats_v2_to_dict(None)
        st = NexusStreamGpuStatsV2C()
        rc = int(self._fn_get_gpu_stats_v2(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v2 failed rc={rc}")
        return _stream_gpu_stats_v2_to_dict(st)

    def attach_gpu_v3(
        self,
        hooks_or_none: Optional[NexusStreamGpuHooksV3C],
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v54.0 full-graph resident GPU V3 offload hooks."""
        if not self._handle or self._fn_attach_gpu_v3 is None:
            raise RuntimeError("NativeStreamingRuntime is closed or attach_gpu_v3 is unavailable")
        prev_hooks = self._attached_hooks
        prev_hooks_v2 = self._attached_hooks_v2
        prev_hooks_v3 = self._attached_hooks_v3
        prev_cloud = self._attached_cloud
        try:
            if hooks_or_none is None:
                rc = int(self._fn_attach_gpu_v3(ctypes.c_void_p(self._handle), None))
                if rc != 0:
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v3(detach) failed rc={rc}")
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                return rc
            if not isinstance(hooks_or_none, NexusStreamGpuHooksV3C):
                raise TypeError(f"Expected NexusStreamGpuHooksV3C or None, got {type(hooks_or_none).__name__}")
            rc = int(self._fn_attach_gpu_v3(ctypes.c_void_p(self._handle), ctypes.byref(hooks_or_none)))
            if rc != 0:
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_cloud = None
                raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v3 failed rc={rc}")
            self._attached_hooks = None
            self._attached_hooks_v2 = None
            self._attached_hooks_v3 = hooks_or_none
            self._attached_cloud = cloud_owner if cloud_owner is not None else getattr(hooks_or_none, "_owner", None)
            return rc
        finally:
            del prev_hooks, prev_hooks_v2, prev_hooks_v3, prev_cloud

    def get_gpu_stats_v3(self) -> dict[str, int]:
        """Query all 24 v54.0 GPU V3 offload counters (14 V2 + 10 V3 extensions)."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v3 is None:
            v2_base = self.get_gpu_stats_v2() if self._fn_get_gpu_stats_v2 is not None else None
            return _stream_gpu_stats_v3_to_dict(None, v2_base=v2_base)
        st = NexusStreamGpuStatsV3C()
        rc = int(self._fn_get_gpu_stats_v3(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v3 failed rc={rc}")
        return _stream_gpu_stats_v3_to_dict(st)

    def get_gpu_stats_v4(self) -> dict[str, int]:
        """Query all v55.0 GPU V4 offload & multi-bus/MTP counters (24 V3 + 7 V4 extensions)."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v4 is None:
            v3_base = self.get_gpu_stats_v3()
            return _stream_gpu_stats_v4_to_dict(None, v3_base=v3_base)
        st = NexusStreamGpuStatsV4C()
        rc = int(self._fn_get_gpu_stats_v4(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v4 failed rc={rc}")
        return _stream_gpu_stats_v4_to_dict(st)

    def get_gpu_stats_v5(self) -> dict[str, Any]:
        """Query all v56.0 GPU V5 offload & dual-bus/batched-argmax/sparse-FFN counters."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v5 is None:
            v4_base = self.get_gpu_stats_v4()
            return _stream_gpu_stats_v5_to_dict(None, v4_base=v4_base)
        st = NexusStreamGpuStatsV5C()
        rc = int(self._fn_get_gpu_stats_v5(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v5 failed rc={rc}")
        return _stream_gpu_stats_v5_to_dict(st)

    def attach_gpu_v4(
        self,
        base_hooks: Optional[NexusStreamGpuHooksC] = None,
        v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
        v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
        v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v57.0 HYPERBUS GPU V4 hooks, falling back cleanly on older DLLs."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        # Derive embedded prefixes when caller provides only a higher-tier hook struct.
        eff_v3 = v3_hooks
        eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
        eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
        detaching = eff_base is None and eff_v2 is None and eff_v3 is None and v4_hooks is None
        prev_refs = (
            self._attached_hooks,
            self._attached_hooks_v2,
            self._attached_hooks_v3,
            self._attached_hooks_v4,
            self._attached_cloud,
        )
        try:
            if self._fn_attach_gpu_v4 is not None:
                if detaching:
                    rc = int(self._fn_attach_gpu_v4(ctypes.c_void_p(self._handle), None, None, None, None))
                    if rc != 0:
                        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v4(detach) failed rc={rc}")
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_cloud = None
                    return rc
                if eff_base is None:
                    raise ValueError("attach_gpu_v4 requires base_hooks (or v2_hooks/v3_hooks with embedded base)")
                rc = int(
                    self._fn_attach_gpu_v4(
                        ctypes.c_void_p(self._handle),
                        ctypes.byref(eff_base),
                        None if eff_v2 is None else ctypes.byref(eff_v2),
                        None if eff_v3 is None else ctypes.byref(eff_v3),
                        None if v4_hooks is None else ctypes.byref(v4_hooks),
                    )
                )
                if rc != 0:
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_cloud = None
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v4 failed rc={rc}")
                self._attached_hooks = eff_base
                self._attached_hooks_v2 = eff_v2
                self._attached_hooks_v3 = eff_v3
                self._attached_hooks_v4 = v4_hooks
                self._attached_cloud = (
                    cloud_owner
                    if cloud_owner is not None
                    else (
                        getattr(v4_hooks, "_owner", None)
                        or getattr(eff_v3, "_owner", None)
                        or getattr(eff_v2, "_owner", None)
                        or getattr(eff_base, "_owner", None)
                    )
                )
                return rc
            # Graceful fallback on older core DLLs lacking attach_gpu_v4.
            self._attached_hooks_v4 = None
            if detaching:
                if self._fn_attach_gpu_v3 is not None:
                    return self.attach_gpu_v3(None)
                if self._fn_attach_gpu_v2 is not None:
                    return self.attach_gpu_v2(None)
                if self._fn_attach_gpu is not None:
                    return self.attach_gpu(None)
                raise RuntimeError("No attach_gpu symbol available in loaded core library")
            if eff_v3 is not None and self._fn_attach_gpu_v3 is not None:
                return self.attach_gpu_v3(eff_v3, cloud_owner=cloud_owner)
            if eff_v2 is not None and self._fn_attach_gpu_v2 is not None:
                return self.attach_gpu_v2(eff_v2, cloud_owner=cloud_owner)
            if eff_base is not None and self._fn_attach_gpu is not None:
                return self.attach_gpu(eff_base, cloud_owner=cloud_owner)
            raise RuntimeError("attach_gpu_v4 and compatible fallback hooks are unavailable")
        finally:
            del prev_refs

    def get_gpu_stats_v6(self) -> dict[str, Any]:
        """Query all v57.0 GPU V6 telemetry counters with graceful V5..V1 fallback."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v6 is None:
            v5_base = self.get_gpu_stats_v5()
            return _stream_gpu_stats_v6_to_dict(None, v5_base=v5_base)
        st = NexusStreamGpuStatsV6C()
        rc = int(self._fn_get_gpu_stats_v6(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v6 failed rc={rc}")
        return _stream_gpu_stats_v6_to_dict(st)

    def attach_gpu_v5(
        self,
        base_hooks: Optional[NexusStreamGpuHooksC] = None,
        v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
        v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
        v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
        v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v58.0 SUPERNOVA GPU V5 hooks, falling back cleanly on older DLLs."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        eff_v3 = v3_hooks
        eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
        eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
        detaching = (
            eff_base is None
            and eff_v2 is None
            and eff_v3 is None
            and v4_hooks is None
            and v5_hooks is None
        )
        prev_refs = (
            self._attached_hooks,
            self._attached_hooks_v2,
            self._attached_hooks_v3,
            self._attached_hooks_v4,
            self._attached_hooks_v5,
            self._attached_cloud,
        )
        try:
            if self._fn_attach_gpu_v5 is not None:
                if detaching:
                    rc = int(
                        self._fn_attach_gpu_v5(
                            ctypes.c_void_p(self._handle), None, None, None, None, None
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v5(detach) failed rc={rc}")
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_cloud = None
                    return rc
                if eff_base is None:
                    raise ValueError("attach_gpu_v5 requires base_hooks (or v2_hooks/v3_hooks with embedded base)")
                rc = int(
                    self._fn_attach_gpu_v5(
                        ctypes.c_void_p(self._handle),
                        ctypes.byref(eff_base),
                        None if eff_v2 is None else ctypes.byref(eff_v2),
                        None if eff_v3 is None else ctypes.byref(eff_v3),
                        None if v4_hooks is None else ctypes.byref(v4_hooks),
                        None if v5_hooks is None else ctypes.byref(v5_hooks),
                    )
                )
                if rc != 0:
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_cloud = None
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v5 failed rc={rc}")
                self._attached_hooks = eff_base
                self._attached_hooks_v2 = eff_v2
                self._attached_hooks_v3 = eff_v3
                self._attached_hooks_v4 = v4_hooks
                self._attached_hooks_v5 = v5_hooks
                self._attached_cloud = (
                    cloud_owner
                    if cloud_owner is not None
                    else (
                        getattr(v5_hooks, "_owner", None)
                        or getattr(v4_hooks, "_owner", None)
                        or getattr(eff_v3, "_owner", None)
                        or getattr(eff_v2, "_owner", None)
                        or getattr(eff_base, "_owner", None)
                    )
                )
                return rc
            self._attached_hooks_v5 = None
            return self.attach_gpu_v4(
                eff_base, eff_v2, eff_v3, v4_hooks, cloud_owner=cloud_owner
            )
        finally:
            del prev_refs

    def get_gpu_stats_v7(self) -> dict[str, Any]:
        """Query all v58.0 GPU V7 telemetry counters with graceful V6..V1 fallback."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v7 is None:
            v6_base = self.get_gpu_stats_v6()
            return _stream_gpu_stats_v7_to_dict(None, v6_base=v6_base)
        st = NexusStreamGpuStatsV7C()
        rc = int(self._fn_get_gpu_stats_v7(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v7 failed rc={rc}")
        return _stream_gpu_stats_v7_to_dict(st)

    def attach_gpu_v6(
        self,
        base_hooks: Optional[NexusStreamGpuHooksC] = None,
        v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
        v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
        v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
        v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
        v6_hooks: Optional[NexusStreamGpuHooksV6C] = None,
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v59.0 FRONTIER GPU V6 hooks, falling back cleanly on older DLLs."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        eff_v3 = v3_hooks
        eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
        eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
        detaching = (
            eff_base is None
            and eff_v2 is None
            and eff_v3 is None
            and v4_hooks is None
            and v5_hooks is None
            and v6_hooks is None
        )
        prev_refs = (
            self._attached_hooks,
            self._attached_hooks_v2,
            self._attached_hooks_v3,
            self._attached_hooks_v4,
            self._attached_hooks_v5,
            self._attached_hooks_v6,
            self._attached_cloud,
        )
        try:
            if self._fn_attach_gpu_v6 is not None:
                if detaching:
                    rc = int(
                        self._fn_attach_gpu_v6(
                            ctypes.c_void_p(self._handle), None, None, None, None, None, None
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v6(detach) failed rc={rc}")
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_hooks_v6 = None
                    self._attached_cloud = None
                    return rc
                if eff_base is None:
                    raise ValueError("attach_gpu_v6 requires base_hooks (or v2_hooks/v3_hooks with embedded base)")
                rc = int(
                    self._fn_attach_gpu_v6(
                        ctypes.c_void_p(self._handle),
                        ctypes.byref(eff_base),
                        None if eff_v2 is None else ctypes.byref(eff_v2),
                        None if eff_v3 is None else ctypes.byref(eff_v3),
                        None if v4_hooks is None else ctypes.byref(v4_hooks),
                        None if v5_hooks is None else ctypes.byref(v5_hooks),
                        None if v6_hooks is None else ctypes.byref(v6_hooks),
                    )
                )
                if rc != 0:
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_hooks_v6 = None
                    self._attached_cloud = None
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v6 failed rc={rc}")
                self._attached_hooks = eff_base
                self._attached_hooks_v2 = eff_v2
                self._attached_hooks_v3 = eff_v3
                self._attached_hooks_v4 = v4_hooks
                self._attached_hooks_v5 = v5_hooks
                self._attached_hooks_v6 = v6_hooks
                self._attached_cloud = (
                    cloud_owner
                    if cloud_owner is not None
                    else (
                        getattr(v6_hooks, "_owner", None)
                        or getattr(v5_hooks, "_owner", None)
                        or getattr(v4_hooks, "_owner", None)
                        or getattr(eff_v3, "_owner", None)
                        or getattr(eff_v2, "_owner", None)
                        or getattr(eff_base, "_owner", None)
                    )
                )
                return rc
            self._attached_hooks_v6 = None
            return self.attach_gpu_v5(
                eff_base, eff_v2, eff_v3, v4_hooks, v5_hooks, cloud_owner=cloud_owner
            )
        finally:
            del prev_refs

    def gpu_stats_v8(self) -> dict[str, Any]:
        """Query all v59.0 GPU V8 telemetry counters with graceful V7..V1 fallback."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v8 is None:
            v7_base = self.get_gpu_stats_v7()
            return _stream_gpu_stats_v8_to_dict(None, v7_base=v7_base)
        st = NexusStreamGpuStatsV8C()
        rc = int(self._fn_get_gpu_stats_v8(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v8 failed rc={rc}")
        return _stream_gpu_stats_v8_to_dict(st)

    def get_gpu_stats_v8(self) -> dict[str, Any]:
        """Alias for `gpu_stats_v8()` matching the `get_gpu_stats_v*` naming family."""
        return self.gpu_stats_v8()

    def attach_gpu_v7(
        self,
        base_hooks: Optional[NexusStreamGpuHooksC] = None,
        v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
        v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
        v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
        v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
        v6_hooks: Optional[NexusStreamGpuHooksV6C] = None,
        v7_hooks: Optional[NexusStreamGpuHooksV7C] = None,
        *,
        cloud_owner: Any = None,
    ) -> int:
        """Attach or detach v60.0 ABSOLUTE GPU V7 hooks, falling back cleanly on older DLLs."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        eff_v3 = v3_hooks
        eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
        eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
        detaching = (
            eff_base is None
            and eff_v2 is None
            and eff_v3 is None
            and v4_hooks is None
            and v5_hooks is None
            and v6_hooks is None
            and v7_hooks is None
        )
        prev_refs = (
            self._attached_hooks,
            self._attached_hooks_v2,
            self._attached_hooks_v3,
            self._attached_hooks_v4,
            self._attached_hooks_v5,
            self._attached_hooks_v6,
            self._attached_hooks_v7,
            self._attached_cloud,
        )
        try:
            if self._fn_attach_gpu_v7 is not None:
                if detaching:
                    rc = int(
                        self._fn_attach_gpu_v7(
                            ctypes.c_void_p(self._handle), None, None, None, None, None, None, None
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v7(detach) failed rc={rc}")
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_hooks_v6 = None
                    self._attached_hooks_v7 = None
                    self._attached_cloud = None
                    return rc
                if eff_base is None:
                    raise ValueError("attach_gpu_v7 requires base_hooks (or v2_hooks/v3_hooks with embedded base)")
                rc = int(
                    self._fn_attach_gpu_v7(
                        ctypes.c_void_p(self._handle),
                        ctypes.byref(eff_base),
                        None if eff_v2 is None else ctypes.byref(eff_v2),
                        None if eff_v3 is None else ctypes.byref(eff_v3),
                        None if v4_hooks is None else ctypes.byref(v4_hooks),
                        None if v5_hooks is None else ctypes.byref(v5_hooks),
                        None if v6_hooks is None else ctypes.byref(v6_hooks),
                        None if v7_hooks is None else ctypes.byref(v7_hooks),
                    )
                )
                if rc != 0:
                    self._attached_hooks = None
                    self._attached_hooks_v2 = None
                    self._attached_hooks_v3 = None
                    self._attached_hooks_v4 = None
                    self._attached_hooks_v5 = None
                    self._attached_hooks_v6 = None
                    self._attached_hooks_v7 = None
                    self._attached_cloud = None
                    raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v7 failed rc={rc}")
                self._attached_hooks = eff_base
                self._attached_hooks_v2 = eff_v2
                self._attached_hooks_v3 = eff_v3
                self._attached_hooks_v4 = v4_hooks
                self._attached_hooks_v5 = v5_hooks
                self._attached_hooks_v6 = v6_hooks
                self._attached_hooks_v7 = v7_hooks
                self._attached_cloud = (
                    cloud_owner
                    if cloud_owner is not None
                    else (
                        getattr(v7_hooks, "_owner", None)
                        or getattr(v6_hooks, "_owner", None)
                        or getattr(v5_hooks, "_owner", None)
                        or getattr(v4_hooks, "_owner", None)
                        or getattr(eff_v3, "_owner", None)
                        or getattr(eff_v2, "_owner", None)
                        or getattr(eff_base, "_owner", None)
                    )
                )
                return rc
            self._attached_hooks_v7 = None
            return self.attach_gpu_v6(
                eff_base, eff_v2, eff_v3, v4_hooks, v5_hooks, v6_hooks, cloud_owner=cloud_owner
            )
        finally:
            del prev_refs

    def gpu_stats_v9(self) -> dict[str, Any]:
        """Query all v60.0 ABSOLUTE GPU V9 telemetry counters with graceful V8..V1 fallback."""
        if not self._handle:
            raise RuntimeError("NativeStreamingRuntime is closed")
        if self._fn_get_gpu_stats_v9 is None:
            v8_base = self.get_gpu_stats_v8()
            return _stream_gpu_stats_v9_to_dict(None, v8_base=v8_base)
        st = NexusStreamGpuStatsV9C()
        rc = int(self._fn_get_gpu_stats_v9(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v9 failed rc={rc}")
        return _stream_gpu_stats_v9_to_dict(st)

    def get_gpu_stats_v9(self) -> dict[str, Any]:
        """Alias for `gpu_stats_v9()` matching the `get_gpu_stats_v*` naming family."""
        return self.gpu_stats_v9()

    def attach_lora(
        self,
        layer_idx: int,
        rank: int,
        scale: float,
        a_f32: Any,
        b_f32: Any,
    ) -> bool:
        """Hot-attach a rank 1..64 LoRA adapter to `layer_idx` (`a:[rank,H]`, `b:[H,rank]`)."""
        if not self._handle or self._fn_attach_lora is None:
            return False
        li = int(layer_idx)
        rk = int(rank)
        sc = float(scale)
        if li < 0:
            raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
        if rk < 1 or rk > 64:
            raise ValueError(f"rank must be in [1, 64], got {rank}")
        if not np.isfinite(sc):
            raise ValueError(f"scale must be finite, got {scale}")
        a_arr = np.ascontiguousarray(a_f32, dtype=np.float32)
        b_arr = np.ascontiguousarray(b_f32, dtype=np.float32)
        if a_arr.ndim != 2 or b_arr.ndim != 2:
            raise ValueError(f"LoRA a/b must be 2D matrices, got {a_arr.shape} and {b_arr.shape}")
        if a_arr.shape[0] != rk or b_arr.shape[1] != rk:
            raise ValueError(
                f"LoRA shape mismatch for rank={rk}: expected a=({rk},H), b=(H,{rk}), got {a_arr.shape} and {b_arr.shape}"
            )
        if a_arr.shape[1] == 0 or a_arr.shape[1] != b_arr.shape[0]:
            raise ValueError(f"LoRA hidden dim mismatch: a.shape[1]={a_arr.shape[1]} != b.shape[0]={b_arr.shape[0]}")
        h_dim = int(self._hidden_dim or 0)
        if h_dim <= 0:
            try:
                h_dim = int(self.get_stats().get("hidden_dim", 0) or 0)
            except Exception:
                h_dim = 0
        if h_dim > 0 and int(a_arr.shape[1]) != h_dim:
            raise ValueError(f"LoRA hidden dim {a_arr.shape[1]} does not match runtime hidden_dim={h_dim}")
        if not (bool(np.all(np.isfinite(a_arr))) and bool(np.all(np.isfinite(b_arr)))):
            raise ValueError("LoRA a and b must contain only finite float32 values")
        a_ptr = a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        b_ptr = b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(
            self._fn_attach_lora(
                ctypes.c_void_p(self._handle),
                ctypes.c_uint32(li),
                ctypes.c_uint32(rk),
                ctypes.c_float(sc),
                a_ptr,
                b_ptr,
            )
        )
        return rc == 0

    def detach_lora(self) -> bool:
        """Detach all hot-swapped LoRA adapters from this runtime."""
        if not self._handle or self._fn_detach_lora is None:
            return False
        rc = int(self._fn_detach_lora(ctypes.c_void_p(self._handle)))
        return rc == 0

    def checkpoint_prefix(self, path: str | os.PathLike[str], token_count: int = 0) -> bool:
        """Atomically persist an NXSS0001 prefix checkpoint (`token_count=0` saves current pos)."""
        if not self._handle or self._fn_checkpoint_prefix is None:
            return False
        rc = int(
            self._fn_checkpoint_prefix(
                ctypes.c_void_p(self._handle),
                os.fspath(path).encode("utf-8"),
                ctypes.c_uint32(max(0, int(token_count))),
            )
        )
        return rc == 0

    def resume_prefix(self, path: str | os.PathLike[str]) -> Optional[int]:
        """Resume an NXSS0001 prefix checkpoint and return restored token count (or None)."""
        if not self._handle or self._fn_resume_prefix is None:
            return None
        out_toks = ctypes.c_uint32(0)
        rc = int(
            self._fn_resume_prefix(
                ctypes.c_void_p(self._handle),
                os.fspath(path).encode("utf-8"),
                ctypes.byref(out_toks),
            )
        )
        if rc != 0:
            return None
        return int(out_toks.value)

    def set_tree_spec_config(
        self,
        enabled: bool,
        max_k: int = 6,
        max_nodes: int = 32,
        min_prob: float = 0.25,
    ) -> bool:
        """Configure adaptive tree-speculative verification parameters on the native runtime."""
        if not self._handle or self._fn_set_tree_spec_config is None:
            return False
        rc = int(
            self._fn_set_tree_spec_config(
                ctypes.c_void_p(self._handle),
                ctypes.c_int32(1 if enabled else 0),
                ctypes.c_uint32(max(1, int(max_k))),
                ctypes.c_uint32(max(1, int(max_nodes))),
                ctypes.c_float(float(min_prob)),
            )
        )
        return rc == 0

    def load_expert_profile(self, path: str | os.PathLike[str]) -> bool:
        """Load hot-MoE expert routing profile to prewarm VRAM slots (returns False if unsupported)."""
        if not self._handle or self._fn_load_expert_profile is None:
            return False
        rc = int(self._fn_load_expert_profile(ctypes.c_void_p(self._handle), os.fspath(path).encode("utf-8")))
        return rc == 0

    def save_expert_profile(self, path: str | os.PathLike[str]) -> bool:
        """Persist observed hot-MoE expert routing frequencies (returns False if unsupported)."""
        if not self._handle or self._fn_save_expert_profile is None:
            return False
        rc = int(self._fn_save_expert_profile(ctypes.c_void_p(self._handle), os.fspath(path).encode("utf-8")))
        return rc == 0

    def attach_companion_draft(
        self,
        draft_rt: Any,
        max_k: int = 4,
        min_prob: float = 0.5,
    ) -> bool:
        """Attach a companion draft `NativeStreamingRuntime` (returns False if unsupported)."""
        if not self._handle or self._fn_attach_companion_draft is None:
            return False
        raw_draft = _extract_raw_ptr(draft_rt)
        if not raw_draft:
            return False
        rc = int(
            self._fn_attach_companion_draft(
                ctypes.c_void_p(self._handle),
                ctypes.c_void_p(raw_draft),
                ctypes.c_uint32(max(0, int(max_k))),
                ctypes.c_float(float(min_prob)),
            )
        )
        return rc == 0

    def attach_engram_source(
        self,
        path: str | os.PathLike[str],
        *,
        direct_io: bool = True,
    ) -> bool:
        """Attach a direct-IO Engram lookup shard (returns False if unsupported)."""
        if not self._handle or self._fn_attach_engram_source is None:
            return False
        rc = int(
            self._fn_attach_engram_source(
                ctypes.c_void_p(self._handle),
                os.fspath(path).encode("utf-8"),
                ctypes.c_int32(1 if direct_io else 0),
            )
        )
        return rc == 0

    def extract_embedding_f32(
        self,
        token_ids: Sequence[int] | np.ndarray,
        pooling_mode: int | str = NEXUS_EMBED_POOL_MEAN,
        l2_normalize: bool = True,
        out_embedding_f32: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extract pooled hidden-state embedding `[hidden_dim]` skipping `lm_head`."""
        if not self._handle or self._fn_extract_embedding is None:
            raise RuntimeError(
                "NativeStreamingRuntime is closed or extract_embedding_f32 is unavailable"
            )
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        n_tok = int(ids.size)
        if n_tok == 0:
            raise ValueError("token_ids must be non-empty")
        pm = _resolve_embed_pooling_mode(pooling_mode)
        hsz = self._hidden_dim or int(self.get_stats()["hidden_dim"])
        if hsz <= 0:
            raise RuntimeError("Invalid hidden_dim from NativeStreamingRuntime")
        if (
            out_embedding_f32 is not None
            and isinstance(out_embedding_f32, np.ndarray)
            and out_embedding_f32.dtype == np.float32
            and out_embedding_f32.flags.c_contiguous
            and out_embedding_f32.size >= hsz
        ):
            out = out_embedding_f32
        else:
            out = np.empty(hsz, dtype=np.float32)
        rc = int(
            self._fn_extract_embedding(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                n_tok,
                pm,
                1 if l2_normalize else 0,
                out.ctypes.data,
            )
        )
        if rc == -2:
            raise NexusCancelledError(
                "nexus_streaming_runtime_extract_embedding_f32 cancelled (rc=-2)"
            )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_extract_embedding_f32 failed rc={rc}")
        return out

    def forward_last_f32(
        self,
        tokens: Sequence[int] | np.ndarray,
        pos_start: int = 0,
        out_last_logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run forward pass and compute only the last-token logits `[vocab_size]`."""
        if not self._handle or self._fn_forward_last is None:
            raise RuntimeError("NativeStreamingRuntime is closed or forward_last_f32 is unavailable")
        ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        n_tok = int(ids.size)
        if n_tok == 0:
            raise ValueError("tokens must be non-empty")
        vsz = self._vocab_size or int(self.get_stats()["vocab_size"])
        if vsz <= 0:
            raise RuntimeError("Invalid vocab_size from NativeStreamingRuntime")
        if (
            out_last_logits is not None
            and isinstance(out_last_logits, np.ndarray)
            and out_last_logits.dtype == np.float32
            and out_last_logits.flags.c_contiguous
            and out_last_logits.size >= vsz
        ):
            out = out_last_logits
        else:
            out = np.empty(vsz, dtype=np.float32)
        rc = int(
            self._fn_forward_last(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                n_tok,
                max(0, int(pos_start)),
                out.ctypes.data,
            )
        )
        if rc == -2:
            raise NexusCancelledError("nexus_streaming_runtime_forward_last_f32 cancelled (rc=-2)")
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_forward_last_f32 failed rc={rc}")
        return out

    def prefill_chunk_f32(
        self,
        tokens: Sequence[int] | np.ndarray,
        pos_start: int = 0,
        *,
        update_kv: bool = True,
        return_logits: bool = False,
        out_last_logits: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Run chunked prefill; skips final RMSNorm & LM head when logits are not requested."""
        if not self._handle or self._fn_prefill_chunk is None:
            raise RuntimeError("NativeStreamingRuntime is closed or prefill_chunk_f32 is unavailable")
        ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        n_tok = int(ids.size)
        if n_tok == 0:
            raise ValueError("tokens must be non-empty")
        want_logits = bool(return_logits or out_last_logits is not None)
        out: Optional[np.ndarray] = None
        out_ptr: int = 0
        if want_logits:
            vsz = self._vocab_size or int(self.get_stats()["vocab_size"])
            if vsz <= 0:
                raise RuntimeError("Invalid vocab_size from NativeStreamingRuntime")
            if (
                out_last_logits is not None
                and isinstance(out_last_logits, np.ndarray)
                and out_last_logits.dtype == np.float32
                and out_last_logits.flags.c_contiguous
                and out_last_logits.size >= vsz
            ):
                out = out_last_logits
            else:
                out = np.empty(vsz, dtype=np.float32)
            out_ptr = int(out.ctypes.data)
        rc = int(
            self._fn_prefill_chunk(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                n_tok,
                max(0, int(pos_start)),
                1 if update_kv else 0,
                ctypes.c_void_p(out_ptr) if out_ptr else None,
            )
        )
        if rc == -2:
            raise NexusCancelledError("nexus_streaming_runtime_prefill_chunk_f32 cancelled (rc=-2)")
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_prefill_chunk_f32 failed rc={rc}")
        return out

    def embed_tokens_f32(
        self,
        tokens: Sequence[int] | np.ndarray,
        out_embeds_f32: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Gather raw token embeddings `[n_tokens, hidden_dim]` without running layers."""
        if not self._handle or self._fn_embed_tokens is None:
            raise RuntimeError("NativeStreamingRuntime is closed or embed_tokens_f32 is unavailable")
        ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        n_tok = int(ids.size)
        if n_tok == 0:
            raise ValueError("tokens must be non-empty")
        hsz = self._hidden_dim or int(self.get_stats()["hidden_dim"])
        if hsz <= 0:
            raise RuntimeError("Invalid hidden_dim from NativeStreamingRuntime")
        if (
            out_embeds_f32 is not None
            and isinstance(out_embeds_f32, np.ndarray)
            and out_embeds_f32.dtype == np.float32
            and out_embeds_f32.flags.c_contiguous
            and out_embeds_f32.size >= n_tok * hsz
        ):
            out = out_embeds_f32
        else:
            out = np.empty((n_tok, hsz), dtype=np.float32)
        rc = int(
            self._fn_embed_tokens(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                n_tok,
                out.ctypes.data,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_embed_tokens_f32 failed rc={rc}")
        return out

    def forward_embeds_last_f32(
        self,
        embeds_f32: np.ndarray,
        pos_start: int = 0,
        *,
        update_kv: bool = True,
        return_logits: bool = False,
        out_last_logits: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Run transformer layers on `[n_tokens, hidden_dim]` embeddings (optional last-token logits)."""
        if not self._handle or self._fn_forward_embeds_last is None:
            raise RuntimeError("NativeStreamingRuntime is closed or forward_embeds_last_f32 is unavailable")
        emb = _ensure_f32_c(embeds_f32)
        if emb.ndim != 2 or emb.shape[0] == 0:
            raise ValueError(f"Expected embeds_f32 shape [n_tokens, hidden_dim] with n_tokens > 0, got {emb.shape}")
        n_tok = int(emb.shape[0])
        want_logits = bool(return_logits or out_last_logits is not None)
        out: Optional[np.ndarray] = None
        out_ptr: int = 0
        if want_logits:
            vsz = self._vocab_size or int(self.get_stats()["vocab_size"])
            if vsz <= 0:
                raise RuntimeError("Invalid vocab_size from NativeStreamingRuntime")
            if (
                out_last_logits is not None
                and isinstance(out_last_logits, np.ndarray)
                and out_last_logits.dtype == np.float32
                and out_last_logits.flags.c_contiguous
                and out_last_logits.size >= vsz
            ):
                out = out_last_logits
            else:
                out = np.empty(vsz, dtype=np.float32)
            out_ptr = int(out.ctypes.data)
        rc = int(
            self._fn_forward_embeds_last(
                ctypes.c_void_p(self._handle),
                emb.ctypes.data,
                n_tok,
                max(0, int(pos_start)),
                1 if update_kv else 0,
                ctypes.c_void_p(out_ptr) if out_ptr else None,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_forward_embeds_last_f32 failed rc={rc}")
        return out

    def save_state_file(self, path: str | os.PathLike[str]) -> int:
        """Persist binary KV/SSM snapshot (`NXSS0001`) to `path`."""
        if not self._handle or self._fn_save_state_file is None:
            raise RuntimeError("NativeStreamingRuntime is closed or save_state_file is unavailable")
        rc = int(self._fn_save_state_file(ctypes.c_void_p(self._handle), os.fspath(path).encode("utf-8")))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_save_state_file failed rc={rc} for {path!r}")
        return rc

    def load_state_file(self, path: str | os.PathLike[str]) -> int:
        """Restore binary KV/SSM snapshot (`NXSS0001`) from `path`."""
        if not self._handle or self._fn_load_state_file is None:
            raise RuntimeError("NativeStreamingRuntime is closed or load_state_file is unavailable")
        rc = int(self._fn_load_state_file(ctypes.c_void_p(self._handle), os.fspath(path).encode("utf-8")))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_load_state_file failed rc={rc} for {path!r}")
        return rc

    def save_state_mem(self) -> bytes:
        """Serialize binary KV/SSM snapshot (`NXSS0001`) directly into memory."""
        if not self._handle or self._fn_save_state_mem is None:
            raise RuntimeError("NativeStreamingRuntime is closed or save_state_mem is unavailable")
        return _streaming_save_state_mem_call(self._fn_save_state_mem, self._handle)

    def load_state_mem(self, blob: bytes | bytearray | memoryview) -> None:
        """Restore binary KV/SSM snapshot (`NXSS0001`) directly from memory."""
        if not self._handle or self._fn_load_state_mem is None:
            raise RuntimeError("NativeStreamingRuntime is closed or load_state_mem is unavailable")
        _streaming_load_state_mem_call(self._fn_load_state_mem, self._handle, blob)

    def rewind_to_pos(self, target_pos: int) -> int:
        """O(1) KV prefix rewind to `target_pos`; returns 1 rewound, 0 non-rewindable."""
        if not self._handle or self._fn_rewind_to_pos is None:
            raise RuntimeError("NativeStreamingRuntime is closed or rewind_to_pos is unavailable")
        return _streaming_rewind_to_pos_call(self._fn_rewind_to_pos, self._handle, target_pos)

    def set_cancel(self, cancel: bool = True) -> None:
        """Lock-free prefill/decode cancellation toggle checked at layer/expert boundaries."""
        h = self._handle
        fn = self._fn_set_cancel
        if h and fn is not None:
            fn(ctypes.c_void_p(h), 1 if cancel else 0)

    def get_stats(self) -> dict[str, Any]:
        if not self._handle or self._fn_stats is None:
            raise RuntimeError("NativeStreamingRuntime is closed")
        st = NexusStreamingStatsC()
        rc = int(self._fn_stats(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_get_stats failed rc={rc}")
        return _streaming_stats_to_dict(st)

    def reset(self) -> None:
        if self._handle and self._fn_reset is not None:
            self._fn_reset(ctypes.c_void_p(self._handle))

    def forward_f32(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        update_kv: bool = True,
    ) -> np.ndarray:
        if not self._handle or self._fn_forward is None:
            raise RuntimeError("NativeStreamingRuntime is closed")
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        M = int(ids.size)
        if M == 0:
            raise ValueError("token_ids must be non-empty")
        vsz = self._vocab_size or int(self.get_stats()["vocab_size"])
        if vsz <= 0:
            raise RuntimeError("Invalid vocab_size from NativeStreamingRuntime")
        out = np.empty((M, vsz), dtype=np.float32)
        rc = int(
            self._fn_forward(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                M,
                1 if update_kv else 0,
                out.ctypes.data,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_forward_f32 failed rc={rc}")
        return out

    def generate_wave(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        max_new_tokens: int = 16,
        *,
        params: Optional[_NexusGenerateParamsC | Mapping[str, Any]] = None,
        max_draft_len: int = 4,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int = -1,
        seed: int = 0,
        enable_guard: bool = True,
        enable_spec_ngram: bool = True,
    ) -> tuple[list[int], dict[str, Any]]:
        if not self._handle or self._fn_generate_wave is None:
            raise RuntimeError("NativeStreamingRuntime is closed")
        ids = np.ascontiguousarray(prompt_ids, dtype=np.int32).ravel()
        if ids.size == 0:
            raise ValueError("prompt_ids must be non-empty")
        n_new = max(0, int(max_new_tokens))
        if n_new == 0:
            return [], self.get_stats()
        if isinstance(params, _NexusGenerateParamsC):
            c_params = params
            params_ptr = ctypes.byref(c_params)
        elif isinstance(params, Mapping):
            c_params = _NexusGenerateParamsC(
                max_new_tokens=int(params.get("max_new_tokens", n_new)),
                temperature=float(params.get("temperature", temperature)),
                top_k=max(0, int(params.get("top_k", top_k))),
                top_p=float(params.get("top_p", top_p)),
                min_p=float(params.get("min_p", min_p)),
                repetition_penalty=float(params.get("repetition_penalty", repetition_penalty)),
                eos_token_id=int(params.get("eos_token_id", eos_token_id)),
                seed=int(params.get("seed", seed)) & 0xFFFFFFFFFFFFFFFF,
                enable_guard=1 if params.get("enable_guard", enable_guard) else 0,
                enable_spec_ngram=1 if params.get("enable_spec_ngram", enable_spec_ngram) else 0,
                max_draft_len=max(0, int(params.get("max_draft_len", max_draft_len))),
            )
            params_ptr = ctypes.byref(c_params)
        else:
            c_params = _NexusGenerateParamsC(
                max_new_tokens=n_new,
                temperature=float(temperature),
                top_k=max(0, int(top_k)),
                top_p=float(top_p),
                min_p=float(min_p),
                repetition_penalty=float(repetition_penalty),
                eos_token_id=int(eos_token_id),
                seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
                enable_guard=1 if enable_guard else 0,
                enable_spec_ngram=1 if enable_spec_ngram else 0,
                max_draft_len=max(0, int(max_draft_len)),
            )
            params_ptr = ctypes.byref(c_params)
        out = np.empty(n_new, dtype=np.int32)
        out_n = ctypes.c_uint32(0)
        rc = int(
            self._fn_generate_wave(
                ctypes.c_void_p(self._handle),
                ids.ctypes.data,
                int(ids.size),
                n_new,
                params_ptr,
                max(0, int(max_draft_len)),
                out.ctypes.data,
                ctypes.byref(out_n),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_streaming_runtime_generate_wave failed rc={rc}")
        n_gen = min(n_new, int(out_n.value))
        return [int(x) for x in out[:n_gen].tolist()], self.get_stats()

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            try:
                if self._fn_destroy is not None:
                    self._fn_destroy(ctypes.c_void_p(h))
            finally:
                # Release retained hook/cloud refs only after native detach completes.
                self._attached_hooks = None
                self._attached_hooks_v2 = None
                self._attached_hooks_v3 = None
                self._attached_hooks_v4 = None
                self._attached_hooks_v5 = None
                self._attached_hooks_v6 = None
                self._attached_hooks_v7 = None
                self._attached_cloud = None

    def __enter__(self) -> "NativeStreamingRuntime":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NativeMoeDiskStreamer:
    """Demand-paged 3D MoE expert disk streamer (`NexusMoeDiskStreamer`)."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib
        self._fn_destroy = _cfunc(lib, "nexus_moe_disk_streamer_destroy", None, ctypes.c_void_p)
        self._fn_prefetch = _cfunc(
            lib,
            "nexus_moe_disk_streamer_prefetch",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(NexusMoeDiskLayerDescC),
            ctypes.c_void_p,
            ctypes.c_uint32,
        )
        self._fn_forward = _cfunc(
            lib,
            "nexus_moe_disk_streamer_forward_f32",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(NexusMoeDiskLayerDescC),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        self._fn_stats = _cfunc(
            lib,
            "nexus_moe_disk_streamer_stats",
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(NexusMoeDiskStatsC),
        )

    @classmethod
    def open(
        cls,
        shard_paths: Sequence[str | os.PathLike[str]],
        expert_ram_budget_bytes: int = 64 * 1024 * 1024,
    ) -> "NativeMoeDiskStreamer":
        lib = _get_core_lib()
        fn_open = _cfunc(
            lib,
            "nexus_moe_disk_streamer_open",
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
            ctypes.c_uint64,
        )
        if lib is None or fn_open is None:
            raise RuntimeError("nexus_moe_disk_streamer_open is unavailable")
        paths = [os.fspath(p).encode("utf-8") for p in shard_paths]
        if not paths:
            raise ValueError("shard_paths must be non-empty")
        arr = (ctypes.c_char_p * len(paths))(*paths)
        h = fn_open(arr, len(paths), max(0, int(expert_ram_budget_bytes)))
        if not h:
            raise RuntimeError("nexus_moe_disk_streamer_open failed")
        return cls(int(h), lib)

    def prefetch(
        self,
        layer_id: int,
        desc: Mapping[str, Any] | NexusMoeDiskLayerDescC,
        expert_ids: Sequence[int] | np.ndarray,
    ) -> int:
        if not self._handle or self._fn_prefetch is None:
            raise RuntimeError("NativeMoeDiskStreamer is closed")
        eids = np.ascontiguousarray(expert_ids, dtype=np.uint32).ravel()
        if eids.size == 0:
            return 0
        keep: list[Any] = [eids]
        c_desc = _build_moe_disk_layer_desc_c(desc, keep)
        rc = int(
            self._fn_prefetch(
                ctypes.c_void_p(self._handle),
                int(layer_id),
                ctypes.byref(c_desc),
                eids.ctypes.data,
                int(eids.size),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_moe_disk_streamer_prefetch failed rc={rc}")
        return rc

    def forward_f32(
        self,
        layer_id: int,
        desc: Mapping[str, Any] | NexusMoeDiskLayerDescC,
        x_th: np.ndarray,
    ) -> np.ndarray:
        if not self._handle or self._fn_forward is None:
            raise RuntimeError("NativeMoeDiskStreamer is closed")
        x = _ensure_f32_c(x_th)
        if x.ndim != 2:
            raise ValueError(f"Expected x_th shape [T, H], got {x.shape}")
        T, H = int(x.shape[0]), int(x.shape[1])
        out = np.empty((T, H), dtype=np.float32)
        if T == 0:
            return out
        keep: list[Any] = [x]
        c_desc = _build_moe_disk_layer_desc_c(desc, keep)
        rc = int(
            self._fn_forward(
                ctypes.c_void_p(self._handle),
                int(layer_id),
                ctypes.byref(c_desc),
                x.ctypes.data,
                T,
                out.ctypes.data,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nexus_moe_disk_streamer_forward_f32 failed rc={rc}")
        return out

    def stats(self) -> dict[str, Any]:
        if not self._handle or self._fn_stats is None:
            raise RuntimeError("NativeMoeDiskStreamer is closed")
        st = NexusMoeDiskStatsC()
        rc = int(self._fn_stats(ctypes.c_void_p(self._handle), ctypes.byref(st)))
        if rc != 0:
            raise RuntimeError(f"nexus_moe_disk_streamer_stats failed rc={rc}")
        return _moe_disk_stats_to_dict(st)

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            if self._fn_destroy is not None:
                self._fn_destroy(ctypes.c_void_p(h))

    def __enter__(self) -> "NativeMoeDiskStreamer":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def cloud_gpu_stream_ffn_swiglu_quant_f32(
    handle: int | ctypes.c_void_p | Any,
    qtype: int,
    w_gate: bytes | bytearray | memoryview | np.ndarray,
    w_up: bytes | bytearray | memoryview | np.ndarray,
    w_down: bytes | bytearray | memoryview | np.ndarray,
    x_f32: np.ndarray,
    M: int,
    H: int,
    F: int,
    max_vram_staging_bytes: int = 16 * 1024 * 1024,
    y_out: Optional[np.ndarray] = None,
) -> tuple[int, int]:
    """Stream quantized SwiGLU FFN on GPU (or CPU fallback when handle is null).

    Returns `(rc, peak_vram_bytes)` where `rc == 1` indicates success and `0` failure.
    When `y_out` is supplied (contiguous float32 `[M, H]`), output is written in-place.
    """
    lib = _get_cloud_lib()
    fn = _cfunc(
        lib,
        "nexus_gpu_stream_ffn_swiglu_quant_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    )
    if fn is None:
        return 0, 0
    raw_h = _extract_raw_ptr(handle)
    wg_u8 = _as_readonly_u8(w_gate)
    wu_u8 = _as_readonly_u8(w_up)
    wd_u8 = _as_readonly_u8(w_down)
    x_arr = _ensure_f32_c(x_f32)
    m_i, h_i, f_i = int(M), int(H), int(F)
    if y_out is not None and isinstance(y_out, np.ndarray) and y_out.dtype == np.float32 and y_out.flags.c_contiguous and y_out.size >= m_i * h_i:
        y_arr = y_out
    else:
        y_arr = np.empty((m_i, h_i), dtype=np.float32)
    peak = ctypes.c_uint64(0)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h) if raw_h else None,
            int(qtype),
            wg_u8.ctypes.data,
            int(wg_u8.size),
            wu_u8.ctypes.data,
            int(wu_u8.size),
            wd_u8.ctypes.data,
            int(wd_u8.size),
            x_arr.ctypes.data,
            y_arr.ctypes.data,
            m_i,
            h_i,
            f_i,
            max(0, int(max_vram_staging_bytes)),
            ctypes.byref(peak),
        )
    )
    return rc, int(peak.value)


def cloud_gpu_compute_tier_plan(
    total_model_bytes: int,
    num_layers: int,
    *,
    handle: int | ctypes.c_void_p | Any = None,
    layer_bytes: int = 0,
    ram_budget_bytes: int = 0,
    vram_budget_bytes: int = 0,
) -> dict[str, Any]:
    """Query native `nexus_gpu_compute_tier_plan` (`rc == 1` means success).

    Returns dict with keys: `vram_layers`, `ram_layers`, `disk_layers`,
    `staging_bytes`, `use_disk_kv`, `ok`.
    """
    lib = _get_cloud_lib()
    fn = _cfunc(
        lib,
        "nexus_gpu_compute_tier_plan",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    )
    if fn is None:
        return {
            "vram_layers": 0,
            "ram_layers": 0,
            "disk_layers": 0,
            "staging_bytes": 0,
            "use_disk_kv": False,
            "ok": False,
        }
    raw_h = _extract_raw_ptr(handle)
    vram_l = ctypes.c_uint64(0)
    ram_l = ctypes.c_uint64(0)
    disk_l = ctypes.c_uint64(0)
    stage_b = ctypes.c_uint64(0)
    disk_kv = ctypes.c_int32(0)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h) if raw_h else None,
            max(0, int(total_model_bytes)),
            max(0, int(layer_bytes)),
            max(0, int(num_layers)),
            max(0, int(ram_budget_bytes)),
            max(0, int(vram_budget_bytes)),
            ctypes.byref(vram_l),
            ctypes.byref(ram_l),
            ctypes.byref(disk_l),
            ctypes.byref(stage_b),
            ctypes.byref(disk_kv),
        )
    )
    return {
        "vram_layers": int(vram_l.value),
        "ram_layers": int(ram_l.value),
        "disk_layers": int(disk_l.value),
        "staging_bytes": int(stage_b.value),
        "use_disk_kv": bool(disk_kv.value != 0),
        "ok": bool(rc == 1),
    }


# ---------------------------------------------------------------------------
# NEXUS v53.0 HYPERION Streaming GPU V2 & Prefix Snapshot Thin Wrappers
# ---------------------------------------------------------------------------
def _raw_streaming_stats_dims(raw_h: int) -> tuple[int, int]:
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_stats",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamingStatsC),
    )
    if fn is None or not raw_h:
        return 0, 0
    st = NexusStreamingStatsC()
    if int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st))) != 0:
        return 0, 0
    return int(st.vocab_size), int(st.hidden_dim)


def cloud_fill_stream_gpu_hooks_v2(
    cloud_handle: int | ctypes.c_void_p | Any,
    vram_budget_bytes: int,
    stream_vram_cap_bytes: int,
) -> Optional[NexusStreamGpuHooksV2C]:
    """Populate a `NexusStreamGpuHooksV2C` struct from a `NexusCloudHandle` or raw handle."""
    if isinstance(cloud_handle, NexusCloudHandle):
        return cloud_handle.fill_stream_gpu_hooks_v2(vram_budget_bytes, stream_vram_cap_bytes)
    lib = _get_cloud_lib()
    fn = _cfunc(
        lib,
        "nexus_cloud_fill_stream_gpu_hooks_v2",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(cloud_handle)
    if fn is None or not raw_h:
        return None
    hooks = NexusStreamGpuHooksV2C()
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            max(0, int(vram_budget_bytes)),
            max(0, int(stream_vram_cap_bytes)),
            ctypes.byref(hooks),
        )
    )
    if rc != 1:
        return None
    hooks._owner = cloud_handle  # type: ignore[attr-defined]
    return hooks


def streaming_attach_gpu_v2(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    hooks_v2_or_null: Optional[NexusStreamGpuHooksV2C],
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v2`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v2(hooks_v2_or_null, cloud_owner=cloud_owner)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v2",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksV2C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_attach_gpu_v2 is unavailable or handle is null")
    ptr = None if hooks_v2_or_null is None else ctypes.byref(hooks_v2_or_null)
    rc = int(fn(ctypes.c_void_p(raw_h), ptr))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v2 failed rc={rc}")
    return rc


def streaming_get_gpu_stats_v2(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, int]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v2`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v2()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v2",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV2C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v2_to_dict(None)
    st = NexusStreamGpuStatsV2C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v2 failed rc={rc}")
    return _stream_gpu_stats_v2_to_dict(st)


# ---------------------------------------------------------------------------
# NEXUS v54.0 AETHER Streaming GPU V3 & Direct Embedding Thin Wrappers
# ---------------------------------------------------------------------------
def fill_stream_gpu_hooks_v3(
    cloud_handle: int | ctypes.c_void_p | Any,
    vram_budget_bytes: int,
    stream_vram_cap_bytes: int,
) -> Optional[NexusStreamGpuHooksV3C]:
    """Populate a `NexusStreamGpuHooksV3C` struct from a `NexusCloudHandle` or raw handle."""
    if isinstance(cloud_handle, NexusCloudHandle):
        return cloud_handle.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
    lib = _get_cloud_lib()
    fn = _cfunc(
        lib,
        "nexus_cloud_fill_stream_gpu_hooks_v3",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(cloud_handle)
    if fn is None or not raw_h:
        return None
    hooks = NexusStreamGpuHooksV3C()
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            max(0, int(vram_budget_bytes)),
            max(0, int(stream_vram_cap_bytes)),
            ctypes.byref(hooks),
        )
    )
    if rc != 1:
        return None
    hooks._owner = cloud_handle  # type: ignore[attr-defined]
    return hooks


def streaming_runtime_attach_gpu_v3(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    hooks_v3_or_null: Optional[NexusStreamGpuHooksV3C],
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v3`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v3(hooks_v3_or_null, cloud_owner=cloud_owner)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v3",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksV3C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_attach_gpu_v3 is unavailable or handle is null")
    ptr = None if hooks_v3_or_null is None else ctypes.byref(hooks_v3_or_null)
    rc = int(fn(ctypes.c_void_p(raw_h), ptr))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v3 failed rc={rc}")
    return rc


def streaming_runtime_get_gpu_stats_v3(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, int]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v3`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v3()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v3",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV3C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v3_to_dict(None)
    st = NexusStreamGpuStatsV3C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v3 failed rc={rc}")
    return _stream_gpu_stats_v3_to_dict(st)


def probe_hardware_bus_bw(
    probe_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_probe_hardware_bus_bw` (degrades cleanly if absent)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_probe_hardware_bus_bw",
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.POINTER(NexusHardwareBusProfileC),
    )
    if fn is None:
        return {
            "ok": False,
            "ram_bw_gbps": 0.0,
            "disk_seq_bw_gbps": 0.0,
            "gpu_vram_bw_gbps": 0.0,
            "gpu_pcie_bw_gbps": 0.0,
            "recommended_stream_gpu_min_m": 1,
            "recommended_ring_slots": 2,
            "probe_ms": 0,
            "reserved0": 0,
            "probe_source": "unavailable",
        }
    dir_b = os.fspath(probe_dir).encode("utf-8") if probe_dir is not None else None
    prof = NexusHardwareBusProfileC()
    rc = int(fn(dir_b, ctypes.byref(prof)))
    if rc != 0:
        return {
            "ok": False,
            "ram_bw_gbps": 0.0,
            "disk_seq_bw_gbps": 0.0,
            "gpu_vram_bw_gbps": 0.0,
            "gpu_pcie_bw_gbps": 0.0,
            "recommended_stream_gpu_min_m": 1,
            "recommended_ring_slots": 2,
            "probe_ms": 0,
            "reserved0": 0,
            "probe_source": "native_error",
            "rc": rc,
        }
    return {
        "ok": True,
        "ram_bw_gbps": float(prof.ram_bw_gbps),
        "disk_seq_bw_gbps": float(prof.disk_seq_bw_gbps),
        "gpu_vram_bw_gbps": float(prof.gpu_vram_bw_gbps),
        "gpu_pcie_bw_gbps": float(prof.gpu_pcie_bw_gbps),
        "recommended_stream_gpu_min_m": int(prof.recommended_stream_gpu_min_m),
        "recommended_ring_slots": int(prof.recommended_ring_slots),
        "probe_ms": int(prof.probe_ms),
        "reserved0": int(prof.reserved0),
        "probe_source": "native_core",
    }


def streaming_runtime_get_gpu_stats_v4(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, int]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v4`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v4()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v4",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV4C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v4_to_dict(None, v3_base=streaming_runtime_get_gpu_stats_v3(rt))
    st = NexusStreamGpuStatsV4C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v4 failed rc={rc}")
    return _stream_gpu_stats_v4_to_dict(st)


def streaming_runtime_get_gpu_stats_v5(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v5`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v5()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v5",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV5C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v5_to_dict(None, v4_base=streaming_runtime_get_gpu_stats_v4(rt))
    st = NexusStreamGpuStatsV5C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v5 failed rc={rc}")
    return _stream_gpu_stats_v5_to_dict(st)


def streaming_runtime_attach_gpu_v4(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    base_hooks: Optional[NexusStreamGpuHooksC] = None,
    v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
    v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
    v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v4` with V3/V2/V1 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v4(base_hooks, v2_hooks, v3_hooks, v4_hooks, cloud_owner=cloud_owner)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v4",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksC),
        ctypes.POINTER(NexusStreamGpuHooksV2C),
        ctypes.POINTER(NexusStreamGpuHooksV3C),
        ctypes.POINTER(NexusStreamGpuHooksV4C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        if v3_hooks is not None:
            return streaming_runtime_attach_gpu_v3(rt, v3_hooks, cloud_owner=cloud_owner)
        if v2_hooks is not None:
            return streaming_runtime_attach_gpu_v2(rt, v2_hooks, cloud_owner=cloud_owner)
        raise RuntimeError("nexus_streaming_runtime_attach_gpu_v4 is unavailable or handle is null")
    eff_v3 = v3_hooks
    eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
    eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            None if eff_base is None else ctypes.byref(eff_base),
            None if eff_v2 is None else ctypes.byref(eff_v2),
            None if eff_v3 is None else ctypes.byref(eff_v3),
            None if v4_hooks is None else ctypes.byref(v4_hooks),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v4 failed rc={rc}")
    return rc


def streaming_runtime_get_gpu_stats_v6(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v6` with V5 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v6()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v6",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV6C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v6_to_dict(None, v5_base=streaming_runtime_get_gpu_stats_v5(rt))
    st = NexusStreamGpuStatsV6C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v6 failed rc={rc}")
    return _stream_gpu_stats_v6_to_dict(st)


def streaming_runtime_attach_gpu_v5(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    base_hooks: Optional[NexusStreamGpuHooksC] = None,
    v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
    v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
    v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
    v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v5` with V4/V3/V2/V1 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v5(
            base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks, cloud_owner=cloud_owner
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v5",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksC),
        ctypes.POINTER(NexusStreamGpuHooksV2C),
        ctypes.POINTER(NexusStreamGpuHooksV3C),
        ctypes.POINTER(NexusStreamGpuHooksV4C),
        ctypes.POINTER(NexusStreamGpuHooksV5C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return streaming_runtime_attach_gpu_v4(
            rt, base_hooks, v2_hooks, v3_hooks, v4_hooks, cloud_owner=cloud_owner
        )
    eff_v3 = v3_hooks
    eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
    eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            None if eff_base is None else ctypes.byref(eff_base),
            None if eff_v2 is None else ctypes.byref(eff_v2),
            None if eff_v3 is None else ctypes.byref(eff_v3),
            None if v4_hooks is None else ctypes.byref(v4_hooks),
            None if v5_hooks is None else ctypes.byref(v5_hooks),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v5 failed rc={rc}")
    return rc


def streaming_runtime_get_gpu_stats_v7(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v7` with V6 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.get_gpu_stats_v7()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v7",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV7C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v7_to_dict(None, v6_base=streaming_runtime_get_gpu_stats_v6(rt))
    st = NexusStreamGpuStatsV7C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v7 failed rc={rc}")
    return _stream_gpu_stats_v7_to_dict(st)


def streaming_runtime_attach_gpu_v6(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    base_hooks: Optional[NexusStreamGpuHooksC] = None,
    v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
    v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
    v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
    v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
    v6_hooks: Optional[NexusStreamGpuHooksV6C] = None,
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v6` with V5..V1 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v6(
            base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks, v6_hooks, cloud_owner=cloud_owner
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v6",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksC),
        ctypes.POINTER(NexusStreamGpuHooksV2C),
        ctypes.POINTER(NexusStreamGpuHooksV3C),
        ctypes.POINTER(NexusStreamGpuHooksV4C),
        ctypes.POINTER(NexusStreamGpuHooksV5C),
        ctypes.POINTER(NexusStreamGpuHooksV6C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return streaming_runtime_attach_gpu_v5(
            rt, base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks, cloud_owner=cloud_owner
        )
    eff_v3 = v3_hooks
    eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
    eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            None if eff_base is None else ctypes.byref(eff_base),
            None if eff_v2 is None else ctypes.byref(eff_v2),
            None if eff_v3 is None else ctypes.byref(eff_v3),
            None if v4_hooks is None else ctypes.byref(v4_hooks),
            None if v5_hooks is None else ctypes.byref(v5_hooks),
            None if v6_hooks is None else ctypes.byref(v6_hooks),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v6 failed rc={rc}")
    return rc


def streaming_runtime_get_gpu_stats_v8(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v8` with V7 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.gpu_stats_v8()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v8",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV8C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v8_to_dict(None, v7_base=streaming_runtime_get_gpu_stats_v7(rt))
    st = NexusStreamGpuStatsV8C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v8 failed rc={rc}")
    return _stream_gpu_stats_v8_to_dict(st)


def streaming_runtime_extract_embedding_f32(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    token_ids: Sequence[int] | np.ndarray,
    pooling_mode: int | str = NEXUS_EMBED_POOL_MEAN,
    l2_normalize: bool = True,
    out_embedding_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Thin wrapper over `nexus_streaming_runtime_extract_embedding_f32` (skips `lm_head`)."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.extract_embedding_f32(
            token_ids,
            pooling_mode=pooling_mode,
            l2_normalize=l2_normalize,
            out_embedding_f32=out_embedding_f32,
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_extract_embedding_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError(
            "nexus_streaming_runtime_extract_embedding_f32 is unavailable or handle is null"
        )
    ids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
    if ids.size == 0:
        raise ValueError("token_ids must be non-empty")
    pm = _resolve_embed_pooling_mode(pooling_mode)
    if (
        out_embedding_f32 is not None
        and isinstance(out_embedding_f32, np.ndarray)
        and out_embedding_f32.dtype == np.float32
        and out_embedding_f32.flags.c_contiguous
    ):
        out = out_embedding_f32
    else:
        _, hsz = _raw_streaming_stats_dims(raw_h)
        if hsz <= 0:
            raise RuntimeError(
                "Could not determine hidden_dim for streaming_runtime_extract_embedding_f32"
            )
        out = np.empty(hsz, dtype=np.float32)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            ids.ctypes.data,
            int(ids.size),
            pm,
            1 if l2_normalize else 0,
            out.ctypes.data,
        )
    )
    if rc == -2:
        raise NexusCancelledError(
            "nexus_streaming_runtime_extract_embedding_f32 cancelled (rc=-2)"
        )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_extract_embedding_f32 failed rc={rc}")
    return out


def streaming_forward_last_f32(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    tokens: Sequence[int] | np.ndarray,
    pos_start: int = 0,
    out_last_logits: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Thin wrapper over `nexus_streaming_runtime_forward_last_f32`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.forward_last_f32(tokens, pos_start=pos_start, out_last_logits=out_last_logits)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_forward_last_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_forward_last_f32 is unavailable or handle is null")
    ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
    if ids.size == 0:
        raise ValueError("tokens must be non-empty")
    if (
        out_last_logits is not None
        and isinstance(out_last_logits, np.ndarray)
        and out_last_logits.dtype == np.float32
        and out_last_logits.flags.c_contiguous
    ):
        out = out_last_logits
    else:
        vsz, _ = _raw_streaming_stats_dims(raw_h)
        if vsz <= 0:
            raise RuntimeError("Could not determine vocab_size for streaming_forward_last_f32")
        out = np.empty(vsz, dtype=np.float32)
    rc = int(fn(ctypes.c_void_p(raw_h), ids.ctypes.data, int(ids.size), max(0, int(pos_start)), out.ctypes.data))
    if rc == -2:
        raise NexusCancelledError("nexus_streaming_runtime_forward_last_f32 cancelled (rc=-2)")
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_forward_last_f32 failed rc={rc}")
    return out


def streaming_prefill_chunk_f32(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    tokens: Sequence[int] | np.ndarray,
    pos_start: int = 0,
    update_kv: bool = True,
    out_last_logits: Optional[np.ndarray] = None,
    *,
    return_logits: bool = False,
) -> Optional[np.ndarray]:
    """Thin wrapper over `nexus_streaming_runtime_prefill_chunk_f32`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.prefill_chunk_f32(
            tokens,
            pos_start=pos_start,
            update_kv=update_kv,
            return_logits=return_logits,
            out_last_logits=out_last_logits,
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_prefill_chunk_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_prefill_chunk_f32 is unavailable or handle is null")
    ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
    if ids.size == 0:
        raise ValueError("tokens must be non-empty")
    out: Optional[np.ndarray] = None
    out_ptr = 0
    if return_logits or out_last_logits is not None:
        if (
            out_last_logits is not None
            and isinstance(out_last_logits, np.ndarray)
            and out_last_logits.dtype == np.float32
            and out_last_logits.flags.c_contiguous
        ):
            out = out_last_logits
        else:
            vsz, _ = _raw_streaming_stats_dims(raw_h)
            if vsz <= 0:
                raise RuntimeError("Could not determine vocab_size for streaming_prefill_chunk_f32")
            out = np.empty(vsz, dtype=np.float32)
        out_ptr = int(out.ctypes.data)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            ids.ctypes.data,
            int(ids.size),
            max(0, int(pos_start)),
            1 if update_kv else 0,
            ctypes.c_void_p(out_ptr) if out_ptr else None,
        )
    )
    if rc == -2:
        raise NexusCancelledError("nexus_streaming_runtime_prefill_chunk_f32 cancelled (rc=-2)")
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_prefill_chunk_f32 failed rc={rc}")
    return out


def streaming_embed_tokens_f32(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    tokens: Sequence[int] | np.ndarray,
    out_embeds_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Thin wrapper over `nexus_streaming_runtime_embed_tokens_f32`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.embed_tokens_f32(tokens, out_embeds_f32=out_embeds_f32)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_embed_tokens_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_embed_tokens_f32 is unavailable or handle is null")
    ids = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
    if ids.size == 0:
        raise ValueError("tokens must be non-empty")
    if (
        out_embeds_f32 is not None
        and isinstance(out_embeds_f32, np.ndarray)
        and out_embeds_f32.dtype == np.float32
        and out_embeds_f32.flags.c_contiguous
    ):
        out = out_embeds_f32
    else:
        _, hsz = _raw_streaming_stats_dims(raw_h)
        if hsz <= 0:
            raise RuntimeError("Could not determine hidden_dim for streaming_embed_tokens_f32")
        out = np.empty((int(ids.size), hsz), dtype=np.float32)
    rc = int(fn(ctypes.c_void_p(raw_h), ids.ctypes.data, int(ids.size), out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_embed_tokens_f32 failed rc={rc}")
    return out


def streaming_forward_embeds_last_f32(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    embeds_f32: np.ndarray,
    pos_start: int = 0,
    update_kv: bool = True,
    out_last_logits: Optional[np.ndarray] = None,
    *,
    return_logits: bool = False,
) -> Optional[np.ndarray]:
    """Thin wrapper over `nexus_streaming_runtime_forward_embeds_last_f32`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.forward_embeds_last_f32(
            embeds_f32,
            pos_start=pos_start,
            update_kv=update_kv,
            return_logits=return_logits,
            out_last_logits=out_last_logits,
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_forward_embeds_last_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_forward_embeds_last_f32 is unavailable or handle is null")
    emb = _ensure_f32_c(embeds_f32)
    if emb.ndim != 2 or emb.shape[0] == 0:
        raise ValueError(f"Expected embeds_f32 shape [n_tokens, hidden_dim] with n_tokens > 0, got {emb.shape}")
    out: Optional[np.ndarray] = None
    out_ptr = 0
    if return_logits or out_last_logits is not None:
        if (
            out_last_logits is not None
            and isinstance(out_last_logits, np.ndarray)
            and out_last_logits.dtype == np.float32
            and out_last_logits.flags.c_contiguous
        ):
            out = out_last_logits
        else:
            vsz, _ = _raw_streaming_stats_dims(raw_h)
            if vsz <= 0:
                raise RuntimeError("Could not determine vocab_size for streaming_forward_embeds_last_f32")
            out = np.empty(vsz, dtype=np.float32)
        out_ptr = int(out.ctypes.data)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            emb.ctypes.data,
            int(emb.shape[0]),
            max(0, int(pos_start)),
            1 if update_kv else 0,
            ctypes.c_void_p(out_ptr) if out_ptr else None,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_forward_embeds_last_f32 failed rc={rc}")
    return out


def streaming_save_state_file(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    path_utf8: str | os.PathLike[str],
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_save_state_file`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.save_state_file(path_utf8)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_save_state_file",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_save_state_file is unavailable or handle is null")
    rc = int(fn(ctypes.c_void_p(raw_h), os.fspath(path_utf8).encode("utf-8")))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_save_state_file failed rc={rc} for {path_utf8!r}")
    return rc


def streaming_load_state_file(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    path_utf8: str | os.PathLike[str],
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_load_state_file`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.load_state_file(path_utf8)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_load_state_file",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_load_state_file is unavailable or handle is null")
    rc = int(fn(ctypes.c_void_p(raw_h), os.fspath(path_utf8).encode("utf-8")))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_load_state_file failed rc={rc} for {path_utf8!r}")
    return rc


def _streaming_save_state_mem_call(fn: Any, raw_h: int) -> bytes:
    need = ctypes.c_uint64(0)
    rc = int(fn(ctypes.c_void_p(raw_h), None, 0, ctypes.byref(need)))
    if rc not in (0, -2):
        raise RuntimeError(f"nexus_streaming_runtime_save_state_mem size query failed rc={rc}")
    cap = int(need.value)
    for _ in range(3):
        if cap == 0:
            if rc == 0:
                return b""
            raise RuntimeError(f"nexus_streaming_runtime_save_state_mem returned empty size rc={rc}")
        buf = (ctypes.c_uint8 * cap)()
        written = ctypes.c_uint64(0)
        rc = int(
            fn(
                ctypes.c_void_p(raw_h),
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.c_uint64(cap),
                ctypes.byref(written),
            )
        )
        if rc == 0:
            n = int(written.value)
            if n < 0 or n > cap:
                raise RuntimeError(f"nexus_streaming_runtime_save_state_mem invalid size {n} > cap {cap}")
            return ctypes.string_at(buf, n) if n > 0 else b""
        if rc == -2:
            new_cap = int(written.value)
            if new_cap <= cap:
                raise RuntimeError(
                    f"nexus_streaming_runtime_save_state_mem buffer too small without growth ({new_cap} <= {cap})"
                )
            cap = new_cap
            continue
        raise RuntimeError(f"nexus_streaming_runtime_save_state_mem failed rc={rc}")
    raise RuntimeError("nexus_streaming_runtime_save_state_mem failed after -2 retries")


def _streaming_load_state_mem_call(
    fn: Any,
    raw_h: int,
    blob: bytes | bytearray | memoryview,
) -> None:
    if isinstance(blob, bytes):
        n = len(blob)
        if n <= 0:
            raise RuntimeError("nexus_streaming_runtime_load_state_mem failed: empty state blob")
        rc = int(fn(ctypes.c_void_p(raw_h), ctypes.c_char_p(blob), ctypes.c_uint64(n)))
    elif isinstance(blob, bytearray):
        n = len(blob)
        if n <= 0:
            raise RuntimeError("nexus_streaming_runtime_load_state_mem failed: empty state blob")
        c_arr = (ctypes.c_uint8 * n).from_buffer(blob)
        rc = int(fn(ctypes.c_void_p(raw_h), ctypes.cast(c_arr, ctypes.c_void_p), ctypes.c_uint64(n)))
    else:
        mv = memoryview(blob)
        n = int(mv.nbytes)
        if n <= 0:
            raise RuntimeError("nexus_streaming_runtime_load_state_mem failed: empty state blob")
        if mv.readonly or not mv.c_contiguous:
            raw = mv.tobytes()
            rc = int(fn(ctypes.c_void_p(raw_h), ctypes.c_char_p(raw), ctypes.c_uint64(n)))
        else:
            c_arr = (ctypes.c_uint8 * n).from_buffer(mv.cast("B"))
            rc = int(fn(ctypes.c_void_p(raw_h), ctypes.cast(c_arr, ctypes.c_void_p), ctypes.c_uint64(n)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_load_state_mem failed rc={rc}")


def _streaming_rewind_to_pos_call(fn: Any, raw_h: int, target_pos: int) -> int:
    pos = int(target_pos)
    if pos < 0 or pos > 0xFFFFFFFF:
        raise ValueError(f"target_pos out of uint32 range: {target_pos}")
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.c_uint32(pos)))
    if rc < 0:
        raise RuntimeError(f"nexus_streaming_runtime_rewind_to_pos failed rc={rc} for target_pos={pos}")
    return rc


def streaming_save_state_mem(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> bytes:
    """Thin wrapper over `nexus_streaming_runtime_save_state_mem`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.save_state_mem()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_save_state_mem",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_save_state_mem is unavailable or handle is null")
    return _streaming_save_state_mem_call(fn, raw_h)


def streaming_load_state_mem(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    blob: bytes | bytearray | memoryview,
) -> None:
    """Thin wrapper over `nexus_streaming_runtime_load_state_mem`."""
    if isinstance(rt, NativeStreamingRuntime):
        rt.load_state_mem(blob)
        return
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_load_state_mem",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_load_state_mem is unavailable or handle is null")
    _streaming_load_state_mem_call(fn, raw_h, blob)


def streaming_rewind_to_pos(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    target_pos: int,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_rewind_to_pos`."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.rewind_to_pos(target_pos)
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_rewind_to_pos",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        raise RuntimeError("nexus_streaming_runtime_rewind_to_pos is unavailable or handle is null")
    return _streaming_rewind_to_pos_call(fn, raw_h, target_pos)


# ---------------------------------------------------------------------------
# NEXUS v60.0 ABSOLUTE: V7/V9 Wrappers + Safe Optional Kernel Bindings
# ---------------------------------------------------------------------------
def streaming_runtime_attach_gpu_v7(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
    base_hooks: Optional[NexusStreamGpuHooksC] = None,
    v2_hooks: Optional[NexusStreamGpuHooksV2C] = None,
    v3_hooks: Optional[NexusStreamGpuHooksV3C] = None,
    v4_hooks: Optional[NexusStreamGpuHooksV4C] = None,
    v5_hooks: Optional[NexusStreamGpuHooksV5C] = None,
    v6_hooks: Optional[NexusStreamGpuHooksV6C] = None,
    v7_hooks: Optional[NexusStreamGpuHooksV7C] = None,
    *,
    cloud_owner: Any = None,
) -> int:
    """Thin wrapper over `nexus_streaming_runtime_attach_gpu_v7` with V6..V1 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.attach_gpu_v7(
            base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks, v6_hooks, v7_hooks, cloud_owner=cloud_owner
        )
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_attach_gpu_v7",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuHooksC),
        ctypes.POINTER(NexusStreamGpuHooksV2C),
        ctypes.POINTER(NexusStreamGpuHooksV3C),
        ctypes.POINTER(NexusStreamGpuHooksV4C),
        ctypes.POINTER(NexusStreamGpuHooksV5C),
        ctypes.POINTER(NexusStreamGpuHooksV6C),
        ctypes.POINTER(NexusStreamGpuHooksV7C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return streaming_runtime_attach_gpu_v6(
            rt, base_hooks, v2_hooks, v3_hooks, v4_hooks, v5_hooks, v6_hooks, cloud_owner=cloud_owner
        )
    eff_v3 = v3_hooks
    eff_v2 = v2_hooks if v2_hooks is not None else (eff_v3.v2 if eff_v3 is not None else None)
    eff_base = base_hooks if base_hooks is not None else (eff_v2.base if eff_v2 is not None else None)
    rc = int(
        fn(
            ctypes.c_void_p(raw_h),
            None if eff_base is None else ctypes.byref(eff_base),
            None if eff_v2 is None else ctypes.byref(eff_v2),
            None if eff_v3 is None else ctypes.byref(eff_v3),
            None if v4_hooks is None else ctypes.byref(v4_hooks),
            None if v5_hooks is None else ctypes.byref(v5_hooks),
            None if v6_hooks is None else ctypes.byref(v6_hooks),
            None if v7_hooks is None else ctypes.byref(v7_hooks),
        )
    )
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_attach_gpu_v7 failed rc={rc}")
    return rc


def streaming_runtime_get_gpu_stats_v9(
    rt: NativeStreamingRuntime | int | ctypes.c_void_p,
) -> dict[str, Any]:
    """Thin wrapper over `nexus_streaming_runtime_get_gpu_stats_v9` with V8 fallback."""
    if isinstance(rt, NativeStreamingRuntime):
        return rt.gpu_stats_v9()
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_streaming_runtime_get_gpu_stats_v9",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(NexusStreamGpuStatsV9C),
    )
    raw_h = _extract_raw_ptr(rt)
    if fn is None or not raw_h:
        return _stream_gpu_stats_v9_to_dict(None, v8_base=streaming_runtime_get_gpu_stats_v8(rt))
    st = NexusStreamGpuStatsV9C()
    rc = int(fn(ctypes.c_void_p(raw_h), ctypes.byref(st)))
    if rc != 0:
        raise RuntimeError(f"nexus_streaming_runtime_get_gpu_stats_v9 failed rc={rc}")
    return _stream_gpu_stats_v9_to_dict(st)


def _validate_out_buf(
    buf: Any,
    *,
    dtype: np.dtype[Any],
    min_elems: int,
    name: str,
) -> np.ndarray:
    if not isinstance(buf, np.ndarray):
        raise TypeError(f"{name} must be a writable C-contiguous numpy.ndarray")
    if buf.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {buf.dtype}")
    if not buf.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not buf.flags.writeable:
        raise ValueError(f"{name} must be writeable")
    if int(buf.size) < int(min_elems):
        raise ValueError(f"{name} has {buf.size} elements, need at least {min_elems}")
    return buf


def _validate_in_f32_buf(buf: Any, *, min_elems: int, name: str) -> tuple[Any, np.ndarray]:
    arr = np.ascontiguousarray(buf, dtype=np.float32)
    if int(arr.size) < int(min_elems):
        raise ValueError(f"{name} has {arr.size} elements, need at least {min_elems}")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr


def _validate_in_u8_buf(buf: Any, *, min_bytes: int, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(buf, dtype=np.uint8)
    if int(arr.nbytes) < int(min_bytes):
        raise ValueError(f"{name} has {arr.nbytes} bytes, need at least {min_bytes}")
    return arr


def nexus_q4_k_gemm_q8k_f32(
    w_q4_k: Any,
    rows: int,
    cols: int,
    x_f32: Any,
    y_f32: Any,
    m: int,
) -> Optional[int]:
    """Safe binding for `nexus_q4_k_gemm_q8k_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_q4_k_gemm_q8k_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    )
    if fn is None:
        return None
    r, c, mm = int(rows), int(cols), int(m)
    if r <= 0 or c <= 0 or mm <= 0 or (c % 256) != 0:
        raise ValueError(f"Invalid Q4_K Q8_K shape: rows={r}, cols={c}, m={mm}")
    w_arr = _validate_in_u8_buf(w_q4_k, min_bytes=r * (c // 256) * 144, name="w_q4_k")
    x_ptr, _kx = _validate_in_f32_buf(x_f32, min_elems=mm * c, name="x_f32")
    y_arr = _validate_out_buf(y_f32, dtype=np.dtype(np.float32), min_elems=mm * r, name="y_f32")
    y_ptr = y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return int(
        fn(
            ctypes.c_void_p(w_arr.ctypes.data),
            ctypes.c_uint32(r),
            ctypes.c_uint32(c),
            x_ptr,
            y_ptr,
            ctypes.c_uint32(mm),
        )
    )


def nexus_q6_k_gemm_q8k_f32(
    w_q6_k: Any,
    rows: int,
    cols: int,
    x_f32: Any,
    y_f32: Any,
    m: int,
) -> Optional[int]:
    """Safe binding for `nexus_q6_k_gemm_q8k_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_q6_k_gemm_q8k_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    )
    if fn is None:
        return None
    r, c, mm = int(rows), int(cols), int(m)
    if r <= 0 or c <= 0 or mm <= 0 or (c % 256) != 0:
        raise ValueError(f"Invalid Q6_K Q8_K shape: rows={r}, cols={c}, m={mm}")
    w_arr = _validate_in_u8_buf(w_q6_k, min_bytes=r * (c // 256) * 210, name="w_q6_k")
    x_ptr, _kx = _validate_in_f32_buf(x_f32, min_elems=mm * c, name="x_f32")
    y_arr = _validate_out_buf(y_f32, dtype=np.dtype(np.float32), min_elems=mm * r, name="y_f32")
    y_ptr = y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return int(
        fn(
            ctypes.c_void_p(w_arr.ctypes.data),
            ctypes.c_uint32(r),
            ctypes.c_uint32(c),
            x_ptr,
            y_ptr,
            ctypes.c_uint32(mm),
        )
    )


def nexus_mxfp4_pack(
    w_f32: Any,
    rows: int,
    cols: int,
    out_mxfp4: Any,
) -> Optional[int]:
    """Safe binding for `nexus_mxfp4_pack` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_mxfp4_pack",
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    if fn is None:
        return None
    r, c = int(rows), int(cols)
    if r <= 0 or c <= 0 or (c % 32) != 0:
        raise ValueError(f"Invalid MXFP4 shape: rows={r}, cols={c} (cols must be multiple of 32)")
    need_bytes = r * (c // 32) * 17
    w_ptr, _kw = _validate_in_f32_buf(w_f32, min_elems=r * c, name="w_f32")
    out_arr = _validate_out_buf(out_mxfp4, dtype=np.dtype(np.uint8), min_elems=need_bytes, name="out_mxfp4")
    return int(fn(w_ptr, ctypes.c_uint32(r), ctypes.c_uint32(c), ctypes.c_void_p(out_arr.ctypes.data)))


def nexus_mxfp4_dequant_f32(
    w_mxfp4: Any,
    rows: int,
    cols: int,
    out_f32: Any,
) -> Optional[int]:
    """Safe binding for `nexus_mxfp4_dequant_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_mxfp4_dequant_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    )
    if fn is None:
        return None
    r, c = int(rows), int(cols)
    if r <= 0 or c <= 0 or (c % 32) != 0:
        raise ValueError(f"Invalid MXFP4 shape: rows={r}, cols={c} (cols must be multiple of 32)")
    w_arr = _validate_in_u8_buf(w_mxfp4, min_bytes=r * (c // 32) * 17, name="w_mxfp4")
    out_arr = _validate_out_buf(out_f32, dtype=np.dtype(np.float32), min_elems=r * c, name="out_f32")
    out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return int(
        fn(
            ctypes.c_void_p(w_arr.ctypes.data),
            ctypes.c_uint32(r),
            ctypes.c_uint32(c),
            out_ptr,
        )
    )


def nexus_mxfp4_gemm_f32(
    w_mxfp4: Any,
    rows: int,
    cols: int,
    x_f32: Any,
    y_f32: Any,
    m: int,
) -> Optional[int]:
    """Safe binding for `nexus_mxfp4_gemm_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    fn = _cfunc(
        lib,
        "nexus_mxfp4_gemm_f32",
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    )
    if fn is None:
        return None
    r, c, mm = int(rows), int(cols), int(m)
    if r <= 0 or c <= 0 or mm <= 0 or (c % 32) != 0:
        raise ValueError(f"Invalid MXFP4 GEMM shape: rows={r}, cols={c}, m={mm}")
    w_arr = _validate_in_u8_buf(w_mxfp4, min_bytes=r * (c // 32) * 17, name="w_mxfp4")
    x_ptr, _kx = _validate_in_f32_buf(x_f32, min_elems=mm * c, name="x_f32")
    y_arr = _validate_out_buf(y_f32, dtype=np.dtype(np.float32), min_elems=mm * r, name="y_f32")
    y_ptr = y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return int(
        fn(
            ctypes.c_void_p(w_arr.ctypes.data),
            ctypes.c_uint32(r),
            ctypes.c_uint32(c),
            x_ptr,
            y_ptr,
            ctypes.c_uint32(mm),
        )
    )


def nexus_deltanet_chunk_wy_f32(
    x_td: Any,
    T: int,
    H: int,
    num_heads: int,
    d_k: int,
    d_v: int,
    w_fused: Any,
    conv_width: int,
    conv_w: Any,
    conv_state: Any,
    s_state: Any,
    a_log_or_null: Any,
    dt_bias_or_null: Any,
    norm_w_or_null: Any,
    rms_eps: float,
    w_out: Any,
    out_td: Any,
    chunk_size: int = 64,
) -> Optional[int]:
    """Safe binding for `nexus_deltanet_chunk_wy_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    f32_p = ctypes.POINTER(ctypes.c_float)
    fn = _cfunc(
        lib,
        "nexus_deltanet_chunk_wy_f32",
        ctypes.c_int32,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        f32_p,
        ctypes.c_uint32,
        f32_p,
        f32_p,
        f32_p,
        f32_p,
        f32_p,
        f32_p,
        ctypes.c_float,
        f32_p,
        f32_p,
        ctypes.c_uint32,
    )
    if fn is None:
        return None
    t_n, h_n, nh, dk, dv, cw = int(T), int(H), int(num_heads), int(d_k), int(d_v), int(conv_width)
    if t_n <= 0 or h_n <= 0 or nh <= 0 or dk <= 0 or dv <= 0:
        raise ValueError(f"Invalid DeltaNet dims: T={t_n}, H={h_n}, nh={nh}, dk={dk}, dv={dv}")
    qkv_dim = nh * (2 * dk + dv)
    fused_rows = qkv_dim + nh * dv + 2 * nh
    null_f = f32_p()

    def _opt_in_fp(arr: Any, min_elems: int, nm: str) -> tuple[Any, Any]:
        if arr is None:
            return null_f, None
        return _validate_in_f32_buf(arr, min_elems=min_elems, name=nm)

    def _opt_out_fp(arr: Any, min_elems: int, nm: str) -> tuple[Any, Any]:
        if arr is None:
            return null_f, None
        buf = _validate_out_buf(arr, dtype=np.dtype(np.float32), min_elems=min_elems, name=nm)
        return buf.ctypes.data_as(f32_p), buf

    px, _kx = _validate_in_f32_buf(x_td, min_elems=t_n * h_n, name="x_td")
    pwf, _kwf = _validate_in_f32_buf(w_fused, min_elems=fused_rows * h_n, name="w_fused")
    pcw, _kcw = _opt_in_fp(conv_w, qkv_dim * cw if cw > 0 else 0, "conv_w")
    pcs, _kcs = _opt_out_fp(conv_state, qkv_dim * max(0, cw - 1), "conv_state")
    pss, _kss = _opt_out_fp(s_state, nh * dk * dv, "s_state")
    pal, _kal = _opt_in_fp(a_log_or_null, nh, "a_log_or_null")
    pdt, _kdt = _opt_in_fp(dt_bias_or_null, nh, "dt_bias_or_null")
    pnw, _knw = _opt_in_fp(norm_w_or_null, dv, "norm_w_or_null")
    pwo, _kwo = _validate_in_f32_buf(w_out, min_elems=h_n * (nh * dv), name="w_out")
    out_arr = _validate_out_buf(out_td, dtype=np.dtype(np.float32), min_elems=t_n * h_n, name="out_td")
    po = out_arr.ctypes.data_as(f32_p)
    return int(
        fn(
            px,
            ctypes.c_uint32(t_n),
            ctypes.c_uint32(h_n),
            ctypes.c_uint32(nh),
            ctypes.c_uint32(dk),
            ctypes.c_uint32(dv),
            pwf,
            ctypes.c_uint32(cw),
            pcw,
            pcs,
            pss,
            pal,
            pdt,
            pnw,
            ctypes.c_float(float(rms_eps)),
            pwo,
            po,
            ctypes.c_uint32(int(chunk_size)),
        )
    )


def nexus_lora_apply_f32(
    x_f32: Any,
    lora_a_f32: Any,
    lora_b_f32: Any,
    y_f32: Any,
    m: int,
    in_dim: int,
    rank: int,
    out_dim: int,
    scale: float,
) -> Optional[int]:
    """Safe binding for `nexus_lora_apply_f32` (returns None if DLL lacks symbol)."""
    lib = _get_core_lib()
    f32_p = ctypes.POINTER(ctypes.c_float)
    fn = _cfunc(
        lib,
        "nexus_lora_apply_f32",
        ctypes.c_int32,
        f32_p,
        f32_p,
        f32_p,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
    )
    if fn is None:
        return None
    mm, idim, rk, odim = int(m), int(in_dim), int(rank), int(out_dim)
    if mm <= 0 or idim <= 0 or odim <= 0 or rk < 1 or rk > 64:
        raise ValueError(f"Invalid LoRA apply dims: m={mm}, in_dim={idim}, rank={rk}, out_dim={odim}")
    px, _kx = _validate_in_f32_buf(x_f32, min_elems=mm * idim, name="x_f32")
    pa, _ka = _validate_in_f32_buf(lora_a_f32, min_elems=rk * idim, name="lora_a_f32")
    pb, _kb = _validate_in_f32_buf(lora_b_f32, min_elems=odim * rk, name="lora_b_f32")
    y_arr = _validate_out_buf(y_f32, dtype=np.dtype(np.float32), min_elems=mm * odim, name="y_f32")
    py = y_arr.ctypes.data_as(f32_p)
    return int(
        fn(
            px,
            pa,
            pb,
            py,
            ctypes.c_uint32(mm),
            ctypes.c_uint32(idim),
            ctypes.c_uint32(rk),
            ctypes.c_uint32(odim),
            ctypes.c_float(float(scale)),
        )
    )
