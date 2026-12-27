"""Standalone Zero-RAM Disk Context Offloader (NEXUS v29.0).

Requires only ``numpy`` and the Python standard library. Optional C++20
acceleration (via ``nexus.native_ffi``), ``torch``, and ``transformers``
bridges are probed lazily.
"""

from __future__ import annotations

from .codecs import (
    CODEC_NAMES,
    CODEC_QUANT_Q4_0,
    CODEC_QUANT_Q8,
    CODEC_RANS_LOHI,
    CODEC_RAW,
    CODEC_ZEXP_SPLIT,
    CODEC_ZLIB,
    DiskContextError,
    KVCacheCorruptionError,
    MODE_BF16_EXACT,
    MODE_FP16,
    MODE_FP32_EXACT,
    MODE_FWHT_Q4,
    MODE_INT8,
    MODE_K8V4,
    VALID_MODES,
    bf16_u16_to_f32,
    cert_prune_hybrid,
    compute_kv_page_stats,
    decode_kv_page,
    decode_kv_page_bf16_u16,
    encode_kv_page,
    f32_to_bf16_u16,
    probe_native_capabilities,
)
from .engine import (
    DiskContextConfig,
    DiskContextStore,
    MultiLayerDiskContext,
    TIER_L1_RAM,
    TIER_L2_COMPRESSED,
    TIER_L3_DISK,
    TIER_OPEN,
)
from .lba_vault import LbaKvVault, PageRecord, RawPageFrame
from .radix_tree import DiskPrefixRadixTree, PrefixMatch

__version__ = "29.0.0"

__all__ = [
    "CODEC_NAMES",
    "CODEC_QUANT_Q4_0",
    "CODEC_QUANT_Q8",
    "CODEC_RANS_LOHI",
    "CODEC_RAW",
    "CODEC_ZEXP_SPLIT",
    "CODEC_ZLIB",
    "DiskContextConfig",
    "DiskContextError",
    "DiskContextStore",
    "DiskPrefixRadixTree",
    "KVCacheCorruptionError",
    "LbaKvVault",
    "MODE_BF16_EXACT",
    "MODE_FP16",
    "MODE_FP32_EXACT",
    "MODE_FWHT_Q4",
    "MODE_INT8",
    "MODE_K8V4",
    "MultiLayerDiskContext",
    "PageRecord",
    "PrefixMatch",
    "RawPageFrame",
    "TIER_L1_RAM",
    "TIER_L2_COMPRESSED",
    "TIER_L3_DISK",
    "TIER_OPEN",
    "VALID_MODES",
    "__version__",
    "bf16_u16_to_f32",
    "cert_prune_hybrid",
    "compute_kv_page_stats",
    "decode_kv_page",
    "decode_kv_page_bf16_u16",
    "encode_kv_page",
    "f32_to_bf16_u16",
    "probe_native_capabilities",
]
