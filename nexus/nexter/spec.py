"""NEXUS v42.0 OMEGA — Nexter v5.1 Formal Specification.

Defines fundamental thermodynamic constants, the symmetric monoidal category
``(NexterCat_4, tensor, I)`` via ``NexterVector``, the exact 48-byte
64-bit-LBA-safe ``NexterBlockDescriptor``, canonical codec/flag/capability
constants aligned with the native C/C++ ABI v3, provenance/tier enums,
OS RAM/CPU/ISA/plugin probing helpers, and real host hardware detection with
zero hardcoded desktop assumptions.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import struct
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict

from nexus.core.planner import HardwareProfile

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Fundamental physical constants (SI 2019 exact redefinition)
# ---------------------------------------------------------------------------
K_B: float = 1.380649e-23
HBAR: float = 1.054571817e-34
T_ROOM_K: float = 300.0
E_LANDAUER_300K_J: float = K_B * T_ROOM_K * math.log(2.0)  # ~2.871e-21 J
ML_OPS_PER_J: float = 2.0 / (math.pi * HBAR)  # ~6.037e33 ops/J

# ---------------------------------------------------------------------------
# Block descriptor flags, codec identifiers, and residency bitmasks
# ---------------------------------------------------------------------------
FLAG_IMMUTABLE: int = 1 << 0
FLAG_PINNED: int = 1 << 1
FLAG_COMPRESSED: int = 1 << 2
FLAG_INPLACE_CPU: int = 1 << 3
FLAG_SCRATCH_READY: int = 1 << 4
FLAG_ZEXP_SPLIT: int = 1 << 5
FLAG_BF16_X12: int = 1 << 6
FLAG_ZERO_RAM_REPACK: int = 1 << 7
FLAG_PREFIX_DELTA: int = 1 << 8
FLAG_VERIFIED_CRC32: int = 1 << 9
FLAG_DEDUP_SHARED: int = 1 << 10
FLAG_NXAR_V9: int = 1 << 11
FLAG_DELTA_BP_P5: int = 1 << 12

CODEC_RAW: int = 0
CODEC_ZLIB: int = 1
CODEC_ZSTD: int = 2
CODEC_ZEXP_SPLIT: int = 3
CODEC_DELTA_BP: int = 4
CODEC_RANS_LOHI: int = 5
CODEC_NXAR_RANS: int = CODEC_RANS_LOHI
CODEC_QUANT_Q8: int = 6
CODEC_QUANT_Q4_0: int = 7
CODEC_QUANT_Q4_K: int = 8
CODEC_QUANT_IQ4_XS: int = 9
CODEC_QUANT_TMAC_Q2: int = 10
CODEC_ZEXP_COMPACT: int = 11
CODEC_QUANT_Q6_K: int = 12
CODEC_QUANT_IQ2_XXS: int = 13
CODEC_QUANT_IQ2_XS: int = 14
CODEC_QUANT_IQ1_S: int = 15
CODEC_QUANT_IQ3_S: int = 16
CODEC_QUANT_Q4_0_4X4: int = 17
CODEC_NXAR_V9: int = 18
CODEC_DELTA_BP_P5: int = 19
CODEC_NXPS4200: int = 20
CODEC_NXQ4_H: int = 21
CODEC_NXQ2_H: int = 22
CODEC_NXQ2_E8: int = 23
CODEC_NXQ_MIX: int = 24
CODEC_NXAR_QUANT: int = 25

CODEC_NAMES: Dict[int, str] = {
    CODEC_RAW: "RAW_BYPASS",
    CODEC_ZLIB: "ZLIB",
    CODEC_ZSTD: "ZSTD",
    CODEC_ZEXP_SPLIT: "ZEXP_SPLIT",
    CODEC_DELTA_BP: "DELTA_BP",
    CODEC_RANS_LOHI: "NXAR_RANS_LOHI",
    CODEC_QUANT_Q8: "Q8_0",
    CODEC_QUANT_Q4_0: "Q4_0",
    CODEC_QUANT_Q4_K: "Q4_K",
    CODEC_QUANT_IQ4_XS: "IQ4_XS",
    CODEC_QUANT_TMAC_Q2: "TMAC_Q2",
    CODEC_ZEXP_COMPACT: "ZEXP_COMPACT",
    CODEC_QUANT_Q6_K: "Q6_K",
    CODEC_QUANT_IQ2_XXS: "IQ2_XXS",
    CODEC_QUANT_IQ2_XS: "IQ2_XS",
    CODEC_QUANT_IQ1_S: "IQ1_S",
    CODEC_QUANT_IQ3_S: "IQ3_S",
    CODEC_QUANT_Q4_0_4X4: "Q4_0_4X4",
    CODEC_NXAR_V9: "NXAR_V9",
    CODEC_DELTA_BP_P5: "DELTA_BP_P5",
    CODEC_NXPS4200: "NXPS4200",
    CODEC_NXQ4_H: "NXQ4_H",
    CODEC_NXQ2_H: "NXQ2_H",
    CODEC_NXQ2_E8: "NXQ2_E8",
    CODEC_NXQ_MIX: "NXQ_MIX",
    CODEC_NXAR_QUANT: "NXAR_QUANT",
}

# Exact block_bytes * 8 / block_elems for quantized codecs + nominal lossless rates (bpw)
CODEC_BPW: Dict[int, float] = {
    CODEC_RAW: 16.0,
    CODEC_ZLIB: 12.0,
    CODEC_ZSTD: 11.5,
    CODEC_ZEXP_SPLIT: 11.2,
    CODEC_DELTA_BP: 9.5,
    CODEC_RANS_LOHI: 10.9,
    CODEC_QUANT_Q8: 8.5,
    CODEC_QUANT_Q4_0: 4.5,
    CODEC_QUANT_Q4_K: 4.5,
    CODEC_QUANT_IQ4_XS: 4.25,
    CODEC_QUANT_TMAC_Q2: 2.25,
    CODEC_ZEXP_COMPACT: 10.9,
    CODEC_QUANT_Q6_K: 6.5625,
    CODEC_QUANT_IQ2_XXS: 2.0625,
    CODEC_QUANT_IQ2_XS: 2.3125,
    CODEC_QUANT_IQ1_S: 1.5625,
    CODEC_QUANT_IQ3_S: 3.4375,
    CODEC_QUANT_Q4_0_4X4: 4.5,
    CODEC_NXAR_V9: 10.7,
    CODEC_DELTA_BP_P5: 8.5,
    CODEC_NXPS4200: 8.5,
    CODEC_NXQ4_H: 4.5,
    CODEC_NXQ2_H: 2.5,
    CODEC_NXQ2_E8: 2.5,
    CODEC_NXQ_MIX: 3.0,
    CODEC_NXAR_QUANT: 3.5,
}

# Required inner-dimension element alignment for each codec
CODEC_BLOCK_ALIGN: Dict[int, int] = {
    CODEC_RAW: 1,
    CODEC_ZLIB: 1,
    CODEC_ZSTD: 1,
    CODEC_ZEXP_SPLIT: 1,
    CODEC_DELTA_BP: 1,
    CODEC_RANS_LOHI: 1,
    CODEC_QUANT_Q8: 32,
    CODEC_QUANT_Q4_0: 32,
    CODEC_QUANT_Q4_K: 256,
    CODEC_QUANT_IQ4_XS: 256,
    CODEC_QUANT_TMAC_Q2: 64,
    CODEC_ZEXP_COMPACT: 1,
    CODEC_QUANT_Q6_K: 256,
    CODEC_QUANT_IQ2_XXS: 256,
    CODEC_QUANT_IQ2_XS: 256,
    CODEC_QUANT_IQ1_S: 256,
    CODEC_QUANT_IQ3_S: 256,
    CODEC_QUANT_Q4_0_4X4: 32,
    CODEC_NXAR_V9: 1,
    CODEC_DELTA_BP_P5: 1,
    CODEC_NXPS4200: 1,
    CODEC_NXQ4_H: 32,
    CODEC_NXQ2_H: 32,
    CODEC_NXQ2_E8: 32,
    CODEC_NXQ_MIX: 32,
    CODEC_NXAR_QUANT: 32,
}

# Hardcoded 1-to-1 bijection between Nexter quantized codec IDs and GGML/NEXUS qtypes
_CODEC_TO_QTYPE: Dict[int, int] = {
    CODEC_QUANT_Q4_0: 2,
    CODEC_QUANT_Q8: 8,
    CODEC_QUANT_Q4_K: 12,
    CODEC_QUANT_Q6_K: 14,
    CODEC_QUANT_IQ2_XXS: 16,
    CODEC_QUANT_IQ2_XS: 17,
    CODEC_QUANT_IQ1_S: 19,
    CODEC_QUANT_IQ3_S: 21,
    CODEC_QUANT_IQ4_XS: 23,
    CODEC_QUANT_TMAC_Q2: 42,
    CODEC_QUANT_Q4_0_4X4: 100,
    CODEC_NXQ4_H: 40,
    CODEC_NXQ2_H: 41,
    CODEC_NXQ2_E8: 43,
    CODEC_NXQ_MIX: 44,
}
_QTYPE_TO_CODEC: Dict[int, int] = {qt: cid for cid, qt in _CODEC_TO_QTYPE.items()}


def codec_to_qtype(codec_id: int) -> int | None:
    """Return the native GGML/NEXUS quantization type ID for ``codec_id``, if quantized."""
    return _CODEC_TO_QTYPE.get(int(codec_id))


def qtype_to_codec(qtype: int) -> int | None:
    """Return the Nexter ``CODEC_*`` identifier corresponding to ``qtype``, if mapped."""
    return _QTYPE_TO_CODEC.get(int(qtype))


# ABI v3 GPU backend capability bitmask (matches omni_cloud/src/cloud/nexus_gpu_plugin_abi.h)
GPU_CAP_QUANT: int = 1 << 0
GPU_CAP_BF16_IO: int = 1 << 1
GPU_CAP_FUSED_FFN: int = 1 << 2
GPU_CAP_FFN_CHAIN: int = 1 << 3
GPU_CAP_ASYNC_SPLIT: int = 1 << 4
GPU_CAP_P2P_DIRECT: int = 1 << 5
GPU_CAP_U32_BUF: int = 1 << 6
GPU_CAP_BATCH_DECODE: int = 1 << 7
GPU_CAP_TREE_MASK: int = 1 << 8
GPU_CAP_MLA: int = 1 << 9
GPU_CAP_GROUPED_MOE: int = 1 << 10
GPU_CAP_IQ2_XXS: int = 1 << 11
GPU_CAP_IQ3_S: int = 1 << 12
GPU_CAP_CUDA_GRAPH: int = 1 << 13
GPU_CAP_HIP_ROCM: int = 1 << 14
GPU_CAP_SYCL_ONEAPI: int = 1 << 15

GPU_CAP_NAMES: Dict[int, str] = {
    GPU_CAP_QUANT: "QUANT",
    GPU_CAP_BF16_IO: "BF16_IO",
    GPU_CAP_FUSED_FFN: "FUSED_FFN",
    GPU_CAP_FFN_CHAIN: "FFN_CHAIN",
    GPU_CAP_ASYNC_SPLIT: "ASYNC_SPLIT",
    GPU_CAP_P2P_DIRECT: "P2P_DIRECT",
    GPU_CAP_U32_BUF: "U32_BUF",
    GPU_CAP_BATCH_DECODE: "BATCH_DECODE",
    GPU_CAP_TREE_MASK: "TREE_MASK",
    GPU_CAP_MLA: "MLA",
    GPU_CAP_GROUPED_MOE: "GROUPED_MOE",
    GPU_CAP_IQ2_XXS: "IQ2_XXS",
    GPU_CAP_IQ3_S: "IQ3_S",
    GPU_CAP_CUDA_GRAPH: "CUDA_GRAPH",
    GPU_CAP_HIP_ROCM: "HIP_ROCM",
    GPU_CAP_SYCL_ONEAPI: "SYCL_ONEAPI",
}


def decode_gpu_capabilities(cap_mask: int) -> list[str]:
    """Decode an ABI v3 GPU capability bitmask into canonical flag names."""
    mask = int(cap_mask)
    return [name for bit, name in GPU_CAP_NAMES.items() if (mask & bit) != 0]


RES_VRAM_HOT: int = 1 << 0
RES_VRAM_WARM: int = 1 << 1
RES_VRAM_SCRATCH: int = 1 << 2
RES_RAM: int = 1 << 3
RES_NVME: int = 1 << 4
RES_REMOTE: int = 1 << 5

# Exact 48-byte packed descriptor struct with 64-bit phys_addr_or_lba (>4 GiB safe):
#   Q nexter_id (8)         | I logical_size_bytes (4) | I physical_size_bytes (4)
#   H flags (2)             | B codec_id (1)           | B entropy_q8 (1)
#   B residency_mask (1)    | B pin_epoch (1)          | H refcount (2)
#   I owner_node_id (4)     | Q phys_addr_or_lba (8)   | Q version_epoch (8)
#   I crc32 (4)  -->  total = 48 bytes
BLOCK_DESC_STRUCT = struct.Struct("<QIIHBBBBHIQQI")
if BLOCK_DESC_STRUCT.size != 48:  # pragma: no cover
    raise RuntimeError(f"Expected 48-byte descriptor struct, got {BLOCK_DESC_STRUCT.size}")


# ---------------------------------------------------------------------------
# Epistemic provenance & placement tier enums
# ---------------------------------------------------------------------------
class MeasurementTag(str, Enum):
    """Provenance tag attached to every reported telemetry dimension."""

    MEASURED = "MEASURED"
    BOUNDED = "BOUNDED"
    SIMULATED = "SIMULATED"
    UNAVAILABLE = "UNAVAILABLE"


class TierPolicy(str, Enum):
    """Canonical storage/compute residency tiers."""

    HOT_VRAM = "HOT_VRAM"
    HOT_RAM = "HOT_RAM"
    COLD_NXAR = "COLD_NXAR"
    COLD_RAW = "COLD_RAW"
    COLD_SSD_KV = "COLD_SSD_KV"
    REMOTE = "REMOTE"

    def to_residency_mask(self) -> int:
        if self is TierPolicy.HOT_VRAM:
            return RES_VRAM_HOT
        if self is TierPolicy.HOT_RAM:
            return RES_RAM
        if self in (TierPolicy.COLD_NXAR, TierPolicy.COLD_RAW, TierPolicy.COLD_SSD_KV):
            return RES_NVME
        return RES_REMOTE

    @classmethod
    def from_residency_mask(cls, mask: int, codec_id: int = CODEC_RAW) -> TierPolicy:
        if mask & (RES_VRAM_HOT | RES_VRAM_WARM | RES_VRAM_SCRATCH):
            return cls.HOT_VRAM
        if mask & RES_RAM:
            return cls.HOT_RAM
        if mask & RES_REMOTE:
            return cls.REMOTE
        return cls.COLD_RAW if codec_id == CODEC_RAW else cls.COLD_NXAR


# ---------------------------------------------------------------------------
# Real OS RAM probe (psutil -> Win32 GlobalMemoryStatusEx -> POSIX sysconf)
# ---------------------------------------------------------------------------
class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def probe_os_memory() -> tuple[float, float, float, MeasurementTag]:
    """Return ``(used_gib, total_gib, used_fraction, tag)`` from OS telemetry."""
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            total_b = float(vm.total)
            avail_b = float(vm.available)
            used_b = max(0.0, total_b - avail_b)
            if total_b > 0.0:
                gib = 1024.0 ** 3
                return used_b / gib, total_b / gib, used_b / total_b, MeasurementTag.MEASURED
        except Exception:
            pass

    if os.name == "nt":
        try:
            stat = _WinMemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                total_b = float(stat.ullTotalPhys)
                avail_b = float(stat.ullAvailPhys)
                used_b = max(0.0, total_b - avail_b)
                if total_b > 0.0:
                    gib = 1024.0 ** 3
                    return used_b / gib, total_b / gib, used_b / total_b, MeasurementTag.MEASURED
        except Exception:
            pass
    else:
        try:
            page_sz = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            total_b = float(page_sz * phys_pages)
            avail_b = float(page_sz * avail_pages)
            used_b = max(0.0, total_b - avail_b)
            if total_b > 0.0:
                gib = 1024.0 ** 3
                return used_b / gib, total_b / gib, used_b / total_b, MeasurementTag.MEASURED
        except (OSError, ValueError, AttributeError):
            pass

    return 0.0, 0.0, 0.0, MeasurementTag.UNAVAILABLE


# ---------------------------------------------------------------------------
# Symmetric Monoidal Category Object: (NexterCat_4, (x), I)
# ---------------------------------------------------------------------------
_EXTENSIVE_FLOAT_TAGS: tuple[str, ...] = (
    "_vram_gib",
    "_ram_gib",
    "_flash_gib",
    "_vram_bw_gb_s",
    "_ram_bw_gb_s",
    "_flash_bw_gb_s",
    "_gpu_tflops",
)
_EXTENSIVE_INT_TAGS: tuple[str, ...] = (
    "_cores",
    "_host_cores",
    "_big_cores",
    "_little_cores",
    "_gpu_count",
)
_BITMASK_OR_TAGS: tuple[str, ...] = ("_gpu_capabilities",)
_BOOL_OR_TAGS: tuple[str, ...] = ("_has_tensor_cores",)
_BOOL_AND_TAGS: tuple[str, ...] = ("_is_weak_cpu_edge",)
_LIST_UNION_TAGS: tuple[str, ...] = ("_gpu_plugins_detected", "_gpu_backends")


def _merge_tags(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Combine metadata tags under symmetric monoidal composition."""
    merged: Dict[str, Any] = {**left, **right}
    for key in _EXTENSIVE_FLOAT_TAGS:
        if key in left or key in right:
            merged[key] = float(left.get(key, 0.0) or 0.0) + float(right.get(key, 0.0) or 0.0)
    for key in _EXTENSIVE_INT_TAGS:
        if key in left or key in right:
            merged[key] = int(left.get(key, 0) or 0) + int(right.get(key, 0) or 0)
    for key in _BOOL_OR_TAGS:
        if key in left or key in right:
            merged[key] = bool(left.get(key, False)) or bool(right.get(key, False))
    for key in _BITMASK_OR_TAGS:
        if key in left or key in right:
            merged[key] = int(left.get(key, 0) or 0) | int(right.get(key, 0) or 0)
    for key in _LIST_UNION_TAGS:
        if key in left or key in right:
            seen: list[Any] = []
            for src in (left.get(key) or (), right.get(key) or ()):
                items = (src,) if isinstance(src, (str, bytes)) else src
                for item in items:
                    if item not in seen:
                        seen.append(item)
            merged[key] = seen
    for key in _BOOL_AND_TAGS:
        in_l = key in left
        in_r = key in right
        if in_l and in_r:
            merged[key] = bool(left[key]) and bool(right[key])
        elif in_l:
            merged[key] = bool(left[key])
        elif in_r:
            merged[key] = bool(right[key])
    return merged


def _flatten_nexter_units(items: Iterable[Any]) -> list[NexterVector]:
    out: list[NexterVector] = []
    for item in items:
        if isinstance(item, NexterVector):
            out.append(item)
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes, dict)):
            for sub in item:
                if not isinstance(sub, NexterVector):
                    raise TypeError(f"Expected NexterVector element, got {type(sub).__name__}")
                out.append(sub)
        else:
            raise TypeError(f"Expected NexterVector or iterable of NexterVector, got {type(item).__name__}")
    return out


@dataclass(frozen=True)
class NexterVector:
    """Typed 8-component object in ``(NexterCat_4, tensor, I)``.

    Extensive dimensions:
      ``c_fp_tflops``, ``c_int_tops``, ``b_rw_gb_s``, ``m_cap_gib``, ``power_w``
    Intensive dimensions:
      ``l_lat_ns`` (max), ``e_op_pj`` (power / total compute),
      ``h_rep_bpb`` (capacity-weighted mean), ``tau_sync_ns`` (max)
    """

    c_fp_tflops: float = 0.0
    c_int_tops: float = 0.0
    b_rw_gb_s: float = 0.0
    m_cap_gib: float = 0.0
    l_lat_ns: float = 0.0
    e_op_pj: float = 0.0
    h_rep_bpb: float = 0.0
    tau_sync_ns: float = 0.0
    power_w: float | None = None
    label: str = "nexter-unit"
    tags: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        c_tot = self.c_fp_tflops + self.c_int_tops
        if self.power_w is None:
            derived_w = self.e_op_pj * c_tot if c_tot > 0.0 else 0.0
            object.__setattr__(self, "power_w", float(derived_w))
        elif self.e_op_pj == 0.0 and c_tot > 0.0 and self.power_w > 0.0:
            object.__setattr__(self, "e_op_pj", float(self.power_w) / c_tot)

    @classmethod
    def identity(cls) -> NexterVector:
        """Monoidal unit object ``I = (0, 0, 0, 0, 0, 0, 0, 0)``."""
        return cls(power_w=0.0, label="I")

    @property
    def total_compute_tops(self) -> float:
        return self.c_fp_tflops + self.c_int_tops

    @property
    def effective_capacity_gib(self) -> float:
        """Entropy-adjusted logical capacity (``raw * 8 / h_rep_bpb`` when ``h_rep > 0``)."""
        if self.m_cap_gib <= 0.0:
            return 0.0
        if self.h_rep_bpb <= 0.0:
            return self.m_cap_gib
        return self.m_cap_gib * (8.0 / self.h_rep_bpb)

    @property
    def nx_per_joule(self) -> float:
        """Thermodynamic efficiency in ops/J (0 when power or compute is zero)."""
        p_w = float(self.power_w or 0.0)
        if p_w <= 0.0 or self.total_compute_tops <= 0.0:
            return 0.0
        return (self.total_compute_tops * 1e12) / p_w

    @property
    def eta_landauer_300k(self) -> float:
        ops_j = self.nx_per_joule
        return ops_j * E_LANDAUER_300K_J if ops_j > 0.0 else 0.0

    @property
    def eta_margolus_levitin(self) -> float:
        ops_j = self.nx_per_joule
        return ops_j / ML_OPS_PER_J if ops_j > 0.0 else 0.0

    @property
    def orders_to_landauer(self) -> float | None:
        eta = self.eta_landauer_300k
        return -math.log10(eta) if eta > 0.0 else None

    @property
    def orders_to_margolus_levitin(self) -> float | None:
        eta = self.eta_margolus_levitin
        return -math.log10(eta) if eta > 0.0 else None

    def tensor(
        self,
        other: NexterVector,
        *,
        shared_bus_cap_gb_s: float | None = None,
    ) -> NexterVector:
        """Exact symmetric monoidal tensor product ``self (x) other``."""
        c_fp = self.c_fp_tflops + other.c_fp_tflops
        c_int = self.c_int_tops + other.c_int_tops
        c_tot = c_fp + c_int
        b_raw = self.b_rw_gb_s + other.b_rw_gb_s
        b_rw = min(b_raw, float(shared_bus_cap_gb_s)) if shared_bus_cap_gb_s is not None else b_raw
        m_cap = self.m_cap_gib + other.m_cap_gib
        p_w = float(self.power_w or 0.0) + float(other.power_w or 0.0)
        e_op = (p_w / c_tot) if c_tot > 0.0 else 0.0
        if m_cap > 0.0:
            h_rep = (self.m_cap_gib * self.h_rep_bpb + other.m_cap_gib * other.h_rep_bpb) / m_cap
        else:
            h_rep = 0.0
        l_lat = max(self.l_lat_ns, other.l_lat_ns)
        tau_sync = max(self.tau_sync_ns, other.tau_sync_ns)
        if self.label == "I":
            lbl = other.label
        elif other.label == "I":
            lbl = self.label
        else:
            lbl = f"{self.label}+{other.label}"
        return NexterVector(
            c_fp_tflops=c_fp,
            c_int_tops=c_int,
            b_rw_gb_s=b_rw,
            m_cap_gib=m_cap,
            l_lat_ns=l_lat,
            e_op_pj=e_op,
            h_rep_bpb=h_rep,
            tau_sync_ns=tau_sync,
            power_w=p_w,
            label=lbl,
            tags=_merge_tags(self.tags, other.tags),
        )

    def tensor_product(
        self,
        other: NexterVector,
        *,
        shared_bus_cap_gb_s: float | None = None,
    ) -> NexterVector:
        """Alias for ``tensor(other, shared_bus_cap_gb_s=...)``."""
        return self.tensor(other, shared_bus_cap_gb_s=shared_bus_cap_gb_s)

    def monoidal_compose(  # type: ignore[misc]
        first: Any = None,
        *others: Any,
        shared_bus_cap_gb_s: float | None = None,
        sync_overhead_ns: float = 0.0,
        kappa: float = 1.0,
        label: str | None = None,
    ) -> NexterVector:
        """Compose one or more ``NexterVector`` objects with optional bus cap and coupling ``kappa``.

        Supports both instance calls (``u1.monoidal_compose(u2, u3)``) and class calls
        (``NexterVector.monoidal_compose([u1, u2])``, ``NexterVector.monoidal_compose([])``).
        """
        kappa_f = float(kappa)
        if not math.isfinite(kappa_f) or kappa_f <= 0.0:
            raise ValueError(f"kappa must be finite and strictly positive, got {kappa!r}")
        sync_f = float(sync_overhead_ns)
        if not math.isfinite(sync_f) or sync_f < 0.0:
            raise ValueError(f"sync_overhead_ns must be finite and non-negative, got {sync_overhead_ns!r}")

        raw_args: list[Any] = []
        if first is not None:
            raw_args.append(first)
        raw_args.extend(others)
        units = _flatten_nexter_units(raw_args)

        if not units:
            base = NexterVector.identity()
            if label is None and sync_f == 0.0:
                return base
            return NexterVector(
                tau_sync_ns=sync_f,
                power_w=0.0,
                label=label if label is not None else "I",
            )

        acc = units[0]
        for u in units[1:]:
            acc = acc.tensor(u)

        b_rw = acc.b_rw_gb_s
        if shared_bus_cap_gb_s is not None:
            b_rw = min(b_rw, float(shared_bus_cap_gb_s))

        c_fp = acc.c_fp_tflops * kappa_f
        c_int = acc.c_int_tops * kappa_f
        b_rw = b_rw * kappa_f
        p_w = float(acc.power_w or 0.0)
        c_tot = c_fp + c_int
        e_op = (p_w / c_tot) if c_tot > 0.0 else 0.0
        tau_sync = acc.tau_sync_ns + sync_f
        lbl = label if label is not None else acc.label

        return NexterVector(
            c_fp_tflops=c_fp,
            c_int_tops=c_int,
            b_rw_gb_s=b_rw,
            m_cap_gib=acc.m_cap_gib,
            l_lat_ns=acc.l_lat_ns,
            e_op_pj=e_op,
            h_rep_bpb=acc.h_rep_bpb,
            tau_sync_ns=tau_sync,
            power_w=p_w,
            label=lbl,
            tags=dict(acc.tags),
        )

    def effective_decode_toks_ceiling(
        self,
        active_params: float,
        bpw: float,
        *,
        total_params: float | None = None,
        batch_m: int = 1,
        spec_accept_len: float = 1.0,
        prefix_hit_ratio: float = 0.0,
        active_tier: str = "auto",
        bw_efficiency: float = 0.85,
        compute_efficiency: float = 0.50,
        kv_bytes_per_tok: float = 0.0,
        context_len: int = 0,
    ) -> Dict[str, Any]:
        """Estimate honest roofline decode throughput ceiling across memory tiers."""
        active_p = float(active_params)
        if not math.isfinite(active_p) or active_p <= 0.0:
            raise ValueError(f"active_params must be finite and positive, got {active_params!r}")
        eff_bpw = float(bpw)
        if not math.isfinite(eff_bpw) or eff_bpw <= 0.0:
            raise ValueError(f"bpw must be finite and positive, got {bpw!r}")

        total_p = float(total_params) if total_params is not None else active_p
        total_p = max(total_p, active_p)
        m = max(1, int(batch_m))
        tau = max(1.0, float(spec_accept_len))
        p_hit = min(1.0, max(0.0, float(prefix_hit_ratio)))
        bw_eff = min(1.0, max(1e-6, float(bw_efficiency)))
        cmp_eff = min(1.0, max(1e-6, float(compute_efficiency)))
        kv_b = max(0.0, float(kv_bytes_per_tok))
        ctx = max(0, int(context_len))
        tier_req = str(active_tier or "auto").strip().lower()

        gib = 1024.0 ** 3
        weight_bytes_total = total_p * (eff_bpw / 8.0)
        weight_gib_total = weight_bytes_total / gib
        weight_bytes_active = active_p * (eff_bpw / 8.0)
        kv_bytes_total = kv_b * ctx * m
        total_footprint_gib = (weight_bytes_total + kv_bytes_total) / gib
        step_bytes = weight_bytes_active + kv_bytes_total
        step_flops = 2.0 * active_p * m

        t = self.tags
        vram_gib = max(0.0, float(t.get("_vram_gib", 0.0) or 0.0))
        ram_gib = max(0.0, float(t.get("_ram_gib", max(0.0, self.m_cap_gib - vram_gib)) or 0.0))
        flash_gib = max(0.0, float(t.get("_flash_gib", 0.0) or 0.0))
        vram_bw = max(0.0, float(t.get("_vram_bw_gb_s", 0.0) or 0.0))
        ram_bw = max(
            0.0,
            float(t.get("_ram_bw_gb_s", self.b_rw_gb_s if vram_gib <= 0.0 else 0.0) or 0.0),
        )
        flash_bw = max(0.0, float(t.get("_flash_bw_gb_s", 0.0) or 0.0))
        if vram_gib <= 0.0 and ram_gib <= 0.0 and flash_gib <= 0.0 and self.m_cap_gib > 0.0:
            ram_gib = self.m_cap_gib
            ram_bw = self.b_rw_gb_s

        if tier_req == "vram":
            p_vram, p_ram, p_flash = 1.0, 0.0, 0.0
            eff_bw_raw = vram_bw if vram_bw > 0.0 else self.b_rw_gb_s
        elif tier_req == "ram":
            p_vram, p_ram, p_flash = 0.0, 1.0, 0.0
            eff_bw_raw = ram_bw if ram_bw > 0.0 else self.b_rw_gb_s
        elif tier_req in ("flash", "nvme", "disk"):
            p_vram, p_ram, p_flash = 0.0, 0.0, 1.0
            eff_bw_raw = flash_bw if flash_bw > 0.0 else max(0.1, self.b_rw_gb_s)
        elif tier_req == "auto":
            need = max(1e-9, total_footprint_gib)
            p_vram = min(1.0, vram_gib / need) if (vram_gib > 0.0 and vram_bw > 0.0) else 0.0
            rem = 1.0 - p_vram
            p_ram = min(rem, ram_gib / need) if (ram_gib > 0.0 and ram_bw > 0.0) else 0.0
            p_flash = max(0.0, rem - p_ram)
            inv_bw = 0.0
            if p_vram > 0.0 and vram_bw > 0.0:
                inv_bw += p_vram / vram_bw
            if p_ram > 0.0 and ram_bw > 0.0:
                inv_bw += p_ram / ram_bw
            if p_flash > 0.0:
                fbw = flash_bw if flash_bw > 0.0 else max(0.1, self.b_rw_gb_s if (p_vram == 0.0 and p_ram == 0.0) else 1.5)
                inv_bw += p_flash / fbw
            eff_bw_raw = (1.0 / inv_bw) if inv_bw > 0.0 else self.b_rw_gb_s
        else:
            raise ValueError(f"Unknown active_tier={active_tier!r}; expected auto, vram, ram, or flash")

        eff_bw_gb_s = max(0.0, eff_bw_raw * bw_eff)
        eff_bw_b_s = eff_bw_gb_s * 1e9
        peak_tflops = self.c_fp_tflops if self.c_fp_tflops > 0.0 else self.c_int_tops
        eff_flops_s = max(0.0, peak_tflops * 1e12 * cmp_eff)

        arithmetic_intensity = (step_flops / step_bytes) if step_bytes > 0.0 else 0.0
        ridge_point = (eff_flops_s / eff_bw_b_s) if eff_bw_b_s > 0.0 else math.inf

        bw_steps_s = (eff_bw_b_s / step_bytes) if (eff_bw_b_s > 0.0 and step_bytes > 0.0) else 0.0
        cmp_steps_s = (eff_flops_s / step_flops) if (eff_flops_s > 0.0 and step_flops > 0.0) else 0.0
        steps_s = min(bw_steps_s, cmp_steps_s)
        bottleneck = "memory_bandwidth" if bw_steps_s <= cmp_steps_s else "compute"

        m1_step_bytes = weight_bytes_active + kv_b * ctx
        m1_step_flops = 2.0 * active_p
        m1_bw_s = (eff_bw_b_s / m1_step_bytes) if (eff_bw_b_s > 0.0 and m1_step_bytes > 0.0) else 0.0
        m1_cmp_s = (eff_flops_s / m1_step_flops) if (eff_flops_s > 0.0 and m1_step_flops > 0.0) else 0.0
        m1_ar_tok_s = min(m1_bw_s, m1_cmp_s)

        batched_tok_s = steps_s * m
        single_stream_tok_s = steps_s * tau
        ceiling_tok_s = steps_s * m * tau

        # For 16-bit BF16 weights, h_rep_bpb (bits/byte) scales to bits/weight via * 2.0
        shannon_lossless_floor_bpw = min(16.0, max(0.0, 2.0 * self.h_rep_bpb)) if self.h_rep_bpb > 0.0 else 16.0
        is_lossy_quant = eff_bpw < shannon_lossless_floor_bpw

        return {
            "p_vram": round(p_vram, 6),
            "p_ram": round(p_ram, 6),
            "p_flash": round(p_flash, 6),
            "effective_bw_gb_s": round(eff_bw_gb_s, 4),
            "weight_gib_total": round(weight_gib_total, 4),
            "total_footprint_gib": round(total_footprint_gib, 4),
            "m1_ar_tok_s": round(m1_ar_tok_s, 4),
            "batched_tok_s": round(batched_tok_s, 4),
            "single_stream_tok_s": round(single_stream_tok_s, 4),
            "ceiling_tok_s": round(ceiling_tok_s, 4),
            "levers": {
                "bpw_vs_bf16": round(16.0 / eff_bpw, 4),
                "moe_sparsity": round(total_p / active_p, 4),
                "batch_m_amortization": round(
                    (batched_tok_s / m1_ar_tok_s) if m1_ar_tok_s > 0.0 else float(m), 4
                ),
                "spec_accept_gain": round(tau, 4),
                "prefix_ttft_reuse": round(1.0 / max(1e-3, 1.0 - p_hit), 4),
            },
            "shannon_lossless_floor_bpw": round(shannon_lossless_floor_bpw, 4),
            "is_lossy_quant": bool(is_lossy_quant),
            "bottleneck": bottleneck,
            "arithmetic_intensity": round(arithmetic_intensity, 4),
            "ridge_point": round(ridge_point, 4) if math.isfinite(ridge_point) else None,
            "provenance": {
                "active_tier": tier_req,
                "vram_tag": str(t.get("vram", MeasurementTag.UNAVAILABLE.value)),
                "ram_tag": str(t.get("ram", MeasurementTag.UNAVAILABLE.value)),
                "disk_tag": str(t.get("disk", MeasurementTag.UNAVAILABLE.value)),
                "compute_tag": str(t.get("compute", MeasurementTag.BOUNDED.value)),
                "is_simulated_gpu": bool(t.get("_is_simulated_gpu", False)),
                "model": "roofline_harmonic_tier_ceiling",
            },
        }

    def to_hardware_profile(self) -> HardwareProfile:
        """Project this ``NexterVector`` onto ``nexus.core.planner.HardwareProfile``."""
        t = self.tags
        vram_gib = float(t.get("_vram_gib", 0.0))
        ram_gib = float(t.get("_ram_gib", max(0.0, self.m_cap_gib - vram_gib)))
        flash_gib = float(t.get("_flash_gib", 0.0))
        vram_bw = float(t.get("_vram_bw_gb_s", 0.0))
        ram_bw = float(t.get("_ram_bw_gb_s", self.b_rw_gb_s if vram_gib <= 0.0 else max(1.0, self.b_rw_gb_s * 0.25)))
        flash_bw = float(t.get("_flash_bw_gb_s", 2.0))
        lan_bw = float(t.get("_lan_bw_gb_s", 0.0))
        gpu_tflops = float(t.get("_gpu_tflops", self.c_fp_tflops))
        has_tc = bool(t.get("_has_tensor_cores", vram_gib > 0.0))
        return HardwareProfile(
            tier_id=self.label,
            vram_gib=max(0.0, vram_gib),
            vram_bw_gb_s=max(0.0, vram_bw),
            vram_lat_ns=200.0 if vram_gib > 0.0 else 0.0,
            ram_gib=max(0.0, ram_gib),
            ram_bw_gb_s=max(0.1, ram_bw),
            ram_lat_ns=max(1.0, float(self.l_lat_ns) if self.l_lat_ns > 0.0 else 80.0),
            flash_gib=max(0.0, flash_gib),
            flash_bw_gb_s=max(0.1, flash_bw),
            lan_bw_gb_s=max(0.0, lan_bw),
            gpu_tflops_fp16=max(0.0, gpu_tflops),
            has_tensor_cores=has_tc,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "c_fp_tflops": round(self.c_fp_tflops, 6),
            "c_int_tops": round(self.c_int_tops, 6),
            "b_rw_gb_s": round(self.b_rw_gb_s, 6),
            "m_cap_gib": round(self.m_cap_gib, 6),
            "effective_capacity_gib": round(self.effective_capacity_gib, 6),
            "l_lat_ns": round(self.l_lat_ns, 3),
            "e_op_pj": round(self.e_op_pj, 6),
            "h_rep_bpb": round(self.h_rep_bpb, 6),
            "tau_sync_ns": round(self.tau_sync_ns, 3),
            "power_w": round(float(self.power_w or 0.0), 4),
            "nx_per_joule": self.nx_per_joule,
            "orders_to_landauer": (
                round(self.orders_to_landauer, 4) if self.orders_to_landauer is not None else None
            ),
            "orders_to_margolus_levitin": (
                round(self.orders_to_margolus_levitin, 4)
                if self.orders_to_margolus_levitin is not None
                else None
            ),
            "tags": dict(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NexterVector:
        return cls(
            c_fp_tflops=float(data.get("c_fp_tflops", 0.0)),
            c_int_tops=float(data.get("c_int_tops", 0.0)),
            b_rw_gb_s=float(data.get("b_rw_gb_s", 0.0)),
            m_cap_gib=float(data.get("m_cap_gib", 0.0)),
            l_lat_ns=float(data.get("l_lat_ns", 0.0)),
            e_op_pj=float(data.get("e_op_pj", 0.0)),
            h_rep_bpb=float(data.get("h_rep_bpb", 0.0)),
            tau_sync_ns=float(data.get("tau_sync_ns", 0.0)),
            power_w=float(data["power_w"]) if data.get("power_w") is not None else None,
            label=str(data.get("label", "nexter-unit")),
            tags=dict(data.get("tags", {})),
        )


def coupling_kappa(r_true: float, r_1: float, r_2: float) -> float:
    """Operator composition coupling factor ``kappa(T1, T2) = R_true / (R1 * R2)``."""
    denom = float(r_1) * float(r_2)
    if denom <= 0.0:
        raise ValueError("Operator gains r_1 and r_2 must be strictly positive")
    return float(r_true) / denom


# ---------------------------------------------------------------------------
# Fixed 48-byte NexterBlockDescriptor (64-bit phys_addr_or_lba & version_epoch)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class NexterBlockDescriptor:
    """Exact 48-byte binary block descriptor (``<QIIHBBBBHIQQI``).

    Fixes the 32-bit LBA truncation bug by storing ``phys_addr_or_lba`` and
    ``version_epoch`` as full unsigned 64-bit integers and storing the payload
    CRC32 inside the trailing 32-bit word.
    """

    nexter_id: int
    logical_size_bytes: int
    physical_size_bytes: int
    flags: int = FLAG_IMMUTABLE
    codec_id: int = CODEC_RAW
    entropy_q8: int = 255
    residency_mask: int = RES_RAM
    pin_epoch: int = 0
    refcount: int = 1
    owner_node_id: int = 0
    phys_addr_or_lba: int = 0
    version_epoch: int = 1
    crc32: int = 0

    @staticmethod
    def hash_key_u64(key: str | bytes) -> int:
        raw = key.encode("utf-8") if isinstance(key, str) else bytes(key)
        digest = hashlib.sha256(raw).digest()
        return int.from_bytes(digest[:8], "little", signed=False)

    @property
    def sha256_prefix(self) -> str:
        return f"{self.nexter_id & 0xFFFFFFFFFFFFFFFF:016x}"

    @property
    def raw_len(self) -> int:
        return self.logical_size_bytes

    @property
    def stored_len(self) -> int:
        return self.physical_size_bytes

    @property
    def tier(self) -> TierPolicy:
        return TierPolicy.from_residency_mask(self.residency_mask, self.codec_id)

    @property
    def compression_ratio(self) -> float:
        return float(self.logical_size_bytes) / float(max(1, self.physical_size_bytes))

    @property
    def entropy_bpb(self) -> float:
        return (self.entropy_q8 / 255.0) * 8.0

    def pack(self) -> bytes:
        return BLOCK_DESC_STRUCT.pack(
            self.nexter_id & 0xFFFFFFFFFFFFFFFF,
            self.logical_size_bytes & 0xFFFFFFFF,
            self.physical_size_bytes & 0xFFFFFFFF,
            self.flags & 0xFFFF,
            self.codec_id & 0xFF,
            self.entropy_q8 & 0xFF,
            self.residency_mask & 0xFF,
            self.pin_epoch & 0xFF,
            self.refcount & 0xFFFF,
            self.owner_node_id & 0xFFFFFFFF,
            self.phys_addr_or_lba & 0xFFFFFFFFFFFFFFFF,
            self.version_epoch & 0xFFFFFFFFFFFFFFFF,
            self.crc32 & 0xFFFFFFFF,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> NexterBlockDescriptor:
        if len(buf) < BLOCK_DESC_STRUCT.size:
            raise ValueError(f"Expected at least {BLOCK_DESC_STRUCT.size} bytes, got {len(buf)}")
        return cls(*BLOCK_DESC_STRUCT.unpack_from(buf, 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sha256_prefix": self.sha256_prefix,
            "nexter_id": self.sha256_prefix,
            "raw_len": self.logical_size_bytes,
            "stored_len": self.physical_size_bytes,
            "logical_size_bytes": self.logical_size_bytes,
            "physical_size_bytes": self.physical_size_bytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "flags": self.flags,
            "codec_id": self.codec_id,
            "codec": CODEC_NAMES.get(self.codec_id, f"UNKNOWN_{self.codec_id}"),
            "entropy_q8": self.entropy_q8,
            "entropy_bpb_est": round(self.entropy_bpb, 3),
            "residency_mask": self.residency_mask,
            "tier": self.tier.value,
            "pin_epoch": self.pin_epoch,
            "refcount": self.refcount,
            "owner_node_id": self.owner_node_id,
            "phys_addr_or_lba": self.phys_addr_or_lba,
            "version_epoch": self.version_epoch,
            "crc32": f"{self.crc32 & 0xFFFFFFFF:08x}",
        }


# ---------------------------------------------------------------------------
# Dynamic Host Hardware Detection (zero hardcoded desktop assumptions)
# ---------------------------------------------------------------------------
_PLATFORM_STR_CACHE: str | None = None
_ISA_INFO_CACHE: Dict[str, Any] | None = None
_CPU_TOPO_CACHE: Dict[str, Any] | None = None
_PLUGIN_BACKENDS: tuple[str, ...] = ("cuda", "hip", "vulkan", "sycl", "mock")


def _fast_platform_string() -> str:
    """Return cached OS/arch string without slow WMI ``platform.platform()`` stalls."""
    global _PLATFORM_STR_CACHE
    if _PLATFORM_STR_CACHE is not None:
        return _PLATFORM_STR_CACHE
    if os.name == "nt" and hasattr(sys, "getwindowsversion"):
        wv = sys.getwindowsversion()
        arch = os.environ.get("PROCESSOR_ARCHITECTURE") or os.environ.get("PROCESSOR_ARCHITEW6432") or "unknown"
        _PLATFORM_STR_CACHE = f"Windows-{wv.major}.{wv.minor}.{wv.build}-{arch}"
    elif hasattr(os, "uname"):
        u = os.uname()
        _PLATFORM_STR_CACHE = f"{u.sysname}-{u.release}-{u.machine}"
    else:
        _PLATFORM_STR_CACHE = str(sys.platform)
    return _PLATFORM_STR_CACHE


def _probe_isa_info() -> Dict[str, Any]:
    """Return cached ISA name and SIMD feature flags from ``nexus.native_ffi``."""
    global _ISA_INFO_CACHE
    if _ISA_INFO_CACHE is not None:
        return dict(_ISA_INFO_CACHE)
    isa = "Portable-Scalar"
    has_avx2 = False
    has_neon = False
    has_dotprod = False
    try:
        from nexus import native_ffi as ffi  # lazy to avoid import cycles

        fn = getattr(ffi, "isa_name", None)
        if callable(fn):
            isa = str(fn())
        fn_avx2 = getattr(ffi, "has_avx2", None)
        if callable(fn_avx2):
            has_avx2 = bool(fn_avx2())
        fn_neon = getattr(ffi, "has_neon", None)
        if callable(fn_neon):
            has_neon = bool(fn_neon())
        fn_dp = getattr(ffi, "has_dotprod", None)
        if callable(fn_dp):
            has_dotprod = bool(fn_dp())
    except Exception:
        pass
    isa_u = isa.upper()
    info: Dict[str, Any] = {
        "isa": isa,
        "has_avx2": has_avx2 or ("AVX2" in isa_u),
        "has_avx512": ("AVX-512" in isa_u) or ("AVX512" in isa_u),
        "has_vnni": "VNNI" in isa_u,
        "has_neon": has_neon or ("NEON" in isa_u),
        "has_dotprod": has_dotprod or ("DOTPROD" in isa_u),
        "has_i8mm": "I8MM" in isa_u,
        "has_amx": "AMX" in isa_u,
    }
    _ISA_INFO_CACHE = info
    return dict(info)


def _probe_isa_name() -> str:
    return str(_probe_isa_info().get("isa", "Portable-Scalar"))


def _probe_cpu_topology() -> Dict[str, Any]:
    """Return cached CPU topology matching ``nexus.core.spec_router`` weak-edge rules."""
    global _CPU_TOPO_CACHE
    if _CPU_TOPO_CACHE is not None:
        return dict(_CPU_TOPO_CACHE)
    ncpu = max(1, os.cpu_count() or 1)
    topo: Dict[str, Any] = {
        "total_cores": ncpu,
        "big_cores": ncpu,
        "little_cores": 0,
        "is_heterogeneous": 0,
        "max_freq_mhz": 0,
        "min_freq_mhz": 0,
    }
    try:
        from nexus import native_ffi as ffi  # lazy to avoid import cycles

        fn = getattr(ffi, "get_cpu_topology", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                topo.update(res)
    except Exception:
        pass
    total = int(topo.get("total_cores", ncpu) or ncpu)
    big = int(topo.get("big_cores", total) or total)
    hetero = int(topo.get("is_heterogeneous", 0) or 0)
    max_mhz = int(topo.get("max_freq_mhz", 0) or 0)
    # Canonical weak-CPU edge predicate matching nexus/core/spec_router.py
    topo["is_weak_cpu_edge"] = bool(total <= 4 or (hetero != 0 and big <= 2) or (0 < max_mhz < 2600))
    _CPU_TOPO_CACHE = topo
    return dict(topo)


def probe_gpu_plugin_backends(*, include_opencl_enum: bool = False) -> Dict[str, Any]:
    """Scan local build/library directories for GPU backend plugins without loading DLLs.

    Checks ``cuda``, ``hip``, ``vulkan``, ``sycl``, and ``mock`` via pure
    ``os.path.isfile`` probes and reports built-in ``opencl`` when
    ``nexus.native_ffi.cloud_available`` is true. Only enumerates OpenCL devices
    when ``include_opencl_enum=True``.
    """
    if os.name == "nt":
        pfx, ext = "", ".dll"
    elif sys.platform == "darwin":
        pfx, ext = "lib", ".dylib"
    else:
        pfx, ext = "lib", ".so"

    search_dirs: list[str] = []

    def _add_dir(path: str | None) -> None:
        if not path:
            return
        norm = os.path.abspath(path)
        if norm not in search_dirs:
            search_dirs.append(norm)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    build_dir = os.path.join(repo_root, "omni_cloud", "build")
    _add_dir(build_dir)
    _add_dir(os.path.join(build_dir, "plugins"))

    opencl_avail = False
    ffi_mod: Any = None
    try:
        from nexus import native_ffi as ffi  # lazy to avoid import cycles

        ffi_mod = ffi
        opencl_avail = bool(getattr(ffi, "cloud_available", False))
        cp_fn = getattr(ffi, "cloud_lib_path", None)
        cloud_p = cp_fn() if callable(cp_fn) else None
        if isinstance(cloud_p, str) and cloud_p:
            cdir = os.path.dirname(cloud_p)
            _add_dir(cdir)
            _add_dir(os.path.join(cdir, "plugins"))
    except Exception:
        pass

    plugins_detected: list[str] = []
    plugin_paths: Dict[str, str] = {}
    for backend in _PLUGIN_BACKENDS:
        fname = f"{pfx}nexus_gpu_{backend}{ext}"
        found: str | None = None
        for d in search_dirs:
            for cand in (
                os.path.join(d, fname),
                os.path.join(d, backend, fname),
                os.path.join(d, "plugins", backend, fname),
            ):
                if os.path.isfile(cand):
                    found = cand
                    break
            if found is not None:
                break
        if found is not None:
            plugins_detected.append(backend)
            plugin_paths[backend] = found

    backends: list[str] = []
    if opencl_avail:
        backends.append("opencl")
    for backend in plugins_detected:
        if backend not in backends:
            backends.append(backend)

    opencl_devices: list[Dict[str, Any]] = []
    if include_opencl_enum and opencl_avail and ffi_mod is not None:
        try:
            enum_fn = getattr(ffi_mod, "enumerate_opencl_devices", None)
            if callable(enum_fn):
                res = enum_fn()
                if isinstance(res, list):
                    opencl_devices = res
        except Exception:
            pass

    return {
        "plugins_detected": plugins_detected,
        "plugin_paths": plugin_paths,
        "backends": backends,
        "opencl_available": opencl_avail,
        "opencl_devices": opencl_devices,
    }


def _parse_vram_gib(info: Dict[str, Any]) -> float:
    """Extract GPU VRAM capacity (GiB) from heterogeneous ABI v2/v3 info dicts."""
    if info.get("vram_gib") is not None and float(info["vram_gib"] or 0.0) > 0.0:
        return max(0.0, float(info["vram_gib"]))
    if info.get("vram_total_mb") is not None and float(info["vram_total_mb"] or 0.0) > 0.0:
        return max(0.0, float(info["vram_total_mb"]) / 1024.0)
    if info.get("vram_bytes") is not None and float(info["vram_bytes"] or 0.0) > 0.0:
        return max(0.0, float(info["vram_bytes"]) / (1024.0 ** 3))
    if info.get("global_mem_bytes") is not None and float(info["global_mem_bytes"] or 0.0) > 0.0:
        return max(0.0, float(info["global_mem_bytes"]) / (1024.0 ** 3))
    if info.get("vram_budget_mb") is not None and float(info["vram_budget_mb"] or 0.0) > 0.0:
        return max(0.0, float(info["vram_budget_mb"]) / 1024.0)
    return 0.0


def detect_host_nexter_unit(
    cloud_handle: Any = None,
    *,
    label: str = "local-host",
    disk_path: str = ".",
    ram_budget_mb: float | None = None,
    disk_budget_mb: float | None = None,
    cpu_cores: int | None = None,
    entropy_bpb_eff: float = 8.0,
    probe_opencl: bool = False,
    measured_ram_bw_gb_s: float | None = None,
    measured_disk_bw_gb_s: float | None = None,
    measured_gpu_bw_gb_s: float | None = None,
) -> NexterVector:
    """Probe real host CPU, ISA, topology, RAM, disk, plugin backends, and optional GPU.

    Every dimension carries an explicit provenance tag. Populates ``tags["_cores"]``
    alongside internal projection keys used by ``to_hardware_profile()`` and
    ``effective_decode_toks_ceiling()``.
    """
    host_cpus = max(1, os.cpu_count() or 1)
    use_cores = min(host_cpus, max(1, int(cpu_cores))) if cpu_cores is not None else host_cpus
    isa_info = _probe_isa_info()
    isa = str(isa_info["isa"])
    topo = _probe_cpu_topology()
    big_cores = int(topo.get("big_cores", host_cpus) or host_cpus)
    little_cores = int(topo.get("little_cores", 0) or 0)
    is_weak_cpu_edge = bool(topo.get("is_weak_cpu_edge", False))

    _, host_ram_gib, ram_used_frac, ram_tag = probe_os_memory()
    if ram_budget_mb is not None:
        req_gib = max(0.0, float(ram_budget_mb) / 1024.0)
        ram_gib = min(host_ram_gib, req_gib) if host_ram_gib > 0.0 else req_gib
    else:
        ram_gib = host_ram_gib

    try:
        free_disk_gib = shutil.disk_usage(disk_path).free / (1024.0 ** 3)
        disk_tag = MeasurementTag.MEASURED
    except OSError:
        free_disk_gib = 0.0
        disk_tag = MeasurementTag.UNAVAILABLE

    if disk_budget_mb is not None:
        req_disk = max(0.0, float(disk_budget_mb) / 1024.0)
        disk_gib = min(req_disk, free_disk_gib) if free_disk_gib > 0.0 else req_disk
    else:
        disk_gib = free_disk_gib

    plugin_scan = probe_gpu_plugin_backends(include_opencl_enum=bool(probe_opencl))

    # Optional GPU discovery via provided cloud_handle.gpu_info() + multi-GPU enumeration
    gpu_vram_gib = 0.0
    gpu_tflops = 0.0
    gpu_bw_gb_s = 0.0
    gpu_power_w = 0.0
    gpu_tag = MeasurementTag.UNAVAILABLE
    gpu_name = ""
    gpu_platform = ""
    gpu_cus = 0
    gpu_clock_mhz = 0
    gpu_caps = 0
    gpu_count = 0
    is_simulated_gpu = False
    if cloud_handle is not None:
        ginfo: Dict[str, Any] = {}
        if callable(getattr(cloud_handle, "gpu_info", None)):
            try:
                raw_gi = cloud_handle.gpu_info()
                if isinstance(raw_gi, dict):
                    ginfo = raw_gi
            except Exception:
                ginfo = {}

        if ginfo:
            parsed_vram = _parse_vram_gib(ginfo)
            gpu_avail = bool(ginfo.get("available", parsed_vram > 0.0))
            if gpu_avail:
                gpu_vram_gib = parsed_vram
                gpu_tflops = max(0.0, float(ginfo.get("tflops_fp16", ginfo.get("fp16_tflops", 0.0)) or 0.0))
                gpu_bw_gb_s = max(0.0, float(ginfo.get("bw_gb_s", ginfo.get("mem_bw_gb_s", 0.0)) or 0.0))
                gpu_power_w = max(0.0, float(ginfo.get("power_w", 0.0) or 0.0))
                gpu_name = str(ginfo.get("name", ginfo.get("device", "")) or "")
                gpu_platform = str(ginfo.get("platform", "") or "")
                gpu_cus = max(0, int(ginfo.get("cus", 0) or 0))
                gpu_clock_mhz = max(0, int(ginfo.get("clock_mhz", 0) or 0))
                gpu_caps = int(ginfo.get("capabilities", 0) or 0)
                gpu_count = max(1, int(ginfo.get("gpu_count", 1) or 1))
                is_simulated_gpu = bool(
                    ginfo.get("is_mock", False)
                    or ginfo.get("simulated", False)
                    or ("mock" in gpu_name.lower())
                    or ("mock" in gpu_platform.lower())
                )

        # Multi-GPU enumeration via get_device_count() / get_device_info(i)
        cnt_fn = getattr(cloud_handle, "get_device_count", None)
        dev_fn = getattr(cloud_handle, "get_device_info", None)
        if callable(cnt_fn) and callable(dev_fn):
            try:
                dev_cnt = int(cnt_fn() or 0)
                if dev_cnt > 0:
                    sum_vram = 0.0
                    sum_cus = 0
                    max_clk = gpu_clock_mhz
                    dev_names: list[str] = []
                    for i in range(dev_cnt):
                        di = dev_fn(i)
                        if not isinstance(di, dict):
                            continue
                        sum_vram += _parse_vram_gib(di)
                        sum_cus += max(0, int(di.get("cus", 0) or 0))
                        max_clk = max(max_clk, int(di.get("clock_mhz", 0) or 0))
                        gpu_caps |= int(di.get("capabilities", 0) or 0)
                        d_nm = str(di.get("name", di.get("device", "")) or "")
                        d_pl = str(di.get("platform", "") or "")
                        if d_nm and d_nm not in dev_names:
                            dev_names.append(d_nm)
                        if not gpu_platform and d_pl:
                            gpu_platform = d_pl
                        if (
                            di.get("is_mock", False)
                            or di.get("simulated", False)
                            or ("mock" in d_nm.lower())
                            or ("mock" in d_pl.lower())
                        ):
                            is_simulated_gpu = True
                    if sum_vram > 0.0 and (dev_cnt > 1 or gpu_vram_gib <= 0.0):
                        gpu_vram_gib = sum_vram
                    if sum_cus > 0 and (dev_cnt > 1 or gpu_cus <= 0):
                        gpu_cus = sum_cus
                    gpu_clock_mhz = max_clk
                    if not gpu_name and dev_names:
                        gpu_name = dev_names[0] if len(dev_names) == 1 else f"{dev_names[0]} (+{len(dev_names) - 1})"
                    gpu_count = max(gpu_count, dev_cnt)
            except Exception:
                pass

        if is_simulated_gpu:
            gpu_tag = MeasurementTag.SIMULATED
        elif gpu_vram_gib > 0.0:
            gpu_tag = MeasurementTag.MEASURED
        elif gpu_count > 0:
            gpu_tag = MeasurementTag.BOUNDED

    # Per-ISA bounded throughput estimate scaled strictly by real detected cores
    if isa_info["has_avx512"]:
        fp16_per_core = 0.35
        int8_per_core = 0.14
        bw_per_core = 6.5
    elif isa_info["has_avx2"] or isa_info["has_neon"] or isa_info["has_dotprod"]:
        fp16_per_core = 0.18
        int8_per_core = 0.08
        bw_per_core = 5.0
    else:
        fp16_per_core = 0.04
        int8_per_core = 0.02
        bw_per_core = 3.0

    c_fp_cpu = use_cores * fp16_per_core
    c_int_cpu = use_cores * int8_per_core

    if measured_ram_bw_gb_s is not None and float(measured_ram_bw_gb_s) > 0.0:
        ram_bw_gb_s = float(measured_ram_bw_gb_s)
        ram_bw_tag = MeasurementTag.MEASURED
    else:
        ram_bw_gb_s = max(4.0, min(256.0, use_cores * bw_per_core)) if ram_gib > 0.0 else 0.0
        ram_bw_tag = MeasurementTag.BOUNDED if ram_bw_gb_s > 0.0 else MeasurementTag.UNAVAILABLE

    if measured_disk_bw_gb_s is not None and float(measured_disk_bw_gb_s) > 0.0:
        disk_bw_gb_s = float(measured_disk_bw_gb_s)
        disk_bw_tag = MeasurementTag.MEASURED
    else:
        disk_bw_gb_s = 1.5 if disk_gib > 0.0 else 0.0
        disk_bw_tag = MeasurementTag.BOUNDED if disk_bw_gb_s > 0.0 else MeasurementTag.UNAVAILABLE

    if measured_gpu_bw_gb_s is not None and float(measured_gpu_bw_gb_s) > 0.0:
        gpu_bw_gb_s = float(measured_gpu_bw_gb_s)
        gpu_bw_tag = MeasurementTag.SIMULATED if is_simulated_gpu else MeasurementTag.MEASURED
    elif gpu_bw_gb_s > 0.0:
        gpu_bw_tag = MeasurementTag.SIMULATED if is_simulated_gpu else MeasurementTag.MEASURED
    else:
        gpu_bw_tag = MeasurementTag.UNAVAILABLE

    # Derive power solely from measured GPU wattage (if reported) + bounded CPU scaling
    cpu_power_w = float(use_cores) * 8.0
    p_w = cpu_power_w + gpu_power_w
    c_tot = c_fp_cpu + c_int_cpu + gpu_tflops
    e_op_pj = (p_w / c_tot) if c_tot > 0.0 else 0.0

    tags: Dict[str, Any] = {
        "_cores": int(use_cores),
        "_host_cores": int(host_cpus),
        "_big_cores": int(big_cores),
        "_little_cores": int(little_cores),
        "_is_weak_cpu_edge": is_weak_cpu_edge,
        "_isa": isa,
        "_platform": _fast_platform_string(),
        "_vram_gib": round(gpu_vram_gib, 4),
        "_ram_gib": round(ram_gib, 4),
        "_flash_gib": round(disk_gib, 4),
        "_vram_bw_gb_s": round(gpu_bw_gb_s, 3),
        "_ram_bw_gb_s": round(ram_bw_gb_s, 3),
        "_flash_bw_gb_s": round(disk_bw_gb_s, 3),
        "_gpu_tflops": round(gpu_tflops, 4),
        "_has_tensor_cores": gpu_vram_gib > 0.0 and gpu_tflops > 0.0,
        "_ram_used_frac": round(ram_used_frac, 4),
        "_gpu_count": int(gpu_count),
        "_gpu_capabilities": int(gpu_caps),
        "_gpu_plugins_detected": list(plugin_scan["plugins_detected"]),
        "_gpu_backends": list(plugin_scan["backends"]),
        "_is_simulated_gpu": bool(is_simulated_gpu),
        "cpu_cores": MeasurementTag.MEASURED.value,
        "isa": MeasurementTag.MEASURED.value if isa != "Portable-Scalar" else MeasurementTag.BOUNDED.value,
        "ram": ram_tag.value,
        "disk": disk_tag.value,
        "vram": gpu_tag.value,
        "ram_bw": ram_bw_tag.value,
        "disk_bw": disk_bw_tag.value,
        "gpu_bw": gpu_bw_tag.value,
        "compute": MeasurementTag.BOUNDED.value,
    }
    if gpu_name:
        tags["_gpu_name"] = gpu_name
    if gpu_platform:
        tags["_gpu_platform"] = gpu_platform
    if gpu_cus > 0:
        tags["_gpu_cus"] = int(gpu_cus)
    if gpu_clock_mhz > 0:
        tags["_gpu_clock_mhz"] = int(gpu_clock_mhz)
    if gpu_caps:
        tags["_gpu_capabilities_decoded"] = decode_gpu_capabilities(gpu_caps)

    return NexterVector(
        c_fp_tflops=c_fp_cpu + gpu_tflops,
        c_int_tops=c_int_cpu,
        b_rw_gb_s=gpu_bw_gb_s + ram_bw_gb_s + disk_bw_gb_s,
        m_cap_gib=gpu_vram_gib + ram_gib + disk_gib,
        l_lat_ns=200.0 if gpu_vram_gib > 0.0 else 80.0,
        e_op_pj=e_op_pj,
        h_rep_bpb=min(8.0, max(0.1, float(entropy_bpb_eff))),
        tau_sync_ns=50_000.0,
        power_w=p_w,
        label=label,
        tags=tags,
    )


__all__ = [
    "BLOCK_DESC_STRUCT",
    "CODEC_BLOCK_ALIGN",
    "CODEC_BPW",
    "CODEC_DELTA_BP",
    "CODEC_DELTA_BP_P5",
    "CODEC_NAMES",
    "CODEC_NXAR_RANS",
    "CODEC_NXAR_V9",
    "CODEC_NXPS4200",
    "CODEC_NXQ2_E8",
    "CODEC_NXQ2_H",
    "CODEC_NXQ4_H",
    "CODEC_NXQ_MIX",
    "CODEC_QUANT_IQ1_S",
    "CODEC_QUANT_IQ2_XS",
    "CODEC_QUANT_IQ2_XXS",
    "CODEC_QUANT_IQ3_S",
    "CODEC_QUANT_IQ4_XS",
    "CODEC_QUANT_Q4_0",
    "CODEC_QUANT_Q4_0_4X4",
    "CODEC_QUANT_Q4_K",
    "CODEC_QUANT_Q6_K",
    "CODEC_QUANT_Q8",
    "CODEC_QUANT_TMAC_Q2",
    "CODEC_RANS_LOHI",
    "CODEC_RAW",
    "CODEC_ZEXP_COMPACT",
    "CODEC_ZEXP_SPLIT",
    "CODEC_ZLIB",
    "CODEC_ZSTD",
    "E_LANDAUER_300K_J",
    "FLAG_BF16_X12",
    "FLAG_COMPRESSED",
    "FLAG_DEDUP_SHARED",
    "FLAG_DELTA_BP_P5",
    "FLAG_IMMUTABLE",
    "FLAG_INPLACE_CPU",
    "FLAG_NXAR_V9",
    "FLAG_PINNED",
    "FLAG_PREFIX_DELTA",
    "FLAG_SCRATCH_READY",
    "FLAG_VERIFIED_CRC32",
    "FLAG_ZERO_RAM_REPACK",
    "FLAG_ZEXP_SPLIT",
    "GPU_CAP_ASYNC_SPLIT",
    "GPU_CAP_BATCH_DECODE",
    "GPU_CAP_BF16_IO",
    "GPU_CAP_CUDA_GRAPH",
    "GPU_CAP_FFN_CHAIN",
    "GPU_CAP_FUSED_FFN",
    "GPU_CAP_GROUPED_MOE",
    "GPU_CAP_HIP_ROCM",
    "GPU_CAP_IQ2_XXS",
    "GPU_CAP_IQ3_S",
    "GPU_CAP_MLA",
    "GPU_CAP_NAMES",
    "GPU_CAP_P2P_DIRECT",
    "GPU_CAP_QUANT",
    "GPU_CAP_SYCL_ONEAPI",
    "GPU_CAP_TREE_MASK",
    "GPU_CAP_U32_BUF",
    "HBAR",
    "K_B",
    "ML_OPS_PER_J",
    "MeasurementTag",
    "NexterBlockDescriptor",
    "NexterVector",
    "RES_NVME",
    "RES_RAM",
    "RES_REMOTE",
    "RES_VRAM_HOT",
    "RES_VRAM_SCRATCH",
    "RES_VRAM_WARM",
    "T_ROOM_K",
    "TierPolicy",
    "codec_to_qtype",
    "coupling_kappa",
    "decode_gpu_capabilities",
    "detect_host_nexter_unit",
    "probe_gpu_plugin_backends",
    "probe_os_memory",
    "qtype_to_codec",
]
