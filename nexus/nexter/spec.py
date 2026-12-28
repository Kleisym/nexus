"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Formal Specification.

Defines fundamental thermodynamic constants, the symmetric monoidal category
``(NexterCat_4, tensor, I)`` via ``NexterVector``, the exact 48-byte
64-bit-LBA-safe ``NexterBlockDescriptor``, provenance/tier enums, OS RAM
probing helpers, and real host hardware detection with zero hardcoded desktop
assumptions.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import struct
import sys
from dataclasses import asdict, dataclass, field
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
}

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
    REMOTE = "REMOTE"

    def to_residency_mask(self) -> int:
        if self is TierPolicy.HOT_VRAM:
            return RES_VRAM_HOT
        if self is TierPolicy.HOT_RAM:
            return RES_RAM
        if self in (TierPolicy.COLD_NXAR, TierPolicy.COLD_RAW):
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
            tags={**self.tags, **other.tags},
        )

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


def _fast_platform_string() -> str:
    """Return cached OS/arch string without slow WMI `platform.platform()` stalls."""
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


def _probe_isa_name() -> str:
    try:
        from nexus import native_ffi as ffi  # lazy to avoid import cycles

        fn = getattr(ffi, "isa_name", None)
        if callable(fn):
            return str(fn())
    except Exception:
        pass
    return "Portable-Scalar"


def detect_host_nexter_unit(
    cloud_handle: Any = None,
    *,
    label: str = "local-host",
    disk_path: str = ".",
    ram_budget_mb: float | None = None,
    disk_budget_mb: float | None = None,
    cpu_cores: int | None = None,
    entropy_bpb_eff: float = 8.0,
) -> NexterVector:
    """Probe real host CPU, ISA, RAM, disk, and optional OpenCL GPU capabilities.

    Every dimension carries an explicit provenance tag. Populates ``tags["_cores"]``
    alongside internal projection keys used by ``to_hardware_profile()``.
    """
    host_cpus = max(1, os.cpu_count() or 1)
    use_cores = min(host_cpus, max(1, int(cpu_cores))) if cpu_cores is not None else host_cpus
    isa = _probe_isa_name()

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

    # Optional GPU discovery solely via provided cloud_handle.gpu_info()
    gpu_vram_gib = 0.0
    gpu_tflops = 0.0
    gpu_bw_gb_s = 0.0
    gpu_power_w = 0.0
    gpu_tag = MeasurementTag.UNAVAILABLE
    gpu_name = ""
    if cloud_handle is not None and callable(getattr(cloud_handle, "gpu_info", None)):
        try:
            ginfo = cloud_handle.gpu_info() or {}
            if isinstance(ginfo, dict) and ginfo.get("available", bool(ginfo.get("vram_bytes") or ginfo.get("vram_gib"))):
                if "vram_gib" in ginfo:
                    gpu_vram_gib = max(0.0, float(ginfo["vram_gib"]))
                elif "vram_bytes" in ginfo:
                    gpu_vram_gib = max(0.0, float(ginfo["vram_bytes"]) / (1024.0 ** 3))
                elif "global_mem_bytes" in ginfo:
                    gpu_vram_gib = max(0.0, float(ginfo["global_mem_bytes"]) / (1024.0 ** 3))
                gpu_tflops = max(0.0, float(ginfo.get("tflops_fp16", ginfo.get("fp16_tflops", 0.0))))
                gpu_bw_gb_s = max(0.0, float(ginfo.get("bw_gb_s", ginfo.get("mem_bw_gb_s", 0.0))))
                gpu_power_w = max(0.0, float(ginfo.get("power_w", 0.0)))
                gpu_name = str(ginfo.get("name", ginfo.get("device", "")))
                gpu_tag = MeasurementTag.MEASURED if gpu_vram_gib > 0.0 else MeasurementTag.BOUNDED
        except Exception:
            gpu_tag = MeasurementTag.UNAVAILABLE

    # Per-ISA bounded throughput estimate scaled strictly by real detected cores
    isa_u = isa.upper()
    if "AVX-512" in isa_u or "AVX512" in isa_u:
        fp16_per_core = 0.35
        int8_per_core = 0.14
        bw_per_core = 6.5
    elif "AVX2" in isa_u or "NEON" in isa_u or "DOTPROD" in isa_u:
        fp16_per_core = 0.18
        int8_per_core = 0.08
        bw_per_core = 5.0
    else:
        fp16_per_core = 0.04
        int8_per_core = 0.02
        bw_per_core = 3.0

    c_fp_cpu = use_cores * fp16_per_core
    c_int_cpu = use_cores * int8_per_core
    ram_bw_gb_s = max(4.0, min(256.0, use_cores * bw_per_core)) if ram_gib > 0.0 else 0.0
    disk_bw_gb_s = 1.5 if disk_gib > 0.0 else 0.0

    # Derive power solely from measured GPU wattage (if reported) + bounded CPU scaling
    cpu_power_w = float(use_cores) * 8.0
    p_w = cpu_power_w + gpu_power_w
    c_tot = c_fp_cpu + c_int_cpu + gpu_tflops
    e_op_pj = (p_w / c_tot) if c_tot > 0.0 else 0.0

    tags: Dict[str, Any] = {
        "_cores": int(use_cores),
        "_host_cores": int(host_cpus),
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
        "cpu_cores": MeasurementTag.MEASURED.value,
        "isa": MeasurementTag.MEASURED.value if isa != "Portable-Scalar" else MeasurementTag.BOUNDED.value,
        "ram": ram_tag.value,
        "disk": disk_tag.value,
        "vram": gpu_tag.value,
        "compute": MeasurementTag.BOUNDED.value,
    }
    if gpu_name:
        tags["_gpu_name"] = gpu_name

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
    "CODEC_DELTA_BP",
    "CODEC_NAMES",
    "CODEC_NXAR_RANS",
    "CODEC_QUANT_IQ4_XS",
    "CODEC_QUANT_Q4_0",
    "CODEC_QUANT_Q4_K",
    "CODEC_QUANT_Q8",
    "CODEC_QUANT_TMAC_Q2",
    "CODEC_RANS_LOHI",
    "CODEC_RAW",
    "CODEC_ZEXP_SPLIT",
    "CODEC_ZLIB",
    "CODEC_ZSTD",
    "E_LANDAUER_300K_J",
    "FLAG_BF16_X12",
    "FLAG_COMPRESSED",
    "FLAG_IMMUTABLE",
    "FLAG_INPLACE_CPU",
    "FLAG_PINNED",
    "FLAG_SCRATCH_READY",
    "FLAG_ZEXP_SPLIT",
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
    "coupling_kappa",
    "detect_host_nexter_unit",
    "probe_os_memory",
]
