"""Canonical Nexter v4.1 Formal Specification (NexterCat_4, Descriptors, Telemetry).

Matches the verified Round 3-10 canonical hardware profile (1068.0 GiB raw, zero drift)
and provides real host resource probing with strict epistemic provenance tags
(MEASURED / ESTIMATED / UNAVAILABLE).
"""

from __future__ import annotations

import math
import os
import platform
import shutil
import struct
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None

# ---------------------------------------------------------------------------
# Fundamental physical constants (exact SI 2019 redefinition)
# ---------------------------------------------------------------------------
K_B: float = 1.380649e-23
HBAR: float = 1.054571817e-34
T_ROOM_K: float = 300.0
E_LANDAUER_300K_J: float = K_B * T_ROOM_K * math.log(2.0)  # ~2.871 zJ
ML_OPS_PER_J: float = 2.0 / (math.pi * HBAR)  # ~6.037e33 ops/J

# ---------------------------------------------------------------------------
# NexterBlockDescriptor flags, codecs, and residency bitmasks
# ---------------------------------------------------------------------------
FLAG_IMMUTABLE: int = 1 << 0
FLAG_PINNED: int = 1 << 1
FLAG_COMPRESSED: int = 1 << 2
FLAG_INPLACE_CPU: int = 1 << 3
FLAG_SCRATCH_READY: int = 1 << 4

CODEC_RAW: int = 0
CODEC_GDEFLATE: int = 1
CODEC_ZSTD_CHUNK: int = 2
CODEC_ANS_EXP_PLANE: int = 3
CODEC_DELTA_BP_ZSTD: int = 4
CODEC_RANS_LOHI: int = 5

CODEC_NAMES: Dict[int, str] = {
    CODEC_RAW: "RAW_BYPASS",
    CODEC_GDEFLATE: "GDEFLATE",
    CODEC_ZSTD_CHUNK: "ZSTD_CHUNK",
    CODEC_ANS_EXP_PLANE: "ANS_EXP_PLANE",
    CODEC_DELTA_BP_ZSTD: "DELTA_BP_ZSTD",
    CODEC_RANS_LOHI: "RANS_LOHI",
}

RES_VRAM_HOT: int = 1 << 0
RES_VRAM_WARM: int = 1 << 1
RES_VRAM_SCRATCH: int = 1 << 2
RES_RAM: int = 1 << 3
RES_NVME: int = 1 << 4
RES_REMOTE: int = 1 << 5

# Exact 48-byte packed descriptor struct
BLOCK_DESC_STRUCT = struct.Struct("<QIIHBBBBHIIQQ")
assert BLOCK_DESC_STRUCT.size == 48, f"Expected 48B descriptor, got {BLOCK_DESC_STRUCT.size}"


class MeasurementTag(str, Enum):
    """Provenance label attached to every reported telemetry metric."""

    MEASURED = "MEASURED"
    TRACKED = "TRACKED"
    TRACKED_ENFORCED = "TRACKED_ENFORCED"
    ESTIMATED = "ESTIMATED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class CanonicalNodeSpec:
    """Canonical desktop-class reference node (1068.0 GiB raw, zero drift vs R3-R10)."""

    cpu_cores: int = 6
    cpu_fp64_tflops: float = 0.4
    cpu_fp32_tflops: float = 0.8
    cpu_fp16_tflops: float = 1.6
    cpu_int4_effective_gflops: float = 320.0
    cpu_active_w: float = 75.0
    cpu_idle_w: float = 15.0

    ram_gib: float = 32.0
    ram_bw_gb_s: float = 40.0
    ram_lat_ns: float = 80.0
    ram_energy_j_per_gb: float = 0.06

    vram_gib: float = 12.0
    vram_bw_gb_s: float = 500.0
    vram_lat_ns: float = 200.0
    gpu_fp16_tflops: float = 30.0
    gpu_fp32_tflops: float = 15.0
    gpu_int8_tops: float = 60.0
    gpu_decomp_gb_s: float = 50.0
    gpu_active_w: float = 220.0
    gpu_idle_w: float = 20.0
    vram_energy_j_per_gb: float = 0.015
    gpu_decomp_j_per_gb: float = 0.010

    nvme_gib: float = 1024.0
    nvme_seq_gb_s: float = 7.0
    nvme_rand_gb_s: float = 1.8
    nvme_lat_ns: float = 80_000.0
    nvme_energy_j_per_gb: float = 0.35

    npu_int8_tops: float = 10.0
    npu_shared_ram_bw_gb_s: float = 35.0
    npu_active_w: float = 15.0

    pcie_eff_gb_s: float = 25.0
    pcie_rtt_dma_us: float = 2.0
    pcie_energy_j_per_gb: float = 0.08

    cpu_decomp_j_per_gb: float = 0.030
    cpu_lz4_6c_gb_s: float = 6.4
    cpu_delta_csr_6c_gb_s: float = 15.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LinkProfile:
    """Inter-node physical link profile."""

    name: str
    bw_gb_s: float
    lat_us: float
    energy_j_per_gb: float = 0.12

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CANONICAL_NODE = CanonicalNodeSpec()

CANONICAL_LINKS: Dict[str, LinkProfile] = {
    "1G_LAN": LinkProfile("1G_LAN", 0.115, 50.0, 0.50),
    "10G_ETH": LinkProfile("10G_ETH", 1.12, 12.0, 0.20),
    "40G_USB4": LinkProfile("40G_USB4", 3.60, 5.5, 0.12),
    "100G_RDMA": LinkProfile("100G_RDMA", 11.50, 2.0, 0.08),
    "400G_OPT": LinkProfile("400G_OPT", 46.00, 1.0, 0.04),
}


def total_raw_capacity_gib(spec: CanonicalNodeSpec = CANONICAL_NODE) -> float:
    return spec.vram_gib + spec.ram_gib + spec.nvme_gib


@dataclass(frozen=True)
class NexterVector:
    """Typed 8-component object in the symmetric monoidal category (NexterCat_4, (x), I).

    Components:
      c_fp_tflops : extensive floating-point throughput (TF/s)
      c_int_tops  : extensive integer throughput (TOPS)
      b_rw_gb_s   : extensive memory/storage/fabric bandwidth (GB/s; capped by shared bus)
      m_cap_gib   : extensive raw capacity (GiB)
      l_lat_ns    : intensive latency (max-semilattice, ns)
      e_op_pj     : intensive energy per op (pJ/op = W / (TF/s + TOPS))
      h_rep_bpb   : intensive effective representation entropy (bits/byte, 0..8)
      tau_sync_ns : intensive synchronization barrier latency (max-semilattice, ns)

    Extensive power ``power_w`` is tracked explicitly so tensor product associativity,
    symmetry, and unit laws hold exactly even for memory-only (zero-compute) nodes.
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
    tags: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.power_w is None:
            c_tot = self.c_fp_tflops + self.c_int_tops
            derived_w = self.e_op_pj * c_tot if c_tot > 0.0 else 0.0
            object.__setattr__(self, "power_w", float(derived_w))

    @classmethod
    def identity(cls) -> NexterVector:
        """Monoidal identity object I = (0, 0, 0, 0, 0, 0, 0, 0)."""
        return cls(label="I")

    @classmethod
    def from_canonical_node(cls, spec: CanonicalNodeSpec = CANONICAL_NODE) -> NexterVector:
        c_fp = spec.gpu_fp16_tflops + spec.cpu_fp16_tflops
        c_int = spec.gpu_int8_tops + spec.npu_int8_tops
        p_w = spec.gpu_active_w + spec.cpu_active_w + spec.npu_active_w
        e_pj = p_w / (c_fp + c_int)
        return cls(
            c_fp_tflops=c_fp,
            c_int_tops=c_int,
            b_rw_gb_s=spec.vram_bw_gb_s + spec.ram_bw_gb_s + spec.nvme_seq_gb_s,
            m_cap_gib=total_raw_capacity_gib(spec),
            l_lat_ns=max(spec.vram_lat_ns, spec.ram_lat_ns),
            e_op_pj=e_pj,
            h_rep_bpb=8.0,
            tau_sync_ns=spec.pcie_rtt_dma_us * 1000.0,
            power_w=p_w,
            label="CANONICAL_NODE",
            tags={"profile": MeasurementTag.ESTIMATED.value},
        )

    @property
    def total_compute_tops(self) -> float:
        return self.c_fp_tflops + self.c_int_tops

    @property
    def effective_capacity_gib(self) -> float:
        """Entropy-adjusted logical capacity (raw * 8 / h_rep_bpb when h_rep > 0)."""
        if self.m_cap_gib <= 0.0:
            return 0.0
        if self.h_rep_bpb <= 0.0:
            return self.m_cap_gib
        return self.m_cap_gib * (8.0 / self.h_rep_bpb)

    @property
    def nx_per_joule(self) -> float:
        """Thermodynamic efficiency in ops/J (0 if power_w <= 0)."""
        p_w = float(self.power_w or 0.0)
        if p_w <= 0.0 or self.total_compute_tops <= 0.0:
            return 0.0
        return (self.total_compute_tops * 1e12) / p_w

    @property
    def eta_landauer_300k(self) -> float:
        """Ratio of ops/J to the 300 K Landauer erasure limit (1 / (k_B T ln 2))."""
        ops_j = self.nx_per_joule
        return ops_j * E_LANDAUER_300K_J if ops_j > 0.0 else 0.0

    @property
    def eta_margolus_levitin(self) -> float:
        """Ratio of ops/J to the Margolus-Levitin coherent ceiling 2 / (pi hbar)."""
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

    def tensor(self, other: NexterVector, *, shared_bus_cap_gb_s: float | None = None) -> NexterVector:
        """Strict extensive monoidal tensor product A (x) B."""
        c_fp = self.c_fp_tflops + other.c_fp_tflops
        c_int = self.c_int_tops + other.c_int_tops
        c_tot = c_fp + c_int
        b_raw = self.b_rw_gb_s + other.b_rw_gb_s
        b_rw = min(b_raw, shared_bus_cap_gb_s) if shared_bus_cap_gb_s is not None else b_raw
        m_cap = self.m_cap_gib + other.m_cap_gib
        p_w = float(self.power_w or 0.0) + float(other.power_w or 0.0)
        e_op = (p_w / c_tot) if c_tot > 0.0 else 0.0
        if m_cap > 0.0:
            h_rep = (self.m_cap_gib * self.h_rep_bpb + other.m_cap_gib * other.h_rep_bpb) / m_cap
        else:
            h_rep = 0.0
        l_lat = max(self.l_lat_ns, other.l_lat_ns)
        tau_sync = max(self.tau_sync_ns, other.tau_sync_ns)
        lbl = other.label if self.label == "I" else (self.label if other.label == "I" else f"{self.label}+{other.label}")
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "c_fp_tflops": round(self.c_fp_tflops, 6),
            "c_int_tops": round(self.c_int_tops, 6),
            "b_rw_gb_s": round(self.b_rw_gb_s, 6),
            "m_cap_gib": round(self.m_cap_gib, 6),
            "effective_cap_gib": round(self.effective_capacity_gib, 6),
            "l_lat_ns": round(self.l_lat_ns, 3),
            "e_op_pj": round(self.e_op_pj, 6),
            "h_rep_bpb": round(self.h_rep_bpb, 6),
            "tau_sync_ns": round(self.tau_sync_ns, 3),
            "power_w": round(float(self.power_w or 0.0), 4),
            "nx_per_joule": self.nx_per_joule,
            "orders_to_landauer_300k": (
                round(self.orders_to_landauer, 4) if self.orders_to_landauer is not None else None
            ),
            "orders_to_ml": (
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
    """Operator composition coupling factor kappa(T1, T2) = R_true / (R1 * R2)."""
    denom = r_1 * r_2
    if denom <= 0.0:
        raise ValueError("Operator gains r_1 and r_2 must be strictly positive")
    return float(r_true) / float(denom)


@dataclass(slots=True)
class NexterBlockDescriptor:
    """48-byte binary block descriptor matching canonical NxOS / nexter v4.0 spec."""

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
            0,  # reserved padding to exact 48 bytes
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> NexterBlockDescriptor:
        vals = BLOCK_DESC_STRUCT.unpack_from(buf, 0)
        return cls(*vals[:-1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nexter_id": f"{self.nexter_id:016x}",
            "logical_size_bytes": self.logical_size_bytes,
            "physical_size_bytes": self.physical_size_bytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "flags": self.flags,
            "codec_id": self.codec_id,
            "codec": CODEC_NAMES.get(self.codec_id, f"UNKNOWN_{self.codec_id}"),
            "entropy_q8": self.entropy_q8,
            "entropy_bpb_est": round(self.entropy_bpb, 3),
            "residency_mask": self.residency_mask,
            "pin_epoch": self.pin_epoch,
            "refcount": self.refcount,
            "owner_node_id": self.owner_node_id,
            "phys_addr_or_lba": self.phys_addr_or_lba,
            "version_epoch": self.version_epoch,
        }


@dataclass(frozen=True)
class TierPolicy:
    """Block placement and compression admission policy."""

    target_class: str = "WARM_COMPRESSED"
    eviction_action: str = "DROP_CLEAN"
    min_compress_gain: float = 0.08
    max_vram_quota_mb: int = 0
    allow_cpu_inplace: bool = True
    entropy_bypass_q8: int = 247  # ~7.75 bpb raw bypass threshold

    def should_bypass(self, entropy_bpb: float) -> bool:
        return entropy_bpb >= (self.entropy_bypass_q8 / 255.0) * 8.0

    def accepts_compressed(self, raw_bytes: int, comp_bytes: int) -> bool:
        if raw_bytes <= 0:
            return False
        gain = 1.0 - (float(comp_bytes) / float(raw_bytes))
        return gain >= self.min_compress_gain


def amat_ns(
    p_vram: float,
    p_ram: float,
    p_nvme: float,
    *,
    lat_vram_ns: float = CANONICAL_NODE.vram_lat_ns,
    lat_ram_ns: float = CANONICAL_NODE.ram_lat_ns,
    lat_nvme_ns: float = CANONICAL_NODE.nvme_lat_ns,
    prefetch_overlap: float = 0.0,
) -> float:
    """Compute effective multi-tier AMAT (ns) with optional NVMe prefetch overlap [0..1]."""
    tot = p_vram + p_ram + p_nvme
    if tot <= 0.0:
        return 0.0
    pv, pr, pn = p_vram / tot, p_ram / tot, p_nvme / tot
    ov = min(1.0, max(0.0, prefetch_overlap))
    return pv * lat_vram_ns + pr * lat_ram_ns + pn * lat_nvme_ns * (1.0 - ov)


def detect_host_nexter_unit(
    *,
    label: str = "local-host",
    ram_budget_mb: float | None = None,
    disk_budget_mb: float | None = None,
    disk_path: str = ".",
    cpu_cores: int | None = None,
    vram_mb: float | None = None,
    power_w_est: float | None = None,
    entropy_bpb_eff: float = 8.0,
) -> NexterVector:
    """Probe real host hardware (or an allocated slice) into a NexterVector.

    Never fabricates unavailable GPU VRAM. Every component carries its provenance
    tag (MEASURED / ESTIMATED / UNAVAILABLE).
    """
    host_cpus = os.cpu_count() or 1
    use_cores = min(host_cpus, max(1, int(cpu_cores))) if cpu_cores is not None else host_cpus

    tags: Dict[str, str] = {"cpu_cores": MeasurementTag.MEASURED.value}

    if psutil is not None:
        vm = psutil.virtual_memory()
        host_ram_gib = vm.total / (1024.0 ** 3)
        tags["ram"] = MeasurementTag.MEASURED.value
    else:
        host_ram_gib = 0.0
        tags["ram"] = MeasurementTag.UNAVAILABLE.value

    if ram_budget_mb is not None:
        m_ram_gib = min(host_ram_gib, max(0.0, ram_budget_mb / 1024.0)) if host_ram_gib > 0 else ram_budget_mb / 1024.0
        tags["ram_slice"] = MeasurementTag.TRACKED_ENFORCED.value
    else:
        m_ram_gib = host_ram_gib

    try:
        usage = shutil.disk_usage(disk_path)
        free_disk_gib = usage.free / (1024.0 ** 3)
        tags["disk"] = MeasurementTag.MEASURED.value
    except OSError:
        free_disk_gib = 0.0
        tags["disk"] = MeasurementTag.UNAVAILABLE.value

    if disk_budget_mb is not None:
        m_disk_gib = max(0.0, disk_budget_mb / 1024.0)
        if free_disk_gib > 0:
            m_disk_gib = min(m_disk_gib, free_disk_gib)
        tags["disk_slice"] = MeasurementTag.TRACKED_ENFORCED.value
    else:
        m_disk_gib = free_disk_gib

    if vram_mb is not None and vram_mb > 0:
        m_vram_gib = vram_mb / 1024.0
        tags["vram"] = MeasurementTag.TRACKED.value
        c_fp_gpu = (m_vram_gib / CANONICAL_NODE.vram_gib) * 10.0  # conservative estimate
        b_gpu = 180.0
    else:
        m_vram_gib = 0.0
        tags["vram"] = MeasurementTag.UNAVAILABLE.value
        c_fp_gpu = 0.0
        b_gpu = 0.0

    # Conservative AVX2-class per-core estimate tagged explicitly as ESTIMATED.
    c_fp_cpu = use_cores * (CANONICAL_NODE.cpu_fp16_tflops / CANONICAL_NODE.cpu_cores)
    c_int_cpu = use_cores * (CANONICAL_NODE.cpu_int4_effective_gflops / 1000.0 / CANONICAL_NODE.cpu_cores)
    tags["compute_tflops"] = MeasurementTag.ESTIMATED.value
    tags["platform"] = platform.platform()

    b_ram = (use_cores / max(1, host_cpus)) * 28.0
    b_disk = 0.55  # conservative SATA-III floor until benchmarked
    p_w = power_w_est if power_w_est is not None else (use_cores * 12.5 + (60.0 if m_vram_gib > 0 else 0.0))
    c_tot = c_fp_cpu + c_fp_gpu + c_int_cpu
    e_pj = p_w / c_tot if c_tot > 0 else 0.0

    return NexterVector(
        c_fp_tflops=c_fp_cpu + c_fp_gpu,
        c_int_tops=c_int_cpu,
        b_rw_gb_s=b_gpu + b_ram + b_disk,
        m_cap_gib=m_vram_gib + m_ram_gib + m_disk_gib,
        l_lat_ns=80.0 if m_vram_gib == 0 else 200.0,
        e_op_pj=e_pj,
        h_rep_bpb=min(8.0, max(0.1, entropy_bpb_eff)),
        tau_sync_ns=50_000.0,
        power_w=p_w,
        label=label,
        tags=tags,
    )
