"""NEXUS v56.0 OLYMPUS — Startup Hardware Bus & Aggregate Bandwidth Auto-Prober.

Measures actual host RAM, sequential disk, and optional GPU RO-VRAM / D2D-VRAM /
PCIe bandwidth via the native C-ABI probes, and exposes honest roofline
utilization calculations (`tok/s <= BW / active_bytes_per_token`).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

from .. import native_ffi

HONEST_CEILING_NOTE = (
    "Software cannot widen physical DDR, PCIe, or NVMe lanes "
    "(tok/s <= BW / active_bytes_per_token); speedups come from higher bus "
    "saturation, launch fusion, avoiding unnecessary PCIe transfers, and "
    "exact speculative verification."
)

HONEST_AGGREGATE_NOTE = (
    "Aggregate local bandwidth sums measured GPU read-only VRAM (falling back "
    "to D2D copy VRAM when RO probe is unavailable) and host DDR RAM bandwidth; "
    "physical lanes cannot be widened, so reaching the combined ceiling requires "
    "dual-bus concurrent weight streaming, launch fusion, and batched GPU argmax."
)


@dataclass
class HardwareBusProbe:
    """Measured hardware bus bandwidth profile and router recommendations."""

    ram_bw_gbps: float = 0.0
    disk_seq_bw_gbps: float = 0.0
    gpu_vram_bw_gbps: float = 0.0
    gpu_pcie_bw_gbps: float = 0.0
    recommended_stream_gpu_min_m: int = 1
    recommended_ring_slots: int = 2
    probe_ms: int = 0
    probe_source: str = "unavailable"
    honest_ceiling_note: str = HONEST_CEILING_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "ram_bw_gbps": float(self.ram_bw_gbps),
            "disk_seq_bw_gbps": float(self.disk_seq_bw_gbps),
            "gpu_vram_bw_gbps": float(self.gpu_vram_bw_gbps),
            "gpu_pcie_bw_gbps": float(self.gpu_pcie_bw_gbps),
            "recommended_stream_gpu_min_m": int(self.recommended_stream_gpu_min_m),
            "recommended_ring_slots": int(self.recommended_ring_slots),
            "probe_ms": int(self.probe_ms),
            "probe_source": str(self.probe_source),
            "honest_ceiling_note": str(self.honest_ceiling_note),
        }


@dataclass
class AggregateBusProfile:
    """Measured local aggregate bus profile distinguishing RO-VRAM vs D2D-VRAM."""

    ram_bw_gbps: float = 0.0
    disk_seq_bw_gbps: float = 0.0
    gpu_ro_vram_gbps: float = 0.0
    gpu_d2d_vram_gbps: float = 0.0
    gpu_pcie_bw_gbps: float = 0.0
    aggregate_local_bw_gbps: float = 0.0
    recommended_stream_gpu_min_m: int = 1
    recommended_ring_slots: int = 2
    probe_ms: int = 0
    honest_note: str = HONEST_AGGREGATE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "ram_bw_gbps": float(self.ram_bw_gbps),
            "disk_seq_bw_gbps": float(self.disk_seq_bw_gbps),
            "gpu_ro_vram_gbps": float(self.gpu_ro_vram_gbps),
            "gpu_d2d_vram_gbps": float(self.gpu_d2d_vram_gbps),
            "gpu_pcie_bw_gbps": float(self.gpu_pcie_bw_gbps),
            "aggregate_local_bw_gbps": float(self.aggregate_local_bw_gbps),
            "recommended_stream_gpu_min_m": int(self.recommended_stream_gpu_min_m),
            "recommended_ring_slots": int(self.recommended_ring_slots),
            "probe_ms": int(self.probe_ms),
            "honest_note": str(self.honest_note),
        }


def compute_bus_utilization_pct(
    active_bytes: float,
    tok_s: float,
    peak_gbps: float,
) -> dict[str, float]:
    """Compute effective GB/s and roofline bus utilization percent.

    `utilization_pct` is honestly clamped to `[0.0, 100.0]`; `raw_pct`
    retains the uncapped ratio in case CPU/GPU cache residency amplifies
    effective bandwidth above main DRAM.
    """
    active = max(0.0, float(active_bytes))
    rate = max(0.0, float(tok_s))
    peak = float(peak_gbps)
    effective_gbps = (active * rate) / 1e9
    if not math.isfinite(effective_gbps):
        effective_gbps = 0.0
    if not math.isfinite(peak) or peak <= 0.0:
        return {
            "effective_gbps": effective_gbps,
            "peak_gbps": 0.0,
            "utilization_pct": 0.0,
            "raw_pct": 0.0,
        }
    raw_pct = (effective_gbps / peak) * 100.0
    if not math.isfinite(raw_pct):
        raw_pct = 0.0
    utilization_pct = min(100.0, max(0.0, raw_pct))
    return {
        "effective_gbps": effective_gbps,
        "peak_gbps": peak,
        "utilization_pct": utilization_pct,
        "raw_pct": raw_pct,
    }


def compute_ro_bus_utilization_pct(
    bytes_transferred: float,
    tok_s: float,
    measured_ro_vram_gbps: float,
) -> dict[str, float]:
    """Compute honest bus utilization `%` against measured RO-VRAM ceiling.

    Returns `effective_gbps`, `peak_gbps`, `measured_ro_vram_gbps`,
    `utilization_pct` (clamped `[0.0, 100.0]`), and uncapped `raw_pct`.
    """
    res = compute_bus_utilization_pct(bytes_transferred, tok_s, measured_ro_vram_gbps)
    res["measured_ro_vram_gbps"] = float(res["peak_gbps"])
    return res


def _probe_opencl_gpu_bw(
    *,
    include_gpu: bool,
    cloud_handle: Any | None = None,
) -> tuple[bool, float, float, float]:
    """Return `(ok, ro_vram_gbps, d2d_vram_gbps, pcie_bw_gbps)` preferring v2 probe."""
    should_probe_opencl = bool(include_gpu) and (
        cloud_handle is not None or os.environ.get("NEXUS_PROBE_OPENCL", "").strip() == "1"
    )
    if not should_probe_opencl:
        return False, 0.0, 0.0, 0.0
    temp_handle: Any = None
    handle = cloud_handle
    try:
        if handle is None and (native_ffi.cloud_available or native_ffi.load_cloud_lib() is not None):
            temp_handle = native_ffi.NexusCloudHandle()
            handle = temp_handle
        if handle is None:
            return False, 0.0, 0.0, 0.0
        probe_v2 = getattr(handle, "probe_gpu_bandwidth_v2", None)
        if callable(probe_v2):
            gpu_res = probe_v2()
            if isinstance(gpu_res, dict) and bool(gpu_res.get("ok")):
                ro = float(gpu_res.get("ro_vram_gbps", gpu_res.get("gpu_ro_vram_gbps", 0.0)) or 0.0)
                d2d = float(gpu_res.get("d2d_vram_gbps", gpu_res.get("gpu_d2d_vram_gbps", 0.0)) or 0.0)
                pcie = float(gpu_res.get("pcie_bw_gbps", gpu_res.get("gpu_pcie_bw_gbps", 0.0)) or 0.0)
                return True, ro, d2d, pcie
            return False, 0.0, 0.0, 0.0
        probe_v1 = getattr(handle, "probe_gpu_bandwidth", None)
        if callable(probe_v1):
            gpu_res = probe_v1()
            if isinstance(gpu_res, dict) and bool(gpu_res.get("ok")):
                d2d = float(gpu_res.get("gpu_vram_bw_gbps", 0.0) or 0.0)
                pcie = float(gpu_res.get("gpu_pcie_bw_gbps", 0.0) or 0.0)
                return True, 0.0, d2d, pcie
    except Exception:
        return False, 0.0, 0.0, 0.0
    finally:
        if temp_handle is not None and callable(getattr(temp_handle, "close", None)):
            try:
                temp_handle.close()
            except Exception:
                pass
    return False, 0.0, 0.0, 0.0


def _probe_buses_both(
    probe_dir: str | os.PathLike[str] | None = None,
    *,
    include_gpu: bool = True,
    cloud_handle: Any | None = None,
) -> tuple[HardwareBusProbe, AggregateBusProfile]:
    """Run core + optional OpenCL probes once and return both v55 and v56 profiles."""
    try:
        res = native_ffi.probe_hardware_bus_bw(probe_dir)
    except Exception:
        res = {"ok": False, "probe_source": "unavailable"}

    core_ok = bool(res.get("ok", False))
    source_parts: list[str] = []
    if core_ok:
        source_parts.append(str(res.get("probe_source", "native_core")))

    ram_bw = float(res.get("ram_bw_gbps", 0.0) or 0.0)
    disk_bw = float(res.get("disk_seq_bw_gbps", 0.0) or 0.0)
    core_vram = float(res.get("gpu_vram_bw_gbps", 0.0) or 0.0)
    core_pcie = float(res.get("gpu_pcie_bw_gbps", 0.0) or 0.0)
    min_m = max(1, int(res.get("recommended_stream_gpu_min_m", 1) or 1))
    ring_slots = max(1, int(res.get("recommended_ring_slots", 2) or 2))
    probe_ms = max(0, int(res.get("probe_ms", 0) or 0))

    ro_bw = 0.0
    d2d_bw = core_vram
    pcie_bw = core_pcie
    gpu_ok, ocl_ro, ocl_d2d, ocl_pcie = _probe_opencl_gpu_bw(
        include_gpu=include_gpu,
        cloud_handle=cloud_handle,
    )
    if gpu_ok:
        ro_bw = ocl_ro
        d2d_bw = ocl_d2d
        pcie_bw = ocl_pcie
        source_parts.append("opencl")

    eff_gpu_bw = ro_bw if ro_bw > 0.0 else d2d_bw
    agg_bw = eff_gpu_bw + ram_bw
    src = "+".join(source_parts) if source_parts else "unavailable"

    hw = HardwareBusProbe(
        ram_bw_gbps=ram_bw,
        disk_seq_bw_gbps=disk_bw,
        gpu_vram_bw_gbps=eff_gpu_bw,
        gpu_pcie_bw_gbps=pcie_bw,
        recommended_stream_gpu_min_m=min_m,
        recommended_ring_slots=ring_slots,
        probe_ms=probe_ms,
        probe_source=src,
        honest_ceiling_note=HONEST_CEILING_NOTE,
    )
    agg = AggregateBusProfile(
        ram_bw_gbps=ram_bw,
        disk_seq_bw_gbps=disk_bw,
        gpu_ro_vram_gbps=ro_bw,
        gpu_d2d_vram_gbps=d2d_bw,
        gpu_pcie_bw_gbps=pcie_bw,
        aggregate_local_bw_gbps=agg_bw,
        recommended_stream_gpu_min_m=min_m,
        recommended_ring_slots=ring_slots,
        probe_ms=probe_ms,
        honest_note=HONEST_AGGREGATE_NOTE,
    )
    return hw, agg


def probe_hardware_buses(
    probe_dir: str | os.PathLike[str] | None = None,
    *,
    include_gpu: bool = True,
    cloud_handle: Any | None = None,
) -> HardwareBusProbe:
    """Run startup hardware bus probe across RAM, disk, and optionally OpenCL GPU.

    To avoid unintended GPU context initialization during API requests or CI,
    OpenCL probing only executes when `include_gpu=True` AND either an active
    `cloud_handle` is supplied or `NEXUS_PROBE_OPENCL=1` is explicitly set.
    Prefers `probe_gpu_bandwidth_v2` when available while preserving all v55 fields.
    """
    hw, _agg = _probe_buses_both(
        probe_dir=probe_dir,
        include_gpu=include_gpu,
        cloud_handle=cloud_handle,
    )
    return hw


def probe_aggregate_buses(
    disk_dir: str | os.PathLike[str] | None = None,
    include_gpu: bool = True,
    *,
    cloud_handle: Any | None = None,
) -> AggregateBusProfile:
    """Probe RAM, sequential disk, and optional GPU RO/D2D/PCIe aggregate bandwidth."""
    _hw, agg = _probe_buses_both(
        probe_dir=disk_dir,
        include_gpu=include_gpu,
        cloud_handle=cloud_handle,
    )
    return agg


__all__ = [
    "AggregateBusProfile",
    "HONEST_AGGREGATE_NOTE",
    "HONEST_CEILING_NOTE",
    "HardwareBusProbe",
    "compute_bus_utilization_pct",
    "compute_ro_bus_utilization_pct",
    "probe_aggregate_buses",
    "probe_hardware_buses",
]
