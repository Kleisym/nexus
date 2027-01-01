"""NEXUS v55.0 TITAN — Startup Hardware Bus Bandwidth Auto-Prober.

Measures actual host RAM, sequential disk, and optional GPU VRAM / PCIe
bandwidth via the native C-ABI probes, and exposes honest roofline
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
    """
    core_ok = False
    try:
        res = native_ffi.probe_hardware_bus_bw(probe_dir)
    except Exception:
        res = {"ok": False, "probe_source": "unavailable"}

    core_ok = bool(res.get("ok", False))
    source_parts: list[str] = []
    if core_ok:
        source_parts.append(str(res.get("probe_source", "native_core")))

    prof = HardwareBusProbe(
        ram_bw_gbps=float(res.get("ram_bw_gbps", 0.0) or 0.0),
        disk_seq_bw_gbps=float(res.get("disk_seq_bw_gbps", 0.0) or 0.0),
        gpu_vram_bw_gbps=float(res.get("gpu_vram_bw_gbps", 0.0) or 0.0),
        gpu_pcie_bw_gbps=float(res.get("gpu_pcie_bw_gbps", 0.0) or 0.0),
        recommended_stream_gpu_min_m=max(1, int(res.get("recommended_stream_gpu_min_m", 1) or 1)),
        recommended_ring_slots=max(1, int(res.get("recommended_ring_slots", 2) or 2)),
        probe_ms=max(0, int(res.get("probe_ms", 0) or 0)),
        probe_source="unavailable",
        honest_ceiling_note=HONEST_CEILING_NOTE,
    )

    should_probe_opencl = bool(include_gpu) and (
        cloud_handle is not None or os.environ.get("NEXUS_PROBE_OPENCL", "").strip() == "1"
    )
    if should_probe_opencl:
        temp_handle: Any = None
        handle = cloud_handle
        try:
            if handle is None and (native_ffi.cloud_available or native_ffi.load_cloud_lib() is not None):
                temp_handle = native_ffi.NexusCloudHandle()
                handle = temp_handle
            probe_fn = getattr(handle, "probe_gpu_bandwidth", None) if handle is not None else None
            if callable(probe_fn):
                gpu_res = probe_fn()
                if isinstance(gpu_res, dict) and gpu_res.get("ok"):
                    prof.gpu_vram_bw_gbps = float(gpu_res.get("gpu_vram_bw_gbps", 0.0) or 0.0)
                    prof.gpu_pcie_bw_gbps = float(gpu_res.get("gpu_pcie_bw_gbps", 0.0) or 0.0)
                    source_parts.append("opencl")
        except Exception:
            pass
        finally:
            if temp_handle is not None and callable(getattr(temp_handle, "close", None)):
                try:
                    temp_handle.close()
                except Exception:
                    pass

    prof.probe_source = "+".join(source_parts) if source_parts else "unavailable"
    return prof


__all__ = [
    "HONEST_CEILING_NOTE",
    "HardwareBusProbe",
    "compute_bus_utilization_pct",
    "probe_hardware_buses",
]
