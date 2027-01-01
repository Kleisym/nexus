"""NEXUS v57.0 HYPERBUS — Startup Hardware Bus Probe & Strict 4-Lane Partitioner.

Measures actual host RAM, sequential disk, and optional GPU RO-VRAM / D2D-VRAM /
PCIe bandwidth via the native C-ABI probes, exposes honest roofline utilization
calculations (`tok/s <= BW / active_bytes_per_token`), and partitions whole
layers and dual-bus head/FFN slices across GDDR5_RESIDENT, DUAL_BUS_CONCURRENT,
DDR4_HOST_LOCAL, and PCIE_ASYNC_PREFILL_DMA without partial-layer PCIe ping-pong.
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

HONEST_PARTITION_NOTE = (
    "Strict 4-lane partitioning assigns only atomic whole layers to GDDR5_RESIDENT "
    "and DDR4_HOST_LOCAL (zero partial-layer PCIe ping-pong); spare VRAM and host "
    "DDR4 concurrently row-split lm_head / FFN weighted by BW_gpu / (BW_gpu + BW_ram). "
    "Oversize layers stay in PCIE_ASYNC_PREFILL_DMA. Physical bus lanes cannot be widened."
)


@dataclass
class BusPartitionPlan:
    """Strict 4-lane atomic whole-layer + dual-bus concurrent partition plan."""

    num_layers: int = 0
    total_layer_bytes: int = 0
    per_layer_bytes: int = 0
    lm_head_bytes: int = 0
    vram_budget_bytes: int = 0
    ram_budget_bytes: int = 0
    gddr5_resident_layers: int = 0
    gddr5_resident_bytes: int = 0
    dual_bus_concurrent_bytes: int = 0
    dual_bus_gpu_bytes: int = 0
    dual_bus_ram_bytes: int = 0
    gpu_bw_share: float = 0.0
    ddr4_host_local_layers: int = 0
    ddr4_host_local_bytes: int = 0
    pcie_async_prefill_dma_layers: int = 0
    pcie_async_prefill_dma_bytes: int = 0
    bus_partition_mode: int = 1
    honest_aggregate_roofline_gbps: float = 0.0
    pcie_pingpong_risk_layers: int = 0
    domains: dict[str, dict[str, Any]] = None  # type: ignore[assignment]
    honest_note: str = HONEST_PARTITION_NOTE

    def __post_init__(self) -> None:
        if self.domains is None:
            self.domains = {
                "GDDR5_RESIDENT": {
                    "layers": int(self.gddr5_resident_layers),
                    "bytes": int(self.gddr5_resident_bytes),
                },
                "DUAL_BUS_CONCURRENT": {
                    "layers": 0,
                    "bytes": int(self.dual_bus_concurrent_bytes),
                    "gpu_bytes": int(self.dual_bus_gpu_bytes),
                    "ram_bytes": int(self.dual_bus_ram_bytes),
                    "gpu_bw_share": round(float(self.gpu_bw_share), 6),
                },
                "DDR4_HOST_LOCAL": {
                    "layers": int(self.ddr4_host_local_layers),
                    "bytes": int(self.ddr4_host_local_bytes),
                },
                "PCIE_ASYNC_PREFILL_DMA": {
                    "layers": int(self.pcie_async_prefill_dma_layers),
                    "bytes": int(self.pcie_async_prefill_dma_bytes),
                },
            }

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": int(self.num_layers),
            "total_layer_bytes": int(self.total_layer_bytes),
            "per_layer_bytes": int(self.per_layer_bytes),
            "lm_head_bytes": int(self.lm_head_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "bus_partition_mode": int(self.bus_partition_mode),
            "gddr5_resident_layers": int(self.gddr5_resident_layers),
            "gddr5_resident_bytes": int(self.gddr5_resident_bytes),
            "dual_bus_concurrent_bytes": int(self.dual_bus_concurrent_bytes),
            "dual_bus_gpu_bytes": int(self.dual_bus_gpu_bytes),
            "dual_bus_ram_bytes": int(self.dual_bus_ram_bytes),
            "gpu_bw_share": round(float(self.gpu_bw_share), 6),
            "ddr4_host_local_layers": int(self.ddr4_host_local_layers),
            "ddr4_host_local_bytes": int(self.ddr4_host_local_bytes),
            "pcie_async_prefill_dma_layers": int(self.pcie_async_prefill_dma_layers),
            "pcie_async_prefill_dma_bytes": int(self.pcie_async_prefill_dma_bytes),
            "honest_aggregate_roofline_gbps": round(float(self.honest_aggregate_roofline_gbps), 3),
            "pcie_pingpong_risk_layers": int(self.pcie_pingpong_risk_layers),
            "domains": dict(self.domains),
            "honest_note": str(self.honest_note),
        }


def compute_bus_partition_plan(
    total_layer_bytes: int,
    num_layers: int,
    vram_budget_bytes: int,
    ram_budget_bytes: int,
    gpu_ro_vram_gbps: float,
    ram_bw_gbps: float,
    pcie_gbps: float = 0.0,
    lm_head_bytes: int = 0,
) -> BusPartitionPlan:
    """Partition atomic whole layers and dual-bus head/FFN slices across 4 bus domains.

    Guarantees `pcie_pingpong_risk_layers == 0`: layers are never partially split
    across VRAM and host RAM. Spare VRAM after whole-layer placement and host DDR4
    co-host `lm_head` / FFN row-split bytes weighted by `BW_gpu / (BW_gpu + BW_ram)`.
    """
    n_layers = max(0, int(num_layers))
    total_b = max(0, int(total_layer_bytes))
    vram_b = max(0, int(vram_budget_bytes))
    ram_b = max(0, int(ram_budget_bytes))
    head_b = max(0, int(lm_head_bytes))
    bw_gpu = max(0.0, float(gpu_ro_vram_gbps)) if math.isfinite(float(gpu_ro_vram_gbps)) else 0.0
    bw_ram = max(0.0, float(ram_bw_gbps)) if math.isfinite(float(ram_bw_gbps)) else 0.0
    bw_pcie = max(0.0, float(pcie_gbps)) if math.isfinite(float(pcie_gbps)) else 0.0

    if bw_gpu > 0.0 and bw_ram > 0.0:
        gpu_share = bw_gpu / (bw_gpu + bw_ram)
    elif bw_gpu > 0.0:
        gpu_share = 1.0
    else:
        gpu_share = 0.0

    if n_layers == 0 or total_b == 0:
        dual_gpu = 0
        dual_ram = 0
        if head_b > 0:
            if bw_gpu > 0.0 and bw_ram > 0.0 and vram_b > 0 and ram_b > 0:
                target_gpu = int(round(head_b * gpu_share))
                dual_gpu = min(vram_b, head_b, max(1, target_gpu))
                dual_ram = min(ram_b, head_b - dual_gpu)
                rem = head_b - dual_gpu - dual_ram
                if rem > 0 and vram_b > dual_gpu:
                    dual_gpu += min(rem, vram_b - dual_gpu)
            elif bw_gpu > 0.0 and vram_b > 0:
                dual_gpu = min(vram_b, head_b)
                dual_ram = min(ram_b, head_b - dual_gpu)
            else:
                dual_ram = min(ram_b, head_b)
        active_bw = (bw_gpu if dual_gpu > 0 else 0.0) + (bw_ram if dual_ram > 0 else 0.0)
        return BusPartitionPlan(
            num_layers=n_layers,
            total_layer_bytes=total_b,
            per_layer_bytes=0,
            lm_head_bytes=head_b,
            vram_budget_bytes=vram_b,
            ram_budget_bytes=ram_b,
            dual_bus_concurrent_bytes=dual_gpu + dual_ram,
            dual_bus_gpu_bytes=dual_gpu,
            dual_bus_ram_bytes=dual_ram,
            gpu_bw_share=gpu_share,
            bus_partition_mode=(2 if (dual_gpu > 0 and dual_ram > 0) else 1),
            honest_aggregate_roofline_gbps=active_bw,
            pcie_pingpong_risk_layers=0,
            honest_note=HONEST_PARTITION_NOTE,
        )

    # Use ceil per-layer footprint for capacity checks so we never over-commit VRAM/RAM.
    per_layer_b = (total_b + n_layers - 1) // n_layers
    gddr5_layers = min(n_layers, vram_b // per_layer_b) if bw_gpu > 0.0 else 0
    gddr5_bytes = min(total_b, gddr5_layers * per_layer_b) if gddr5_layers < n_layers else total_b
    spare_vram = max(0, vram_b - gddr5_bytes)

    dual_gpu = 0
    dual_ram = 0
    if head_b > 0:
        if bw_gpu > 0.0 and bw_ram > 0.0 and spare_vram > 0 and ram_b > 0:
            target_gpu = int(round(head_b * gpu_share))
            dual_gpu = min(spare_vram, head_b, max(1, target_gpu))
            dual_ram = min(ram_b, head_b - dual_gpu)
            rem = head_b - dual_gpu - dual_ram
            if rem > 0 and spare_vram > dual_gpu:
                dual_gpu += min(rem, spare_vram - dual_gpu)
        elif bw_gpu > 0.0 and spare_vram > 0:
            dual_gpu = min(spare_vram, head_b)
            dual_ram = min(ram_b, head_b - dual_gpu)
        else:
            dual_ram = min(ram_b, head_b)

    rem_layers = max(0, n_layers - gddr5_layers)
    ram_for_layers = max(0, ram_b - dual_ram)
    ddr4_layers = min(rem_layers, ram_for_layers // per_layer_b)
    rem_after_gddr5 = max(0, total_b - gddr5_bytes)
    if ddr4_layers == rem_layers:
        ddr4_bytes = rem_after_gddr5
    else:
        ddr4_bytes = min(rem_after_gddr5, ddr4_layers * per_layer_b)

    pcie_layers = max(0, rem_layers - ddr4_layers)
    pcie_bytes = max(0, rem_after_gddr5 - ddr4_bytes)

    uses_gpu = (gddr5_bytes > 0) or (dual_gpu > 0)
    uses_ram = (ddr4_bytes > 0) or (dual_ram > 0)
    if uses_gpu or uses_ram:
        roofline_gbps = (bw_gpu if uses_gpu else 0.0) + (bw_ram if uses_ram else 0.0)
    else:
        roofline_gbps = bw_pcie

    mode = 2 if (dual_gpu > 0 and dual_ram > 0) else 1
    return BusPartitionPlan(
        num_layers=n_layers,
        total_layer_bytes=total_b,
        per_layer_bytes=per_layer_b,
        lm_head_bytes=head_b,
        vram_budget_bytes=vram_b,
        ram_budget_bytes=ram_b,
        gddr5_resident_layers=gddr5_layers,
        gddr5_resident_bytes=gddr5_bytes,
        dual_bus_concurrent_bytes=dual_gpu + dual_ram,
        dual_bus_gpu_bytes=dual_gpu,
        dual_bus_ram_bytes=dual_ram,
        gpu_bw_share=gpu_share,
        ddr4_host_local_layers=ddr4_layers,
        ddr4_host_local_bytes=ddr4_bytes,
        pcie_async_prefill_dma_layers=pcie_layers,
        pcie_async_prefill_dma_bytes=pcie_bytes,
        bus_partition_mode=mode,
        honest_aggregate_roofline_gbps=roofline_gbps,
        pcie_pingpong_risk_layers=0,
        honest_note=HONEST_PARTITION_NOTE,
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
    "BusPartitionPlan",
    "HONEST_AGGREGATE_NOTE",
    "HONEST_CEILING_NOTE",
    "HONEST_PARTITION_NOTE",
    "HardwareBusProbe",
    "compute_bus_partition_plan",
    "compute_bus_utilization_pct",
    "compute_ro_bus_utilization_pct",
    "probe_aggregate_buses",
    "probe_hardware_buses",
]
