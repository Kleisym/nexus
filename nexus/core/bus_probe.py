"""NEXUS v60.0 ABSOLUTE — Startup Hardware Bus Probe, 4-Lane Partitioner & Auto-Launch Profiler.

Measures actual host RAM, sequential disk, and optional GPU RO-VRAM / D2D-VRAM /
PCIe bandwidth via the native C-ABI probes, exposes honest roofline utilization
calculations (`tok/s <= BW / active_bytes_per_token`), partitions whole layers
and dual-bus head/FFN slices across GDDR5_RESIDENT, DUAL_BUS_CONCURRENT,
DDR4_HOST_LOCAL, and PCIE_ASYNC_PREFILL_DMA without partial-layer PCIe ping-pong,
and computes `SupernovaAutoProfile` launch configurations across any checkpoint format.
"""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from .. import native_ffi
from .._version import CODENAME, __version__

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

HONEST_AUTO_PROFILE_NOTE = (
    "honest_single_tok_ceiling_tok_s is the physical single-token roofline "
    "(effective_local_bw_gbps * 1e9 / active_bytes_per_token). "
    "projected_spec_tok_s_range is a speculative-verification multiplier estimate "
    "(depends on acceptance rate), NOT physical DRAM/VRAM/PCIe wire widening."
)

_KV_MODE_BYTES_RATIO: dict[str, float] = {
    "fp32": 1.0,
    "q8": 0.25,
    "k8v4": 0.1875,
    "stream": 0.1875,
}

# MLA compressed KV element byte footprints:
# - fp32: 4.0 B/elem
# - fp4: 18-byte Q4 block per 32 elements = 0.5625 B/elem (7.11x smaller than FP32)
# - q8:  34-byte Q8 block per 32 elements = 1.0625 B/elem (3.76x smaller than FP32)
_MLA_KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp4": 18.0 / 32.0,
    "q8": 34.0 / 32.0,
    "fp32": 4.0,
}

_DEFAULT_MLA_LATENT_DIM = 576
_DEFAULT_DISK_SLOT_MIN = 512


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


@dataclass
class SupernovaAutoProfile:
    """Zero-config NEXUS v58.0 SUPERNOVA launch & memory/KV/MTP auto-profile."""

    version: str = __version__
    codename: str = CODENAME
    format: str = "unknown"
    structural_kind: str = "dense"
    total_model_bytes: int = 0
    num_layers: int = 0
    hidden_dim: int = 0
    vocab_size: int = 0
    context_tokens: int = 4096
    ram_budget_bytes: int = 0
    vram_budget_bytes: int = 0
    vram_layers: int = 0
    ram_layers: int = 0
    disk_layers: int = 0
    bus_partition_plan: dict[str, Any] = field(default_factory=dict)
    kv_mode: str = "fp32"
    kv_stream_window_tokens: int = 4096
    kv_estimated_bytes_fp32: int = 0
    kv_estimated_bytes_selected: int = 0
    kv_estimated_saved_bytes: int = 0
    moe_vram_pool_mb: int = 0
    mtp_max_k: int = 0
    mtp_min_p: float = 0.5
    active_bytes_per_token: int = 0
    honest_single_tok_ceiling_tok_s: float = 0.0
    projected_spec_tok_s_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    spec_estimate_label: str = "speculative_multiplier_estimate_not_physical_wire_widening"
    bus_profile: dict[str, Any] = field(default_factory=dict)
    recommended_env: dict[str, str] = field(default_factory=dict)
    honest_note: str = HONEST_AUTO_PROFILE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "codename": str(self.codename),
            "format": str(self.format),
            "structural_kind": str(self.structural_kind),
            "total_model_bytes": int(self.total_model_bytes),
            "num_layers": int(self.num_layers),
            "hidden_dim": int(self.hidden_dim),
            "vocab_size": int(self.vocab_size),
            "context_tokens": int(self.context_tokens),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "vram_layers": int(self.vram_layers),
            "ram_layers": int(self.ram_layers),
            "disk_layers": int(self.disk_layers),
            "bus_partition_plan": dict(self.bus_partition_plan),
            "kv_mode": str(self.kv_mode),
            "kv_stream_window_tokens": int(self.kv_stream_window_tokens),
            "kv_estimated_bytes_fp32": int(self.kv_estimated_bytes_fp32),
            "kv_estimated_bytes_selected": int(self.kv_estimated_bytes_selected),
            "kv_estimated_saved_bytes": int(self.kv_estimated_saved_bytes),
            "moe_vram_pool_mb": int(self.moe_vram_pool_mb),
            "mtp_max_k": int(self.mtp_max_k),
            "mtp_min_p": round(float(self.mtp_min_p), 3),
            "active_bytes_per_token": int(self.active_bytes_per_token),
            "honest_single_tok_ceiling_tok_s": round(float(self.honest_single_tok_ceiling_tok_s), 3),
            "projected_spec_tok_s_range": [round(float(x), 3) for x in self.projected_spec_tok_s_range],
            "spec_estimate_label": str(self.spec_estimate_label),
            "bus_profile": dict(self.bus_profile),
            "recommended_env": dict(self.recommended_env),
            "honest_note": str(self.honest_note),
        }


def _coerce_manifest_dict(model_path_or_manifest: Any) -> dict[str, Any]:
    """Extract normalized manifest fields from a dict, dataclass, or any checkpoint path."""
    if isinstance(model_path_or_manifest, Mapping):
        raw = dict(model_path_or_manifest)
    elif dataclasses.is_dataclass(model_path_or_manifest) and not isinstance(model_path_or_manifest, type):
        raw = (
            dict(model_path_or_manifest.to_dict())
            if callable(getattr(model_path_or_manifest, "to_dict", None))
            else dict(dataclasses.asdict(model_path_or_manifest))
        )
    elif isinstance(model_path_or_manifest, (str, os.PathLike)):
        from .universal_loader import inspect_model_any_format

        inspected = inspect_model_any_format(model_path_or_manifest)
        if hasattr(inspected, "to_dict") and callable(inspected.to_dict):
            raw = dict(inspected.to_dict())
        elif dataclasses.is_dataclass(inspected) and not isinstance(inspected, type):
            raw = dict(dataclasses.asdict(inspected))
        else:
            raw = dict(inspected) if isinstance(inspected, Mapping) else {}
    else:
        raise TypeError(
            "model_path_or_manifest must be a path, ModelManifest, or mapping"
        )

    arch_prof = raw.get("architecture_profile")
    arch_d = dict(arch_prof) if isinstance(arch_prof, Mapping) else {}
    total_bytes = int(
        raw.get("total_model_bytes")
        or raw.get("total_bytes")
        or raw.get("file_size_bytes")
        or raw.get("total_param_bytes")
        or 0
    )
    num_layers = int(
        raw.get("num_layers")
        or raw.get("layers")
        or arch_d.get("num_layers")
        or 0
    )
    hidden_dim = int(raw.get("hidden_dim") or raw.get("hidden_size") or arch_d.get("hidden_dim") or 0)
    vocab_size = int(raw.get("vocab_size") or arch_d.get("vocab_size") or 0)
    num_heads = int(raw.get("num_heads") or raw.get("num_attention_heads") or arch_d.get("num_heads") or 0)
    num_kv_heads = int(raw.get("num_kv_heads") or raw.get("num_key_value_heads") or arch_d.get("num_kv_heads") or 0)
    head_dim = int(raw.get("head_dim") or arch_d.get("head_dim") or 0)
    num_experts = int(raw.get("num_experts") or raw.get("num_local_experts") or arch_d.get("num_experts") or 0)
    experts_per_tok = int(
        raw.get("experts_per_token")
        or raw.get("num_experts_per_tok")
        or arch_d.get("experts_per_token")
        or 0
    )
    has_moe = bool(
        raw.get("has_moe")
        or raw.get("has_quant_3d_moe")
        or arch_d.get("has_moe")
        or arch_d.get("has_quant_3d_moe")
        or num_experts > 1
        or "moe" in str(raw.get("structural_kind") or raw.get("architecture") or "").lower()
    )
    has_ssm = bool(
        raw.get("has_ssm")
        or arch_d.get("has_ssm")
        or "ssm" in str(raw.get("structural_kind") or raw.get("architecture") or "").lower()
        or "deltanet" in str(raw.get("structural_kind") or raw.get("architecture") or "").lower()
    )
    has_mtp = bool(
        raw.get("has_mtp")
        or raw.get("has_nextn")
        or arch_d.get("has_mtp")
        or arch_d.get("has_nextn")
        or int(raw.get("mtp_layers", 0) or 0) > 0
    )
    lm_head_bytes = int(raw.get("lm_head_bytes") or 0)
    if lm_head_bytes <= 0 and vocab_size > 0 and hidden_dim > 0:
        est_bpw = float(raw.get("estimated_bpw") or 0.0)
        if est_bpw <= 0.0 and total_bytes > 0 and num_layers > 0:
            est_bpw = 6.5 if "gguf" in str(raw.get("format", "")).lower() else 16.0
        bytes_per_elem = max(0.5, min(4.0, (est_bpw if est_bpw > 0.0 else 8.0) / 8.0))
        lm_head_bytes = int(vocab_size * hidden_dim * bytes_per_elem)

    fmt = str(raw.get("format") or "unknown").lower()
    kind_parts: list[str] = []
    explicit_kind = str(raw.get("structural_kind") or raw.get("family") or "").strip()
    if has_ssm:
        kind_parts.append("hybrid")
    if has_moe:
        kind_parts.append("moe")
    if explicit_kind and explicit_kind.lower() not in ("unknown", "generic", ""):
        struct_kind = explicit_kind
    elif kind_parts:
        struct_kind = " ".join(kind_parts)
    else:
        struct_kind = "dense" if num_layers > 0 else "generic"

    return {
        "format": fmt,
        "structural_kind": struct_kind,
        "total_model_bytes": max(0, total_bytes),
        "num_layers": max(0, num_layers),
        "hidden_dim": max(0, hidden_dim),
        "vocab_size": max(0, vocab_size),
        "num_heads": max(0, num_heads),
        "num_kv_heads": max(0, num_kv_heads),
        "head_dim": max(0, head_dim),
        "num_experts": max(0, num_experts),
        "experts_per_token": max(0, experts_per_tok),
        "has_moe": has_moe,
        "has_ssm": has_ssm,
        "has_mtp": has_mtp,
        "lm_head_bytes": max(0, lm_head_bytes),
    }


def _coerce_bus_profile_dict(bus_profile: Any) -> dict[str, Any]:
    if bus_profile is None:
        agg = probe_aggregate_buses(include_gpu=(os.environ.get("NEXUS_PROBE_OPENCL", "").strip() == "1"))
        return agg.to_dict()
    if hasattr(bus_profile, "to_dict") and callable(bus_profile.to_dict):
        d = dict(bus_profile.to_dict())
    elif isinstance(bus_profile, Mapping):
        d = dict(bus_profile)
    else:
        raise TypeError("bus_profile must be AggregateBusProfile, HardwareBusProbe, mapping, or None")

    ram_bw = float(d.get("ram_bw_gbps", 0.0) or 0.0)
    ro_bw = float(d.get("gpu_ro_vram_gbps", 0.0) or 0.0)
    d2d_bw = float(d.get("gpu_d2d_vram_gbps", 0.0) or 0.0)
    vram_bw = float(d.get("gpu_vram_bw_gbps", 0.0) or 0.0)
    pcie_bw = float(d.get("gpu_pcie_bw_gbps", 0.0) or 0.0)
    disk_bw = float(d.get("disk_seq_bw_gbps", 0.0) or 0.0)
    eff_gpu = ro_bw if ro_bw > 0.0 else (d2d_bw if d2d_bw > 0.0 else vram_bw)
    d.setdefault("ram_bw_gbps", ram_bw)
    d.setdefault("disk_seq_bw_gbps", disk_bw)
    d.setdefault("gpu_ro_vram_gbps", ro_bw if ro_bw > 0.0 else eff_gpu)
    d.setdefault("gpu_d2d_vram_gbps", d2d_bw if d2d_bw > 0.0 else eff_gpu)
    d.setdefault("gpu_pcie_bw_gbps", pcie_bw)
    d.setdefault("aggregate_local_bw_gbps", eff_gpu + ram_bw)
    return d


def compute_auto_launch_profile(
    model_path_or_manifest: Any,
    *,
    ram_budget_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    bus_profile: Any = None,
    context_tokens: int = 4096,
) -> SupernovaAutoProfile:
    """Compute a complete NEXUS v58.0 SUPERNOVA launch profile for any model format.

    Accepts a filesystem path (`.gguf`, `.safetensors`, HF dir, `.onnx`, `.pt`/`.bin`,
    `.nxls`, `.nxar`), a `ModelManifest`, or a manifest dictionary. Probes hardware
    buses automatically when `bus_profile` is omitted (avoiding unintended GPU
    context initialization unless `NEXUS_PROBE_OPENCL=1` is set).
    """
    m = _coerce_manifest_dict(model_path_or_manifest)
    bp = _coerce_bus_profile_dict(bus_profile)

    ctx = max(128, int(context_tokens))
    mib = 1024 * 1024
    if ram_budget_bytes is None:
        try:
            from .auto_tuner import _detect_available_ram_mb

            avail_ram_b = int(max(256.0, float(_detect_available_ram_mb())) * 0.75 * mib)
        except Exception:
            avail_ram_b = 4 * 1024 * mib
        eff_ram_b = avail_ram_b
    else:
        eff_ram_b = max(0, int(ram_budget_bytes))

    if vram_budget_bytes is None:
        eff_vram_b = max(0, int(bp.get("vram_budget_bytes") or bp.get("vram_total_bytes") or 0))
    else:
        eff_vram_b = max(0, int(vram_budget_bytes))

    gpu_bw = float(bp.get("gpu_ro_vram_gbps") or bp.get("gpu_d2d_vram_gbps") or bp.get("gpu_vram_bw_gbps") or 0.0)
    ram_bw = float(bp.get("ram_bw_gbps") or 0.0)
    pcie_bw = float(bp.get("gpu_pcie_bw_gbps") or 0.0)
    disk_bw = float(bp.get("disk_seq_bw_gbps") or 0.0)

    total_b = int(m["total_model_bytes"])
    n_layers = int(m["num_layers"])
    hidden = int(m["hidden_dim"])
    vocab = int(m["vocab_size"])
    lm_head_b = min(total_b, int(m["lm_head_bytes"])) if total_b > 0 else int(m["lm_head_bytes"])
    layer_pool_b = max(0, total_b - lm_head_b) if (total_b > lm_head_b and n_layers > 0) else total_b

    # Reserve a modest KV/workspace slice before whole-layer GPU placement when VRAM is tight.
    num_heads = int(m["num_heads"]) or (max(1, hidden // 128) if hidden >= 128 else 8)
    num_kv_heads = int(m["num_kv_heads"]) or max(1, num_heads // 4)
    head_dim = int(m["head_dim"]) or (max(32, hidden // max(1, num_heads)) if hidden >= 32 else 64)
    eff_layers_kv = max(1, n_layers)
    kv_per_tok_fp32 = 2 * eff_layers_kv * num_kv_heads * head_dim * 4
    kv_fp32_b = kv_per_tok_fp32 * ctx if n_layers > 0 else 0

    partition = compute_bus_partition_plan(
        total_layer_bytes=layer_pool_b,
        num_layers=n_layers,
        vram_budget_bytes=eff_vram_b,
        ram_budget_bytes=eff_ram_b,
        gpu_ro_vram_gbps=gpu_bw,
        ram_bw_gbps=ram_bw,
        pcie_gbps=pcie_bw,
        lm_head_bytes=lm_head_b,
    )

    spare_vram_b = max(0, eff_vram_b - partition.gddr5_resident_bytes - partition.dual_bus_gpu_bytes)
    spare_ram_b = max(0, eff_ram_b - partition.ddr4_host_local_bytes - partition.dual_bus_ram_bytes)
    kv_budget_b = spare_vram_b if (eff_vram_b > 0 and gpu_bw > 0.0) else spare_ram_b

    if kv_fp32_b <= 0:
        kv_mode = "fp32"
        kv_window = ctx
    elif eff_vram_b > 0 and gpu_bw > 0.0:
        if kv_fp32_b <= max(128 * mib, int(kv_budget_b * 0.25)):
            kv_mode = "fp32"
            kv_window = ctx
        elif int(kv_fp32_b * 0.25) <= max(128 * mib, int(kv_budget_b * 0.45)):
            kv_mode = "q8"
            kv_window = ctx
        elif int(kv_fp32_b * 0.1875) <= max(128 * mib, int(kv_budget_b * 0.65)) and ctx < 32768:
            kv_mode = "k8v4"
            kv_window = ctx
        else:
            kv_mode = "stream"
            fit_toks = max(512, int((max(64 * mib, kv_budget_b * 0.50)) // max(1, int(kv_per_tok_fp32 * 0.1875))))
            kv_window = min(ctx, max(512, min(4096, (fit_toks // 256) * 256 or 512)))
    else:
        if kv_fp32_b <= min(512 * mib, max(64 * mib, int(kv_budget_b * 0.20))):
            kv_mode = "fp32"
            kv_window = ctx
        elif int(kv_fp32_b * 0.25) <= max(128 * mib, int(kv_budget_b * 0.25)):
            kv_mode = "q8"
            kv_window = ctx
        elif int(kv_fp32_b * 0.1875) <= max(128 * mib, int(kv_budget_b * 0.35)) and ctx < 32768:
            kv_mode = "k8v4"
            kv_window = ctx
        else:
            kv_mode = "stream"
            kv_window = min(ctx, 2048)

    ratio = _KV_MODE_BYTES_RATIO.get(kv_mode, 1.0)
    kv_selected_b = int(round(kv_per_tok_fp32 * kv_window * ratio)) if n_layers > 0 else 0
    kv_saved_b = max(0, kv_fp32_b - kv_selected_b)

    moe_vram_pool_mb = 0
    if m["has_moe"] and eff_vram_b > 0 and gpu_bw > 0.0:
        avail_after_kv = max(0, spare_vram_b - (kv_selected_b if kv_mode != "stream" else min(kv_selected_b, spare_vram_b // 2)))
        moe_vram_pool_mb = int((avail_after_kv * 0.50) // mib)

    kind_low = str(m["structural_kind"]).lower()
    is_non_lm = any(tag in kind_low for tag in ("embed", "rerank", "vision_only", "diffusion", "audio"))
    all_local = partition.pcie_async_prefill_dma_layers == 0
    if is_non_lm:
        mtp_max_k = 0
        mtp_min_p = 1.0
    elif m["has_mtp"] and eff_vram_b > 0 and gpu_bw > 0.0 and all_local:
        mtp_max_k = 5 if spare_vram_b >= 1536 * mib else 4
        mtp_min_p = 0.45 if spare_vram_b >= 1536 * mib else 0.50
    elif m["has_mtp"]:
        mtp_max_k = 4 if all_local else 2
        mtp_min_p = 0.55 if all_local else 0.65
    elif eff_vram_b > 0 and gpu_bw > 0.0 and all_local:
        mtp_max_k = 4
        mtp_min_p = 0.50
    elif all_local:
        mtp_max_k = 3
        mtp_min_p = 0.60
    else:
        mtp_max_k = 2
        mtp_min_p = 0.65

    if m["has_moe"] and m["num_experts"] > 1 and m["experts_per_token"] > 0:
        active_frac = min(1.0, max(0.05, float(m["experts_per_token"]) / float(m["num_experts"])))
        active_bytes = int(round(layer_pool_b * active_frac)) + lm_head_b
    else:
        active_bytes = total_b

    if partition.pcie_async_prefill_dma_layers > 0 and disk_bw > 0.0 and total_b > 0:
        local_frac = float(partition.gddr5_resident_bytes + partition.ddr4_host_local_bytes + partition.dual_bus_concurrent_bytes) / float(total_b)
        local_frac = min(1.0, max(0.0, local_frac))
        local_bw = max(1e-6, partition.honest_aggregate_roofline_gbps)
        # Time-weighted harmonic mean of local bus + sequential storage reads
        time_per_byte = (local_frac / (local_bw * 1e9)) + ((1.0 - local_frac) / (disk_bw * 1e9))
        eff_bw_gbps = (1.0 / time_per_byte) / 1e9 if time_per_byte > 0.0 else disk_bw
    else:
        eff_bw_gbps = partition.honest_aggregate_roofline_gbps

    if active_bytes > 0 and eff_bw_gbps > 0.0:
        single_ceiling = (eff_bw_gbps * 1e9) / float(active_bytes)
    else:
        single_ceiling = 0.0

    if single_ceiling > 0.0 and mtp_max_k > 0:
        spec_low = round(single_ceiling * 1.15, 3)
        spec_high = round(single_ceiling * min(2.8, 1.0 + 0.35 * float(mtp_max_k)), 3)
        spec_range = [spec_low, spec_high]
    else:
        spec_range = [round(single_ceiling, 3), round(single_ceiling, 3)]

    rec_env: dict[str, str] = {
        "NEXUS_GPU_KV_MODE": kv_mode,
        "NEXUS_GPU_KV_WINDOW": str(kv_window),
        "NEXUS_MTP_MAX_K": str(mtp_max_k),
        "NEXUS_MTP_MIN_P": f"{mtp_min_p:.2f}",
        "NEXUS_BUS_PARTITION_ATOMIC": "1",
        "NEXUS_MOE_VRAM_POOL_MB": str(moe_vram_pool_mb),
        "NEXUS_DUAL_BUS_PARALLEL": "1" if partition.bus_partition_mode == 2 else "0",
    }

    return SupernovaAutoProfile(
        version=__version__,
        codename=CODENAME,
        format=str(m["format"]),
        structural_kind=str(m["structural_kind"]),
        total_model_bytes=total_b,
        num_layers=n_layers,
        hidden_dim=hidden,
        vocab_size=vocab,
        context_tokens=ctx,
        ram_budget_bytes=eff_ram_b,
        vram_budget_bytes=eff_vram_b,
        vram_layers=int(partition.gddr5_resident_layers),
        ram_layers=int(partition.ddr4_host_local_layers),
        disk_layers=int(partition.pcie_async_prefill_dma_layers),
        bus_partition_plan=partition.to_dict(),
        kv_mode=kv_mode,
        kv_stream_window_tokens=int(kv_window),
        kv_estimated_bytes_fp32=int(kv_fp32_b),
        kv_estimated_bytes_selected=int(kv_selected_b),
        kv_estimated_saved_bytes=int(kv_saved_b),
        moe_vram_pool_mb=int(moe_vram_pool_mb),
        mtp_max_k=int(mtp_max_k),
        mtp_min_p=float(mtp_min_p),
        active_bytes_per_token=int(active_bytes),
        honest_single_tok_ceiling_tok_s=float(single_ceiling),
        projected_spec_tok_s_range=spec_range,
        bus_profile=bp,
        recommended_env=rec_env,
        honest_note=HONEST_AUTO_PROFILE_NOTE,
    )


@dataclass
class FrontierAutoProfile:
    """NEXUS v59.0 FRONTIER launch profile with 1M-ctx MLA KV, Engram direct-IO, vision & draft placement."""

    version: str = __version__
    codename: str = CODENAME
    format: str = "unknown"
    structural_kind: str = "dense"
    total_model_bytes: int = 0
    backbone_bytes: int = 0
    engram_nvme_bytes: int = 0
    engram_ram_bytes: int = 0
    required_ram_bytes: int = 0
    has_engram: bool = False
    num_layers: int = 0
    hidden_dim: int = 0
    vocab_size: int = 0
    mla_latent_dim: int = _DEFAULT_MLA_LATENT_DIM
    context_tokens: int = 1048576
    ram_budget_bytes: int = 0
    vram_budget_bytes: int = 0
    mla_kv_mode: str = "fp4"
    mla_kv_bytes_fp32: int = 0
    mla_kv_bytes_fp4: int = 0
    mla_kv_bytes_q8: int = 0
    mla_kv_bytes_selected: int = 0
    mla_kv_bytes_saved_vs_fp32: int = 0
    dense_trunk_vram_bytes: int = 0
    hot_moe_expert_slots: int = 0
    moe_vram_pool_mb: int = 0
    companion_draft_path: str = ""
    companion_draft_bytes: int = 0
    companion_draft_placement: str = "none"
    mmproj_path: str = ""
    vision_mode: str = "cpu"
    vision_vram_bytes: int = 0
    expert_profile_path: str = ""
    disk_slot_min: int = _DEFAULT_DISK_SLOT_MIN
    reasoning_loop_recovery: str = "recover"
    oom_warnings: list[str] = field(default_factory=list)
    base_profile: dict[str, Any] = field(default_factory=dict)
    recommended_env: dict[str, str] = field(default_factory=dict)
    honest_note: str = HONEST_AUTO_PROFILE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "codename": str(self.codename),
            "format": str(self.format),
            "structural_kind": str(self.structural_kind),
            "total_model_bytes": int(self.total_model_bytes),
            "backbone_bytes": int(self.backbone_bytes),
            "engram_nvme_bytes": int(self.engram_nvme_bytes),
            "engram_ram_bytes": int(self.engram_ram_bytes),
            "required_ram_bytes": int(self.required_ram_bytes),
            "has_engram": bool(self.has_engram),
            "num_layers": int(self.num_layers),
            "hidden_dim": int(self.hidden_dim),
            "vocab_size": int(self.vocab_size),
            "mla_latent_dim": int(self.mla_latent_dim),
            "context_tokens": int(self.context_tokens),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "mla_kv_mode": str(self.mla_kv_mode),
            "mla_kv_bytes_fp32": int(self.mla_kv_bytes_fp32),
            "mla_kv_bytes_fp4": int(self.mla_kv_bytes_fp4),
            "mla_kv_bytes_q8": int(self.mla_kv_bytes_q8),
            "mla_kv_bytes_selected": int(self.mla_kv_bytes_selected),
            "mla_kv_bytes_saved_vs_fp32": int(self.mla_kv_bytes_saved_vs_fp32),
            "dense_trunk_vram_bytes": int(self.dense_trunk_vram_bytes),
            "hot_moe_expert_slots": int(self.hot_moe_expert_slots),
            "moe_vram_pool_mb": int(self.moe_vram_pool_mb),
            "companion_draft_path": str(self.companion_draft_path),
            "companion_draft_bytes": int(self.companion_draft_bytes),
            "companion_draft_placement": str(self.companion_draft_placement),
            "mmproj_path": str(self.mmproj_path),
            "vision_mode": str(self.vision_mode),
            "vision_vram_bytes": int(self.vision_vram_bytes),
            "expert_profile_path": str(self.expert_profile_path),
            "disk_slot_min": int(self.disk_slot_min),
            "reasoning_loop_recovery": str(self.reasoning_loop_recovery),
            "oom_warnings": [str(w) for w in self.oom_warnings],
            "base_profile": dict(self.base_profile),
            "recommended_env": dict(self.recommended_env),
            "honest_note": str(self.honest_note),
        }


def _safe_file_size_bytes(path_val: str | os.PathLike[str] | None) -> int:
    if not path_val:
        return 0
    try:
        p = os.fspath(path_val)
        if os.path.isfile(p):
            return int(os.path.getsize(p))
    except OSError:
        return 0
    return 0


def compute_frontier_launch_profile(
    model_path_or_manifest: Any,
    *,
    ram_budget_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    bus_profile: Any = None,
    context_tokens: int = 1048576,
    mla_kv_mode: str = "auto",
    has_engram: bool | None = None,
    engram_bytes: int = 0,
    mmproj_path: str | os.PathLike[str] | None = None,
    vision_mode: str = "cpu",
    draft_path: str | os.PathLike[str] | None = None,
    expert_profile_path: str | os.PathLike[str] | None = None,
) -> FrontierAutoProfile:
    """Compute a NEXUS v59.0 FRONTIER launch profile with 1M-ctx MLA KV and direct-IO Engram.

    Separates `engram_nvme_bytes` (`0 B` RAM) from `backbone_bytes` so massive
    NVMe lookup shards never inflate required host RAM, computes exact MLA KV
    footprints (`fp4`: 18/32 B/elem, `q8`: 34/32 B/elem, `fp32`: 4 B/elem),
    keeps `vision_mode="cpu"` at `0` VRAM bytes, and emits explicit OOM warnings
    when FP32 MLA KV would exceed available VRAM.
    """
    m = _coerce_manifest_dict(model_path_or_manifest)
    raw_map: dict[str, Any] = {}
    if isinstance(model_path_or_manifest, Mapping):
        raw_map = dict(model_path_or_manifest)
    elif dataclasses.is_dataclass(model_path_or_manifest) and not isinstance(model_path_or_manifest, type):
        raw_map = (
            dict(model_path_or_manifest.to_dict())
            if callable(getattr(model_path_or_manifest, "to_dict", None))
            else dict(dataclasses.asdict(model_path_or_manifest))
        )

    bp = _coerce_bus_profile_dict(bus_profile)
    ctx = max(128, int(context_tokens))
    mib = 1024 * 1024
    gib = 1024 * mib

    raw_total_b = int(m["total_model_bytes"])
    manifest_engram_b = int(raw_map.get("engram_bytes") or raw_map.get("engram_nvme_bytes") or 0)
    eff_engram_b = max(0, int(engram_bytes) if int(engram_bytes) > 0 else manifest_engram_b)
    if has_engram is None:
        inferred_engram = bool(
            eff_engram_b > 0
            or raw_map.get("has_engram")
            or "engram" in str(m.get("structural_kind") or "").lower()
        )
    else:
        inferred_engram = bool(has_engram) or (eff_engram_b > 0)

    if inferred_engram and eff_engram_b > 0:
        if raw_total_b > eff_engram_b:
            backbone_b = raw_total_b - eff_engram_b
            total_b = raw_total_b
        else:
            backbone_b = raw_total_b
            total_b = raw_total_b + eff_engram_b
    else:
        backbone_b = raw_total_b
        total_b = raw_total_b
        eff_engram_b = 0 if not inferred_engram else eff_engram_b

    # Feed backbone-only manifest into base auto-profile so Engram never inflates RAM tiering.
    backbone_manifest = dict(m)
    backbone_manifest["total_model_bytes"] = backbone_b
    base = compute_auto_launch_profile(
        backbone_manifest,
        ram_budget_bytes=ram_budget_bytes,
        vram_budget_bytes=vram_budget_bytes,
        bus_profile=bp,
        context_tokens=ctx,
    )
    eff_ram_b = int(base.ram_budget_bytes)
    eff_vram_b = int(base.vram_budget_bytes)
    n_layers = int(m["num_layers"])

    # Determine MLA compressed KV latent dim (kv_lora_rank + qk_rope_head_dim when known).
    arch_d = raw_map.get("architecture_profile")
    arch_map = dict(arch_d) if isinstance(arch_d, Mapping) else {}
    kv_lora = int(raw_map.get("kv_lora_rank") or arch_map.get("kv_lora_rank") or 0)
    qk_rope = int(raw_map.get("qk_rope_head_dim") or arch_map.get("qk_rope_head_dim") or 0)
    explicit_mla_dim = int(raw_map.get("mla_latent_dim") or arch_map.get("mla_latent_dim") or 0)
    if explicit_mla_dim > 0:
        mla_dim = explicit_mla_dim
    elif kv_lora > 0:
        mla_dim = kv_lora + (qk_rope if qk_rope > 0 else 64)
    else:
        mla_dim = _DEFAULT_MLA_LATENT_DIM

    mla_elems = ctx * max(0, n_layers) * mla_dim
    mla_fp32_b = int(round(mla_elems * _MLA_KV_BYTES_PER_ELEM["fp32"]))
    mla_q8_b = int(round(mla_elems * _MLA_KV_BYTES_PER_ELEM["q8"]))
    mla_fp4_b = int(round(mla_elems * _MLA_KV_BYTES_PER_ELEM["fp4"]))

    req_mode = str(mla_kv_mode or "auto").strip().lower()
    oom_warnings: list[str] = []
    if eff_vram_b > 0 and mla_fp32_b > eff_vram_b:
        oom_warnings.append(
            f"fp32_mla_kv_oom: {mla_fp32_b / float(gib):.2f} GiB exceeds {eff_vram_b / float(gib):.2f} GiB VRAM budget; use fp4 or q8"
        )
    elif eff_vram_b == 0 and mla_fp32_b > 64 * gib:
        oom_warnings.append(
            f"fp32_mla_kv_high_mem: {mla_fp32_b / float(gib):.2f} GiB at ctx={ctx}; recommend compressed fp4 ({mla_fp4_b / float(gib):.2f} GiB)"
        )

    if req_mode in ("fp4", "q8", "fp32"):
        sel_mla_mode = req_mode
    else:
        if eff_vram_b > 0:
            if mla_fp32_b <= int(eff_vram_b * 0.25):
                sel_mla_mode = "fp32"
            elif mla_q8_b <= int(eff_vram_b * 0.35):
                sel_mla_mode = "q8"
            else:
                sel_mla_mode = "fp4"
        else:
            sel_mla_mode = "fp4" if ctx >= 65536 else ("q8" if ctx >= 8192 else "fp32")

    mla_sel_b = {"fp4": mla_fp4_b, "q8": mla_q8_b, "fp32": mla_fp32_b}[sel_mla_mode]
    mla_saved_b = max(0, mla_fp32_b - mla_sel_b)

    # Vision mmproj placement (cpu mode keeps 0 VRAM bytes).
    mm_str = str(mmproj_path) if mmproj_path else ""
    mm_bytes = _safe_file_size_bytes(mmproj_path) if mm_str else 0
    if mm_str and mm_bytes <= 0:
        mm_bytes = 512 * mib
    v_req = str(vision_mode or "cpu").strip().lower()
    if v_req not in ("cpu", "gpu", "auto"):
        v_req = "cpu"
    if not mm_str:
        resolved_vmode = "cpu" if v_req != "gpu" else "gpu"
        vision_vram_b = 0
    elif v_req == "cpu":
        resolved_vmode = "cpu"
        vision_vram_b = 0
    elif v_req == "gpu":
        resolved_vmode = "gpu"
        vision_vram_b = mm_bytes
    else:
        if eff_vram_b > mm_bytes + mla_sel_b + 1024 * mib:
            resolved_vmode = "gpu"
            vision_vram_b = mm_bytes
        else:
            resolved_vmode = "cpu"
            vision_vram_b = 0

    # Companion draft model placement.
    draft_str = str(draft_path) if draft_path else ""
    draft_bytes = _safe_file_size_bytes(draft_path) if draft_str else 0
    if draft_str and draft_bytes <= 0:
        draft_bytes = 512 * mib
    if not draft_str:
        draft_place = "none"
        draft_vram_b = 0
    elif eff_vram_b > mla_sel_b + vision_vram_b + draft_bytes + 512 * mib:
        draft_place = "vram"
        draft_vram_b = draft_bytes
    else:
        draft_place = "ram"
        draft_vram_b = 0

    # Dense-trunk VRAM reservation and hot MoE expert VRAM slot estimation.
    has_moe = bool(m["has_moe"])
    num_experts = max(0, int(m["num_experts"]))
    if has_moe and num_experts > 1 and backbone_b > 0:
        dense_trunk_est = int(round(backbone_b * 0.20))
        moe_pool_total_b = max(0, backbone_b - dense_trunk_est)
        est_expert_b = max(1, moe_pool_total_b // max(1, max(1, n_layers) * num_experts))
    else:
        dense_trunk_est = backbone_b
        est_expert_b = 0

    if eff_vram_b > 0:
        avail_for_trunk = max(0, eff_vram_b - mla_sel_b - vision_vram_b - draft_vram_b)
        dense_trunk_vram_b = min(dense_trunk_est, avail_for_trunk)
        spare_for_moe_b = max(0, avail_for_trunk - dense_trunk_vram_b)
        hot_moe_slots = int(spare_for_moe_b // est_expert_b) if (has_moe and est_expert_b > 0) else 0
        moe_vram_pool_mb = int(spare_for_moe_b // mib) if has_moe else 0
    else:
        dense_trunk_vram_b = 0
        hot_moe_slots = 0
        moe_vram_pool_mb = 0

    exp_prof_str = str(expert_profile_path) if expert_profile_path else ""
    disk_slot_min = _DEFAULT_DISK_SLOT_MIN
    env_dsm = os.environ.get("NEXUS_DISK_SLOT_MIN", "").strip()
    if env_dsm.isdigit() and int(env_dsm) > 0:
        disk_slot_min = int(env_dsm)

    rec_env = dict(base.recommended_env)
    rec_env["NEXUS_MLA_KV_MODE"] = sel_mla_mode
    rec_env["NEXUS_DISK_SLOT_MIN"] = str(disk_slot_min)
    rec_env["NEXUS_VISION_MODE"] = resolved_vmode
    rec_env["NEXUS_ENGRAM_DIRECT_IO"] = "1" if inferred_engram else "0"
    rec_env["NEXUS_REASONING_LOOP_RECOVERY"] = "recover"
    rec_env["NEXUS_MOE_VRAM_POOL_MB"] = str(moe_vram_pool_mb)
    if exp_prof_str:
        rec_env["NEXUS_EXPERT_PROFILE"] = exp_prof_str
    if mm_str:
        rec_env["NEXUS_MMPROJ_PATH"] = mm_str
    if draft_str:
        rec_env["NEXUS_DRAFT_GGUF"] = draft_str

    return FrontierAutoProfile(
        version=__version__,
        codename=CODENAME,
        format=str(m["format"]),
        structural_kind=str(m["structural_kind"]),
        total_model_bytes=total_b,
        backbone_bytes=backbone_b,
        engram_nvme_bytes=eff_engram_b,
        engram_ram_bytes=0,
        required_ram_bytes=backbone_b,
        has_engram=inferred_engram,
        num_layers=n_layers,
        hidden_dim=int(m["hidden_dim"]),
        vocab_size=int(m["vocab_size"]),
        mla_latent_dim=mla_dim,
        context_tokens=ctx,
        ram_budget_bytes=eff_ram_b,
        vram_budget_bytes=eff_vram_b,
        mla_kv_mode=sel_mla_mode,
        mla_kv_bytes_fp32=mla_fp32_b,
        mla_kv_bytes_fp4=mla_fp4_b,
        mla_kv_bytes_q8=mla_q8_b,
        mla_kv_bytes_selected=mla_sel_b,
        mla_kv_bytes_saved_vs_fp32=mla_saved_b,
        dense_trunk_vram_bytes=dense_trunk_vram_b,
        hot_moe_expert_slots=hot_moe_slots,
        moe_vram_pool_mb=moe_vram_pool_mb,
        companion_draft_path=draft_str,
        companion_draft_bytes=draft_bytes,
        companion_draft_placement=draft_place,
        mmproj_path=mm_str,
        vision_mode=resolved_vmode,
        vision_vram_bytes=vision_vram_b,
        expert_profile_path=exp_prof_str,
        disk_slot_min=disk_slot_min,
        reasoning_loop_recovery="recover",
        oom_warnings=oom_warnings,
        base_profile=base.to_dict(),
        recommended_env=rec_env,
        honest_note=HONEST_AUTO_PROFILE_NOTE,
    )


@dataclass
class AbsoluteAutoProfile:
    """NEXUS v60.0 ABSOLUTE launch profile covering multi-backend GPU, adaptive MTP, Q8_K, MXFP4, batching & resumable prefill."""

    version: str = "60.0.0"
    codename: str = "ABSOLUTE"
    format: str = "unknown"
    structural_kind: str = "dense"
    backend: str = "opencl"
    available_backends: list[str] = field(default_factory=lambda: ["opencl", "cpu"])
    metal_enabled: bool = False
    context_tokens: int = 300000
    ram_budget_bytes: int = 0
    vram_budget_bytes: int = 0
    adaptive_mtp_enabled: bool = True
    mtp_k_min: int = 2
    mtp_k_max: int = 6
    adaptive_mtp_k: int = 4
    tree_spec_enabled: bool = True
    q8k_cpu_prefill: bool = True
    q8k_prefill_min_m: int = 8
    mxfp4_enabled: bool = True
    mxfp4_qtype: int = 39
    deltanet_chunk_wy: bool = False
    continuous_batching: bool = True
    max_batch_size: int = 16
    prefill_checkpoint_interval: int = 4096
    resumable_context_tokens: int = 300000
    estimated_checkpoints_300k: int = 73
    lora_path: str = ""
    honest_single_tok_ceiling_tok_s: float = 0.0
    physical_ceiling_disclosed: bool = True
    base_frontier_profile: dict[str, Any] = field(default_factory=dict)
    recommended_env: dict[str, str] = field(default_factory=dict)
    honest_note: str = HONEST_AUTO_PROFILE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "codename": str(self.codename),
            "format": str(self.format),
            "structural_kind": str(self.structural_kind),
            "backend": str(self.backend),
            "available_backends": [str(b) for b in self.available_backends],
            "metal_enabled": bool(self.metal_enabled),
            "context_tokens": int(self.context_tokens),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "adaptive_mtp_enabled": bool(self.adaptive_mtp_enabled),
            "mtp_k_min": int(self.mtp_k_min),
            "mtp_k_max": int(self.mtp_k_max),
            "adaptive_mtp_k": int(self.adaptive_mtp_k),
            "tree_spec_enabled": bool(self.tree_spec_enabled),
            "q8k_cpu_prefill": bool(self.q8k_cpu_prefill),
            "q8k_prefill_min_m": int(self.q8k_prefill_min_m),
            "mxfp4_enabled": bool(self.mxfp4_enabled),
            "mxfp4_qtype": int(self.mxfp4_qtype),
            "deltanet_chunk_wy": bool(self.deltanet_chunk_wy),
            "continuous_batching": bool(self.continuous_batching),
            "max_batch_size": int(self.max_batch_size),
            "prefill_checkpoint_interval": int(self.prefill_checkpoint_interval),
            "resumable_context_tokens": int(self.resumable_context_tokens),
            "estimated_checkpoints_300k": int(self.estimated_checkpoints_300k),
            "lora_path": str(self.lora_path),
            "honest_single_tok_ceiling_tok_s": round(float(self.honest_single_tok_ceiling_tok_s), 3),
            "physical_ceiling_disclosed": bool(self.physical_ceiling_disclosed),
            "base_frontier_profile": dict(self.base_frontier_profile),
            "recommended_env": dict(self.recommended_env),
            "honest_note": str(self.honest_note),
        }


def compute_absolute_launch_profile(
    model_path_or_manifest: Any,
    *,
    ram_budget_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    bus_profile: Any = None,
    context_tokens: int = 300000,
    preferred_backend: str = "auto",
    prefer_metal: bool = False,
    mla_kv_mode: str = "auto",
    has_engram: bool | None = None,
    engram_bytes: int = 0,
    mmproj_path: str | os.PathLike[str] | None = None,
    vision_mode: str = "cpu",
    draft_path: str | os.PathLike[str] | None = None,
    expert_profile_path: str | os.PathLike[str] | None = None,
    lora_path: str | os.PathLike[str] | None = None,
    tree_spec: bool = True,
    continuous_batch: bool = True,
    max_batch_size: int = 16,
    prefill_checkpoint_interval: int = 4096,
) -> AbsoluteAutoProfile:
    """Compute a complete NEXUS v60.0 ABSOLUTE launch profile across all GPU backends.

    Covers OpenCL/CUDA/Vulkan/Metal backend selection, adaptive MTP K=2..6,
    CPU Q8_K prefill, OCP MXFP4 (`qtype=39`), chunk-parallel DeltaNet WY,
    continuous batching (`max_batch_size=16`), resumable 300k-token prefill
    checkpointing (`4096` default interval), and honest physical-ceiling disclosure.
    """
    import sys as _sys

    m = _coerce_manifest_dict(model_path_or_manifest)
    frontier = compute_frontier_launch_profile(
        model_path_or_manifest,
        ram_budget_bytes=ram_budget_bytes,
        vram_budget_bytes=vram_budget_bytes,
        bus_profile=bus_profile,
        context_tokens=max(128, int(context_tokens)),
        mla_kv_mode=mla_kv_mode,
        has_engram=has_engram,
        engram_bytes=engram_bytes,
        mmproj_path=mmproj_path,
        vision_mode=vision_mode,
        draft_path=draft_path,
        expert_profile_path=expert_profile_path,
    )
    f_dict = frontier.to_dict()
    base_d = f_dict.get("base_profile") if isinstance(f_dict.get("base_profile"), Mapping) else {}
    ceiling_tok_s = float(base_d.get("honest_single_tok_ceiling_tok_s", 0.0) or 0.0)

    avail_backends: list[str] = ["opencl", "vulkan", "cuda", "cpu"]
    if _sys.platform == "darwin" or prefer_metal:
        avail_backends = ["metal", "vulkan", "opencl", "cpu"]

    req_be = str(preferred_backend or "auto").strip().lower()
    if prefer_metal or req_be == "metal":
        sel_backend = "metal"
        metal_on = True
    elif req_be in ("opencl", "cuda", "vulkan", "cpu"):
        sel_backend = req_be
        metal_on = False
    else:
        if _sys.platform == "darwin":
            sel_backend = "metal"
            metal_on = True
        else:
            sel_backend = "opencl"
            metal_on = False

    has_ssm = bool(m.get("has_ssm", False)) or "ssm" in str(m.get("structural_kind", "")).lower()
    has_moe = bool(m.get("has_moe", False))
    eff_vram_b = int(frontier.vram_budget_bytes)
    eff_ram_b = int(frontier.ram_budget_bytes)
    ckpt_iv = max(256, int(prefill_checkpoint_interval))
    resumable_ctx = max(128, int(context_tokens))
    est_ckpts = max(1, resumable_ctx // ckpt_iv) if resumable_ctx >= ckpt_iv else 0

    # Adaptive MTP K=2..6 scaled by structure & available VRAM headroom.
    if has_ssm:
        mtp_k = 3
    elif has_moe and eff_vram_b >= 4 * 1024 * 1024 * 1024:
        mtp_k = 5
    elif eff_vram_b >= 8 * 1024 * 1024 * 1024:
        mtp_k = 6
    elif eff_vram_b > 0:
        mtp_k = 4
    else:
        mtp_k = 2

    eff_batch = max(1, int(max_batch_size)) if continuous_batch else 1
    lora_str = str(lora_path) if lora_path else ""

    rec_env = dict(frontier.recommended_env)
    rec_env.update(
        {
            "NEXUS_GPU_BACKEND": sel_backend,
            "NEXUS_METAL": "1" if metal_on else "0",
            "NEXUS_ADAPTIVE_MTP_K_MIN": "2",
            "NEXUS_ADAPTIVE_MTP_K_MAX": "6",
            "NEXUS_ADAPTIVE_MTP_K": str(mtp_k),
            "NEXUS_TREE_SPEC": "1" if tree_spec else "0",
            "NEXUS_Q8K_CPU_PREFILL": "1",
            "NEXUS_MXFP4": "1",
            "NEXUS_DELTANET_CHUNK_WY": "1" if has_ssm else "0",
            "NEXUS_CONTINUOUS_BATCH": "1" if continuous_batch else "0",
            "NEXUS_MAX_BATCH_SIZE": str(eff_batch),
            "NEXUS_PREFILL_CHECKPOINT_INTERVAL": str(ckpt_iv),
        }
    )
    if lora_str:
        rec_env["NEXUS_LORA_PATH"] = lora_str

    return AbsoluteAutoProfile(
        version="60.0.0",
        codename="ABSOLUTE",
        format=str(frontier.format),
        structural_kind=str(frontier.structural_kind),
        backend=sel_backend,
        available_backends=avail_backends,
        metal_enabled=metal_on,
        context_tokens=resumable_ctx,
        ram_budget_bytes=eff_ram_b,
        vram_budget_bytes=eff_vram_b,
        adaptive_mtp_enabled=True,
        mtp_k_min=2,
        mtp_k_max=6,
        adaptive_mtp_k=mtp_k,
        tree_spec_enabled=bool(tree_spec),
        q8k_cpu_prefill=True,
        q8k_prefill_min_m=8,
        mxfp4_enabled=True,
        mxfp4_qtype=39,
        deltanet_chunk_wy=has_ssm,
        continuous_batching=bool(continuous_batch),
        max_batch_size=eff_batch,
        prefill_checkpoint_interval=ckpt_iv,
        resumable_context_tokens=resumable_ctx,
        estimated_checkpoints_300k=est_ckpts,
        lora_path=lora_str,
        honest_single_tok_ceiling_tok_s=ceiling_tok_s,
        physical_ceiling_disclosed=True,
        base_frontier_profile=f_dict,
        recommended_env=rec_env,
        honest_note=HONEST_AUTO_PROFILE_NOTE,
    )


@dataclass
class OmnipotenceAutoProfile:
    """NEXUS v61.0 OMNIPOTENCE launch profile spanning V8 hooks, Quest/ShadowKV, EAGLE, I2_S/NVFP4/FP8, grammar FSM & native batching."""

    version: str = "61.0.0"
    codename: str = "OMNIPOTENCE"
    format: str = "unknown"
    structural_kind: str = "dense"
    backend: str = "opencl"
    hook_tier_target: str = "v8"
    context_tokens: int = 300000
    ram_budget_bytes: int = 0
    vram_budget_bytes: int = 0
    step_batch_enabled: bool = True
    step_batch_size: int = 4
    max_batch_size: int = 16
    quest_kv_enabled: bool = False
    quest_page_size: int = 64
    quest_budget_pages: int = 16
    shadow_kv_enabled: bool = False
    eagle_draft_enabled: bool = False
    grammar_fsm_enabled: bool = True
    i2s_enabled: bool = True
    nvfp4_enabled: bool = True
    fp8_block_gemm_enabled: bool = True
    numa_moe_enabled: bool = False
    disaggregated_pd_ready: bool = True
    honest_single_tok_ceiling_tok_s: float = 0.0
    physical_ceiling_disclosed: bool = True
    base_absolute_profile: dict[str, Any] = field(default_factory=dict)
    recommended_env: dict[str, str] = field(default_factory=dict)
    honest_note: str = HONEST_AUTO_PROFILE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "codename": str(self.codename),
            "format": str(self.format),
            "structural_kind": str(self.structural_kind),
            "backend": str(self.backend),
            "hook_tier_target": str(self.hook_tier_target),
            "context_tokens": int(self.context_tokens),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "step_batch_enabled": bool(self.step_batch_enabled),
            "step_batch_size": int(self.step_batch_size),
            "max_batch_size": int(self.max_batch_size),
            "quest_kv_enabled": bool(self.quest_kv_enabled),
            "quest_page_size": int(self.quest_page_size),
            "quest_budget_pages": int(self.quest_budget_pages),
            "shadow_kv_enabled": bool(self.shadow_kv_enabled),
            "eagle_draft_enabled": bool(self.eagle_draft_enabled),
            "grammar_fsm_enabled": bool(self.grammar_fsm_enabled),
            "i2s_enabled": bool(self.i2s_enabled),
            "nvfp4_enabled": bool(self.nvfp4_enabled),
            "fp8_block_gemm_enabled": bool(self.fp8_block_gemm_enabled),
            "numa_moe_enabled": bool(self.numa_moe_enabled),
            "disaggregated_pd_ready": bool(self.disaggregated_pd_ready),
            "honest_single_tok_ceiling_tok_s": round(float(self.honest_single_tok_ceiling_tok_s), 3),
            "physical_ceiling_disclosed": bool(self.physical_ceiling_disclosed),
            "base_absolute_profile": dict(self.base_absolute_profile),
            "recommended_env": dict(self.recommended_env),
            "honest_note": str(self.honest_note),
        }


def compute_omnipotence_launch_profile(
    model_path_or_manifest: Any,
    *,
    ram_budget_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    bus_profile: Any = None,
    context_tokens: int = 300000,
    preferred_backend: str = "auto",
    prefer_metal: bool = False,
    mla_kv_mode: str = "auto",
    quest_kv: bool | None = None,
    quest_page_size: int = 64,
    quest_budget_pages: int = 0,
    eagle_head: bool | None = None,
    step_batch_size: int = 0,
    max_batch_size: int = 16,
    grammar_fsm: bool = True,
    lora_path: str | os.PathLike[str] | None = None,
    prefill_checkpoint_interval: int = 4096,
) -> OmnipotenceAutoProfile:
    """Compute a NEXUS v61.0 OMNIPOTENCE launch profile from probed hardware & checkpoint."""
    m = _coerce_manifest_dict(model_path_or_manifest)
    abs_prof = compute_absolute_launch_profile(
        model_path_or_manifest,
        ram_budget_bytes=ram_budget_bytes,
        vram_budget_bytes=vram_budget_bytes,
        bus_profile=bus_profile,
        context_tokens=context_tokens,
        preferred_backend=preferred_backend,
        prefer_metal=prefer_metal,
        mla_kv_mode=mla_kv_mode,
        lora_path=lora_path,
        tree_spec=True,
        continuous_batch=True,
        max_batch_size=max_batch_size,
        prefill_checkpoint_interval=prefill_checkpoint_interval,
    )
    abs_d = abs_prof.to_dict()
    eff_vram_b = int(abs_prof.vram_budget_bytes)
    eff_ram_b = int(abs_prof.ram_budget_bytes)
    ctx = max(128, int(context_tokens))
    gib = 1024 * 1024 * 1024
    eff_max_b = max(1, min(16, int(max_batch_size)))

    if int(step_batch_size) > 0:
        eff_batch = max(1, min(eff_max_b, int(step_batch_size)))
    elif eff_vram_b >= 8 * gib:
        eff_batch = min(eff_max_b, 8)
    elif eff_vram_b >= 3 * gib:
        eff_batch = min(eff_max_b, 4)
    elif eff_ram_b >= 12 * gib:
        eff_batch = min(eff_max_b, 4)
    else:
        eff_batch = min(eff_max_b, 2)

    q_ps = max(8, int(quest_page_size))
    total_pages = max(1, (ctx + q_ps - 1) // q_ps)
    eff_quest = bool(quest_kv) if quest_kv is not None else (ctx >= 4096 or (0 < eff_vram_b < 8 * gib))
    if int(quest_budget_pages) > 0:
        q_budget = min(total_pages, int(quest_budget_pages))
    else:
        q_budget = min(total_pages, max(4, min(64, total_pages // 4)))

    shadow_kv_on = ctx >= 32768
    has_moe = bool(m.get("has_moe", False))
    numa_moe_on = bool(has_moe and eff_ram_b >= 8 * gib)
    eff_eagle = bool(eagle_head) if eagle_head is not None else (eff_vram_b >= 2 * gib or eff_ram_b >= 8 * gib)
    hook_target = "cpu" if abs_prof.backend == "cpu" else "v8"

    rec_env = dict(abs_prof.recommended_env)
    rec_env.update(
        {
            "NEXUS_HOOK_TIER_TARGET": hook_target,
            "NEXUS_STEP_BATCH": "1",
            "NEXUS_STEP_BATCH_SIZE": str(eff_batch),
            "NEXUS_QUEST_KV": "1" if eff_quest else "0",
            "NEXUS_QUEST_PAGE_SIZE": str(q_ps),
            "NEXUS_QUEST_BUDGET_PAGES": str(q_budget),
            "NEXUS_SHADOW_KV": "1" if shadow_kv_on else "0",
            "NEXUS_EAGLE_DRAFT": "1" if eff_eagle else "0",
            "NEXUS_GRAMMAR_FSM": "1" if grammar_fsm else "0",
            "NEXUS_I2_S": "1",
            "NEXUS_NVFP4": "1",
            "NEXUS_FP8_BLOCK_GEMM": "1",
            "NEXUS_NUMA_MOE": "1" if numa_moe_on else "0",
        }
    )

    return OmnipotenceAutoProfile(
        version="61.0.0",
        codename="OMNIPOTENCE",
        format=str(abs_prof.format),
        structural_kind=str(abs_prof.structural_kind),
        backend=str(abs_prof.backend),
        hook_tier_target=hook_target,
        context_tokens=ctx,
        ram_budget_bytes=eff_ram_b,
        vram_budget_bytes=eff_vram_b,
        step_batch_enabled=True,
        step_batch_size=eff_batch,
        max_batch_size=eff_max_b,
        quest_kv_enabled=eff_quest,
        quest_page_size=q_ps,
        quest_budget_pages=q_budget,
        shadow_kv_enabled=shadow_kv_on,
        eagle_draft_enabled=eff_eagle,
        grammar_fsm_enabled=bool(grammar_fsm),
        i2s_enabled=True,
        nvfp4_enabled=True,
        fp8_block_gemm_enabled=True,
        numa_moe_enabled=numa_moe_on,
        disaggregated_pd_ready=True,
        honest_single_tok_ceiling_tok_s=float(abs_prof.honest_single_tok_ceiling_tok_s),
        physical_ceiling_disclosed=True,
        base_absolute_profile=abs_d,
        recommended_env=rec_env,
        honest_note=HONEST_AUTO_PROFILE_NOTE,
    )


__all__ = [
    "AbsoluteAutoProfile",
    "AggregateBusProfile",
    "BusPartitionPlan",
    "FrontierAutoProfile",
    "HONEST_AGGREGATE_NOTE",
    "HONEST_AUTO_PROFILE_NOTE",
    "HONEST_CEILING_NOTE",
    "HONEST_PARTITION_NOTE",
    "HardwareBusProbe",
    "OmnipotenceAutoProfile",
    "SupernovaAutoProfile",
    "compute_absolute_launch_profile",
    "compute_auto_launch_profile",
    "compute_bus_partition_plan",
    "compute_bus_utilization_pct",
    "compute_frontier_launch_profile",
    "compute_omnipotence_launch_profile",
    "compute_ro_bus_utilization_pct",
    "probe_aggregate_buses",
    "probe_hardware_buses",
]
