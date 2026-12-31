"""Universal hardware auto-tuner & giant-model tier planner.

Combines fast header-only inspection (`inspect_model_any_format`) with native
`cloud_gpu_compute_tier_plan` (and an exact Python mirror when the cloud DLL is
unavailable) to pick optimal VRAM / RAM / disk tiering, KV storage mode, async
ring depth, MoE demand-paging cache, and `lm_head` row-tiling across any format.
"""
from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .. import native_ffi as _ffi
from .universal_loader import ModelManifest, inspect_model_any_format

_MIB = 1024 * 1024
_DEFAULT_FALLBACK_RAM_MB = 4096.0


def _detect_available_ram_mb() -> float:
    try:
        import psutil  # type: ignore[import-untyped]

        return float(psutil.virtual_memory().available) / float(_MIB)
    except Exception:
        pass

    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = _MemoryStatusEx()
            ms.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
                return float(ms.ullAvailPhys) / float(_MIB)
        except Exception:
            pass
    elif sys_name == "linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
        except Exception:
            pass
    else:
        try:
            page_sz = os.sysconf("SC_PAGE_SIZE")
            pages = os.sysconf("SC_AVPHYS_PAGES")
            if page_sz > 0 and pages > 0:
                return float(page_sz * pages) / float(_MIB)
        except Exception:
            pass

    return _DEFAULT_FALLBACK_RAM_MB


@dataclass
class HardwareBudget:
    """Target machine RAM / VRAM / disk / thread budget."""

    ram_mb: float
    vram_mb: float = 0.0
    disk_dir: Optional[str] = None
    threads: int = 0

    def __post_init__(self) -> None:
        self.ram_mb = max(0.0, float(self.ram_mb))
        self.vram_mb = max(0.0, float(self.vram_mb))
        if self.threads <= 0:
            self.threads = max(1, int(os.cpu_count() or 1))

    @classmethod
    def detect(
        cls,
        *,
        ram_mb: Optional[float] = None,
        vram_mb: Optional[float] = None,
        disk_dir: Optional[str | os.PathLike[str]] = None,
        threads: Optional[int] = None,
    ) -> "HardwareBudget":
        eff_ram = _detect_available_ram_mb() if ram_mb is None else float(ram_mb)
        eff_vram = 0.0 if vram_mb is None else float(vram_mb)
        eff_threads = max(1, int(os.cpu_count() or 1)) if threads is None else int(threads)
        eff_dir = os.fspath(disk_dir) if disk_dir is not None else None
        return cls(ram_mb=eff_ram, vram_mb=eff_vram, disk_dir=eff_dir, threads=eff_threads)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GiantModelTierPlan:
    """Deterministic tier-placement & streaming execution plan for any checkpoint."""

    format: str
    total_model_bytes: int
    num_layers: int
    vram_layers: int
    ram_layers: int
    disk_layers: int
    staging_bytes: int
    use_disk_kv: bool
    kv_mode: str
    use_streaming: bool
    moe_demand_paged: bool
    moe_expert_cache_mb: float
    recommended_ring_slots: int
    recommended_head_tile_rows: int
    estimated_peak_ram_mb: float
    estimated_peak_vram_mb: float
    strategy_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_layer_bytes(manifest: ModelManifest, eff_layers: int) -> int:
    if manifest.total_bytes <= 0 or eff_layers <= 0:
        return 0
    # Reserve ~15% for embeddings / lm_head / metadata when distributing across layers.
    bulk_bytes = int(manifest.total_bytes * 0.85) if manifest.num_layers > 0 else manifest.total_bytes
    return max(1, (bulk_bytes + eff_layers - 1) // eff_layers)


def _python_tier_plan(
    total_model_bytes: int,
    layer_bytes: int,
    num_layers: int,
    ram_budget_bytes: int,
    vram_budget_bytes: int,
) -> dict[str, Any]:
    """Exact mirror of native `nexus_gpu_compute_tier_plan`."""
    if num_layers <= 0:
        return {
            "vram_layers": 0,
            "ram_layers": 0,
            "disk_layers": 0,
            "staging_bytes": 0,
            "use_disk_kv": False,
            "ok": False,
        }
    eff_layer = (
        int(layer_bytes)
        if layer_bytes > 0
        else (0 if total_model_bytes == 0 else ((total_model_bytes - 1) // num_layers) + 1)
    )
    if eff_layer <= 0:
        return {
            "vram_layers": 0,
            "ram_layers": 0,
            "disk_layers": 0,
            "staging_bytes": 0,
            "use_disk_kv": False,
            "ok": False,
        }
    eff_vram = max(0, int(vram_budget_bytes))
    eff_ram = max(0, int(ram_budget_bytes))
    all_layers_bytes = eff_layer * num_layers
    all_need = max(int(total_model_bytes), all_layers_bytes)

    vram_layers = 0
    ram_layers = 0
    disk_layers = 0
    staging_bytes = 0
    use_disk_kv = False

    if eff_vram >= all_need:
        vram_layers = num_layers
    else:
        if eff_vram > 0:
            default_stage = 64 * _MIB
            stage = max(min(eff_vram, default_stage), min(eff_layer, eff_vram // 4))
            if eff_vram >= eff_layer:
                stage = min(stage, max(1, eff_vram // 2))
            else:
                stage = min(stage, eff_vram)
            staging_bytes = stage
            vram_avail = max(0, eff_vram - staging_bytes)
            vram_layers = min(num_layers, vram_avail // eff_layer)
        rem_layers = num_layers - vram_layers
        ram_usable = (eff_ram // 5) * 4 + ((eff_ram % 5) * 4) // 5
        ram_layers = min(rem_layers, ram_usable // eff_layer)
        disk_layers = rem_layers - ram_layers
        rem_bytes = rem_layers * eff_layer
        use_disk_kv = bool(disk_layers > 0 or (eff_ram > 0 and rem_bytes > ram_usable))

    return {
        "vram_layers": int(vram_layers),
        "ram_layers": int(ram_layers),
        "disk_layers": int(disk_layers),
        "staging_bytes": int(staging_bytes),
        "use_disk_kv": use_disk_kv,
        "ok": True,
    }


def _recommend_head_tile_rows(manifest: ModelManifest, ram_usable_bytes: int) -> int:
    vocab = max(0, int(manifest.vocab_size))
    hidden = max(0, int(manifest.hidden_dim))
    if vocab <= 0 or hidden <= 0:
        return 0
    head_f32_bytes = vocab * hidden * 4
    if ram_usable_bytes <= 0 or head_f32_bytes <= (ram_usable_bytes // 4):
        return 0
    row_bytes = max(4, hidden * 4)
    target_tile_bytes = max(_MIB, min(32 * _MIB, ram_usable_bytes // 8))
    raw_rows = max(64, target_tile_bytes // row_bytes)
    # Snap down to a clean multiple of 64 (or power-of-two cap at vocab)
    tile = max(64, (raw_rows // 64) * 64)
    return min(vocab, int(tile))


class UniversalHardwareAutoTuner:
    """Computes bounded-RAM / VRAM execution plans across all supported model formats."""

    @classmethod
    def plan(
        cls,
        model_path_or_manifest: str | os.PathLike[str] | ModelManifest,
        budget: Optional[HardwareBudget] = None,
        *,
        cloud_handle: Any = None,
        max_seq_len: int = 4096,
    ) -> GiantModelTierPlan:
        del max_seq_len  # reserved for future KV footprint weighting
        if isinstance(model_path_or_manifest, ModelManifest):
            manifest = model_path_or_manifest
        else:
            manifest = inspect_model_any_format(model_path_or_manifest)

        hw = budget if budget is not None else HardwareBudget.detect()
        ram_bytes = max(0, int(hw.ram_mb * _MIB))
        vram_bytes = max(0, int(hw.vram_mb * _MIB))
        ram_usable = (ram_bytes * 4) // 5
        eff_layers = max(1, int(manifest.num_layers))
        layer_bytes = _estimate_layer_bytes(manifest, eff_layers)

        raw_plan = _ffi.cloud_gpu_compute_tier_plan(
            manifest.total_bytes,
            eff_layers,
            handle=cloud_handle,
            layer_bytes=layer_bytes,
            ram_budget_bytes=ram_bytes,
            vram_budget_bytes=vram_bytes,
        )
        if not raw_plan.get("ok"):
            raw_plan = _python_tier_plan(
                manifest.total_bytes,
                layer_bytes,
                eff_layers,
                ram_bytes,
                vram_bytes,
            )

        vram_layers = int(raw_plan["vram_layers"])
        ram_layers = int(raw_plan["ram_layers"])
        disk_layers = int(raw_plan["disk_layers"])
        staging_bytes = int(raw_plan["staging_bytes"])
        use_disk_kv = bool(raw_plan["use_disk_kv"])

        use_streaming = bool(
            disk_layers > 0
            or (vram_layers < eff_layers and manifest.total_bytes > max(1, ram_usable))
        )

        is_moe = int(manifest.num_experts) > 0
        moe_demand_paged = bool(
            is_moe and (use_streaming or disk_layers > 0 or manifest.total_bytes > ram_usable)
        )
        if moe_demand_paged:
            # Allocate ~30% of usable RAM (clamped cleanly) to hot expert cache.
            moe_cache_bytes = min(max(16 * _MIB, int(ram_usable * 0.30)), max(16 * _MIB, ram_usable // 2))
            if ram_usable > 0:
                moe_cache_bytes = min(moe_cache_bytes, ram_usable)
            moe_expert_cache_mb = round(float(moe_cache_bytes) / float(_MIB), 2)
        else:
            moe_expert_cache_mb = 0.0

        if not use_streaming:
            ring_slots = 2
        elif layer_bytes > 0 and ram_usable >= layer_bytes * 6:
            ring_slots = 4
        elif layer_bytes > 0 and ram_usable >= layer_bytes * 4:
            ring_slots = 3
        else:
            ring_slots = 2

        head_tile_rows = _recommend_head_tile_rows(manifest, ram_usable) if use_streaming else 0

        if use_disk_kv:
            kv_mode = "disk_paged"
        elif use_streaming or (ram_bytes > 0 and manifest.total_bytes > ram_bytes // 2):
            kv_mode = "nxq4_parseval"
        else:
            kv_mode = "fp32_exact"

        est_ram_bytes = ram_layers * layer_bytes
        if use_streaming:
            est_ram_bytes += min(ram_usable, ring_slots * max(layer_bytes, 1))
            if moe_demand_paged:
                est_ram_bytes = max(est_ram_bytes, int(moe_expert_cache_mb * _MIB))
            est_ram_bytes = min(est_ram_bytes, ram_bytes) if ram_bytes > 0 else est_ram_bytes
        else:
            est_ram_bytes = min(
                max(0, manifest.total_bytes - vram_layers * layer_bytes),
                ram_bytes if ram_bytes > 0 else manifest.total_bytes,
            )

        est_vram_bytes = min(
            vram_bytes,
            vram_layers * layer_bytes + staging_bytes,
        ) if vram_bytes > 0 else 0

        mode_tag = (
            "gpu_resident"
            if vram_layers == eff_layers
            else (
                "moe_disk_paged"
                if moe_demand_paged
                else ("streaming_hybrid" if use_streaming else "ram_resident")
            )
        )
        summary = (
            f"{manifest.format} ({manifest.total_bytes / float(_MIB):.1f} MB, {eff_layers}L) "
            f"-> {mode_tag}: vram={vram_layers}L ram={ram_layers}L disk={disk_layers}L "
            f"kv={kv_mode} ring={ring_slots} head_tile={head_tile_rows}"
        )

        return GiantModelTierPlan(
            format=manifest.format,
            total_model_bytes=int(manifest.total_bytes),
            num_layers=int(manifest.num_layers),
            vram_layers=vram_layers,
            ram_layers=ram_layers,
            disk_layers=disk_layers,
            staging_bytes=staging_bytes,
            use_disk_kv=use_disk_kv,
            kv_mode=kv_mode,
            use_streaming=use_streaming,
            moe_demand_paged=moe_demand_paged,
            moe_expert_cache_mb=moe_expert_cache_mb,
            recommended_ring_slots=ring_slots,
            recommended_head_tile_rows=head_tile_rows,
            estimated_peak_ram_mb=round(float(est_ram_bytes) / float(_MIB), 2),
            estimated_peak_vram_mb=round(float(est_vram_bytes) / float(_MIB), 2),
            strategy_summary=summary,
        )


__all__ = [
    "GiantModelTierPlan",
    "HardwareBudget",
    "UniversalHardwareAutoTuner",
]
