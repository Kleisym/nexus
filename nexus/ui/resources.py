"""Resilient bridge to `scripts/resource_limiter.py` with wheel-safe fallback.

Loads `scripts/resource_limiter.py` dynamically via `importlib.util` without
modifying it, and falls back to an equivalent pure-stdlib implementation when
running from an installed wheel where `scripts/` is absent.

Defaults `apply_os_limits=False` so switching presets from the Studio UI or
tests never permanently throttles the running process or masks GPUs.
"""
from __future__ import annotations

import importlib.util
import math
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

VALID_PRIORITIES: tuple[str, ...] = ("low", "below_normal", "normal", "above_normal", "high")
VALID_GPU_MODES: tuple[str, ...] = ("auto", "gpu", "cpu", "split")
VALID_CORE_POLICIES: tuple[str, ...] = ("auto", "big_only", "all")

FALLBACK_PRESETS: dict[str, str] = {
    "ultra_low": "Minimal footprint: 25% CPU (hard cap, low priority), CPU-only, RAM<=2 GiB, zero-RAM disk KV.",
    "background": "Quiet background work: 35% CPU (hard cap, below_normal), split 30% GPU / 2 GiB VRAM, zero-RAM KV.",
    "gaming_safe": "Smooth gaming/desktop: 40% CPU cores (45% hard cap, below_normal), split 40% GPU / 3 GiB VRAM, zero-RAM KV.",
    "balanced": "Everyday balanced mode: 70% CPU (normal), auto split, 70% VRAM budget, RAM<=50% host.",
    "max": "Unrestricted peak performance: 100% CPU, auto GPU/CPU split, full host RAM/VRAM.",
}

_MOD_CACHE: dict[str, Any] = {"loaded": False, "mod": None}


def _load_script_module() -> Any | None:
    """Attempt to load `<repo>/scripts/resource_limiter.py` once via importlib.util."""
    if _MOD_CACHE["loaded"]:
        return _MOD_CACHE["mod"]
    _MOD_CACHE["loaded"] = True
    candidate = Path(__file__).resolve().parent.parent.parent / "scripts" / "resource_limiter.py"
    if not candidate.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_nexus_scripts_resource_limiter", str(candidate))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        for attr in ("PRESETS", "ResourceBudget", "detect_host_resources", "preset_budget", "resolve_budget", "build_env"):
            if not hasattr(mod, attr):
                return None
        _MOD_CACHE["mod"] = mod
        return mod
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Wheel-safe fallback mirroring all 5 presets and validation rules
# ---------------------------------------------------------------------------
@dataclass
class _FallbackBudget:
    cpu_pct: float | None = None
    cpu_threads: int | None = None
    cpu_cores: list[int] | None = None
    cpu_rate_pct: float | None = None
    pin_cores: bool = False
    priority: str = "normal"
    core_policy: str = "auto"
    ram_mb: int | None = None
    hard_ram_cap: bool = False
    gpu_mode: str = "auto"
    gpu_device: int = 0
    vram_mb: int | None = None
    vram_pct: float | None = None
    gpu_split: str | None = None
    zero_ram_kv: bool = False
    kv_ram_pages: int | None = None
    notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if self.cpu_pct is not None and not (1.0 <= float(self.cpu_pct) <= 100.0):
            raise ValueError(f"cpu_pct must be in [1, 100], got {self.cpu_pct}")
        if self.cpu_threads is not None and int(self.cpu_threads) < 1:
            raise ValueError(f"cpu_threads must be >= 1, got {self.cpu_threads}")
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {self.priority!r}")
        if str(self.core_policy).strip().lower() not in VALID_CORE_POLICIES:
            raise ValueError(f"core_policy must be one of {VALID_CORE_POLICIES}, got {self.core_policy!r}")
        if self.ram_mb is not None and int(self.ram_mb) < 64:
            raise ValueError(f"ram_mb must be >= 64, got {self.ram_mb}")
        if self.gpu_mode not in VALID_GPU_MODES:
            raise ValueError(f"gpu_mode must be one of {VALID_GPU_MODES}, got {self.gpu_mode!r}")
        if self.vram_mb is not None and int(self.vram_mb) < 16:
            raise ValueError(f"vram_mb must be >= 16, got {self.vram_mb}")
        if self.gpu_split is not None:
            sp = str(self.gpu_split).strip().lower()
            if sp != "auto":
                sp_val = int(sp)
                if not (10 <= sp_val <= 100):
                    raise ValueError(f"gpu_split must be 'auto' or in [10, 100], got {self.gpu_split!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fallback_detect_host() -> dict[str, Any]:
    mach = platform.machine().strip().lower()
    isa = "neon" if mach in ("arm64", "aarch64", "armv8l", "armv7l", "arm") else ("avx2" if mach in ("x86_64", "amd64", "x64") else "auto")
    cpus = max(1, int(os.cpu_count() or 1))
    ram_total_mb = 16384
    ram_avail_mb = 8192
    if Path("/proc/meminfo").is_file():
        try:
            tk = ak = 0
            for ln in Path("/proc/meminfo").read_text(encoding="ascii", errors="ignore").splitlines():
                if ln.startswith("MemTotal:"):
                    tk = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    ak = int(ln.split()[1])
            if tk > 0:
                ram_total_mb = max(64, tk // 1024)
                ram_avail_mb = max(64, (ak or tk // 2) // 1024)
        except Exception:
            pass
    free_disk = 0
    try:
        free_disk = int(shutil.disk_usage(Path.cwd()).free)
    except OSError:
        pass
    return {
        "platform": sys.platform,
        "is_android": False,
        "isa": isa,
        "cpu_count": cpus,
        "ram_total_mb": ram_total_mb,
        "ram_avail_mb": ram_avail_mb,
        "free_disk_bytes": free_disk,
        "nexus": {"installed": True},
    }


def _fallback_preset_budget(name: str, host: Mapping[str, Any]) -> _FallbackBudget:
    key = name.strip().lower()
    if key not in FALLBACK_PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(FALLBACK_PRESETS)}")
    host_ram = int(host.get("ram_total_mb", 16384))
    if key == "ultra_low":
        return _FallbackBudget(
            cpu_pct=25.0, cpu_rate_pct=25.0, pin_cores=True, priority="low",
            ram_mb=max(512, min(2048, host_ram // 4)), gpu_mode="cpu", zero_ram_kv=True, kv_ram_pages=0,
        )
    if key == "background":
        return _FallbackBudget(
            cpu_pct=35.0, cpu_rate_pct=35.0, pin_cores=True, priority="below_normal",
            ram_mb=max(1024, min(4096, host_ram // 3)), gpu_mode="split", vram_mb=2048,
            gpu_split="30", zero_ram_kv=True, kv_ram_pages=0,
        )
    if key == "gaming_safe":
        return _FallbackBudget(
            cpu_pct=40.0, cpu_rate_pct=45.0, pin_cores=True, priority="below_normal",
            ram_mb=max(1024, min(6144, host_ram // 2)), gpu_mode="split", vram_mb=3072,
            gpu_split="40", zero_ram_kv=True, kv_ram_pages=0,
        )
    if key == "balanced":
        return _FallbackBudget(
            cpu_pct=70.0, priority="normal", ram_mb=max(2048, host_ram // 2),
            gpu_mode="split", vram_pct=70.0, gpu_split="auto", zero_ram_kv=False,
        )
    return _FallbackBudget(cpu_pct=100.0, priority="normal", gpu_mode="auto", gpu_split="auto", zero_ram_kv=False)


def _fallback_resolve(b: _FallbackBudget, host: Mapping[str, Any]) -> dict[str, Any]:
    b.validate()
    host_cpus = max(1, int(host.get("cpu_count", 1)))
    host_ram = max(64, int(host.get("ram_total_mb", 16384)))
    host_avail = max(64, int(host.get("ram_avail_mb", host_ram // 2)))
    if b.cpu_threads is not None:
        threads = max(1, min(int(b.cpu_threads), host_cpus))
        cpu_pct = round(100.0 * threads / host_cpus, 2)
    else:
        pct = float(b.cpu_pct) if b.cpu_pct is not None else 100.0
        threads = max(1, min(host_cpus, int(math.floor(host_cpus * pct / 100.0 + 0.5))))
        cpu_pct = round(pct, 2)
    ram_mb = min(int(b.ram_mb), host_ram) if b.ram_mb is not None else None
    isa = str(host.get("isa") or "auto")
    cpu_ep = f"cpu://{isa}:{threads}" + (f"?ram_mb={ram_mb}" if ram_mb else "")
    if b.gpu_mode == "cpu":
        eps = cpu_ep
        vram_mb = None
        gpu_split = None
    elif b.gpu_mode == "gpu":
        vram_mb = int(b.vram_mb) if b.vram_mb is not None else None
        gpu_split = None
        eps = f"gpu://opencl:{b.gpu_device}" + (f"?vram_mb={vram_mb}" if vram_mb else "")
    else:
        vram_mb = int(b.vram_mb) if b.vram_mb is not None else None
        gpu_split = str(b.gpu_split or "auto").strip().lower()
        qp = [f"split={gpu_split}"] + ([f"vram_mb={vram_mb}"] if vram_mb else [])
        eps = f"gpu://opencl:{b.gpu_device}?" + "&".join(qp) + f",{cpu_ep}"
    return {
        "host_cpus": host_cpus,
        "host_ram_mb": host_ram,
        "host_avail_ram_mb": host_avail,
        "cpu_threads": threads,
        "cpu_pct": cpu_pct,
        "cpu_cores": list(range(threads)) if (b.pin_cores and threads < host_cpus) else None,
        "cpu_rate_pct": b.cpu_rate_pct,
        "priority": b.priority,
        "core_policy": str(b.core_policy).strip().lower(),
        "ram_mb": ram_mb,
        "gpu_mode": b.gpu_mode,
        "vram_mb": vram_mb,
        "vram_pct": b.vram_pct if b.gpu_mode != "cpu" else None,
        "gpu_split": gpu_split,
        "zero_ram_kv": bool(b.zero_ram_kv),
        "kv_ram_pages": 0 if (b.zero_ram_kv and b.kv_ram_pages is None) else b.kv_ram_pages,
        "cloud_endpoints": eps,
        "notes": [],
    }


def _fallback_env(res: Mapping[str, Any]) -> dict[str, str]:
    t = str(res["cpu_threads"])
    env = {
        "OMP_NUM_THREADS": t,
        "OPENBLAS_NUM_THREADS": t,
        "MKL_NUM_THREADS": t,
        "NEXUS_CPU_THREADS": t,
        "NEXUS_CPU_PCT": f"{res['cpu_pct']:g}",
        "NEXUS_CORE_POLICY": str(res["core_policy"]),
        "NEXUS_CLOUD_ENDPOINTS": str(res["cloud_endpoints"]),
        "NEXUS_GPU_MODE": str(res["gpu_mode"]),
    }
    if res.get("ram_mb") is not None:
        env["NEXUS_RAM_MB"] = str(res["ram_mb"])
    if res.get("vram_mb") is not None:
        env["NEXUS_VRAM_MB"] = str(res["vram_mb"])
    if res.get("gpu_split") is not None:
        env["NEXUS_GPU_SPLIT"] = str(res["gpu_split"])
    if res.get("zero_ram_kv"):
        env["NEXUS_DISK_CONTEXT"] = "1"
    if res.get("kv_ram_pages") is not None:
        env["NEXUS_DISK_CONTEXT_RAM_PAGES"] = str(res["kv_ram_pages"])
    if res.get("gpu_mode") == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def list_presets() -> dict[str, str]:
    mod = _load_script_module()
    if mod is not None:
        return dict(mod.PRESETS)
    return dict(FALLBACK_PRESETS)


def detect_host() -> dict[str, Any]:
    mod = _load_script_module()
    if mod is not None:
        return dict(mod.detect_host_resources())
    return _fallback_detect_host()


def get_resource_status(app_state: Any = None) -> dict[str, Any]:
    mod = _load_script_module()
    host = detect_host()
    presets_raw = list_presets()
    presets_out: dict[str, dict[str, Any]] = {}
    for name, desc in presets_raw.items():
        if mod is not None:
            rb = mod.resolve_budget(mod.preset_budget(name, host=host), host=host)
            resolved = rb.to_dict()
        else:
            resolved = _fallback_resolve(_fallback_preset_budget(name, host), host)
        presets_out[name] = {"description": desc, "resolved": resolved}
    active_preset = getattr(app_state, "active_resource_preset", None) if app_state is not None else None
    active_budget = getattr(app_state, "active_resource_budget", None) if app_state is not None else None
    active_report = getattr(app_state, "active_resource_report", None) if app_state is not None else None
    return {
        "using_script_loader": mod is not None,
        "host": host,
        "presets": presets_out,
        "active_preset": active_preset,
        "active_budget": active_budget,
        "active_report": active_report,
    }


def apply_resource_preset(
    *,
    preset: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    apply_os_limits: bool = False,
    app_state: Any = None,
) -> dict[str, Any]:
    """Validate, resolve, and optionally apply a preset or custom budget.

    Raises `ValueError` for unknown preset names or out-of-range overrides.
    """
    mod = _load_script_module()
    host = detect_host()
    ov = {k: v for k, v in dict(overrides or {}).items() if v is not None}

    if preset is not None:
        key = str(preset).strip().lower()
        if key not in (mod.PRESETS if mod is not None else FALLBACK_PRESETS):
            valid = list((mod.PRESETS if mod is not None else FALLBACK_PRESETS).keys())
            raise ValueError(f"Unknown preset {preset!r}; expected one of {valid}")
        budget = mod.preset_budget(key, host=host) if mod is not None else _fallback_preset_budget(key, host)
        chosen_preset: str | None = key
    else:
        budget = mod.ResourceBudget() if mod is not None else _FallbackBudget()
        chosen_preset = "custom"

    allowed_fields = (
        "cpu_pct",
        "cpu_threads",
        "ram_mb",
        "vram_mb",
        "gpu_mode",
        "gpu_split",
        "priority",
        "core_policy",
        "zero_ram_kv",
    )
    for k, v in ov.items():
        if k not in allowed_fields:
            raise ValueError(f"Unsupported budget field {k!r}")
        setattr(budget, k, v)
    budget.validate()

    if mod is not None:
        rb = mod.resolve_budget(budget, host=host)
        resolved = rb.to_dict()
        env_delta = dict(mod.build_env(rb))
        dc_kwargs = dict(mod.disk_context_kwargs(rb))
        warnings = list(rb.notes)
    else:
        resolved = _fallback_resolve(budget, host)
        env_delta = _fallback_env(resolved)
        dc_kwargs = {"ram_pages": int(resolved["kv_ram_pages"])} if resolved.get("kv_ram_pages") is not None else {}
        warnings = []

    report: dict[str, Any] = {
        "preset": chosen_preset,
        "dry_run": bool(dry_run),
        "apply_os_limits": bool(apply_os_limits),
        "using_script_loader": mod is not None,
        "resolved": resolved,
        "env": env_delta,
        "cloud_endpoints": resolved["cloud_endpoints"],
        "disk_context_kwargs": dc_kwargs,
        "os_applied": False,
        "nexus_applied": False,
        "torch_applied": False,
        "warnings": warnings,
    }

    if not dry_run:
        if apply_os_limits and mod is not None:
            applied = mod.apply_budget(
                budget,
                apply_os_limits=True,
                apply_torch=True,
                apply_nexus=True,
            )
            report["os_applied"] = True
            report["nexus_applied"] = bool(applied.get("nexus_applied", False))
            report["torch_applied"] = bool(applied.get("torch_applied", False))
            report["warnings"] = list(applied.get("warnings", warnings))
        elif apply_os_limits and mod is None:
            report["warnings"] = list(warnings) + ["scripts/resource_limiter.py unavailable; OS limits skipped."]
        if app_state is not None:
            app_state.active_resource_preset = chosen_preset
            app_state.active_resource_budget = budget.to_dict()
            app_state.active_resource_report = report

    return report


__all__ = [
    "FALLBACK_PRESETS",
    "apply_resource_preset",
    "detect_host",
    "get_resource_status",
    "list_presets",
]
