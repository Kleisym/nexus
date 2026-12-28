#!/usr/bin/env python3
"""Optional OS & Runtime Resource Limiter for NEXUS (and any model process).

Standalone, stdlib-only governor that lets users cap how much CPU, RAM, GPU/VRAM,
and disk/KV cache a model run may consume — useful for keeping games, editors, or
background services smooth alongside local AI inference.

Works on Windows (Job Object CPU hard rate cap, affinity, priority, optional commit
limit), Linux (sched_setaffinity, nice, optional RLIMIT_AS), and macOS (nice,
optional RLIMIT_AS). Integrates cleanly with `nexus.native_ffi`, `disk_context`,
`nexus.core.planner.OmniPlanner`, and PyTorch when installed, without requiring them.

Examples:
    python scripts/resource_limiter.py inspect
    python scripts/resource_limiter.py presets
    python scripts/resource_limiter.py env --preset gaming_safe --shell powershell
    python scripts/resource_limiter.py run --preset gaming_safe -- python -m nexus serve --model ./m.gguf
    python scripts/resource_limiter.py self-test
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Priority & Constants
# ---------------------------------------------------------------------------
VALID_PRIORITIES: tuple[str, ...] = ("low", "below_normal", "normal", "above_normal", "high")
VALID_GPU_MODES: tuple[str, ...] = ("auto", "gpu", "cpu", "split")
VALID_CORE_POLICIES: tuple[str, ...] = ("auto", "big_only", "all")
_CORE_POLICY_IDS: dict[str, int] = {"auto": 0, "big_only": 1, "all": 2}

_WIN_PRIORITY_CLASS: dict[str, int] = {
    "low": 0x00000040,           # IDLE_PRIORITY_CLASS
    "below_normal": 0x00004000,  # BELOW_NORMAL_PRIORITY_CLASS
    "normal": 0x00000020,        # NORMAL_PRIORITY_CLASS
    "above_normal": 0x00008000,  # ABOVE_NORMAL_PRIORITY_CLASS
    "high": 0x00000080,          # HIGH_PRIORITY_CLASS
}

_POSIX_NICE: dict[str, int] = {
    "low": 19,
    "below_normal": 10,
    "normal": 0,
    "above_normal": -5,
    "high": -10,
}

# Win32 Job Object constants
_JOB_OBJECT_LIMIT_WORKINGSET = 0x00000001
_JOB_OBJECT_LIMIT_AFFINITY = 0x00000010
_JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

_JOB_INFO_EXTENDED_LIMIT = 9
_JOB_INFO_CPU_RATE_CONTROL = 15
_JOB_CPU_RATE_ENABLE = 0x00000001
_JOB_CPU_RATE_HARD_CAP = 0x00000004


# ---------------------------------------------------------------------------
# Win32 Structs (exact x64/x86 layouts)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    from ctypes import wintypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("ControlFlags", wintypes.DWORD),
            ("CpuRate", wintypes.DWORD),
        ]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class ResourceBudget:
    """User-configurable hardware budget for a single model process."""

    cpu_pct: Optional[float] = None
    cpu_threads: Optional[int] = None
    cpu_cores: Optional[list[int]] = None
    cpu_rate_pct: Optional[float] = None
    pin_cores: bool = False
    priority: str = "normal"
    core_policy: str = "auto"

    ram_mb: Optional[int] = None
    hard_ram_cap: bool = False

    gpu_mode: str = "auto"
    gpu_device: int = 0
    vram_mb: Optional[int] = None
    vram_pct: Optional[float] = None
    gpu_split: Optional[str] = None

    zero_ram_kv: bool = False
    kv_ram_pages: Optional[int] = None
    kv_vault_dir: Optional[str] = None
    disk_tier_dir: Optional[str] = None

    def validate(self) -> None:
        if self.cpu_pct is not None and not (1.0 <= float(self.cpu_pct) <= 100.0):
            raise ValueError(f"cpu_pct must be in [1, 100], got {self.cpu_pct}")
        if self.cpu_threads is not None and int(self.cpu_threads) < 1:
            raise ValueError(f"cpu_threads must be >= 1, got {self.cpu_threads}")
        if self.cpu_cores is not None:
            if not self.cpu_cores:
                raise ValueError("cpu_cores must not be empty")
            if any(int(c) < 0 for c in self.cpu_cores):
                raise ValueError(f"cpu_cores indices must be >= 0, got {self.cpu_cores}")
        if self.cpu_rate_pct is not None and not (1.0 <= float(self.cpu_rate_pct) <= 100.0):
            raise ValueError(f"cpu_rate_pct must be in [1, 100], got {self.cpu_rate_pct}")
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {self.priority!r}")
        if str(self.core_policy).strip().lower() not in VALID_CORE_POLICIES:
            raise ValueError(f"core_policy must be one of {VALID_CORE_POLICIES}, got {self.core_policy!r}")
        if self.ram_mb is not None and int(self.ram_mb) < 64:
            raise ValueError(f"ram_mb must be >= 64, got {self.ram_mb}")
        if self.gpu_mode not in VALID_GPU_MODES:
            raise ValueError(f"gpu_mode must be one of {VALID_GPU_MODES}, got {self.gpu_mode!r}")
        if int(self.gpu_device) < 0:
            raise ValueError(f"gpu_device must be >= 0, got {self.gpu_device}")
        if self.vram_mb is not None and int(self.vram_mb) < 16:
            raise ValueError(f"vram_mb must be >= 16, got {self.vram_mb}")
        if self.vram_pct is not None and not (1.0 <= float(self.vram_pct) <= 100.0):
            raise ValueError(f"vram_pct must be in [1, 100], got {self.vram_pct}")
        if self.gpu_split is not None:
            sp = str(self.gpu_split).strip().lower()
            if sp != "auto":
                sp_val = int(sp)
                if not (10 <= sp_val <= 100):
                    raise ValueError(f"gpu_split must be 'auto' or in [10, 100], got {self.gpu_split!r}")
        if self.kv_ram_pages is not None and int(self.kv_ram_pages) < 0:
            raise ValueError(f"kv_ram_pages must be >= 0, got {self.kv_ram_pages}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResolvedBudget:
    """Concrete hardware allocations derived from a ResourceBudget + host probe."""

    host_cpus: int
    host_ram_mb: int
    host_avail_ram_mb: int
    cpu_threads: int
    cpu_pct: float
    cpu_cores: Optional[list[int]]
    cpu_rate_pct: Optional[float]
    priority: str
    core_policy: str
    ram_mb: Optional[int]
    hard_ram_cap: bool
    gpu_mode: str
    gpu_device: int
    vram_mb: Optional[int]
    vram_pct: Optional[float]
    gpu_split: Optional[str]
    zero_ram_kv: bool
    kv_ram_pages: Optional[int]
    kv_vault_dir: Optional[str]
    disk_tier_dir: Optional[str]
    cloud_endpoints: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, str] = {
    "ultra_low": "Minimal footprint: 25% CPU (hard cap, low priority), CPU-only, RAM<=2 GiB, zero-RAM disk KV.",
    "background": "Quiet background work: 35% CPU (hard cap, below_normal), split 30% GPU / 2 GiB VRAM, zero-RAM KV.",
    "gaming_safe": "Smooth gaming/desktop: 40% CPU cores (45% hard cap, below_normal), split 40% GPU / 3 GiB VRAM, zero-RAM KV.",
    "balanced": "Everyday balanced mode: 70% CPU (normal), auto split, 70% VRAM budget, RAM<=50% host.",
    "max": "Unrestricted peak performance: 100% CPU, auto GPU/CPU split, full host RAM/VRAM.",
}


# ---------------------------------------------------------------------------
# Host Detection & Optional NEXUS Integration
# ---------------------------------------------------------------------------
def _detect_ram_mb() -> tuple[int, int]:
    """Return (total_ram_mb, avail_ram_mb) using stdlib/OS APIs only."""
    if sys.platform == "win32":
        try:
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            k32 = ctypes.windll.kernel32
            k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
            k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return (
                    max(1, int(ms.ullTotalPhys // (1024 * 1024))),
                    max(1, int(ms.ullAvailPhys // (1024 * 1024))),
                )
        except Exception:
            pass
    elif Path("/proc/meminfo").is_file():
        try:
            total_kb = 0
            avail_kb = 0
            for line in Path("/proc/meminfo").read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            if total_kb > 0:
                return max(1, total_kb // 1024), max(1, (avail_kb or total_kb // 2) // 1024)
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            total_mb = max(1, int(out) // (1024 * 1024))
            return total_mb, total_mb // 2
        except Exception:
            pass
    return 16384, 8192


def _probe_nexus() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False}
    try:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from nexus import native_ffi as ffi  # type: ignore[import-not-found]

        info = {
            "installed": True,
            "native_available": bool(ffi.native_available),
            "cloud_available": bool(ffi.cloud_available),
            "isa": str(ffi.isa_name()),
            "threads": int(ffi.get_num_threads()),
        }
        if hasattr(ffi, "get_cpu_topology"):
            try:
                info["cpu_topology"] = ffi.get_cpu_topology()
            except Exception:
                pass
        if hasattr(ffi, "get_core_policy"):
            try:
                info["core_policy"] = int(ffi.get_core_policy())
            except Exception:
                pass
    except Exception:
        pass
    return info


def detect_host_resources() -> dict[str, Any]:
    total_mb, avail_mb = _detect_ram_mb()
    return {
        "platform": sys.platform,
        "cpu_count": max(1, int(os.cpu_count() or 1)),
        "ram_total_mb": total_mb,
        "ram_avail_mb": avail_mb,
        "nexus": _probe_nexus(),
    }


def _parse_cores(spec: str) -> list[int]:
    cores: list[int] = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid core range {tok!r}")
            cores.extend(range(lo, hi + 1))
        else:
            cores.append(int(tok))
    dedup = sorted(set(cores))
    if not dedup:
        raise ValueError(f"No valid CPU cores parsed from {spec!r}")
    return dedup


def preset_budget(name: str, host: Optional[Mapping[str, Any]] = None) -> ResourceBudget:
    key = name.strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    info = dict(host) if host is not None else detect_host_resources()
    host_ram = int(info.get("ram_total_mb", 16384))
    if key == "ultra_low":
        return ResourceBudget(
            cpu_pct=25.0,
            cpu_rate_pct=25.0,
            pin_cores=True,
            priority="low",
            ram_mb=max(512, min(2048, host_ram // 4)),
            gpu_mode="cpu",
            zero_ram_kv=True,
            kv_ram_pages=0,
        )
    if key == "background":
        return ResourceBudget(
            cpu_pct=35.0,
            cpu_rate_pct=35.0,
            pin_cores=True,
            priority="below_normal",
            ram_mb=max(1024, min(4096, host_ram // 3)),
            gpu_mode="split",
            vram_mb=2048,
            gpu_split="30",
            zero_ram_kv=True,
            kv_ram_pages=0,
        )
    if key == "gaming_safe":
        return ResourceBudget(
            cpu_pct=40.0,
            cpu_rate_pct=45.0,
            pin_cores=True,
            priority="below_normal",
            ram_mb=max(1024, min(6144, host_ram // 2)),
            gpu_mode="split",
            vram_mb=3072,
            gpu_split="40",
            zero_ram_kv=True,
            kv_ram_pages=0,
        )
    if key == "balanced":
        return ResourceBudget(
            cpu_pct=70.0,
            priority="normal",
            ram_mb=max(2048, host_ram // 2),
            gpu_mode="split",
            vram_pct=70.0,
            gpu_split="auto",
            zero_ram_kv=False,
        )
    return ResourceBudget(
        cpu_pct=100.0,
        priority="normal",
        gpu_mode="auto",
        gpu_split="auto",
        zero_ram_kv=False,
    )


def build_cloud_endpoints(
    *,
    gpu_mode: str,
    gpu_device: int,
    cpu_threads: int,
    ram_mb: Optional[int] = None,
    vram_mb: Optional[int] = None,
    gpu_split: Optional[str] = None,
    disk_tier_dir: Optional[str] = None,
) -> str:
    """Build exact `nexus_cloud_create(...)` endpoint CSV matching the C++ parser."""
    cpu_ep = f"cpu://avx2:{max(1, int(cpu_threads))}"
    if ram_mb is not None and int(ram_mb) >= 8:
        cpu_ep += f"?ram_mb={int(ram_mb)}"

    if gpu_mode == "cpu":
        eps = [cpu_ep]
    elif gpu_mode == "gpu":
        gpu_ep = f"gpu://opencl:{int(gpu_device)}"
        if vram_mb is not None and int(vram_mb) >= 16:
            gpu_ep += f"?vram_mb={int(vram_mb)}"
        eps = [gpu_ep]
    else:
        sp = str(gpu_split or "auto").strip().lower()
        params = [f"split={sp}"]
        if vram_mb is not None and int(vram_mb) >= 16:
            params.append(f"vram_mb={int(vram_mb)}")
        gpu_ep = f"gpu://opencl:{int(gpu_device)}?" + "&".join(params)
        eps = [gpu_ep, cpu_ep]

    if disk_tier_dir:
        eps.append(f"disk://{disk_tier_dir}")
    return ",".join(eps)


def resolve_budget(
    budget: ResourceBudget,
    host: Optional[Mapping[str, Any]] = None,
) -> ResolvedBudget:
    budget.validate()
    info = dict(host) if host is not None else detect_host_resources()
    host_cpus = max(1, int(info.get("cpu_count", 1)))
    host_ram_mb = max(64, int(info.get("ram_total_mb", 16384)))
    host_avail_ram_mb = max(64, int(info.get("ram_avail_mb", host_ram_mb // 2)))
    notes: list[str] = []

    if budget.cpu_cores is not None:
        valid_cores = [int(c) for c in budget.cpu_cores if 0 <= int(c) < host_cpus]
        if not valid_cores:
            raise ValueError(f"None of cpu_cores={budget.cpu_cores} fit host_cpus={host_cpus}")
        cpu_cores: Optional[list[int]] = sorted(set(valid_cores))
        if len(cpu_cores) != len(set(budget.cpu_cores)):
            notes.append(f"Clamped cpu_cores to host logical range [0, {host_cpus - 1}].")
        cpu_threads = int(budget.cpu_threads) if budget.cpu_threads is not None else len(cpu_cores)
        cpu_threads = max(1, min(cpu_threads, len(cpu_cores)))
        cpu_pct = round(100.0 * cpu_threads / host_cpus, 2)
    elif budget.cpu_threads is not None:
        cpu_threads = max(1, min(int(budget.cpu_threads), host_cpus))
        cpu_pct = round(100.0 * cpu_threads / host_cpus, 2)
        cpu_cores = list(range(cpu_threads)) if (budget.pin_cores and cpu_threads < host_cpus) else None
    else:
        pct = float(budget.cpu_pct) if budget.cpu_pct is not None else 100.0
        cpu_threads = max(1, min(host_cpus, int(math.floor(host_cpus * pct / 100.0 + 0.5))))
        cpu_pct = round(pct, 2)
        cpu_cores = list(range(cpu_threads)) if (budget.pin_cores and cpu_threads < host_cpus) else None

    ram_mb = min(int(budget.ram_mb), host_ram_mb) if budget.ram_mb is not None else None
    if budget.ram_mb is not None and int(budget.ram_mb) > host_ram_mb:
        notes.append(f"Clamped ram_mb from {budget.ram_mb} to host_ram_mb={host_ram_mb}.")

    vram_mb = int(budget.vram_mb) if budget.vram_mb is not None else None
    vram_pct = float(budget.vram_pct) if budget.vram_pct is not None else None
    if budget.gpu_mode == "cpu":
        vram_mb = None
        vram_pct = None
        gpu_split: Optional[str] = None
    elif budget.gpu_mode == "gpu":
        gpu_split = None
    else:
        gpu_split = str(budget.gpu_split or "auto").strip().lower()

    kv_ram_pages = 0 if (budget.zero_ram_kv and budget.kv_ram_pages is None) else budget.kv_ram_pages

    endpoints = build_cloud_endpoints(
        gpu_mode=budget.gpu_mode,
        gpu_device=int(budget.gpu_device),
        cpu_threads=cpu_threads,
        ram_mb=ram_mb,
        vram_mb=vram_mb,
        gpu_split=gpu_split,
        disk_tier_dir=budget.disk_tier_dir,
    )

    return ResolvedBudget(
        host_cpus=host_cpus,
        host_ram_mb=host_ram_mb,
        host_avail_ram_mb=host_avail_ram_mb,
        cpu_threads=cpu_threads,
        cpu_pct=cpu_pct,
        cpu_cores=cpu_cores,
        cpu_rate_pct=float(budget.cpu_rate_pct) if budget.cpu_rate_pct is not None else None,
        priority=budget.priority,
        core_policy=str(budget.core_policy).strip().lower(),
        ram_mb=ram_mb,
        hard_ram_cap=bool(budget.hard_ram_cap),
        gpu_mode=budget.gpu_mode,
        gpu_device=int(budget.gpu_device),
        vram_mb=vram_mb,
        vram_pct=vram_pct,
        gpu_split=gpu_split,
        zero_ram_kv=bool(budget.zero_ram_kv),
        kv_ram_pages=kv_ram_pages,
        kv_vault_dir=budget.kv_vault_dir,
        disk_tier_dir=budget.disk_tier_dir,
        cloud_endpoints=endpoints,
        notes=notes,
    )


def build_env(resolved: ResolvedBudget, base_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Generate environment variables controlling NEXUS, OpenMP, BLAS, PyTorch, and GPU visibility."""
    env: dict[str, str] = {}
    t_str = str(resolved.cpu_threads)
    env["OMP_NUM_THREADS"] = t_str
    env["OPENBLAS_NUM_THREADS"] = t_str
    env["MKL_NUM_THREADS"] = t_str
    env["VECLIB_MAXIMUM_THREADS"] = t_str
    env["NUMEXPR_NUM_THREADS"] = t_str
    env["TORCH_NUM_THREADS"] = t_str
    env["LLAMA_ARG_THREADS"] = t_str
    env["NEXUS_CPU_THREADS"] = t_str
    env["NEXUS_CPU_PCT"] = f"{resolved.cpu_pct:g}"
    env["NEXUS_CORE_POLICY"] = resolved.core_policy
    env["NEXUS_CLOUD_ENDPOINTS"] = resolved.cloud_endpoints
    env["NEXUS_GPU_MODE"] = resolved.gpu_mode
    env["NEXUS_GPU_DEVICE"] = str(resolved.gpu_device)

    if resolved.ram_mb is not None:
        env["NEXUS_RAM_MB"] = str(resolved.ram_mb)
    if resolved.vram_mb is not None:
        env["NEXUS_VRAM_MB"] = str(resolved.vram_mb)
    if resolved.vram_pct is not None:
        env["NEXUS_VRAM_PCT"] = f"{resolved.vram_pct:g}"
    if resolved.gpu_split is not None:
        env["NEXUS_GPU_SPLIT"] = resolved.gpu_split
    if resolved.zero_ram_kv:
        env["NEXUS_DISK_CONTEXT"] = "1"
    if resolved.kv_ram_pages is not None:
        env["NEXUS_DISK_CONTEXT_RAM_PAGES"] = str(resolved.kv_ram_pages)
    if resolved.kv_vault_dir:
        env["NEXUS_DISK_CONTEXT_DIR"] = resolved.kv_vault_dir
    if resolved.gpu_mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""

    if base_env is not None:
        merged = dict(base_env)
        merged.update(env)
        return merged
    return env


def disk_context_kwargs(resolved: ResolvedBudget) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if resolved.kv_ram_pages is not None:
        kwargs["ram_pages"] = int(resolved.kv_ram_pages)
    elif resolved.zero_ram_kv:
        kwargs["ram_pages"] = 0
    if resolved.kv_vault_dir:
        kwargs["vault_dir"] = resolved.kv_vault_dir
    return kwargs


# ---------------------------------------------------------------------------
# OS Enforcement (Windows Job Objects / POSIX affinity + nice + rlimit)
# ---------------------------------------------------------------------------
def _cores_to_mask(cores: Sequence[int]) -> int:
    mask = 0
    for c in cores:
        mask |= 1 << int(c)
    return mask


def _win32_setup_k32() -> Any:
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetLastError.argtypes = []
    k32.GetLastError.restype = wintypes.DWORD
    return k32


def _apply_windows_job_to_handle(proc_handle: int, resolved: ResolvedBudget) -> tuple[Optional[int], list[str]]:
    """Attach a Windows Job Object to an already-started process handle."""
    warnings: list[str] = []
    k32 = _win32_setup_k32()

    job = k32.CreateJobObjectW(None, None)
    if not job:
        warnings.append(f"CreateJobObjectW failed (winerr={k32.GetLastError()}); falling back to process attrs.")
        _apply_windows_proc_attrs(proc_handle, resolved, warnings)
        return None, warnings

    ext = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if resolved.priority in _WIN_PRIORITY_CLASS:
        flags |= _JOB_OBJECT_LIMIT_PRIORITY_CLASS
        ext.BasicLimitInformation.PriorityClass = _WIN_PRIORITY_CLASS[resolved.priority]
    if resolved.cpu_cores:
        flags |= _JOB_OBJECT_LIMIT_AFFINITY
        ext.BasicLimitInformation.Affinity = _cores_to_mask(resolved.cpu_cores)
    if resolved.hard_ram_cap and resolved.ram_mb is not None:
        mem_bytes = int(resolved.ram_mb) * 1024 * 1024
        flags |= _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_JOB_MEMORY
        ext.ProcessMemoryLimit = mem_bytes
        ext.JobMemoryLimit = mem_bytes
    ext.BasicLimitInformation.LimitFlags = flags

    if not k32.SetInformationJobObject(job, _JOB_INFO_EXTENDED_LIMIT, ctypes.byref(ext), ctypes.sizeof(ext)):
        warnings.append(f"SetInformationJobObject(ExtendedLimit) failed (winerr={k32.GetLastError()}).")

    if resolved.cpu_rate_pct is not None:
        rate = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
        rate.ControlFlags = _JOB_CPU_RATE_ENABLE | _JOB_CPU_RATE_HARD_CAP
        rate.CpuRate = max(100, min(10000, int(round(float(resolved.cpu_rate_pct) * 100.0))))
        if not k32.SetInformationJobObject(job, _JOB_INFO_CPU_RATE_CONTROL, ctypes.byref(rate), ctypes.sizeof(rate)):
            warnings.append(f"SetInformationJobObject(CpuRateControl) failed (winerr={k32.GetLastError()}).")

    if not k32.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc_handle))):
        err = k32.GetLastError()
        k32.CloseHandle(job)
        warnings.append(
            f"AssignProcessToJobObject denied/failed (winerr={err}); applying priority & affinity directly."
        )
        _apply_windows_proc_attrs(proc_handle, resolved, warnings)
        return None, warnings

    return int(job), warnings


def _apply_windows_proc_attrs(proc_handle: int, resolved: ResolvedBudget, warnings: list[str]) -> None:
    k32 = _win32_setup_k32()
    ph = ctypes.c_void_p(int(proc_handle))
    if not k32.SetPriorityClass(ph, _WIN_PRIORITY_CLASS[resolved.priority]):
        warnings.append(f"SetPriorityClass failed (winerr={k32.GetLastError()}).")
    if resolved.cpu_cores:
        if not k32.SetProcessAffinityMask(ph, _cores_to_mask(resolved.cpu_cores)):
            warnings.append(f"SetProcessAffinityMask failed (winerr={k32.GetLastError()}).")


def _apply_windows_job_to_pid(pid: int, resolved: ResolvedBudget) -> tuple[Optional[int], list[str]]:
    """Open process by PID and attach Windows Job Object limits."""
    k32 = _win32_setup_k32()
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = ctypes.c_void_p
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_SET_INFORMATION = 0x0200
    PROCESS_TERMINATE = 0x0001
    handle = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_SET_INFORMATION | PROCESS_TERMINATE, False, int(pid))
    if not handle:
        return None, [f"OpenProcess({pid}) failed (winerr={k32.GetLastError()})."]
    try:
        return _apply_windows_job_to_handle(int(handle), resolved)
    finally:
        k32.CloseHandle(handle)


def _apply_posix_to_current(resolved: ResolvedBudget, warnings: list[str]) -> None:
    if hasattr(os, "sched_setaffinity") and resolved.cpu_cores:
        try:
            os.sched_setaffinity(0, set(resolved.cpu_cores))
        except OSError as exc:
            warnings.append(f"sched_setaffinity failed: {exc}")
    nice_delta = _POSIX_NICE.get(resolved.priority, 0)
    if nice_delta != 0 and hasattr(os, "nice"):
        try:
            os.nice(nice_delta)
        except OSError as exc:
            warnings.append(f"os.nice({nice_delta}) failed: {exc}")
    if resolved.hard_ram_cap and resolved.ram_mb is not None:
        try:
            import resource

            limit = int(resolved.ram_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, OSError, ValueError) as exc:
            warnings.append(f"RLIMIT_AS failed: {exc}")


def _make_posix_preexec(resolved: ResolvedBudget) -> Callable[[], None]:
    def _preexec() -> None:
        _apply_posix_to_current(resolved, [])

    return _preexec


# ---------------------------------------------------------------------------
# Public Runtime & Subprocess API
# ---------------------------------------------------------------------------
def apply_budget(
    budget: ResourceBudget,
    *,
    apply_os_limits: bool = True,
    apply_torch: bool = True,
    apply_nexus: bool = True,
) -> dict[str, Any]:
    """Apply a ResourceBudget to the current Python process and return a report."""
    resolved = resolve_budget(budget)
    env_delta = build_env(resolved)
    os.environ.update(env_delta)
    warnings: list[str] = list(resolved.notes)

    if apply_os_limits:
        if sys.platform == "win32":
            k32 = _win32_setup_k32()
            _apply_windows_proc_attrs(int(k32.GetCurrentProcess()), resolved, warnings)
        else:
            _apply_posix_to_current(resolved, warnings)

    nexus_applied = False
    core_policy_applied = False
    if apply_nexus:
        try:
            repo_root = str(Path(__file__).resolve().parent.parent)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from nexus import native_ffi as ffi  # type: ignore[import-not-found]

            if ffi.native_available:
                if hasattr(ffi, "set_core_policy"):
                    cp_id = _CORE_POLICY_IDS.get(resolved.core_policy, 0)
                    core_policy_applied = bool(ffi.set_core_policy(cp_id) == 0)
                ffi.set_num_threads(resolved.cpu_threads)
                nexus_applied = True
        except Exception as exc:
            warnings.append(f"nexus thread/core-policy config skipped: {exc}")

    torch_applied = False
    if apply_torch:
        try:
            import torch  # type: ignore[import-not-found]

            torch.set_num_threads(resolved.cpu_threads)
            if resolved.gpu_mode != "cpu" and resolved.vram_pct is not None and torch.cuda.is_available():
                frac = max(0.05, min(0.99, float(resolved.vram_pct) / 100.0))
                torch.cuda.set_per_process_memory_fraction(frac, device=int(resolved.gpu_device))
            torch_applied = True
        except ImportError:
            pass
        except Exception as exc:
            warnings.append(f"torch limit config skipped: {exc}")

    return {
        "resolved": resolved.to_dict(),
        "env": env_delta,
        "cloud_endpoints": resolved.cloud_endpoints,
        "disk_context_kwargs": disk_context_kwargs(resolved),
        "nexus_applied": nexus_applied,
        "core_policy_applied": core_policy_applied,
        "torch_applied": torch_applied,
        "warnings": warnings,
    }


def run_limited(
    command: Sequence[str],
    budget: ResourceBudget,
    *,
    apply_os_cap: bool = True,
    capture_output: bool = False,
    text: bool = False,
    cwd: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    """Run a child command under the requested OS & env resource budget."""
    if not command:
        raise ValueError("command must not be empty")
    resolved = resolve_budget(budget)
    env = build_env(resolved, base_env=os.environ)
    warnings: list[str] = list(resolved.notes)
    job_handle: Optional[int] = None
    os_enforced = False

    popen_kwargs: dict[str, Any] = {"env": env, "cwd": cwd}
    if capture_output:
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
        popen_kwargs["text"] = text
    if sys.platform != "win32" and apply_os_cap:
        popen_kwargs["preexec_fn"] = _make_posix_preexec(resolved)
        os_enforced = True

    proc = subprocess.Popen(list(command), **popen_kwargs)
    stdout_data: Any = None
    stderr_data: Any = None
    try:
        if sys.platform == "win32" and apply_os_cap:
            job_handle, jwarn = _apply_windows_job_to_handle(int(proc._handle), resolved)
            warnings.extend(jwarn)
            os_enforced = job_handle is not None
        if capture_output:
            stdout_data, stderr_data = proc.communicate()
            rc = int(proc.returncode)
        else:
            rc = int(proc.wait())
    except KeyboardInterrupt:
        proc.terminate()
        rc = int(proc.wait(timeout=5))
    finally:
        if job_handle is not None and sys.platform == "win32":
            _win32_setup_k32().CloseHandle(ctypes.c_void_p(job_handle))

    report: dict[str, Any] = {
        "returncode": rc,
        "os_enforced": os_enforced,
        "resolved": resolved.to_dict(),
        "cloud_endpoints": resolved.cloud_endpoints,
        "warnings": warnings,
    }
    if capture_output:
        report["stdout"] = stdout_data
        report["stderr"] = stderr_data
    return rc, report


# ---------------------------------------------------------------------------
# Shell Formatters & Optional OmniPlanner Hint
# ---------------------------------------------------------------------------
def _format_env(env: Mapping[str, str], shell: str) -> str:
    sh = shell.lower()
    if sh == "json":
        return json.dumps(dict(env), indent=2)
    lines: list[str] = []
    for k, v in env.items():
        if sh == "powershell":
            esc = v.replace("'", "''")
            lines.append(f"$env:{k} = '{esc}'")
        elif sh == "cmd":
            lines.append(f'set "{k}={v}"')
        else:
            lines.append(f"export {k}={shlex.quote(v)}")
    return "\n".join(lines)


def _planner_hint(resolved: ResolvedBudget, params_b: float, bpw: float, is_moe: bool) -> Optional[dict[str, Any]]:
    try:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from nexus.core.planner import HardwareProfile, ModelProfile, OmniPlanner  # type: ignore[import-not-found]

        ram_gib = (resolved.ram_mb or resolved.host_ram_mb) / 1024.0
        vram_gib = 0.0 if resolved.gpu_mode == "cpu" else ((resolved.vram_mb or 4096) / 1024.0)
        hw = HardwareProfile(
            tier_id="user_budget",
            vram_gib=round(vram_gib, 3),
            ram_gib=round(ram_gib, 3),
        )
        model = ModelProfile(total_params_b=float(params_b), bpw=float(bpw), is_moe=bool(is_moe))
        return OmniPlanner(hardware=hw).plan(model, hardware=hw)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_budget_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None, help="Base preset profile")
    p.add_argument("--cpu-pct", type=float, default=None, help="Target fraction of logical CPU cores (1..100)")
    p.add_argument("--cpu-threads", type=int, default=None, help="Explicit CPU thread count (>=1)")
    p.add_argument("--cpu-cores", type=str, default=None, help="Explicit core list/ranges, e.g. '0-3' or '0,2,4'")
    p.add_argument("--cpu-rate-pct", type=float, default=None, help="Hard Windows Job Object CPU rate cap (1..100)")
    p.add_argument("--pin-cores", action="store_true", help="Pin process affinity to the selected core subset")
    p.add_argument("--priority", choices=VALID_PRIORITIES, default=None, help="OS process priority class")
    p.add_argument(
        "--core-policy",
        choices=VALID_CORE_POLICIES,
        default=None,
        help="Heterogeneous big.LITTLE core scheduling policy: auto|big_only|all (env: NEXUS_CORE_POLICY)",
    )
    p.add_argument("--ram-mb", type=int, default=None, help="RAM budget in MiB (>=64)")
    p.add_argument("--ram-gb", type=float, default=None, help="RAM budget in GiB (converted to MiB)")
    p.add_argument("--hard-ram-cap", action="store_true", help="Opt-in hard OS commit/virtual memory cap")
    p.add_argument("--gpu-mode", choices=VALID_GPU_MODES, default=None, help="Execution mode: auto|gpu|cpu|split")
    p.add_argument("--gpu-device", type=int, default=None, help="GPU device index (default: 0)")
    p.add_argument("--vram-mb", type=int, default=None, help="VRAM budget in MiB (>=16)")
    p.add_argument("--vram-pct", type=float, default=None, help="PyTorch CUDA memory fraction (1..100)")
    p.add_argument("--gpu-split", type=str, default=None, help="GPU split ratio: 'auto' or 10..100")
    p.add_argument("--zero-ram-kv", action="store_true", help="Force disk-backed zero-RAM KV context")
    p.add_argument("--kv-ram-pages", type=int, default=None, help="Max RAM-resident KV pages (0=zero-RAM)")
    p.add_argument("--kv-vault-dir", type=str, default=None, help="Directory for disk_context KV vault")
    p.add_argument("--disk-tier-dir", type=str, default=None, help="Directory for NEXUS disk:// weight tier")


def _budget_from_args(args: argparse.Namespace, host: Mapping[str, Any]) -> ResourceBudget:
    b = preset_budget(args.preset, host=host) if args.preset else ResourceBudget()
    if args.cpu_pct is not None:
        b.cpu_pct = float(args.cpu_pct)
    if args.cpu_threads is not None:
        b.cpu_threads = int(args.cpu_threads)
    if args.cpu_cores is not None:
        b.cpu_cores = _parse_cores(args.cpu_cores)
    if args.cpu_rate_pct is not None:
        b.cpu_rate_pct = float(args.cpu_rate_pct)
    if args.pin_cores:
        b.pin_cores = True
    if args.priority is not None:
        b.priority = str(args.priority)
    if args.core_policy is not None:
        b.core_policy = str(args.core_policy).strip().lower()
    else:
        env_cp = os.environ.get("NEXUS_CORE_POLICY", "").strip().lower()
        if env_cp in VALID_CORE_POLICIES:
            b.core_policy = env_cp
    if args.ram_mb is not None:
        b.ram_mb = int(args.ram_mb)
    elif args.ram_gb is not None:
        b.ram_mb = max(64, int(round(float(args.ram_gb) * 1024.0)))
    if args.hard_ram_cap:
        b.hard_ram_cap = True
    if args.gpu_mode is not None:
        b.gpu_mode = str(args.gpu_mode)
    if args.gpu_device is not None:
        b.gpu_device = int(args.gpu_device)
    if args.vram_mb is not None:
        b.vram_mb = int(args.vram_mb)
    if args.vram_pct is not None:
        b.vram_pct = float(args.vram_pct)
    if args.gpu_split is not None:
        b.gpu_split = str(args.gpu_split)
    if args.zero_ram_kv:
        b.zero_ram_kv = True
    if args.kv_ram_pages is not None:
        b.kv_ram_pages = int(args.kv_ram_pages)
    if args.kv_vault_dir is not None:
        b.kv_vault_dir = str(args.kv_vault_dir)
    if args.disk_tier_dir is not None:
        b.disk_tier_dir = str(args.disk_tier_dir)
    b.validate()
    return b


def _cmd_self_test() -> int:
    checks: list[dict[str, Any]] = []

    def _rec(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        ext_sz = ctypes.sizeof(_JOBOBJECT_EXTENDED_LIMIT_INFORMATION)
        rate_sz = ctypes.sizeof(_JOBOBJECT_CPU_RATE_CONTROL_INFORMATION)
        _rec("win32_job_struct_sizes", ext_sz == 144 and rate_sz == 8, {"ext": ext_sz, "rate": rate_sz})
    else:
        _rec("win32_job_struct_sizes", True, {"skipped_non_win64": sys.platform})

    host = detect_host_resources()
    preset_ok = True
    for name in PRESETS:
        rb = resolve_budget(preset_budget(name, host=host), host=host)
        if rb.cpu_threads < 1 or not rb.cloud_endpoints:
            preset_ok = False
    _rec("all_presets_resolve", preset_ok, {"presets": list(PRESETS.keys())})

    ep_cpu = build_cloud_endpoints(gpu_mode="cpu", gpu_device=0, cpu_threads=2, ram_mb=1024)
    ep_split = build_cloud_endpoints(
        gpu_mode="split", gpu_device=0, cpu_threads=3, ram_mb=2048, vram_mb=3072, gpu_split="40", disk_tier_dir="D:/kv"
    )
    _rec(
        "endpoint_uri_format",
        ep_cpu == "cpu://avx2:2?ram_mb=1024"
        and ep_split == "gpu://opencl:0?split=40&vram_mb=3072,cpu://avx2:3?ram_mb=2048,disk://D:/kv",
        {"cpu": ep_cpu, "split": ep_split},
    )

    orig_env = dict(os.environ)
    orig_threads = None
    orig_core_policy = None
    cpu_topology: Any = None
    try:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from nexus import native_ffi as ffi  # type: ignore[import-not-found]

        if ffi.native_available:
            orig_threads = int(ffi.get_num_threads())
            if hasattr(ffi, "get_core_policy"):
                orig_core_policy = int(ffi.get_core_policy())
            if hasattr(ffi, "get_cpu_topology"):
                cpu_topology = ffi.get_cpu_topology()
    except Exception:
        pass

    _rec(
        "cpu_topology",
        (cpu_topology is None) or (int(cpu_topology.get("total_cores", 0)) >= 1),
        cpu_topology if cpu_topology is not None else {"skipped": "native_ffi topology unavailable"},
    )

    try:
        rep = apply_budget(
            ResourceBudget(cpu_threads=1, gpu_mode="cpu", core_policy="big_only", zero_ram_kv=True),
            apply_os_limits=False,
            apply_torch=False,
            apply_nexus=True,
        )
        ok_apply = (
            rep["resolved"]["cpu_threads"] == 1
            and rep["resolved"]["core_policy"] == "big_only"
            and os.environ.get("NEXUS_DISK_CONTEXT") == "1"
            and os.environ.get("NEXUS_CORE_POLICY") == "big_only"
        )
        _rec(
            "in_process_apply_budget",
            ok_apply,
            {"nexus_applied": rep["nexus_applied"], "core_policy_applied": rep["core_policy_applied"]},
        )
    finally:
        os.environ.clear()
        os.environ.update(orig_env)
        if orig_threads is not None or orig_core_policy is not None:
            try:
                from nexus import native_ffi as ffi  # type: ignore[import-not-found]

                if ffi.native_available:
                    if orig_core_policy is not None and hasattr(ffi, "set_core_policy"):
                        ffi.set_core_policy(orig_core_policy)
                    if orig_threads is not None:
                        ffi.set_num_threads(orig_threads)
            except Exception:
                pass

    child_code = (
        "import json, os; "
        "print(json.dumps({k: os.environ.get(k) for k in "
        "('NEXUS_CPU_THREADS','NEXUS_CORE_POLICY','NEXUS_VRAM_MB','NEXUS_DISK_CONTEXT','NEXUS_DISK_CONTEXT_RAM_PAGES','NEXUS_CLOUD_ENDPOINTS')}))"
    )
    child_budget = ResourceBudget(
        cpu_pct=50.0,
        cpu_rate_pct=50.0,
        priority="below_normal",
        core_policy="auto",
        gpu_mode="split",
        vram_mb=2048,
        gpu_split="auto",
        zero_ram_kv=True,
    )
    rc, run_rep = run_limited(
        [sys.executable, "-c", child_code],
        child_budget,
        apply_os_cap=True,
        capture_output=True,
        text=True,
    )
    child_ok = False
    child_payload: Any = None
    if rc == 0 and run_rep.get("stdout"):
        child_payload = json.loads(run_rep["stdout"].strip())
        child_ok = (
            child_payload.get("NEXUS_VRAM_MB") == "2048"
            and child_payload.get("NEXUS_CORE_POLICY") == "auto"
            and child_payload.get("NEXUS_DISK_CONTEXT") == "1"
            and child_payload.get("NEXUS_DISK_CONTEXT_RAM_PAGES") == "0"
            and "vram_mb=2048" in str(child_payload.get("NEXUS_CLOUD_ENDPOINTS", ""))
        )
    _rec(
        "child_process_run_limited",
        child_ok,
        {
            "rc": rc,
            "os_enforced": run_rep.get("os_enforced"),
            "env": child_payload,
            "warnings": run_rep.get("warnings"),
        },
    )

    all_ok = all(c["ok"] for c in checks)
    print(json.dumps({"ok": all_ok, "passed": sum(1 for c in checks if c["ok"]), "checks": checks}, indent=2))
    return 0 if all_ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="resource_limiter",
        description="Optional OS & runtime resource limiter for NEXUS and arbitrary model processes.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect", help="Show host CPU/RAM/NEXUS info and resolved built-in presets")
    sub.add_parser("presets", help="List built-in resource presets")

    p_env = sub.add_parser("env", help="Print environment variables / endpoint CSV for a budget")
    _add_budget_args(p_env)
    p_env.add_argument("--shell", choices=("powershell", "bash", "cmd", "json"), default="powershell")
    p_env.add_argument("--params-b", type=float, default=None, help="Optional model size (B) for OmniPlanner hint")
    p_env.add_argument("--bpw", type=float, default=12.0, help="Model precision bits/weight for planner hint")
    p_env.add_argument("--moe", action="store_true", help="Mark model as MoE for planner hint")

    p_run = sub.add_parser("run", help="Launch a command under enforced OS + env resource limits")
    _add_budget_args(p_run)
    p_run.add_argument("--no-os-cap", action="store_true", help="Set env vars only; skip OS Job/affinity/nice caps")
    p_run.add_argument("--verbose", action="store_true", help="Print resolved budget & warnings to stderr")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute after '--'")

    sub.add_parser("self-test", help="Run built-in verification suite")

    args = parser.parse_args(argv)
    if args.cmd == "self-test":
        return _cmd_self_test()

    host = detect_host_resources()
    if args.cmd == "inspect":
        presets_resolved = {k: resolve_budget(preset_budget(k, host=host), host=host).to_dict() for k in PRESETS}
        print(json.dumps({"host": host, "presets": presets_resolved}, indent=2))
        return 0

    if args.cmd == "presets":
        for name, desc in PRESETS.items():
            rb = resolve_budget(preset_budget(name, host=host), host=host)
            print(
                f"{name:12s} | cpu={rb.cpu_threads}/{rb.host_cpus} ({rb.cpu_pct:g}%)"
                f"{f' cap={rb.cpu_rate_pct:g}%' if rb.cpu_rate_pct else ''}"
                f" | prio={rb.priority:12s} | ram={rb.ram_mb or 'unlimited'} MiB"
                f" | gpu={rb.gpu_mode}{f':{rb.gpu_split}' if rb.gpu_split else ''}"
                f"{f' vram={rb.vram_mb} MiB' if rb.vram_mb else ''}"
                f" | zero_ram_kv={int(rb.zero_ram_kv)}\n"
                f"               {desc}"
            )
        return 0

    if args.cmd == "env":
        rb = resolve_budget(_budget_from_args(args, host), host=host)
        env_map = build_env(rb)
        if args.shell == "json":
            payload: dict[str, Any] = {
                "resolved": rb.to_dict(),
                "env": env_map,
                "cloud_endpoints": rb.cloud_endpoints,
                "disk_context_kwargs": disk_context_kwargs(rb),
            }
            if args.params_b is not None:
                hint = _planner_hint(rb, args.params_b, args.bpw, args.moe)
                if hint is not None:
                    payload["planner_hint"] = hint
            print(json.dumps(payload, indent=2))
        else:
            print(_format_env(env_map, args.shell))
            if args.params_b is not None:
                hint = _planner_hint(rb, args.params_b, args.bpw, args.moe)
                if hint is not None:
                    print(f"# OmniPlanner hint: {json.dumps(hint)}", file=sys.stderr)
        return 0

    if args.cmd == "run":
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("Provide a command after '--', e.g.: run --preset gaming_safe -- python app.py")
        budget = _budget_from_args(args, host)
        rc, rep = run_limited(cmd, budget, apply_os_cap=not bool(args.no_os_cap))
        if args.verbose:
            print(json.dumps({k: v for k, v in rep.items() if k not in ("stdout", "stderr")}, indent=2), file=sys.stderr)
        elif rep["warnings"]:
            for w in rep["warnings"]:
                print(f"[resource_limiter] WARNING: {w}", file=sys.stderr)
        return rc

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
