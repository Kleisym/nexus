"""Activation-sparse Hot/Cold FFN engine & device hardware profiles.

Implements a hardware-aware neuron residency planner and execution engine:
  - Tracks online EMA neuron activation frequencies (`ema_activity[inter]`).
  - Partitions FFN neurons into a Hot Resident Cluster (RAM/L2) and a Cold
    Cluster (packed Q4_0 rows with optional flash directory & async prefetcher).
  - Dispatches FFN execution directly to native `nexus_sparse_ffn_q4_0` or
    `nexus_sparse_ffn_f32` when available (with fast NumPy sparse fallback).
"""
from __future__ import annotations

import ctypes
import os
import platform
import queue
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .native_ffi import (
    QuantMatrix,
    _dequant_q4_0_np,
    isa_name,
    native_available,
    sparse_ffn_f32_v2,
    sparse_ffn_q4_0_v2,
)


def _detect_system_ram_gb() -> float:
    """Best-effort OS RAM detection without invoking shell commands."""
    try:
        if os.name == "nt":
            class _MemStatus(ctypes.Structure):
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

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024.0 ** 3), 2)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            return round(float(pages * page_sz) / (1024.0 ** 3), 2)
    except Exception:
        pass
    return 16.0


def _env_int(name: str, *, allow_zero: bool = False) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    if allow_zero:
        return val if val >= 0 else None
    return val if val > 0 else None


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Hardware profile governing hot/cold neuron residency and prefetching."""

    name: str
    ram_gb: float
    vram_gb: float
    flash_bw_gbs: float
    ram_bw_gbs: float
    cpu_threads: int
    target_isa: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def presets(cls) -> dict[str, DeviceProfile]:
        return {
            "smartphone_6gb": cls(
                name="smartphone_6gb",
                ram_gb=6.0,
                vram_gb=0.0,
                flash_bw_gbs=3.0,
                ram_bw_gbs=34.0,
                cpu_threads=6,
                target_isa="ARM64-NEON+DotProd",
            ),
            "smartphone_12gb": cls(
                name="smartphone_12gb",
                ram_gb=12.0,
                vram_gb=0.0,
                flash_bw_gbs=4.2,
                ram_bw_gbs=51.0,
                cpu_threads=8,
                target_isa="ARM64-NEON+DotProd",
            ),
            "laptop_8gb": cls(
                name="laptop_8gb",
                ram_gb=8.0,
                vram_gb=0.0,
                flash_bw_gbs=3.5,
                ram_bw_gbs=40.0,
                cpu_threads=8,
                target_isa="x86_64-AVX2+FMA",
            ),
            "pc_16gb": cls(
                name="pc_16gb",
                ram_gb=16.0,
                vram_gb=8.0,
                flash_bw_gbs=6.0,
                ram_bw_gbs=55.0,
                cpu_threads=12,
                target_isa="x86_64-AVX2+FMA",
            ),
            "workstation_64gb": cls(
                name="workstation_64gb",
                ram_gb=64.0,
                vram_gb=24.0,
                flash_bw_gbs=7.0,
                ram_bw_gbs=120.0,
                cpu_threads=24,
                target_isa="x86_64-AVX512",
            ),
        }

    @classmethod
    def auto(cls) -> DeviceProfile:
        ram_gb = _detect_system_ram_gb()
        env_ram_mb = _env_int("NEXUS_RAM_MB")
        if env_ram_mb is not None:
            ram_gb = round(float(env_ram_mb) / 1024.0, 3)

        env_threads = _env_int("NEXUS_CPU_THREADS")
        threads = env_threads if env_threads is not None else max(1, os.cpu_count() or 4)

        mach = platform.machine().lower()
        target = isa_name() if native_available else ("ARM64-NEON" if "arm" in mach or "aarch64" in mach else "x86_64-AVX2+FMA")
        if ram_gb <= 7.0:
            base = cls.presets()["smartphone_6gb" if "arm" in mach or "aarch64" in mach else "laptop_8gb"]
        elif ram_gb <= 10.0:
            base = cls.presets()["laptop_8gb"]
        elif ram_gb <= 24.0:
            base = cls.presets()["pc_16gb"]
        else:
            base = cls.presets()["workstation_64gb"]

        vram_gb = base.vram_gb
        env_gpu_mode = os.environ.get("NEXUS_GPU_MODE", "").strip().lower()
        env_vram_mb = _env_int("NEXUS_VRAM_MB", allow_zero=True)
        if env_gpu_mode == "cpu":
            vram_gb = 0.0
        elif env_vram_mb is not None:
            vram_gb = round(float(env_vram_mb) / 1024.0, 3)

        return cls(
            name=f"auto ({base.name})",
            ram_gb=ram_gb,
            vram_gb=vram_gb,
            flash_bw_gbs=base.flash_bw_gbs,
            ram_bw_gbs=base.ram_bw_gbs,
            cpu_threads=threads,
            target_isa=target,
        )

    @classmethod
    def resolve(cls, profile: str | DeviceProfile | None) -> DeviceProfile:
        if isinstance(profile, DeviceProfile):
            return profile
        if profile is None or str(profile).strip().lower() in ("", "auto"):
            return cls.auto()
        key = str(profile).strip().lower()
        presets = cls.presets()
        if key not in presets:
            raise ValueError(f"Unknown device profile {profile!r}; choose from {sorted(presets)} or 'auto'")
        return presets[key]


class MobileSparseEngine:
    """Power-aware sparse FFN engine with EMA hot/cold neuron partitioning & async prefetcher."""

    def __init__(
        self,
        profile: str | DeviceProfile = "auto",
        *,
        ema_decay: float = 0.9,
        hot_fraction: float = 0.25,
        flash_dir: Optional[str | os.PathLike[str]] = None,
        enable_prefetcher: bool = True,
        migrator: Any = None,
    ) -> None:
        self.profile = DeviceProfile.resolve(profile)
        self.ema_decay = float(ema_decay)
        self.hot_fraction = float(np.clip(hot_fraction, 0.01, 1.0))
        self.flash_dir = Path(flash_dir) if flash_dir is not None else None
        self.migrator = migrator
        if self.flash_dir is not None:
            self.flash_dir.mkdir(parents=True, exist_ok=True)

        self.ema_activity: Optional[np.ndarray] = None
        self.hot_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.cold_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.steps_observed: int = 0
        self.total_active_neurons: int = 0
        self.total_neuron_evals: int = 0
        self.total_hot_hits: int = 0
        self.total_cold_misses: int = 0

        # Cold Q4_0 cache + async background prefetcher thread
        self._cold_cache: dict[int, bytes] = {}
        self._cold_lock = threading.Lock()
        self._pf_queue: queue.Queue[Optional[int]] = queue.Queue()
        self._pf_stop = threading.Event()
        self._pf_thread: Optional[threading.Thread] = None
        if enable_prefetcher and self.flash_dir is not None:
            self._start_prefetcher()

    def _start_prefetcher(self) -> None:
        if self._pf_thread is not None and self._pf_thread.is_alive():
            return
        self._pf_stop.clear()
        self._pf_thread = threading.Thread(target=self._prefetch_loop, name="nexus-cold-prefetch", daemon=True)
        self._pf_thread.start()

    def _prefetch_loop(self) -> None:
        while not self._pf_stop.is_set():
            try:
                neuron_id = self._pf_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if neuron_id is None:
                break
            if self.flash_dir is None:
                continue
            fpath = self.flash_dir / f"neuron_{neuron_id}.q4_0"
            if fpath.is_file():
                try:
                    data = fpath.read_bytes()
                    with self._cold_lock:
                        self._cold_cache[neuron_id] = data
                except OSError:
                    pass

    def prefetch_cold_neurons(self, neuron_ids: np.ndarray | list[int]) -> None:
        """Schedule asynchronous flash reads for cold Q4_0 neuron slabs."""
        if self._pf_thread is None:
            return
        for nid in neuron_ids:
            with self._cold_lock:
                if int(nid) in self._cold_cache:
                    continue
            self._pf_queue.put(int(nid))

    def store_cold_neuron_q4(self, neuron_id: int, packed_q4_bytes: bytes) -> None:
        if self.flash_dir is not None:
            (self.flash_dir / f"neuron_{int(neuron_id)}.q4_0").write_bytes(packed_q4_bytes)
        else:
            with self._cold_lock:
                self._cold_cache[int(neuron_id)] = packed_q4_bytes

    def update_activity(self, neuron_activations: np.ndarray, tau: float = 0.05) -> None:
        """Update online EMA neuron activation frequency histogram."""
        acts = np.abs(np.asarray(neuron_activations, dtype=np.float32))
        if acts.ndim == 2:
            hit_rate = (acts > float(tau)).mean(axis=0).astype(np.float32)
        else:
            hit_rate = (acts > float(tau)).astype(np.float32)
        if self.ema_activity is None or self.ema_activity.shape != hit_rate.shape:
            self.ema_activity = hit_rate.copy()
        else:
            d = np.float32(self.ema_decay)
            self.ema_activity = d * self.ema_activity + (np.float32(1.0) - d) * hit_rate
        self.steps_observed += 1

    def partition(self, inter_dim: Optional[int] = None, hot_fraction: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """Partition neurons into Hot Resident Cluster and Cold Flash/RAM Cluster."""
        frac = self.hot_fraction if hot_fraction is None else float(np.clip(hot_fraction, 0.01, 1.0))
        if self.ema_activity is None:
            n = int(inter_dim or 0)
            k = max(1, int(round(n * frac))) if n > 0 else 0
            self.hot_indices = np.arange(k, dtype=np.int32)
            self.cold_indices = np.arange(k, n, dtype=np.int32)
            return self.hot_indices, self.cold_indices
        n = int(self.ema_activity.size)
        k = max(1, int(round(n * frac)))
        order = np.argsort(-self.ema_activity, kind="stable")
        self.hot_indices = np.sort(order[:k]).astype(np.int32)
        self.cold_indices = np.sort(order[k:]).astype(np.int32)
        return self.hot_indices, self.cold_indices

    def _notify_migrator(self, layer_name: str, hot_hits: int, cold_misses: int, active_idx: np.ndarray) -> None:
        mig = self.migrator
        if mig is None:
            return
        try:
            if hasattr(mig, "record_access"):
                mig.record_access(layer_name or "ffn", count=max(1, int(hot_hits + cold_misses)))
            elif hasattr(mig, "observe"):
                mig.observe(layer_name or "ffn", hot_hits=int(hot_hits), cold_misses=int(cold_misses))
            elif hasattr(mig, "update_heat"):
                mig.update_heat(layer_name or "ffn", active_idx)
        except Exception:
            pass

    def ffn_forward(
        self,
        x: np.ndarray,
        w_gate_q4_or_f32: np.ndarray | bytes | QuantMatrix,
        w_up: np.ndarray | bytes | QuantMatrix,
        w_down_cols: np.ndarray | bytes | QuantMatrix,
        *,
        tau: float = 0.05,
        hidden: Optional[int] = None,
        inter: Optional[int] = None,
        layer_name: str = "ffn",
        track_activity: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute Gate-First Early-Exit sparse SwiGLU FFN with real hit/miss tracking."""
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        M = 1 if x_f32.ndim == 1 else int(np.prod(x_f32.shape[:-1]))
        is_q4 = isinstance(w_gate_q4_or_f32, (bytes, bytearray, memoryview, QuantMatrix))
        acts: Optional[np.ndarray] = None

        if is_q4:
            if isinstance(w_gate_q4_or_f32, QuantMatrix):
                g_bytes = w_gate_q4_or_f32.data
                u_bytes = w_up.data if isinstance(w_up, QuantMatrix) else bytes(w_up)
                d_bytes = w_down_cols.data if isinstance(w_down_cols, QuantMatrix) else bytes(w_down_cols)
                h_dim = int(hidden or w_gate_q4_or_f32.cols)
                i_dim = int(inter or w_gate_q4_or_f32.rows)
            else:
                g_bytes = bytes(w_gate_q4_or_f32)
                u_bytes = w_up.data if isinstance(w_up, QuantMatrix) else bytes(w_up)
                d_bytes = w_down_cols.data if isinstance(w_down_cols, QuantMatrix) else bytes(w_down_cols)
                h_dim = int(hidden or x_f32.shape[-1])
                row_bytes = (h_dim // 32) * 18
                i_dim = int(inter or (len(g_bytes) // max(1, row_bytes)))

            y, active = sparse_ffn_q4_0_v2(g_bytes, u_bytes, d_bytes, h_dim, i_dim, x_f32, tau=tau)
            backend = "native_q4_0_v2" if native_available else "numpy_q4_0_v2"
            if track_activity:
                x2 = x_f32.reshape(M, h_dim)
                wg_dec = _dequant_q4_0_np(g_bytes, i_dim, h_dim)
                wu_dec = _dequant_q4_0_np(u_bytes, i_dim, h_dim)
                g_pre = x2 @ wg_dec.T
                silu_g = g_pre / (np.float32(1.0) + np.exp(-np.clip(g_pre, -60.0, 60.0)))
                acts = silu_g * (x2 @ wu_dec.T)
                self.update_activity(acts, tau=tau)
        else:
            wg = np.ascontiguousarray(w_gate_q4_or_f32, dtype=np.float32)
            wu = np.ascontiguousarray(w_up, dtype=np.float32)
            wd = np.ascontiguousarray(w_down_cols, dtype=np.float32)
            i_dim, h_dim = int(wg.shape[0]), int(wg.shape[1])
            y, active = sparse_ffn_f32_v2(wg, wu, wd, x_f32, tau=tau)
            backend = "native_f32_v2" if native_available else "numpy_f32_v2"
            if track_activity:
                x2 = x_f32.reshape(M, h_dim)
                g_pre = x2 @ wg.T
                silu_g = g_pre / (np.float32(1.0) + np.exp(-np.clip(g_pre, -60.0, 60.0)))
                acts = silu_g * (x2 @ wu.T)
                self.update_activity(acts, tau=tau)

        total_evals = M * i_dim
        self.total_active_neurons += int(active)
        self.total_neuron_evals += int(total_evals)
        sparsity_pct = 100.0 * (1.0 - float(active) / float(max(1, total_evals)))

        hot_hits = 0
        cold_misses = 0
        active_idx_flat = np.empty(0, dtype=np.int32)
        if acts is not None:
            is_hot = np.zeros(i_dim, dtype=bool)
            if self.hot_indices.size:
                valid_hot = self.hot_indices[(self.hot_indices >= 0) & (self.hot_indices < i_dim)]
                is_hot[valid_hot] = True
            active_mask = np.abs(acts) > float(tau)
            hot_hits = int(np.sum(active_mask & is_hot[None, :]))
            cold_misses = int(np.sum(active_mask & (~is_hot[None, :])))
            active_idx_flat = np.flatnonzero(np.any(active_mask, axis=0)).astype(np.int32)
            self.total_hot_hits += hot_hits
            self.total_cold_misses += cold_misses
            self._notify_migrator(layer_name, hot_hits, cold_misses, active_idx_flat)
        elif self.migrator is not None:
            self._notify_migrator(layer_name, 0, int(active), active_idx_flat)

        stats = {
            "active_neurons": int(active),
            "total_neurons": int(total_evals),
            "sparsity_pct": round(sparsity_pct, 2),
            "hot_hits": hot_hits,
            "cold_misses": cold_misses,
            "hits_measured": acts is not None,
            "tau": float(tau),
            "backend": backend,
        }
        return y, stats

    @staticmethod
    def plan_mobile_layout(
        model_params: int,
        profile: str | DeviceProfile = "auto",
        *,
        bytes_per_param_hot: float = 0.5625,
        bytes_per_param_cold: float = 0.5625,
        activation_sparsity: float = 0.80,
        os_reserve_gb: float = 1.5,
    ) -> dict[str, Any]:
        """Estimate exact Hot/Cold residency split, RAM footprint, and flash streaming."""
        prof = DeviceProfile.resolve(profile)
        total_params = int(model_params)
        ffn_params = int(round(total_params * 0.67))
        always_on_params = total_params - ffn_params

        usable_ram_bytes = max(256 * 1024 * 1024, int((prof.ram_gb - os_reserve_gb) * (1024 ** 3)))
        vram_bytes = int(prof.vram_gb * (1024 ** 3))
        effective_fast_bytes = usable_ram_bytes + vram_bytes

        always_on_bytes = int(round(always_on_params * bytes_per_param_hot))
        remaining_fast = max(0, effective_fast_bytes - always_on_bytes)
        ffn_hot_max_params = int(remaining_fast / max(bytes_per_param_hot, 1e-6))
        hot_ffn_params = min(ffn_params, ffn_hot_max_params)
        cold_ffn_params = max(0, ffn_params - hot_ffn_params)

        hot_fraction = float(hot_ffn_params) / float(max(1, ffn_params))
        hot_ram_bytes = always_on_bytes + int(round(hot_ffn_params * bytes_per_param_hot))
        cold_flash_bytes = int(round(cold_ffn_params * bytes_per_param_cold))

        active_frac = max(0.05, 1.0 - float(np.clip(activation_sparsity, 0.0, 0.99)))
        cold_stream_per_tok_bytes = int(round(cold_flash_bytes * active_frac))
        ram_read_per_tok_bytes = int(round(always_on_bytes + hot_ffn_params * bytes_per_param_hot * active_frac))

        t_ram_s = float(ram_read_per_tok_bytes) / (prof.ram_bw_gbs * 1e9)
        t_flash_s = float(cold_stream_per_tok_bytes) / (prof.flash_bw_gbs * 1e9)
        est_tok_s = 1.0 / max(t_ram_s, t_flash_s, 1e-6)

        return {
            "profile": prof.to_dict(),
            "model_params": total_params,
            "hot_neuron_fraction": round(hot_fraction, 4),
            "cold_neuron_fraction": round(1.0 - hot_fraction, 4),
            "always_on_ram_mb": round(always_on_bytes / (1024 ** 2), 2),
            "hot_cluster_ram_mb": round(hot_ram_bytes / (1024 ** 2), 2),
            "cold_cluster_flash_mb": round(cold_flash_bytes / (1024 ** 2), 2),
            "cold_stream_per_token_mb": round(cold_stream_per_tok_bytes / (1024 ** 2), 2),
            "fits_entirely_in_memory": cold_ffn_params == 0,
            "estimated_decode_tok_s": round(est_tok_s, 2),
        }

    def close(self) -> None:
        self._pf_stop.set()
        if self._pf_thread is not None and self._pf_thread.is_alive():
            self._pf_queue.put(None)
            self._pf_thread.join(timeout=1.0)
        self._pf_thread = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
