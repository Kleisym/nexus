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
import math
import os
import platform
import queue
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .native_ffi import (
    QuantMatrix,
    _dequant_q4_0_np,
    isa_name,
    native_available,
    sparse_ffn_f32_v2,
    sparse_ffn_q4_0_v2,
)

# Graceful optional imports from bandwidth_multipliers.py (pure NumPy + stdlib).
try:
    from .core.bandwidth_multipliers import (
        EffectiveBandwidthAudit,
        KvPageIndex,
        OnlineSparsityPredictor,
        PHYSICAL_LIMITS_NOTE as _BM_PHYSICAL_LIMITS_NOTE,
        SparseKvPageSelector,
        build_effective_bandwidth_audit,
    )
    _HAS_BANDWIDTH_MULTIPLIERS = True
except Exception:  # pragma: no cover - optional fallback path
    EffectiveBandwidthAudit = Any  # type: ignore[misc,assignment]
    KvPageIndex = None  # type: ignore[assignment]
    OnlineSparsityPredictor = None  # type: ignore[assignment]
    SparseKvPageSelector = None  # type: ignore[assignment]
    build_effective_bandwidth_audit = None  # type: ignore[assignment]
    _BM_PHYSICAL_LIMITS_NOTE = (
        "Software cannot physically widen copper LPDDR, DDR, GDDR, PCIe, or flash "
        "traces, raise clock or pin transfer rates, or compress incompressible data "
        "below its Shannon entropy H(X). Apparent speedups come strictly from "
        "reducing bytes read per emitted token (quantization, sparse KV, activation "
        "sparsity, prefix reuse), amortizing one weight read across multiple exact "
        "tokens, or overlapping I/O latency with compute."
    )
    _HAS_BANDWIDTH_MULTIPLIERS = False

EDGE_PHYSICAL_LIMITS_NOTE: str = _BM_PHYSICAL_LIMITS_NOTE

# Exact packed bit-width constants (bits per weight, including block scales).
BPW_FP16: float = 16.0
BPW_MXFP4: float = 4.25          # 17 B per 32 E2M1 elements (16 B data + 1 B UE8M0)
BPW_I2_S_B128: float = 2.25      # 2 bpw packed trits + FP32 scale per 128 elems
BPW_I2_S_B256: float = 2.125     # 2 bpw packed trits + FP32 scale per 256 elems
BPW_I2_S_MIN: float = BPW_I2_S_B256
BPW_I2_S_MAX: float = BPW_I2_S_B128

_QUANT_BPW_TABLE: dict[str, float] = {
    "fp16": BPW_FP16,
    "bf16": BPW_FP16,
    "mxfp4": BPW_MXFP4,
    "i2_s": BPW_I2_S_B128,
    "i2_s_b128": BPW_I2_S_B128,
    "i2_s_b256": BPW_I2_S_B256,
    "i2_s_2125": BPW_I2_S_B256,
    "i2_s_225": BPW_I2_S_B128,
    "q4_0": 4.5,
}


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


# ---------------------------------------------------------------------------
# Device-Tier Edge/Mobile Budget Planners (v60.0)
# ---------------------------------------------------------------------------
def _resolve_quant_bpw(scheme: str) -> tuple[str, float]:
    key = str(scheme).strip().lower()
    if key not in _QUANT_BPW_TABLE:
        raise ValueError(
            f"Unsupported weight quant scheme {scheme!r}; choose from {sorted(_QUANT_BPW_TABLE)}"
        )
    return key, float(_QUANT_BPW_TABLE[key])


def _bytes_per_elem_from_bpw(bpw: float) -> float:
    return float(bpw) / 8.0


def _kv_bytes_per_token(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_elem_bytes: float,
) -> float:
    return float(num_layers) * 2.0 * float(num_kv_heads) * float(head_dim) * float(kv_elem_bytes)


def _edge_tier_specs() -> dict[str, dict[str, Any]]:
    """Canonical physical-bus specs for the 4 v60 device tiers."""
    return {
        "mobile_2gb": {
            "ram_gb": 2.0,
            "vram_gb": 0.0,
            "os_reserve_gb": 0.75,
            "ram_bw_gbs": 14.9,
            "vram_bw_gbs": 0.0,
            "flash_bw_gbs": 1.2,
            "cpu_threads": 2,
            "target_isa": "ARM64-NEON",
            "default_quant": "i2_s_b256",
            "default_kv_page_size": 16,
            "default_kv_budget_pages": 4,
            "default_kv_sink_pages": 1,
            "default_kv_local_pages": 1,
            "default_kv_elem_bytes": 1.0,
            "default_activation_sparsity": 0.75,
            "default_hot_fraction": 0.25,
            "default_context_len": 2048,
            "default_core_policy": "big_only",
            "zero_ram_kv": True,
            "gpu_mode": "cpu",
            "gpu_count": 0,
        },
        "mobile_4gb": {
            "ram_gb": 4.0,
            "vram_gb": 0.0,
            "os_reserve_gb": 1.25,
            "ram_bw_gbs": 25.6,
            "vram_bw_gbs": 0.0,
            "flash_bw_gbs": 2.1,
            "cpu_threads": 4,
            "target_isa": "ARM64-NEON+DotProd",
            "default_quant": "i2_s_b128",
            "default_kv_page_size": 16,
            "default_kv_budget_pages": 8,
            "default_kv_sink_pages": 1,
            "default_kv_local_pages": 2,
            "default_kv_elem_bytes": 1.0,
            "default_activation_sparsity": 0.70,
            "default_hot_fraction": 0.30,
            "default_context_len": 4096,
            "default_core_policy": "big_only",
            "zero_ram_kv": True,
            "gpu_mode": "cpu",
            "gpu_count": 0,
        },
        "laptop_8gb": {
            "ram_gb": 8.0,
            "vram_gb": 0.0,
            "os_reserve_gb": 2.0,
            "ram_bw_gbs": 40.0,
            "vram_bw_gbs": 0.0,
            "flash_bw_gbs": 3.5,
            "cpu_threads": 8,
            "target_isa": "x86_64-AVX2+FMA",
            "default_quant": "mxfp4",
            "default_kv_page_size": 16,
            "default_kv_budget_pages": 16,
            "default_kv_sink_pages": 1,
            "default_kv_local_pages": 2,
            "default_kv_elem_bytes": 2.0,
            "default_activation_sparsity": 0.55,
            "default_hot_fraction": 0.35,
            "default_context_len": 8192,
            "default_core_policy": "auto",
            "zero_ram_kv": False,
            "gpu_mode": "split",
            "gpu_count": 0,
        },
        "workstation_multi_gpu": {
            "ram_gb": 64.0,
            "vram_gb": 48.0,
            "os_reserve_gb": 8.0,
            "ram_bw_gbs": 120.0,
            "vram_bw_gbs": 900.0,
            "flash_bw_gbs": 7.0,
            "cpu_threads": 24,
            "target_isa": "x86_64-AVX512",
            "default_quant": "mxfp4",
            "default_kv_page_size": 16,
            "default_kv_budget_pages": 32,
            "default_kv_sink_pages": 2,
            "default_kv_local_pages": 4,
            "default_kv_elem_bytes": 2.0,
            "default_activation_sparsity": 0.30,
            "default_hot_fraction": 0.50,
            "default_context_len": 32768,
            "default_core_policy": "all",
            "zero_ram_kv": False,
            "gpu_mode": "gpu",
            "gpu_count": 2,
        },
    }


def list_edge_tier_names() -> tuple[str, ...]:
    """Return supported v60 device-tier planner profile names."""
    return tuple(_edge_tier_specs().keys())


@dataclass(frozen=True, slots=True)
class DeviceTierBudget:
    """Honest memory, byte-transfer, and bandwidth-ceiling budget for a device tier."""

    tier: str
    ram_gb: float
    vram_gb: float
    os_reserve_gb: float
    usable_ram_bytes: int
    usable_vram_bytes: int
    usable_fast_bytes: int
    gpu_count: int
    gpu_mode: str
    core_policy: str
    cpu_threads: int
    target_isa: str
    zero_ram_kv: bool

    # Physical bus rates (invariant to software optimizations).
    ram_bw_gbs: float
    vram_bw_gbs: float
    flash_bw_gbs: float
    primary_bus_bw_gbs: float
    primary_bus_name: str

    # Model & quantization byte accounting.
    model_params: int
    ffn_fraction: float
    quant_scheme: str
    quant_bpw: float
    quant_byte_reduction_vs_fp16_x: float
    model_fp16_bytes: int
    model_quant_bytes: int
    always_on_weight_bytes: int
    ffn_hot_weight_bytes: int
    ffn_cold_weight_bytes: int
    hot_ffn_fraction: float
    cold_ffn_fraction: float
    fits_in_fast_memory: bool

    # Sparse KV page budget (integrated with SparseKvPageSelector when available).
    context_len: int
    kv_page_size: int
    kv_pages_total: int
    kv_pages_kept: int
    kv_sink_pages: int
    kv_local_pages: int
    kv_elem_bytes: float
    kv_bytes_full_resident: int
    kv_bytes_active_read: int
    kv_metadata_bytes: int
    kv_bytes_total_read: int
    kv_ram_bytes_budget: int
    kv_skip_ratio: float
    kv_read_reduction_x: float
    kv_selector_backend: str
    kv_selector_measured: bool

    # Activation sparsity budget (integrated with OnlineSparsityPredictor when available).
    activation_sparsity: float
    ffn_active_fraction: float
    ffn_dense_read_bytes_per_tok: int
    ffn_sparse_read_bytes_per_tok: int
    activation_skip_multiplier_x: float
    sparsity_predictor_backend: str
    sparsity_predictor_measured: bool

    # Per-token byte traffic and honest ceiling separation.
    baseline_fp16_bytes_per_tok: int
    ram_read_bytes_per_tok: int
    flash_stream_bytes_per_tok: int
    effective_weight_bytes_per_tok: int
    effective_kv_bytes_per_tok: int
    effective_bytes_per_tok: int
    physical_bus_ceiling_tok_s: float
    effective_tok_s_multiplier_x: float
    effective_decode_tok_s_ceiling: float
    flash_stream_ceiling_tok_s: Optional[float]
    estimated_decode_tok_s: float
    bandwidth_audit: Optional[dict[str, Any]] = None
    physical_limits_note: str = EDGE_PHYSICAL_LIMITS_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _measure_kv_selection_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_len: int,
    kv_page_size: int,
    kv_budget_pages: int,
    kv_sink_pages: int,
    kv_local_pages: int,
    kv_elem_bytes: float,
    sample_keys: Optional[np.ndarray] = None,
    sample_query: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute KV byte budget via SparseKvPageSelector when available, else exact formula."""
    ps = max(1, int(kv_page_size))
    n_tok = max(0, int(context_len))
    n_pages = (n_tok + ps - 1) // ps if n_tok > 0 else 0
    bytes_per_kv_tok = _kv_bytes_per_token(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_elem_bytes=kv_elem_bytes,
    )
    kv_full = int(round(n_tok * bytes_per_kv_tok))
    meta_elem_bytes = 2
    meta_per_page_single_head = 2 * int(head_dim) * meta_elem_bytes
    meta_bytes_total = int(num_layers * num_kv_heads * n_pages * meta_per_page_single_head)

    if (
        _HAS_BANDWIDTH_MULTIPLIERS
        and KvPageIndex is not None
        and SparseKvPageSelector is not None
        and sample_keys is not None
        and sample_query is not None
        and n_tok > 0
    ):
        k_arr = np.asarray(sample_keys, dtype=np.float32)
        q_arr = np.asarray(sample_query, dtype=np.float32)
        idx = KvPageIndex.from_keys(
            k_arr,
            page_size=ps,
            sink_pages=kv_sink_pages,
            local_pages=kv_local_pages,
            elem_bytes=max(1, int(round(kv_elem_bytes))),
            metadata_elem_bytes=meta_elem_bytes,
        )
        sel = SparseKvPageSelector().select(
            idx,
            q_arr,
            budget_pages=max(0, int(kv_budget_pages)),
            sink_pages=max(0, int(kv_sink_pages)),
            local_pages=max(0, int(kv_local_pages)),
        )
        scale_eb = float(kv_elem_bytes) / float(max(1, int(round(kv_elem_bytes))))
        scale_heads = float(num_layers * num_kv_heads)
        tokens_kept = int(sel.tokens_kept)
        kv_read = int(round(float(sel.kv_bytes_read) * scale_heads * scale_eb))
        meta_read = int(round(float(sel.metadata_bytes_read) * scale_heads))
        kv_full_m = int(round(float(sel.kv_bytes_full) * scale_heads * scale_eb))
        kv_total_read = kv_read + meta_read
        skip_ratio = 1.0 - (float(kv_read) / float(kv_full_m)) if kv_full_m > 0 else 0.0
        red_x = float(kv_full_m) / float(kv_total_read) if kv_total_read > 0 else 1.0
        return {
            "pages_total": int(sel.pages_total),
            "pages_kept": int(sel.pages_kept),
            "tokens_kept": tokens_kept,
            "kv_bytes_full": kv_full_m,
            "kv_bytes_read": kv_read,
            "metadata_bytes": meta_read,
            "kv_bytes_total_read": kv_total_read,
            "kv_skip_ratio": max(0.0, min(1.0, skip_ratio)),
            "kv_read_reduction_x": max(1.0, red_x),
            "backend": "SparseKvPageSelector",
            "measured": True,
        }

    pinned = min(n_pages, max(0, int(kv_sink_pages)) + max(0, int(kv_local_pages)))
    pages_kept = min(n_pages, pinned + max(0, int(kv_budget_pages)))
    # Account for possibly partial tail page conservatively (exact token count capped at n_tok).
    tokens_kept = min(n_tok, pages_kept * ps)
    kv_read = int(round(tokens_kept * bytes_per_kv_tok))
    kv_total_read = kv_read + meta_bytes_total
    skip_ratio = 1.0 - (float(kv_read) / float(kv_full)) if kv_full > 0 else 0.0
    red_x = float(kv_full) / float(kv_total_read) if kv_total_read > 0 else 1.0
    return {
        "pages_total": n_pages,
        "pages_kept": pages_kept,
        "tokens_kept": tokens_kept,
        "kv_bytes_full": kv_full,
        "kv_bytes_read": kv_read,
        "metadata_bytes": meta_bytes_total,
        "kv_bytes_total_read": kv_total_read,
        "kv_skip_ratio": max(0.0, min(1.0, skip_ratio)),
        "kv_read_reduction_x": max(1.0, red_x),
        "backend": (
            "SparseKvPageSelector_analytic"
            if _HAS_BANDWIDTH_MULTIPLIERS
            else "analytic_page_bounds"
        ),
        "measured": False,
    }


def _measure_activation_sparsity(
    *,
    requested_sparsity: float,
    predictor_samples: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
    predictor_tau: float = 0.0,
    predictor_keep_k: Optional[int] = None,
    predictor_hot_fraction: float = 0.25,
) -> dict[str, Any]:
    """Measure active FFN fraction via OnlineSparsityPredictor when samples are given."""
    req_sp = float(np.clip(requested_sparsity, 0.0, 0.99))
    if (
        _HAS_BANDWIDTH_MULTIPLIERS
        and OnlineSparsityPredictor is not None
        and predictor_samples
    ):
        x0, h0 = predictor_samples[0]
        x0_arr = np.asarray(x0, dtype=np.float32).ravel()
        h0_arr = np.asarray(h0, dtype=np.float32).ravel()
        pred = OnlineSparsityPredictor(
            int(x0_arr.size),
            int(h0_arr.size),
            tau=float(max(0.0, predictor_tau)),
            hot_fraction=float(np.clip(predictor_hot_fraction, 0.0, 1.0)),
        )
        active_fracs: list[float] = []
        for x_s, h_s in predictor_samples:
            xs = np.asarray(x_s, dtype=np.float32).ravel()
            hs = np.asarray(h_s, dtype=np.float32).ravel()
            sel = pred.select_active(xs, hs, keep_k=predictor_keep_k)
            active_fracs.append(float(sel.size) / float(max(1, pred.inter_dim)))
            pred.observe(xs, hs)
        mean_active = float(np.mean(active_fracs)) if active_fracs else (1.0 - req_sp)
        mean_active = max(1.0 / float(max(1, pred.inter_dim)), min(1.0, mean_active))
        return {
            "sparsity": max(0.0, min(0.99, 1.0 - mean_active)),
            "active_fraction": mean_active,
            "backend": "OnlineSparsityPredictor",
            "measured": True,
        }

    active_frac = max(0.01, 1.0 - req_sp)
    return {
        "sparsity": req_sp,
        "active_fraction": active_frac,
        "backend": (
            "OnlineSparsityPredictor_analytic"
            if _HAS_BANDWIDTH_MULTIPLIERS
            else "analytic_activation_sparsity"
        ),
        "measured": False,
    }


def plan_edge_mobile_budget(
    tier: str,
    model_params: int,
    *,
    quant_scheme: Optional[str] = None,
    context_len: Optional[int] = None,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    ffn_fraction: float = 0.67,
    kv_page_size: Optional[int] = None,
    kv_budget_pages: Optional[int] = None,
    kv_sink_pages: Optional[int] = None,
    kv_local_pages: Optional[int] = None,
    kv_elem_bytes: Optional[float] = None,
    activation_sparsity: Optional[float] = None,
    hot_fraction: Optional[float] = None,
    os_reserve_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    vram_gb: Optional[float] = None,
    gpu_count: Optional[int] = None,
    ram_bw_gbs: Optional[float] = None,
    vram_bw_gbs: Optional[float] = None,
    flash_bw_gbs: Optional[float] = None,
    spec_amortization_x: float = 1.0,
    prefix_reuse_multiplier_x: float = 1.0,
    io_ms: float = 0.0,
    compute_ms: float = 0.0,
    sample_keys: Optional[np.ndarray] = None,
    sample_query: Optional[np.ndarray] = None,
    predictor_samples: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
    predictor_tau: float = 0.0,
    predictor_keep_k: Optional[int] = None,
) -> DeviceTierBudget:
    """Plan an honest memory & byte-traffic budget for a target device tier.

    Supports ``mobile_2gb``, ``mobile_4gb``, ``laptop_8gb``, and
    ``workstation_multi_gpu``. Integrates ``SparseKvPageSelector``,
    ``OnlineSparsityPredictor``, ``MXFP4`` (4.25 bpw), and ``i2_s`` ternary
    (2.125-2.25 bpw) byte accounting while keeping physical LPDDR/DDR/GDDR/HBM
    bus ceilings strictly invariant to software multipliers.
    """
    specs = _edge_tier_specs()
    tier_key = str(tier).strip().lower()
    if tier_key not in specs:
        raise ValueError(
            f"Unknown device tier {tier!r}; choose from {sorted(specs)}"
        )
    spec = specs[tier_key]

    n_params = int(model_params)
    if n_params <= 0:
        raise ValueError(f"model_params must be positive, got {model_params}")
    n_layers = int(num_layers)
    n_kv_heads = int(num_kv_heads)
    h_dim = int(head_dim)
    if n_layers <= 0 or n_kv_heads <= 0 or h_dim <= 0:
        raise ValueError("num_layers, num_kv_heads, and head_dim must be positive")
    ffn_frac = float(ffn_fraction)
    if not (0.0 < ffn_frac < 1.0):
        raise ValueError(f"ffn_fraction must lie in (0, 1), got {ffn_fraction}")

    eff_quant, quant_bpw = _resolve_quant_bpw(
        spec["default_quant"] if quant_scheme is None else quant_scheme
    )
    bytes_per_param = _bytes_per_elem_from_bpw(quant_bpw)
    quant_red_x = BPW_FP16 / quant_bpw

    eff_ram_gb = float(spec["ram_gb"] if ram_gb is None else ram_gb)
    eff_vram_gb = float(spec["vram_gb"] if vram_gb is None else vram_gb)
    eff_os_res_gb = float(spec["os_reserve_gb"] if os_reserve_gb is None else os_reserve_gb)
    eff_gpu_count = int(spec["gpu_count"] if gpu_count is None else gpu_count)
    eff_ram_bw = float(spec["ram_bw_gbs"] if ram_bw_gbs is None else ram_bw_gbs)
    eff_vram_bw = float(spec["vram_bw_gbs"] if vram_bw_gbs is None else vram_bw_gbs)
    eff_flash_bw = float(spec["flash_bw_gbs"] if flash_bw_gbs is None else flash_bw_gbs)
    if eff_ram_gb <= 0.0 or eff_vram_gb < 0.0 or eff_os_res_gb < 0.0:
        raise ValueError("ram_gb must be > 0, vram_gb and os_reserve_gb must be >= 0")
    if eff_ram_bw <= 0.0 or eff_flash_bw <= 0.0 or eff_vram_bw < 0.0:
        raise ValueError("Bandwidth ceilings must be positive (vram_bw_gbs >= 0)")

    usable_ram_bytes = max(
        128 * 1024 * 1024,
        int(round(max(0.0, eff_ram_gb - eff_os_res_gb) * (1024.0 ** 3))),
    )
    usable_vram_bytes = int(round(eff_vram_gb * (1024.0 ** 3)))
    usable_fast_bytes = usable_ram_bytes + usable_vram_bytes

    eff_ctx = int(spec["default_context_len"] if context_len is None else context_len)
    if eff_ctx < 0:
        raise ValueError(f"context_len must be >= 0, got {context_len}")
    eff_ps = int(spec["default_kv_page_size"] if kv_page_size is None else kv_page_size)
    eff_kp = int(spec["default_kv_budget_pages"] if kv_budget_pages is None else kv_budget_pages)
    eff_sp = int(spec["default_kv_sink_pages"] if kv_sink_pages is None else kv_sink_pages)
    eff_lp = int(spec["default_kv_local_pages"] if kv_local_pages is None else kv_local_pages)
    eff_kv_eb = float(spec["default_kv_elem_bytes"] if kv_elem_bytes is None else kv_elem_bytes)
    if eff_kv_eb <= 0.0:
        raise ValueError(f"kv_elem_bytes must be positive, got {kv_elem_bytes}")

    eff_hot_pref = float(
        np.clip(
            spec["default_hot_fraction"] if hot_fraction is None else hot_fraction,
            0.0,
            1.0,
        )
    )
    act_info = _measure_activation_sparsity(
        requested_sparsity=(
            spec["default_activation_sparsity"]
            if activation_sparsity is None
            else activation_sparsity
        ),
        predictor_samples=predictor_samples,
        predictor_tau=predictor_tau,
        predictor_keep_k=predictor_keep_k,
        predictor_hot_fraction=eff_hot_pref,
    )
    act_sparsity = float(act_info["sparsity"])
    act_frac = float(act_info["active_fraction"])
    act_mult_x = 1.0 / max(act_frac, 1e-6)

    kv_info = _measure_kv_selection_bytes(
        num_layers=n_layers,
        num_kv_heads=n_kv_heads,
        head_dim=h_dim,
        context_len=eff_ctx,
        kv_page_size=eff_ps,
        kv_budget_pages=eff_kp,
        kv_sink_pages=eff_sp,
        kv_local_pages=eff_lp,
        kv_elem_bytes=eff_kv_eb,
        sample_keys=sample_keys,
        sample_query=sample_query,
    )

    # Zero-RAM KV modes keep only the active/metadata KV window in RAM (rest on flash/vault).
    kv_ram_budget = (
        int(kv_info["kv_bytes_total_read"])
        if spec["zero_ram_kv"]
        else int(kv_info["kv_bytes_full"])
    )
    model_fp16_bytes = int(round(n_params * 2.0))
    model_quant_bytes = int(round(n_params * bytes_per_param))
    ffn_quant_bytes = int(round(model_quant_bytes * ffn_frac))
    always_on_bytes = model_quant_bytes - ffn_quant_bytes

    fast_after_kv = max(0, usable_fast_bytes - kv_ram_budget)
    ffn_cap_bytes = max(0, fast_after_kv - always_on_bytes)
    ffn_hot_bytes = min(ffn_quant_bytes, ffn_cap_bytes)
    ffn_cold_bytes = max(0, ffn_quant_bytes - ffn_hot_bytes)
    hot_ffn_frac = float(ffn_hot_bytes) / float(max(1, ffn_quant_bytes))
    cold_ffn_frac = 1.0 - hot_ffn_frac
    fits_in_fast = (ffn_cold_bytes == 0) and (always_on_bytes + kv_ram_budget <= usable_fast_bytes)

    # Per-token read budgets: activation sparsity skips cold FFN columns in both RAM & flash.
    ffn_dense_read_b = ffn_quant_bytes
    ffn_sparse_read_b = int(round(ffn_quant_bytes * act_frac))
    ram_w_read_b = always_on_bytes + int(round(ffn_hot_bytes * act_frac))
    flash_stream_b = int(round(ffn_cold_bytes * act_frac))
    if spec["zero_ram_kv"]:
        # Active KV pages streamed/read on demand; RAM read accounts for weights + active KV.
        ram_kv_read_b = int(kv_info["metadata_bytes"])
        flash_kv_read_b = int(kv_info["kv_bytes_read"])
    else:
        ram_kv_read_b = int(kv_info["kv_bytes_total_read"])
        flash_kv_read_b = 0

    ram_read_per_tok = ram_w_read_b + ram_kv_read_b
    flash_stream_per_tok = flash_stream_b + flash_kv_read_b
    eff_w_bytes_per_tok = always_on_bytes + ffn_sparse_read_b
    eff_kv_bytes_per_tok = int(kv_info["kv_bytes_total_read"])

    # Baseline FP16 dense bytes per emitted token (same model + full FP16 KV context).
    kv_fp16_full_b = int(
        round(
            eff_ctx
            * _kv_bytes_per_token(
                num_layers=n_layers,
                num_kv_heads=n_kv_heads,
                head_dim=h_dim,
                kv_elem_bytes=2.0,
            )
        )
    )
    baseline_fp16_b = max(1, model_fp16_bytes + kv_fp16_full_b)

    # Effective KV byte reduction vs FP16 full KV (captures both KV quant & sparse page skipping).
    kv_total_red_vs_fp16_x = (
        float(kv_fp16_full_b) / float(eff_kv_bytes_per_tok)
        if kv_fp16_full_b > 0 and eff_kv_bytes_per_tok > 0
        else 1.0
    )
    kv_total_red_vs_fp16_x = max(1.0, kv_total_red_vs_fp16_x)

    if usable_vram_bytes > 0 and eff_vram_bw > 0.0:
        primary_bus_bw = eff_vram_bw
        primary_bus_name = (
            f"multi_gpu_hbm_x{max(1, eff_gpu_count)}"
            if eff_gpu_count > 1
            else "gpu_vram"
        )
    else:
        primary_bus_bw = eff_ram_bw
        primary_bus_name = "lpddr_ram" if tier_key.startswith("mobile_") else "system_ddr"

    spec_x = max(1.0, float(spec_amortization_x))
    pfx_x = max(1.0, float(prefix_reuse_multiplier_x))

    # Weight multiplier vs FP16 dense combines quantization + FFN activation sparsity.
    weight_eff_x = float(model_fp16_bytes) / float(max(1, eff_w_bytes_per_tok))
    weight_eff_x = max(1.0, weight_eff_x)
    eff_act_mult_for_audit = max(1.0, weight_eff_x / max(1.0, quant_red_x))

    audit_dict: Optional[dict[str, Any]] = None
    if _HAS_BANDWIDTH_MULTIPLIERS and build_effective_bandwidth_audit is not None:
        w_frac_base = float(model_fp16_bytes) / float(baseline_fp16_b)
        kv_frac_base = float(kv_fp16_full_b) / float(baseline_fp16_b)
        audit = build_effective_bandwidth_audit(
            raw_physical_bus_gbps=primary_bus_bw,
            baseline_bytes_per_tok=float(baseline_fp16_b),
            weight_fraction=w_frac_base,
            kv_fraction=kv_frac_base,
            kv_read_reduction_x=kv_total_red_vs_fp16_x,
            activation_skip_multiplier_x=eff_act_mult_for_audit,
            quant_byte_reduction_x=quant_red_x,
            spec_amortization_x=spec_x,
            prefix_reuse_multiplier_x=pfx_x,
            io_ms=io_ms,
            compute_ms=compute_ms,
            kl_divergence=0.0,
        )
        phys_ceiling_tok_s = float(audit.physical_bus_ceiling_tok_s)
        eff_mult_x = float(audit.effective_tok_s_multiplier_x)
        eff_decode_ceiling = float(audit.effective_decode_tok_s_ceiling)
        eff_bytes_per_tok = int(round(audit.effective_bytes_per_emitted_tok))
        audit_dict = audit.to_dict()
    else:
        phys_ceiling_tok_s = (primary_bus_bw * 1e9) / float(baseline_fp16_b)
        w_eff = (float(model_fp16_bytes)) / (quant_red_x * eff_act_mult_for_audit * spec_x)
        kv_eff = (float(kv_fp16_full_b)) / (kv_total_red_vs_fp16_x * pfx_x * spec_x)
        b_eff = max(1.0, w_eff + kv_eff)
        eff_mult_x = float(baseline_fp16_b) / b_eff
        eff_decode_ceiling = phys_ceiling_tok_s * eff_mult_x
        eff_bytes_per_tok = int(round(b_eff))

    # Separate physical flash bottleneck when any weights/KV stream from flash.
    t_fast_s = float(ram_read_per_tok) / (primary_bus_bw * 1e9) if primary_bus_bw > 0.0 else 0.0
    if flash_stream_per_tok > 0:
        flash_ceiling_tok_s: Optional[float] = (eff_flash_bw * 1e9) / float(flash_stream_per_tok)
        t_flash_s = float(flash_stream_per_tok) / (eff_flash_bw * 1e9)
    else:
        flash_ceiling_tok_s = None
        t_flash_s = 0.0
    # Account for speculative read amortization on decode estimate without touching physical ceiling.
    est_decode_tok_s = spec_x / max(t_fast_s, t_flash_s, 1e-9)

    return DeviceTierBudget(
        tier=tier_key,
        ram_gb=eff_ram_gb,
        vram_gb=eff_vram_gb,
        os_reserve_gb=eff_os_res_gb,
        usable_ram_bytes=usable_ram_bytes,
        usable_vram_bytes=usable_vram_bytes,
        usable_fast_bytes=usable_fast_bytes,
        gpu_count=eff_gpu_count,
        gpu_mode=str(spec["gpu_mode"]),
        core_policy=str(spec["default_core_policy"]),
        cpu_threads=int(spec["cpu_threads"]),
        target_isa=str(spec["target_isa"]),
        zero_ram_kv=bool(spec["zero_ram_kv"]),
        ram_bw_gbs=eff_ram_bw,
        vram_bw_gbs=eff_vram_bw,
        flash_bw_gbs=eff_flash_bw,
        primary_bus_bw_gbs=primary_bus_bw,
        primary_bus_name=primary_bus_name,
        model_params=n_params,
        ffn_fraction=ffn_frac,
        quant_scheme=eff_quant,
        quant_bpw=quant_bpw,
        quant_byte_reduction_vs_fp16_x=quant_red_x,
        model_fp16_bytes=model_fp16_bytes,
        model_quant_bytes=model_quant_bytes,
        always_on_weight_bytes=always_on_bytes,
        ffn_hot_weight_bytes=ffn_hot_bytes,
        ffn_cold_weight_bytes=ffn_cold_bytes,
        hot_ffn_fraction=hot_ffn_frac,
        cold_ffn_fraction=cold_ffn_frac,
        fits_in_fast_memory=fits_in_fast,
        context_len=eff_ctx,
        kv_page_size=eff_ps,
        kv_pages_total=int(kv_info["pages_total"]),
        kv_pages_kept=int(kv_info["pages_kept"]),
        kv_sink_pages=eff_sp,
        kv_local_pages=eff_lp,
        kv_elem_bytes=eff_kv_eb,
        kv_bytes_full_resident=int(kv_info["kv_bytes_full"]),
        kv_bytes_active_read=int(kv_info["kv_bytes_read"]),
        kv_metadata_bytes=int(kv_info["metadata_bytes"]),
        kv_bytes_total_read=int(kv_info["kv_bytes_total_read"]),
        kv_ram_bytes_budget=kv_ram_budget,
        kv_skip_ratio=float(kv_info["kv_skip_ratio"]),
        kv_read_reduction_x=float(kv_info["kv_read_reduction_x"]),
        kv_selector_backend=str(kv_info["backend"]),
        kv_selector_measured=bool(kv_info["measured"]),
        activation_sparsity=act_sparsity,
        ffn_active_fraction=act_frac,
        ffn_dense_read_bytes_per_tok=ffn_dense_read_b,
        ffn_sparse_read_bytes_per_tok=ffn_sparse_read_b,
        activation_skip_multiplier_x=act_mult_x,
        sparsity_predictor_backend=str(act_info["backend"]),
        sparsity_predictor_measured=bool(act_info["measured"]),
        baseline_fp16_bytes_per_tok=baseline_fp16_b,
        ram_read_bytes_per_tok=ram_read_per_tok,
        flash_stream_bytes_per_tok=flash_stream_per_tok,
        effective_weight_bytes_per_tok=eff_w_bytes_per_tok,
        effective_kv_bytes_per_tok=eff_kv_bytes_per_tok,
        effective_bytes_per_tok=eff_bytes_per_tok,
        physical_bus_ceiling_tok_s=phys_ceiling_tok_s,
        effective_tok_s_multiplier_x=eff_mult_x,
        effective_decode_tok_s_ceiling=eff_decode_ceiling,
        flash_stream_ceiling_tok_s=flash_ceiling_tok_s,
        estimated_decode_tok_s=est_decode_tok_s,
        bandwidth_audit=audit_dict,
        physical_limits_note=EDGE_PHYSICAL_LIMITS_NOTE,
    )


__all__ = [
    "BPW_FP16",
    "BPW_I2_S_B128",
    "BPW_I2_S_B256",
    "BPW_I2_S_MAX",
    "BPW_I2_S_MIN",
    "BPW_MXFP4",
    "DeviceProfile",
    "DeviceTierBudget",
    "EDGE_PHYSICAL_LIMITS_NOTE",
    "MobileSparseEngine",
    "list_edge_tier_names",
    "plan_edge_mobile_budget",
]
