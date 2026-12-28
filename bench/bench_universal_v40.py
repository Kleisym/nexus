"""NEXUS v40.0 CHRONOS - Reproducible 12-Suite Real Hardware Benchmark Harness.

Writes verified JSON measurements to `bench/results/v40_chronos.json` and prints a
Markdown summary table. Zero fabricated values: unavailable backends or optional
modules are recorded explicitly as `{"status": "skipped", "reason": ...}`.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import pathlib
import platform
import sys
import tempfile
import time
import zlib
from typing import Any, Callable

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _detect_ram_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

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
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatus()
            ms.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullTotalPhys / (1024.0 ** 3), 2)
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024.0 ** 3), 2)
    except Exception:
        return None
    return None


def _process_rss_bytes() -> int | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes as wt

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
        else:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(ru if sys.platform == "darwin" else ru * 1024)
    except Exception:
        return None
    return None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_fp32(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _median_ms(fn: Callable[[], Any], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return float(samples[len(samples) // 2])


def _dist_ms(fn: Callable[[], Any], warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    n = len(samples)
    p50 = samples[n // 2]
    p90 = samples[min(n - 1, int(0.9 * (n - 1) + 0.5))]
    return {
        "min": round(float(samples[0]), 4),
        "p50": round(float(p50), 4),
        "p90": round(float(p90), 4),
        "p90_p50_ratio": round(float(p90 / max(p50, 1e-9)), 3),
    }


def _interleaved_median_ms(
    base_fn: Callable[[], Any],
    accel_fn: Callable[[], Any],
    warmup: int,
    iters: int,
) -> tuple[float, float]:
    """Measure paired (base_i, accel_i) iterations to avoid thread-pool barrier drift."""
    for _ in range(warmup):
        base_fn()
        accel_fn()
    base_samples: list[float] = []
    accel_samples: list[float] = []
    for i in range(iters):
        if (i & 1) == 0:
            t0 = time.perf_counter()
            base_fn()
            base_samples.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            accel_fn()
            accel_samples.append((time.perf_counter() - t1) * 1000.0)
        else:
            t1 = time.perf_counter()
            accel_fn()
            accel_samples.append((time.perf_counter() - t1) * 1000.0)
            t0 = time.perf_counter()
            base_fn()
            base_samples.append((time.perf_counter() - t0) * 1000.0)
    base_samples.sort()
    accel_samples.sort()
    return float(base_samples[len(base_samples) // 2]), float(accel_samples[len(accel_samples) // 2])


def _collect_hardware_meta() -> dict[str, Any]:
    isa = "unknown"
    native_ok = False
    cloud_ok = False
    nx_ver = "39.0.0"
    try:
        from nexus import __version__ as _ver, native_ffi as ffi

        nx_ver = str(_ver)
        native_ok = bool(ffi.native_available)
        cloud_ok = bool(ffi.cloud_available)
        isa = str(ffi.isa_name())
    except Exception as exc:
        isa = f"unavailable:{exc.__class__.__name__}"

    torch_ver = "not-installed"
    try:
        import torch

        torch_ver = str(torch.__version__)
    except Exception:
        pass

    return {
        "nexus_version": nx_ver,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "ram_gb": _detect_ram_gb(),
        "isa_name": isa,
        "native_available": native_ok,
        "cloud_available": cloud_ok,
        "torch_version": torch_ver,
        "python_version": platform.python_version(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def _gpu_dpm_warm_pulse(ffi: Any, *, duration_s: float = 0.25) -> float:
    """Brief OpenCL compute pulse so discrete GPU exits idle DPM P-state before timing."""
    t_start = time.perf_counter()
    w_f32 = np.random.default_rng(3202).standard_normal((1024, 1024), dtype=np.float32) * 0.03
    w_bf16 = _fp32_to_bf16_u16(w_f32)
    x = np.random.default_rng(3203).standard_normal((16, 1024), dtype=np.float32)
    warm_h = ffi.NexusCloudHandle("gpu://opencl:0")
    try:
        tid = warm_h.put_tensor_bf16(w_bf16, tensor_id=999)
        while (time.perf_counter() - t_start) < duration_s:
            warm_h.linear_f32(tid, x, 1024, 1024)
    finally:
        warm_h.close()
    return round((time.perf_counter() - t_start) * 1000.0, 2)


# ---------------------------------------------------------------------------
# Bench 1: Native CPU Kernels (incl. T-MAC Q2_0 + v32 GEMM/RMSNorm/RoPE/SwiGLU/CRC32)
# ---------------------------------------------------------------------------


def bench_01_native_cpu(quick: bool) -> dict[str, Any]:
    rows, cols = (1024, 1024) if quick else (4096, 2048)
    warmup, iters = (2, 5) if quick else (4, 15)
    rng = np.random.default_rng(1)
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.03
    w_bf16 = _fp32_to_bf16_u16(w_f32)
    x1 = rng.standard_normal((1, cols), dtype=np.float32)
    x8 = rng.standard_normal((8, cols), dtype=np.float32)
    ref1 = x1 @ w_f32.T
    ref8 = x8 @ w_f32.T

    bytes_bf16 = rows * cols * 2.0
    bytes_fp32 = rows * cols * 4.0

    ms_fp32_m1 = _median_ms(lambda: x1 @ w_f32.T, warmup, iters)
    ms_fp32_m8 = _median_ms(lambda: x8 @ w_f32.T, warmup, iters)

    out: dict[str, Any] = {
        "shape": [rows, cols],
        "formats": {
            "FP32": {
                "m1_ms": round(ms_fp32_m1, 4),
                "m1_gbps": round(bytes_fp32 / (ms_fp32_m1 * 1e6), 2),
                "m8_ms": round(ms_fp32_m8, 4),
                "m8_gbps": round(bytes_fp32 / (ms_fp32_m8 * 1e6), 2),
                "bytes_per_weight": 4.0,
            }
        },
    }

    try:
        from nexus import native_ffi as ffi

        if not ffi.native_available:
            out["status"] = "partial_no_native_dll"
            return out

        for _ in range(4):
            ffi.gemm_raw_bf16(w_bf16, x1)

        ms_b16_m1 = _median_ms(lambda: ffi.gemm_raw_bf16(w_bf16, x1), warmup, iters)
        ms_b16_m8 = _median_ms(lambda: ffi.gemm_raw_bf16(w_bf16, x8), warmup, iters)
        out["formats"]["BF16"] = {
            "m1_ms": round(ms_b16_m1, 4),
            "m1_gbps": round(bytes_bf16 / (ms_b16_m1 * 1e6), 2),
            "m1_speedup_vs_bf16": 1.0,
            "m8_ms": round(ms_b16_m8, 4),
            "m8_gbps": round(bytes_bf16 / (ms_b16_m8 * 1e6), 2),
            "m8_speedup_vs_bf16": 1.0,
            "bytes_per_weight": 2.0,
        }

        nm = ffi.NexusMatrix.from_bf16_u16(w_bf16, mode=ffi.NEXUS_MODE_X12)
        x12_bytes = float(nm.stats().total_exact_bytes)
        y1 = nm.gemm(x1)
        m1 = _median_ms(lambda: nm.gemm(x1), warmup, iters)
        m8 = _median_ms(lambda: nm.gemm(x8), warmup, iters)
        out["formats"]["BF16-X12"] = {
            "m1_ms": round(m1, 4),
            "m1_gbps": round(x12_bytes / (m1 * 1e6), 2),
            "m1_speedup_vs_bf16": round(ms_b16_m1 / max(m1, 1e-9), 3),
            "m8_ms": round(m8, 4),
            "m8_gbps": round(x12_bytes / (m8 * 1e6), 2),
            "m8_speedup_vs_bf16": round(ms_b16_m8 / max(m8, 1e-9), 3),
            "m8_amortization_vs_8xm1": round((8.0 * m1) / max(m8, 1e-9), 3),
            "cos_m1": round(_cosine(y1, ref1), 6),
        }

        for label, qtype, bpw in [
            ("Q8_0", ffi.NEXUS_QTYPE_Q8_0, 34.0 / 32.0),
            ("Q4_0", ffi.NEXUS_QTYPE_Q4_0, 18.0 / 32.0),
            ("Q4_K", ffi.NEXUS_QTYPE_Q4_K, 144.0 / 256.0),
            ("IQ4_XS", ffi.NEXUS_QTYPE_IQ4_XS, 136.0 / 256.0),
        ]:
            qm = ffi.QuantMatrix.from_f32(w_f32, qtype=qtype)
            w_bytes = rows * cols * bpw
            y1_q = qm.gemm(x1)
            y8_q = qm.gemm(x8)
            m1_q = _median_ms(lambda: qm.gemm(x1), warmup, iters)
            m8_q = _median_ms(lambda: qm.gemm(x8), warmup, iters)
            out["formats"][label] = {
                "m1_ms": round(m1_q, 4),
                "m1_gbps": round(w_bytes / (m1_q * 1e6), 2),
                "m1_speedup_vs_bf16": round(ms_b16_m1 / max(m1_q, 1e-9), 3),
                "m8_ms": round(m8_q, 4),
                "m8_gbps": round(w_bytes / (m8_q * 1e6), 2),
                "m8_speedup_vs_bf16": round(ms_b16_m8 / max(m8_q, 1e-9), 3),
                "m8_amortization_vs_8xm1": round((8.0 * m1_q) / max(m8_q, 1e-9), 3),
                "bytes_per_weight": round(bpw, 4),
                "cos_m1": round(_cosine(y1_q, ref1), 6),
                "cos_m8": round(_cosine(y8_q, ref8), 6),
            }

        if hasattr(ffi, "TmacQ2Matrix"):
            tm = ffi.TmacQ2Matrix.from_f32(w_f32)
            tm_bytes = float(len(tm.data))
            y1_tm = tm.gemm(x1)
            y8_tm = tm.gemm(x8)
            m1_tm = _median_ms(lambda: tm.gemm(x1), warmup, iters)
            m8_tm = _median_ms(lambda: tm.gemm(x8), warmup, iters)
            out["formats"]["T-MAC Q2_0"] = {
                "m1_ms": round(m1_tm, 4),
                "m1_gbps": round(tm_bytes / (m1_tm * 1e6), 2),
                "m1_speedup_vs_bf16": round(ms_b16_m1 / max(m1_tm, 1e-9), 3),
                "m8_ms": round(m8_tm, 4),
                "m8_gbps": round(tm_bytes / (m8_tm * 1e6), 2),
                "m8_speedup_vs_bf16": round(ms_b16_m8 / max(m8_tm, 1e-9), 3),
                "m8_amortization_vs_8xm1": round((8.0 * m1_tm) / max(m8_tm, 1e-9), 3),
                "bytes_per_weight": round(tm_bytes / float(rows * cols), 4),
                "exact_bytes": int(tm_bytes),
                "cos_m1": round(_cosine(y1_tm, ref1), 6),
                "cos_m8": round(_cosine(y8_tm, ref8), 6),
            }

        # v32 native kernels (GEMM FP32, RMSNorm, RoPE, SwiGLU, fast CRC32)
        v32_k: dict[str, Any] = {}
        if hasattr(ffi, "gemm_f32"):
            y1_g = ffi.gemm_f32(w_f32, x1)
            y8_g = ffi.gemm_f32(w_f32, x8)
            m1_g = _median_ms(lambda: ffi.gemm_f32(w_f32, x1), warmup, iters)
            m8_g = _median_ms(lambda: ffi.gemm_f32(w_f32, x8), warmup, iters)
            v32_k["nexus_gemm_f32"] = {
                "m1_ms": round(m1_g, 4),
                "m1_gbps": round(bytes_fp32 / (m1_g * 1e6), 2),
                "m8_ms": round(m8_g, 4),
                "m8_gbps": round(bytes_fp32 / (m8_g * 1e6), 2),
                "m1_speedup_vs_numpy": round(ms_fp32_m1 / max(m1_g, 1e-9), 3),
                "m8_speedup_vs_numpy": round(ms_fp32_m8 / max(m8_g, 1e-9), 3),
                "max_abs_err_m1": round(float(np.max(np.abs(y1_g - ref1))), 6),
                "max_abs_err_m8": round(float(np.max(np.abs(y8_g - ref8))), 6),
            }
        if hasattr(ffi, "rmsnorm_f32"):
            rn_w = np.ones(cols, dtype=np.float32)
            rn_ms = _median_ms(lambda: ffi.rmsnorm_f32(x8, rn_w, 1e-6), warmup, iters)
            v32_k["nexus_rmsnorm_f32"] = {"m8_ms": round(rn_ms, 5), "dim": cols}
        if hasattr(ffi, "rope_inplace_f32"):
            rp_buf = rng.standard_normal((16, 64, 64), dtype=np.float32)
            ffi.gemm_raw_bf16(w_bf16, x1)
            rp_ms = _median_ms(lambda: ffi.rope_inplace_f32(rp_buf, pos_offset=0, theta_base=10000.0), warmup, iters)
            v32_k["nexus_rope_inplace_f32"] = {"ms": round(rp_ms, 5), "shape": [16, 64, 64]}
        if hasattr(ffi, "swiglu_act_f32"):
            sw_g = rng.standard_normal((8, cols), dtype=np.float32)
            sw_u = rng.standard_normal((8, cols), dtype=np.float32)
            sw_ms = _median_ms(lambda: ffi.swiglu_act_f32(sw_g, sw_u), warmup, iters)
            v32_k["nexus_swiglu_act_f32"] = {"m8_ms": round(sw_ms, 5), "elems": int(sw_g.size)}
        if hasattr(ffi, "crc32_ieee_update_fast"):
            crc_sz = 1 * 1024 * 1024 if quick else 4 * 1024 * 1024
            crc_buf = os.urandom(crc_sz)
            crc_ms = _median_ms(lambda: ffi.crc32_ieee_update_fast(0, crc_buf), 2, 10)
            crc_ok = int(ffi.crc32_ieee_update_fast(0, crc_buf)) == (zlib.crc32(crc_buf) & 0xFFFFFFFF)
            v32_k["nexus_crc32_ieee_update_fast"] = {
                "bytes": crc_sz,
                "ms": round(crc_ms, 4),
                "gbps": round((crc_sz / 1e9) / max(crc_ms / 1e3, 1e-9), 2),
                "matches_zlib": bool(crc_ok),
            }
        out["v32_kernels"] = v32_k
        # v36: Q4_0_4X4 zero-extra-RAM CPU microkernel + NEXUS-HEAD bridge + decode_max_m
        v36_cpu: dict[str, Any] = {"decode_max_m": int(ffi.get_decode_max_m())}
        if hasattr(ffi, "quant_repack_q4_0_to_4x4"):
            q4_bytes = int(ffi.quant_mat_bytes(ffi.NEXUS_QTYPE_Q4_0, rows, cols))
            q4x4_bytes = int(ffi.quant_mat_bytes(ffi.NEXUS_QTYPE_Q4_0_4X4, rows, cols))
            qm4_src = ffi.QuantMatrix.from_f32(w_f32, qtype=ffi.NEXUS_QTYPE_Q4_0)
            q4x4_blob = ffi.quant_repack_q4_0_to_4x4(qm4_src.data, rows, cols)
            qm4x4 = ffi.QuantMatrix(q4x4_blob, rows, cols, ffi.NEXUS_QTYPE_Q4_0_4X4)
            y1_4x4 = qm4x4.gemm(x1)
            y8_4x4 = qm4x4.gemm(x8)
            ms_q4_i1, ms_4x4_m1 = _interleaved_median_ms(lambda: qm4_src.gemm(x1), lambda: qm4x4.gemm(x1), max(6, warmup), iters)
            ms_q4_i8, ms_4x4_m8 = _interleaved_median_ms(lambda: qm4_src.gemm(x8), lambda: qm4x4.gemm(x8), max(6, warmup), iters)
            d1 = _dist_ms(lambda: qm4x4.gemm(x1), 4, iters)
            d8 = _dist_ms(lambda: qm4x4.gemm(x8), 4, iters)
            v36_cpu["Q4_0_4X4"] = {
                "m1_ms": round(ms_4x4_m1, 4),
                "m1_gbps": round(q4x4_bytes / (ms_4x4_m1 * 1e6), 2),
                "m1_q4_0_interleaved_ms": round(ms_q4_i1, 4),
                "m1_dist": d1,
                "m8_ms": round(ms_4x4_m8, 4),
                "m8_gbps": round(q4x4_bytes / (ms_4x4_m8 * 1e6), 2),
                "m8_q4_0_interleaved_ms": round(ms_q4_i8, 4),
                "m8_dist": d8,
                "extra_bytes_vs_q4_0": int(q4x4_bytes - q4_bytes),
                "cos_m1": round(_cosine(y1_4x4, ref1), 6),
                "cos_m8": round(_cosine(y8_4x4, ref8), 6),
            }
        v36_cpu["isa_flags"] = {
            "avx_vnni": bool(ffi.isa_has_avx_vnni()) if hasattr(ffi, "isa_has_avx_vnni") else False,
            "avx512_vnni": bool(ffi.isa_has_avx512_vnni()) if hasattr(ffi, "isa_has_avx512_vnni") else False,
            "i8mm": bool(ffi.isa_has_i8mm()) if hasattr(ffi, "isa_has_i8mm") else False,
            "pool_threads_v1": int(ffi.pool_num_threads_v1()) if hasattr(ffi, "pool_num_threads_v1") else 0,
        }
        if hasattr(ffi, "ggml_try_head_topk_q4_0"):
            hv = 4096 if quick else 8192
            hd = 512 if quick else 1024
            hw_q = rng.standard_normal((hv, hd), dtype=np.float32) * 0.03
            hqm = ffi.QuantMatrix.from_f32(hw_q, qtype=ffi.NEXUS_QTYPE_Q4_0)
            hx_q = rng.standard_normal((1, hd), dtype=np.float32)
            rc_qa, ids_qa, sc_qa, st_qa = ffi.ggml_try_head_topk_q4_0(hqm.data, hv, hd, hx_q, 16)
            if rc_qa == 1 and st_qa is not None:
                qa_ms = _median_ms(lambda: ffi.ggml_try_head_topk_q4_0(hqm.data, hv, hd, hx_q, 16), warmup, iters)
                v36_cpu["nexus_head_topk_q4_0_fast_a"] = {
                    "shape": [hv, hd],
                    "m1_ms": round(qa_ms, 4),
                    "pruned_pct": round(st_qa["pruned_pct"], 2),
                    "survivors": int(st_qa["survivors"]),
                }
        if hasattr(ffi, "ggml_try_head_topk_bf16x"):
            hv = 4096 if quick else 8192
            hd = 512 if quick else 1024
            hw = _fp32_to_bf16_u16(rng.standard_normal((hv, hd), dtype=np.float32) * 0.03)
            hmat = ffi.NexusMatrix.from_bf16_u16(hw, mode=ffi.NEXUS_MODE_X12, compute_row_res_l2=True)
            hx = rng.standard_normal((1, hd), dtype=np.float32)
            rc_h, ids_h, sc_h, st_h = ffi.ggml_try_head_topk_bf16x(hmat, hx, 16)
            if rc_h == 1 and st_h is not None:
                h_ms = _median_ms(lambda: ffi.ggml_try_head_topk_bf16x(hmat, hx, 16), warmup, iters)
                v36_cpu["nexus_head_topk_bf16x"] = {
                    "shape": [hv, hd],
                    "m1_ms": round(h_ms, 4),
                    "pruned_pct": round(st_h["pruned_pct"], 2),
                    "survivors": int(st_h["survivors"]),
                }
        v39_cpu: dict[str, Any] = {
            "pool_idle_spin_us_v1": int(ffi.pool_get_idle_spin_us_v1()) if hasattr(ffi, "pool_get_idle_spin_us_v1") else 0,
            "pool_decode_threads_v2": int(ffi.pool_decode_threads_v2()) if hasattr(ffi, "pool_decode_threads_v2") else 0,
        }
        if hasattr(ffi, "q4_0_4x4_gate_up_swiglu_f32") and hasattr(ffi, "quant_repack_q4_0_to_4x4_inplace"):
            fh, fi = (1024, 2048) if quick else (2048, 4096)
            wg_f = rng.standard_normal((fi, fh), dtype=np.float32) * 0.03
            wu_f = rng.standard_normal((fi, fh), dtype=np.float32) * 0.03
            qg_s = ffi.QuantMatrix.from_f32(wg_f, qtype=ffi.NEXUS_QTYPE_Q4_0)
            qu_s = ffi.QuantMatrix.from_f32(wu_f, qtype=ffi.NEXUS_QTYPE_Q4_0)
            g_4x4 = ffi.quant_repack_q4_0_to_4x4(qg_s.data, fi, fh)
            u_4x4 = ffi.quant_repack_q4_0_to_4x4(qu_s.data, fi, fh)
            qm_g4 = ffi.QuantMatrix(g_4x4, fi, fh, ffi.NEXUS_QTYPE_Q4_0_4X4)
            qm_u4 = ffi.QuantMatrix(u_4x4, fi, fh, ffi.NEXUS_QTYPE_Q4_0_4X4)
            rep_buf = bytearray(qg_s.data)

            def _rt_inp() -> None:
                ffi.quant_repack_q4_0_to_4x4_inplace(rep_buf, fi, fh)
                ffi.quant_unpack_4x4_to_q4_0_inplace(rep_buf, fi, fh)

            rp_ms = _median_ms(_rt_inp, 2, 6) / 2.0
            v39_cpu["q4_0_4x4_inplace_repack_mb_s"] = round((len(rep_buf) / (1024.0 ** 2)) / max(rp_ms / 1000.0, 1e-9), 2)
            ffn_v39: dict[str, Any] = {"shape": [fh, fi]}
            for m_f in (1, 8):
                xf = rng.standard_normal((m_f, fh), dtype=np.float32)

                def _sep_ffn(_x=xf) -> np.ndarray:
                    g = qm_g4.gemm(_x)
                    u = qm_u4.gemm(_x)
                    return (g / (1.0 + np.exp(-np.clip(g, -30.0, 30.0)))) * u

                def _fus_ffn(_x=xf) -> np.ndarray:
                    return ffi.q4_0_4x4_gate_up_swiglu_f32(g_4x4, u_4x4, fi, fh, _x, fast_silu=True)

                s_ms, f_ms = _interleaved_median_ms(_sep_ffn, _fus_ffn, warmup, iters)
                ffn_v39[f"m{m_f}"] = {"separate_ms": round(s_ms, 4), "fused_fast_ms": round(f_ms, 4), "speedup": round(s_ms / max(f_ms, 1e-9), 3)}
            v39_cpu["q4_0_4x4_gate_up_swiglu"] = ffn_v39
            nq_v, nkv_v = fh, fh // 4
            qq_s = ffi.QuantMatrix.from_f32(rng.standard_normal((nq_v, fh), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            qk_s = ffi.QuantMatrix.from_f32(rng.standard_normal((nkv_v, fh), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            qv_s = ffi.QuantMatrix.from_f32(rng.standard_normal((nkv_v, fh), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            q4 = ffi.quant_repack_q4_0_to_4x4(qq_s.data, nq_v, fh)
            k4 = ffi.quant_repack_q4_0_to_4x4(qk_s.data, nkv_v, fh)
            v4 = ffi.quant_repack_q4_0_to_4x4(qv_s.data, nkv_v, fh)
            qmq4 = ffi.QuantMatrix(q4, nq_v, fh, ffi.NEXUS_QTYPE_Q4_0_4X4)
            qmk4 = ffi.QuantMatrix(k4, nkv_v, fh, ffi.NEXUS_QTYPE_Q4_0_4X4)
            qmv4 = ffi.QuantMatrix(v4, nkv_v, fh, ffi.NEXUS_QTYPE_Q4_0_4X4)
            qkv_v39: dict[str, Any] = {"shape": [nq_v, nkv_v, nkv_v, fh]}
            for m_f in (1, 8):
                xf = rng.standard_normal((m_f, fh), dtype=np.float32)

                def _sep_qkv(_x=xf):
                    return qmq4.gemm(_x), qmk4.gemm(_x), qmv4.gemm(_x)

                def _fus_qkv(_x=xf):
                    return ffi.q4_0_4x4_qkv_f32(q4, nq_v, k4, nkv_v, v4, nkv_v, fh, _x)

                sq_ms, fq_ms = _interleaved_median_ms(_sep_qkv, _fus_qkv, warmup, iters)
                qkv_v39[f"m{m_f}"] = {"separate_ms": round(sq_ms, 4), "fused_ms": round(fq_ms, 4), "speedup": round(sq_ms / max(fq_ms, 1e-9), 3)}
            v39_cpu["q4_0_4x4_qkv"] = qkv_v39
        if hasattr(ffi, "q4_head_index_build_4x4_v2") and hasattr(ffi, "head_q4_0_4x4_certified_topk_v2"):
            hv = 4096 if quick else 8192
            hd = 512 if quick else 1024
            hw_f = rng.standard_normal((hv, hd), dtype=np.float32) * 0.03
            hq4 = ffi.QuantMatrix.from_f32(hw_f, qtype=ffi.NEXUS_QTYPE_Q4_0)
            h4x4 = ffi.quant_repack_q4_0_to_4x4(hq4.data, hv, hd)
            hx = np.full((1, hd), 0.01, dtype=np.float32)
            hx[:, :64] = rng.standard_normal((1, 64), dtype=np.float32) * 3.0
            idx_h = ffi.q4_head_index_build_4x4_v2(
                h4x4, hv, hd, low_rank_r=32,
                mode_flags=ffi.NEXUS_Q4_HEAD_MODE_ORTHO | ffi.NEXUS_Q4_HEAD_MODE_OUTLIER_GROUPS,
            )
            if idx_h:
                try:
                    _, _, st_h2 = ffi.head_q4_0_4x4_certified_topk_v2(h4x4, hv, hd, hx, topk=16, index_handle=idx_h)
                    h2_ms = _median_ms(lambda: ffi.head_q4_0_4x4_certified_topk_v2(h4x4, hv, hd, hx, topk=16, index_handle=idx_h), warmup, iters)
                    v39_cpu["head_q4_0_4x4_v2_hybrid"] = {
                        "shape": [hv, hd],
                        "m1_ms": round(h2_ms, 4),
                        "pruned_pct": round(st_h2["pruned_pct"], 2),
                        "survivors": int(st_h2["survivors"]),
                    }
                finally:
                    ffi.q4_head_index_free(idx_h)
        v40_cpu: dict[str, Any] = {}
        if hasattr(ffi, "q4_0_4x4_ffn_full_f32") and hasattr(ffi, "q4_0_4x4_gate_up_swiglu_f32"):
            fh_f = 512 if quick else 1024
            fi_f = 1024 if quick else 2048
            wg_ff = ffi.QuantMatrix.from_f32(rng.standard_normal((fi_f, fh_f), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            wu_ff = ffi.QuantMatrix.from_f32(rng.standard_normal((fi_f, fh_f), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            wd_ff = ffi.QuantMatrix.from_f32(rng.standard_normal((fh_f, fi_f), dtype=np.float32) * 0.03, qtype=ffi.NEXUS_QTYPE_Q4_0)
            wg4 = ffi.quant_repack_q4_0_to_4x4(wg_ff.data, fi_f, fh_f)
            wu4 = ffi.quant_repack_q4_0_to_4x4(wu_ff.data, fi_f, fh_f)
            wd4 = ffi.quant_repack_q4_0_to_4x4(wd_ff.data, fh_f, fi_f)
            qm_wd4 = ffi.QuantMatrix(wd4, fh_f, fi_f, ffi.NEXUS_QTYPE_Q4_0_4X4)
            ffn_full_res: dict[str, Any] = {}
            for m_f in ((1,) if quick else (1, 8)):
                xf = rng.standard_normal((m_f, fh_f), dtype=np.float32)
                def _two(_x=xf):
                    hm = ffi.q4_0_4x4_gate_up_swiglu_f32(wg4, wu4, fi_f, fh_f, _x, fast_silu=True)
                    return qm_wd4.gemm(hm)
                def _full(_x=xf):
                    return ffi.q4_0_4x4_ffn_full_f32(wg4, wu4, wd4, fi_f, fh_f, _x, act_flags=ffi.NEXUS_FFN_ACT_FAST_SILU)
                t_two, t_full = _interleaved_median_ms(_two, _full, warmup, iters)
                ffn_full_res[f"m{m_f}"] = {"two_step_ms": round(t_two, 4), "full_fused_ms": round(t_full, 4), "speedup": round(t_two / max(t_full, 1e-9), 3)}
            v40_cpu["q4_0_4x4_ffn_full"] = ffn_full_res
        out["v40_chronos"] = v40_cpu
        out["v39_eclipse"] = v39_cpu
        out["v36_hyperion"] = v36_cpu
        out["status"] = "ok"
    except Exception as exc:
        out["status"] = "skipped"
        out["reason"] = f"{exc.__class__.__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------
# Bench 2: OpenCL 2.0 GPU + DPM Warm Pulse + Pareto OMNI-SPLIT split=auto
# ---------------------------------------------------------------------------


def bench_02_opencl_gpu(quick: bool) -> dict[str, Any]:
    try:
        from nexus import native_ffi as ffi

        if not ffi.cloud_available:
            return {"status": "skipped", "reason": "cloud_available is False"}

        # GPU DPM warm pulse so discrete GPU is out of idle P-state before timing.
        dpm_warm_ms = _gpu_dpm_warm_pulse(ffi, duration_s=0.15 if quick else 0.30)

        shapes = [(1024, 1024)] if quick else [(2048, 2048), (4096, 4096)]
        batches = (1, 8) if quick else (1, 8, 32)
        warmup, iters = (3, 5) if quick else (4, 12)
        split_warmup = max(10, warmup)
        rng = np.random.default_rng(2)
        res_shapes: dict[str, Any] = {}
        gpu_info: dict[str, Any] = {}

        for rows, cols in shapes:
            key = f"{rows}x{cols}"
            w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.03
            w_bf16 = _fp32_to_bf16_u16(w_f32)
            xs = {m: rng.standard_normal((m, cols), dtype=np.float32) for m in batches}
            refs = {m: xs[m] @ w_f32.T for m in batches}
            entry: dict[str, Any] = {"shape": [rows, cols], "kernels": {}, "cpu_native": {}}

            if ffi.native_available:
                nm_cpu = ffi.NexusMatrix.from_bf16_u16(w_bf16, mode=ffi.NEXUS_MODE_X12)
                cpu_bf: dict[str, Any] = {}
                for m in batches:
                    ms_cb = _median_ms(lambda _m=m: nm_cpu.gemm(xs[_m]), warmup, iters)
                    cpu_bf[f"m{m}_ms"] = round(ms_cb, 4)
                    cpu_bf[f"m{m}_gbps"] = round((rows * cols * 1.5) / (ms_cb * 1e6), 2)
                entry["cpu_native"]["BF16-X12"] = cpu_bf

                qm4_cpu = ffi.QuantMatrix.from_f32(w_f32, qtype=ffi.NEXUS_QTYPE_Q4_0)
                cpu_q4: dict[str, Any] = {}
                for m in batches:
                    ms_cq = _median_ms(lambda _m=m: qm4_cpu.gemm(xs[_m]), warmup, iters)
                    cpu_q4[f"m{m}_ms"] = round(ms_cq, 4)
                    cpu_q4[f"m{m}_gbps"] = round((rows * cols * (18.0 / 32.0)) / (ms_cq * 1e6), 2)
                entry["cpu_native"]["Q4_0"] = cpu_q4
            else:
                qm4_cpu = None

            handle = ffi.NexusCloudHandle("gpu://opencl:0")
            try:
                if not gpu_info:
                    gpu_info = handle.gpu_info()
                    if hasattr(handle, "get_device_count"):
                        gpu_info["enumerated_devices"] = int(handle.get_device_count())
                    if hasattr(handle, "get_max_spill"):
                        gpu_info["max_private_mem_spill"] = int(handle.get_max_spill())
                vram_before_bf = int(handle.gpu_info().get("vram_used_mb", 0))
                tid_bf = handle.put_tensor_bf16(w_bf16, tensor_id=101)
                vram_after_bf = int(handle.gpu_info().get("vram_used_mb", 0))
                bf_bytes = rows * cols * 1.5
                bf_entry: dict[str, Any] = {}
                for m in batches:
                    y_bf = handle.linear_f32(tid_bf, xs[m], rows, cols)
                    ms = _median_ms(lambda _m=m: handle.linear_f32(tid_bf, xs[_m], rows, cols), warmup, iters)
                    bf_entry[f"m{m}_ms"] = round(ms, 4)
                    bf_entry[f"m{m}_gbps"] = round(bf_bytes / (ms * 1e6), 2)
                    bf_entry[f"cos_m{m}"] = round(_cosine(y_bf, refs[m]), 6)
                if 8 in batches:
                    bf_entry["m8_amortization_vs_8xm1"] = round((8.0 * bf_entry["m1_ms"]) / max(bf_entry["m8_ms"], 1e-9), 3)
                bf_entry["vram_delta_mb"] = int(max(0, vram_after_bf - vram_before_bf))
                bf_entry["vram_bytes_per_weight_est"] = round((bf_entry["vram_delta_mb"] * 1024.0 * 1024.0) / float(rows * cols), 3)
                entry["kernels"]["BF16-X12"] = bf_entry

                if handle.supports_quant and hasattr(handle, "linear_quant_bf16io"):
                    for label_io, qt_io in [("Q4_0_BF16IO", ffi.NEXUS_QTYPE_Q4_0), ("Q8_0_BF16IO", ffi.NEXUS_QTYPE_Q8_0)]:
                        qm_io = ffi.QuantMatrix.from_f32(w_f32, qtype=qt_io)
                        tid_io = handle.put_tensor_quant(qt_io, qm_io.data, rows, cols)
                        io_ent: dict[str, Any] = {}
                        for m_io in (1, 8):
                            if m_io not in batches:
                                continue
                            x_io = _fp32_to_bf16_u16(xs[m_io])
                            y_io = _bf16_u16_to_fp32(handle.linear_quant_bf16io(tid_io, qt_io, x_io, rows, cols))
                            ms_io = _median_ms(lambda _m=m_io, _t=tid_io, _q=qt_io, _xb=x_io: handle.linear_quant_bf16io(_t, _q, _xb, rows, cols), warmup, iters)
                            io_ent[f"m{m_io}_ms"] = round(ms_io, 4)
                            io_ent[f"cos_m{m_io}"] = round(_cosine(y_io, refs[m_io]), 6)
                        entry["kernels"][label_io] = io_ent
                if handle.supports_quant:
                    for label, qtype, bpw in [
                        ("SoA_Q4_0", ffi.NEXUS_QTYPE_Q4_0, 18.0 / 32.0),
                        ("SoA_Q8_0", ffi.NEXUS_QTYPE_Q8_0, 34.0 / 32.0),
                    ]:
                        qm = ffi.QuantMatrix.from_f32(w_f32, qtype=qtype)
                        tid_q = handle.put_tensor_quant(qtype, qm.data, rows, cols)
                        q_bytes = rows * cols * bpw
                        q_entry: dict[str, Any] = {}
                        for m in batches:
                            y_q = handle.linear_quant_f32(tid_q, qtype, xs[m], rows, cols)
                            ms_q = _median_ms(
                                lambda _m=m, _t=tid_q, _qt=qtype: handle.linear_quant_f32(_t, _qt, xs[_m], rows, cols),
                                warmup,
                                iters,
                            )
                            q_entry[f"m{m}_ms"] = round(ms_q, 4)
                            q_entry[f"m{m}_gbps"] = round(q_bytes / (ms_q * 1e6), 2)
                            q_entry[f"m{m}_speedup_vs_bf16_x12"] = round(bf_entry[f"m{m}_ms"] / max(ms_q, 1e-9), 3)
                            q_entry[f"cos_m{m}"] = round(_cosine(y_q, refs[m]), 6)
                        if 8 in batches:
                            q_entry["m8_amortization_vs_8xm1"] = round((8.0 * q_entry["m1_ms"]) / max(q_entry["m8_ms"], 1e-9), 3)
                        entry["kernels"][label] = q_entry
            finally:
                handle.close()

            time.sleep(0.02)
            if hasattr(ffi, "pool_park_v1"):
                ffi.pool_park_v1()
            split_h = ffi.NexusCloudHandle(f"gpu://opencl:0?split=auto,cpu://avx2:{max(1, ffi.get_num_threads())}")
            try:
                tid_s_bf = split_h.put_tensor_bf16(w_bf16, tensor_id=201)
                sp_bf: dict[str, Any] = {"tiers": f"gpu://opencl:0?split=auto,cpu://avx2:{max(1, ffi.get_num_threads())}", "format": "BF16-X12"}
                for m in batches:
                    y_sb = split_h.linear_f32(tid_s_bf, xs[m], rows, cols)
                    ms_s = _median_ms(lambda _m=m: split_h.linear_f32(tid_s_bf, xs[_m], rows, cols), split_warmup, iters)
                    sp_bf[f"m{m}_ms"] = round(ms_s, 4)
                    sp_bf[f"m{m}_gbps"] = round((rows * cols * 1.5) / (ms_s * 1e6), 2)
                    sp_bf[f"cos_m{m}"] = round(_cosine(y_sb, refs[m]), 6)
                    gpu_ms = entry["kernels"]["BF16-X12"][f"m{m}_ms"]
                    cpu_ms = entry["cpu_native"].get("BF16-X12", {}).get(f"m{m}_ms")
                    best_ms = min(cpu_ms, gpu_ms) if cpu_ms is not None else gpu_ms
                    sp_bf[f"m{m}_min_single_tier_ms"] = round(best_ms, 4)
                    sp_bf[f"m{m}_pareto_ratio"] = round(ms_s / max(best_ms, 1e-9), 3)
                entry["omni_split_bf16_x12"] = sp_bf

                if hasattr(split_h, "put_tensor_omni_quant"):
                    q4_bytes = rows * cols * (18.0 / 32.0)
                    qm4 = qm4_cpu if qm4_cpu is not None else ffi.QuantMatrix.from_f32(w_f32, qtype=ffi.NEXUS_QTYPE_Q4_0)
                    tid_s_q4 = split_h.put_tensor_omni_quant(ffi.NEXUS_QTYPE_Q4_0, qm4.data, rows, cols)
                    sp_q4: dict[str, Any] = {"tiers": f"gpu://opencl:0?split=auto,cpu://avx2:{max(1, ffi.get_num_threads())}", "format": "Q4_0"}
                    for m in batches:
                        y_sq = split_h.linear_quant_f32(tid_s_q4, ffi.NEXUS_QTYPE_Q4_0, xs[m], rows, cols)
                        ms_sq = _median_ms(
                            lambda _m=m: split_h.linear_quant_f32(tid_s_q4, ffi.NEXUS_QTYPE_Q4_0, xs[_m], rows, cols),
                            split_warmup,
                            iters,
                        )
                        sp_q4[f"m{m}_ms"] = round(ms_sq, 4)
                        sp_q4[f"m{m}_gbps"] = round(q4_bytes / (ms_sq * 1e6), 2)
                        sp_q4[f"cos_m{m}"] = round(_cosine(y_sq, refs[m]), 6)
                        gpu_q_ms = entry["kernels"].get("SoA_Q4_0", {}).get(f"m{m}_ms")
                        cpu_q_ms = entry["cpu_native"].get("Q4_0", {}).get(f"m{m}_ms")
                        cands = [v for v in (cpu_q_ms, gpu_q_ms) if v is not None]
                        if cands:
                            best_q = min(cands)
                            sp_q4[f"m{m}_min_single_tier_ms"] = round(best_q, 4)
                            sp_q4[f"m{m}_pareto_ratio"] = round(ms_sq / max(best_q, 1e-9), 3)
                    entry["omni_split_q4_0"] = sp_q4
                else:
                    entry["omni_split_q4_0"] = {"status": "skipped", "reason": "put_tensor_omni_quant not exported"}
            finally:
                split_h.close()

            res_shapes[key] = entry

        return {"status": "ok", "dpm_warm_pulse_ms": dpm_warm_ms, "gpu_info": gpu_info, "shapes": res_shapes}
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Bench 3: Gate-First Early-Exit Dynamic Sparse FFN (SpinPool warmup + interleaved A/B)
# ---------------------------------------------------------------------------


def bench_03_sparse_ffn(quick: bool) -> dict[str, Any]:
    hidden, inter = (512, 2048) if quick else (1024, 4096)
    batches = (1, 4)
    warmup, iters = (3, 5) if quick else (6, 12)
    rng = np.random.default_rng(3)
    w_gate = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
    w_up = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
    w_down_cols = np.ascontiguousarray(rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03)

    try:
        from nexus import native_ffi as ffi

        if not ffi.native_available:
            return {"status": "skipped", "reason": "native_available is False"}

        fn_f32 = getattr(ffi, "sparse_ffn_f32_v2", ffi.sparse_ffn_f32)
        fn_q4 = getattr(ffi, "sparse_ffn_q4_0_v2", ffi.sparse_ffn_q4_0)
        qg = ffi.QuantMatrix.from_f32(w_gate, ffi.NEXUS_QTYPE_Q4_0).data
        qu = ffi.QuantMatrix.from_f32(w_up, ffi.NEXUS_QTYPE_Q4_0).data
        qd = ffi.QuantMatrix.from_f32(w_down_cols, ffi.NEXUS_QTYPE_Q4_0).data
        tau_sp = 0.08

        # SpinPool warmup before timed sparse FFN runs.
        x_warm = rng.standard_normal((4, hidden), dtype=np.float32)
        for _ in range(6):
            fn_f32(w_gate, w_up, w_down_cols, x_warm, tau=0.0)
            fn_q4(qg, qu, qd, hidden, inter, x_warm, tau=tau_sp)

        out_batches: dict[str, Any] = {}
        for bm in batches:
            x = rng.standard_normal((bm, hidden), dtype=np.float32)
            x[rng.random((bm, hidden)) < 0.80] *= 0.02

            y_d, act_d = fn_f32(w_gate, w_up, w_down_cols, x, tau=0.0)
            y_s, act_s = fn_f32(w_gate, w_up, w_down_cols, x, tau=tau_sp)
            ms_d, ms_s = _interleaved_median_ms(
                lambda _x=x: fn_f32(w_gate, w_up, w_down_cols, _x, tau=0.0),
                lambda _x=x: fn_f32(w_gate, w_up, w_down_cols, _x, tau=tau_sp),
                warmup,
                iters,
            )

            yq_d, qact_d = fn_q4(qg, qu, qd, hidden, inter, x, tau=0.0)
            yq_s, qact_s = fn_q4(qg, qu, qd, hidden, inter, x, tau=tau_sp)
            ms_qd, ms_qs = _interleaved_median_ms(
                lambda _x=x: fn_q4(qg, qu, qd, hidden, inter, _x, tau=0.0),
                lambda _x=x: fn_q4(qg, qu, qd, hidden, inter, _x, tau=tau_sp),
                warmup,
                iters,
            )

            out_batches[f"m{bm}"] = {
                "fp32": {
                    "tau": tau_sp,
                    "dense_ms": round(ms_d, 4),
                    "sparse_ms": round(ms_s, 4),
                    "speedup": round(ms_d / max(ms_s, 1e-9), 3),
                    "active_neurons": int(act_s),
                    "total_neurons": int(act_d),
                    "sparsity_pct": round((1.0 - float(act_s) / max(float(act_d), 1.0)) * 100.0, 2),
                    "cos_vs_dense": round(_cosine(y_s, y_d), 6),
                },
                "q4_0": {
                    "tau": tau_sp,
                    "dense_ms": round(ms_qd, 4),
                    "sparse_ms": round(ms_qs, 4),
                    "speedup": round(ms_qd / max(ms_qs, 1e-9), 3),
                    "active_neurons": int(qact_s),
                    "total_neurons": int(qact_d),
                    "sparsity_pct": round((1.0 - float(qact_s) / max(float(qact_d), 1.0)) * 100.0, 2),
                    "cos_vs_dense": round(_cosine(yq_s, yq_d), 6),
                },
            }

        v40_s3: dict[str, Any] = {}
        if hasattr(ffi, "sparse_ffn_f32_v3"):
            up_n = np.linalg.norm(w_up, axis=1).astype(np.float32)
            dn_n = np.linalg.norm(w_down_cols, axis=1).astype(np.float32)
            x4 = rng.standard_normal((4, hidden), dtype=np.float32)
            x4[rng.random((4, hidden)) < 0.80] *= 0.02
            y_d4, _ = fn_f32(w_gate, w_up, w_down_cols, x4, tau=0.0)
            y_v3, gp_v3, act_v3 = ffi.sparse_ffn_f32_v3(
                w_gate, w_up, w_down_cols, x4,
                up_row_norms=up_n, down_col_norms=dn_n,
                gate_shadow_q=qg, gate_shadow_qtype=ffi.NEXUS_QTYPE_Q4_0,
                tau_gate=tau_sp, tau_out=tau_sp, flags=ffi.NEXUS_FFN_SPARSE_CLUSTER_TOKENS,
            )
            ms_d4, ms_v3 = _interleaved_median_ms(
                lambda: fn_f32(w_gate, w_up, w_down_cols, x4, tau=0.0),
                lambda: ffi.sparse_ffn_f32_v3(
                    w_gate, w_up, w_down_cols, x4,
                    up_row_norms=up_n, down_col_norms=dn_n,
                    gate_shadow_q=qg, gate_shadow_qtype=ffi.NEXUS_QTYPE_Q4_0,
                    tau_gate=tau_sp, tau_out=tau_sp, flags=ffi.NEXUS_FFN_SPARSE_CLUSTER_TOKENS,
                ),
                warmup, iters,
            )
            v40_s3["m4_shadow_q4_cluster"] = {
                "dense_ms": round(ms_d4, 4),
                "sparse_v3_ms": round(ms_v3, 4),
                "speedup": round(ms_d4 / max(ms_v3, 1e-9), 3),
                "gate_passed": int(gp_v3),
                "active_neurons": int(act_v3),
                "total_neurons": int(4 * inter),
                "cos_vs_dense": round(_cosine(y_v3, y_d4), 6),
            }
        return {
            "status": "ok",
            "v40_chronos": v40_s3,
            "shape": [hidden, inter],
            "timing_method": "interleaved_median_ms",
            "spinpool_warmed": True,
            "kernel_v2_active": bool(hasattr(ffi, "sparse_ffn_q4_0_v2")),
            "batches": out_batches,
        }
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Bench 4: Zero-Draft KL == 0 Speculative Linear & Adaptive Tree Engine
# ---------------------------------------------------------------------------


def bench_04_spec_engine(quick: bool) -> dict[str, Any]:
    try:
        from nexus.spec_engine import NexusSpecEngine
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    n_new = 32 if quick else 64
    delay_s = 0.0015 if quick else 0.002
    vocab = 128
    streams = {
        "structured_code": [10, 20, 30, 40, 50, 60, 70, 80] * 4,
        "mixed_stream": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 9, 10, 1, 2, 3, 4, 5, 6, 11, 12],
    }

    results: dict[str, Any] = {"status": "ok", "streams": {}}
    for name, base_stream in streams.items():
        cycle = base_stream[:8] if name == "structured_code" else base_stream[:10]
        prompt = list(base_stream)

        def _oracle(seq: list[int], _cyc: list[int] = cycle) -> int:
            last = seq[-1]
            return _cyc[(_cyc.index(last) + 1) % len(_cyc)] if last in _cyc else _cyc[0]

        verify_calls = 0

        def _batch_logits_fn(prefix: list[int], draft: list[int], _orc: Any = _oracle) -> np.ndarray:
            nonlocal verify_calls
            verify_calls += 1
            time.sleep(delay_s)
            rows: list[np.ndarray] = []
            cur = list(prefix)
            for tok in draft:
                nxt = _orc(cur)
                row = np.full(vocab, -10.0, dtype=np.float32)
                row[nxt] = 10.0
                rows.append(row)
                cur.append(tok)
            nxt = _orc(cur)
            row = np.full(vocab, -10.0, dtype=np.float32)
            row[nxt] = 10.0
            rows.append(row)
            return np.stack(rows, axis=0)

        t0 = time.perf_counter()
        ref_seq = list(prompt)
        for _ in range(n_new):
            ref_seq.append(int(np.argmax(_batch_logits_fn(ref_seq, [])[0])))
        ar_ms = (time.perf_counter() - t0) * 1000.0
        expected = ref_seq[len(prompt) :]

        verify_calls = 0
        engine = NexusSpecEngine(max_draft=8, adaptive_horizon=True)
        t1 = time.perf_counter()
        got, st = engine.generate_tokens(
            _batch_logits_fn, prompt, n_new, max_draft=8, temperature=0.0, return_stats=True
        )
        spec_ms = (time.perf_counter() - t1) * 1000.0

        exact = sum(1 for a, b in zip(got, expected) if a == b)
        tpv = float(st.get("tokens_per_verify", n_new / max(verify_calls, 1)))
        results["streams"][name] = {
            "ar_m1_ms": round(ar_ms, 2),
            "spec_ms": round(spec_ms, 2),
            "speedup": round(ar_ms / max(spec_ms, 1e-9), 3),
            "tokens_per_verify": round(tpv, 3),
            "acceptance_rate": round(float(st.get("acceptance_rate", 0.0)), 4),
            "exact_match_rate": round(exact / max(n_new, 1), 4),
            "kl_mode": st.get("kl_mode", "exact_kl_zero"),
        }

        if name == "structured_code":
            tree_calls = 0

            def _tree_logits_fn(prefix: list[int], tree: Any, _orc: Any = _oracle) -> np.ndarray:
                nonlocal tree_calls
                tree_calls += 1
                time.sleep(delay_s)
                rows = np.full((tree.num_nodes, vocab), -10.0, dtype=np.float32)
                node_seqs: list[list[int]] = [list(prefix)]
                for nid in range(1, tree.num_nodes):
                    par = int(tree.parents[nid])
                    node_seqs.append(node_seqs[par] + [int(tree.token_ids[nid])])
                for nid in range(tree.num_nodes):
                    rows[nid, _orc(node_seqs[nid])] = 10.0
                return rows

            tree_eng = NexusSpecEngine(max_draft=8, adaptive_horizon=True)
            t2 = time.perf_counter()
            got_tree, st_tree = tree_eng.generate_tree(
                _tree_logits_fn,
                prompt,
                n_new,
                max_nodes=12,
                max_depth=8,
                temperature=0.0,
                return_stats=True,
            )
            tree_ms = (time.perf_counter() - t2) * 1000.0
            exact_tree = sum(1 for a, b in zip(got_tree, expected) if a == b)
            results["streams"]["adaptive_tree"] = {
                "source_stream": "structured_code",
                "ar_m1_ms": round(ar_ms, 2),
                "spec_ms": round(tree_ms, 2),
                "speedup": round(ar_ms / max(tree_ms, 1e-9), 3),
                "tokens_per_verify": round(float(st_tree.get("tokens_per_verify", n_new / max(tree_calls, 1))), 3),
                "acceptance_rate": round(float(st_tree.get("acceptance_rate", 0.0)), 4),
                "exact_match_rate": round(exact_tree / max(n_new, 1), 4),
                "verify_calls": int(tree_calls),
                "kl_mode": st_tree.get("kl_mode", "exact_kl_zero_tree"),
            }
    try:
        from nexus import native_ffi as ffi
        from nexus.core.sam_drafter import SuffixAutomatonDrafter

        sam_toks = ([10, 20, 30, 40, 50, 60, 70, 80] * (64 if quick else 512))
        py_sam = SuffixAutomatonDrafter(max_tokens=131072, _force_python=True) if False else None
        if ffi.native_available and hasattr(ffi, "sam_create"):
            t_py0 = time.perf_counter()
            s_py = SuffixAutomatonDrafter(max_tokens=131072)
            orig_use = getattr(s_py, "_native", None)
            if orig_use:
                # Explicitly time native SAM extend_batch + propose_with_period
                t_n0 = time.perf_counter()
                h_sam = ffi.sam_create(131072)
                ffi.sam_extend_batch(h_sam, sam_toks)
                for _ in range(200):
                    ffi.sam_propose_with_period(h_sam, None, max_len=32, min_match=1, is_live_tail=True)
                ffi.sam_free(h_sam)
                results["native_sam_ms"] = round((time.perf_counter() - t_n0) * 1000.0, 4)
                results["native_sam_active"] = True
            else:
                results["native_sam_active"] = False
            results["sam_tokens_tested"] = len(sam_toks)
        if ffi.native_available and hasattr(ffi, "spec_build_tree") and hasattr(ffi, "spec_verify_tree_exact_f32"):
            h_st = ffi.sam_create(256)
            if h_st:
                try:
                    seq_st = [10, 11, 12, 13, 14, 15, 16, 17] * 4
                    ffi.sam_extend_batch(h_st, seq_st)
                    ffi.spec_jacobi_record(h_st, seq_st[:8], max_win=16)
                    ffi.spec_ngram_record(h_st, seq_st)
                    tb0 = ffi.spec_build_tree(h_st, 11, is_live_tail=True, max_nodes=16, max_depth=8, head_topk_ids=[12, 22], head_topk_probs=[0.7, 0.3])
                    lg_st = np.zeros((int(tb0.num_nodes), 128), dtype=np.float32) if tb0 else np.zeros((1, 128), dtype=np.float32)

                    def _run_native_tree() -> None:
                        tb = ffi.spec_build_tree(h_st, 11, is_live_tail=True, max_nodes=16, max_depth=8, head_topk_ids=[12, 22], head_topk_probs=[0.7, 0.3])
                        if tb is not None:
                            ffi.spec_verify_tree_exact_f32(tb, lg_st[: int(tb.num_nodes)], temperature=0.0, rng_seed=0)

                    results["native_spec_tree_us"] = round(_median_ms(_run_native_tree, 5, 50) * 1000.0, 2)
                finally:
                    ffi.sam_free(h_st)
    except Exception as exc:
        results["native_sam_error"] = f"{exc.__class__.__name__}: {exc}"
    return results


# ---------------------------------------------------------------------------
# Bench 5: Video/Image Diffusion 12L DiT
# ---------------------------------------------------------------------------


def bench_05_diffusion_dit(quick: bool) -> dict[str, Any]:
    try:
        from nexus import native_ffi as _ffi_park
        _ffi_park.pool_park_v1()
    except Exception:
        pass
    try:
        import torch
        import torch.nn as nn
        from nexus.diffusion import NexusDiffusionAccelerator
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    dim = 256 if quick else 512
    n_tok = 64 if quick else 256
    n_steps = 20
    torch.manual_seed(5)
    blocks = nn.ModuleList(
        [nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in range(12)]
    ).eval()
    x0 = torch.randn(1, n_tok, dim)
    step_vecs = [torch.sin(torch.linspace(0, 3.14, dim) * (1.0 + 0.04 * s)).unsqueeze(0) for s in range(n_steps)]

    def _run_blocks(inp: torch.Tensor) -> torch.Tensor:
        h = inp
        for blk in blocks:
            h = h + 0.05 * blk(h)
        return h

    with torch.no_grad():
        x_base = x0.clone()
        t0 = time.perf_counter()
        for s in range(n_steps):
            h_in = x_base + 0.02 * step_vecs[s].unsqueeze(1)
            h_out = _run_blocks(h_in)
            x_base = x_base + 0.05 * (h_out - x_base)
        base_ms = (time.perf_counter() - t0) * 1000.0

    accel = NexusDiffusionAccelerator(
        method="taylor_teacache",
        order=2,
        cache_interval=4,
        warmup_steps=2,
        rel_l1_thresh=0.15,
        fb_thresh=0.08,
    )
    with torch.no_grad():
        x_acc = x0.clone()
        t1 = time.perf_counter()
        for s in range(n_steps):
            h_in = x_acc + 0.02 * step_vecs[s].unsqueeze(1)
            h_out = accel.step(s, h_in, _run_blocks, mod_input=h_in)
            x_acc = x_acc + 0.05 * (h_out - x_acc)
        acc_ms = (time.perf_counter() - t1) * 1000.0

    ast = accel.stats()
    base_np = x_base.numpy().astype(np.float64)
    acc_np = x_acc.numpy().astype(np.float64)
    diff = acc_np - base_np
    max_abs_err = float(np.max(np.abs(diff)))
    rel_l2_err = float(np.linalg.norm(diff) / max(float(np.linalg.norm(base_np)), 1e-12))

    st3d_info: dict[str, Any] = {}
    try:
        from nexus.diffusion import SpatioTemporalCache3D, SpatioTemporalConfig
        st_cfg = SpatioTemporalConfig(tile_t=2, tile_h=4, tile_w=4, store_bf16=True, order=2, refresh_interval=4)
        st_cache = SpatioTemporalCache3D(st_cfg)
        v_z = torch.randn(1, 16, 4, 8, 8)
        st_cache.update("s0", 0, v_z)
        st_cache.update("s0", 1, v_z + 0.002 * torch.randn_like(v_z))
        t_st0 = time.perf_counter()
        for _ in range(10):
            v_fc = st_cache.forecast("s0", 2)
        st3d_ms = ((time.perf_counter() - t_st0) * 1000.0) / 10.0
        st3d_info = {
            "forecast_ms": round(st3d_ms, 4),
            "cache_bytes_bf16": int(st_cache.cache_bytes()),
            "raw_fp32_bytes": int(v_z.numel() * 4),
            "cos_vs_base": round(_cosine(v_fc.numpy(), v_z.numpy()), 6),
        }
    except Exception as exc:
        st3d_info = {"status": "skipped", "reason": str(exc)}

    st3d_5d: dict[str, Any] = {}
    try:
        from nexus.diffusion import SpatioTemporalConfig
        # Realistic small 5D Video-DiT residual block (Conv3d + SiLU + Conv3d) with smooth step drift.
        cfg5 = SpatioTemporalConfig(tile_t=2, tile_h=4, tile_w=4, store_bf16=True, order=2, refresh_interval=3, warmup_steps=2)
        acc5 = NexusDiffusionAccelerator(method="spatiotemporal_3d", spatiotemporal_cfg=cfg5)
        vz0 = torch.randn(1, 32, 4, 8, 8)
        vdit_blk = torch.nn.Sequential(
            torch.nn.Conv3d(32, 32, kernel_size=3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv3d(32, 32, kernel_size=3, padding=1),
        ).eval()
        with torch.no_grad():
            for p_ in vdit_blk.parameters():
                p_.mul_(0.05)

            def _vdit_fn(z: torch.Tensor) -> torch.Tensor:
                return z + 0.01 * vdit_blk(z)

            def _run_5d_base() -> torch.Tensor:
                z = vz0.clone()
                for _ in range(8):
                    z = _vdit_fn(z)
                return z

            def _run_5d_st() -> torch.Tensor:
                acc5.reset()
                z = vz0.clone()
                for s in range(8):
                    z = acc5.step(s, z, forward_fn=_vdit_fn, cache_key="vd5")
                return z

            zb5 = _run_5d_base()
            zs5 = _run_5d_st()
            b5_ms = _median_ms(_run_5d_base, 1 if quick else 2, 3 if quick else 5)
            s5_ms = _median_ms(_run_5d_st, 1 if quick else 2, 3 if quick else 5)
        sc = acc5.spatiotemporal_cache
        n_knots = len(next(iter(sc._knots.values()))) if sc and sc._knots else 0
        raw_fp32_knots = int(n_knots * vz0.numel() * 4)
        total_cbytes = int(sc.cache_bytes()) if sc else 0
        st3d_5d = {
            "baseline_ms": round(b5_ms, 4),
            "st3d_ms": round(s5_ms, 4),
            "speedup": round(b5_ms / max(s5_ms, 1e-9), 3),
            "num_knots": int(n_knots),
            "bytes_per_knot_bf16": int(vz0.numel() * 2),
            "total_cache_bytes": total_cbytes,
            "raw_fp32_knots_bytes": raw_fp32_knots,
            "bf16_memory_savings_ratio": round(raw_fp32_knots / max(total_cbytes, 1), 3),
            "cos_vs_base": round(_cosine(zs5.numpy(), zb5.numpy()), 6),
        }
    except Exception as exc:
        st3d_5d = {"status": "skipped", "reason": str(exc)}
    return {
        "status": "ok",
        "spatiotemporal_cache_3d": st3d_info,
        "v40_video_dit_5d_st3d": st3d_5d,
        "layers": 12,
        "dim": dim,
        "tokens": n_tok,
        "steps": n_steps,
        "full_steps": int(ast.get("full_steps", 0)),
        "forecast_steps": int(ast.get("forecast_steps", 0)),
        "baseline_ms": round(base_ms, 2),
        "accelerated_ms": round(acc_ms, 2),
        "speedup": round(base_ms / max(acc_ms, 1e-9), 3),
        "latent_cosine": round(_cosine(acc_np, base_np), 6),
        "max_abs_err": round(max_abs_err, 6),
        "rel_l2_err": round(rel_l2_err, 6),
    }


# ---------------------------------------------------------------------------
# Bench 6: Vision / VLM (interleaved A/B pairs + FastV N=576 keep_ratio=0.25)
# ---------------------------------------------------------------------------


def bench_06_vision_vlm(quick: bool) -> dict[str, Any]:
    try:
        from nexus import native_ffi as _ffi_park
        _ffi_park.pool_park_v1()
    except Exception:
        pass
    try:
        import torch
        import torch.nn as nn
        from nexus.vision import (
            fastv_prune_tokens,
            temporal_dedup_frames,
            tome_bipartite_merge,
            visionzip_compress,
        )
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    dim = 192 if quick else 384
    n_large = 196 if quick else 576
    n_small = 196
    warmup, iters = (2, 5) if quick else (4, 15)
    torch.manual_seed(6)

    class _VitEncoderBlock(nn.Module):
        def __init__(self, d: int, n_heads: int = 6) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
            self.ln2 = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, need_weights=False)
            x = x + a
            return x + self.ffn(self.ln2(x))

    vit_block = nn.Sequential(*[_VitEncoderBlock(dim, n_heads=6) for _ in range(4)]).eval()
    x_large = torch.randn(1, n_large, dim)
    attn_large = torch.rand(1, n_large)

    results: dict[str, Any] = {"status": "ok", "warmup": warmup, "iters": iters, "methods": {}}
    with torch.no_grad():
        vz_tok, vz_info = visionzip_compress(
            x_large, attn_scores=attn_large, dominant_ratio=0.18, contextual_tokens=16
        )
        vz_n = int(vz_info["kept_tokens"])
        vz_base_ms, vz_acc_ms = _interleaved_median_ms(
            lambda: vit_block(x_large),
            lambda: vit_block(
                visionzip_compress(x_large, attn_scores=attn_large, dominant_ratio=0.18, contextual_tokens=16)[0]
            ),
            warmup,
            iters,
        )
        results["methods"]["VisionZip"] = {
            "tokens_in": n_large,
            "tokens_out": vz_n,
            "token_reduction_pct": round((1.0 - vz_n / n_large) * 100.0, 2),
            "baseline_ms": round(vz_base_ms, 3),
            "accel_ms": round(vz_acc_ms, 3),
            "speedup": round(vz_base_ms / max(vz_acc_ms, 1e-9), 3),
        }

        tm_tok, _ = tome_bipartite_merge(x_large, r=n_large // 3)
        tm_n = int(tm_tok.shape[-2])
        tm_base_ms, tm_acc_ms = _interleaved_median_ms(
            lambda: vit_block(x_large),
            lambda: vit_block(tome_bipartite_merge(x_large, r=n_large // 3)[0]),
            warmup,
            iters,
        )
        results["methods"]["Bipartite_ToMe"] = {
            "tokens_in": n_large,
            "tokens_out": tm_n,
            "token_reduction_pct": round((1.0 - tm_n / n_large) * 100.0, 2),
            "baseline_ms": round(tm_base_ms, 3),
            "accel_ms": round(tm_acc_ms, 3),
            "speedup": round(tm_base_ms / max(tm_acc_ms, 1e-9), 3),
        }

        fv_tok, _ = fastv_prune_tokens(x_large, attn_large, keep_ratio=0.25)
        fv_n = int(fv_tok.shape[-2])
        fv_base_ms, fv_acc_ms = _interleaved_median_ms(
            lambda: vit_block(x_large),
            lambda: vit_block(fastv_prune_tokens(x_large, attn_large, keep_ratio=0.25)[0]),
            warmup,
            iters,
        )
        results["methods"]["FastV"] = {
            "tokens_in": n_large,
            "tokens_out": fv_n,
            "keep_ratio": 0.25,
            "token_reduction_pct": round((1.0 - fv_n / n_large) * 100.0, 2),
            "baseline_ms": round(fv_base_ms, 3),
            "accel_ms": round(fv_acc_ms, 3),
            "speedup": round(fv_base_ms / max(fv_acc_ms, 1e-9), 3),
        }

        base_v = torch.randn(1, n_small, dim)
        frames = base_v.repeat(16, 1, 1) + 1e-3 * torch.randn(16, n_small, dim)
        for t in range(1, 16):
            if t % 8 != 0:
                frames[t, : n_small // 8, :] = torch.randn(n_small // 8, dim)
        packed_tok, _meta, _td_stats = temporal_dedup_frames(frames, cos_thresh=0.92, keyframe_interval=8)
        vid_base_ms, vid_acc_ms = _interleaved_median_ms(
            lambda: vit_block(frames),
            lambda: vit_block(temporal_dedup_frames(frames, cos_thresh=0.92, keyframe_interval=8)[0]),
            warmup,
            iters,
        )
        tok_in = 16 * n_small
        tok_out = int(packed_tok.shape[0])
        results["methods"]["Temporal_Video_Dedup"] = {
            "frames_in": 16,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "token_reduction_pct": round((1.0 - tok_out / tok_in) * 100.0, 2),
            "baseline_ms": round(vid_base_ms, 3),
            "accel_ms": round(vid_acc_ms, 3),
            "speedup": round(vid_base_ms / max(vid_acc_ms, 1e-9), 3),
        }

        try:
            from nexus.vision import tome_hierarchical_merge

            htm_out, htm_rem = tome_hierarchical_merge(x_large, total_r=n_large // 2, stages=2)
            htm_n = int(htm_out.shape[-2])
            htm_base_ms, htm_acc_ms = _interleaved_median_ms(
                lambda: vit_block(x_large),
                lambda: vit_block(tome_hierarchical_merge(x_large, total_r=n_large // 2, stages=2)[0]),
                warmup,
                iters,
            )
            results["methods"]["hierarchical_tome"] = {
                "tokens_in": n_large,
                "tokens_out": htm_n,
                "tokens_removed": int(htm_rem),
                "token_reduction_pct": round((1.0 - htm_n / n_large) * 100.0, 2),
                "baseline_ms": round(htm_base_ms, 3),
                "accel_ms": round(htm_acc_ms, 3),
                "speedup": round(htm_base_ms / max(htm_acc_ms, 1e-9), 3),
            }
        except Exception as exc:
            results["methods"]["hierarchical_tome"] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

        try:
            from nexus.vision import pack_video_windows

            win_out, valid_len = pack_video_windows(packed_tok, max_window=n_small)
            win_tok_out = int(win_out.shape[0] * win_out.shape[1])
            vw_base_ms, vw_acc_ms = _interleaved_median_ms(
                lambda: vit_block(frames),
                lambda: vit_block(pack_video_windows(packed_tok, max_window=n_small)[0]),
                warmup,
                iters,
            )
            results["methods"]["video_dedup_windowed"] = {
                "frames_in": 16,
                "max_window": n_small,
                "tokens_in": tok_in,
                "tokens_valid": int(valid_len),
                "tokens_out": win_tok_out,
                "num_windows": int(win_out.shape[0]),
                "token_reduction_pct": round((1.0 - win_tok_out / tok_in) * 100.0, 2),
                "baseline_ms": round(vw_base_ms, 3),
                "accel_ms": round(vw_acc_ms, 3),
                "speedup": round(vw_base_ms / max(vw_acc_ms, 1e-9), 3),
            }
        except Exception as exc:
            results["methods"]["video_dedup_windowed"] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    return results


# ---------------------------------------------------------------------------
# Bench 7: Native C++20 SIMD 32K KV Attention (FP32, BF16-Exact, FWHT-Q4, GQA)
# ---------------------------------------------------------------------------


def bench_07_kv_turbo_32k(quick: bool) -> dict[str, Any]:
    seq_len = 4096 if quick else 32768
    head_dim = 128
    page_size = 64
    num_pages = seq_len // page_size
    inv_sqrt_d = 1.0 / float(np.sqrt(head_dim))
    eps_mass = 1e-3
    rng = np.random.default_rng(7)

    k_iid = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    v_iid = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    q_unit = rng.standard_normal((head_dim,), dtype=np.float32)
    q_unit = q_unit / np.linalg.norm(q_unit)

    q_hat = q_unit
    q_tf = q_hat * float(np.sqrt(head_dim))
    centers = rng.standard_normal((num_pages, head_dim), dtype=np.float32) * 0.20
    centers[0] = q_hat * 16.5
    centers[num_pages // 2] = q_hat * 15.0
    k_tf = (
        centers[:, None, :] + rng.standard_normal((num_pages, page_size, head_dim), dtype=np.float32) * 0.15
    ).reshape(seq_len, head_dim)
    v_tf = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25

    def _run_regime(label: str, q_vec: np.ndarray, k_mat: np.ndarray, v_mat: np.ndarray) -> dict[str, Any]:
        def _np_exact() -> np.ndarray:
            sc = (k_mat @ q_vec) * inv_sqrt_d
            sc -= np.max(sc)
            p = np.exp(sc)
            p /= np.sum(p)
            return p @ v_mat

        o_exact = _np_exact()
        exact_ms = _median_ms(_np_exact, 2, 10)
        v_max = float(np.max(np.abs(v_mat)))
        err_bound = 2.0 * eps_mass * v_max

        rec: dict[str, Any] = {
            "regime": label,
            "q_norm": round(float(np.linalg.norm(q_vec)), 3),
            "eps_mass": eps_mass,
            "error_bound_2eps_vmax": round(err_bound, 6),
            "numpy_fp32_exact_ms": round(exact_ms, 4),
        }

        try:
            from nexus import native_ffi as ffi

            if not ffi.native_available:
                rec["native_status"] = "skipped_no_native_dll"
                return rec

            k_pages = k_mat.reshape(num_pages, page_size, head_dim)
            v_pages = v_mat.reshape(num_pages, page_size, head_dim)
            k_means = np.mean(k_pages, axis=1).astype(np.float32)
            radii = np.max(np.linalg.norm(k_pages - k_means[:, None, :], axis=2), axis=1).astype(np.float32)
            k_min = np.min(k_pages, axis=1).astype(np.float32)
            k_max = np.max(k_pages, axis=1).astype(np.float32)
            page_lens = np.full(num_pages, page_size, dtype=np.uint32)

            def _cpp_fp32() -> tuple[np.ndarray, int]:
                return ffi.kv_paged_attn_certified_f32(
                    q_vec, k_pages, v_pages, k_means, radii, k_min, k_max, page_lens,
                    eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d,
                )

            o_c32, kept_32 = _cpp_fp32()
            c32_ms = _median_ms(_cpp_fp32, 2, 10)
            rec["cpp_flash_paged_fp32"] = {
                "latency_ms": round(c32_ms, 4),
                "speedup_vs_numpy": round(exact_ms / max(c32_ms, 1e-9), 3),
                "pages_kept": int(kept_32),
                "pages_total": num_pages,
                "pruned_pct": round((1.0 - float(kept_32) / num_pages) * 100.0, 2),
                "max_abs_err": round(float(np.max(np.abs(o_c32 - o_exact))), 6),
                "cos_vs_exact": round(_cosine(o_c32, o_exact), 6),
            }

            if hasattr(ffi, "kv_paged_attn_bf16_f32"):
                k_bf16 = ffi.f32_to_bf16_u16(k_pages)
                v_bf16 = ffi.f32_to_bf16_u16(v_pages)
                k_bf_ref = ffi.bf16_u16_to_f32(k_bf16).reshape(seq_len, head_dim)
                v_bf_ref = ffi.bf16_u16_to_f32(v_bf16).reshape(seq_len, head_dim)
                sc_b = (k_bf_ref @ q_vec) * inv_sqrt_d
                sc_b -= np.max(sc_b)
                p_b = np.exp(sc_b)
                p_b /= np.sum(p_b)
                o_bf_ref = p_b @ v_bf_ref
                pt = np.arange(num_pages, dtype=np.uint32)

                def _cpp_bf16() -> tuple[np.ndarray, int]:
                    return ffi.kv_paged_attn_bf16_f32(
                        q_vec, k_bf16, v_bf16, k_means, radii, k_min, k_max, page_lens,
                        page_table=pt, eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d,
                    )

                o_bf, kept_bf = _cpp_bf16()
                bf_ms = _median_ms(_cpp_bf16, 2, 10)
                rec["cpp_flash_paged_bf16"] = {
                    "latency_ms": round(bf_ms, 4),
                    "speedup_vs_numpy": round(exact_ms / max(bf_ms, 1e-9), 3),
                    "pages_kept": int(kept_bf),
                    "pages_total": num_pages,
                    "pruned_pct": round((1.0 - float(kept_bf) / num_pages) * 100.0, 2),
                    "max_abs_err_vs_bf16_ref": round(float(np.max(np.abs(o_bf - o_bf_ref))), 6),
                    "cos_vs_bf16_ref": round(_cosine(o_bf, o_bf_ref), 6),
                }
            else:
                rec["cpp_flash_paged_bf16"] = {"status": "skipped", "reason": "kv_paged_attn_bf16_f32 not exported"}

            enc_pages = [ffi.kv_quant_page_q4_f32(k_pages[p], v_pages[p]) for p in range(num_pages)]
            k_q4 = np.stack([ep["k_q4"] for ep in enc_pages], axis=0)
            k_sc = np.stack([ep["k_scales"] for ep in enc_pages], axis=0)
            v_q4 = np.stack([ep["v_q4"] for ep in enc_pages], axis=0)
            v_sc = np.stack([ep["v_scales"] for ep in enc_pages], axis=0)
            r_quant = np.array([float(ep["r_quant"]) for ep in enc_pages], dtype=np.float32)
            r_eff = radii + r_quant

            def _cpp_fwht() -> tuple[np.ndarray, int]:
                return ffi.kv_paged_attn_certified_quant_f32(
                    q_vec, k_q4, k_sc, v_q4, v_sc, k_means, r_eff, k_min, k_max, page_lens,
                    kv_mode=0, is_fwht=True, eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d,
                )

            o_fq4, kept_fq4 = _cpp_fwht()
            fq4_ms = _median_ms(_cpp_fwht, 2, 10)
            rec["cpp_flash_paged_fwht_q4"] = {
                "latency_ms": round(fq4_ms, 4),
                "speedup_vs_numpy": round(exact_ms / max(fq4_ms, 1e-9), 3),
                "pages_kept": int(kept_fq4),
                "pages_total": num_pages,
                "pruned_pct": round((1.0 - float(kept_fq4) / num_pages) * 100.0, 2),
                "max_abs_err": round(float(np.max(np.abs(o_fq4 - o_exact))), 6),
                "cos_vs_exact": round(_cosine(o_fq4, o_exact), 6),
            }
        except Exception as exc:
            rec["native_error"] = f"{exc.__class__.__name__}: {exc}"
        return rec

    out: dict[str, Any] = {
        "status": "ok",
        "seq_len": seq_len,
        "head_dim": head_dim,
        "page_size": page_size,
        "fp16_mb": round((k_iid.size + v_iid.size) * 2.0 / (1024.0 ** 2), 3),
        "iid_uniform_worst_case": _run_regime("iid_uniform_worst_case", q_unit, k_iid, v_iid),
        "realistic_transformer_scale": _run_regime("realistic_transformer_scale", q_tf, k_tf, v_tf),
    }

    try:
        from nexus import native_ffi as ffi

        if ffi.native_available and hasattr(ffi, "kv_paged_attn_multihead_f32"):
            nq, nkv, qt = 8, 2, 2
            mp = 64 if quick else 128
            pt = np.arange(mp, dtype=np.uint32)
            pl = np.full(mp, page_size, dtype=np.uint32)
            q_mh = rng.standard_normal((nq, qt, head_dim), dtype=np.float32) * 0.5
            k_mh = rng.standard_normal((nkv, mp, page_size, head_dim), dtype=np.float32) * 0.2
            v_mh = rng.standard_normal((nkv, mp, page_size, head_dim), dtype=np.float32) * 0.25
            k_mh[:, 0] = q_hat[None, :] * 16.0
            mh_means = np.mean(k_mh, axis=2).astype(np.float32)
            mh_rad = np.max(np.linalg.norm(k_mh - mh_means[:, :, None, :], axis=-1), axis=2).astype(np.float32)
            mh_min = np.min(k_mh, axis=2).astype(np.float32)
            mh_max = np.max(k_mh, axis=2).astype(np.float32)

            k_mh_bf = ffi.f32_to_bf16_u16(k_mh)
            v_mh_bf = ffi.f32_to_bf16_u16(v_mh)
            bf_mh_ms = _median_ms(
                lambda: ffi.kv_paged_attn_multihead_f32(
                    q_mh, k_mh_bf, v_mh_bf, mh_means, mh_rad, mh_min, mh_max, pl,
                    page_table=pt, mode="bf16", eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d,
                ),
                2,
                8,
            )
            kq4 = np.empty((nkv, mp, page_size, head_dim // 2), dtype=np.uint8)
            ksc = np.empty((nkv, mp, page_size, head_dim // 32), dtype=np.float16)
            vq4 = np.empty_like(kq4)
            vsc = np.empty_like(ksc)
            for hkv in range(nkv):
                for p in range(mp):
                    ep = ffi.kv_quant_page_q4_f32(k_mh[hkv, p], v_mh[hkv, p])
                    kq4[hkv, p] = ep["k_q4"]
                    ksc[hkv, p] = ep["k_scales"]
                    vq4[hkv, p] = ep["v_q4"]
                    vsc[hkv, p] = ep["v_scales"]
            q4_mh_ms = _median_ms(
                lambda: ffi.kv_paged_attn_multihead_f32(
                    q_mh, kq4, vq4, mh_means, mh_rad, mh_min, mh_max, pl,
                    k_scales=ksc, v_scales=vsc, page_table=pt, mode="fwht_q4",
                    eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d,
                ),
                2,
                8,
            )
            out["cpp_multihead_gqa_8to2_bf16"] = {
                "num_q_heads": nq,
                "num_kv_heads": nkv,
                "q_tokens": qt,
                "pages": mp,
                "latency_ms": round(bf_mh_ms, 4),
            }
            out["cpp_multihead_gqa_8to2_fwht_q4"] = {
                "num_q_heads": nq,
                "num_kv_heads": nkv,
                "q_tokens": qt,
                "pages": mp,
                "latency_ms": round(q4_mh_ms, 4),
            }
        else:
            out["cpp_multihead_gqa_8to2_bf16"] = {"status": "skipped", "reason": "kv_paged_attn_multihead_f32 not exported"}
            out["cpp_multihead_gqa_8to2_fwht_q4"] = {"status": "skipped", "reason": "kv_paged_attn_multihead_f32 not exported"}
    except Exception as exc:
        out["multihead_error"] = f"{exc.__class__.__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------
# Bench 8: Nexter NXAR v5, Delta-BP, RAW_BYPASS, EntropyProbe, Radix & Rank9
# ---------------------------------------------------------------------------


def bench_08_nexter_storage_and_algos(quick: bool) -> dict[str, Any]:
    n_bf16 = 256_000 if quick else 1_048_576
    n_sort = 200_000 if quick else 1_000_000
    n_queries = 200_000 if quick else 1_000_000
    rng = np.random.default_rng(8)

    res: dict[str, Any] = {"status": "ok"}
    try:
        from nexus import native_ffi as ffi
        from nexus.nexter import BitmapRankSelect, EntropyGate, LSDRadixSorter, NxarVault

        if not ffi.native_available:
            return {"status": "skipped", "reason": "native_available is False"}

        w_bf16 = _fp32_to_bf16_u16(rng.standard_normal(n_bf16, dtype=np.float32) * 0.04)
        raw_mb = w_bf16.nbytes / (1024.0 ** 2)
        blob = ffi.rans_lohi_encode_bf16(w_bf16)
        dec = np.asarray(ffi.rans_lohi_decode_bf16(blob, n_bf16), dtype=np.uint16)
        flips = int(np.count_nonzero(dec.ravel() != w_bf16.ravel()))
        enc_ms = _median_ms(lambda: ffi.rans_lohi_encode_bf16(w_bf16), 3, 7)
        dec_ms = _median_ms(lambda: ffi.rans_lohi_decode_bf16(blob, n_bf16), 3, 7)
        dec_dst = np.empty(n_bf16, dtype=np.uint16)
        dec_out_ms = _median_ms(lambda: ffi.rans_lohi_decode_bf16(blob, n_bf16, out=dec_dst), 3, 7)
        dec_ex_mt_ms = _median_ms(
            lambda: ffi.rans_lohi_decode_bf16_ex(blob, dec_dst, verify_crc=True, single_thread=False), 3, 7
        )
        dec_st_ms = _median_ms(
            lambda: ffi.rans_lohi_decode_bf16_ex(blob, dec_dst, verify_crc=False, single_thread=True), 3, 7
        )
        if hasattr(ffi, "rans_lohi_encode_bf16_ex"):
            enc_v8_ex_buf = np.empty(n_bf16 * 2 + 4096, dtype=np.uint8)
            flags_fh = ffi.NEXUS_NXAR_ENC_FORCE_V8 | ffi.NEXUS_NXAR_ENC_FAST_HIST
            n_fh = ffi.rans_lohi_encode_bf16_ex(w_bf16, flags=flags_fh, out=enc_v8_ex_buf)
            if isinstance(n_fh, int) and n_fh >= 29:
                enc_fh_ms = _median_ms(lambda: ffi.rans_lohi_encode_bf16_ex(w_bf16, flags=flags_fh, out=enc_v8_ex_buf), 3, 7)
                res["nxar_v8_fast_hist_ex"] = {
                    "elements": n_bf16,
                    "compressed_mb": round(n_fh / (1024.0 ** 2), 3),
                    "bpw": round((n_fh * 8.0) / n_bf16, 3),
                    "encode_out_mb_s": round(raw_mb / max(enc_fh_ms / 1000.0, 1e-9), 2),
                    "header_byte12_hex": f"0x{enc_v8_ex_buf[12]:02x}",
                }
        res["nxar_v3_gaussian_bf16"] = {
            "elements": n_bf16,
            "raw_mb": round(raw_mb, 3),
            "compressed_mb": round(len(blob) / (1024.0 ** 2), 3),
            "bpw": round((len(blob) * 8.0) / n_bf16, 3),
            "encode_mb_s": round(raw_mb / max(enc_ms / 1000.0, 1e-9), 2),
            "decode_mb_s": round(raw_mb / max(dec_ms / 1000.0, 1e-9), 2),
            "decode_out_mb_s": round(raw_mb / max(dec_out_ms / 1000.0, 1e-9), 2),
            "decode_ex_mt_mb_s": round(raw_mb / max(dec_ex_mt_ms / 1000.0, 1e-9), 2),
            "decode_ex_st_nocrc_mb_s": round(raw_mb / max(dec_st_ms / 1000.0, 1e-9), 2),
            "header_byte12_hex": f"0x{blob[12]:02x}" if len(blob) > 12 else None,
            "nxar_v4_flag": bool(len(blob) > 12 and (blob[12] & 0xC0) == 0xC0),
            "nxar_v5_flag": bool(len(blob) > 12 and (blob[12] & 0xF0) == 0xF0),
            "nxar_v6_flag": bool(len(blob) > 12 and (blob[12] & 0xFC) == 0xF4),
            "nxar_v7_flag": bool(len(blob) > 12 and (blob[12] & 0xFC) == 0xF8),
            "nxar_v8_flag": bool(len(blob) > 12 and (blob[12] & 0xFC) == 0xFC),
            "decode_out_dist": _dist_ms(lambda: ffi.rans_lohi_decode_bf16(blob, n_bf16, out=dec_dst), 3, 7),
            "bit_flips": flips,
        }

        prev_v7_env = os.environ.get("NEXUS_NXAR_PREFER_V7")
        try:
            os.environ["NEXUS_NXAR_PREFER_V7"] = "1"
            blob_v7 = ffi.rans_lohi_encode_bf16(w_bf16)
            dec_v7 = np.asarray(ffi.rans_lohi_decode_bf16(blob_v7, n_bf16, out=dec_dst), dtype=np.uint16)
            flips_v7 = int(np.count_nonzero(dec_v7.ravel() != w_bf16.ravel()))
            enc_v7_ms = _median_ms(lambda: ffi.rans_lohi_encode_bf16(w_bf16), 3, 7)
            dec_v7_out_ms = _median_ms(lambda: ffi.rans_lohi_decode_bf16(blob_v7, n_bf16, out=dec_dst), 3, 7)
            res["nxar_v7_tans10_portable"] = {
                "elements": n_bf16,
                "compressed_mb": round(len(blob_v7) / (1024.0 ** 2), 3),
                "bpw": round((len(blob_v7) * 8.0) / n_bf16, 3),
                "encode_mb_s": round(raw_mb / max(enc_v7_ms / 1000.0, 1e-9), 2),
                "decode_out_mb_s": round(raw_mb / max(dec_v7_out_ms / 1000.0, 1e-9), 2),
                "header_byte12_hex": f"0x{blob_v7[12]:02x}" if len(blob_v7) > 12 else None,
                "nxar_v7_flag": bool(len(blob_v7) > 12 and (blob_v7[12] & 0xFC) == 0xF8),
                "decode_out_dist": _dist_ms(lambda: ffi.rans_lohi_decode_bf16(blob_v7, n_bf16, out=dec_dst), 3, 7),
                "bit_flips": flips_v7,
            }
        finally:
            if prev_v7_env is None:
                os.environ.pop("NEXUS_NXAR_PREFER_V7", None)
            else:
                os.environ["NEXUS_NXAR_PREFER_V7"] = prev_v7_env

        prev_v8_env = os.environ.get("NEXUS_NXAR_PREFER_V8")
        prev_v7_env2 = os.environ.get("NEXUS_NXAR_PREFER_V7")
        try:
            os.environ["NEXUS_NXAR_PREFER_V7"] = "0"
            os.environ["NEXUS_NXAR_PREFER_V8"] = "1"
            blob_v8 = ffi.rans_lohi_encode_bf16(w_bf16)
            enc_v8_buf = np.empty(n_bf16 * 2 + 1024, dtype=np.uint8)
            enc_v8_out_ms = _median_ms(lambda: ffi.rans_lohi_encode_bf16(w_bf16, out=enc_v8_buf), 3, 7)
            dec_v8 = np.asarray(ffi.rans_lohi_decode_bf16(blob_v8, n_bf16, out=dec_dst), dtype=np.uint16)
            flips_v8 = int(np.count_nonzero(dec_v8.ravel() != w_bf16.ravel()))
            enc_v8_ms = _median_ms(lambda: ffi.rans_lohi_encode_bf16(w_bf16), 3, 7)
            dec_v8_dist = _dist_ms(lambda: ffi.rans_lohi_decode_bf16(blob_v8, n_bf16, out=dec_dst), 4, 9)
            res["nxar_v8_tans10_8lane"] = {
                "elements": n_bf16,
                "compressed_mb": round(len(blob_v8) / (1024.0 ** 2), 3),
                "bpw": round((len(blob_v8) * 8.0) / n_bf16, 3),
                "encode_mb_s": round(raw_mb / max(enc_v8_ms / 1000.0, 1e-9), 2),
                "encode_out_mb_s": round(raw_mb / max(enc_v8_out_ms / 1000.0, 1e-9), 2),
                "decode_out_mb_s": round(raw_mb / max(dec_v8_dist["p50"] / 1000.0, 1e-9), 2),
                "decode_out_peak_mb_s": round(raw_mb / max(dec_v8_dist["min"] / 1000.0, 1e-9), 2),
                "decode_out_dist": dec_v8_dist,
                "header_byte12_hex": f"0x{blob_v8[12]:02x}" if len(blob_v8) > 12 else None,
                "nxar_v8_flag": bool(len(blob_v8) > 12 and (blob_v8[12] & 0xFC) == 0xFC),
                "bit_flips": flips_v8,
            }
        finally:
            if prev_v8_env is None:
                os.environ.pop("NEXUS_NXAR_PREFER_V8", None)
            else:
                os.environ["NEXUS_NXAR_PREFER_V8"] = prev_v8_env
            if prev_v7_env2 is None:
                os.environ.pop("NEXUS_NXAR_PREFER_V7", None)
            else:
                os.environ["NEXUS_NXAR_PREFER_V7"] = prev_v7_env2

        if hasattr(ffi, "delta_bp_encode_bf16_ex"):
            seq_db_ex = 128 if quick else 256
            kc_e = np.empty((2, seq_db_ex, 128), dtype=np.float32)
            vc_e = np.empty_like(kc_e)
            kc_e[:, 0, :] = rng.standard_normal((2, 128), dtype=np.float32) * 0.15
            vc_e[:, 0, :] = rng.standard_normal((2, 128), dtype=np.float32) * 0.15
            for t in range(1, seq_db_ex):
                kc_e[:, t, :] = 0.985 * kc_e[:, t - 1, :] + rng.standard_normal((2, 128), dtype=np.float32) * 0.005
                vc_e[:, t, :] = 0.985 * vc_e[:, t - 1, :] + rng.standard_normal((2, 128), dtype=np.float32) * 0.005
            ku_e, vu_e = _fp32_to_bf16_u16(kc_e), _fp32_to_bf16_u16(vc_e)
            pm_e = ffi.NEXUS_DB_PRED_MASK_P3 | ffi.NEXUS_DB_PRED_MASK_P4
            db_ex = ffi.delta_bp_encode_bf16_ex(ku_e, vu_e, 2, seq_db_ex, 128, pred_mask=pm_e)
            if db_ex:
                dbe_ms = _median_ms(lambda: ffi.delta_bp_encode_bf16_ex(ku_e, vu_e, 2, seq_db_ex, 128, pred_mask=pm_e), 3, 7)
                dbd_ms = _median_ms(lambda: ffi.delta_bp_decode_bf16_ex(db_ex, 2, seq_db_ex, 128, split_kv=True, verify_crc=True), 3, 7)
                raw_e = ku_e.nbytes + vu_e.nbytes
                res["delta_bp_ex_p3p4"] = {
                    "raw_bytes": int(raw_e),
                    "compressed_bytes": len(db_ex),
                    "ratio": round(raw_e / max(len(db_ex), 1), 4),
                    "encode_mb_s": round((raw_e / (1024.0 ** 2)) / max(dbe_ms / 1000.0, 1e-9), 2),
                    "decode_mb_s": round((raw_e / (1024.0 ** 2)) / max(dbd_ms / 1000.0, 1e-9), 2),
                }
        # v40 NXAR v9 (0xFE) single-pass encode + DELTA_BP_EX pred_id=5 SIMD
        if hasattr(ffi, "NEXUS_NXAR_ENC_FORCE_V9") and hasattr(ffi, "rans_lohi_encode_bf16_ex"):
            v9_out_buf = np.empty(n_bf16 * 2 + 4096, dtype=np.uint8)
            v9_dec_buf = np.empty(n_bf16, dtype=np.uint16)
            v9_sz = ffi.rans_lohi_encode_bf16_ex(
                w_bf16, flags=ffi.NEXUS_NXAR_ENC_FORCE_V9 | ffi.NEXUS_NXAR_ENC_FAST_HIST, out=v9_out_buf
            )
            if isinstance(v9_sz, int) and v9_sz > 12:
                v9_blob = v9_out_buf[:v9_sz].tobytes()
                v9_dec = ffi.rans_lohi_decode_bf16_ex(v9_blob, v9_dec_buf, verify_crc=True)
                v9_flips = int(np.count_nonzero(v9_dec_buf != w_bf16)) if v9_dec is not None else -1
                v9_enc_ms = _median_ms(
                    lambda: ffi.rans_lohi_encode_bf16_ex(
                        w_bf16, flags=ffi.NEXUS_NXAR_ENC_FORCE_V9 | ffi.NEXUS_NXAR_ENC_FAST_HIST, out=v9_out_buf
                    ),
                    3, 7,
                )
                v9_dec_ms = _median_ms(
                    lambda: ffi.rans_lohi_decode_bf16_ex(v9_blob, v9_dec_buf, verify_crc=True),
                    3, 7,
                )
                raw_mb_v9 = (n_bf16 * 2) / (1024.0 ** 2)
                res["nxar_v9_single_pass"] = {
                    "header_tag_hex": hex(int(v9_blob[12])),
                    "compressed_bytes": int(v9_sz),
                    "compression_ratio": round((n_bf16 * 2) / max(v9_sz, 1), 4),
                    "encode_out_mb_s": round(raw_mb_v9 / max(v9_enc_ms / 1000.0, 1e-9), 2),
                    "decode_out_mb_s": round(raw_mb_v9 / max(v9_dec_ms / 1000.0, 1e-9), 2),
                    "bit_flips": v9_flips,
                }
        if hasattr(ffi, "NEXUS_DB_PRED_MASK_P5") and hasattr(ffi, "delta_bp_encode_bf16_ex"):
            seq_p5 = 128 if quick else 256
            kv_p5 = np.empty((2, seq_p5, 128), dtype=np.float32)
            kv_p5[:, 0, :] = rng.standard_normal((2, 128), dtype=np.float32) * 0.15
            for t in range(1, seq_p5):
                kv_p5[:, t, :] = 0.985 * kv_p5[:, t - 1, :] + rng.standard_normal((2, 128), dtype=np.float32) * 0.005
            k5_u16 = _fp32_to_bf16_u16(kv_p5)
            v5_u16 = _fp32_to_bf16_u16(kv_p5 * 0.85)
            p5_out = np.empty(k5_u16.nbytes * 2 + 4096, dtype=np.uint8)
            p5_ok = np.empty_like(k5_u16)
            p5_ov = np.empty_like(v5_u16)
            p5_sz = ffi.delta_bp_encode_bf16_ex(k5_u16, v5_u16, 2, seq_p5, 128, pred_mask=ffi.NEXUS_DB_PRED_MASK_P5, out=p5_out)
            if isinstance(p5_sz, int) and p5_sz > 0:
                p5_blob = p5_out[:p5_sz].tobytes()
                p5_d = ffi.delta_bp_decode_bf16_ex(p5_blob, 2, seq_p5, 128, split_kv=True, verify_crc=True, out_k=p5_ok, out_v=p5_ov)
                p5_flips = (
                    int(np.count_nonzero(p5_ok != k5_u16)) + int(np.count_nonzero(p5_ov != v5_u16))
                    if p5_d is not None else -1
                )
                p5_enc_ms = _median_ms(
                    lambda: ffi.delta_bp_encode_bf16_ex(k5_u16, v5_u16, 2, seq_p5, 128, pred_mask=ffi.NEXUS_DB_PRED_MASK_P5, out=p5_out),
                    3, 7,
                )
                p5_dec_ms = _median_ms(
                    lambda: ffi.delta_bp_decode_bf16_ex(p5_blob, 2, seq_p5, 128, split_kv=True, verify_crc=True, out_k=p5_ok, out_v=p5_ov),
                    3, 7,
                )
                raw_mb_p5 = (k5_u16.nbytes * 2) / (1024.0 ** 2)
                res["delta_bp_ex_pred5"] = {
                    "raw_bytes": int(k5_u16.nbytes * 2),
                    "compressed_bytes": int(p5_sz),
                    "compression_ratio": round((k5_u16.nbytes * 2) / max(p5_sz, 1), 4),
                    "encode_mb_s": round(raw_mb_p5 / max(p5_enc_ms / 1000.0, 1e-9), 2),
                    "decode_mb_s": round(raw_mb_p5 / max(p5_dec_ms / 1000.0, 1e-9), 2),
                    "bit_flips": p5_flips,
                }

        # v32 native delta_bp benchmark on correlated [2, 256, 128] BF16 KV slice
        if hasattr(ffi, "delta_bp_encode_bf16"):
            seq_db = 128 if quick else 256
            kv_corr = np.empty((2, seq_db, 128), dtype=np.float32)
            kv_corr[:, 0, :] = rng.standard_normal((2, 128), dtype=np.float32) * 0.15
            for t in range(1, seq_db):
                kv_corr[:, t, :] = 0.985 * kv_corr[:, t - 1, :] + rng.standard_normal((2, 128), dtype=np.float32) * 0.005
            kv_u16 = _fp32_to_bf16_u16(kv_corr)
            db_blob = ffi.delta_bp_encode_bf16(kv_u16)
            if db_blob:
                db_dec, dh, dt_, dd = ffi.delta_bp_decode_bf16(db_blob, dst_elems=kv_u16.size)
                db_flips = int(np.count_nonzero(db_dec != kv_u16))
                db_enc_ms = _median_ms(lambda: ffi.delta_bp_encode_bf16(kv_u16), 3, 7)
                db_dec_ms = _median_ms(lambda: ffi.delta_bp_decode_bf16(db_blob, dst_elems=kv_u16.size), 3, 7)
                res["nxar_v5_delta_bp_bf16"] = {
                    "shape": [int(dh), int(dt_), int(dd)],
                    "raw_bytes": int(kv_u16.nbytes),
                    "compressed_bytes": len(db_blob),
                    "compression_ratio": round(kv_u16.nbytes / max(len(db_blob), 1), 4),
                    "encode_ms": round(db_enc_ms, 4),
                    "decode_ms": round(db_dec_ms, 4),
                    "bit_flips": db_flips,
                }
            else:
                res["nxar_v5_delta_bp_bf16"] = {"status": "fallback_raw", "raw_bytes": int(kv_u16.nbytes)}

        rand_buf = os.urandom(n_bf16 * 2)
        gate = EntropyGate()
        with tempfile.TemporaryDirectory(prefix="nxar_v32_bench_") as tdir:
            with NxarVault(tdir, quota_bytes=len(rand_buf) * 2) as vault:
                d_rand = vault.put_bytes("rand", rand_buf)
                expansion = int(d_rand.physical_size_bytes) - len(rand_buf)
        probe_ms = _median_ms(lambda: ffi.entropy_probe_bytes(rand_buf), 3, 7)
        res["raw_bypass_urandom"] = {
            "raw_bytes": len(rand_buf),
            "expansion_bytes": expansion,
            "entropy_probe_mb_s": round((len(rand_buf) / (1024.0 ** 2)) / max(probe_ms / 1000.0, 1e-9), 2),
            "gate_cold_format": gate.evaluate_bytes(rand_buf).cold_format,
        }

        arr_u64 = rng.integers(0, np.iinfo(np.uint64).max, size=n_sort, dtype=np.uint64, endpoint=False)
        sort_out = np.empty(n_sort, dtype=np.uint64)
        sorter = LSDRadixSorter()
        radix_ms = _median_ms(lambda: sorter.sort(arr_u64), 3, 7)
        radix_out_ms = _median_ms(lambda: sorter.sort(arr_u64, out=sort_out), 3, 7)
        np_ms = _median_ms(lambda: np.sort(arr_u64), 3, 7)
        res["lsd_radix_sort_u64"] = {
            "count": n_sort,
            "radix_ms": round(radix_ms, 3),
            "radix_out_ms": round(radix_out_ms, 3),
            "np_sort_ms": round(np_ms, 3),
            "speedup": round(np_ms / max(radix_ms, 1e-9), 3),
            "speedup_out": round(np_ms / max(radix_out_ms, 1e-9), 3),
        }

        universe = n_queries * 2
        keys = np.sort(rng.choice(universe, size=n_queries // 2, replace=False).astype(np.uint64))
        rs = BitmapRankSelect.from_keys(keys, universe=universe)
        q_arr = rng.integers(0, universe, size=n_queries, dtype=np.uint64)
        rs_ms = _median_ms(lambda: rs.batch_contains_and_rank(q_arr), 3, 5)
        res["bitmap_rank_select"] = {
            "timed_queries": n_queries,
            "total_ms": round(rs_ms, 3),
            "qps_millions": round((n_queries / 1e6) / max(rs_ms / 1000.0, 1e-9), 3),
            "rank9_cached": bool(getattr(rs, "_rank9_dir", None) is not None),
        }
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}
    return res


# ---------------------------------------------------------------------------
# Bench 9: Zero-Trust 3-Node Local Cloud Cube
# ---------------------------------------------------------------------------


def bench_09_zero_trust_cloud_cube(quick: bool) -> dict[str, Any]:
    rows, cols = (64, 64) if quick else (256, 256)
    rng = np.random.default_rng(9)
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.04
    w_bf16 = _fp32_to_bf16_u16(w_f32)
    x = rng.standard_normal((4, cols), dtype=np.float32)
    y_ref = x @ w_f32.T

    async def _run() -> dict[str, Any]:
        from nexus.cloud.cube import NexusLocalCloudCube
        from nexus.nexter import MeshStateCRDT, verify_convergence

        cube = NexusLocalCloudCube(num_workers=3, ram_per_worker_mb=64.0, threads_per_worker=1, require_auth=True)
        t_start = time.perf_counter()
        await cube.start()
        auth_start_ms = (time.perf_counter() - t_start) * 1000.0
        try:
            coord = cube.coordinator
            await coord.upload_linear_shard("b9_x12", w_bf16, ["nx-node-0", "nx-node-1"])
            t0 = time.perf_counter()
            for _ in range(5):
                await coord.ping_all()
            ping_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0

            blob = os.urandom(65536 if quick else 262144)
            t1 = time.perf_counter()
            await coord.put_nxar_shard("b9_blob", blob, replica_nodes=["nx-node-0", "nx-node-1"])
            _desc_b, got = await coord.get_nxar_shard("b9_blob")
            nxar_rt_ms = (time.perf_counter() - t1) * 1000.0
            assert got == blob

            sealed_ms = None
            if hasattr(coord, "sealed_shm_imm"):
                prev_imm = coord.sealed_shm_imm
                coord.sealed_shm_imm = True
                try:
                    t_s0 = time.perf_counter()
                    await coord.put_nxar_shard("b9_blob_imm", blob, replica_nodes=["nx-node-0", "nx-node-1"])
                    _, got_imm = await coord.get_nxar_shard("b9_blob_imm")
                    sealed_ms = (time.perf_counter() - t_s0) * 1000.0
                    assert got_imm == blob
                finally:
                    coord.sealed_shm_imm = prev_imm

            await coord.upload_omni_split_linear("b9_split", w_bf16, ["nx-node-0", "nx-node-1", "nx-node-2"])
            t2 = time.perf_counter()
            y_split = await coord.linear_omni_split("b9_split", x)
            split_ms = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            await cube.kill_worker("nx-node-0")
            y_fo = await coord.linear_exact_remote("b9_x12", x)
            failover_ms = (time.perf_counter() - t3) * 1000.0

            t4 = time.perf_counter()
            c0, c1, c2 = MeshStateCRDT("n0"), MeshStateCRDT("n1"), MeshStateCRDT("n2")
            c0.add_shard_owner("k", "n0")
            c1.add_shard_owner("k", "n1")
            c2.add_shard_owner("m", "n2")
            for dst in (c0, c1, c2):
                for src in (c0, c1, c2):
                    if dst is not src:
                        d = src.delta_since(dst.digest())
                        if d is not None:
                            dst.merge(d)
            converged = verify_convergence([c0, c1, c2])
            crdt_ms = (time.perf_counter() - t4) * 1000.0

            return {
                "status": "ok",
                "cube_auth_startup_ms": round(auth_start_ms, 3),
                "nxar_put_get_sealed_ms": round(sealed_ms, 3) if sealed_ms is not None else None,
                "startup_phases_ms": getattr(cube, "last_startup_timings", None),
                "ping_rtt_ms": round(ping_ms, 3),
                "nxar_put_get_bytes": len(blob),
                "nxar_put_get_ms": round(nxar_rt_ms, 3),
                "omni_split_ms": round(split_ms, 3),
                "omni_split_max_abs_err": round(float(np.max(np.abs(y_split - y_ref))), 6),
                "failover_eof_ms": round(failover_ms, 3),
                "failover_cos": round(_cosine(y_fo, y_ref), 6),
                "crdt_converged": bool(converged),
                "crdt_heal_ms": round(crdt_ms, 3),
            }
        finally:
            await cube.stop()

    try:
        return asyncio.run(_run())
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Bench 10: Standalone Zero-RAM disk_context + pred_id=3 + Compaction
# ---------------------------------------------------------------------------


def bench_10_disk_context_zero_ram(quick: bool) -> dict[str, Any]:
    try:
        from disk_context import DiskContextConfig, DiskContextStore, DiskPrefixRadixTree
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    seq_len = 4096 if quick else 8192
    page_size = 64
    head_dim = 128
    num_pages = seq_len // page_size
    scale = float(1.0 / np.sqrt(head_dim))
    rng = np.random.default_rng(10)

    q_hat = rng.standard_normal((head_dim,), dtype=np.float32)
    q_hat /= np.linalg.norm(q_hat)
    q_tf = q_hat * float(np.sqrt(head_dim))
    centers = rng.standard_normal((num_pages, head_dim), dtype=np.float32) * 0.20
    centers[0] = q_hat * 16.5
    k_mat = (
        centers[:, None, :] + rng.standard_normal((num_pages, page_size, head_dim), dtype=np.float32) * 0.15
    ).reshape(seq_len, head_dim)
    v_mat = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25

    k_u16 = _fp32_to_bf16_u16(k_mat)
    v_u16 = _fp32_to_bf16_u16(v_mat)
    k_ref = _bf16_u16_to_fp32(k_u16)
    v_ref = _bf16_u16_to_fp32(v_u16)
    sc = (k_ref @ q_tf) * scale
    sc -= np.max(sc)
    p = np.exp(sc)
    p /= np.sum(p)
    o_exact = p @ v_ref

    k_corr = np.empty((seq_len, head_dim), dtype=np.float32)
    v_corr = np.empty((seq_len, head_dim), dtype=np.float32)
    k_corr[0] = rng.standard_normal((head_dim,), dtype=np.float32) * 0.15
    v_corr[0] = rng.standard_normal((head_dim,), dtype=np.float32) * 0.15
    for t in range(1, seq_len):
        k_corr[t] = 0.985 * k_corr[t - 1] + rng.standard_normal((head_dim,), dtype=np.float32) * 0.005
        v_corr[t] = 0.985 * v_corr[t - 1] + rng.standard_normal((head_dim,), dtype=np.float32) * 0.005
    kc_u16 = _fp32_to_bf16_u16(k_corr)
    vc_u16 = _fp32_to_bf16_u16(v_corr)

    try:
        with tempfile.TemporaryDirectory(prefix="dc_v32_bench_") as tdir:
            rss_before = _process_rss_bytes()
            ctx_dir = pathlib.Path(tdir) / "ctx"
            cfg = DiskContextConfig.zero_ram_exact(vault_dir=ctx_dir, page_size=page_size)
            with DiskContextStore(num_kv_heads=1, head_dim=head_dim, config=cfg) as store:
                t_app0 = time.perf_counter()
                store.append(k_mat, v_mat)
                store.flush_to_disk()
                cold_append_ms = (time.perf_counter() - t_app0) * 1000.0
                rss_after = _process_rss_bytes()

                k_pages_rb, v_pages_rb = [], []
                for pi in range(store.num_pages):
                    kp, vp = store.get_page_kv(pi)
                    k_pages_rb.append(kp[0])
                    v_pages_rb.append(vp[0])
                k_rb = np.concatenate(k_pages_rb, axis=0).astype(np.float32)
                v_rb = np.concatenate(v_pages_rb, axis=0).astype(np.float32)
                flips = int(
                    np.count_nonzero(k_rb.view(np.uint32) != k_ref.view(np.uint32))
                    + np.count_nonzero(v_rb.view(np.uint32) != v_ref.view(np.uint32))
                )

                o_exact_s, _info_exact = store.attend(q_tf, eps_mass=0.0, use_cert_prune=False, inv_sqrt_d=scale)
                exact_ms = _median_ms(
                    lambda: store.attend(q_tf, eps_mass=0.0, use_cert_prune=False, inv_sqrt_d=scale), 3, 5
                )
                err_exact = float(np.max(np.abs(o_exact_s - o_exact)))

                o_prune_s, info_prune = store.attend(q_tf, eps_mass=1e-3, use_cert_prune=True, inv_sqrt_d=scale)
                prune_ms = _median_ms(
                    lambda: store.attend(q_tf, eps_mass=1e-3, use_cert_prune=True, inv_sqrt_d=scale), 1, 5
                )
                err_prune = float(np.max(np.abs(o_prune_s - o_exact)))
                st = store.stats()

                slab_path = ctx_dir / "context.nxkv"
                old_slab_bytes = int(slab_path.stat().st_size) if slab_path.is_file() else int(st.get("vault_slab_bytes", 0))
                store.crop(seq_len // 2)
                store.flush_to_disk()
                t_c0 = time.perf_counter()
                compact_info = store.compact_vault()
                compact_ms = (time.perf_counter() - t_c0) * 1000.0
                new_slab_bytes = int(slab_path.stat().st_size) if slab_path.is_file() else int(store.stats().get("vault_slab_bytes", 0))
                crc_after = store.verify_all_crc32(raise_on_error=False)
                compact_metrics = {
                    "old_slab_bytes": old_slab_bytes,
                    "new_slab_bytes": new_slab_bytes,
                    "reclaimed_bytes": old_slab_bytes - new_slab_bytes,
                    "compact_ms": round(compact_ms, 3),
                    "post_compact_crc_ok": bool(int(crc_after.get("failed_pages", 1)) == 0),
                    "details": compact_info if isinstance(compact_info, dict) else {},
                }

            corr_profiles: dict[str, Any] = {}
            for prof in ("balanced", "ultra"):
                pdir = pathlib.Path(tdir) / f"corr_{prof}"
                try:
                    pcfg = DiskContextConfig.zero_ram_exact(
                        vault_dir=pdir, page_size=page_size, compression_profile=prof
                    )
                    with DiskContextStore(num_kv_heads=1, head_dim=head_dim, config=pcfg) as pstore:
                        pstore.append(kc_u16, vc_u16)
                        pstore.flush_to_disk()
                        pst = pstore.stats()
                        pk_rb, pv_rb = [], []
                        for pi in range(pstore.num_pages):
                            kp, vp = pstore.get_page_kv(pi)
                            pk_rb.append(_fp32_to_bf16_u16(kp[0]) if kp.dtype != np.uint16 else kp[0])
                            pv_rb.append(_fp32_to_bf16_u16(vp[0]) if vp.dtype != np.uint16 else vp[0])
                        c_flips = int(
                            np.count_nonzero(np.concatenate(pk_rb, axis=0) != kc_u16)
                            + np.count_nonzero(np.concatenate(pv_rb, axis=0) != vc_u16)
                        )
                        corr_profiles[prof] = {
                            "logical_bytes": int(kc_u16.nbytes + vc_u16.nbytes),
                            "vault_slab_bytes": int(pst.get("vault_slab_bytes", 0)),
                            "compression_ratio": round(float(pst.get("compression_ratio", 1.0)), 4),
                            "bit_flips": c_flips,
                        }
                except Exception as exc:
                    corr_profiles[prof] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

            # v32 NXDB3001 pred_id=3 & v33 pred_id=4 correlated 8K KV metrics
            pred3_metrics: dict[str, Any] = {"status": "skipped", "reason": "pred_id=3 not exposed"}
            pred4_metrics: dict[str, Any] = {"status": "skipped", "reason": "pred_id=4 not exposed"}
            try:
                from disk_context import codecs as dc_codecs

                enc_db = getattr(dc_codecs, "_encode_delta_bp", None)
                dec_db = getattr(dc_codecs, "_decode_delta_bp", None)
                if callable(enc_db) and callable(dec_db):
                    kc3 = kc_u16.reshape(1, seq_len, head_dim)
                    vc3 = vc_u16.reshape(1, seq_len, head_dim)
                    raw_b = int(kc3.nbytes + vc3.nbytes)
                    cid_p3, blob_p3 = enc_db(kc3, vc3, allow_lzma=False, predictors=(3,))
                    if blob_p3 and len(blob_p3) >= 16 and blob_p3[:8] == b"NXDB3001":
                        kr3, vr3 = dec_db(memoryview(blob_p3), 1, seq_len, head_dim, is_u32=False, verify_crc=True)
                        flips_p3 = int(np.count_nonzero(kr3 != kc3) + np.count_nonzero(vr3 != vc3))
                        pred3_metrics = {
                            "status": "ok",
                            "codec_id": int(cid_p3),
                            "pred_id": int(blob_p3[8]),
                            "plane_codecs": list(blob_p3[12:16]),
                            "logical_bytes": raw_b,
                            "compressed_bytes": len(blob_p3),
                            "compression_ratio": round(raw_b / max(len(blob_p3), 1), 4),
                            "bit_flips": flips_p3,
                        }
                    cid_p4, blob_p4 = enc_db(kc3, vc3, allow_lzma=False, predictors=(4,))
                    if blob_p4 and len(blob_p4) >= 16 and blob_p4[:8] == b"NXDB3001":
                        kr4, vr4 = dec_db(memoryview(blob_p4), 1, seq_len, head_dim, is_u32=False, verify_crc=True)
                        flips_p4 = int(np.count_nonzero(kr4 != kc3) + np.count_nonzero(vr4 != vc3))
                        pred4_metrics = {
                            "status": "ok",
                            "codec_id": int(cid_p4),
                            "pred_id": int(blob_p4[8]),
                            "plane_codecs": list(blob_p4[12:16]),
                            "logical_bytes": raw_b,
                            "compressed_bytes": len(blob_p4),
                            "compression_ratio": round(raw_b / max(len(blob_p4), 1), 4),
                            "bit_flips": flips_p4,
                        }
            except Exception as exc:
                pred3_metrics = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}
                pred4_metrics = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

            # v33 mobile_fast_l1 async put / hot L1 get timing
            mobile_fast_l1_async_put_ms: float | None = None
            hot_l1_get_ms: float | None = None
            hot_l1_get_concurrent_ms: float | None = None
            hot_l1_get_bf16_ms: float | None = None
            try:
                l1_dir = pathlib.Path(tdir) / "mobile_fast_l1"
                l1_factory = getattr(DiskContextConfig, "mobile_fast_l1", None)
                if callable(l1_factory):
                    l1_cfg = l1_factory(vault_dir=l1_dir, page_size=page_size)
                else:
                    l1_cfg = DiskContextConfig(vault_dir=l1_dir, kv_mode="bf16_exact", page_size=page_size, ram_pages=num_pages)
                with DiskContextStore(num_kv_heads=1, head_dim=head_dim, config=l1_cfg) as l1_store:
                    t_put0 = time.perf_counter()
                    l1_store.append(k_mat, v_mat)
                    mobile_fast_l1_async_put_ms = round((time.perf_counter() - t_put0) * 1000.0, 4)
                    # Page (num_pages - 1) is guaranteed hot in L1; page 0 was evicted when ram_pages < num_pages
                    hot_pid = max(0, num_pages - 1)
                    hot_l1_get_concurrent_ms = round(
                        _median_ms(lambda: l1_store.get_page_kv(hot_pid), 2, 10),
                        4,
                    )
                    l1_store.flush_to_disk()
                    hot_l1_get_ms = round(
                        _median_ms(lambda: l1_store.get_page_kv(hot_pid), 2, 10),
                        4,
                    )
                    hot_l1_get_bf16_ms = round(
                        _median_ms(lambda: l1_store.get_page_bf16_u16(hot_pid), 2, 10),
                        4,
                    )
            except Exception:
                pass

            radix_dir = pathlib.Path(tdir) / "radix"
            n_blk = min(num_pages, 4)
            prompt_toks = list(range(1, n_blk * page_size + 1))
            rtree = DiskPrefixRadixTree(radix_dir, page_size=page_size)
            rtree.insert_blocks(prompt_toks, layer_idx=0, page_ids=list(range(n_blk)))
            rtree.save()
            rtree_hit = DiskPrefixRadixTree(radix_dir, page_size=page_size)
            t_hit0 = time.perf_counter()
            for _ in range(50):
                pm = rtree_hit.match_prefix(prompt_toks)
            hit_ms = ((time.perf_counter() - t_hit0) * 1000.0) / 50.0
            hit_len = pm.matched_tokens

            rss_delta_mb = (
                round((rss_after - rss_before) / (1024.0 ** 2), 3)
                if (rss_before is not None and rss_after is not None)
                else None
            )
            return {
                "status": "ok",
                "seq_len": seq_len,
                "page_size": page_size,
                "ram_pages": 0,
                "l1_pages_after_flush": int(st.get("ram_resident_pages", -1)),
                "l2_pages_after_flush": int(st.get("l2_resident_pages", -1)),
                "rss_delta_mb": rss_delta_mb,
                "bf16_exact_eps0": {
                    "latency_ms": round(exact_ms, 4),
                    "bit_flips": flips,
                    "max_abs_err": round(err_exact, 8),
                },
                "bf16_exact_eps1e3_landmark": {
                    "latency_ms": round(prune_ms, 4),
                    "ssd_bypass_pct": round(float(info_prune.get("ssd_bypass_pct", 0.0)), 2),
                    "cumulative_ssd_bypass_pct": round(float(st.get("ssd_bypass_pct", 0.0)), 2),
                    "max_abs_err": round(err_prune, 8),
                },
                "correlated_8k_compression": corr_profiles,
                "pred_id_3_correlated_8k": pred3_metrics,
                "pred_id_4_correlated_8k": pred4_metrics,
                "mobile_fast_l1_async_put_ms": mobile_fast_l1_async_put_ms,
                "hot_l1_get_ms": hot_l1_get_ms,
                "hot_l1_get_concurrent_ms": hot_l1_get_concurrent_ms,
                "hot_l1_get_bf16_ms": hot_l1_get_bf16_ms,
                "compact_vault": compact_metrics,
                "radix_prefix_hit": {
                    "matched_tokens": int(hit_len),
                    "cold_append_ms": round(cold_append_ms, 3),
                    "prefix_hit_ms": round(hit_ms, 4),
                    "speedup_vs_cold_append": round(cold_append_ms / max(hit_ms, 1e-9), 2),
                },
            }
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Bench 11: Fused OpenCL FFN Blocks, Python + Native Guard & Rolling 16-Gram
# ---------------------------------------------------------------------------


def bench_11_fused_gpu_ffn_and_guard(quick: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok"}
    rng = np.random.default_rng(11)

    try:
        from nexus import native_ffi as ffi

        if not ffi.cloud_available:
            out["fused_opencl_ffn"] = {"status": "skipped", "reason": "cloud_available is False"}
        else:
            shapes = [(2048, 2048)] if quick else [(2048, 2048), (2048, 5632)]
            batches = (1, 8)
            warmup, iters = (2, 5) if quick else (4, 12)
            ffn_res: dict[str, Any] = {}

            def _silu(z: np.ndarray) -> np.ndarray:
                return z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

            def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
                return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w

            handle = ffi.NexusCloudHandle("gpu://opencl:0")
            try:
                for hidden, inter in shapes:
                    key = f"{hidden}x{inter}"
                    wg = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
                    wu = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
                    wd = rng.standard_normal((hidden, inter), dtype=np.float32) * 0.03
                    rms_w = np.ones((hidden,), dtype=np.float32)

                    qg = ffi.QuantMatrix.from_f32(wg, ffi.NEXUS_QTYPE_Q4_0)
                    qu = ffi.QuantMatrix.from_f32(wu, ffi.NEXUS_QTYPE_Q4_0)
                    qd = ffi.QuantMatrix.from_f32(wd, ffi.NEXUS_QTYPE_Q4_0)
                    tg = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, qg.data, inter, hidden)
                    tu = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, qu.data, inter, hidden)
                    td = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, qd.data, hidden, inter)

                    entry: dict[str, Any] = {}
                    for m in batches:
                        xm = rng.standard_normal((m, hidden), dtype=np.float32)

                        def _sep_q4() -> np.ndarray:
                            hn = _rmsnorm(xm, rms_w)
                            g = handle.linear_quant_f32(tg, ffi.NEXUS_QTYPE_Q4_0, hn, inter, hidden)
                            u = handle.linear_quant_f32(tu, ffi.NEXUS_QTYPE_Q4_0, hn, inter, hidden)
                            return xm + handle.linear_quant_f32(td, ffi.NEXUS_QTYPE_Q4_0, _silu(g) * u, hidden, inter)

                        def _fus_q4() -> np.ndarray:
                            return handle.ffn_block_quant_f32(tg, tu, td, rms_w, xm, hidden, inter)

                        y_sep = _sep_q4()
                        y_fus = _fus_q4()
                        sep_ms, fus_ms = _interleaved_median_ms(_sep_q4, _fus_q4, warmup, iters)
                        entry[f"q4_0_m{m}"] = {
                            "separate_ms": round(sep_ms, 4),
                            "fused_ms": round(fus_ms, 4),
                            "speedup": round(sep_ms / max(fus_ms, 1e-9), 3),
                            "cos_vs_separate": round(_cosine(y_fus, y_sep), 6),
                        }

                    if hidden == 2048 and inter == 2048:
                        tg_b = handle.put_tensor_bf16(_fp32_to_bf16_u16(wg))
                        tu_b = handle.put_tensor_bf16(_fp32_to_bf16_u16(wu))
                        td_b = handle.put_tensor_bf16(_fp32_to_bf16_u16(wd))
                        wg_r = _bf16_u16_to_fp32(_fp32_to_bf16_u16(wg))
                        wu_r = _bf16_u16_to_fp32(_fp32_to_bf16_u16(wu))
                        wd_r = _bf16_u16_to_fp32(_fp32_to_bf16_u16(wd))
                        for m in batches:
                            xm = rng.standard_normal((m, hidden), dtype=np.float32)
                            hn_ref = _rmsnorm(xm, rms_w)
                            ref = xm + (_silu(hn_ref @ wg_r.T) * (hn_ref @ wu_r.T)) @ wd_r.T

                            def _sep_bf() -> np.ndarray:
                                hn = _rmsnorm(xm, rms_w)
                                g = handle.linear_f32(tg_b, hn, inter, hidden)
                                u = handle.linear_f32(tu_b, hn, inter, hidden)
                                return xm + handle.linear_f32(td_b, _silu(g) * u, hidden, inter)

                            def _fus_bf() -> np.ndarray:
                                return handle.ffn_block_bf16_x12_f32(tg_b, tu_b, td_b, rms_w, xm, hidden, inter)

                            y_fb = _fus_bf()
                            sep_b_ms, fus_b_ms = _interleaved_median_ms(_sep_bf, _fus_bf, warmup, iters)
                            entry[f"bf16_x12_m{m}"] = {
                                "separate_ms": round(sep_b_ms, 4),
                                "fused_ms": round(fus_b_ms, 4),
                                "speedup": round(sep_b_ms / max(fus_b_ms, 1e-9), 3),
                                "max_abs_err": round(float(np.max(np.abs(y_fb - ref))), 6),
                                "cos_vs_ref": round(_cosine(y_fb, ref), 6),
                            }
                    ffn_res[key] = entry
                # v35: 2-layer chained Q4_0 FFN (single host<->device upload/download) vs 2x ffn_block_quant_f32
                if hasattr(handle, "ffn_chain_quant_f32"):
                    ch_h, ch_f = 2048, 2048
                    wg1 = rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03
                    wu1 = rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03
                    wd1 = rng.standard_normal((ch_h, ch_f), dtype=np.float32) * 0.03
                    wg2 = rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03
                    wu2 = rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03
                    wd2 = rng.standard_normal((ch_h, ch_f), dtype=np.float32) * 0.03
                    nw1 = np.ones((ch_h,), dtype=np.float32)
                    nw2 = np.ones((ch_h,), dtype=np.float32)
                    t_g1 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wg1, ffi.NEXUS_QTYPE_Q4_0).data, ch_f, ch_h)
                    t_u1 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wu1, ffi.NEXUS_QTYPE_Q4_0).data, ch_f, ch_h)
                    t_d1 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wd1, ffi.NEXUS_QTYPE_Q4_0).data, ch_h, ch_f)
                    t_g2 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wg2, ffi.NEXUS_QTYPE_Q4_0).data, ch_f, ch_h)
                    t_u2 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wu2, ffi.NEXUS_QTYPE_Q4_0).data, ch_f, ch_h)
                    t_d2 = handle.put_tensor_quant(ffi.NEXUS_QTYPE_Q4_0, ffi.QuantMatrix.from_f32(wd2, ffi.NEXUS_QTYPE_Q4_0).data, ch_h, ch_f)
                    x_ch = rng.standard_normal((1, ch_h), dtype=np.float32)
                    b_nw1 = handle.upload_f32_buf(nw1)
                    b_nw2 = handle.upload_f32_buf(nw2)
                    try:
                        def _two_blocks() -> np.ndarray:
                            z = handle.ffn_block_quant_f32(t_g1, t_u1, t_d1, None, x_ch, ch_h, ch_f, d_norm_w_buf=b_nw1)
                            return handle.ffn_block_quant_f32(t_g2, t_u2, t_d2, None, z, ch_h, ch_f, d_norm_w_buf=b_nw2)
                        def _chain_2l() -> np.ndarray:
                            return handle.ffn_chain_quant_f32(
                                [t_g1, t_g2], [t_u1, t_u2], [t_d1, t_d2], [nw1, nw2],
                                x_ch, ch_h, ch_f, d_norm_w_bufs=[b_nw1, b_nw2],
                            )
                        y_2b = _two_blocks()
                        y_ch = _chain_2l()
                        two_ms, ch_ms = _interleaved_median_ms(_two_blocks, _chain_2l, warmup, iters)
                    finally:
                        handle.free_f32_buf(b_nw1)
                        handle.free_f32_buf(b_nw2)
                    ffn_res["ffn_chain_2l_q4_0_m1"] = {
                        "two_blocks_ms": round(two_ms, 4),
                        "chained_ms": round(ch_ms, 4),
                        "speedup": round(two_ms / max(ch_ms, 1e-9), 3),
                        "cos_vs_two_blocks": round(_cosine(y_ch, y_2b), 6),
                    }
                if hasattr(handle, "ffn_chain_bf16_x12_f32"):
                    ch_h, ch_f = 2048, 2048
                    bg1 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03))
                    bu1 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03))
                    bd1 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_h, ch_f), dtype=np.float32) * 0.03))
                    bg2 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03))
                    bu2 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_f, ch_h), dtype=np.float32) * 0.03))
                    bd2 = handle.put_tensor_bf16(_fp32_to_bf16_u16(rng.standard_normal((ch_h, ch_f), dtype=np.float32) * 0.03))
                    nw1 = np.ones((ch_h,), dtype=np.float32)
                    nw2 = np.ones((ch_h,), dtype=np.float32)
                    x_bf = rng.standard_normal((1, ch_h), dtype=np.float32)
                    b_bnw1 = handle.upload_f32_buf(nw1)
                    b_bnw2 = handle.upload_f32_buf(nw2)
                    try:
                        def _two_bf() -> np.ndarray:
                            z = handle.ffn_block_bf16_x12_f32(bg1, bu1, bd1, None, x_bf, ch_h, ch_f, d_norm_w_buf=b_bnw1)
                            return handle.ffn_block_bf16_x12_f32(bg2, bu2, bd2, None, z, ch_h, ch_f, d_norm_w_buf=b_bnw2)
                        def _chain_bf() -> np.ndarray:
                            return handle.ffn_chain_bf16_x12_f32(
                                [bg1, bg2], [bu1, bu2], [bd1, bd2], [nw1, nw2],
                                x_bf, ch_h, ch_f, d_norm_w_bufs=[b_bnw1, b_bnw2],
                            )
                        y_2bf = _two_bf()
                        y_cbf = _chain_bf()
                        tbf_ms, cbf_ms = _interleaved_median_ms(_two_bf, _chain_bf, warmup, iters)
                    finally:
                        handle.free_f32_buf(b_bnw1)
                        handle.free_f32_buf(b_bnw2)
                    ffn_res["ffn_chain_2l_bf16_x12_m1"] = {
                        "two_blocks_ms": round(tbf_ms, 4),
                        "chained_ms": round(cbf_ms, 4),
                        "speedup": round(tbf_ms / max(cbf_ms, 1e-9), 3),
                        "cos_vs_two_blocks": round(_cosine(y_cbf, y_2bf), 6),
                    }
                if hasattr(handle, "decode_layers_dev") and hasattr(ffi, "NexusGpuTransformerLayerDescC"):
                    dl_res: dict[str, Any] = {}
                    dl_h, dl_f, dl_v, dl_nh, dl_nkv, dl_hd, dl_maxseq = (256, 512, 128, 4, 2, 64, 64) if quick else (512, 1024, 128, 8, 2, 64, 64)
                    for qname, qtype in (("q4_0", ffi.NEXUS_QTYPE_Q4_0), ("q8_0", ffi.NEXUS_QTYPE_Q8_0)):
                        layers_dl = []
                        bufs_dl = []
                        for _li in range(2):
                            def _qt(r_: int, c_: int) -> int:
                                wf_ = rng.standard_normal((r_, c_), dtype=np.float32) * 0.04
                                return handle.put_tensor_quant(qtype, ffi.QuantMatrix.from_f32(wf_, qtype).data, r_, c_)
                            ln1 = handle.upload_f32_buf(np.ones(dl_h, dtype=np.float32))
                            ln2 = handle.upload_f32_buf(np.ones(dl_h, dtype=np.float32))
                            kc = handle.upload_f32_buf(np.zeros(dl_nkv * dl_maxseq * dl_hd, dtype=np.float32))
                            vc = handle.upload_f32_buf(np.zeros(dl_nkv * dl_maxseq * dl_hd, dtype=np.float32))
                            bufs_dl.extend([ln1, ln2, kc, vc])
                            layers_dl.append(ffi.NexusGpuTransformerLayerDescC(
                                ln1_buf=ln1, ln2_buf=ln2,
                                q_tid=_qt(dl_h, dl_h), k_tid=_qt(dl_nkv * dl_hd, dl_h), v_tid=_qt(dl_nkv * dl_hd, dl_h), o_tid=_qt(dl_h, dl_h),
                                gate_tid=_qt(dl_f, dl_h), up_tid=_qt(dl_f, dl_h), down_tid=_qt(dl_h, dl_f),
                                kc_buf=kc, vc_buf=vc,
                            ))
                        d_x = handle.upload_f32_buf(rng.standard_normal(dl_h, dtype=np.float32) * 0.2)
                        d_norm = handle.upload_f32_buf(np.zeros(dl_h, dtype=np.float32))
                        d_q = handle.upload_f32_buf(np.zeros(dl_h, dtype=np.float32))
                        d_k = handle.upload_f32_buf(np.zeros(dl_nkv * dl_hd, dtype=np.float32))
                        d_v = handle.upload_f32_buf(np.zeros(dl_nkv * dl_hd, dtype=np.float32))
                        d_attn = handle.upload_f32_buf(np.zeros(dl_h, dtype=np.float32))
                        d_gate = handle.upload_f32_buf(np.zeros(dl_f, dtype=np.float32))
                        d_up = handle.upload_f32_buf(np.zeros(dl_f, dtype=np.float32))
                        d_logits = handle.upload_f32_buf(np.zeros(dl_v, dtype=np.float32))
                        d_fn = handle.upload_f32_buf(np.ones(dl_h, dtype=np.float32))
                        bufs_dl.extend([d_x, d_norm, d_q, d_k, d_v, d_attn, d_gate, d_up, d_logits, d_fn])
                        ws_dl = ffi.NexusGpuTransformerWorkDescC(
                            d_x=d_x, d_norm=d_norm, d_q=d_q, d_k=d_k, d_v=d_v, d_attn=d_attn,
                            d_gate=d_gate, d_up=d_up, d_logits=d_logits, final_norm_buf=d_fn,
                            lm_head_tid=0, H=dl_h, F=dl_f, V=dl_v, n_heads=dl_nh, n_kv_heads=dl_nkv,
                            head_dim=dl_hd, max_seq=dl_maxseq, eps=1e-6, rope_theta=10000.0,
                        )
                        try:
                            ms_2l_f32 = _median_ms(lambda: handle.decode_layers_dev(layers_dl, ws_dl, 1, pos_start=31, io_bf16=False), 4, 15)
                            ms_2l_bf = _median_ms(lambda: handle.decode_layers_dev(layers_dl, ws_dl, 1, pos_start=31, io_bf16=True), 4, 15)
                            dl_res[qname] = {
                                "shape": [dl_h, dl_f],
                                "layers": 2,
                                "seq_pos": 31,
                                "f32_ms": round(ms_2l_f32, 4),
                                "bf16io_ms": round(ms_2l_bf, 4),
                            }
                        finally:
                            for b_ in bufs_dl:
                                handle.free_f32_buf(b_)
                    ffn_res["v40_decode_layers_dev"] = dl_res
                out["fused_opencl_ffn"] = {"status": "ok", "shapes": ffn_res}
            finally:
                handle.close()
    except Exception as exc:
        out["fused_opencl_ffn"] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    try:
        from nexus import native_ffi as ffi
        from nexus.guard import DegenerationGuard, verify_runtime_bijection

        guard = DegenerationGuard(recovery="stop")
        n_tok = 50_000 if quick else 200_000
        toks_arr = rng.integers(0, 32000, size=n_tok, dtype=np.int64)
        toks_list = toks_arr.tolist()
        t0 = time.perf_counter()
        for tok in toks_list:
            guard.observe(tok, "a")
        guard_ms = (time.perf_counter() - t0) * 1000.0
        py_m_tok_s = (n_tok / 1e6) / max(guard_ms / 1000.0, 1e-9)

        native_guard_info: dict[str, Any] = {"status": "skipped", "reason": "nexus_guard_observe_batch unavailable"}
        rolling_16gram_info: dict[str, Any] = {"status": "skipped", "reason": "native guard handle unavailable"}
        gh = ffi.guard_create()
        if gh:
            try:
                utf8_concat = b"a" * n_tok
                utf8_offs = np.arange(n_tok + 1, dtype=np.uint32)
                ffi.guard_reset(gh, reset_stats=True)
                t_n0 = time.perf_counter()
                nres = ffi.guard_observe_batch(gh, toks_arr, utf8_concat, utf8_offs, num_tokens=n_tok)
                nat_ms = (time.perf_counter() - t_n0) * 1000.0
                nat_m_tok_s = (n_tok / 1e6) / max(nat_ms / 1000.0, 1e-9)
                native_guard_info = {
                    "status": "ok",
                    "tokens_screened": n_tok,
                    "ok": bool(int(nres.ok) == 1),
                    "elapsed_ms": round(nat_ms, 3),
                    "throughput_m_tok_s": round(nat_m_tok_s, 3),
                    "speedup_vs_python": round(nat_m_tok_s / max(py_m_tok_s, 1e-9), 2),
                }

                # Rolling 16-gram sliding-window throughput (token-only fast path)
                ffi.guard_reset(gh, reset_stats=True)
                t_r0 = time.perf_counter()
                rres = ffi.guard_observe_batch(gh, toks_arr, None, None, num_tokens=n_tok)
                roll_ms = (time.perf_counter() - t_r0) * 1000.0
                roll_m_tok_s = (n_tok / 1e6) / max(roll_ms / 1000.0, 1e-9)
                rolling_16gram_info = {
                    "status": "ok",
                    "tokens_screened": n_tok,
                    "ok": bool(int(rres.ok) == 1),
                    "elapsed_ms": round(roll_ms, 3),
                    "throughput_m_tok_s": round(roll_m_tok_s, 3),
                }
            finally:
                ffi.guard_free(gh)

        bio_flips = verify_runtime_bijection()
        out["degeneration_guard"] = {
            "status": "ok",
            "tokens_screened": n_tok,
            "elapsed_ms": round(guard_ms, 3),
            "throughput_m_tok_s": round(py_m_tok_s, 3),
            "native_observe_batch": native_guard_info,
            "native_rolling_16gram": rolling_16gram_info,
            "runtime_bijection_flips": int(bio_flips["bit_flips"] if isinstance(bio_flips, dict) else bio_flips),
        }
    except Exception as exc:
        out["degeneration_guard"] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    # v33 GGML bridge, ROI state bypass & async L1 vault timings
    try:
        from nexus import native_ffi as ffi

        if ffi.native_available:
            gw_n, gw_k = (1024, 1024) if quick else (2048, 2048)
            gw_f32 = (rng.standard_normal((gw_n, gw_k)) * 0.03).astype(np.float32)
            gx_m1 = rng.standard_normal((1, gw_k)).astype(np.float32)
            gqm = ffi.QuantMatrix.from_f32(gw_f32, qtype=ffi.NEXUS_QTYPE_Q4_0)
            gy_out = np.empty((1, gw_n), dtype=np.float32)
            if ffi.ggml_supports_type(ffi.NEXUS_GGML_Q4_0):
                out["ggml_bridge_q4_0_m1_ms"] = round(
                    _median_ms(
                        lambda: ffi.ggml_try_mul_mat_f32(
                            ffi.NEXUS_GGML_Q4_0, gqm.data, gw_n, gw_k, gx_m1, M=1, y_f32=gy_out
                        ),
                        2,
                        10,
                    ),
                    4,
                )
            if hasattr(ffi, "ggml_try_sparse_ffn_q4_0_f32"):
                sf_h, sf_f = (512, 2048) if quick else (1024, 4096)
                sf_g = (rng.standard_normal((sf_f, sf_h)) * 0.03).astype(np.float32)
                sf_u = (rng.standard_normal((sf_f, sf_h)) * 0.03).astype(np.float32)
                sf_d = np.ascontiguousarray((rng.standard_normal((sf_f, sf_h)) * 0.03).astype(np.float32))
                sf_qg = ffi.QuantMatrix.from_f32(sf_g, ffi.NEXUS_QTYPE_Q4_0).data
                sf_qu = ffi.QuantMatrix.from_f32(sf_u, ffi.NEXUS_QTYPE_Q4_0).data
                sf_qd = ffi.QuantMatrix.from_f32(sf_d, ffi.NEXUS_QTYPE_Q4_0).data
                sf_x = rng.standard_normal((1, sf_h)).astype(np.float32)
                sf_x[rng.random((1, sf_h)) < 0.80] *= 0.02
                sf_y = np.empty((1, sf_h), dtype=np.float32)
                rc_d, _, act_d = ffi.ggml_try_sparse_ffn_q4_0_f32(sf_qg, sf_qu, sf_qd, sf_h, sf_f, sf_x, tau_out=0.0, y_f32=sf_y)
                rc_s, _, act_s = ffi.ggml_try_sparse_ffn_q4_0_f32(sf_qg, sf_qu, sf_qd, sf_h, sf_f, sf_x, tau_out=0.08, y_f32=sf_y)
                if rc_d == 1 and rc_s == 1:
                    d_ms, s_ms = _interleaved_median_ms(
                        lambda: ffi.ggml_try_sparse_ffn_q4_0_f32(sf_qg, sf_qu, sf_qd, sf_h, sf_f, sf_x, tau_out=0.0, y_f32=sf_y),
                        lambda: ffi.ggml_try_sparse_ffn_q4_0_f32(sf_qg, sf_qu, sf_qd, sf_h, sf_f, sf_x, tau_out=0.08, y_f32=sf_y),
                        4,
                        10,
                    )
                    out["ggml_bridge_sparse_ffn_q4_0_m1"] = {
                        "shape": [sf_h, sf_f],
                        "dense_ms": round(d_ms, 4),
                        "sparse_ms": round(s_ms, 4),
                        "speedup": round(d_ms / max(s_ms, 1e-9), 3),
                        "sparsity_pct": round((1.0 - float(act_s) / max(float(act_d), 1.0)) * 100.0, 2),
                    }

            roi_sz = (4 * 1024 * 1024) if quick else (23 * 1024 * 1024)
            roi_buf = os.urandom(roi_sz)
            out["state_roi_bypass_23mb_ms"] = round(
                _median_ms(lambda: ffi.state_compress_fast(roi_buf, min_gain_pct=5), 1, 5),
                4,
            )
            ffi.nexter_trim_scratch()

            with tempfile.TemporaryDirectory(prefix="nx_async_v33_") as av_dir:
                av_h = ffi.async_vault_open(av_dir, l1_budget_bytes=64 * 1024 * 1024, min_compress_gain_pct=5)
                if av_h:
                    try:
                        av_dst = np.empty(roi_sz, dtype=np.uint8)
                        t_av0 = time.perf_counter()
                        ffi.async_vault_put_async(av_h, 42, roi_buf)
                        out["async_vault_put_23mb_ms"] = round((time.perf_counter() - t_av0) * 1000.0, 4)
                        out["async_vault_l1_get_23mb_ms"] = round(
                            _median_ms(lambda: ffi.async_vault_get(av_h, 42, av_dst), 1, 5),
                            4,
                        )
                        ffi.async_vault_flush(av_h, do_fsync=False)
                    finally:
                        ffi.async_vault_close(av_h)
    except Exception as exc:
        out["v33_nova_error"] = f"{exc.__class__.__name__}: {exc}"

    return out


# ---------------------------------------------------------------------------
# Bench 12: E2E Multi-Model Serving (Scenarios A-E)
# ---------------------------------------------------------------------------


def bench_12_multimodel_serving(quick: bool) -> dict[str, Any]:
    try:
        import httpx
        from nexus.api.server import ModelSpec, NexusModelPool, create_app
        from nexus.cloud.cube import NexusLocalCloudCube
        from nexus.engine import SharedWeightRegistry
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    res: dict[str, Any] = {"status": "ok"}

    # Scenario A: SharedWeightRegistry refcount & zero-duplication
    reg = SharedWeightRegistry()
    key = ("bench12_w", 1, 1024, "lossless_bf16", 0.0)
    bundle = {"payload": np.zeros(1024, dtype=np.uint16)}
    reg.register(key, bundle)
    a1 = reg.acquire(key)
    a2 = reg.acquire(key)
    r1 = reg.release(key)
    r2 = reg.release(key)
    r3 = reg.release(key)
    res["shared_registry"] = {
        "same_object": bool(a1 is bundle and a2 is bundle),
        "freed_only_on_zero": bool(r1 is None and r2 is None and r3 is bundle),
        "absent_after_free": bool(reg.acquire(key) is None),
    }

    # Scenarios B, C, D: Singleflight, LRU/active-ref pinning, Mixed-modality + Prometheus
    load_counts: dict[str, int] = {"sf": 0}
    evicted: list[str] = []

    class _MockModel:
        def __init__(self, tag: str, delay_s: float = 0.0) -> None:
            self.tag = tag
            self.delay_s = delay_s

        async def generate_chat(self, messages, *, max_tokens: int, temperature: float, tools=None):
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            return {"text": f"ok:{self.tag}"}

        async def generate_stream(self, messages, *, max_tokens: int, temperature: float, tools=None):
            for tok in (f"{self.tag}:", "1", "2"):
                await asyncio.sleep(self.delay_s if self.delay_s > 0 else 0.002)
                yield tok

        def close(self) -> None:
            evicted.append(self.tag)

    async def _run_http() -> None:
        def _load_sf() -> _MockModel:
            load_counts["sf"] += 1
            time.sleep(0.015)
            return _MockModel("sf")

        pool = NexusModelPool(
            specs=[
                ModelSpec(id="sf", modality="llm", source=_load_sf, est_ram_bytes=100, weight_group="wg_shared"),
                ModelSpec(id="sf_alias", modality="llm", source=lambda: _MockModel("sf_alias"), est_ram_bytes=100, weight_group="wg_shared"),
                ModelSpec(id="m_hold", modality="llm", source=lambda: _MockModel("m_hold", delay_s=0.04), est_ram_bytes=120),
                ModelSpec(id="m_idle", modality="llm", source=lambda: _MockModel("m_idle"), est_ram_bytes=120),
                ModelSpec(id="m_new", modality="llm", source=lambda: _MockModel("m_new"), est_ram_bytes=120),
            ],
            max_ram_bytes=260,
            max_loaded=2,
            default_model="sf",
        )
        app = create_app(pool=pool)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://nexus.local") as client:
            # B: Singleflight cold-load storm
            n_sf = 8 if quick else 16
            t0 = time.perf_counter()
            rs = await asyncio.gather(
                *[client.post("/v1/chat/completions", json={"model": "sf", "messages": [{"role": "user", "content": "hi"}]}) for _ in range(n_sf)]
            )
            sf_ms = (time.perf_counter() - t0) * 1000.0
            res["singleflight"] = {
                "concurrent_reqs": n_sf,
                "actual_loads": int(load_counts["sf"]),
                "ok_200": sum(1 for r in rs if r.status_code == 200),
                "wall_ms": round(sf_ms, 2),
            }
            # Shared weight group dedup check
            await client.post("/v1/chat/completions", json={"model": "sf_alias", "messages": [{"role": "user", "content": "hi"}]})
            res["shared_weight_group_used_ram_bytes"] = int(pool.used_ram_bytes())

            # C: LRU eviction with active-ref protection
            evicted.clear()
            hold_task = asyncio.create_task(
                client.post("/v1/chat/completions", json={"model": "m_hold", "messages": [{"role": "user", "content": "hold"}]})
            )
            await asyncio.sleep(0.01)
            r_idle = await client.post("/v1/chat/completions", json={"model": "m_idle", "messages": [{"role": "user", "content": "idle"}]})
            r_new = await client.post("/v1/chat/completions", json={"model": "m_new", "messages": [{"role": "user", "content": "new"}]})
            r_hold = await hold_task
            res["lru_pinning"] = {
                "hold_200": bool(r_hold.status_code == 200),
                "idle_200": bool(r_idle.status_code == 200),
                "new_200": bool(r_new.status_code == 200),
                "idle_evicted": bool("m_idle" in evicted),
                "active_ref_evicted": bool("m_hold" in evicted),
            }
            # C2: Opt-in PagedContinuousBatchScheduler check
            pool.register(ModelSpec(
                id="cb_demo", modality="llm", source=lambda: _MockModel("cb_demo"),
                est_ram_bytes=40, continuous_batching=True, max_batch_tokens=256, kv_total_blocks=16,
            ))
            n_cb = 8 if quick else 16
            t_cb0 = time.perf_counter()
            r_cbs = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={"model": "cb_demo", "messages": [{"role": "user", "content": f"shared system prefix prompt req {i}"}]},
                    )
                    for i in range(n_cb)
                ]
            )
            res["paged_continuous_batch"] = {
                "concurrent_reqs": n_cb,
                "ok_200": sum(1 for r in r_cbs if r.status_code == 200),
                "status_code": int(r_cbs[0].status_code),
                "wall_ms": round((time.perf_counter() - t_cb0) * 1000.0, 3),
                "latency_ms": round(((time.perf_counter() - t_cb0) * 1000.0) / n_cb, 3),
            }
            # D: Prometheus reconcile + /v1/onnx/infer probe
            prom = (await client.get("/metrics")).text
            res["prometheus_scrape_ok"] = bool("nexus_requests_total " in prom and "nexus_model_evictions_total" in prom)
            class _OnnxMock:
                def run(self, output_names, inputs):
                    return {"y": [[1.0, 2.0]]}

            pool.register(ModelSpec(id="onnx_demo", modality="onnx", source=lambda: _OnnxMock(), est_ram_bytes=40))
            r_onnx_ok = await client.post("/v1/onnx/infer", json={"model": "onnx_demo", "inputs": {"x": [[1.0]]}})
            res["onnx_demo_status"] = int(r_onnx_ok.status_code)
            r_pf = await client.post("/v1/models/prefetch", json={"model": "onnx_demo"})
            res["prefetch_status"] = int(r_pf.status_code)
            r_onnx = await client.post("/v1/onnx/infer", json={"model": "missing_onnx", "inputs": {}})
            res["onnx_route_status"] = int(r_onnx.status_code)

        # Scenario E: Multi-model NXC2 shard isolation & eviction
        cube = NexusLocalCloudCube(num_workers=3, ram_per_worker_mb=64.0, threads_per_worker=1, require_auth=True)
        await cube.start()
        try:
            blob_a = os.urandom(32768)
            blob_b = os.urandom(32768)
            await cube.coordinator.put_nxar_shard("l0", blob_a, model_id="model-a", replica_nodes=["nx-node-0", "nx-node-1"])
            await cube.coordinator.put_nxar_shard("l0", blob_b, model_id="model-b", replica_nodes=["nx-node-1", "nx-node-2"])
            ev = await cube.coordinator.evict_model("model-a", action="evict")
            _, got_b = await cube.coordinator.get_nxar_shard("l0", model_id="model-b")
            res["nxc2_isolation"] = {
                "workers_evicted": len(ev.get("workers", {})),
                "model_b_ok": bool(got_b == blob_b),
            }
        finally:
            await cube.stop()

    asyncio.run(_run_http())
    return res


def _print_markdown_summary(report: dict[str, Any]) -> None:
    meta = report["hardware"]
    print("\n## NEXUS v40.0 CHRONOS - Measured Benchmark Summary\n")
    print(f"- **Platform:** `{meta['platform']}` | **ISA:** `{meta['isa_name']}` | **RAM:** `{meta['ram_gb']} GB`")
    print(f"- **Python:** `{meta['python_version']}` | **PyTorch:** `{meta['torch_version']}`")
    print(f"- **Native DLL:** `{meta['native_available']}` | **Cloud OpenCL:** `{meta['cloud_available']}`\n")
    print("| Suite | Status |")
    print("|---|---|")
    for k in (
        "bench_01_native_cpu",
        "bench_02_opencl_gpu",
        "bench_03_sparse_ffn",
        "bench_04_spec_engine",
        "bench_05_diffusion_dit",
        "bench_06_vision_vlm",
        "bench_07_kv_turbo_32k",
        "bench_08_nexter_storage_and_algos",
        "bench_09_zero_trust_cloud_cube",
        "bench_10_disk_context_zero_ram",
        "bench_11_fused_gpu_ffn_and_guard",
        "bench_12_multimodel_serving",
    ):
        print(f"| `{k}` | `{report[k].get('status')}` |")


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS v40.0 CHRONOS 12-suite benchmark harness")
    parser.add_argument("--quick", action="store_true", help="Run smaller shapes for quick sanity checks")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=REPO_ROOT / "bench" / "results" / "v40_chronos.json",
        help="Destination JSON path",
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "suite": "nexus_v40_chronos",
        "quick": bool(args.quick),
        "hardware": _collect_hardware_meta(),
        "bench_01_native_cpu": bench_01_native_cpu(args.quick),
        "bench_02_opencl_gpu": bench_02_opencl_gpu(args.quick),
        "bench_03_sparse_ffn": bench_03_sparse_ffn(args.quick),
        "bench_04_spec_engine": bench_04_spec_engine(args.quick),
        "bench_05_diffusion_dit": bench_05_diffusion_dit(args.quick),
        "bench_06_vision_vlm": bench_06_vision_vlm(args.quick),
        "bench_07_kv_turbo_32k": bench_07_kv_turbo_32k(args.quick),
        "bench_08_nexter_storage_and_algos": bench_08_nexter_storage_and_algos(args.quick),
        "bench_09_zero_trust_cloud_cube": bench_09_zero_trust_cloud_cube(args.quick),
        "bench_10_disk_context_zero_ram": bench_10_disk_context_zero_ram(args.quick),
        "bench_11_fused_gpu_ffn_and_guard": bench_11_fused_gpu_ffn_and_guard(args.quick),
        "bench_12_multimodel_serving": bench_12_multimodel_serving(args.quick),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_markdown_summary(report)
    print(f"\nSaved JSON report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
