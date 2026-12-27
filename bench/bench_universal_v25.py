"""NEXUS v25.0 OMNI-CORE — Reproducible 7-Benchmark Universal Harness.

Writes verified JSON measurements to `bench/results/v25_universal.json` and
prints a Markdown summary table. Zero fabricated values: unavailable backends
(e.g., missing OpenCL library) are recorded explicitly as `{"status": "skipped"}`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import os
import pathlib
import platform
import sys
import time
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


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _collect_hardware_meta() -> dict[str, Any]:
    isa = "unknown"
    native_ok = False
    cloud_ok = False
    try:
        from nexus import native_ffi as ffi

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


def _construct_quant(ffi: Any, w_f32: np.ndarray, qtype: int) -> Any:
    cls = ffi.QuantMatrix
    for name in ("from_float", "from_f32", "encode", "quantize", "from_array"):
        fn = getattr(cls, name, None)
        if callable(fn):
            return fn(w_f32, qtype)
    return cls(w_f32, qtype)


def _construct_x12(ffi: Any, w_bf16: np.ndarray) -> Any:
    return ffi.NexusMatrix.from_bf16_u16(w_bf16, mode=ffi.NEXUS_MODE_X12)


def _call_gemm(obj: Any, x: np.ndarray) -> np.ndarray:
    for name in ("gemm", "matmul", "forward", "__call__"):
        fn = getattr(obj, name, None)
        if callable(fn):
            return np.asarray(fn(x), dtype=np.float32)
    raise AttributeError(f"{type(obj)} has no GEMM method")


# ---------------------------------------------------------------------------
# Benchmark 1: Native Quantized & Lossless CPU Kernels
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

        raw_bf16_fn = getattr(ffi, "gemm_raw_bf16", None)
        if callable(raw_bf16_fn):
            ms_b16_m1 = _median_ms(lambda: raw_bf16_fn(w_bf16, x1), warmup, iters)
            ms_b16_m8 = _median_ms(lambda: raw_bf16_fn(w_bf16, x8), warmup, iters)
        else:
            w_b16_f32 = (w_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            ms_b16_m1 = _median_ms(lambda: x1 @ w_b16_f32.T, warmup, iters)
            ms_b16_m8 = _median_ms(lambda: x8 @ w_b16_f32.T, warmup, iters)

        out["formats"]["BF16"] = {
            "m1_ms": round(ms_b16_m1, 4),
            "m1_gbps": round(bytes_bf16 / (ms_b16_m1 * 1e6), 2),
            "m1_speedup_vs_bf16": 1.0,
            "m8_ms": round(ms_b16_m8, 4),
            "m8_gbps": round(bytes_bf16 / (ms_b16_m8 * 1e6), 2),
            "m8_speedup_vs_bf16": 1.0,
            "bytes_per_weight": 2.0,
        }

        # BF16-X12 lossless
        nm = _construct_x12(ffi, w_bf16)
        x12_bytes = float(getattr(nm, "nbytes", rows * cols * 1.5))
        y1 = _call_gemm(nm, x1)
        m1 = _median_ms(lambda: _call_gemm(nm, x1), warmup, iters)
        m8 = _median_ms(lambda: _call_gemm(nm, x8), warmup, iters)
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

        specs = [
            ("Q8_0", ffi.NEXUS_QTYPE_Q8_0, 34.0 / 32.0),
            ("Q4_0", ffi.NEXUS_QTYPE_Q4_0, 18.0 / 32.0),
            ("Q4_K", ffi.NEXUS_QTYPE_Q4_K, 144.0 / 256.0),
            ("IQ4_XS", ffi.NEXUS_QTYPE_IQ4_XS, 136.0 / 256.0),
        ]
        for label, qtype, bpw in specs:
            qm = _construct_quant(ffi, w_f32, qtype)
            w_bytes = rows * cols * bpw
            y1_q = _call_gemm(qm, x1)
            y8_q = _call_gemm(qm, x8)
            m1_q = _median_ms(lambda: _call_gemm(qm, x1), warmup, iters)
            m8_q = _median_ms(lambda: _call_gemm(qm, x8), warmup, iters)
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
        out["status"] = "ok"
    except Exception as exc:
        out["status"] = "skipped"
        out["reason"] = f"{exc.__class__.__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------
# Benchmark 2: OpenCL 2.0 GPU (`nexus_cloud.dll`)
# ---------------------------------------------------------------------------


def bench_02_opencl_gpu(quick: bool) -> dict[str, Any]:
    try:
        from nexus import native_ffi as ffi

        if not ffi.cloud_available:
            return {"status": "skipped", "reason": "cloud_available is False"}

        rows, cols = (1024, 1024) if quick else (2048, 2048)
        warmup, iters = (2, 6) if quick else (4, 15)
        rng = np.random.default_rng(2)
        w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.03
        w_bf16 = _fp32_to_bf16_u16(w_f32)
        x1 = rng.standard_normal((1, cols), dtype=np.float32)
        x8 = rng.standard_normal((8, cols), dtype=np.float32)
        ref1 = x1 @ w_f32.T
        ref8 = x8 @ w_f32.T

        q4_mat = ffi.QuantMatrix.from_f32(w_f32, ffi.NEXUS_QTYPE_Q4_0)
        q8_mat = ffi.QuantMatrix.from_f32(w_f32, ffi.NEXUS_QTYPE_Q8_0)

        handle = ffi.NexusCloudHandle("gpu://opencl:0")
        results: dict[str, Any] = {"shape": [rows, cols], "gpu_info": handle.gpu_info(), "kernels": {}}
        try:
            tid_bf = handle.put_tensor_bf16(w_bf16, tensor_id=101)
            y1_bf = handle.linear_f32(tid_bf, x1, rows, cols)
            y8_bf = handle.linear_f32(tid_bf, x8, rows, cols)
            m1_bf = _median_ms(lambda: handle.linear_f32(tid_bf, x1, rows, cols), warmup, iters)
            m8_bf = _median_ms(lambda: handle.linear_f32(tid_bf, x8, rows, cols), warmup, iters)
            bf_bytes = rows * cols * 1.5
            results["kernels"]["BF16-X12"] = {
                "m1_ms": round(m1_bf, 4),
                "m1_gbps": round(bf_bytes / (m1_bf * 1e6), 2),
                "m8_ms": round(m8_bf, 4),
                "m8_gbps": round(bf_bytes / (m8_bf * 1e6), 2),
                "m8_amortization_vs_8xm1": round((8.0 * m1_bf) / max(m8_bf, 1e-9), 3),
                "cos_m1": round(_cosine(y1_bf, ref1), 6),
                "cos_m8": round(_cosine(y8_bf, ref8), 6),
            }

            if handle.supports_quant:
                for label, qtype, qmat, bpw in [
                    ("Q4_0", ffi.NEXUS_QTYPE_Q4_0, q4_mat, 18.0 / 32.0),
                    ("Q8_0", ffi.NEXUS_QTYPE_Q8_0, q8_mat, 34.0 / 32.0),
                ]:
                    tid_q = handle.put_tensor_quant(qtype, qmat.data, rows, cols)
                    y1_q = handle.linear_quant_f32(tid_q, qtype, x1, rows, cols)
                    y8_q = handle.linear_quant_f32(tid_q, qtype, x8, rows, cols)
                    m1_q = _median_ms(lambda: handle.linear_quant_f32(tid_q, qtype, x1, rows, cols), warmup, iters)
                    m8_q = _median_ms(lambda: handle.linear_quant_f32(tid_q, qtype, x8, rows, cols), warmup, iters)
                    q_bytes = rows * cols * bpw
                    results["kernels"][label] = {
                        "m1_ms": round(m1_q, 4),
                        "m1_gbps": round(q_bytes / (m1_q * 1e6), 2),
                        "m1_speedup_vs_bf16_x12": round(m1_bf / max(m1_q, 1e-9), 3),
                        "m8_ms": round(m8_q, 4),
                        "m8_gbps": round(q_bytes / (m8_q * 1e6), 2),
                        "m8_speedup_vs_bf16_x12": round(m8_bf / max(m8_q, 1e-9), 3),
                        "m8_amortization_vs_8xm1": round((8.0 * m1_q) / max(m8_q, 1e-9), 3),
                        "cos_m1": round(_cosine(y1_q, ref1), 6),
                        "cos_m8": round(_cosine(y8_q, ref8), 6),
                    }
        finally:
            handle.close()

        # OMNI-SPLIT concurrent GPU + CPU AVX2 execution on 2048x2048 BF16-X12
        split_h = ffi.NexusCloudHandle("gpu://opencl:0?split=60,cpu://avx2:6")
        try:
            tid_s = split_h.put_tensor_bf16(w_bf16, tensor_id=201)
            m1_s = _median_ms(lambda: split_h.linear_f32(tid_s, x1, rows, cols), warmup, iters)
            m8_s = _median_ms(lambda: split_h.linear_f32(tid_s, x8, rows, cols), warmup, iters)
            results["omni_split"] = {
                "tiers": "gpu://opencl:0?split=60,cpu://avx2:6",
                "m1_ms": round(m1_s, 4),
                "m1_gbps": round((rows * cols * 1.5) / (m1_s * 1e6), 2),
                "m8_ms": round(m8_s, 4),
                "m8_gbps": round((rows * cols * 1.5) / (m8_s * 1e6), 2),
            }
        finally:
            split_h.close()

        results["status"] = "ok"
        return results
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Benchmark 3: Dynamic Activation-Sparse FFN (`MobileSparseEngine`)
# ---------------------------------------------------------------------------


def bench_03_sparse_ffn(quick: bool) -> dict[str, Any]:
    hidden, inter = (512, 2048) if quick else (1024, 4096)
    batch_m = 4
    warmup, iters = (2, 5) if quick else (3, 12)
    rng = np.random.default_rng(3)
    w_gate = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
    w_up = rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03
    w_down_cols = np.ascontiguousarray(rng.standard_normal((inter, hidden), dtype=np.float32) * 0.03)

    # Realistic sparse activation (approx 85% small magnitudes -> natural ReLU/SwiGLU sparsity).
    x = rng.standard_normal((batch_m, hidden), dtype=np.float32)
    mask = rng.random((batch_m, hidden)) < 0.80
    x[mask] *= 0.02

    try:
        from nexus import native_ffi as ffi

        if not ffi.native_available:
            return {"status": "skipped", "reason": "native_available is False"}

        res: dict[str, Any] = {"shape": [hidden, inter], "batch_m": batch_m, "status": "ok"}

        tau_sp = 0.08
        y_d_arr, act_d = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=0.0)
        y_s_arr, act_s = ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=tau_sp)
        sparsity_pct = (1.0 - float(act_s) / max(float(act_d), 1.0)) * 100.0

        ms_d = _median_ms(lambda: ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=0.0), warmup, iters)
        ms_s = _median_ms(lambda: ffi.sparse_ffn_f32(w_gate, w_up, w_down_cols, x, tau=tau_sp), warmup, iters)
        res["fp32"] = {
            "tau": tau_sp,
            "dense_ms": round(ms_d, 4),
            "sparse_ms": round(ms_s, 4),
            "speedup": round(ms_d / max(ms_s, 1e-9), 3),
            "active_neurons": int(act_s),
            "total_neurons": int(act_d),
            "sparsity_pct": round(sparsity_pct, 2),
            "cos_vs_dense": round(_cosine(y_s_arr, y_d_arr), 6),
        }

        qg = _construct_quant(ffi, w_gate, ffi.NEXUS_QTYPE_Q4_0).data
        qu = _construct_quant(ffi, w_up, ffi.NEXUS_QTYPE_Q4_0).data
        qd = _construct_quant(ffi, w_down_cols, ffi.NEXUS_QTYPE_Q4_0).data
        y_qd_arr, q_act_d = ffi.sparse_ffn_q4_0(qg, qu, qd, hidden, inter, x, tau=0.0)
        y_qs_arr, q_act_s = ffi.sparse_ffn_q4_0(qg, qu, qd, hidden, inter, x, tau=tau_sp)
        q_sp_pct = (1.0 - float(q_act_s) / max(float(q_act_d), 1.0)) * 100.0

        ms_qd = _median_ms(lambda: ffi.sparse_ffn_q4_0(qg, qu, qd, hidden, inter, x, tau=0.0), warmup, iters)
        ms_qs = _median_ms(lambda: ffi.sparse_ffn_q4_0(qg, qu, qd, hidden, inter, x, tau=tau_sp), warmup, iters)
        res["q4_0"] = {
            "tau": tau_sp,
            "dense_ms": round(ms_qd, 4),
            "sparse_ms": round(ms_qs, 4),
            "speedup": round(ms_qd / max(ms_qs, 1e-9), 3),
            "active_neurons": int(q_act_s),
            "total_neurons": int(q_act_d),
            "sparsity_pct": round(q_sp_pct, 2),
            "cos_vs_dense": round(_cosine(y_qs_arr, y_qd_arr), 6),
        }
        return res
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Benchmark 4: Zero-Draft-Model `KL == 0` Speculative Engine
# ---------------------------------------------------------------------------


def bench_04_spec_engine(quick: bool) -> dict[str, Any]:
    try:
        from nexus.spec_engine import NexusSpecEngine
    except Exception as exc:
        return {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    n_new = 32 if quick else 64
    delay_s = 0.0015 if quick else 0.002
    streams = {
        "structured_code": [10, 20, 30, 40, 50, 60, 70, 80] * 4,
        "mixed_stream": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 9, 10, 1, 2, 3, 4, 5, 6, 11, 12],
    }

    results: dict[str, Any] = {"status": "ok", "streams": {}}
    for name, base_stream in streams.items():
        cycle = base_stream[:8] if name == "structured_code" else base_stream[:10]
        prompt = list(base_stream)

        def _oracle(seq: list[int]) -> int:
            last = seq[-1]
            if last in cycle:
                return cycle[(cycle.index(last) + 1) % len(cycle)]
            return cycle[0]

        verify_calls = 0

        vocab = 128

        def _batch_logits_fn(prefix: list[int], draft: list[int]) -> np.ndarray:
            nonlocal verify_calls
            verify_calls += 1
            time.sleep(delay_s)
            rows: list[np.ndarray] = []
            cur = list(prefix)
            for tok in draft:
                nxt = _oracle(cur)
                row = np.full(vocab, -10.0, dtype=np.float32)
                row[nxt] = 10.0
                rows.append(row)
                cur.append(tok)
            nxt = _oracle(cur)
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
        engine = NexusSpecEngine(max_draft=8)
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
            "acceptance_rate": round(float(st.get("acceptance_rate", max(0.0, (tpv - 1.0) / 8.0))), 4),
            "exact_match_rate": round(exact / max(n_new, 1), 4),
        }
    return results


# ---------------------------------------------------------------------------
# Benchmark 5: 12-Layer Video-DiT (20 Denoising Steps)
# ---------------------------------------------------------------------------


def bench_05_diffusion_dit(quick: bool) -> dict[str, Any]:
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

    return {
        "status": "ok",
        "layers": 12,
        "dim": dim,
        "tokens": n_tok,
        "steps": n_steps,
        "baseline_ms": round(base_ms, 2),
        "accelerated_ms": round(acc_ms, 2),
        "speedup": round(base_ms / max(acc_ms, 1e-9), 3),
        "latent_cosine": round(_cosine(x_acc.numpy(), x_base.numpy()), 6),
    }


# ---------------------------------------------------------------------------
# Benchmark 6: Vision / VLM & Video Understanding
# ---------------------------------------------------------------------------


def bench_06_vision_vlm(quick: bool) -> dict[str, Any]:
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
    x_small = torch.randn(1, n_small, dim)
    attn_small = torch.rand(1, n_small)

    results: dict[str, Any] = {"status": "ok", "methods": {}}
    with torch.no_grad():
        base_large_ms = _median_ms(lambda: vit_block(x_large), 2, 8)
        base_small_ms = _median_ms(lambda: vit_block(x_small), 2, 8)

        # VisionZip
        def _run_vz() -> torch.Tensor:
            out = visionzip_compress(
                x_large,
                **_filter_kwargs(
                    visionzip_compress,
                    {"attn_scores": attn_large, "dominant_k": n_large // 4, "contextual_k": n_large // 12, "target_tokens": n_large // 3},
                ),
            )
            tok = out[0] if isinstance(out, tuple) else out
            return vit_block(tok)

        vz_tok = visionzip_compress(
            x_large,
            **_filter_kwargs(
                visionzip_compress,
                {"attn_scores": attn_large, "dominant_k": n_large // 4, "contextual_k": n_large // 12, "target_tokens": n_large // 3},
            ),
        )
        vz_n = (vz_tok[0] if isinstance(vz_tok, tuple) else vz_tok).shape[-2]
        vz_ms = _median_ms(_run_vz, 2, 8)
        results["methods"]["VisionZip"] = {
            "tokens_in": n_large,
            "tokens_out": int(vz_n),
            "token_reduction_pct": round((1.0 - vz_n / n_large) * 100.0, 2),
            "baseline_ms": round(base_large_ms, 3),
            "accel_ms": round(vz_ms, 3),
            "speedup": round(base_large_ms / max(vz_ms, 1e-9), 3),
        }

        # Bipartite ToMe
        def _run_tome() -> torch.Tensor:
            out = tome_bipartite_merge(
                x_large, **_filter_kwargs(tome_bipartite_merge, {"r": n_large // 3, "num_merge": n_large // 3})
            )
            tok = out[0] if isinstance(out, tuple) else out
            return vit_block(tok)

        tm_tok = tome_bipartite_merge(
            x_large, **_filter_kwargs(tome_bipartite_merge, {"r": n_large // 3, "num_merge": n_large // 3})
        )
        tm_n = (tm_tok[0] if isinstance(tm_tok, tuple) else tm_tok).shape[-2]
        tm_ms = _median_ms(_run_tome, 2, 8)
        results["methods"]["Bipartite_ToMe"] = {
            "tokens_in": n_large,
            "tokens_out": int(tm_n),
            "token_reduction_pct": round((1.0 - tm_n / n_large) * 100.0, 2),
            "baseline_ms": round(base_large_ms, 3),
            "accel_ms": round(tm_ms, 3),
            "speedup": round(base_large_ms / max(tm_ms, 1e-9), 3),
        }

        # FastV
        def _run_fv() -> torch.Tensor:
            out = fastv_prune_tokens(
                x_small, attn_small, **_filter_kwargs(fastv_prune_tokens, {"keep_ratio": 0.5, "keep_k": n_small // 2})
            )
            tok = out[0] if isinstance(out, tuple) else out
            return vit_block(tok)

        fv_tok = fastv_prune_tokens(
            x_small, attn_small, **_filter_kwargs(fastv_prune_tokens, {"keep_ratio": 0.5, "keep_k": n_small // 2})
        )
        fv_n = (fv_tok[0] if isinstance(fv_tok, tuple) else fv_tok).shape[-2]
        fv_ms = _median_ms(_run_fv, 2, 8)
        results["methods"]["FastV"] = {
            "tokens_in": n_small,
            "tokens_out": int(fv_n),
            "token_reduction_pct": round((1.0 - fv_n / n_small) * 100.0, 2),
            "baseline_ms": round(base_small_ms, 3),
            "accel_ms": round(fv_ms, 3),
            "speedup": round(base_small_ms / max(fv_ms, 1e-9), 3),
        }

        # 16-frame temporal video dedup [16, 196, dim] (realistic static background + moving object patches)
        base_v = torch.randn(1, n_small, dim)
        frames = base_v.repeat(16, 1, 1) + 1e-3 * torch.randn(16, n_small, dim)
        # Simulate localized motion in 12% of patches on non-keyframes
        for t in range(1, 16):
            if t % 8 != 0:
                frames[t, : n_small // 8, :] = torch.randn(n_small // 8, dim)
        vid_base_ms = _median_ms(lambda: vit_block(frames), 2, 6)

        def _run_td() -> torch.Tensor:
            packed_tok, _meta, _st = temporal_dedup_frames(frames, cos_thresh=0.92, keyframe_interval=8)
            return vit_block(packed_tok)

        packed_tok, _meta, td_stats = temporal_dedup_frames(frames, cos_thresh=0.92, keyframe_interval=8)
        vid_acc_ms = _median_ms(_run_td, 2, 6)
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

    return results


# ---------------------------------------------------------------------------
# Benchmark 7: Long-Context KV Cache (32K tokens, head_dim=128, page_size=64)
# ---------------------------------------------------------------------------


def bench_07_kv_turbo_32k(quick: bool) -> dict[str, Any]:
    seq_len = 4096 if quick else 32768
    head_dim = 128
    page_size = 64
    num_pages = seq_len // page_size
    rng = np.random.default_rng(7)
    k = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    v = rng.standard_normal((seq_len, head_dim), dtype=np.float32) * 0.25
    q = rng.standard_normal((head_dim,), dtype=np.float32)
    q = q / np.linalg.norm(q)
    # Place high-similarity landmark keys in 2 pages to expose real prunable pages.
    k[:page_size] += q[None, :] * 4.0
    k[seq_len // 2 : seq_len // 2 + page_size] += q[None, :] * 3.5

    inv_sqrt_d = 1.0 / float(np.sqrt(head_dim))
    fp16_mb = (k.size + v.size) * 2.0 / (1024.0 ** 2)

    def _exact_attn() -> np.ndarray:
        scores = (k @ q) * inv_sqrt_d
        scores -= np.max(scores)
        p = np.exp(scores)
        p /= np.sum(p)
        return p @ v

    o_exact = _exact_attn()
    exact_ms = _median_ms(_exact_attn, 2, 10)

    res: dict[str, Any] = {
        "status": "ok",
        "seq_len": seq_len,
        "head_dim": head_dim,
        "page_size": page_size,
        "fp16_mb": round(fp16_mb, 3),
        "exact_unpruned_ms": round(exact_ms, 4),
        "modes": {},
    }

    try:
        from nexus.kv_turbo import NexusKvTurbo

        for mode in ("fwht_q4", "k8v4"):
            kv = NexusKvTurbo(
                **_filter_kwargs(
                    NexusKvTurbo.__init__,
                    {"mode": mode, "head_dim": head_dim, "page_size": page_size, "max_seq_len": seq_len},
                )
            )
            if hasattr(kv, "append"):
                kv.append(k, v)
            elif hasattr(kv, "update"):
                kv.update(k, v)
            elif hasattr(kv, "encode"):
                kv.encode(k, v)

            mem_bytes = None
            for attr in ("memory_bytes", "nbytes", "size_bytes"):
                val = getattr(kv, attr, None)
                if callable(val):
                    mem_bytes = int(val())
                    break
                if isinstance(val, (int, float)):
                    mem_bytes = int(val)
                    break
            mem_mb = (mem_bytes / (1024.0 ** 2)) if mem_bytes is not None else None
            res_m = kv.attend(q, use_cert_prune=False)
            o_m = np.asarray(res_m[0] if isinstance(res_m, tuple) else res_m, dtype=np.float32)
            res["modes"][mode] = {
                "memory_mb": round(mem_mb, 3) if mem_mb is not None else None,
                "compression_vs_fp16": round(fp16_mb / mem_mb, 3) if mem_mb else None,
                "max_abs_err": round(float(np.max(np.abs(o_m - o_exact))), 6),
                "cos_vs_exact": round(_cosine(o_m, o_exact), 6),
            }
    except Exception as exc:
        res["modes_error"] = f"{exc.__class__.__name__}: {exc}"

    try:
        from nexus import native_ffi as ffi

        if ffi.native_available:
            k_pages = k.reshape(num_pages, page_size, head_dim)
            k_means = np.mean(k_pages, axis=1).astype(np.float32)
            radii = np.max(np.linalg.norm(k_pages - k_means[:, None, :], axis=2), axis=1).astype(np.float32)
            eps_mass = 1e-3

            def _cert_attn() -> tuple[np.ndarray, int]:
                keep = ffi.cert_prune_kv_pages(
                    q, k_means, radii, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d
                )
                keep_idx = np.asarray(keep, dtype=np.int64)
                k_sub = k_pages[keep_idx].reshape(-1, head_dim)
                v_sub = v.reshape(num_pages, page_size, head_dim)[keep_idx].reshape(-1, head_dim)
                scores = (k_sub @ q) * inv_sqrt_d
                scores -= np.max(scores)
                p = np.exp(scores)
                p /= np.sum(p)
                return p @ v_sub, int(keep_idx.size)

            o_cert, kept_pages = _cert_attn()
            cert_ms = _median_ms(_cert_attn, 2, 10)
            res["cert_prune"] = {
                "regime": "iid_unclustered_worst_case",
                "eps_mass": eps_mass,
                "pages_total": num_pages,
                "pages_kept": kept_pages,
                "pruned_pct": round((1.0 - kept_pages / num_pages) * 100.0, 2),
                "latency_ms": round(cert_ms, 4),
                "speedup": round(exact_ms / max(cert_ms, 1e-9), 3),
                "max_abs_err": round(float(np.max(np.abs(o_cert - o_exact))), 6),
            }

            # Clustered semantic KV-page regime (representative of real long-context pages)
            page_centers = rng.standard_normal((num_pages, head_dim), dtype=np.float32) * 0.45
            page_centers[0] = q * 3.5
            page_centers[num_pages // 2] = q * 3.2
            kc = page_centers[:, None, :] + rng.standard_normal((num_pages, page_size, head_dim), dtype=np.float32) * 0.04
            kc_flat = kc.reshape(seq_len, head_dim)
            kc_means = np.mean(kc, axis=1).astype(np.float32)
            kc_radii = np.max(np.linalg.norm(kc - kc_means[:, None, :], axis=2), axis=1).astype(np.float32)

            def _exact_clustered() -> np.ndarray:
                sc = (kc_flat @ q) * inv_sqrt_d
                sc -= np.max(sc)
                p = np.exp(sc)
                p /= np.sum(p)
                return p @ v

            def _cert_clustered() -> tuple[np.ndarray, int]:
                keep = ffi.cert_prune_kv_pages(
                    q, kc_means, kc_radii, page_size=page_size, eps_mass=eps_mass, inv_sqrt_d=inv_sqrt_d
                )
                ki = np.asarray(keep, dtype=np.int64)
                ks = kc[ki].reshape(-1, head_dim)
                vs = v.reshape(num_pages, page_size, head_dim)[ki].reshape(-1, head_dim)
                sc = (ks @ q) * inv_sqrt_d
                sc -= np.max(sc)
                p = np.exp(sc)
                p /= np.sum(p)
                return p @ vs, int(ki.size)

            oc_exact = _exact_clustered()
            oc_cert, kc_kept = _cert_clustered()
            ec_ms = _median_ms(_exact_clustered, 2, 10)
            cc_ms = _median_ms(_cert_clustered, 2, 10)
            res["cert_prune_clustered"] = {
                "regime": "semantic_clustered_pages",
                "eps_mass": eps_mass,
                "pages_total": num_pages,
                "pages_kept": kc_kept,
                "pruned_pct": round((1.0 - kc_kept / num_pages) * 100.0, 2),
                "exact_ms": round(ec_ms, 4),
                "latency_ms": round(cc_ms, 4),
                "speedup": round(ec_ms / max(cc_ms, 1e-9), 3),
                "max_abs_err": round(float(np.max(np.abs(oc_cert - oc_exact))), 6),
            }
        else:
            res["cert_prune"] = {"status": "skipped", "reason": "native_available() is False"}
    except Exception as exc:
        res["cert_prune"] = {"status": "skipped", "reason": f"{exc.__class__.__name__}: {exc}"}

    return res


def _print_markdown_summary(report: dict[str, Any]) -> None:
    meta = report["hardware"]
    print("\n## NEXUS v25.0 OMNI-CORE — Measured Benchmark Summary\n")
    print(f"- **Platform:** `{meta['platform']}` | **ISA:** `{meta['isa_name']}` | **RAM:** `{meta['ram_gb']} GB`")
    print(f"- **Python:** `{meta['python_version']}` | **PyTorch:** `{meta['torch_version']}`")
    print(f"- **Native DLL:** `{meta['native_available']}` | **Cloud OpenCL:** `{meta['cloud_available']}`\n")
    print("| Suite | Status | Headline |")
    print("|---|---|---|")
    b1 = report["bench_01_native_cpu"]
    print(f"| 1. Native CPU (`{b1.get('shape')}`) | `{b1.get('status')}` | formats={list(b1.get('formats', {}).keys())} |")
    b2 = report["bench_02_opencl_gpu"]
    print(f"| 2. OpenCL 2.0 GPU | `{b2.get('status')}` | kernels={list(b2.get('kernels', {}).keys())} |")
    b3 = report["bench_03_sparse_ffn"]
    print(f"| 3. Sparse FFN | `{b3.get('status')}` | fp32_speedup={b3.get('fp32', {}).get('speedup')}x |")
    b4 = report["bench_04_spec_engine"]
    s_code = b4.get("streams", {}).get("structured_code", {})
    print(f"| 4. Spec Engine (`KL == 0`) | `{b4.get('status')}` | structured={s_code.get('speedup')}x tpv={s_code.get('tokens_per_verify')} |")
    b5 = report["bench_05_diffusion_dit"]
    print(f"| 5. Video-DiT (12L, 20 steps) | `{b5.get('status')}` | speedup={b5.get('speedup')}x cos={b5.get('latent_cosine')} |")
    b6 = report["bench_06_vision_vlm"]
    print(f"| 6. Vision / Video | `{b6.get('status')}` | methods={list(b6.get('methods', {}).keys())} |")
    b7 = report["bench_07_kv_turbo_32k"]
    cp = b7.get("cert_prune", {})
    print(f"| 7. KV Turbo (`{b7.get('seq_len')}`) | `{b7.get('status')}` | pruned={cp.get('pruned_pct')}% speedup={cp.get('speedup')}x |")


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS v25.0 OMNI-CORE universal benchmark suite")
    parser.add_argument("--quick", action="store_true", help="Run smaller shapes for quick sanity checks")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=REPO_ROOT / "bench" / "results" / "v25_universal.json",
        help="Destination JSON path",
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "suite": "nexus_v25_universal",
        "quick": bool(args.quick),
        "hardware": _collect_hardware_meta(),
        "bench_01_native_cpu": bench_01_native_cpu(args.quick),
        "bench_02_opencl_gpu": bench_02_opencl_gpu(args.quick),
        "bench_03_sparse_ffn": bench_03_sparse_ffn(args.quick),
        "bench_04_spec_engine": bench_04_spec_engine(args.quick),
        "bench_05_diffusion_dit": bench_05_diffusion_dit(args.quick),
        "bench_06_vision_vlm": bench_06_vision_vlm(args.quick),
        "bench_07_kv_turbo_32k": bench_07_kv_turbo_32k(args.quick),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_markdown_summary(report)
    print(f"\nSaved JSON report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
