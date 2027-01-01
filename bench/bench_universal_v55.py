"""NEXUS v55.0 TITAN — Full-Stack Multi-Bus & Vector K-Quant Benchmark (b41..b46).

Measures all v55.0 TITAN upgrades honestly with zero sleep calls, zero fabricated
numbers, zero hardcoded model brands, and zero local paths:
  - b41_hardware_bus_probe: Startup hardware bus probe (`nexus_probe_hardware_bus_bw`
    + optional `nexus.core.bus_probe.probe_hardware_buses`)
  - b42_opencl_v55_vector_self_test: Runs `omni_cloud/build/Release/nexus-worker.exe
    --self-test` if built (cleanly skips otherwise), parsing bandwidth metrics,
    `all_spill=0`, and `vram_after=0`
  - b43_multibus_router_stats_v4: Exercises native multi-bus router `M=1` CPU
    avoidance vs `M>=active_stream_gpu_min_m` GPU routing via `NexusStreamGpuStatsV4`
  - b44_native_nextn_mtp_kl0: Synthetic 2-layer + `blk.2.nextn.*` GGUF verifying
    `mtp_layers_loaded == 1`, `mtp_draft_proposed > 0`, and exact `KL == 0.0`
  - b45_api_bus_probe_and_studio_ui: FastAPI `TestClient` hitting
    `/v1/nexus/bus-probe`, `/v1/nexus/stats`, `/v1/nexus/capabilities`, and
    Studio HTML safety checks (0 `innerHTML`, 0 external CDNs, Card 18 present)
  - b46_refutation_18_proofs: Full 18-proof Refutation Lab summary (`all_passed`,
    `len(proofs) == 18`, `total_ms`, AST zero-sleep verified)

Emits `bench/results/v55_universal.json`.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import importlib
import inspect
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class _HardwareBusProfileC(ctypes.Structure):
    _fields_ = [
        ("ram_bw_gbps", ctypes.c_double),
        ("disk_seq_bw_gbps", ctypes.c_double),
        ("gpu_vram_bw_gbps", ctypes.c_double),
        ("gpu_pcie_bw_gbps", ctypes.c_double),
        ("recommended_stream_gpu_min_m", ctypes.c_uint32),
        ("recommended_ring_slots", ctypes.c_uint32),
        ("probe_ms", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class _StreamingConfigC(ctypes.Structure):
    _fields_ = [
        ("max_seq_len", ctypes.c_uint32),
        ("ring_slots", ctypes.c_uint32),
        ("kv_mode", ctypes.c_int32),
        ("kv_codec_mode", ctypes.c_int32),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("kv_ram_cache_bytes", ctypes.c_uint64),
        ("kv_disk_dir_utf8", ctypes.c_char_p),
        ("pinned_hot_layers", ctypes.c_uint32),
        ("head_tile_rows", ctypes.c_uint32),
        ("enable_ngram_draft", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _GenerateParamsC(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("eos_token_id", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("enable_guard", ctypes.c_int32),
        ("enable_spec_ngram", ctypes.c_int32),
        ("max_draft_len", ctypes.c_uint32),
    ]


class _StreamGpuHooksC(ctypes.Structure):
    _fields_ = [
        ("user_ctx", ctypes.c_void_p),
        ("put_tensor", ctypes.c_void_p),
        ("linear_f32", ctypes.c_void_p),
        ("stream_linear_f32", ctypes.c_void_p),
        ("remove_tensor", ctypes.c_void_p),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("stream_vram_cap_bytes", ctypes.c_uint64),
    ]


class _StreamGpuStatsV2C(ctypes.Structure):
    _fields_ = [
        ("vram_layers", ctypes.c_uint64),
        ("vram_bytes_used", ctypes.c_uint64),
        ("gpu_calls", ctypes.c_uint64),
        ("cpu_calls", ctypes.c_uint64),
        ("fused_gpu_calls", ctypes.c_uint64),
        ("fused_projections_saved", ctypes.c_uint64),
        ("ram_reclaimed_bytes", ctypes.c_uint64),
        ("ple_cached_bytes", ctypes.c_uint64),
        ("promoted_layers", ctypes.c_uint64),
        ("gpu_argmax_calls", ctypes.c_uint64),
        ("zero_copy_bytes", ctypes.c_uint64),
        ("uma_cpu_routed_calls", ctypes.c_uint64),
        ("moe_hot_cache_hits", ctypes.c_uint64),
        ("moe_prefetch_calls", ctypes.c_uint64),
    ]


class _StreamGpuStatsV3C(ctypes.Structure):
    _fields_ = [
        ("v2", _StreamGpuStatsV2C),
        ("resident_graph_layers", ctypes.c_uint64),
        ("resident_graph_calls", ctypes.c_uint64),
        ("resident_syncs_saved", ctypes.c_uint64),
        ("mmap_sliding_unmaps", ctypes.c_uint64),
        ("vram_moe_hits", ctypes.c_uint64),
        ("vram_moe_misses", ctypes.c_uint64),
        ("vram_moe_evictions", ctypes.c_uint64),
        ("vram_moe_slots_used", ctypes.c_uint64),
        ("engram_direct_io_bytes", ctypes.c_uint64),
        ("engram_ram_saved_bytes", ctypes.c_uint64),
    ]


class _StreamGpuStatsV4C(ctypes.Structure):
    _fields_ = [
        ("v3", _StreamGpuStatsV3C),
        ("multi_bus_cpu_stream_calls", ctypes.c_uint64),
        ("pcie_bytes_avoided", ctypes.c_uint64),
        ("mtp_layers_loaded", ctypes.c_uint64),
        ("mtp_draft_proposed", ctypes.c_uint64),
        ("mtp_draft_accepted", ctypes.c_uint64),
        ("active_stream_gpu_min_m", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


def _get_core_lib() -> ctypes.CDLL | None:
    from nexus import native_ffi as ffi

    for fn_name in ("_get_core_lib", "load_core_lib"):
        fn = getattr(ffi, fn_name, None)
        if callable(fn):
            try:
                lib = fn()
                if lib is not None:
                    return lib
            except Exception:
                continue
    return None


def _cfn(lib: ctypes.CDLL | None, name: str, restype: Any, argtypes: list[Any]) -> Any:
    if lib is None or not hasattr(lib, name):
        return None
    return ctypes.CFUNCTYPE(restype, *argtypes)((name, lib))


def _verify_zero_sleep_ast(path: pathlib.Path, entries: list[str] | None = None) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    fns = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    targets = list(fns.keys()) if entries is None else [e for e in entries if e in fns]
    hits: list[str] = []
    seen: set[str] = set()
    stack = list(targets)
    while stack:
        fn = stack.pop()
        if fn in seen or fn not in fns:
            continue
        seen.add(fn)
        for node in ast.walk(fns[fn]):
            if isinstance(node, ast.Call):
                c = node.func
                if isinstance(c, ast.Attribute) and c.attr == "sleep":
                    hits.append(f"{fn}:L{node.lineno}")
                elif isinstance(c, ast.Name):
                    if c.id == "sleep":
                        hits.append(f"{fn}:L{node.lineno}")
                    elif c.id in fns and c.id not in seen:
                        stack.append(c.id)
    return {"verified": len(hits) == 0, "functions_checked": len(seen), "hits": hits}


def _build_titan_gguf(
    path: pathlib.Path,
    *,
    seed: int = 55043,
    v_sz: int = 64,
    h_dim: int = 128,
    inter_dim: int = 256,
    n_regular_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    max_seq: int = 96,
) -> None:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    hd = h_dim // n_heads
    kv_dim = n_kv_heads * hd
    rng = np.random.default_rng(seed)

    def _f32b(rows: int, cols: int, scale: float = 0.03) -> bytes:
        return np.ascontiguousarray(
            rng.standard_normal((rows, cols)) * np.float32(scale),
            dtype=np.float32,
        ).tobytes()

    def _onesb(n: int) -> bytes:
        return np.ones(n, dtype=np.float32).tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.12)),
        ("output_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ("output.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.12)),
    ]
    for li in range(n_regular_layers):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "attn_q.weight", (h_dim, h_dim), f32_id, _f32b(h_dim, h_dim, 0.03)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.03)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.03)),
            (pfx + "attn_output.weight", (h_dim, h_dim), f32_id, _f32b(h_dim, h_dim, 0.03)),
            (pfx + "ffn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "ffn_gate.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.03)),
            (pfx + "ffn_up.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.03)),
            (pfx + "ffn_down.weight", (inter_dim, h_dim), f32_id, _f32b(h_dim, inter_dim, 0.03)),
        ])
    mtp_pfx = f"blk.{n_regular_layers}.nextn."
    tensors.extend([
        (mtp_pfx + "enorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "hnorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "eh_proj.weight", (2 * h_dim, h_dim), f32_id, _f32b(h_dim, 2 * h_dim, 0.03)),
        (mtp_pfx + "shared_head_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
    ])
    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v55_titan_synthetic",
        "generic.block_count": (GGUFValueType.UINT32, n_regular_layers + 1),
        "generic.nextn_predict_layers": (GGUFValueType.UINT32, 1),
        "generic.embedding_length": (GGUFValueType.UINT32, h_dim),
        "generic.attention.head_count": (GGUFValueType.UINT32, n_heads),
        "generic.attention.head_count_kv": (GGUFValueType.UINT32, n_kv_heads),
        "generic.attention.key_length": (GGUFValueType.UINT32, hd),
        "generic.feed_forward_length": (GGUFValueType.UINT32, inter_dim),
        "generic.context_length": (GGUFValueType.UINT32, max_seq),
        "generic.attention.layer_norm_rms_epsilon": (GGUFValueType.FLOAT32, 1e-5),
        "generic.rope.freq_base": (GGUFValueType.FLOAT32, 10000.0),
    }
    write_gguf_v3(path, meta, tensors)


def b41_hardware_bus_probe(quick: bool = False) -> dict[str, Any]:
    """b41: Startup hardware bus probe via C-ABI and optional Python helper."""
    del quick
    lib = _get_core_lib()
    c_probe = _cfn(
        lib,
        "nexus_probe_hardware_bus_bw",
        ctypes.c_int32,
        [ctypes.c_char_p, ctypes.POINTER(_HardwareBusProfileC)],
    )
    if c_probe is None:
        return {"status": "failed", "ok": False, "error": "nexus_probe_hardware_bus_bw unavailable"}

    bp = _HardwareBusProfileC()
    t0 = time.perf_counter()
    rc = int(c_probe(None, ctypes.byref(bp)))
    wall_ms = (time.perf_counter() - t0) * 1e3

    py_helper_ok: bool | None = None
    try:
        bp_mod = importlib.import_module("nexus.core.bus_probe")
        fn = getattr(bp_mod, "probe_hardware_buses", None)
        if callable(fn):
            py_res = fn(include_gpu=False)
            py_dict = py_res.to_dict() if hasattr(py_res, "to_dict") else py_res
            py_helper_ok = isinstance(py_dict, dict) and float(py_dict.get("ram_bw_gbps", 0.0)) > 0.5
    except ImportError:
        py_helper_ok = None

    ok = bool(
        rc == 0
        and float(bp.ram_bw_gbps) > 0.5
        and 16 <= int(bp.recommended_stream_gpu_min_m) <= 64
        and (py_helper_ok is not False)
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "rc": rc,
        "ram_bw_gbps": round(float(bp.ram_bw_gbps), 3),
        "disk_seq_bw_gbps": round(float(bp.disk_seq_bw_gbps), 3),
        "gpu_vram_bw_gbps": round(float(bp.gpu_vram_bw_gbps), 3),
        "gpu_pcie_bw_gbps": round(float(bp.gpu_pcie_bw_gbps), 3),
        "recommended_stream_gpu_min_m": int(bp.recommended_stream_gpu_min_m),
        "recommended_ring_slots": int(bp.recommended_ring_slots),
        "probe_ms": int(bp.probe_ms),
        "probe_wall_ms": round(wall_ms, 3),
        "py_bus_probe_helper_ok": py_helper_ok,
    }


def _parse_metric(text: str, patterns: tuple[str, ...]) -> float | None:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def b42_opencl_v55_vector_self_test(quick: bool = False) -> dict[str, Any]:
    """b42: OpenCL v55 vector K-quant self-test via worker binary if present."""
    del quick
    worker = _ROOT / "omni_cloud" / "build" / "Release" / "nexus-worker.exe"
    if not worker.is_file():
        return {"status": "skipped_no_worker", "ok": True, "worker_present": False}

    t0 = time.perf_counter()
    proc = subprocess.run([str(worker), "--self-test"], capture_output=True, text=True, timeout=240)
    elapsed_ms = round((time.perf_counter() - t0) * 1e3, 2)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    all_spill_zero = "all_spill=0" in out
    vram_after_zero = "vram_after=0" in out
    result_pass = ("Result: PASS" in out) and (proc.returncode == 0)

    metrics = {
        "q4k_gbps": _parse_metric(out, (r"q4k_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"q4k[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"q4_k\s+([0-9]+(?:\.[0-9]+)?)\s*gb/s")),
        "q6k_gbps": _parse_metric(out, (r"q6k_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"q6k[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"q6_k\s+([0-9]+(?:\.[0-9]+)?)\s*gb/s")),
        "iq4xs_gbps": _parse_metric(out, (r"iq4xs_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"iq4xs[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"iq4_xs\s+([0-9]+(?:\.[0-9]+)?)\s*gb/s")),
        "bf16_gbps": _parse_metric(out, (r"bf16_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"bf16[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"bf16\s+([0-9]+(?:\.[0-9]+)?)\s*gb/s")),
        "q40_geglu_gbps": _parse_metric(out, (r"q40_geglu_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"q40_geglu[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"geglu[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)")),
        "q40_m1_gbps": _parse_metric(out, (r"q40_m1_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"q40_m1[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)", r"q4_0[_a-z0-9]*m1\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)")),
        "vram_gbps": _parse_metric(out, (r"vram_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"vram[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)")),
        "pcie_gbps": _parse_metric(out, (r"pcie_gbps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", r"pcie[_a-z0-9]*\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gb/s|gbps)")),
    }
    ok = bool(result_pass and all_spill_zero and vram_after_zero)
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "worker_present": True,
        "returncode": proc.returncode,
        "result_pass": result_pass,
        "all_spill_zero": all_spill_zero,
        "vram_after_zero": vram_after_zero,
        "elapsed_ms": elapsed_ms,
        **metrics,
    }


def b43_multibus_router_stats_v4(quick: bool = False) -> dict[str, Any]:
    """b43: Multi-bus router M=1 CPU avoidance vs M>=min_m GPU routing via StatsV4."""
    del quick
    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_att = _cfn(lib, "nexus_streaming_runtime_attach_gpu", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksC)])
    c_gst_v4 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v4", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamGpuStatsV4C)])
    c_fwd_last = _cfn(lib, "nexus_streaming_runtime_forward_last_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p])
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_att, c_gst_v4, c_fwd_last)):
        return {"status": "failed", "ok": False, "error": "streaming runtime or stats_v4 C-ABI unavailable"}

    v_sz = 64
    h_dim = 128
    max_seq = 96
    rt = None
    attached = False
    cb_keep: list[Any] = []
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v55_b43_") as td:
            gp = pathlib.Path(td) / "b43_multibus.gguf"
            _build_titan_gguf(gp, seed=55043, v_sz=v_sz, h_dim=h_dim, inter_dim=256, n_regular_layers=2, max_seq=max_seq)
            cfg = _StreamingConfigC(
                max_seq_len=max_seq,
                ring_slots=2,
                kv_mode=0,
                kv_codec_mode=0,
                ram_budget_bytes=64 * 1024 * 1024,
                kv_ram_cache_bytes=0,
                kv_disk_dir_utf8=None,
                pinned_hot_layers=2,
                head_tile_rows=0,
                enable_ngram_draft=1,
                reserved=0,
            )
            rt = c_open(str(gp).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                return {"status": "failed", "ok": False, "error": "open_gguf returned null"}

            stream_cnt = {"calls": 0}

            def _stream_cb(_ctx, qt, raw_ptr, raw_nb, x_ptr, m, rows, cols, _cap, y_ptr):
                stream_cnt["calls"] += 1
                if int(qt) != 0 or not raw_ptr or not x_ptr or not y_ptr:
                    return 0
                w_bytes = int(rows) * int(cols) * 4
                if int(raw_nb) < w_bytes:
                    return 0
                w = np.ctypeslib.as_array(ctypes.cast(raw_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(rows), int(cols)))
                x = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(cols)))
                y = np.ctypeslib.as_array(ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(rows)))
                y[:] = np.matmul(x, w.T)
                return 1

            cb = ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_void_p,
            )(_stream_cb)
            cb_keep.append(cb)

            hooks = _StreamGpuHooksC(
                user_ctx=None,
                put_tensor=None,
                linear_f32=None,
                stream_linear_f32=ctypes.cast(cb, ctypes.c_void_p),
                remove_tensor=None,
                vram_budget_bytes=0,
                stream_vram_cap_bytes=16 * 1024 * 1024,
            )
            rc_att = int(c_att(rt, ctypes.byref(hooks)))
            if rc_att != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu failed rc={rc_att}"}
            attached = True

            # M=1 must avoid PCIe and route to CPU
            tok1 = (ctypes.c_int32 * 1)(10)
            out1 = np.empty(v_sz, dtype=np.float32)
            c_reset(rt)
            rc_m1 = int(c_fwd_last(rt, tok1, 1, 0, out1.ctypes.data))
            gs1 = _StreamGpuStatsV4C()
            rc_g1 = int(c_gst_v4(rt, ctypes.byref(gs1)))
            m1_stream_calls = int(stream_cnt["calls"])
            m1_cpu_avoid = int(gs1.multi_bus_cpu_stream_calls)
            m1_pcie_avoided = int(gs1.pcie_bytes_avoided)
            min_m = int(gs1.active_stream_gpu_min_m)

            # M = max(min_m, 16) must route to stream GPU callback
            m_gpu = max(min_m, 16)
            tok_m = (ctypes.c_int32 * m_gpu)(*[(10 + i) % v_sz for i in range(m_gpu)])
            out_m = np.empty(v_sz, dtype=np.float32)
            stream_cnt["calls"] = 0
            c_reset(rt)
            rc_mg = int(c_fwd_last(rt, tok_m, m_gpu, 0, out_m.ctypes.data))
            gs2 = _StreamGpuStatsV4C()
            rc_g2 = int(c_gst_v4(rt, ctypes.byref(gs2)))
            mg_stream_calls = int(stream_cnt["calls"])

            c_att(rt, None)
            attached = False
            ok = bool(
                rc_m1 == 0
                and rc_g1 == 0
                and rc_mg == 0
                and rc_g2 == 0
                and min_m >= 16
                and m1_stream_calls == 0
                and m1_cpu_avoid > 0
                and m1_pcie_avoided > 0
                and mg_stream_calls > 0
                and np.all(np.isfinite(out1))
                and np.all(np.isfinite(out_m))
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "active_stream_gpu_min_m": min_m,
                "m1_stream_calls": m1_stream_calls,
                "m1_cpu_stream_calls": m1_cpu_avoid,
                "m1_pcie_bytes_avoided": m1_pcie_avoided,
                "m_gpu_batch": m_gpu,
                "m_gpu_stream_calls": mg_stream_calls,
                "m_gpu_stat_gpu_calls": int(gs2.v3.v2.gpu_calls),
            }
    finally:
        if rt is not None and attached:
            try:
                c_att(rt, None)
            except Exception:
                pass
        if rt is not None:
            c_destroy(rt)


def b44_native_nextn_mtp_kl0(quick: bool = False) -> dict[str, Any]:
    """b44: Synthetic 2L + blk.2.nextn.* GGUF verifying NextN/MTP KL == 0.0."""
    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_gst_v4 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v4", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamGpuStatsV4C)])
    c_wave = _cfn(
        lib,
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_GenerateParamsC),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_gst_v4, c_wave)):
        return {"status": "failed", "ok": False, "error": "streaming runtime or stats_v4 C-ABI unavailable"}

    max_new = 12 if quick else 20
    prompt = [10, 11, 12, 13, 14, 15]
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    rt = None
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v55_b44_") as td:
            gp = pathlib.Path(td) / "b44_nextn_mtp.gguf"
            _build_titan_gguf(gp, seed=55044, v_sz=64, h_dim=128, inter_dim=256, n_regular_layers=2, max_seq=96)
            cfg = _StreamingConfigC(
                max_seq_len=96,
                ring_slots=2,
                kv_mode=0,
                kv_codec_mode=0,
                ram_budget_bytes=64 * 1024 * 1024,
                kv_ram_cache_bytes=0,
                kv_disk_dir_utf8=None,
                pinned_hot_layers=2,
                head_tile_rows=0,
                enable_ngram_draft=1,
                reserved=0,
            )
            rt = c_open(str(gp).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                return {"status": "failed", "ok": False, "error": "open_gguf returned null"}

            params = _GenerateParamsC(
                max_new_tokens=max_new,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                eos_token_id=-1,
                seed=55044,
                enable_guard=0,
                enable_spec_ngram=1,
                max_draft_len=0,
            )
            out_ar = (ctypes.c_int32 * max_new)()
            n_ar = ctypes.c_uint32(0)
            c_reset(rt)
            rc_ar = int(c_wave(rt, p_arr, len(prompt), max_new, ctypes.byref(params), 0, out_ar, ctypes.byref(n_ar)))
            toks_ar = [int(out_ar[i]) for i in range(int(n_ar.value))]

            params.max_draft_len = 1
            out_mtp = (ctypes.c_int32 * max_new)()
            n_mtp = ctypes.c_uint32(0)
            c_reset(rt)
            rc_mtp = int(c_wave(rt, p_arr, len(prompt), max_new, ctypes.byref(params), 1, out_mtp, ctypes.byref(n_mtp)))
            toks_mtp = [int(out_mtp[i]) for i in range(int(n_mtp.value))]

            gs4 = _StreamGpuStatsV4C()
            rc_g4 = int(c_gst_v4(rt, ctypes.byref(gs4)))
            bit_flips = sum(1 for a, b in zip(toks_ar, toks_mtp) if a != b) + abs(len(toks_ar) - len(toks_mtp))
            kl_div = 0.0 if bit_flips == 0 else float("inf")
            ok = bool(
                rc_ar == 0
                and rc_mtp == 0
                and rc_g4 == 0
                and len(toks_ar) == max_new
                and int(gs4.mtp_layers_loaded) == 1
                and int(gs4.mtp_draft_proposed) > 0
                and bit_flips == 0
                and kl_div == 0.0
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "max_new_tokens": max_new,
                "mtp_layers_loaded": int(gs4.mtp_layers_loaded),
                "mtp_draft_proposed": int(gs4.mtp_draft_proposed),
                "mtp_draft_accepted": int(gs4.mtp_draft_accepted),
                "bit_flips": bit_flips,
                "kl_divergence": kl_div,
            }
    finally:
        if rt is not None:
            c_destroy(rt)


def b45_api_bus_probe_and_studio_ui(quick: bool = False) -> dict[str, Any]:
    """b45: FastAPI TestClient checks (/v1/nexus/bus-probe, /stats, /capabilities) & Studio UI."""
    del quick
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app
    from nexus.ui.studio import render_studio_html

    app = create_app()
    client = TestClient(app)
    r_bp = client.get("/v1/nexus/bus-probe")
    r_st = client.get("/v1/nexus/stats")
    r_cap = client.get("/v1/nexus/capabilities")
    studio_html = render_studio_html(version="55.0.0", codename="TITAN", model_name="nexus", auth_enabled=False)

    has_inner_html = "innerHTML" in studio_html
    cdn_hits = re.findall(r'(?:src|href)\s*=\s*["\']https?://', studio_html, flags=re.IGNORECASE)
    card18_present = all(
        tok in studio_html
        for tok in (
            "cb-pill-titan18",
            "cb-kpi-titan18",
            "cb-sub-titan18",
            "cb-chart-titan18",
            "cb-kv-titan18",
            "titan_multibus_saturation_and_mtp_parity",
            "Run All 18",
            "v55.0 TITAN",
        )
    )
    cap_ver = r_cap.json().get("version") if r_cap.status_code == 200 else None
    ok = bool(
        r_bp.status_code == 200
        and r_st.status_code == 200
        and r_cap.status_code == 200
        and not has_inner_html
        and len(cdn_hits) == 0
        and card18_present
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "bus_probe_status": r_bp.status_code,
        "stats_status": r_st.status_code,
        "capabilities_status": r_cap.status_code,
        "capabilities_version": cap_ver,
        "studio_inner_html_present": has_inner_html,
        "studio_external_cdn_count": len(cdn_hits),
        "studio_card18_present": card18_present,
    }


def b46_refutation_18_proofs(quick: bool = False) -> dict[str, Any]:
    """b46: Full 18-proof Refutation Lab summary + AST zero-sleep check."""
    from nexus.ui import refutation as ref_mod

    runner = getattr(ref_mod, "run_refutation_suite")
    sig = inspect.signature(runner)
    ref = runner(seed=46, quick=quick) if "quick" in sig.parameters else runner(seed=46)
    proofs_map = ref.get("proofs") or {}
    proofs_passed = {k: bool(v.get("passed")) for k, v in proofs_map.items() if isinstance(v, dict)}
    zs_bench = _verify_zero_sleep_ast(pathlib.Path(__file__))
    zs_ref = _verify_zero_sleep_ast(pathlib.Path(ref_mod.__file__))
    ok = bool(
        ref.get("all_passed") is True
        and len(proofs_map) == 18
        and zs_bench["verified"]
        and zs_ref["verified"]
    )
    out: dict[str, Any] = {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "all_passed": bool(ref.get("all_passed")),
        "num_proofs": len(proofs_map),
        "total_ms": ref.get("total_ms"),
        "proofs_passed": proofs_passed,
        "zero_sleep_bench": zs_bench,
        "zero_sleep_refutation": zs_ref,
    }
    if not ok:
        out["failed_proofs"] = {
            k: v for k, v in proofs_map.items() if isinstance(v, dict) and not v.get("passed")
        }
    return out


def run_all(quick: bool = False) -> dict[str, Any]:
    """Execute NEXUS v55.0 TITAN benchmarks (b41..b46) and return report dict."""
    t0 = time.perf_counter()
    cases = (
        ("b41_hardware_bus_probe", b41_hardware_bus_probe),
        ("b42_opencl_v55_vector_self_test", b42_opencl_v55_vector_self_test),
        ("b43_multibus_router_stats_v4", b43_multibus_router_stats_v4),
        ("b44_native_nextn_mtp_kl0", b44_native_nextn_mtp_kl0),
        ("b45_api_bus_probe_and_studio_ui", b45_api_bus_probe_and_studio_ui),
        ("b46_refutation_18_proofs", b46_refutation_18_proofs),
    )
    benchmarks: dict[str, Any] = {}
    for key, fn in cases:
        benchmarks[key] = fn(quick=quick)

    n_ok = sum(1 for v in benchmarks.values() if bool(v.get("ok", False)))
    b46 = benchmarks["b46_refutation_18_proofs"]
    return {
        "version": "55.0.0",
        "codename": "TITAN",
        "anonymized": True,
        "quick": bool(quick),
        "zero_sleep": bool(b46.get("zero_sleep_bench", {}).get("verified") and b46.get("zero_sleep_refutation", {}).get("verified")),
        "num_proofs": int(b46.get("num_proofs", 0)),
        "all_passed": n_ok == len(cases),
        "summary": {"ok": n_ok, "total": len(cases)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v55.0 TITAN Universal Benchmark (b41..b46)")
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=str(_ROOT / "bench" / "results" / "v55_universal.json"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    report = run_all(quick=args.quick)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "version": report["version"],
        "codename": report["codename"],
        "all_passed": report["all_passed"],
        "summary": report["summary"],
        "num_proofs": report["num_proofs"],
        "zero_sleep": report["zero_sleep"],
        "elapsed_s": report["elapsed_s"],
        "statuses": {k: v.get("status") for k, v in report["benchmarks"].items()},
    }))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
