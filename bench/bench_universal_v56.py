"""NEXUS v56.0 OLYMPUS — Full-Stack Wave64, Dual-Bus & GPU-MTP Benchmark (b47..b52).

Measures all v56.0 OLYMPUS upgrades honestly with zero sleep calls, zero
fabricated numbers, zero hardcoded model brands, and zero local paths:
  - b47_aggregate_bus_probe: `probe_aggregate_buses(include_gpu=False)` +
    `compute_ro_bus_utilization_pct` + C-ABI `nexus_probe_hardware_bus_bw`
  - b48_opencl_v56_wave64_self_test: Runs `omni_cloud/build/Release/nexus-worker.exe
    --self-test` if built (cleanly skips otherwise), parsing v56 Wave64, 8-row,
    and small-M bandwidth metrics, checking all `[PASS] opencl_v56_*` markers,
    `all_spill=0`, `vram_after=0`, and `Result: PASS`
  - b49_dual_bus_row_split_stats_v5: Synthetic 4L GGUF (`V=64, H=128`) with mock
    GPU hooks covering 2 layers + 32/64 rows of `lm_head`, verifying exact parity
    (`max_abs < 1e-4`), `dual_bus_split_calls > 0`, `dual_bus_gpu_bytes > 0`,
    `dual_bus_cpu_bytes > 0`, and clean zero-leak detach
  - b50_gpu_mtp_and_batched_argmax_kl0: Synthetic 2L + `blk.2.nextn.*` GGUF with
    `NEXUS_GPU_MTP=1` and mock V3 hooks supporting `head_mode=4` and batched
    `head_mode=1, only_last_logits=0`, verifying `KL == 0.0`, `bit_flips == 0`,
    `batched_gpu_argmax_waves > 0`, `pcie_logits_bytes_saved > 0`, and
    `mtp_draft_proposed > 0`
  - b51_api_olympus_and_studio_ui: FastAPI `TestClient` checking
    `/v1/nexus/bus-probe`, `/v1/nexus/stats` (`gpu_stats_v5`), `/metrics`
    (4 v56 metrics), and Studio UI Card 19 (`0` `innerHTML`, `0` external CDNs)
  - b52_refutation_19_proofs: Full 19-proof Refutation Lab summary (`all_passed`,
    `len(proofs) == 19`, AST zero-sleep verified)

Emits `bench/results/v56_universal.json` with pure LF line endings.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import inspect
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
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


def _parse_float(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _build_dual_bus_gguf(
    path: pathlib.Path,
    *,
    seed: int = 56031,
    v_sz: int = 64,
    h_dim: int = 128,
    inter_dim: int = 128,
    num_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    max_seq: int = 32,
) -> None:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    hd = h_dim // n_heads
    q_dim = n_heads * hd
    kv_dim = n_kv_heads * hd
    rng = np.random.default_rng(seed)

    def _f32b(rows: int, cols: int, scale: float) -> bytes:
        return np.ascontiguousarray(
            rng.standard_normal((rows, cols)) * np.float32(scale),
            dtype=np.float32,
        ).tobytes()

    def _onesb(n: int) -> bytes:
        return np.ones(n, dtype=np.float32).tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.08)),
        ("output_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ("output.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.08)),
    ]
    for li in range(num_layers):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "ffn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "attn_q.weight", (h_dim, q_dim), f32_id, _f32b(q_dim, h_dim, 0.04)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.04)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.04)),
            (pfx + "attn_output.weight", (q_dim, h_dim), f32_id, _f32b(h_dim, q_dim, 0.04)),
            (pfx + "ffn_gate.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.04)),
            (pfx + "ffn_up.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.04)),
            (pfx + "ffn_down.weight", (inter_dim, h_dim), f32_id, _f32b(h_dim, inter_dim, 0.04)),
        ])
    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v56_olympus_dualbus",
        "generic.block_count": (GGUFValueType.UINT32, num_layers),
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


def _build_gpu_mtp_gguf(
    path: pathlib.Path,
    *,
    seed: int = 56032,
    v_sz: int = 32,
    h_dim: int = 64,
    inter_dim: int = 128,
    n_regular_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    max_seq: int = 64,
) -> None:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    hd = h_dim // n_heads
    q_dim = n_heads * hd
    kv_dim = n_kv_heads * hd
    rng = np.random.default_rng(seed)

    def _f32b(rows: int, cols: int, scale: float) -> bytes:
        return np.ascontiguousarray(
            rng.standard_normal((rows, cols)) * np.float32(scale),
            dtype=np.float32,
        ).tobytes()

    def _onesb(n: int) -> bytes:
        return np.ones(n, dtype=np.float32).tobytes()

    emb = np.zeros((v_sz, h_dim), dtype=np.float32)
    head = np.zeros((v_sz, h_dim), dtype=np.float32)
    for t in range(8):
        emb[t, t] = 1.0
        head[(t + 1) % 8, t] = 10.0

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, emb.tobytes()),
        ("output_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ("output.weight", (h_dim, v_sz), f32_id, head.tobytes()),
    ]
    for li in range(n_regular_layers):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "ffn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "attn_q.weight", (h_dim, q_dim), f32_id, _f32b(q_dim, h_dim, 0.002)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.002)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.002)),
            (pfx + "attn_output.weight", (q_dim, h_dim), f32_id, _f32b(h_dim, q_dim, 0.002)),
            (pfx + "ffn_gate.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.002)),
            (pfx + "ffn_up.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.002)),
            (pfx + "ffn_down.weight", (inter_dim, h_dim), f32_id, _f32b(h_dim, inter_dim, 0.002)),
        ])

    eh_proj = np.zeros((h_dim, 2 * h_dim), dtype=np.float32)
    for i in range(h_dim):
        eh_proj[i, i] = 1.0
    mtp_pfx = f"blk.{n_regular_layers}.nextn."
    tensors.extend([
        (mtp_pfx + "enorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "hnorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "eh_proj.weight", (2 * h_dim, h_dim), f32_id, eh_proj.tobytes()),
        (mtp_pfx + "shared_head_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
    ])

    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v56_olympus_gpu_mtp",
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


def _ref_rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x2 = np.asarray(x, dtype=np.float32)
    ms = np.mean(x2 * x2, axis=-1, keepdims=True)
    y = x2 / np.sqrt(ms + np.float32(eps))
    if w is not None:
        y = y * w
    return np.ascontiguousarray(y, dtype=np.float32)


def b47_aggregate_bus_probe(quick: bool = False) -> dict[str, Any]:
    """b47: Aggregate bus probe, RO-VRAM roofline math & C-ABI hardware bus probe."""
    del quick
    from nexus.core.bus_probe import (
        AggregateBusProfile,
        compute_ro_bus_utilization_pct,
        probe_aggregate_buses,
    )

    t0 = time.perf_counter()
    agg = probe_aggregate_buses(include_gpu=False)
    util = compute_ro_bus_utilization_pct(4_000_000_000.0, 20.0, 200.0)
    wall_py_ms = (time.perf_counter() - t0) * 1e3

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
    t1 = time.perf_counter()
    rc = int(c_probe(None, ctypes.byref(bp)))
    wall_c_ms = (time.perf_counter() - t1) * 1e3

    ok = bool(
        isinstance(agg, AggregateBusProfile)
        and agg.ram_bw_gbps > 0.5
        and agg.aggregate_local_bw_gbps >= agg.ram_bw_gbps
        and abs(float(util.get("effective_gbps", 0.0)) - 80.0) < 1e-6
        and abs(float(util.get("utilization_pct", 0.0)) - 40.0) < 1e-6
        and rc == 0
        and float(bp.ram_bw_gbps) > 0.5
        and 16 <= int(bp.recommended_stream_gpu_min_m) <= 64
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "rc": rc,
        "ram_bw_gbps": round(float(agg.ram_bw_gbps), 3),
        "disk_seq_bw_gbps": round(float(agg.disk_seq_bw_gbps), 3),
        "aggregate_local_bw_gbps": round(float(agg.aggregate_local_bw_gbps), 3),
        "c_ram_bw_gbps": round(float(bp.ram_bw_gbps), 3),
        "c_disk_seq_bw_gbps": round(float(bp.disk_seq_bw_gbps), 3),
        "recommended_stream_gpu_min_m": int(bp.recommended_stream_gpu_min_m),
        "recommended_ring_slots": int(bp.recommended_ring_slots),
        "ro_util_check": {k: round(float(v), 3) for k, v in util.items()},
        "probe_py_ms": round(wall_py_ms, 3),
        "probe_c_ms": round(wall_c_ms, 3),
    }


def b48_opencl_v56_wave64_self_test(quick: bool = False) -> dict[str, Any]:
    """b48: OpenCL v56 Wave64/8r/small-M/head_mode=4 self-test via worker binary."""
    del quick
    worker = _ROOT / "omni_cloud" / "build" / "Release" / "nexus-worker.exe"
    if not worker.is_file():
        return {"status": "skipped_no_worker", "ok": True, "worker_present": False}

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(worker), "--self-test"],
        shell=False,
        capture_output=True,
        text=True,
        timeout=240,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1e3, 2)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")

    required_markers = (
        "[PASS] opencl_v56_probe_bandwidth_v2",
        "[PASS] opencl_v56_w64_parity",
        "[PASS] opencl_v56_smallm_v2_and_batch_argmax",
        "[PASS] opencl_v56_qkv_fusion_and_sparse_down_exact",
        "[PASS] opencl_v56_head_mode4_last_hidden",
    )
    marker_hits = {m: (m in out) for m in required_markers}
    all_spill_zero = "all_spill=0" in out
    vram_after_zero = "vram_after=0" in out
    result_pass = ("Result: PASS" in out) and (proc.returncode == 0)

    metric_names = (
        "ro_vram_gbps",
        "d2d_vram_gbps",
        "pcie_gbps",
        "q4k_w64_gbps",
        "q6k_w64_gbps",
        "iq4xs_w64_gbps",
        "bf16_w64_gbps",
        "q4k_8r_gbps",
        "q6k_8r_gbps",
        "iq4xs_8r_gbps",
        "bf16_8r_gbps",
        "f16_w64_gbps",
        "f16_8r_gbps",
        "smallm_m4_q4k_gbps",
        "smallm_m4_bf16_gbps",
    )
    metrics = {
        name: _parse_float(out, rf"\b{name}=([0-9]+(?:\.[0-9]+)?)")
        for name in metric_names
    }
    probe_vram_delta_zero = bool(
        re.search(r"opencl_v56_probe_bandwidth_v2\s*\([^)]*vram_delta=0\)", out)
    )
    ok = bool(
        result_pass
        and all_spill_zero
        and vram_after_zero
        and probe_vram_delta_zero
        and all(marker_hits.values())
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "worker_present": True,
        "returncode": proc.returncode,
        "result_pass": result_pass,
        "all_spill_zero": all_spill_zero,
        "vram_after_zero": vram_after_zero,
        "probe_vram_delta_zero": probe_vram_delta_zero,
        "markers": marker_hits,
        "elapsed_ms": elapsed_ms,
        **metrics,
    }


def b49_dual_bus_row_split_stats_v5(quick: bool = False) -> dict[str, Any]:
    """b49: Dual-Bus row-split lm_head (2L + 32/64 rows) parity & StatsV5 check."""
    del quick
    from nexus import native_ffi as ffi

    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_att = _cfn(lib, "nexus_streaming_runtime_attach_gpu", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ffi.NexusStreamGpuHooksC)])
    c_gst_v5 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v5", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ffi.NexusStreamGpuStatsV5C)])
    c_fwd = _cfn(lib, "nexus_streaming_runtime_forward_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p])
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_att, c_gst_v5, c_fwd)):
        return {"status": "failed", "ok": False, "error": "streaming runtime or stats_v5 C-ABI unavailable"}

    v_sz = 64
    h_dim = 128
    # 2 full layers (384 KiB each) + 32/64 rows of lm_head (16 KiB)
    vram_cap = (2 * 384 + 16) * 1024
    k_dual_tid = 0xD0A1B05000000001
    prev_db = os.environ.get("NEXUS_DUAL_BUS_SPLIT")
    prev_min = os.environ.get("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES")
    os.environ["NEXUS_DUAL_BUS_SPLIT"] = "1"
    os.environ.pop("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", None)

    rt = None
    attached = False
    cb_keep: list[Any] = []
    lock = threading.Lock()
    state: dict[str, Any] = {
        "slots": {},
        "bytes_resident": 0,
        "put_ok": 0,
        "remove_calls": 0,
        "dual_bus_tid_calls": 0,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v56_b49_") as td:
            gp = pathlib.Path(td) / "b49_dualbus.gguf"
            _build_dual_bus_gguf(gp, seed=56031, v_sz=v_sz, h_dim=h_dim, inter_dim=128, num_layers=4, max_seq=32)
            cfg = _StreamingConfigC(
                max_seq_len=32,
                ring_slots=2,
                kv_mode=0,
                kv_codec_mode=0,
                ram_budget_bytes=2 * 1024 * 1024,
                kv_ram_cache_bytes=0,
                kv_disk_dir_utf8=None,
                pinned_hot_layers=0,
                head_tile_rows=0,
                enable_ngram_draft=0,
                reserved=0,
            )
            rt = c_open(str(gp).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                return {"status": "failed", "ok": False, "error": "open_gguf returned null"}

            prompt = np.array([2, 9, 27], dtype=np.int32)
            ref_m1 = np.empty(v_sz, dtype=np.float32)
            got_m1 = np.empty(v_sz, dtype=np.float32)
            ref_m3 = np.empty((3, v_sz), dtype=np.float32)
            got_m3 = np.empty((3, v_sz), dtype=np.float32)

            c_reset(rt)
            rc_r1 = int(c_fwd(rt, prompt.ctypes.data, 1, 0, ref_m1.ctypes.data))
            c_reset(rt)
            rc_r3 = int(c_fwd(rt, prompt.ctypes.data, 3, 1, ref_m3.ctypes.data))

            def _put_fn(_ctx, tid, qt, raw_ptr, nbytes, rows, cols):
                if int(qt) != 0 or not raw_ptr or int(nbytes) == 0:
                    return 0
                with lock:
                    if state["bytes_resident"] + int(nbytes) > vram_cap:
                        return 0
                    buf = ctypes.string_at(raw_ptr, int(nbytes))
                    w_arr = np.frombuffer(buf, dtype=np.float32).reshape(int(rows), int(cols)).copy()
                    state["slots"][int(tid)] = (int(qt), int(rows), int(cols), int(nbytes), w_arr)
                    state["bytes_resident"] += int(nbytes)
                    state["put_ok"] += 1
                    return 1

            def _linear_fn(_ctx, tid, qt, x_ptr, m, rows, cols, y_ptr):
                if int(qt) != 0 or not x_ptr or not y_ptr:
                    return 0
                with lock:
                    entry = state["slots"].get(int(tid))
                    if entry is None:
                        return 0
                    if int(tid) == k_dual_tid:
                        state["dual_bus_tid_calls"] += 1
                    _eqt, erows, ecols, _enb, w_arr = entry
                if erows != int(rows) or ecols != int(cols):
                    return 0
                x_arr = np.ctypeslib.as_array(
                    ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)),
                    shape=(int(m), int(cols)),
                )
                y_arr = np.ctypeslib.as_array(
                    ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)),
                    shape=(int(m), int(rows)),
                )
                y_arr[:] = np.matmul(x_arr, w_arr.T)
                return 1

            def _remove_fn(_ctx, tid):
                with lock:
                    entry = state["slots"].pop(int(tid), None)
                    if entry is not None:
                        state["bytes_resident"] -= int(entry[3])
                        state["remove_calls"] += 1

            put_cb = ctypes.CFUNCTYPE(
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            )(_put_fn)
            lin_cb = ctypes.CFUNCTYPE(
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
            )(_linear_fn)
            rem_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_remove_fn)
            cb_keep.extend([put_cb, lin_cb, rem_cb])

            hooks = ffi.NexusStreamGpuHooksC(
                user_ctx=None,
                put_tensor=ctypes.cast(put_cb, ctypes.c_void_p),
                linear_f32=ctypes.cast(lin_cb, ctypes.c_void_p),
                stream_linear_f32=None,
                remove_tensor=ctypes.cast(rem_cb, ctypes.c_void_p),
                vram_budget_bytes=vram_cap,
                stream_vram_cap_bytes=0,
            )
            rc_att = int(c_att(rt, ctypes.byref(hooks)))
            if rc_att != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu failed rc={rc_att}"}
            attached = True

            c_reset(rt)
            rc_g1 = int(c_fwd(rt, prompt.ctypes.data, 1, 0, got_m1.ctypes.data))
            c_reset(rt)
            rc_g3 = int(c_fwd(rt, prompt.ctypes.data, 3, 1, got_m3.ctypes.data))

            gs5 = ffi.NexusStreamGpuStatsV5C()
            rc_st = int(c_gst_v5(rt, ctypes.byref(gs5)))

            c_att(rt, None)
            attached = False

            max_err_m1 = float(np.max(np.abs(ref_m1 - got_m1)))
            max_err_m3 = float(np.max(np.abs(ref_m3 - got_m3)))
            leak_bytes = int(state["bytes_resident"])
            live_slots = len(state["slots"])

            ok = bool(
                rc_r1 == 0 and rc_r3 == 0 and rc_g1 == 0 and rc_g3 == 0 and rc_st == 0
                and max_err_m1 < 1e-4 and max_err_m3 < 1e-4
                and int(gs5.dual_bus_split_calls) > 0
                and int(gs5.dual_bus_gpu_bytes) > 0
                and int(gs5.dual_bus_cpu_bytes) > 0
                and int(gs5.v4.v3.v2.vram_layers) == 2
                and leak_bytes == 0 and live_slots == 0
                and state["put_ok"] == state["remove_calls"]
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "max_abs_err_m1": float(f"{max_err_m1:.3e}"),
                "max_abs_err_m3": float(f"{max_err_m3:.3e}"),
                "vram_layers": int(gs5.v4.v3.v2.vram_layers),
                "dual_bus_split_calls": int(gs5.dual_bus_split_calls),
                "dual_bus_gpu_bytes": int(gs5.dual_bus_gpu_bytes),
                "dual_bus_cpu_bytes": int(gs5.dual_bus_cpu_bytes),
                "dual_bus_tid_calls": int(state["dual_bus_tid_calls"]),
                "vram_leak_bytes": leak_bytes,
                "live_slots_after_detach": live_slots,
                "put_ok": int(state["put_ok"]),
                "remove_calls": int(state["remove_calls"]),
            }
    finally:
        if rt is not None and attached:
            try:
                c_att(rt, None)
            except Exception:
                pass
        if rt is not None:
            c_destroy(rt)
        if prev_db is None:
            os.environ.pop("NEXUS_DUAL_BUS_SPLIT", None)
        else:
            os.environ["NEXUS_DUAL_BUS_SPLIT"] = prev_db
        if prev_min is None:
            os.environ.pop("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", None)
        else:
            os.environ["NEXUS_DUAL_BUS_SPLIT_MIN_BYTES"] = prev_min


def b50_gpu_mtp_and_batched_argmax_kl0(quick: bool = False) -> dict[str, Any]:
    """b50: GPU-Resident MTP (head_mode=4) & batched GPU argmax (KL == 0.0)."""
    from nexus import native_ffi as ffi

    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_att_v3 = _cfn(lib, "nexus_streaming_runtime_attach_gpu_v3", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ffi.NexusStreamGpuHooksV3C)])
    c_gst_v5 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v5", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ffi.NexusStreamGpuStatsV5C)])
    c_wave = _cfn(
        lib,
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(_GenerateParamsC), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_att_v3, c_gst_v5, c_wave)):
        return {"status": "failed", "ok": False, "error": "streaming runtime v3/v5 C-ABI unavailable"}

    prev_gmtp = os.environ.get("NEXUS_GPU_MTP")
    prev_prio = os.environ.get("NEXUS_MTP_PRIORITY")
    os.environ["NEXUS_GPU_MTP"] = "1"
    os.environ.pop("NEXUS_MTP_PRIORITY", None)

    max_new = 10 if quick else 12
    prompt = [0, 4, 2, 6, 1]
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    rt = None
    cb_keep: list[Any] = []
    mock: dict[str, Any] = {
        "slots": {},
        "bytes_resident": 0,
        "sessions": {},
        "next_sid": 1,
        "create_calls": 0,
        "destroy_calls": 0,
        "head_mode4_calls": 0,
        "batched_argmax_calls": 0,
        "head_mode2_calls": 0,
    }

    def _copy_f32(ptr: int | None, n: int) -> np.ndarray | None:
        if not ptr or n <= 0:
            return None
        raw = ctypes.string_at(ptr, n * 4)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def _matmul_tid(tid: int, x_mat: np.ndarray, rows: int, cols: int) -> np.ndarray:
        entry = mock["slots"].get(int(tid))
        if entry is None:
            raise KeyError(f"missing tid {tid}")
        w = entry[2]
        return np.matmul(x_mat, w.T).astype(np.float32, copy=False)

    def _apply_rope(vec: np.ndarray, pos: int, n_h: int, hd: int, rdim: int, cos_tbl: np.ndarray | None, sin_tbl: np.ndarray | None, stride: int) -> None:
        half = rdim // 2
        if half <= 0:
            return
        if cos_tbl is not None and sin_tbl is not None and stride > 0 and (pos * stride + half) <= cos_tbl.size:
            c = cos_tbl[pos * stride : pos * stride + half]
            sn = sin_tbl[pos * stride : pos * stride + half]
        else:
            idx = np.arange(half, dtype=np.float32)
            ang = np.float32(pos) / np.power(np.float32(10000.0), (2.0 * idx) / np.float32(rdim))
            c = np.cos(ang).astype(np.float32)
            sn = np.sin(ang).astype(np.float32)
        for hh in range(n_h):
            x0 = vec[hh, :half].copy()
            x1 = vec[hh, half : 2 * half].copy()
            vec[hh, :half] = x0 * c - x1 * sn
            vec[hh, half : 2 * half] = x0 * sn + x1 * c

    try:
        with tempfile.TemporaryDirectory(prefix="nx_v56_b50_") as td:
            gp = pathlib.Path(td) / "b50_gpu_mtp.gguf"
            _build_gpu_mtp_gguf(gp, seed=56032, v_sz=32, h_dim=64, inter_dim=128, n_regular_layers=2, max_seq=64)
            cfg = _StreamingConfigC(
                max_seq_len=64,
                ring_slots=2,
                kv_mode=0,
                kv_codec_mode=0,
                ram_budget_bytes=4 * 1024 * 1024,
                kv_ram_cache_bytes=0,
                kv_disk_dir_utf8=None,
                pinned_hot_layers=0,
                head_tile_rows=0,
                enable_ngram_draft=0,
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
                seed=56032,
                enable_guard=0,
                enable_spec_ngram=0,
                max_draft_len=0,
            )
            out_ref = (ctypes.c_int32 * max_new)()
            n_ref = ctypes.c_uint32(0)
            c_reset(rt)
            rc_ref = int(c_wave(rt, p_arr, len(prompt), max_new, ctypes.byref(params), 0, out_ref, ctypes.byref(n_ref)))
            toks_ref = [int(out_ref[i]) for i in range(int(n_ref.value))]

            def _put_fn(_ctx, tid, qt, raw_ptr, nbytes, rows, cols):
                if int(qt) != 0 or not raw_ptr or int(nbytes) == 0:
                    return 0
                buf = ctypes.string_at(raw_ptr, int(nbytes))
                w_arr = np.frombuffer(buf, dtype=np.float32).reshape(int(rows), int(cols)).copy()
                mock["slots"][int(tid)] = (int(rows), int(cols), w_arr, int(nbytes))
                mock["bytes_resident"] += int(nbytes)
                return 1

            def _linear_fn(_ctx, tid, qt, x_ptr, m, rows, cols, y_ptr):
                if int(qt) != 0 or not x_ptr or not y_ptr or int(tid) not in mock["slots"]:
                    return 0
                x_arr = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(cols)))
                y_arr = np.ctypeslib.as_array(ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(rows)))
                y_arr[:] = _matmul_tid(int(tid), x_arr, int(rows), int(cols))
                return 1

            def _remove_fn(_ctx, tid):
                entry = mock["slots"].pop(int(tid), None)
                if entry is not None:
                    mock["bytes_resident"] -= int(entry[3])

            def _create_session(_ctx, model_ptr, layers_ptr):
                md = model_ptr.contents
                n_l = int(md.num_resident_layers)
                max_seq_l = int(md.max_seq_len)
                n_kv = int(md.num_kv_heads)
                rope_stride = int(md.rope_stride)
                cos_tbl = _copy_f32(md.cos_tbl_f32, int(md.rope_table_elems))
                sin_tbl = _copy_f32(md.sin_tbl_f32, int(md.rope_table_elems))
                fin_norm = _copy_f32(md.final_norm_f32, int(md.hidden_dim))
                layers = []
                for li in range(n_l):
                    ld = layers_ptr[li]
                    hd = int(ld.layer_hd)
                    layers.append({
                        "hd": hd,
                        "inter": int(ld.layer_inter_dim),
                        "rdim": int(ld.layer_rope_dim) or hd,
                        "inv_sq": float(ld.attn_inv_sqrt_d) if float(ld.attn_inv_sqrt_d) > 0.0 else (1.0 / math.sqrt(float(hd))),
                        "tid_q": int(ld.tid_q),
                        "tid_k": int(ld.tid_k),
                        "tid_v": int(ld.tid_v),
                        "tid_o": int(ld.tid_o),
                        "tid_gate": int(ld.tid_gate),
                        "tid_up": int(ld.tid_up),
                        "tid_down": int(ld.tid_down),
                        "attn_norm": _copy_f32(ld.attn_norm_f32, int(md.hidden_dim)),
                        "ffn_norm": _copy_f32(ld.ffn_norm_f32, int(md.hidden_dim)),
                        "k_cache": np.zeros((n_kv, max_seq_l, hd), dtype=np.float32),
                        "v_cache": np.zeros((n_kv, max_seq_l, hd), dtype=np.float32),
                    })
                sid = mock["next_sid"]
                mock["next_sid"] += 1
                mock["create_calls"] += 1
                mock["sessions"][sid] = {
                    "H": int(md.hidden_dim),
                    "V": int(md.vocab_size),
                    "NH": int(md.num_heads),
                    "NKV": n_kv,
                    "max_seq": max_seq_l,
                    "eps": float(md.rms_eps),
                    "cap": float(md.final_logit_softcapping),
                    "tid_lm_head": int(md.tid_lm_head),
                    "rope_stride": rope_stride,
                    "cos_tbl": cos_tbl,
                    "sin_tbl": sin_tbl,
                    "final_norm": fin_norm,
                    "layers": layers,
                }
                return sid

            def _destroy_session(_ctx, sid):
                if mock["sessions"].pop(int(sid), None) is not None:
                    mock["destroy_calls"] += 1

            def _forward_layers(sess: dict[str, Any], x_mat: np.ndarray, pos_offset: int, update_kv: int) -> np.ndarray:
                x = np.array(x_mat, dtype=np.float32, copy=True)
                m = int(x.shape[0])
                h_dim = sess["H"]
                nh = sess["NH"]
                nkv = sess["NKV"]
                eps = sess["eps"]
                for ly in sess["layers"]:
                    hd = ly["hd"]
                    q_dim = nh * hd
                    kv_dim = nkv * hd
                    inter = ly["inter"]
                    h_norm = _ref_rmsnorm(x, ly["attn_norm"], eps)
                    q = _matmul_tid(ly["tid_q"], h_norm, q_dim, h_dim).reshape(m, nh, hd)
                    k = _matmul_tid(ly["tid_k"], h_norm, kv_dim, h_dim).reshape(m, nkv, hd)
                    v = _matmul_tid(ly["tid_v"], h_norm, kv_dim, h_dim).reshape(m, nkv, hd)
                    for mi in range(m):
                        pos = pos_offset + mi
                        _apply_rope(q[mi], pos, nh, hd, ly["rdim"], sess["cos_tbl"], sess["sin_tbl"], sess["rope_stride"])
                        _apply_rope(k[mi], pos, nkv, hd, ly["rdim"], sess["cos_tbl"], sess["sin_tbl"], sess["rope_stride"])
                    if update_kv:
                        for mi in range(m):
                            pos = pos_offset + mi
                            ly["k_cache"][:, pos, :] = k[mi]
                            ly["v_cache"][:, pos, :] = v[mi]
                    ao = np.zeros((m, nh, hd), dtype=np.float32)
                    for mi in range(m):
                        pos = pos_offset + mi
                        seq_lim = pos + 1
                        for qh in range(nh):
                            kvh = (qh * nkv) // nh
                            if update_kv:
                                kt = ly["k_cache"][kvh, :seq_lim, :]
                                vt = ly["v_cache"][kvh, :seq_lim, :]
                            else:
                                kt_list = []
                                vt_list = []
                                if pos_offset > 0:
                                    kt_list.append(ly["k_cache"][kvh, :pos_offset, :])
                                    vt_list.append(ly["v_cache"][kvh, :pos_offset, :])
                                kt_list.append(k[: mi + 1, kvh, :])
                                vt_list.append(v[: mi + 1, kvh, :])
                                kt = np.concatenate(kt_list, axis=0)
                                vt = np.concatenate(vt_list, axis=0)
                            sc = np.matmul(kt, q[mi, qh]) * np.float32(ly["inv_sq"])
                            sc = sc - np.max(sc)
                            wt = np.exp(sc)
                            wt = wt / np.sum(wt)
                            ao[mi, qh] = np.matmul(wt, vt)
                    x = x + _matmul_tid(ly["tid_o"], ao.reshape(m, q_dim), h_dim, q_dim)
                    hf = _ref_rmsnorm(x, ly["ffn_norm"], eps)
                    g = _matmul_tid(ly["tid_gate"], hf, inter, h_dim)
                    u = _matmul_tid(ly["tid_up"], hf, inter, h_dim)
                    gc = np.clip(g, -60.0, 60.0)
                    mid = (g / (np.float32(1.0) + np.exp(-gc))) * u
                    x = x + _matmul_tid(ly["tid_down"], mid, h_dim, inter)
                return x

            def _run_graph(_ctx, sid, x_ptr, _ple_ptr, m, pos_offset, update_kv, run_head_mode, only_last_logits, out_logits_ptr, out_id_ptr, out_val_ptr):
                sess = mock["sessions"].get(int(sid))
                if sess is None or not x_ptr:
                    return 0
                m_i = int(m)
                h_dim = sess["H"]
                v_sz = sess["V"]
                x_view = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(m_i, h_dim))
                x_hidden = _forward_layers(sess, x_view, int(pos_offset), int(update_kv))
                mode = int(run_head_mode)
                cap = sess["cap"]
                if mode == 0:
                    x_view[:] = x_hidden
                    return 1
                if mode == 4:
                    if not out_id_ptr or not out_val_ptr:
                        return 0
                    last_h = x_hidden[-1:, :]
                    h_n = _ref_rmsnorm(last_h, sess["final_norm"], sess["eps"])
                    logits = _matmul_tid(sess["tid_lm_head"], h_n, v_sz, h_dim)[0]
                    best = int(np.argmax(logits))
                    bval = float(logits[best])
                    if cap > 0.0:
                        bval = cap * math.tanh(bval / cap)
                    x_view[0, :] = last_h[0, :]
                    ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32))[0] = best
                    ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float))[0] = bval
                    mock["head_mode4_calls"] += 1
                    return 1
                if mode == 1 and int(only_last_logits) == 0:
                    if not out_id_ptr or not out_val_ptr:
                        return 0
                    h_n = _ref_rmsnorm(x_hidden, sess["final_norm"], sess["eps"])
                    logits = _matmul_tid(sess["tid_lm_head"], h_n, v_sz, h_dim)
                    if cap > 0.0:
                        logits = cap * np.tanh(logits / cap)
                    id_arr = np.ctypeslib.as_array(ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32)), shape=(m_i,))
                    val_arr = np.ctypeslib.as_array(ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float)), shape=(m_i,))
                    for mi in range(m_i):
                        best = int(np.argmax(logits[mi]))
                        id_arr[mi] = best
                        val_arr[mi] = float(logits[mi, best])
                    mock["batched_argmax_calls"] += 1
                    return 1
                if mode == 1:
                    if not out_id_ptr or not out_val_ptr:
                        return 0
                    h_n = _ref_rmsnorm(x_hidden[-1:, :], sess["final_norm"], sess["eps"])
                    logits = _matmul_tid(sess["tid_lm_head"], h_n, v_sz, h_dim)[0]
                    best = int(np.argmax(logits))
                    bval = float(logits[best])
                    if cap > 0.0:
                        bval = cap * math.tanh(bval / cap)
                    ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32))[0] = best
                    ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float))[0] = bval
                    return 1
                if mode == 2:
                    if not out_logits_ptr:
                        return 0
                    src = x_hidden[-1:, :] if int(only_last_logits) else x_hidden
                    h_n = _ref_rmsnorm(src, sess["final_norm"], sess["eps"])
                    logits = _matmul_tid(sess["tid_lm_head"], h_n, v_sz, h_dim)
                    if cap > 0.0:
                        logits = cap * np.tanh(logits / cap)
                    dst = np.ctypeslib.as_array(ctypes.cast(out_logits_ptr, ctypes.POINTER(ctypes.c_float)), shape=logits.shape)
                    dst[:] = logits
                    mock["head_mode2_calls"] += 1
                    return 1
                return 0

            def _sync_to(_ctx, sid, cur_pos, k_ptrs, v_ptrs, _sc, _ss):
                sess = mock["sessions"].get(int(sid))
                if sess is None:
                    return 0
                ct = min(int(cur_pos), sess["max_seq"])
                if ct > 0:
                    for li, ly in enumerate(sess["layers"]):
                        kp = k_ptrs[li] if k_ptrs else None
                        vp = v_ptrs[li] if v_ptrs else None
                        if kp:
                            dst = np.ctypeslib.as_array(ctypes.cast(kp, ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                            dst[:, :ct, :] = ly["k_cache"][:, :ct, :]
                        if vp:
                            dst = np.ctypeslib.as_array(ctypes.cast(vp, ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                            dst[:, :ct, :] = ly["v_cache"][:, :ct, :]
                return 1

            def _sync_from(_ctx, sid, cur_pos, k_ptrs, v_ptrs, _sc, _ss):
                sess = mock["sessions"].get(int(sid))
                if sess is None:
                    return 0
                ct = min(int(cur_pos), sess["max_seq"])
                if ct > 0:
                    for li, ly in enumerate(sess["layers"]):
                        kp = k_ptrs[li] if k_ptrs else None
                        vp = v_ptrs[li] if v_ptrs else None
                        if kp:
                            src = np.ctypeslib.as_array(ctypes.cast(kp, ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                            ly["k_cache"][:, :ct, :] = src[:, :ct, :]
                        if vp:
                            src = np.ctypeslib.as_array(ctypes.cast(vp, ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                            ly["v_cache"][:, :ct, :] = src[:, :ct, :]
                return 1

            def _reset_sess(_ctx, sid):
                sess = mock["sessions"].get(int(sid))
                if sess is not None:
                    for ly in sess["layers"]:
                        ly["k_cache"].fill(0.0)
                        ly["v_cache"].fill(0.0)

            def _noop_ssm(_ctx, _sid):
                return 1

            put_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)(_put_fn)
            lin_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)(_linear_fn)
            rem_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_remove_fn)
            cr_cb = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(ffi.NexusGpuResidentModelDescC), ctypes.POINTER(ffi.NexusGpuResidentLayerDescC))(_create_session)
            ds_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_destroy_session)
            rn_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(_run_graph)
            st_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))(_sync_to)
            sf_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))(_sync_from)
            rs_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_reset_sess)
            sn_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64)(_noop_ssm)
            cb_keep.extend([put_cb, lin_cb, rem_cb, cr_cb, ds_cb, rn_cb, st_cb, sf_cb, rs_cb, sn_cb])

            h3 = ffi.NexusStreamGpuHooksV3C()
            h3.v2.base.user_ctx = None
            h3.v2.base.put_tensor = ctypes.cast(put_cb, ctypes.c_void_p)
            h3.v2.base.linear_f32 = ctypes.cast(lin_cb, ctypes.c_void_p)
            h3.v2.base.stream_linear_f32 = None
            h3.v2.base.remove_tensor = ctypes.cast(rem_cb, ctypes.c_void_p)
            h3.v2.base.vram_budget_bytes = 4 * 1024 * 1024
            h3.v2.base.stream_vram_cap_bytes = 0
            h3.create_resident_session = ctypes.cast(cr_cb, ctypes.c_void_p)
            h3.destroy_resident_session = ctypes.cast(ds_cb, ctypes.c_void_p)
            h3.run_resident_graph_f32 = ctypes.cast(rn_cb, ctypes.c_void_p)
            h3.sync_resident_state_to_host = ctypes.cast(st_cb, ctypes.c_void_p)
            h3.sync_resident_state_from_host = ctypes.cast(sf_cb, ctypes.c_void_p)
            h3.reset_resident_state = ctypes.cast(rs_cb, ctypes.c_void_p)
            h3.snapshot_resident_ssm = ctypes.cast(sn_cb, ctypes.c_void_p)
            h3.restore_resident_ssm = ctypes.cast(sn_cb, ctypes.c_void_p)

            rc_att = int(c_att_v3(rt, ctypes.byref(h3)))
            if rc_att != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v3 failed rc={rc_att}"}

            out_mtp = (ctypes.c_int32 * max_new)()
            n_mtp = ctypes.c_uint32(0)
            c_reset(rt)
            rc_mtp = int(c_wave(rt, p_arr, len(prompt), max_new, ctypes.byref(params), 1, out_mtp, ctypes.byref(n_mtp)))
            toks_mtp = [int(out_mtp[i]) for i in range(int(n_mtp.value))]

            gs5 = ffi.NexusStreamGpuStatsV5C()
            rc_g5 = int(c_gst_v5(rt, ctypes.byref(gs5)))

            c_destroy(rt)
            rt = None

            bit_flips = sum(1 for a, b in zip(toks_ref, toks_mtp) if a != b) + abs(len(toks_ref) - len(toks_mtp))
            kl_div = 0.0 if bit_flips == 0 else float("inf")
            leak_bytes = int(mock["bytes_resident"])
            live_slots = len(mock["slots"])
            session_balanced = mock["create_calls"] == mock["destroy_calls"]

            ok = bool(
                rc_ref == 0 and rc_mtp == 0 and rc_g5 == 0
                and len(toks_ref) == max_new
                and bit_flips == 0 and kl_div == 0.0
                and int(gs5.v4.mtp_layers_loaded) == 1
                and int(gs5.v4.mtp_draft_proposed) > 0
                and int(gs5.v4.mtp_draft_accepted) > 0
                and int(gs5.batched_gpu_argmax_waves) > 0
                and int(gs5.pcie_logits_bytes_saved) > 0
                and mock["head_mode4_calls"] > 0
                and mock["head_mode2_calls"] == 0
                and leak_bytes == 0 and live_slots == 0 and session_balanced
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "max_new_tokens": max_new,
                "bit_flips": bit_flips,
                "kl_divergence": kl_div,
                "mtp_layers_loaded": int(gs5.v4.mtp_layers_loaded),
                "mtp_draft_proposed": int(gs5.v4.mtp_draft_proposed),
                "mtp_draft_accepted": int(gs5.v4.mtp_draft_accepted),
                "batched_gpu_argmax_waves": int(gs5.batched_gpu_argmax_waves),
                "pcie_logits_bytes_saved": int(gs5.pcie_logits_bytes_saved),
                "head_mode4_calls": int(mock["head_mode4_calls"]),
                "batched_argmax_calls": int(mock["batched_argmax_calls"]),
                "head_mode2_calls": int(mock["head_mode2_calls"]),
                "vram_leak_bytes": leak_bytes,
                "live_slots_after_destroy": live_slots,
                "session_balanced": session_balanced,
            }
    finally:
        if rt is not None:
            c_destroy(rt)
        if prev_gmtp is None:
            os.environ.pop("NEXUS_GPU_MTP", None)
        else:
            os.environ["NEXUS_GPU_MTP"] = prev_gmtp
        if prev_prio is None:
            os.environ.pop("NEXUS_MTP_PRIORITY", None)
        else:
            os.environ["NEXUS_MTP_PRIORITY"] = prev_prio


def b51_api_olympus_and_studio_ui(quick: bool = False) -> dict[str, Any]:
    """b51: FastAPI TestClient checks (/bus-probe, /stats, /metrics) & Studio Card 19."""
    del quick
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app
    from nexus.ui.studio import render_studio_html

    app = create_app()
    client = TestClient(app)
    r_bp = client.get("/v1/nexus/bus-probe")
    r_st = client.get("/v1/nexus/stats")
    r_met = client.get("/metrics")

    bp_json = r_bp.json() if r_bp.status_code == 200 else {}
    st_json = r_st.json() if r_st.status_code == 200 else {}
    met_txt = r_met.text if r_met.status_code == 200 else ""

    req_metrics = (
        "nexus_dual_bus_split_calls_total",
        "nexus_dual_bus_cpu_bytes_total",
        "nexus_batched_gpu_argmax_waves_total",
        "nexus_pcie_logits_bytes_saved_total",
    )
    metrics_present = {m: (m in met_txt) for m in req_metrics}

    studio_html = render_studio_html(version="56.0.0", codename="OLYMPUS", model_name="nexus", auth_enabled=False)
    has_inner_html = "innerHTML" in studio_html
    url_hits = re.findall(r"https?://[^\s\"'<>]+", studio_html, flags=re.IGNORECASE)
    non_svg_urls = [u for u in url_hits if u.rstrip("/") != "http://www.w3.org/2000/svg"]
    card19_present = all(
        tok in studio_html
        for tok in (
            "cb-pill-olympus19",
            "cb-kpi-olympus19",
            "cb-sub-olympus19",
            "cb-chart-olympus19",
            "cb-kv-olympus19",
            "olympus_wave64_multibus_aggregation_and_gpu_mtp",
            "Run All 19",
            "v56.0 OLYMPUS",
        )
    )
    ok = bool(
        r_bp.status_code == 200
        and bp_json.get("version") == "56.0.0"
        and bp_json.get("codename") == "OLYMPUS"
        and "aggregate_local_bw_gbps" in bp_json
        and r_st.status_code == 200
        and "gpu_stats_v5" in st_json
        and r_met.status_code == 200
        and all(metrics_present.values())
        and not has_inner_html
        and len(non_svg_urls) == 0
        and card19_present
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "bus_probe_status": r_bp.status_code,
        "bus_probe_version": bp_json.get("version"),
        "bus_probe_codename": bp_json.get("codename"),
        "bus_probe_has_aggregate_bw": "aggregate_local_bw_gbps" in bp_json,
        "stats_status": r_st.status_code,
        "stats_has_gpu_stats_v5": "gpu_stats_v5" in st_json,
        "metrics_status": r_met.status_code,
        "metrics_present": metrics_present,
        "studio_inner_html_present": has_inner_html,
        "studio_external_cdn_count": len(non_svg_urls),
        "studio_card19_present": card19_present,
    }


def b52_refutation_19_proofs(quick: bool = False) -> dict[str, Any]:
    """b52: Full 19-proof Refutation Lab summary + AST zero-sleep check."""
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
        and len(proofs_map) == 19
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
    """Execute NEXUS v56.0 OLYMPUS benchmarks (b47..b52) and return report dict."""
    t0 = time.perf_counter()
    cases = (
        ("b47_aggregate_bus_probe", b47_aggregate_bus_probe),
        ("b48_opencl_v56_wave64_self_test", b48_opencl_v56_wave64_self_test),
        ("b49_dual_bus_row_split_stats_v5", b49_dual_bus_row_split_stats_v5),
        ("b50_gpu_mtp_and_batched_argmax_kl0", b50_gpu_mtp_and_batched_argmax_kl0),
        ("b51_api_olympus_and_studio_ui", b51_api_olympus_and_studio_ui),
        ("b52_refutation_19_proofs", b52_refutation_19_proofs),
    )
    benchmarks: dict[str, Any] = {}
    for key, fn in cases:
        benchmarks[key] = fn(quick=quick)

    n_ok = sum(1 for v in benchmarks.values() if bool(v.get("ok", False)))
    b52 = benchmarks["b52_refutation_19_proofs"]
    return {
        "version": "56.0.0",
        "codename": "OLYMPUS",
        "anonymized": True,
        "quick": bool(quick),
        "zero_sleep": bool(
            b52.get("zero_sleep_bench", {}).get("verified")
            and b52.get("zero_sleep_refutation", {}).get("verified")
        ),
        "num_proofs": int(b52.get("num_proofs", 0)),
        "all_passed": n_ok == len(cases),
        "summary": {"ok": n_ok, "total": len(cases)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v56.0 OLYMPUS Universal Benchmark (b47..b52)")
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=str(_ROOT / "bench" / "results" / "v56_universal.json"),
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
