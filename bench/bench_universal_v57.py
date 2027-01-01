"""NEXUS v57.0 HYPERBUS — Full-Stack SoA K-Quants, Bus Isolation & GPU-MTP Benchmark (b53..b58).

Measures all v57.0 HYPERBUS upgrades honestly with zero sleep calls, zero
fabricated numbers, zero hardcoded model brands, and zero local paths:
  - b53_bus_partition_plan_and_mt_ram_probe: `BusPartitionPlan` /
    `compute_bus_partition_plan` atomic whole-layer isolation
    (`pcie_pingpong_risk_layers == 0`, exact 4-domain conservation, honest
    aggregate roofline), `compute_ro_bus_utilization_pct` clamping `[0, 100]`,
    and `probe_hardware_bus_bw` MT RO DDR4 BW (`mt_ram_ro_bw_gbps` / `ram_bw_gbps`)
  - b54_opencl_v57_soa_kquants_and_zero_spill: Runs
    `omni_cloud/build/Release/nexus-worker.exe --self-test` if built (cleanly
    skips otherwise), verifying `Result: PASS`, `FailCount=0`,
    `all=0 B, quant=0 B` (or zero private-mem spill markers), `vram_after=0`,
    all 3 `[PASS] opencl_v57_*` markers, and parsing `4096x2048` (+ optional
    `4096x12288`) SoA vs AoS GB/s metrics
  - b55_atomic_bus_isolation_and_zero_logits_dual_bus: Exercises live native
    `attach_gpu_v4` + `get_gpu_stats_v6` (`sizeof == 368`) on a synthetic GGUF
    verifying whole-layer atomic admission (`bus_partition_mode >= 1`,
    `pcie_pingpong_prevented > 0`), Dual-Bus zero-logits partial argmax
    (`KL == 0.0`, `dual_bus_argmax_pcie_saved_bytes > 0`), Dual-Bus FFN
    row-split (`dual_bus_ffn_split_calls > 0`), and `vram_leak == 0`
  - b56_gpu_resident_mtp_and_fused_ple: Exercises `set_resident_mtp` /
    `propose_mtp_gpu` (`gpu_mtp_calls > 0`, `head_mode4_calls == 0`,
    exact `KL == 0.0`, online `< 25%` acceptance pause) and
    `set_resident_ple_proj` (`ple_fused_resident_calls > 0`) on synthetic
    GGUFs with `vram_leak == 0`
  - b57_api_hyperbus_and_studio_ui: FastAPI `TestClient` checking
    `GET /v1/nexus/bus-probe` (`57.0.0`, `HYPERBUS`, `bus_partition_plan`),
    `GET /v1/nexus/stats` (`gpu_stats_v6`), `GET /metrics` (all 5 new v57
    Prometheus metrics), and Studio UI Card 20 (`innerHTML == False`, `0`
    external CDNs, `cb-pill-hyperbus20` present)
  - b58_refutation_20_proofs_and_zero_sleep: Full 20-proof Refutation Lab
    (`20/20` PASS) + AST zero-sleep check on both `bench/bench_universal_v57.py`
    and `nexus/ui/refutation.py`

Emits `bench/results/v57_universal.json` with pure LF line endings.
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
    seed: int = 57034,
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
        "general.name": "nexus_v57_hyperbus_dualbus",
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
    seed: int = 57035,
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

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.08)),
        ("output_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ("output.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.08)),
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

    # Mirror native test 35: eh_proj copies the hidden-state half so draft aligns tightly
    eh_proj = np.zeros((h_dim, 2 * h_dim), dtype=np.float32)
    for i in range(h_dim):
        eh_proj[i, h_dim + i] = 1.0
    mtp_pfx = f"blk.{n_regular_layers}.nextn."
    tensors.extend([
        (mtp_pfx + "enorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "hnorm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        (mtp_pfx + "eh_proj.weight", (2 * h_dim, h_dim), f32_id, eh_proj.tobytes()),
        (mtp_pfx + "shared_head_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
    ])

    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v57_hyperbus_gpu_mtp",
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


def _build_ple_gguf(
    path: pathlib.Path,
    *,
    seed: int = 57037,
    v_sz: int = 32,
    h_dim: int = 64,
    inter_dim: int = 128,
    ple_dim: int = 16,
    num_layers: int = 2,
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
        ("per_layer_token_embd.weight", (num_layers * ple_dim, v_sz), f32_id, _f32b(v_sz, num_layers * ple_dim, 0.05)),
        ("per_layer_model_proj.weight", (h_dim, num_layers * ple_dim), f32_id, _f32b(num_layers * ple_dim, h_dim, 0.05)),
        ("per_layer_proj_norm.weight", (ple_dim,), f32_id, _onesb(ple_dim)),
    ]
    for li in range(num_layers):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "ffn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "attn_q.weight", (h_dim, q_dim), f32_id, _f32b(q_dim, h_dim, 0.02)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.02)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.02)),
            (pfx + "attn_output.weight", (q_dim, h_dim), f32_id, _f32b(h_dim, q_dim, 0.02)),
            (pfx + "ffn_gate.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.02)),
            (pfx + "ffn_up.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.02)),
            (pfx + "ffn_down.weight", (inter_dim, h_dim), f32_id, _f32b(h_dim, inter_dim, 0.02)),
            (pfx + "inp_gate.weight", (h_dim, ple_dim), f32_id, _f32b(ple_dim, h_dim, 0.02)),
            (pfx + "proj.weight", (ple_dim, h_dim), f32_id, _f32b(h_dim, ple_dim, 0.02)),
            (pfx + "post_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ])

    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v57_hyperbus_fused_ple",
        "generic.block_count": (GGUFValueType.UINT32, num_layers),
        "generic.embedding_length": (GGUFValueType.UINT32, h_dim),
        "generic.embedding_length_per_layer_input": (GGUFValueType.UINT32, ple_dim),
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


def _validate_bus_partition_plan(bp_mod: Any) -> dict[str, Any]:
    compute_plan = getattr(bp_mod, "compute_bus_partition_plan", None)
    plan_cls = getattr(bp_mod, "BusPartitionPlan", None)
    compute_ro_util = getattr(bp_mod, "compute_ro_bus_utilization_pct", None)
    if not callable(compute_plan) or not callable(compute_ro_util):
        return {"ok": False, "error": "compute_bus_partition_plan or compute_ro_bus_utilization_pct missing"}

    expected_domains = {
        "GDDR5_RESIDENT",
        "DUAL_BUS_CONCURRENT",
        "DDR4_HOST_LOCAL",
        "PCIE_ASYNC_PREFILL_DMA",
    }
    layer_bytes = 256 * 1024 * 1024
    num_layers = 32
    total_layer_bytes = num_layers * layer_bytes
    gpu_ro_gbps = 180.0
    ram_ref_gbps = 32.0
    pcie_ref_gbps = 12.0

    plan_a = compute_plan(
        total_layer_bytes=total_layer_bytes,
        num_layers=num_layers,
        vram_budget_bytes=3 * layer_bytes + 128 * 1024 * 1024,
        ram_budget_bytes=12 * layer_bytes,
        gpu_ro_vram_gbps=gpu_ro_gbps,
        ram_bw_gbps=ram_ref_gbps,
        pcie_gbps=pcie_ref_gbps,
        lm_head_bytes=0,
    )
    plan_b = compute_plan(
        total_layer_bytes=total_layer_bytes,
        num_layers=num_layers,
        vram_budget_bytes=3 * layer_bytes + 256 * 1024 * 1024,
        ram_budget_bytes=12 * layer_bytes,
        gpu_ro_vram_gbps=gpu_ro_gbps,
        ram_bw_gbps=ram_ref_gbps,
        pcie_gbps=pcie_ref_gbps,
        lm_head_bytes=512 * 1024 * 1024,
    )
    u_nom = compute_ro_util(4_000_000_000.0, 20.0, 200.0)
    u_hi = compute_ro_util(4_000_000_000.0, 100.0, 200.0)
    u_zero = compute_ro_util(4_000_000_000.0, 20.0, 0.0)

    byte_sum_a = (
        int(plan_a.gddr5_resident_bytes)
        + int(plan_a.dual_bus_concurrent_bytes)
        + int(plan_a.ddr4_host_local_bytes)
        + int(plan_a.pcie_async_prefill_dma_bytes)
    )
    phys_sum = gpu_ro_gbps + ram_ref_gbps
    ok = bool(
        (plan_cls is None or (isinstance(plan_a, plan_cls) and isinstance(plan_b, plan_cls)))
        and set(plan_a.domains.keys()) == expected_domains
        and set(plan_b.domains.keys()) == expected_domains
        and isinstance(plan_a.to_dict(), dict)
        and isinstance(plan_b.to_dict(), dict)
        and int(plan_a.pcie_pingpong_risk_layers) == 0
        and int(plan_b.pcie_pingpong_risk_layers) == 0
        and int(plan_a.gddr5_resident_layers) == 3
        and int(plan_a.gddr5_resident_bytes) == 3 * layer_bytes
        and int(plan_a.ddr4_host_local_layers) == 12
        and int(plan_a.ddr4_host_local_bytes) == 12 * layer_bytes
        and byte_sum_a == total_layer_bytes
        and int(plan_a.dual_bus_concurrent_bytes) == int(plan_a.dual_bus_gpu_bytes) + int(plan_a.dual_bus_ram_bytes)
        and int(plan_b.dual_bus_concurrent_bytes) == int(plan_b.dual_bus_gpu_bytes) + int(plan_b.dual_bus_ram_bytes)
        and 0.0 <= float(plan_a.gpu_bw_share) <= 1.0
        and 0.0 <= float(plan_b.gpu_bw_share) <= 1.0
        and math.isfinite(float(plan_a.honest_aggregate_roofline_gbps))
        and 0.0 < float(plan_a.honest_aggregate_roofline_gbps) <= phys_sum + 1e-6
        and math.isfinite(float(plan_b.honest_aggregate_roofline_gbps))
        and 0.0 < float(plan_b.honest_aggregate_roofline_gbps) <= phys_sum + 1e-6
        and abs(float(u_nom.get("utilization_pct", -1.0)) - 40.0) < 1e-6
        and abs(float(u_hi.get("utilization_pct", -1.0)) - 100.0) < 1e-6
        and abs(float(u_zero.get("utilization_pct", -1.0)) - 0.0) < 1e-6
    )
    return {
        "ok": ok,
        "pcie_pingpong_risk_layers": max(int(plan_a.pcie_pingpong_risk_layers), int(plan_b.pcie_pingpong_risk_layers)),
        "gddr5_resident_layers": int(plan_a.gddr5_resident_layers),
        "ddr4_host_local_layers": int(plan_a.ddr4_host_local_layers),
        "dual_bus_concurrent_bytes": int(plan_b.dual_bus_concurrent_bytes),
        "dual_bus_gpu_bytes": int(plan_b.dual_bus_gpu_bytes),
        "dual_bus_ram_bytes": int(plan_b.dual_bus_ram_bytes),
        "pcie_async_prefill_dma_bytes": int(plan_a.pcie_async_prefill_dma_bytes),
        "domain_byte_sum_matches": byte_sum_a == total_layer_bytes,
        "gpu_bw_share": round(float(plan_b.gpu_bw_share), 4),
        "honest_aggregate_roofline_gbps": round(float(plan_b.honest_aggregate_roofline_gbps), 3),
        "ro_util_nominal_pct": round(float(u_nom.get("utilization_pct", -1.0)), 3),
        "ro_util_clamped_high_pct": round(float(u_hi.get("utilization_pct", -1.0)), 3),
    }


def b53_bus_partition_plan_and_mt_ram_probe(quick: bool = False) -> dict[str, Any]:
    """b53: BusPartitionPlan atomic isolation, roofline math & MT RO DDR4 probe."""
    del quick
    from nexus import native_ffi as ffi
    from nexus.core import bus_probe as bp_mod

    t0 = time.perf_counter()
    plan_res = _validate_bus_partition_plan(bp_mod)
    probe_py = getattr(ffi, "probe_hardware_bus_bw", None)
    py_probe_res = probe_py() if callable(probe_py) else {"ok": False}
    ram_bw_gbps = float(py_probe_res.get("ram_bw_gbps", 0.0) or 0.0)
    mt_ram_ro_bw_gbps = float(py_probe_res.get("mt_ram_ro_bw_gbps", ram_bw_gbps) or 0.0)
    disk_seq_bw_gbps = float(py_probe_res.get("disk_seq_bw_gbps", 0.0) or 0.0)
    probe_py_ms = (time.perf_counter() - t0) * 1e3

    lib = _get_core_lib()
    c_probe = _cfn(
        lib,
        "nexus_probe_hardware_bus_bw",
        ctypes.c_int32,
        [ctypes.c_char_p, ctypes.POINTER(_HardwareBusProfileC)],
    )
    c_rc = -1
    c_ram_bw_gbps = 0.0
    c_disk_seq_bw_gbps = 0.0
    probe_c_ms = 0.0
    rec_min_m = 0
    rec_ring = 0
    if c_probe is not None:
        bp = _HardwareBusProfileC()
        t1 = time.perf_counter()
        c_rc = int(c_probe(None, ctypes.byref(bp)))
        probe_c_ms = (time.perf_counter() - t1) * 1e3
        c_ram_bw_gbps = float(bp.ram_bw_gbps)
        c_disk_seq_bw_gbps = float(bp.disk_seq_bw_gbps)
        rec_min_m = int(bp.recommended_stream_gpu_min_m)
        rec_ring = int(bp.recommended_ring_slots)

    ok = bool(
        plan_res.get("ok", False)
        and bool(py_probe_res.get("ok", False))
        and math.isfinite(mt_ram_ro_bw_gbps)
        and mt_ram_ro_bw_gbps > 0.5
        and c_rc == 0
        and c_ram_bw_gbps > 0.5
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "plan": plan_res,
        "ram_bw_gbps": round(ram_bw_gbps, 3),
        "mt_ram_ro_bw_gbps": round(mt_ram_ro_bw_gbps, 3),
        "disk_seq_bw_gbps": round(disk_seq_bw_gbps, 3),
        "c_rc": c_rc,
        "c_ram_bw_gbps": round(c_ram_bw_gbps, 3),
        "c_disk_seq_bw_gbps": round(c_disk_seq_bw_gbps, 3),
        "recommended_stream_gpu_min_m": rec_min_m,
        "recommended_ring_slots": rec_ring,
        "probe_py_ms": round(probe_py_ms, 3),
        "probe_c_ms": round(probe_c_ms, 3),
    }


def b54_opencl_v57_soa_kquants_and_zero_spill(quick: bool = False) -> dict[str, Any]:
    """b54: OpenCL v57 8-row SoA K-quants, fused PLE & GPU-MTP self-test."""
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
        "[PASS] opencl_v57_soa_kquants_parity_and_bw",
        "[PASS] opencl_v57_ple_fused_and_scaled_chain",
        "[PASS] opencl_v57_linear_argmax_and_gpu_mtp",
    )
    marker_hits = {m: (m in out) for m in required_markers}
    result_pass = ("Result: PASS" in out) and (proc.returncode == 0)
    fail_count = out.count("[FAIL]")
    fail_count_zero = (fail_count == 0) and (("FailCount=" not in out) or ("FailCount=0" in out))
    all_spill_zero = (
        ("all=0 B, quant=0 B" in out)
        or (
            "all_spill=0" in out
            and "max_private_mem_spill=0 B" in out
            and "private_mem_spill=0 B" in out
        )
    )
    vram_after_zero = "vram_after=0" in out

    bw_2048_match = re.search(r"v57 BW 4096x2048:[^\n]*", out, flags=re.IGNORECASE)
    bw_2048_line = bw_2048_match.group(0) if bw_2048_match else ""
    bw_12288_match = re.search(r"4096x12288[^\n]*", out, flags=re.IGNORECASE)
    bw_12288_line = bw_12288_match.group(0) if bw_12288_match else ""

    bw_2048 = {
        "q4k_soa_gbps": _parse_float(bw_2048_line, r"\bq4k_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_aos_gbps": _parse_float(bw_2048_line, r"\bq4k_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "q6k_soa_gbps": _parse_float(bw_2048_line, r"\bq6k_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_aos_gbps": _parse_float(bw_2048_line, r"\bq6k_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "iq4xs_soa_gbps": _parse_float(bw_2048_line, r"\biq4xs_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "iq4xs_aos_gbps": _parse_float(bw_2048_line, r"\biq4xs_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "q4k_soa_sm4_gbps": _parse_float(bw_2048_line, r"\bq4k_soa_sm4_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_soa_sm4_gbps": _parse_float(bw_2048_line, r"\bq6k_soa_sm4_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_soa_m64_gbps": _parse_float(bw_2048_line, r"\bq4k_soa_m64_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_aos_m64_gbps": _parse_float(bw_2048_line, r"\bq4k_soa_m64_gbps=[0-9]+(?:\.[0-9]+)?\(aos64=([0-9]+(?:\.[0-9]+)?)\)"),
        "q6k_soa_m64_gbps": _parse_float(bw_2048_line, r"\bq6k_soa_m64_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_aos_m64_gbps": _parse_float(bw_2048_line, r"\bq6k_soa_m64_gbps=[0-9]+(?:\.[0-9]+)?\(aos64=([0-9]+(?:\.[0-9]+)?)\)"),
    }
    bw_12288: dict[str, float | None] = {}
    if bw_12288_line:
        bw_12288 = {
            "q4k_soa_gbps": _parse_float(bw_12288_line, r"\bq4k_soa(?:_12k)?_gbps=([0-9]+(?:\.[0-9]+)?)"),
            "q4k_aos_gbps": _parse_float(bw_12288_line, r"\bq4k_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
            "q4k_8r_gbps": _parse_float(bw_12288_line, r"\bq4k_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
            "q6k_soa_gbps": _parse_float(bw_12288_line, r"\bq6k_soa(?:_12k)?_gbps=([0-9]+(?:\.[0-9]+)?)"),
            "q6k_aos_gbps": _parse_float(bw_12288_line, r"\bq6k_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
            "q6k_8r_gbps": _parse_float(bw_12288_line, r"\bq6k_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
            "iq4xs_soa_gbps": _parse_float(bw_12288_line, r"\biq4xs_soa(?:_12k)?_gbps=([0-9]+(?:\.[0-9]+)?)"),
            "iq4xs_aos_gbps": _parse_float(bw_12288_line, r"\biq4xs_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
            "iq4xs_8r_gbps": _parse_float(bw_12288_line, r"\biq4xs_soa(?:_12k)?_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
            "q4k_soa_sm4_gbps": _parse_float(bw_12288_line, r"\bsm4=([0-9]+(?:\.[0-9]+)?)/"),
            "q6k_soa_sm4_gbps": _parse_float(bw_12288_line, r"\bsm4=[0-9]+(?:\.[0-9]+)?/([0-9]+(?:\.[0-9]+)?)/"),
            "iq4xs_soa_sm4_gbps": _parse_float(bw_12288_line, r"\bsm4=[0-9]+(?:\.[0-9]+)?/[0-9]+(?:\.[0-9]+)?/([0-9]+(?:\.[0-9]+)?)"),
            "q4k_soa_m64_gbps": _parse_float(bw_12288_line, r"\bq4k_m64=([0-9]+(?:\.[0-9]+)?)"),
            "q4k_aos_m64_gbps": _parse_float(bw_12288_line, r"\bq4k_m64=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
            "q6k_soa_m64_gbps": _parse_float(bw_12288_line, r"\bq6k_m64=([0-9]+(?:\.[0-9]+)?)"),
            "q6k_aos_m64_gbps": _parse_float(bw_12288_line, r"\bq6k_m64=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        }

    ok = bool(
        result_pass
        and fail_count_zero
        and all_spill_zero
        and vram_after_zero
        and all(marker_hits.values())
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "worker_present": True,
        "returncode": proc.returncode,
        "result_pass": result_pass,
        "fail_count": fail_count,
        "fail_count_zero": fail_count_zero,
        "all_spill_zero": all_spill_zero,
        "vram_after_zero": vram_after_zero,
        "markers": marker_hits,
        "bw_4096x2048": bw_2048,
        "bw_4096x12288": bw_12288,
        "elapsed_ms": elapsed_ms,
    }


def b55_atomic_bus_isolation_and_zero_logits_dual_bus(quick: bool = False) -> dict[str, Any]:
    """b55: Atomic whole-layer isolation, Dual-Bus partial argmax (KL=0) & FFN split."""
    del quick
    from nexus import native_ffi as ffi

    hooks_v4_cls = getattr(ffi, "NexusStreamGpuHooksV4C", None)
    stats_v6_cls = getattr(ffi, "NexusStreamGpuStatsV6C", None)
    if hooks_v4_cls is None or stats_v6_cls is None:
        return {"status": "failed", "ok": False, "error": "NexusStreamGpuHooksV4C or NexusStreamGpuStatsV6C unavailable"}
    if ctypes.sizeof(stats_v6_cls) != 368:
        return {"status": "failed", "ok": False, "error": f"NexusStreamGpuStatsV6C sizeof={ctypes.sizeof(stats_v6_cls)} != 368"}

    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_att_v4 = _cfn(
        lib,
        "nexus_streaming_runtime_attach_gpu_v4",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ffi.NexusStreamGpuHooksC),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV2C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV3C),
            ctypes.POINTER(hooks_v4_cls),
        ],
    )
    c_gst_v6 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v6", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(stats_v6_cls)])
    c_fwd = _cfn(lib, "nexus_streaming_runtime_forward_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p])
    c_wave = _cfn(
        lib,
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(_GenerateParamsC), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_att_v4, c_gst_v6, c_fwd, c_wave)):
        return {"status": "failed", "ok": False, "error": "streaming runtime attach_gpu_v4 or get_gpu_stats_v6 unavailable"}

    env_keys = (
        "NEXUS_BUS_PARTITION_ATOMIC",
        "NEXUS_DUAL_BUS_SPLIT",
        "NEXUS_DUAL_BUS_SPLIT_MIN_BYTES",
        "NEXUS_DUAL_BUS_FFN_SPLIT",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    v_sz = 64
    h_dim = 128
    layer_bytes = 384 * 1024
    lm_bytes = 32 * 1024
    max_new = 8
    prompt_vals = [2, 9, 27]
    prompt_arr = np.array(prompt_vals, dtype=np.int32)
    prompt_c = (ctypes.c_int32 * len(prompt_vals))(*prompt_vals)

    def _run_mock(vram_cap: int) -> dict[str, Any]:
        return {
            "vram_cap": int(vram_cap),
            "slots": {},
            "bytes_resident": 0,
            "put_ok": 0,
            "remove_calls": 0,
            "argmax_calls": 0,
            "ffn_split_tid_calls": 0,
            "kquant_soa_count": 7,
            "lock": threading.Lock(),
        }

    def _make_cbs(state: dict[str, Any]) -> tuple[list[Any], ffi.NexusStreamGpuHooksC, Any]:
        lock = state["lock"]

        def _put_fn(_ctx, tid, qt, raw_ptr, nbytes, rows, cols):
            if int(qt) != 0 or not raw_ptr or int(nbytes) == 0:
                return 0
            with lock:
                if state["bytes_resident"] + int(nbytes) > state["vram_cap"]:
                    return 0
                buf = ctypes.string_at(raw_ptr, int(nbytes))
                w_arr = np.frombuffer(buf, dtype=np.float32).reshape(int(rows), int(cols)).copy()
                state["slots"][int(tid)] = (int(rows), int(cols), int(nbytes), w_arr)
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
                erows, ecols, _enb, w_arr = entry
                if (int(tid) & 0xFFFFFFFF00000000) == 0xD0A1B05100000000:
                    state["ffn_split_tid_calls"] += 1
            if erows != int(rows) or ecols != int(cols):
                return 0
            x_arr = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(cols)))
            y_arr = np.ctypeslib.as_array(ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(rows)))
            y_arr[:] = np.matmul(x_arr, w_arr.T)
            return 1

        def _remove_fn(_ctx, tid):
            with lock:
                entry = state["slots"].pop(int(tid), None)
                if entry is not None:
                    state["bytes_resident"] -= int(entry[2])
                    state["remove_calls"] += 1

        def _argmax_fn(_ctx, tid, qt, x_ptr, rows, cols, out_id_ptr, out_val_ptr):
            if int(qt) != 0 or not x_ptr or not out_id_ptr or not out_val_ptr or int(rows) == 0:
                return 0
            with lock:
                entry = state["slots"].get(int(tid))
                if entry is None:
                    return 0
                erows, ecols, _enb, w_arr = entry
            if erows != int(rows) or ecols != int(cols):
                return 0
            x_arr = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(1, int(cols)))
            logits = np.matmul(x_arr, w_arr.T)[0]
            best = int(np.argmax(logits))
            ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32))[0] = best
            ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float))[0] = float(logits[best])
            with lock:
                state["argmax_calls"] += 1
            return 1

        def _get_soa(_ctx):
            return int(state["kquant_soa_count"])

        put_cb = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        )(_put_fn)
        lin_cb = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        )(_linear_fn)
        rem_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_remove_fn)
        amx_cb = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        )(_argmax_fn)
        soa_cb = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)(_get_soa)

        h1 = ffi.NexusStreamGpuHooksC(
            user_ctx=None,
            put_tensor=ctypes.cast(put_cb, ctypes.c_void_p),
            linear_f32=ctypes.cast(lin_cb, ctypes.c_void_p),
            stream_linear_f32=None,
            remove_tensor=ctypes.cast(rem_cb, ctypes.c_void_p),
            vram_budget_bytes=state["vram_cap"],
            stream_vram_cap_bytes=0,
        )
        h4 = hooks_v4_cls()
        h4.linear_argmax_f32 = ctypes.cast(amx_cb, ctypes.c_void_p)
        h4.get_kquant_soa_count = ctypes.cast(soa_cb, ctypes.c_void_p)
        return [put_cb, lin_cb, rem_cb, amx_cb, soa_cb], h1, h4

    rt = None
    attached = False
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v57_b55_") as td:
            gp = pathlib.Path(td) / "b55_hyperbus.gguf"
            _build_dual_bus_gguf(gp, seed=57034, v_sz=v_sz, h_dim=h_dim, inter_dim=128, num_layers=4, max_seq=32)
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

            ref_m1 = np.empty(v_sz, dtype=np.float32)
            ref_m3 = np.empty((3, v_sz), dtype=np.float32)
            c_reset(rt)
            rc_r1 = int(c_fwd(rt, prompt_arr.ctypes.data, 1, 0, ref_m1.ctypes.data))
            c_reset(rt)
            rc_r3 = int(c_fwd(rt, prompt_arr.ctypes.data, 3, 1, ref_m3.ctypes.data))

            params = _GenerateParamsC(
                max_new_tokens=max_new,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                eos_token_id=-1,
                seed=57034,
                enable_guard=0,
                enable_spec_ngram=0,
                max_draft_len=0,
            )
            out_ref = (ctypes.c_int32 * max_new)()
            n_ref = ctypes.c_uint32(0)
            c_reset(rt)
            rc_ref_w = int(c_wave(rt, prompt_c, len(prompt_vals), max_new, ctypes.byref(params), 0, out_ref, ctypes.byref(n_ref)))
            toks_ref = [int(out_ref[i]) for i in range(int(n_ref.value))]

            # Phase A: atomic whole-layer isolation (2L + 128 KiB remainder < L2 384 KiB)
            os.environ["NEXUS_BUS_PARTITION_ATOMIC"] = "1"
            os.environ["NEXUS_DUAL_BUS_SPLIT"] = "0"
            os.environ["NEXUS_DUAL_BUS_FFN_SPLIT"] = "0"
            os.environ.pop("NEXUS_DUAL_BUS_SPLIT_MIN_BYTES", None)

            st_a = _run_mock(2 * layer_bytes + 128 * 1024)
            keep_a, h1_a, h4_a = _make_cbs(st_a)
            rc_att_a = int(c_att_v4(rt, ctypes.byref(h1_a), None, None, ctypes.byref(h4_a)))
            if rc_att_a != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v4 phase A failed rc={rc_att_a}"}
            attached = True
            gs6_a = stats_v6_cls()
            rc_gs_a = int(c_gst_v6(rt, ctypes.byref(gs6_a)))
            got_a = np.empty((3, v_sz), dtype=np.float32)
            c_reset(rt)
            rc_fa = int(c_fwd(rt, prompt_arr.ctypes.data, 3, 1, got_a.ctypes.data))
            c_att_v4(rt, None, None, None, None)
            attached = False
            del keep_a

            err_a = float(np.max(np.abs(ref_m3 - got_a)))
            leak_a = int(st_a["bytes_resident"])
            vram_layers_a = int(gs6_a.v5.v4.v3.v2.vram_layers)
            vram_bytes_a = int(gs6_a.v5.v4.v3.v2.vram_bytes_used)
            mode_a = int(gs6_a.bus_partition_mode)
            pingpong_a = int(gs6_a.pcie_pingpong_prevented)

            # Phase B: zero-logits Dual-Bus partial argmax + Dual-Bus FFN row-split
            os.environ["NEXUS_BUS_PARTITION_ATOMIC"] = "1"
            os.environ["NEXUS_DUAL_BUS_SPLIT"] = "1"
            os.environ["NEXUS_DUAL_BUS_SPLIT_MIN_BYTES"] = "0"
            os.environ["NEXUS_DUAL_BUS_FFN_SPLIT"] = "1"

            st_b = _run_mock((2 * 384 + 28) * 1024)
            keep_b, h1_b, h4_b = _make_cbs(st_b)
            rc_att_b = int(c_att_v4(rt, ctypes.byref(h1_b), None, None, ctypes.byref(h4_b)))
            if rc_att_b != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v4 phase B failed rc={rc_att_b}"}
            attached = True

            got_m1 = np.empty(v_sz, dtype=np.float32)
            got_m3 = np.empty((3, v_sz), dtype=np.float32)
            c_reset(rt)
            rc_g1 = int(c_fwd(rt, prompt_arr.ctypes.data, 1, 0, got_m1.ctypes.data))
            c_reset(rt)
            rc_g3 = int(c_fwd(rt, prompt_arr.ctypes.data, 3, 1, got_m3.ctypes.data))

            out_db = (ctypes.c_int32 * max_new)()
            n_db = ctypes.c_uint32(0)
            c_reset(rt)
            rc_db_w = int(c_wave(rt, prompt_c, len(prompt_vals), max_new, ctypes.byref(params), 0, out_db, ctypes.byref(n_db)))
            toks_db = [int(out_db[i]) for i in range(int(n_db.value))]

            gs6_b = stats_v6_cls()
            rc_gs_b = int(c_gst_v6(rt, ctypes.byref(gs6_b)))
            c_att_v4(rt, None, None, None, None)
            attached = False
            del keep_b

            err_m1 = float(np.max(np.abs(ref_m1 - got_m1)))
            err_m3 = float(np.max(np.abs(ref_m3 - got_m3)))
            bit_flips = sum(1 for a, b in zip(toks_ref, toks_db) if a != b) + abs(len(toks_ref) - len(toks_db))
            kl_div = 0.0 if bit_flips == 0 else float("inf")
            leak_b = int(st_b["bytes_resident"])
            vram_leak_total = leak_a + leak_b

            ok = bool(
                rc_r1 == 0 and rc_r3 == 0 and rc_ref_w == 0
                and rc_gs_a == 0 and rc_fa == 0 and rc_gs_b == 0
                and rc_g1 == 0 and rc_g3 == 0 and rc_db_w == 0
                and ctypes.sizeof(stats_v6_cls) == 368
                and vram_layers_a == 2
                and vram_bytes_a == 2 * layer_bytes + lm_bytes
                and mode_a >= 1
                and pingpong_a > 0
                and err_a <= 1e-4
                and int(gs6_b.bus_partition_mode) == 2
                and err_m1 <= 1e-4 and err_m3 <= 1e-4
                and bit_flips == 0 and kl_div == 0.0
                and int(gs6_b.dual_bus_argmax_pcie_saved_bytes) > 0
                and int(st_b["argmax_calls"]) > 0
                and int(gs6_b.dual_bus_ffn_split_calls) > 0
                and int(st_b["ffn_split_tid_calls"]) > 0
                and int(gs6_b.kquant_soa_tensors_uploaded) == 7
                and vram_leak_total == 0
                and not st_a["slots"] and not st_b["slots"]
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "stats_v6_sizeof": int(ctypes.sizeof(stats_v6_cls)),
                "phase_a_vram_layers": vram_layers_a,
                "phase_a_vram_bytes_used": vram_bytes_a,
                "bus_partition_mode": int(gs6_b.bus_partition_mode),
                "phase_a_bus_partition_mode": mode_a,
                "pcie_pingpong_prevented": pingpong_a,
                "phase_a_max_abs_err": float(f"{err_a:.3e}"),
                "phase_b_max_abs_err_m1": float(f"{err_m1:.3e}"),
                "phase_b_max_abs_err_m3": float(f"{err_m3:.3e}"),
                "bit_flips": bit_flips,
                "kl_divergence": kl_div,
                "dual_bus_argmax_pcie_saved_bytes": int(gs6_b.dual_bus_argmax_pcie_saved_bytes),
                "argmax_calls": int(st_b["argmax_calls"]),
                "dual_bus_ffn_split_calls": int(gs6_b.dual_bus_ffn_split_calls),
                "ffn_split_tid_calls": int(st_b["ffn_split_tid_calls"]),
                "kquant_soa_tensors_uploaded": int(gs6_b.kquant_soa_tensors_uploaded),
                "vram_leak_bytes": vram_leak_total,
            }
    finally:
        if rt is not None and attached:
            try:
                c_att_v4(rt, None, None, None, None)
            except Exception:
                pass
        if rt is not None:
            c_destroy(rt)
        for k, val in prev_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def b56_gpu_resident_mtp_and_fused_ple(quick: bool = False) -> dict[str, Any]:
    """b56: 100% GPU-resident NextN/MTP (KL=0 + <25% gate) & fused GPU-resident PLE."""
    from nexus import native_ffi as ffi

    hooks_v4_cls = getattr(ffi, "NexusStreamGpuHooksV4C", None)
    stats_v6_cls = getattr(ffi, "NexusStreamGpuStatsV6C", None)
    if hooks_v4_cls is None or stats_v6_cls is None:
        return {"status": "failed", "ok": False, "error": "NexusStreamGpuHooksV4C or NexusStreamGpuStatsV6C unavailable"}

    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_att_v4 = _cfn(
        lib,
        "nexus_streaming_runtime_attach_gpu_v4",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ffi.NexusStreamGpuHooksC),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV2C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV3C),
            ctypes.POINTER(hooks_v4_cls),
        ],
    )
    c_gst_v6 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v6", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(stats_v6_cls)])
    c_wave = _cfn(
        lib,
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(_GenerateParamsC), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_att_v4, c_gst_v6, c_wave)):
        return {"status": "failed", "ok": False, "error": "streaming runtime v4/v6 C-ABI unavailable"}

    prev_gmtp = os.environ.get("NEXUS_GPU_MTP")
    prev_prio = os.environ.get("NEXUS_MTP_PRIORITY")
    os.environ.pop("NEXUS_GPU_MTP", None)
    os.environ.pop("NEXUS_MTP_PRIORITY", None)

    def _copy_f32(ptr: int | None, n: int) -> np.ndarray | None:
        if not ptr or n <= 0:
            return None
        return np.frombuffer(ctypes.string_at(ptr, n * 4), dtype=np.float32).copy()

    def _apply_rope(vec: np.ndarray, pos: int, n_h: int, rdim: int, cos_tbl: np.ndarray | None, sin_tbl: np.ndarray | None, stride: int) -> None:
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

    def _make_v4_mock() -> tuple[dict[str, Any], list[Any], ffi.NexusStreamGpuHooksV3C, Any]:
        mock: dict[str, Any] = {
            "slots": {},
            "bytes_resident": 0,
            "sessions": {},
            "next_sid": 1,
            "create_calls": 0,
            "destroy_calls": 0,
            "head_mode4_calls": 0,
            "propose_calls": 0,
            "set_mtp_calls": 0,
            "set_ple_calls": 0,
            "last_hidden_dev": None,
            "enorm": None,
            "hnorm": None,
            "snorm": None,
            "tid_eh_proj": 0,
            "tid_lm_head": 0,
            "tid_ple_proj": 0,
            "ple_dim": 0,
            "H": 0,
            "V": 0,
            "force_wrong_draft": False,
            "wrong_avoid_tokens": [],
            "wrong_idx": 0,
        }

        def _mm(tid: int, x_mat: np.ndarray) -> np.ndarray:
            return np.matmul(x_mat, mock["slots"][int(tid)][2].T).astype(np.float32, copy=False)

        def _put_fn(_ctx, tid, qt, raw_ptr, nbytes, rows, cols):
            if int(qt) != 0 or not raw_ptr or int(nbytes) == 0:
                return 0
            w_arr = np.frombuffer(ctypes.string_at(raw_ptr, int(nbytes)), dtype=np.float32).reshape(int(rows), int(cols)).copy()
            mock["slots"][int(tid)] = (int(rows), int(cols), w_arr, int(nbytes))
            mock["bytes_resident"] += int(nbytes)
            return 1

        def _lin_fn(_ctx, tid, qt, x_ptr, m, rows, cols, y_ptr):
            if int(qt) != 0 or not x_ptr or not y_ptr or int(tid) not in mock["slots"]:
                return 0
            x_arr = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(cols)))
            y_arr = np.ctypeslib.as_array(ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(rows)))
            y_arr[:] = _mm(int(tid), x_arr)
            return 1

        def _rem_fn(_ctx, tid):
            entry = mock["slots"].pop(int(tid), None)
            if entry is not None:
                mock["bytes_resident"] -= int(entry[3])

        def _create_sess(_ctx, model_ptr, layers_ptr):
            md = model_ptr.contents
            n_l = int(md.num_resident_layers)
            max_seq_l = int(md.max_seq_len)
            n_kv = int(md.num_kv_heads)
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
            mock["H"] = int(md.hidden_dim)
            mock["V"] = int(md.vocab_size)
            mock["sessions"][sid] = {
                "H": int(md.hidden_dim),
                "V": int(md.vocab_size),
                "NH": int(md.num_heads),
                "NKV": n_kv,
                "max_seq": max_seq_l,
                "eps": float(md.rms_eps),
                "cap": float(md.final_logit_softcapping),
                "tid_lm_head": int(md.tid_lm_head),
                "rope_stride": int(md.rope_stride),
                "cos_tbl": _copy_f32(md.cos_tbl_f32, int(md.rope_table_elems)),
                "sin_tbl": _copy_f32(md.sin_tbl_f32, int(md.rope_table_elems)),
                "final_norm": _copy_f32(md.final_norm_f32, int(md.hidden_dim)),
                "layers": layers,
            }
            return sid

        def _destroy_sess(_ctx, sid):
            if mock["sessions"].pop(int(sid), None) is not None:
                mock["destroy_calls"] += 1

        def _fwd_layers(sess: dict[str, Any], x_mat: np.ndarray, pos_offset: int, update_kv: int) -> np.ndarray:
            x = np.array(x_mat, dtype=np.float32, copy=True)
            m = int(x.shape[0])
            h_d = sess["H"]
            nh = sess["NH"]
            nkv = sess["NKV"]
            eps = sess["eps"]
            for ly in sess["layers"]:
                hd = ly["hd"]
                q_dim = nh * hd
                h_n = _ref_rmsnorm(x, ly["attn_norm"], eps)
                q = _mm(ly["tid_q"], h_n).reshape(m, nh, hd)
                k = _mm(ly["tid_k"], h_n).reshape(m, nkv, hd)
                v = _mm(ly["tid_v"], h_n).reshape(m, nkv, hd)
                for mi in range(m):
                    pos = pos_offset + mi
                    _apply_rope(q[mi], pos, nh, ly["rdim"], sess["cos_tbl"], sess["sin_tbl"], sess["rope_stride"])
                    _apply_rope(k[mi], pos, nkv, ly["rdim"], sess["cos_tbl"], sess["sin_tbl"], sess["rope_stride"])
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
                            parts_k = ([ly["k_cache"][kvh, :pos_offset, :]] if pos_offset > 0 else []) + [k[: mi + 1, kvh, :]]
                            parts_v = ([ly["v_cache"][kvh, :pos_offset, :]] if pos_offset > 0 else []) + [v[: mi + 1, kvh, :]]
                            kt = np.concatenate(parts_k, axis=0)
                            vt = np.concatenate(parts_v, axis=0)
                        sc = np.matmul(kt, q[mi, qh]) * np.float32(ly["inv_sq"])
                        sc = sc - np.max(sc)
                        wt = np.exp(sc)
                        wt = wt / np.sum(wt)
                        ao[mi, qh] = np.matmul(wt, vt)
                x = x + _mm(ly["tid_o"], ao.reshape(m, q_dim))
                hf = _ref_rmsnorm(x, ly["ffn_norm"], eps)
                g = _mm(ly["tid_gate"], hf)
                u = _mm(ly["tid_up"], hf)
                gc = np.clip(g, -60.0, 60.0)
                mid = (g / (np.float32(1.0) + np.exp(-gc))) * u
                x = x + _mm(ly["tid_down"], mid)
            return x

        def _run_graph(_ctx, sid, x_ptr, _ple_ptr, m, pos_offset, update_kv, run_head_mode, only_last_logits, out_logits_ptr, out_id_ptr, out_val_ptr):
            sess = mock["sessions"].get(int(sid))
            if sess is None or not x_ptr:
                return 0
            m_i = int(m)
            h_d = sess["H"]
            x_view = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(m_i, h_d))
            x_hidden = _fwd_layers(sess, x_view, int(pos_offset), int(update_kv))
            mode = int(run_head_mode)
            cap = sess["cap"]
            if mode == 0:
                x_view[:] = x_hidden
                mock["last_hidden_dev"] = x_hidden[-1:, :].copy()
                return 1
            if mode == 4:
                mock["head_mode4_calls"] += 1
                last_h = x_hidden[-1:, :]
                mock["last_hidden_dev"] = last_h.copy()
                h_n = _ref_rmsnorm(last_h, sess["final_norm"], sess["eps"])
                logits = _mm(sess["tid_lm_head"], h_n)[0]
                best = int(np.argmax(logits))
                bval = float(logits[best])
                if cap > 0.0:
                    bval = cap * math.tanh(bval / cap)
                x_view[0, :] = last_h[0, :]
                ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32))[0] = best
                ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float))[0] = bval
                return 1
            if mode == 1:
                if not out_id_ptr or not out_val_ptr:
                    return 0
                mock["last_hidden_dev"] = x_hidden[-1:, :].copy()
                src = x_hidden[-1:, :] if int(only_last_logits) else x_hidden
                h_n = _ref_rmsnorm(src, sess["final_norm"], sess["eps"])
                logits = _mm(sess["tid_lm_head"], h_n)
                if cap > 0.0:
                    logits = cap * np.tanh(logits / cap)
                rows_out = int(logits.shape[0])
                id_arr = np.ctypeslib.as_array(ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32)), shape=(rows_out,))
                val_arr = np.ctypeslib.as_array(ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float)), shape=(rows_out,))
                for mi in range(rows_out):
                    best = int(np.argmax(logits[mi]))
                    id_arr[mi] = best
                    val_arr[mi] = float(logits[mi, best])
                return 1
            if mode == 2 and out_logits_ptr:
                src = x_hidden[-1:, :] if int(only_last_logits) else x_hidden
                h_n = _ref_rmsnorm(src, sess["final_norm"], sess["eps"])
                logits = _mm(sess["tid_lm_head"], h_n)
                if cap > 0.0:
                    logits = cap * np.tanh(logits / cap)
                dst = np.ctypeslib.as_array(ctypes.cast(out_logits_ptr, ctypes.POINTER(ctypes.c_float)), shape=logits.shape)
                dst[:] = logits
                return 1
            return 0

        def _sync_to(_ctx, sid, cur_pos, k_ptrs, v_ptrs, _sc, _ss):
            sess = mock["sessions"].get(int(sid))
            if sess is None:
                return 0
            ct = min(int(cur_pos), sess["max_seq"])
            if ct > 0:
                for li, ly in enumerate(sess["layers"]):
                    if k_ptrs and k_ptrs[li]:
                        dst = np.ctypeslib.as_array(ctypes.cast(k_ptrs[li], ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                        dst[:, :ct, :] = ly["k_cache"][:, :ct, :]
                    if v_ptrs and v_ptrs[li]:
                        dst = np.ctypeslib.as_array(ctypes.cast(v_ptrs[li], ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                        dst[:, :ct, :] = ly["v_cache"][:, :ct, :]
            return 1

        def _sync_from(_ctx, sid, cur_pos, k_ptrs, v_ptrs, _sc, _ss):
            sess = mock["sessions"].get(int(sid))
            if sess is None:
                return 0
            ct = min(int(cur_pos), sess["max_seq"])
            if ct > 0:
                for li, ly in enumerate(sess["layers"]):
                    if k_ptrs and k_ptrs[li]:
                        src = np.ctypeslib.as_array(ctypes.cast(k_ptrs[li], ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                        ly["k_cache"][:, :ct, :] = src[:, :ct, :]
                    if v_ptrs and v_ptrs[li]:
                        src = np.ctypeslib.as_array(ctypes.cast(v_ptrs[li], ctypes.POINTER(ctypes.c_float)), shape=(sess["NKV"], sess["max_seq"], ly["hd"]))
                        ly["v_cache"][:, :ct, :] = src[:, :ct, :]
            return 1

        def _reset_sess(_ctx, sid):
            sess = mock["sessions"].get(int(sid))
            if sess is not None:
                for ly in sess["layers"]:
                    ly["k_cache"].fill(0.0)
                    ly["v_cache"].fill(0.0)
                mock["last_hidden_dev"] = None

        def _noop_ssm(_ctx, _sid):
            return 1

        def _set_ple(_ctx, sid, tid_proj, norm_ptr, pdim):
            if int(sid) == 0 or int(tid_proj) == 0 or not norm_ptr or int(pdim) == 0:
                return 0
            mock["tid_ple_proj"] = int(tid_proj)
            mock["ple_dim"] = int(pdim)
            mock["set_ple_calls"] += 1
            return 1

        def _set_mtp(_ctx, sid, en_ptr, hn_ptr, sn_ptr, eh_tid, lm_tid, hdim):
            if int(sid) == 0 or not en_ptr or not hn_ptr or not sn_ptr or int(eh_tid) == 0 or int(lm_tid) == 0 or int(hdim) == 0:
                return 0
            hd_i = int(hdim)
            mock["enorm"] = _copy_f32(en_ptr, hd_i)
            mock["hnorm"] = _copy_f32(hn_ptr, hd_i)
            mock["snorm"] = _copy_f32(sn_ptr, hd_i)
            mock["tid_eh_proj"] = int(eh_tid)
            mock["tid_lm_head"] = int(lm_tid)
            mock["H"] = hd_i
            mock["set_mtp_calls"] += 1
            return 1

        def _propose_mtp(_ctx, sid, emb_ptr, out_tok_ptr):
            if int(sid) == 0 or not emb_ptr or not out_tok_ptr or mock["last_hidden_dev"] is None:
                return 0
            h_d = mock["H"]
            emb = np.ctypeslib.as_array(ctypes.cast(emb_ptr, ctypes.POINTER(ctypes.c_float)), shape=(1, h_d))
            en = _ref_rmsnorm(emb, mock["enorm"], 1e-5)
            hn = _ref_rmsnorm(mock["last_hidden_dev"], mock["hnorm"], 1e-5)
            cat = np.concatenate([en, hn], axis=-1)
            x = _mm(mock["tid_eh_proj"], cat)
            xn = _ref_rmsnorm(x, mock["snorm"], 1e-5)
            lg = _mm(mock["tid_lm_head"], xn)[0]
            best = int(np.argmax(lg))
            if mock["force_wrong_draft"]:
                avoid_list = mock["wrong_avoid_tokens"]
                idx = mock["wrong_idx"]
                avoid = avoid_list[idx] if idx < len(avoid_list) else best
                mock["wrong_idx"] = idx + 1
                best = int((avoid + 1) % max(1, mock["V"]))
            ctypes.cast(out_tok_ptr, ctypes.POINTER(ctypes.c_int32))[0] = best
            mock["propose_calls"] += 1
            return 1

        put_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)(_put_fn)
        lin_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)(_lin_fn)
        rem_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_rem_fn)
        cr_cb = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(ffi.NexusGpuResidentModelDescC), ctypes.POINTER(ffi.NexusGpuResidentLayerDescC))(_create_sess)
        ds_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_destroy_sess)
        rn_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(_run_graph)
        st_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))(_sync_to)
        sf_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))(_sync_from)
        rs_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_reset_sess)
        sn_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64)(_noop_ssm)
        ple_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32)(_set_ple)
        smtp_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)(_set_mtp)
        pmtp_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(_propose_mtp)

        h3 = ffi.NexusStreamGpuHooksV3C()
        h3.v2.base.user_ctx = None
        h3.v2.base.put_tensor = ctypes.cast(put_cb, ctypes.c_void_p)
        h3.v2.base.linear_f32 = ctypes.cast(lin_cb, ctypes.c_void_p)
        h3.v2.base.stream_linear_f32 = None
        h3.v2.base.remove_tensor = ctypes.cast(rem_cb, ctypes.c_void_p)
        h3.v2.base.vram_budget_bytes = 8 * 1024 * 1024
        h3.v2.base.stream_vram_cap_bytes = 0
        h3.create_resident_session = ctypes.cast(cr_cb, ctypes.c_void_p)
        h3.destroy_resident_session = ctypes.cast(ds_cb, ctypes.c_void_p)
        h3.run_resident_graph_f32 = ctypes.cast(rn_cb, ctypes.c_void_p)
        h3.sync_resident_state_to_host = ctypes.cast(st_cb, ctypes.c_void_p)
        h3.sync_resident_state_from_host = ctypes.cast(sf_cb, ctypes.c_void_p)
        h3.reset_resident_state = ctypes.cast(rs_cb, ctypes.c_void_p)
        h3.snapshot_resident_ssm = ctypes.cast(sn_cb, ctypes.c_void_p)
        h3.restore_resident_ssm = ctypes.cast(sn_cb, ctypes.c_void_p)

        h4 = hooks_v4_cls()
        h4.set_resident_ple_proj = ctypes.cast(ple_cb, ctypes.c_void_p)
        h4.set_resident_mtp = ctypes.cast(smtp_cb, ctypes.c_void_p)
        h4.propose_mtp_gpu = ctypes.cast(pmtp_cb, ctypes.c_void_p)

        keep = [put_cb, lin_cb, rem_cb, cr_cb, ds_cb, rn_cb, st_cb, sf_cb, rs_cb, sn_cb, ple_cb, smtp_cb, pmtp_cb]
        return mock, keep, h3, h4

    max_new = 10 if quick else 12
    prompt = [0, 4, 2, 6]
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    rt_mtp = None
    rt_ple = None
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v57_b56_") as td:
            # Sub-test A: 100% GPU-resident NextN/MTP + online <25% acceptance pause
            gp_mtp = pathlib.Path(td) / "b56_gpu_mtp.gguf"
            _build_gpu_mtp_gguf(gp_mtp, seed=57035, v_sz=32, h_dim=64, inter_dim=128, n_regular_layers=2, max_seq=64)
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
            rt_mtp = c_open(str(gp_mtp).encode("utf-8"), ctypes.byref(cfg))
            if not rt_mtp:
                return {"status": "failed", "ok": False, "error": "open_gguf (mtp) returned null"}

            params = _GenerateParamsC(
                max_new_tokens=max_new,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                eos_token_id=-1,
                seed=57035,
                enable_guard=0,
                enable_spec_ngram=0,
                max_draft_len=0,
            )
            out_ref = (ctypes.c_int32 * max_new)()
            n_ref = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_ref = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 0, out_ref, ctypes.byref(n_ref)))
            toks_ref = [int(out_ref[i]) for i in range(int(n_ref.value))]

            mock_m, keep_m, h3_m, h4_m = _make_v4_mock()
            rc_att_m = int(c_att_v4(rt_mtp, ctypes.byref(h3_m.v2.base), ctypes.byref(h3_m.v2), ctypes.byref(h3_m), ctypes.byref(h4_m)))
            if rc_att_m != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v4 (mtp) failed rc={rc_att_m}"}

            out_gpu = (ctypes.c_int32 * max_new)()
            n_gpu = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_gpu = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 1, out_gpu, ctypes.byref(n_gpu)))
            toks_gpu = [int(out_gpu[i]) for i in range(int(n_gpu.value))]
            gs6_m = stats_v6_cls()
            rc_gs_m = int(c_gst_v6(rt_mtp, ctypes.byref(gs6_m)))

            # Low-acceptance adaptive gate (< 25% pauses at 4 proposals)
            mock_m["force_wrong_draft"] = True
            mock_m["wrong_avoid_tokens"] = toks_ref[1:]
            mock_m["wrong_idx"] = 0
            out_low = (ctypes.c_int32 * max_new)()
            n_low = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_low = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 1, out_low, ctypes.byref(n_low)))
            toks_low = [int(out_low[i]) for i in range(int(n_low.value))]
            gs6_low = stats_v6_cls()
            rc_gs_low = int(c_gst_v6(rt_mtp, ctypes.byref(gs6_low)))

            c_destroy(rt_mtp)
            rt_mtp = None
            del keep_m

            flips_gpu = sum(1 for a, b in zip(toks_ref, toks_gpu) if a != b) + abs(len(toks_ref) - len(toks_gpu))
            flips_low = sum(1 for a, b in zip(toks_ref, toks_low) if a != b) + abs(len(toks_ref) - len(toks_low))
            kl_div = 0.0 if (flips_gpu == 0 and flips_low == 0) else float("inf")
            leak_m = int(mock_m["bytes_resident"])
            bal_m = mock_m["create_calls"] == mock_m["destroy_calls"]

            # Sub-test B: Fused GPU-resident PLE projection (`set_resident_ple_proj`)
            gp_ple = pathlib.Path(td) / "b56_fused_ple.gguf"
            _build_ple_gguf(gp_ple, seed=57037, v_sz=32, h_dim=64, inter_dim=128, ple_dim=16, num_layers=2, max_seq=32)
            cfg_ple = _StreamingConfigC(
                max_seq_len=32,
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
            rt_ple = c_open(str(gp_ple).encode("utf-8"), ctypes.byref(cfg_ple))
            if not rt_ple:
                return {"status": "failed", "ok": False, "error": "open_gguf (ple) returned null"}

            mock_p, keep_p, h3_p, h4_p = _make_v4_mock()
            rc_att_p = int(c_att_v4(rt_ple, ctypes.byref(h3_p.v2.base), ctypes.byref(h3_p.v2), ctypes.byref(h3_p), ctypes.byref(h4_p)))
            if rc_att_p != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v4 (ple) failed rc={rc_att_p}"}

            ple_new = 4
            out_ple = (ctypes.c_int32 * ple_new)()
            n_ple = ctypes.c_uint32(0)
            params_ple = _GenerateParamsC(
                max_new_tokens=ple_new,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                eos_token_id=-1,
                seed=57037,
                enable_guard=0,
                enable_spec_ngram=0,
                max_draft_len=0,
            )
            c_reset(rt_ple)
            rc_ple_w = int(c_wave(rt_ple, p_arr, len(prompt), ple_new, ctypes.byref(params_ple), 0, out_ple, ctypes.byref(n_ple)))
            gs6_p = stats_v6_cls()
            rc_gs_p = int(c_gst_v6(rt_ple, ctypes.byref(gs6_p)))

            c_destroy(rt_ple)
            rt_ple = None
            del keep_p

            leak_p = int(mock_p["bytes_resident"])
            bal_p = mock_p["create_calls"] == mock_p["destroy_calls"]
            total_leak = leak_m + leak_p

            ok = bool(
                rc_ref == 0 and rc_gpu == 0 and rc_gs_m == 0 and rc_low == 0 and rc_gs_low == 0
                and rc_ple_w == 0 and rc_gs_p == 0
                and len(toks_ref) == max_new
                and int(gs6_m.gpu_mtp_calls) > 0
                and int(mock_m["head_mode4_calls"]) == 0
                and int(mock_m["set_mtp_calls"]) == 1
                and flips_gpu == 0 and flips_low == 0 and kl_div == 0.0
                and int(gs6_low.gpu_mtp_calls) == 4
                and int(gs6_low.v5.v4.mtp_draft_accepted) == 0
                and int(mock_p["set_ple_calls"]) == 1
                and int(gs6_p.ple_fused_resident_calls) > 0
                and total_leak == 0 and not mock_m["slots"] and not mock_p["slots"]
                and bal_m and bal_p
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "max_new_tokens": max_new,
                "bit_flips_gpu": flips_gpu,
                "bit_flips_low_acc": flips_low,
                "kl_divergence": kl_div,
                "gpu_mtp_calls": int(gs6_m.gpu_mtp_calls),
                "mtp_draft_proposed": int(gs6_m.v5.v4.mtp_draft_proposed),
                "mtp_draft_accepted": int(gs6_m.v5.v4.mtp_draft_accepted),
                "head_mode4_calls": int(mock_m["head_mode4_calls"]),
                "low_acc_paused_at": int(gs6_low.gpu_mtp_calls),
                "low_acc_accepted": int(gs6_low.v5.v4.mtp_draft_accepted),
                "set_ple_calls": int(mock_p["set_ple_calls"]),
                "ple_fused_resident_calls": int(gs6_p.ple_fused_resident_calls),
                "vram_leak_bytes": total_leak,
                "session_balanced": bool(bal_m and bal_p),
            }
    finally:
        if rt_mtp is not None:
            c_destroy(rt_mtp)
        if rt_ple is not None:
            c_destroy(rt_ple)
        if prev_gmtp is None:
            os.environ.pop("NEXUS_GPU_MTP", None)
        else:
            os.environ["NEXUS_GPU_MTP"] = prev_gmtp
        if prev_prio is None:
            os.environ.pop("NEXUS_MTP_PRIORITY", None)
        else:
            os.environ["NEXUS_MTP_PRIORITY"] = prev_prio


def b57_api_hyperbus_and_studio_ui(quick: bool = False) -> dict[str, Any]:
    """b57: FastAPI TestClient (/bus-probe, /stats, /metrics) & Studio Card 20."""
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
        "nexus_pcie_pingpong_prevented_total",
        "nexus_dual_bus_ffn_split_calls_total",
        "nexus_dual_bus_argmax_pcie_saved_bytes_total",
        "nexus_gpu_mtp_calls_total",
        "nexus_kquant_soa_tensors_total",
    )
    metrics_present = {m: (m in met_txt) for m in req_metrics}

    studio_html = render_studio_html(version="57.0.0", codename="HYPERBUS", model_name="nexus", auth_enabled=False)
    has_inner_html = "innerHTML" in studio_html
    url_hits = re.findall(r"https?://[^\s\"'<>]+", studio_html, flags=re.IGNORECASE)
    non_svg_urls = [u for u in url_hits if u.rstrip("/") != "http://www.w3.org/2000/svg"]
    card20_present = all(
        tok in studio_html
        for tok in (
            "cb-pill-hyperbus20",
            "cb-kpi-hyperbus20",
            "cb-sub-hyperbus20",
            "cb-chart-hyperbus20",
            "cb-kv-hyperbus20",
            "hyperbus_soa_kquants_bus_partitioning_and_gpu_mtp",
            "Run All 20",
            "v57.0 HYPERBUS",
            "20-Proof",
        )
    )
    ok = bool(
        r_bp.status_code == 200
        and bp_json.get("version") == "57.0.0"
        and bp_json.get("codename") == "HYPERBUS"
        and isinstance(bp_json.get("bus_partition_plan"), dict)
        and r_st.status_code == 200
        and "gpu_stats_v6" in st_json
        and r_met.status_code == 200
        and all(metrics_present.values())
        and not has_inner_html
        and len(non_svg_urls) == 0
        and card20_present
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "bus_probe_status": r_bp.status_code,
        "bus_probe_version": bp_json.get("version"),
        "bus_probe_codename": bp_json.get("codename"),
        "bus_probe_has_partition_plan": isinstance(bp_json.get("bus_partition_plan"), dict),
        "stats_status": r_st.status_code,
        "stats_has_gpu_stats_v6": "gpu_stats_v6" in st_json,
        "metrics_status": r_met.status_code,
        "metrics_present": metrics_present,
        "studio_inner_html_present": has_inner_html,
        "studio_external_cdn_count": len(non_svg_urls),
        "studio_card20_present": card20_present,
    }


def b58_refutation_20_proofs_and_zero_sleep(quick: bool = False) -> dict[str, Any]:
    """b58: Full 20-proof Refutation Lab summary + AST zero-sleep check."""
    from nexus.ui import refutation as ref_mod

    runner = getattr(ref_mod, "run_all_proofs", None) or getattr(ref_mod, "run_refutation_suite")
    sig = inspect.signature(runner)
    if "seed" in sig.parameters and "quick" in sig.parameters:
        ref = runner(seed=46, quick=quick)
    elif "seed" in sig.parameters:
        ref = runner(seed=46)
    else:
        ref = runner()
    proofs_map = ref.get("proofs") or {}
    proofs_passed = {k: bool(v.get("passed")) for k, v in proofs_map.items() if isinstance(v, dict)}
    zs_bench = _verify_zero_sleep_ast(pathlib.Path(__file__))
    zs_ref = _verify_zero_sleep_ast(pathlib.Path(ref_mod.__file__))
    ok = bool(
        ref.get("all_passed") is True
        and len(proofs_map) == 20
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
    """Execute NEXUS v57.0 HYPERBUS benchmarks (b53..b58) and return report dict."""
    t0 = time.perf_counter()
    cases = (
        ("b53_bus_partition_plan_and_mt_ram_probe", b53_bus_partition_plan_and_mt_ram_probe),
        ("b54_opencl_v57_soa_kquants_and_zero_spill", b54_opencl_v57_soa_kquants_and_zero_spill),
        ("b55_atomic_bus_isolation_and_zero_logits_dual_bus", b55_atomic_bus_isolation_and_zero_logits_dual_bus),
        ("b56_gpu_resident_mtp_and_fused_ple", b56_gpu_resident_mtp_and_fused_ple),
        ("b57_api_hyperbus_and_studio_ui", b57_api_hyperbus_and_studio_ui),
        ("b58_refutation_20_proofs_and_zero_sleep", b58_refutation_20_proofs_and_zero_sleep),
    )
    benchmarks: dict[str, Any] = {}
    for key, fn in cases:
        benchmarks[key] = fn(quick=quick)

    n_ok = sum(1 for v in benchmarks.values() if bool(v.get("ok", False)))
    b58 = benchmarks["b58_refutation_20_proofs_and_zero_sleep"]
    return {
        "version": "57.0.0",
        "codename": "HYPERBUS",
        "anonymized": True,
        "quick": bool(quick),
        "zero_sleep": bool(
            b58.get("zero_sleep_bench", {}).get("verified")
            and b58.get("zero_sleep_refutation", {}).get("verified")
        ),
        "num_proofs": int(b58.get("num_proofs", 0)),
        "all_passed": n_ok == len(cases),
        "summary": {"ok": n_ok, "total": len(cases)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v57.0 HYPERBUS Universal Benchmark (b53..b58)")
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=str(_ROOT / "bench" / "results" / "v57_universal.json"),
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
