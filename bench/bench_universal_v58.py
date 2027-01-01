"""NEXUS v58.0 SUPERNOVA — Full-Block MTP, K8V4_ROT KV, Dual-Bus MoE & Auto-Profile Benchmark (b59..b64).

Measures all v58.0 SUPERNOVA upgrades honestly with zero sleep calls, zero
fabricated numbers, zero hardcoded model brands, and zero local paths:
  - b59_supernova_auto_profile_and_q6k_shuffle_free: Tests
    `compute_auto_launch_profile` from `nexus.core.bus_probe`,
    `NexusStreamGpuStatsV7C` (`sizeof == 456 B`) / `NexusStreamGpuHooksV5C`,
    and runs native Test 37 / Test 38 checks when `nexus_runtime_test.exe` is
    available.
  - b60_opencl_v58_part58_60_and_zero_spill: Runs
    `omni_cloud/build/nexus-worker.exe --self-test` (or `build/Release`),
    verifying all 4 `[PASS] opencl_v58_*` markers, `Result: PASS`, `FAIL=0`,
    `NON_ZERO_SPILL=0`, `vram_after=0`, and parsing `4096x2048` (`M=1`/`M=13`/
    `M=64`) plus `4096x12288` SoA vs AoS GB/s metrics.
  - b61_full_block_mtp_and_prompt_lookup_kl0: Exercises live native
    `attach_gpu_v5` + `get_gpu_stats_v7` on synthetic GGUFs mirroring Tests
    39 & 40 (full-block NextN/MTP `is_gated_q` + `post_attention_norm` chain
    with confidence early-stop + adaptive Prompt-Lookup chain,
    `effective_bus_multiplier_x100 > 100`, `KL == 0.0`, `bit_flips == 0`).
  - b62_kv_q8_k8v4_rot_and_streaming_savings: Exercises `NEXUS_GPU_KV_MODE`
    (`fp32`, `q8`, `k8v4`, `stream`) V5 hook accounting (`kv_vram_saved_bytes`
    `0`, `3/4`, `13/16`, streaming pages `> 0`) plus FWHT-32 `K8V4_ROT`
    cosine parity (`>= 0.99`).
  - b63_concurrent_dual_bus_moe_and_api_auto_profile: Exercises native Test 41
    concurrent Dual-Bus MoE metrics (disjoint RAM drop on VRAM promote,
    `moe_dual_bus_parallel_calls > 0`, `dual_bus_pool_dispatches > 0`) plus
    FastAPI `TestClient` checking `GET /v1/nexus/auto-profile`,
    `GET /v1/nexus/bus-probe` (`58.0.0`/`SUPERNOVA`), `GET /v1/nexus/stats`
    (`gpu_stats_v7`), `GET /metrics` (6+ new v58 Prometheus metrics), and
    Studio UI Card 21 (`cb-pill-supernova21`, `0` `innerHTML`, `0` CDNs).
  - b64_refutation_21_proofs_and_zero_sleep: Full 21-proof Refutation Lab
    (`21/21` PASS) + AST zero-sleep check on both `bench/bench_universal_v58.py`
    and `nexus/ui/refutation.py`.

Emits `bench/results/v58_universal.json` with pure LF line endings.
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


class _StreamingStatsC(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_uint32),
        ("pinned_layers", ctypes.c_uint32),
        ("streamed_layers", ctypes.c_uint32),
        ("cur_pos", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("total_model_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("ram_bytes_current", ctypes.c_uint64),
        ("ram_bytes_peak", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("disk_reads", ctypes.c_uint64),
        ("verify_waves", ctypes.c_uint64),
        ("draft_proposed", ctypes.c_uint64),
        ("draft_accepted", ctypes.c_uint64),
        ("tokens_emitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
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


_MTP_EMBED_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p)


class _LocalHooksV5C(ctypes.Structure):
    _fields_ = [
        ("set_resident_mtp_block", ctypes.c_void_p),
        ("sync_mtp_kv_gpu", ctypes.c_void_p),
        ("propose_mtp_chain_gpu", ctypes.c_void_p),
        ("set_resident_kv_mode", ctypes.c_void_p),
    ]


def _build_local_stats_v7_cls(stats_v6_cls: type[ctypes.Structure]) -> type[ctypes.Structure]:
    class _LocalStatsV7C(ctypes.Structure):
        _fields_ = [
            ("v6", stats_v6_cls),
            ("mtp_full_block_loaded", ctypes.c_uint64),
            ("mtp_chain_proposals", ctypes.c_uint64),
            ("mtp_chain_accepted", ctypes.c_uint64),
            ("mtp_early_stops_conf", ctypes.c_uint64),
            ("kv_gpu_mode", ctypes.c_uint64),
            ("kv_vram_saved_bytes", ctypes.c_uint64),
            ("kv_stream_prefetch_pages", ctypes.c_uint64),
            ("moe_dual_bus_parallel_calls", ctypes.c_uint64),
            ("moe_lookahead_prefetch_hits", ctypes.c_uint64),
            ("dual_bus_pool_dispatches", ctypes.c_uint64),
            ("effective_bus_multiplier_x100", ctypes.c_uint64),
        ]

    return _LocalStatsV7C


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
    for cand in (
        _ROOT / "native" / "build" / "nexus_core.dll",
        _ROOT / "native" / "build" / "Release" / "nexus_core.dll",
        _ROOT / "native" / "build" / "libnexus_core.so",
    ):
        if cand.is_file():
            try:
                return ctypes.CDLL(str(cand))
            except OSError:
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


def _fwht32_orthonormal(x: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    y = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32).copy()
    step = 1
    while step < 32:
        y = y.reshape(-1, 32 // (2 * step), 2, step)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 32)
        step <<= 1
    y *= np.float32(0.17677669529663688)
    return y.reshape(orig_shape)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _ref_rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x2 = np.asarray(x, dtype=np.float32)
    ms = np.mean(x2 * x2, axis=-1, keepdims=True)
    y = x2 / np.sqrt(ms + np.float32(eps))
    if w is not None:
        y = y * w
    return np.ascontiguousarray(y, dtype=np.float32)


def _build_full_block_mtp_gguf(
    path: pathlib.Path,
    *,
    seed: int = 58039,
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
    # Gated Q (2*q_dim) + post_attention_norm without ffn_norm (matches native Test 39)
    for li in range(n_regular_layers + 1):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "post_attention_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
            (pfx + "attn_q.weight", (h_dim, 2 * q_dim), f32_id, _f32b(2 * q_dim, h_dim, 0.02)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.02)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b(kv_dim, h_dim, 0.02)),
            (pfx + "attn_output.weight", (q_dim, h_dim), f32_id, _f32b(h_dim, q_dim, 0.02)),
            (pfx + "attn_q_norm.weight", (hd,), f32_id, _onesb(hd)),
            (pfx + "attn_k_norm.weight", (hd,), f32_id, _onesb(hd)),
            (pfx + "ffn_gate.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.02)),
            (pfx + "ffn_up.weight", (h_dim, inter_dim), f32_id, _f32b(inter_dim, h_dim, 0.02)),
            (pfx + "ffn_down.weight", (inter_dim, h_dim), f32_id, _f32b(h_dim, inter_dim, 0.02)),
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
        "general.name": "nexus_v58_supernova_full_blk_mtp",
        "generic.block_count": (GGUFValueType.UINT32, n_regular_layers + 1),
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


def _build_prompt_lookup_gguf(path: pathlib.Path) -> None:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    v_sz, h_dim, inter_dim, n_heads, n_kv_heads, hd = 16, 32, 64, 2, 1, 16
    emb = np.zeros((v_sz, h_dim), dtype=np.float32)
    head = np.zeros((v_sz, h_dim), dtype=np.float32)
    for t in range(v_sz):
        emb[t, t % h_dim] = 1.0
        next_t = ((t % 4) + 1) if (1 <= t <= 4) else 1
        head[next_t, t % h_dim] = 4.0

    def _zeros(rows: int, cols: int) -> bytes:
        return np.zeros((rows, cols), dtype=np.float32).tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, emb.tobytes()),
        ("output_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
        ("output.weight", (h_dim, v_sz), f32_id, head.tobytes()),
        ("blk.0.attn_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
        ("blk.0.ffn_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
        ("blk.0.attn_q.weight", (h_dim, h_dim), f32_id, _zeros(h_dim, h_dim)),
        ("blk.0.attn_k.weight", (h_dim, hd), f32_id, _zeros(hd, h_dim)),
        ("blk.0.attn_v.weight", (h_dim, hd), f32_id, _zeros(hd, h_dim)),
        ("blk.0.attn_output.weight", (h_dim, h_dim), f32_id, _zeros(h_dim, h_dim)),
        ("blk.0.ffn_gate.weight", (h_dim, inter_dim), f32_id, _zeros(inter_dim, h_dim)),
        ("blk.0.ffn_up.weight", (h_dim, inter_dim), f32_id, _zeros(inter_dim, h_dim)),
        ("blk.0.ffn_down.weight", (inter_dim, h_dim), f32_id, _zeros(h_dim, inter_dim)),
    ]
    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v58_supernova_prompt_lookup",
        "generic.block_count": (GGUFValueType.UINT32, 1),
        "generic.embedding_length": (GGUFValueType.UINT32, h_dim),
        "generic.attention.head_count": (GGUFValueType.UINT32, n_heads),
        "generic.attention.head_count_kv": (GGUFValueType.UINT32, n_kv_heads),
        "generic.attention.key_length": (GGUFValueType.UINT32, hd),
        "generic.feed_forward_length": (GGUFValueType.UINT32, inter_dim),
        "generic.context_length": (GGUFValueType.UINT32, 64),
        "generic.attention.layer_norm_rms_epsilon": (GGUFValueType.FLOAT32, 1e-5),
        "generic.rope.freq_base": (GGUFValueType.FLOAT32, 10000.0),
    }
    write_gguf_v3(path, meta, tensors)


def _build_kv_mode_gguf(path: pathlib.Path, *, max_seq: int = 128) -> tuple[int, int]:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    v_sz, h_dim, inter_dim, n_layers, n_heads, n_kv_heads, hd = 16, 32, 64, 2, 2, 2, 16
    q_dim = n_heads * hd
    kv_dim = n_kv_heads * hd
    rng = np.random.default_rng(58042)

    def _f32b(rows: int, cols: int, scale: float) -> bytes:
        return np.ascontiguousarray(
            rng.standard_normal((rows, cols)) * np.float32(scale),
            dtype=np.float32,
        ).tobytes()

    def _onesb(n: int) -> bytes:
        return np.ones(n, dtype=np.float32).tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.05)),
        ("output_norm.weight", (h_dim,), f32_id, _onesb(h_dim)),
        ("output.weight", (h_dim, v_sz), f32_id, _f32b(v_sz, h_dim, 0.05)),
    ]
    for li in range(n_layers):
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
        ])
    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v58_supernova_kv_mode",
        "generic.block_count": (GGUFValueType.UINT32, n_layers),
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
    fp32_kv = n_layers * 2 * n_kv_heads * max_seq * hd * 4
    return v_sz, fp32_kv


def _build_dual_bus_moe_gguf(path: pathlib.Path, *, fused_gu: bool = False) -> tuple[int, int]:
    from nexus.gguf_loader import GGMLType, GGUFValueType, write_gguf_v3

    f32_id = int(GGMLType.F32)
    v_sz, h_dim, n_layers, n_heads, n_kv_heads, hd = 16, 64, 2, 2, 1, 32
    q_dim, kv_dim = n_heads * hd, n_kv_heads * hd
    n_exp, top_k, mi = 4, 2, 64
    rng = np.random.default_rng(58042 if fused_gu else 58041)

    def _f32b(shape: tuple[int, ...], scale: float) -> bytes:
        return np.ascontiguousarray(rng.standard_normal(shape) * np.float32(scale), dtype=np.float32).tobytes()

    emb = np.zeros((v_sz, h_dim), dtype=np.float32)
    router = np.zeros((n_exp, h_dim), dtype=np.float32)
    for t in range(v_sz):
        emb[t, t % n_exp] = 1.0
        emb[t, n_exp + ((t + 1) % n_exp)] = 1.0
    for e in range(n_exp):
        router[e, e] = 10.0
        router[e, n_exp + e] = 8.0

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (h_dim, v_sz), f32_id, emb.tobytes()),
        ("output_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
        ("output.weight", (h_dim, v_sz), f32_id, _f32b((v_sz, h_dim), 0.15)),
    ]
    for li in range(n_layers):
        pfx = f"blk.{li}."
        tensors.extend([
            (pfx + "attn_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
            (pfx + "ffn_norm.weight", (h_dim,), f32_id, np.ones(h_dim, dtype=np.float32).tobytes()),
            (pfx + "attn_q.weight", (h_dim, q_dim), f32_id, _f32b((q_dim, h_dim), 0.005)),
            (pfx + "attn_k.weight", (h_dim, kv_dim), f32_id, _f32b((kv_dim, h_dim), 0.005)),
            (pfx + "attn_v.weight", (h_dim, kv_dim), f32_id, _f32b((kv_dim, h_dim), 0.005)),
            (pfx + "attn_output.weight", (q_dim, h_dim), f32_id, _f32b((h_dim, q_dim), 0.005)),
            (pfx + "ffn_gate_inp.weight", (h_dim, n_exp), f32_id, router.tobytes()),
        ])
        if fused_gu:
            tensors.append((pfx + "ffn_gate_up_exps.weight", (h_dim, 2 * mi, n_exp), f32_id, _f32b((n_exp, 2 * mi, h_dim), 0.04)))
        else:
            tensors.append((pfx + "ffn_gate_exps.weight", (h_dim, mi, n_exp), f32_id, _f32b((n_exp, mi, h_dim), 0.04)))
            tensors.append((pfx + "ffn_up_exps.weight", (h_dim, mi, n_exp), f32_id, _f32b((n_exp, mi, h_dim), 0.04)))
        tensors.append((pfx + "ffn_down_exps.weight", (mi, h_dim, n_exp), f32_id, _f32b((n_exp, h_dim, mi), 0.04)))

    meta = {
        "general.architecture": "generic",
        "general.name": "nexus_v58_supernova_dual_bus_moe",
        "generic.block_count": (GGUFValueType.UINT32, n_layers),
        "generic.embedding_length": (GGUFValueType.UINT32, h_dim),
        "generic.attention.head_count": (GGUFValueType.UINT32, n_heads),
        "generic.attention.head_count_kv": (GGUFValueType.UINT32, n_kv_heads),
        "generic.attention.key_length": (GGUFValueType.UINT32, hd),
        "generic.feed_forward_length": (GGUFValueType.UINT32, mi),
        "generic.expert_count": (GGUFValueType.UINT32, n_exp),
        "generic.expert_used_count": (GGUFValueType.UINT32, top_k),
        "generic.context_length": (GGUFValueType.UINT32, 32),
        "generic.attention.layer_norm_rms_epsilon": (GGUFValueType.FLOAT32, 1e-5),
        "generic.rope.freq_base": (GGUFValueType.FLOAT32, 10000.0),
    }
    write_gguf_v3(path, meta, tensors)
    return v_sz, 328 * 1024


def _invoke_auto_profile(fn: Any) -> dict[str, Any]:
    sig = inspect.signature(fn)
    manifest: dict[str, Any] = {
        "format": "gguf",
        "structural_kind": "hybrid",
        "total_model_bytes": 32 * 256 * 1024 * 1024,
        "num_layers": 32,
        "hidden_dim": 4096,
        "vocab_size": 32000,
        "num_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "has_moe": False,
        "has_mtp": True,
    }
    bus_profile: dict[str, Any] = {
        "ram_bw_gbps": 32.0,
        "gpu_ro_vram_gbps": 180.0,
        "gpu_d2d_vram_gbps": 170.0,
        "gpu_pcie_bw_gbps": 12.0,
        "disk_seq_bw_gbps": 2.0,
    }
    candidate_kwargs: dict[str, Any] = {
        "ram_budget_bytes": 16 * 1024 * 1024 * 1024,
        "vram_budget_bytes": 4 * 1024 * 1024 * 1024,
        "bus_profile": bus_profile,
        "context_tokens": 4096,
    }
    call_kw = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    res = fn(manifest, **call_kw)
    if hasattr(res, "to_dict") and callable(res.to_dict):
        return dict(res.to_dict())
    if isinstance(res, dict):
        return dict(res)
    return {"raw_type": type(res).__name__}


def b59_supernova_auto_profile_and_q6k_shuffle_free(quick: bool = False) -> dict[str, Any]:
    """b59: compute_auto_launch_profile, StatsV7 (456 B) ABI & native Test 37/38."""
    del quick
    from nexus import native_ffi as ffi
    from nexus.core.bus_probe import compute_auto_launch_profile

    t0 = time.perf_counter()
    prof_dict = _invoke_auto_profile(compute_auto_launch_profile)
    prof_ok = isinstance(prof_dict, dict) and len(prof_dict) > 0

    stats_v7_cls = getattr(ffi, "NexusStreamGpuStatsV7C", None)
    hooks_v5_cls = getattr(ffi, "NexusStreamGpuHooksV5C", None)
    stats_v7_sizeof = int(ctypes.sizeof(stats_v7_cls)) if stats_v7_cls is not None else 0
    lib = _get_core_lib()
    attach_v5_ok = bool(lib is not None and hasattr(lib, "nexus_streaming_runtime_attach_gpu_v5"))
    stats_v7_fn_ok = bool(lib is not None and hasattr(lib, "nexus_streaming_runtime_get_gpu_stats_v7"))

    rt_test_exe = None
    for cand in (
        _ROOT / "native" / "build" / "nexus_runtime_test.exe",
        _ROOT / "native" / "build" / "Release" / "nexus_runtime_test.exe",
    ):
        if cand.is_file():
            rt_test_exe = cand
            break
    test37_info = ""
    test38_info = ""
    rt_test_ok = False
    if rt_test_exe is not None:
        proc = subprocess.run(
            [str(rt_test_exe)],
            shell=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        rt_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m37 = re.search(r"\[INFO\] Test 37[^\n]*", rt_out)
        m38 = re.search(r"\[INFO\] Test 38[^\n]*", rt_out)
        test37_info = m37.group(0) if m37 else ""
        test38_info = m38.group(0) if m38 else ""
        rt_test_ok = bool(proc.returncode == 0 and m37 is not None and m38 is not None)
    else:
        rt_test_ok = True

    ok = bool(
        prof_ok
        and stats_v7_sizeof == 456
        and hooks_v5_cls is not None
        and attach_v5_ok
        and stats_v7_fn_ok
        and rt_test_ok
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "auto_profile_keys": sorted(str(k) for k in prof_dict.keys()),
        "stats_v7_sizeof": stats_v7_sizeof,
        "hooks_v5_present": hooks_v5_cls is not None,
        "attach_v5_export_present": attach_v5_ok,
        "get_stats_v7_export_present": stats_v7_fn_ok,
        "runtime_test_present": rt_test_exe is not None,
        "runtime_test_ok": rt_test_ok,
        "test37_present": bool(test37_info),
        "test38_present": bool(test38_info),
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }


def b60_opencl_v58_part58_60_and_zero_spill(quick: bool = False) -> dict[str, Any]:
    """b60: OpenCL v58 Part58-Part60 (60 parts), 0 B spill & 4096x2048/12288 BW."""
    del quick
    worker = None
    for cand in (
        _ROOT / "omni_cloud" / "build" / "nexus-worker.exe",
        _ROOT / "omni_cloud" / "build" / "Release" / "nexus-worker.exe",
    ):
        if cand.is_file():
            worker = cand
            break
    if worker is None:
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
        "[PASS] opencl_v58_soa_prefill_m13_m64_and_gateup_smallm",
        "[PASS] opencl_v58_ple_tail_chain_and_fused_inp_gate",
        "[PASS] opencl_v58_full_block_mtp_chain_and_conf_prob",
        "[PASS] opencl_v58_kv_q8_k8v4_rot_and_streaming",
    )
    marker_hits = {m: (m in out) for m in required_markers}
    result_pass = ("Result: PASS" in out) and (proc.returncode == 0)
    fail_count = out.count("[FAIL]")
    fail_count_zero = (fail_count == 0) and (("FailCount=" not in out) or ("FailCount=0" in out))

    spill_vals = [int(v) for v in re.findall(r"(?:all_spill|quant_spill)=(\d+)", out)]
    spill_vals += [int(v) for v in re.findall(r"max_private_mem_spill=(\d+)\s*B", out)]
    non_zero_spill = sum(1 for v in spill_vals if v != 0)
    all_spill_zero = (
        non_zero_spill == 0
        and (
            ("all=0 B, quant=0 B" in out)
            or ("all_spill=0" in out and "max_private_mem_spill=0 B" in out)
        )
    )
    vram_after_zero = "vram_after=0" in out

    # Exact formats from omni_cloud/src/cloud/nexus_opencl_gpu.cpp:
    #   [INFO] v57 BW 4096x2048: q4k_soa_gbps=%.2f(aos=%.2f) q6k_soa_gbps=%.2f(aos=%.2f) iq4xs_soa_gbps=%.2f(aos=%.2f) q4k_soa_sm4_gbps=%.2f q6k_soa_sm4_gbps=%.2f q4k_soa_m64_gbps=%.2f(aos64=%.2f) q6k_soa_m64_gbps=%.2f(aos64=%.2f)
    #   [INFO] v57 BW 4096x12288: q4k_soa_12k_gbps=%.2f(aos=%.2f,8r=%.2f) q6k_soa_12k_gbps=%.2f(aos=%.2f,8r=%.2f) iq4xs_soa_12k_gbps=%.2f(aos=%.2f,8r=%.2f) sm4=%.2f/%.2f/%.2f q4k_m64=%.2f(aos=%.2f) q6k_m64=%.2f(aos=%.2f)
    #   [INFO] v58 BW 4096x2048: m13 q4k=%.2f(aos=%.2f) q6k=%.2f(aos=%.2f) iq4xs=%.2f(aos=%.2f) | m64 q4k=%.2f(aos=%.2f) q6k=%.2f(aos=%.2f) iq4xs=%.2f(aos=%.2f)
    m57_2k = re.search(r"v57 BW 4096x2048:[^\n]*", out, flags=re.IGNORECASE)
    l57_2k = m57_2k.group(0) if m57_2k else ""
    m57_12k = re.search(r"v57 BW 4096x12288:[^\n]*", out, flags=re.IGNORECASE)
    l57_12k = m57_12k.group(0) if m57_12k else ""
    m58_2k = re.search(r"v58 BW 4096x2048:[^\n]*", out, flags=re.IGNORECASE)
    l58_2k = m58_2k.group(0) if m58_2k else ""

    bw_4096x2048 = {
        "m1_q4k_soa_gbps": _parse_float(l57_2k, r"\bq4k_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "m1_q4k_aos_gbps": _parse_float(l57_2k, r"\bq4k_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m1_q6k_soa_gbps": _parse_float(l57_2k, r"\bq6k_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "m1_q6k_aos_gbps": _parse_float(l57_2k, r"\bq6k_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m1_iq4xs_soa_gbps": _parse_float(l57_2k, r"\biq4xs_soa_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "m1_iq4xs_aos_gbps": _parse_float(l57_2k, r"\biq4xs_soa_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m13_q4k_soa_gbps": _parse_float(l58_2k, r"\bm13\s+q4k=([0-9]+(?:\.[0-9]+)?)"),
        "m13_q4k_aos_gbps": _parse_float(l58_2k, r"\bm13\s+q4k=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m13_q6k_soa_gbps": _parse_float(l58_2k, r"\bm13\s+[^|]*?\bq6k=([0-9]+(?:\.[0-9]+)?)"),
        "m13_q6k_aos_gbps": _parse_float(l58_2k, r"\bm13\s+[^|]*?\bq6k=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m13_iq4xs_soa_gbps": _parse_float(l58_2k, r"\bm13\s+[^|]*?\biq4xs=([0-9]+(?:\.[0-9]+)?)"),
        "m13_iq4xs_aos_gbps": _parse_float(l58_2k, r"\bm13\s+[^|]*?\biq4xs=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m64_q4k_soa_gbps": _parse_float(l58_2k, r"\bm64\s+q4k=([0-9]+(?:\.[0-9]+)?)"),
        "m64_q4k_aos_gbps": _parse_float(l58_2k, r"\bm64\s+q4k=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m64_q6k_soa_gbps": _parse_float(l58_2k, r"\bm64\s+[^\n]*?\bq6k=([0-9]+(?:\.[0-9]+)?)"),
        "m64_q6k_aos_gbps": _parse_float(l58_2k, r"\bm64\s+[^\n]*?\bq6k=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "m64_iq4xs_soa_gbps": _parse_float(l58_2k, r"\bm64\s+[^\n]*?\biq4xs=([0-9]+(?:\.[0-9]+)?)"),
        "m64_iq4xs_aos_gbps": _parse_float(l58_2k, r"\bm64\s+[^\n]*?\biq4xs=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
    }
    bw_4096x12288 = {
        "q4k_soa_gbps": _parse_float(l57_12k, r"\bq4k_soa_12k_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_aos_gbps": _parse_float(l57_12k, r"\bq4k_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_8r_gbps": _parse_float(l57_12k, r"\bq4k_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
        "q6k_soa_gbps": _parse_float(l57_12k, r"\bq6k_soa_12k_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_aos_gbps": _parse_float(l57_12k, r"\bq6k_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_8r_gbps": _parse_float(l57_12k, r"\bq6k_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
        "iq4xs_soa_gbps": _parse_float(l57_12k, r"\biq4xs_soa_12k_gbps=([0-9]+(?:\.[0-9]+)?)"),
        "iq4xs_aos_gbps": _parse_float(l57_12k, r"\biq4xs_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)"),
        "iq4xs_8r_gbps": _parse_float(l57_12k, r"\biq4xs_soa_12k_gbps=[0-9]+(?:\.[0-9]+)?\(aos=[0-9]+(?:\.[0-9]+)?,8r=([0-9]+(?:\.[0-9]+)?)\)"),
        "q4k_m64_soa_gbps": _parse_float(l57_12k, r"\bq4k_m64=([0-9]+(?:\.[0-9]+)?)"),
        "q4k_m64_aos_gbps": _parse_float(l57_12k, r"\bq4k_m64=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
        "q6k_m64_soa_gbps": _parse_float(l57_12k, r"\bq6k_m64=([0-9]+(?:\.[0-9]+)?)"),
        "q6k_m64_aos_gbps": _parse_float(l57_12k, r"\bq6k_m64=[0-9]+(?:\.[0-9]+)?\(aos=([0-9]+(?:\.[0-9]+)?)\)"),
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
        "non_zero_spill": non_zero_spill,
        "all_spill_zero": all_spill_zero,
        "vram_after_zero": vram_after_zero,
        "markers": marker_hits,
        "bw_4096x2048": bw_4096x2048,
        "bw_4096x12288": bw_4096x12288,
        "elapsed_ms": elapsed_ms,
    }


def _make_v5_resident_mock() -> tuple[dict[str, Any], list[Any], Any, Any]:
    from nexus import native_ffi as ffi

    mock: dict[str, Any] = {
        "slots": {},
        "bytes_resident": 0,
        "sessions": {},
        "next_sid": 1,
        "create_calls": 0,
        "destroy_calls": 0,
        "set_blk_calls": 0,
        "sync_kv_calls": 0,
        "propose_chain_calls": 0,
        "set_kv_mode_calls": 0,
        "kv_mode_seen": 99,
        "kv_win_seen": 0,
        "concat_order": 0,
        "has_mtp_blk": False,
        "mtp_is_gated_q": 0,
        "mtp_has_post_attn_norm": False,
        "mtp_ffn_norm_null": False,
        "early_stop_low_conf": False,
        "scripted_drafts": [],
        "draft_cursor": 0,
        "H": 0,
        "V": 0,
    }

    def _copy_f32(ptr: int | None, n: int) -> np.ndarray | None:
        if not ptr or n <= 0:
            return None
        return np.frombuffer(ctypes.string_at(ptr, n * 4), dtype=np.float32).copy()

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
        y_arr[:] = np.matmul(x_arr, mock["slots"][int(tid)][2].T)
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
                "rope_dim": int(getattr(ld, "layer_rope_dim", hd)) or hd,
                "is_gated_q": int(getattr(ld, "is_gated_q", 0)),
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
                "post_attn_norm": _copy_f32(getattr(ld, "post_attn_norm_f32", None), int(md.hidden_dim)),
                "q_norm": _copy_f32(getattr(ld, "q_norm_f32", None), hd),
                "k_norm": _copy_f32(getattr(ld, "k_norm_f32", None), hd),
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
            "final_norm": _copy_f32(md.final_norm_f32, int(md.hidden_dim)),
            "rope_stride": int(md.rope_stride),
            "cos_tbl": _copy_f32(md.cos_tbl_f32, int(md.rope_table_elems)),
            "sin_tbl": _copy_f32(md.sin_tbl_f32, int(md.rope_table_elems)),
            "layers": layers,
        }
        return sid

    def _destroy_sess(_ctx, sid):
        if mock["sessions"].pop(int(sid), None) is not None:
            mock["destroy_calls"] += 1

    def _mm(tid: int, x_mat: np.ndarray) -> np.ndarray:
        return np.matmul(x_mat, mock["slots"][int(tid)][2].T).astype(np.float32, copy=False)

    def _run_graph(_ctx, sid, x_ptr, _ple_ptr, m, pos_offset, update_kv, run_head_mode, only_last_logits, out_logits_ptr, out_id_ptr, out_val_ptr):
        sess = mock["sessions"].get(int(sid))
        if sess is None or not x_ptr:
            return 0
        m_i = int(m)
        h_d = sess["H"]
        nh, nkv, eps = sess["NH"], sess["NKV"], sess["eps"]
        x = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(m_i, h_d)).copy()
        for ly in sess["layers"]:
            hd = ly["hd"]
            q_dim = nh * hd
            h_n = _ref_rmsnorm(x, ly["attn_norm"], eps)
            q_raw = _mm(ly["tid_q"], h_n)
            if ly["is_gated_q"]:
                qr = q_raw.reshape(m_i, nh, 2, hd)
                q = qr[:, :, 0, :].copy()
                q_gate = qr[:, :, 1, :].copy()
            else:
                q = q_raw.reshape(m_i, nh, hd).copy()
                q_gate = None
            k = _mm(ly["tid_k"], h_n).reshape(m_i, nkv, hd)
            v = _mm(ly["tid_v"], h_n).reshape(m_i, nkv, hd)
            if ly["q_norm"] is not None:
                q = _ref_rmsnorm(q, ly["q_norm"], eps)
            if ly["k_norm"] is not None:
                k = _ref_rmsnorm(k, ly["k_norm"], eps)
            rdim = min(int(ly["rope_dim"]), hd)
            half = rdim // 2
            if half > 0:
                cos_tbl = sess["cos_tbl"]
                sin_tbl = sess["sin_tbl"]
                rstride = sess["rope_stride"]
                for mi in range(m_i):
                    p_i = int(pos_offset) + mi
                    if cos_tbl is not None and sin_tbl is not None and rstride > 0 and (p_i * rstride + half) <= cos_tbl.size:
                        c = cos_tbl[p_i * rstride : p_i * rstride + half]
                        s = sin_tbl[p_i * rstride : p_i * rstride + half]
                    else:
                        idx_i = np.arange(half, dtype=np.float32)
                        ang = np.float32(p_i) / np.power(np.float32(10000.0), (2.0 * idx_i) / np.float32(rdim))
                        c = np.cos(ang).astype(np.float32)
                        s = np.sin(ang).astype(np.float32)
                    q0, q1 = q[mi, :, :half].copy(), q[mi, :, half : half * 2].copy()
                    q[mi, :, :half] = q0 * c - q1 * s
                    q[mi, :, half : half * 2] = q0 * s + q1 * c
                    k0, k1 = k[mi, :, :half].copy(), k[mi, :, half : half * 2].copy()
                    k[mi, :, :half] = k0 * c - k1 * s
                    k[mi, :, half : half * 2] = k0 * s + k1 * c
            if update_kv:
                for mi in range(m_i):
                    ly["k_cache"][:, int(pos_offset) + mi, :] = k[mi]
                    ly["v_cache"][:, int(pos_offset) + mi, :] = v[mi]
            ao = np.zeros((m_i, nh, hd), dtype=np.float32)
            for mi in range(m_i):
                lim = int(pos_offset) + mi + 1
                for qh in range(nh):
                    kvh = (qh * nkv) // nh
                    if update_kv:
                        kt, vt = ly["k_cache"][kvh, :lim, :], ly["v_cache"][kvh, :lim, :]
                    else:
                        pk = ([ly["k_cache"][kvh, : int(pos_offset), :]] if int(pos_offset) > 0 else []) + [k[: mi + 1, kvh, :]]
                        pv = ([ly["v_cache"][kvh, : int(pos_offset), :]] if int(pos_offset) > 0 else []) + [v[: mi + 1, kvh, :]]
                        kt, vt = np.concatenate(pk, axis=0), np.concatenate(pv, axis=0)
                    sc = np.matmul(kt, q[mi, qh]) * np.float32(ly["inv_sq"])
                    sc -= np.max(sc)
                    wt = np.exp(sc)
                    wt /= np.sum(wt)
                    ao[mi, qh] = np.matmul(wt, vt)
            if q_gate is not None:
                gc = np.clip(q_gate, -60.0, 60.0)
                ao = ao / (np.float32(1.0) + np.exp(-gc))
            x = x + _mm(ly["tid_o"], ao.reshape(m_i, q_dim))
            fn_w = ly["ffn_norm"] if ly["ffn_norm"] is not None else ly["post_attn_norm"]
            hf = _ref_rmsnorm(x, fn_w, eps)
            g = _mm(ly["tid_gate"], hf)
            u = _mm(ly["tid_up"], hf)
            mid = (g / (np.float32(1.0) + np.exp(-np.clip(g, -60.0, 60.0)))) * u
            x = x + _mm(ly["tid_down"], mid)

        mode = int(run_head_mode)
        if mode == 0:
            dst_x = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(m_i, h_d))
            dst_x[:] = x
            return 1
        src = x[-1:, :] if int(only_last_logits) else x
        logits = _mm(sess["tid_lm_head"], _ref_rmsnorm(src, sess["final_norm"], eps))
        if mode == 1 and out_id_ptr and out_val_ptr:
            rows_o = int(logits.shape[0])
            id_a = np.ctypeslib.as_array(ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32)), shape=(rows_o,))
            val_a = np.ctypeslib.as_array(ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float)), shape=(rows_o,))
            for mi in range(rows_o):
                b = int(np.argmax(logits[mi]))
                id_a[mi] = b
                val_a[mi] = float(logits[mi, b])
            return 1
        if mode == 2 and out_logits_ptr:
            dst_l = np.ctypeslib.as_array(ctypes.cast(out_logits_ptr, ctypes.POINTER(ctypes.c_float)), shape=logits.shape)
            dst_l[:] = logits
            return 1
        if mode == 4 and out_id_ptr and out_val_ptr:
            last_l = logits[-1]
            b = int(np.argmax(last_l))
            ctypes.cast(out_id_ptr, ctypes.POINTER(ctypes.c_int32))[0] = b
            ctypes.cast(out_val_ptr, ctypes.POINTER(ctypes.c_float))[0] = float(last_l[b])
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

    def _noop_ssm(_ctx, _sid):
        return 1

    def _set_mtp_blk(_ctx, sid, en_ptr, hn_ptr, sn_ptr, eh_tid, lm_tid, hdim, concat_ord, blk_ptr):
        if int(sid) == 0 or not en_ptr or not hn_ptr or not sn_ptr or int(eh_tid) == 0 or int(lm_tid) == 0:
            return 0
        mock["H"] = int(hdim)
        mock["concat_order"] = int(concat_ord)
        if blk_ptr:
            bd = blk_ptr.contents
            mock["has_mtp_blk"] = True
            mock["mtp_is_gated_q"] = int(getattr(bd, "is_gated_q", 0))
            mock["mtp_has_post_attn_norm"] = bool(getattr(bd, "post_attn_norm_f32", None))
            mock["mtp_ffn_norm_null"] = not bool(getattr(bd, "ffn_norm_f32", None))
        mock["set_blk_calls"] += 1
        return 1

    def _sync_mtp_kv(_ctx, sid, tok_embs, count, _start_pos, _h_off):
        if int(sid) == 0 or not tok_embs or int(count) == 0:
            return 0
        mock["sync_kv_calls"] += 1
        return 1

    def _propose_chain(_ctx, sid, _first_emb, _pos, max_k, min_prob, emb_cb, cb_ctx, out_ids, out_probs, out_k):
        if int(sid) == 0 or not out_ids or not out_probs or not out_k or int(max_k) == 0:
            return 0
        mock["propose_chain_calls"] += 1
        ids_a = ctypes.cast(out_ids, ctypes.POINTER(ctypes.c_int32))
        pr_a = ctypes.cast(out_probs, ctypes.POINTER(ctypes.c_float))
        tmp_emb = (ctypes.c_float * mock["H"])()
        k = 0
        for i in range(int(max_k)):
            cur = mock["draft_cursor"]
            drafts = mock["scripted_drafts"]
            tid = int(drafts[cur]) if cur < len(drafts) else int(i % max(1, mock["V"]))
            mock["draft_cursor"] = cur + 1
            if emb_cb and int(emb_cb(cb_ctx, tid, tmp_emb)) == 0:
                break
            ids_a[k] = tid
            p = float(min_prob) * 0.25 if (mock["early_stop_low_conf"] and i == 1) else min(0.99, float(min_prob) + 0.35)
            pr_a[k] = p
            k += 1
            if p < float(min_prob):
                break
        ctypes.cast(out_k, ctypes.POINTER(ctypes.c_uint32))[0] = k
        return 1 if k > 0 else 0

    def _set_kv_mode(_ctx, sid, kv_mode, stream_win):
        if int(sid) == 0:
            return 0
        mock["kv_mode_seen"] = int(kv_mode)
        mock["kv_win_seen"] = int(stream_win)
        mock["set_kv_mode_calls"] += 1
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
    blk_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ffi.NexusGpuResidentLayerDescC))(_set_mtp_blk)
    skv_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)(_sync_mtp_kv)
    pch_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, _MTP_EMBED_CB, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(_propose_chain)
    kvm_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)(_set_kv_mode)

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

    h5_cls = getattr(ffi, "NexusStreamGpuHooksV5C", _LocalHooksV5C)
    h5 = h5_cls()
    h5.set_resident_mtp_block = ctypes.cast(blk_cb, ctypes.c_void_p)
    h5.sync_mtp_kv_gpu = ctypes.cast(skv_cb, ctypes.c_void_p)
    h5.propose_mtp_chain_gpu = ctypes.cast(pch_cb, ctypes.c_void_p)
    h5.set_resident_kv_mode = ctypes.cast(kvm_cb, ctypes.c_void_p)

    keep = [put_cb, lin_cb, rem_cb, cr_cb, ds_cb, rn_cb, st_cb, sf_cb, rs_cb, sn_cb, blk_cb, skv_cb, pch_cb, kvm_cb]
    return mock, keep, h3, h5


def b61_full_block_mtp_and_prompt_lookup_kl0(quick: bool = False) -> dict[str, Any]:
    """b61: Full-block NextN/MTP V5 chain + Adaptive Prompt-Lookup (KL=0, mult>1.0)."""
    from nexus import native_ffi as ffi

    stats_v7_cls = getattr(ffi, "NexusStreamGpuStatsV7C", None) or _build_local_stats_v7_cls(ffi.NexusStreamGpuStatsV6C)
    hooks_v5_cls = getattr(ffi, "NexusStreamGpuHooksV5C", _LocalHooksV5C)
    if ctypes.sizeof(stats_v7_cls) != 456:
        return {"status": "failed", "ok": False, "error": f"StatsV7 sizeof={ctypes.sizeof(stats_v7_cls)} != 456"}

    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_stats = _cfn(lib, "nexus_streaming_runtime_get_stats", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamingStatsC)])
    c_att_v5 = _cfn(
        lib,
        "nexus_streaming_runtime_attach_gpu_v5",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ffi.NexusStreamGpuHooksC),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV2C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV3C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV4C),
            ctypes.POINTER(hooks_v5_cls),
        ],
    )
    c_gst_v7 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v7", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(stats_v7_cls)])
    c_wave = _cfn(
        lib,
        "nexus_streaming_runtime_generate_wave",
        ctypes.c_int32,
        [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(_GenerateParamsC), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ],
    )
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_stats, c_att_v5, c_gst_v7, c_wave)):
        return {"status": "failed", "ok": False, "error": "streaming runtime attach_gpu_v5 or get_gpu_stats_v7 unavailable"}

    env_keys = ("NEXUS_GPU_MTP", "NEXUS_MTP_CONCAT_ORDER", "NEXUS_MTP_MAX_K", "NEXUS_MTP_MIN_P", "NEXUS_MTP_PRIORITY")
    prev_env = {k: os.environ.get(k) for k in env_keys}
    rt_mtp = None
    rt_pl = None
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v58_b61_") as td:
            # Case A: Full-block NextN/MTP (Test 39)
            os.environ["NEXUS_GPU_MTP"] = "1"
            os.environ["NEXUS_MTP_CONCAT_ORDER"] = "1"
            os.environ["NEXUS_MTP_MAX_K"] = "3"
            os.environ["NEXUS_MTP_MIN_P"] = "0.40"
            os.environ["NEXUS_MTP_PRIORITY"] = "1"

            gp_mtp = pathlib.Path(td) / "b61_mtp_blk.gguf"
            _build_full_block_mtp_gguf(gp_mtp)
            cfg = _StreamingConfigC(
                max_seq_len=64, ring_slots=2, kv_mode=0, kv_codec_mode=0,
                ram_budget_bytes=8 * 1024 * 1024, kv_ram_cache_bytes=0, kv_disk_dir_utf8=None,
                pinned_hot_layers=0, head_tile_rows=0, enable_ngram_draft=0, reserved=0,
            )
            rt_mtp = c_open(str(gp_mtp).encode("utf-8"), ctypes.byref(cfg))
            if not rt_mtp:
                return {"status": "failed", "ok": False, "error": "open_gguf (mtp) returned null"}

            max_new = 12
            prompt = [1, 3, 5, 7]
            p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
            params = _GenerateParamsC(
                max_new_tokens=max_new, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0,
                repetition_penalty=1.0, eos_token_id=-1, seed=58039, enable_guard=0,
                enable_spec_ngram=0, max_draft_len=0,
            )
            out_ref = (ctypes.c_int32 * max_new)()
            n_ref = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_ref = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 0, out_ref, ctypes.byref(n_ref)))
            toks_ref = [int(out_ref[i]) for i in range(int(n_ref.value))]

            out_cmtp = (ctypes.c_int32 * max_new)()
            n_cmtp = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_cmtp = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 3, out_cmtp, ctypes.byref(n_cmtp)))
            toks_cmtp = [int(out_cmtp[i]) for i in range(int(n_cmtp.value))]
            v7_cpu = stats_v7_cls()
            rc_v7c = int(c_gst_v7(rt_mtp, ctypes.byref(v7_cpu)))

            os.environ["NEXUS_GPU_MTP"] = "auto"
            mock, keep, h3, h5 = _make_v5_resident_mock()
            rc_att = int(c_att_v5(rt_mtp, ctypes.byref(h3.v2.base), ctypes.byref(h3.v2), ctypes.byref(h3), None, ctypes.byref(h5)))
            if rc_att != 0:
                return {"status": "failed", "ok": False, "error": f"attach_gpu_v5 (mtp) failed rc={rc_att}"}
            mock["scripted_drafts"] = list(toks_ref[1:])
            mock["early_stop_low_conf"] = True
            out_gmtp = (ctypes.c_int32 * max_new)()
            n_gmtp = ctypes.c_uint32(0)
            c_reset(rt_mtp)
            rc_gmtp = int(c_wave(rt_mtp, p_arr, len(prompt), max_new, ctypes.byref(params), 3, out_gmtp, ctypes.byref(n_gmtp)))
            toks_gmtp = [int(out_gmtp[i]) for i in range(int(n_gmtp.value))]
            v7_gpu = stats_v7_cls()
            rc_v7g = int(c_gst_v7(rt_mtp, ctypes.byref(v7_gpu)))
            c_destroy(rt_mtp)
            rt_mtp = None
            del keep

            flips_cpu = sum(1 for a, b in zip(toks_ref, toks_cmtp) if a != b) + abs(len(toks_ref) - len(toks_cmtp))
            flips_gpu = sum(1 for a, b in zip(toks_ref, toks_gmtp) if a != b) + abs(len(toks_ref) - len(toks_gmtp))

            # Case B: Adaptive Prompt-Lookup chain (Test 40)
            os.environ.pop("NEXUS_MTP_PRIORITY", None)
            gp_pl = pathlib.Path(td) / "b61_prompt_lookup.gguf"
            _build_prompt_lookup_gguf(gp_pl)
            cfg_pl = _StreamingConfigC(
                max_seq_len=64, ring_slots=2, kv_mode=0, kv_codec_mode=0,
                ram_budget_bytes=1024 * 1024, kv_ram_cache_bytes=0, kv_disk_dir_utf8=None,
                pinned_hot_layers=0, head_tile_rows=0, enable_ngram_draft=1, reserved=0,
            )
            rt_pl = c_open(str(gp_pl).encode("utf-8"), ctypes.byref(cfg_pl))
            if not rt_pl:
                return {"status": "failed", "ok": False, "error": "open_gguf (prompt_lookup) returned null"}

            pl_new = 16 if quick else 24
            pl_prompt = [1, 2, 3, 4, 1, 2, 3, 4]
            pl_arr = (ctypes.c_int32 * len(pl_prompt))(*pl_prompt)
            params_pl = _GenerateParamsC(
                max_new_tokens=pl_new, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0,
                repetition_penalty=1.0, eos_token_id=-1, seed=58040, enable_guard=0,
                enable_spec_ngram=1, max_draft_len=0,
            )
            out_par = (ctypes.c_int32 * pl_new)()
            n_par = ctypes.c_uint32(0)
            c_reset(rt_pl)
            rc_par = int(c_wave(rt_pl, pl_arr, len(pl_prompt), pl_new, ctypes.byref(params_pl), 0, out_par, ctypes.byref(n_par)))
            toks_par = [int(out_par[i]) for i in range(int(n_par.value))]

            out_pl = (ctypes.c_int32 * pl_new)()
            n_pl = ctypes.c_uint32(0)
            c_reset(rt_pl)
            rc_pl = int(c_wave(rt_pl, pl_arr, len(pl_prompt), pl_new, ctypes.byref(params_pl), 8, out_pl, ctypes.byref(n_pl)))
            toks_pl = [int(out_pl[i]) for i in range(int(n_pl.value))]
            ss_pl = _StreamingStatsC()
            v7_pl = stats_v7_cls()
            rc_spl = int(c_stats(rt_pl, ctypes.byref(ss_pl)))
            rc_v7p = int(c_gst_v7(rt_pl, ctypes.byref(v7_pl)))
            c_destroy(rt_pl)
            rt_pl = None

            flips_pl = sum(1 for a, b in zip(toks_par, toks_pl) if a != b) + abs(len(toks_par) - len(toks_pl))
            total_flips = flips_cpu + flips_gpu + flips_pl
            kl_div = 0.0 if total_flips == 0 else float("inf")
            vram_leak = int(mock["bytes_resident"])
            ok = bool(
                rc_ref == 0 and rc_cmtp == 0 and rc_v7c == 0 and rc_gmtp == 0 and rc_v7g == 0
                and rc_par == 0 and rc_pl == 0 and rc_spl == 0 and rc_v7p == 0
                and total_flips == 0 and kl_div == 0.0
                and int(v7_cpu.mtp_full_block_loaded) == 1
                and int(v7_cpu.mtp_chain_proposals) > 0
                and int(mock["set_blk_calls"]) == 1
                and mock["has_mtp_blk"]
                and int(mock["concat_order"]) == 1
                and int(mock["mtp_is_gated_q"]) == 1
                and mock["mtp_has_post_attn_norm"]
                and mock["mtp_ffn_norm_null"]
                and int(mock["sync_kv_calls"]) >= 1
                and int(mock["propose_chain_calls"]) > 0
                and int(v7_gpu.mtp_chain_proposals) > 0
                and int(v7_gpu.mtp_chain_accepted) > 0
                and int(v7_gpu.mtp_early_stops_conf) > 0
                and int(v7_gpu.effective_bus_multiplier_x100) > 100
                and int(ss_pl.draft_accepted) > 0
                and int(ss_pl.verify_waves) < (pl_new // 2)
                and int(v7_pl.effective_bus_multiplier_x100) > 100
                and vram_leak == 0 and not mock["slots"]
                and mock["create_calls"] == mock["destroy_calls"]
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "stats_v7_sizeof": int(ctypes.sizeof(stats_v7_cls)),
                "mtp_full_block_loaded": int(v7_cpu.mtp_full_block_loaded),
                "cpu_mtp_chain_proposals": int(v7_cpu.mtp_chain_proposals),
                "gpu_mtp_chain_proposals": int(v7_gpu.mtp_chain_proposals),
                "gpu_mtp_chain_accepted": int(v7_gpu.mtp_chain_accepted),
                "mtp_early_stops_conf": int(v7_gpu.mtp_early_stops_conf),
                "sync_mtp_kv_calls": int(mock["sync_kv_calls"]),
                "mtp_effective_bus_multiplier_x100": int(v7_gpu.effective_bus_multiplier_x100),
                "pl_verify_waves": int(ss_pl.verify_waves),
                "pl_draft_accepted": int(ss_pl.draft_accepted),
                "pl_effective_bus_multiplier_x100": int(v7_pl.effective_bus_multiplier_x100),
                "bit_flips": total_flips,
                "kl_divergence": kl_div,
                "vram_leak_bytes": vram_leak,
            }
    finally:
        if rt_mtp is not None:
            c_destroy(rt_mtp)
        if rt_pl is not None:
            c_destroy(rt_pl)
        for k, val in prev_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def b62_kv_q8_k8v4_rot_and_streaming_savings(quick: bool = False) -> dict[str, Any]:
    """b62: NEXUS_GPU_KV_MODE (fp32/q8/k8v4/stream) savings & K8V4_ROT cosine parity."""
    from nexus import native_ffi as ffi

    stats_v7_cls = getattr(ffi, "NexusStreamGpuStatsV7C", None) or _build_local_stats_v7_cls(ffi.NexusStreamGpuStatsV6C)
    hooks_v5_cls = getattr(ffi, "NexusStreamGpuHooksV5C", _LocalHooksV5C)
    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_att_v5 = _cfn(
        lib,
        "nexus_streaming_runtime_attach_gpu_v5",
        ctypes.c_int32,
        [
            ctypes.c_void_p,
            ctypes.POINTER(ffi.NexusStreamGpuHooksC),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV2C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV3C),
            ctypes.POINTER(ffi.NexusStreamGpuHooksV4C),
            ctypes.POINTER(hooks_v5_cls),
        ],
    )
    c_gst_v7 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v7", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(stats_v7_cls)])
    c_fwd_last = _cfn(lib, "nexus_streaming_runtime_forward_last_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p])
    if any(fn is None for fn in (c_open, c_destroy, c_att_v5, c_gst_v7, c_fwd_last)):
        return {"status": "failed", "ok": False, "error": "streaming runtime v5/v7 C-ABI unavailable"}

    prev_mode = os.environ.get("NEXUS_GPU_KV_MODE")
    prev_win = os.environ.get("NEXUS_GPU_KV_WINDOW")
    max_seq = 128
    rt = None
    mode_results: dict[str, dict[str, Any]] = {}
    all_modes_ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v58_b62_") as td:
            gp = pathlib.Path(td) / "b62_kv_mode.gguf"
            v_sz, fp32_kv = _build_kv_mode_gguf(gp, max_seq=max_seq)
            cfg = _StreamingConfigC(
                max_seq_len=max_seq, ring_slots=2, kv_mode=0, kv_codec_mode=0,
                ram_budget_bytes=2 * 1024 * 1024, kv_ram_cache_bytes=0, kv_disk_dir_utf8=None,
                pinned_hot_layers=0, head_tile_rows=0, enable_ngram_draft=0, reserved=0,
            )
            rt = c_open(str(gp).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                return {"status": "failed", "ok": False, "error": "open_gguf (kv_mode) returned null"}

            cases = (
                ("fp32", "0", 0, 0),
                ("q8", "0", 1, (fp32_kv * 3) // 4),
                ("k8v4", "0", 2, (fp32_kv * 13) // 16),
                ("stream", "32", 3, (fp32_kv * (max_seq - 32)) // max_seq),
            )
            for name, win_s, mode_id, expected_saved in cases:
                os.environ["NEXUS_GPU_KV_MODE"] = name
                os.environ["NEXUS_GPU_KV_WINDOW"] = win_s
                mock, keep, h3, h5 = _make_v5_resident_mock()
                rc_att = int(c_att_v5(rt, ctypes.byref(h3.v2.base), ctypes.byref(h3.v2), ctypes.byref(h3), None, ctypes.byref(h5)))
                rc_fwd = 0
                if name == "stream" and rc_att == 0:
                    p_tok = (ctypes.c_int32 * 4)(0, 1, 2, 3)
                    out_l = np.empty(v_sz, dtype=np.float32)
                    rc_fwd = int(c_fwd_last(rt, p_tok, 4, 0, out_l.ctypes.data))
                v7 = stats_v7_cls()
                rc_v7 = int(c_gst_v7(rt, ctypes.byref(v7)))
                c_att_v5(rt, None, None, None, None, None)
                del keep
                m_ok = bool(
                    rc_att == 0 and rc_fwd == 0 and rc_v7 == 0
                    and int(mock["set_kv_mode_calls"]) == 1
                    and int(mock["kv_mode_seen"]) == mode_id
                    and int(v7.kv_gpu_mode) == mode_id
                    and int(v7.kv_vram_saved_bytes) == expected_saved
                    and (name != "stream" or (int(mock["kv_win_seen"]) == 32 and int(v7.kv_stream_prefetch_pages) > 0))
                    and int(mock["bytes_resident"]) == 0
                    and mock["create_calls"] == mock["destroy_calls"]
                )
                all_modes_ok = all_modes_ok and m_ok
                mode_results[name] = {
                    "ok": m_ok,
                    "kv_gpu_mode": int(v7.kv_gpu_mode),
                    "kv_vram_saved_bytes": int(v7.kv_vram_saved_bytes),
                    "expected_saved_bytes": expected_saved,
                    "kv_stream_prefetch_pages": int(v7.kv_stream_prefetch_pages),
                }
            c_destroy(rt)
            rt = None
    finally:
        if rt is not None:
            c_destroy(rt)
        if prev_mode is None:
            os.environ.pop("NEXUS_GPU_KV_MODE", None)
        else:
            os.environ["NEXUS_GPU_KV_MODE"] = prev_mode
        if prev_win is None:
            os.environ.pop("NEXUS_GPU_KV_WINDOW", None)
        else:
            os.environ["NEXUS_GPU_KV_WINDOW"] = prev_win

    # K8V4_ROT Hadamard-32 cosine parity check
    rng = np.random.default_rng(58062)
    seq_c = 32 if quick else 64
    k_fp = np.ascontiguousarray(rng.standard_normal((4, seq_c, 128)) * np.float32(0.5), dtype=np.float32)
    v_fp = np.ascontiguousarray(rng.standard_normal((4, seq_c, 128)) * np.float32(0.45), dtype=np.float32)
    v_fp[:, ::4, ::32] *= np.float32(5.5)

    kb = k_fp.reshape(-1, 32)
    ks = (np.max(np.abs(kb), axis=1, keepdims=True) / np.float32(127.0)).astype(np.float16)
    kq = np.clip(np.rint(kb / np.where(ks.astype(np.float32) > 0, ks.astype(np.float32), 1.0)), -127.0, 127.0).astype(np.int8)
    k_deq = (kq.astype(np.float32) * ks.astype(np.float32)).reshape(k_fp.shape)

    vr = _fwht32_orthonormal(v_fp).reshape(-1, 32)
    vs = (np.max(np.abs(vr), axis=1, keepdims=True) / np.float32(7.0)).astype(np.float16)
    vq_u = (np.clip(np.rint(vr / np.where(vs.astype(np.float32) > 0, vs.astype(np.float32), 1.0)), -7.0, 7.0).astype(np.int32) + 8).astype(np.uint8)
    vp = (vq_u[:, :16] | (vq_u[:, 16:] << 4)).astype(np.uint8)
    v_unp = np.concatenate([(vp & 0x0F).astype(np.int32) - 8, (vp >> 4).astype(np.int32) - 8], axis=1).astype(np.float32)
    v_deq = _fwht32_orthonormal(v_unp * vs.astype(np.float32)).reshape(v_fp.shape)

    k_cos = _cosine_sim(k_fp, k_deq)
    v_cos = _cosine_sim(v_fp, v_deq)
    payload_ratio = float(k_fp.nbytes + v_fp.nbytes) / float(kq.nbytes + vp.nbytes)
    ok = bool(all_modes_ok and k_cos >= 0.999 and v_cos >= 0.99 and abs(payload_ratio - (16.0 / 3.0)) < 1e-6)
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "fp32_kv_bytes": fp32_kv,
        "modes": mode_results,
        "k8v4_payload_ratio_x": round(payload_ratio, 4),
        "k8v4_k_cosine_sim": round(k_cos, 6),
        "k8v4_v_cosine_sim": round(v_cos, 6),
    }


def _run_dual_bus_moe_check(fused_gu: bool) -> dict[str, Any]:
    from nexus import native_ffi as ffi

    stats_v7_cls = getattr(ffi, "NexusStreamGpuStatsV7C", None) or _build_local_stats_v7_cls(ffi.NexusStreamGpuStatsV6C)
    lib = _get_core_lib()
    c_open = _cfn(lib, "nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
    c_destroy = _cfn(lib, "nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
    c_reset = _cfn(lib, "nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
    c_stats = _cfn(lib, "nexus_streaming_runtime_get_stats", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamingStatsC)])
    c_att_v2 = _cfn(lib, "nexus_streaming_runtime_attach_gpu_v2", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ffi.NexusStreamGpuHooksV2C)])
    c_gst_v7 = _cfn(lib, "nexus_streaming_runtime_get_gpu_stats_v7", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(stats_v7_cls)])
    c_fwd = _cfn(lib, "nexus_streaming_runtime_forward_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p])
    if any(fn is None for fn in (c_open, c_destroy, c_reset, c_stats, c_att_v2, c_gst_v7, c_fwd)):
        return {"ok": False, "error": "streaming runtime attach_gpu_v2 or get_gpu_stats_v7 unavailable"}

    lock = threading.Lock()
    state: dict[str, Any] = {"slots": {}, "bytes": 0, "cap": 328 * 1024}

    def _put_fn(_ctx, tid, qt, raw_ptr, nbytes, rows, cols):
        if int(qt) != 0 or not raw_ptr or int(nbytes) == 0:
            return 0
        with lock:
            if state["bytes"] + int(nbytes) > state["cap"]:
                return 0
            w = np.frombuffer(ctypes.string_at(raw_ptr, int(nbytes)), dtype=np.float32).reshape(int(rows), int(cols)).copy()
            state["slots"][int(tid)] = (int(rows), int(cols), int(nbytes), w)
            state["bytes"] += int(nbytes)
            return 1

    def _lin_fn(_ctx, tid, qt, x_ptr, m, rows, cols, y_ptr):
        if int(qt) != 0 or not x_ptr or not y_ptr:
            return 0
        with lock:
            e = state["slots"].get(int(tid))
            if e is None:
                return 0
            er, ec, _nb, w = e
        if er != int(rows) or ec != int(cols):
            return 0
        xa = np.ctypeslib.as_array(ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(cols)))
        ya = np.ctypeslib.as_array(ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_float)), shape=(int(m), int(rows)))
        ya[:] = np.matmul(xa, w.T)
        return 1

    def _rem_fn(_ctx, tid):
        with lock:
            e = state["slots"].pop(int(tid), None)
            if e is not None:
                state["bytes"] -= int(e[2])

    put_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)(_put_fn)
    lin_cb = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)(_lin_fn)
    rem_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)(_rem_fn)

    hv2 = ffi.NexusStreamGpuHooksV2C()
    hv2.base.user_ctx = None
    hv2.base.put_tensor = ctypes.cast(put_cb, ctypes.c_void_p)
    hv2.base.linear_f32 = ctypes.cast(lin_cb, ctypes.c_void_p)
    hv2.base.stream_linear_f32 = None
    hv2.base.remove_tensor = ctypes.cast(rem_cb, ctypes.c_void_p)
    hv2.base.vram_budget_bytes = state["cap"]
    hv2.base.stream_vram_cap_bytes = 0

    rt = None
    try:
        with tempfile.TemporaryDirectory(prefix="nx_v58_b63_") as td:
            gp = pathlib.Path(td) / ("moe_fused.gguf" if fused_gu else "moe_split.gguf")
            v_sz, cap = _build_dual_bus_moe_gguf(gp, fused_gu=fused_gu)
            state["cap"] = cap
            hv2.base.vram_budget_bytes = cap
            cfg = _StreamingConfigC(
                max_seq_len=32, ring_slots=2, kv_mode=0, kv_codec_mode=0,
                ram_budget_bytes=512 * 1024, kv_ram_cache_bytes=0, kv_disk_dir_utf8=None,
                pinned_hot_layers=0, head_tile_rows=0, enable_ngram_draft=0, reserved=0,
            )
            rt = c_open(str(gp).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                return {"ok": False, "error": "open_gguf (moe) returned null"}

            seq = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0], dtype=np.int32)
            cpu_out = np.empty((len(seq), v_sz), dtype=np.float32)
            gpu_out = np.empty((len(seq), v_sz), dtype=np.float32)
            for t in range(len(seq)):
                rc = int(c_fwd(rt, seq[t : t + 1].ctypes.data, 1, 1, cpu_out[t].ctypes.data))
                if rc != 0:
                    return {"ok": False, "error": f"CPU MoE step {t} rc={rc}"}

            rc_att = int(c_att_v2(rt, ctypes.byref(hv2)))
            if rc_att != 0:
                return {"ok": False, "error": f"attach_gpu_v2 rc={rc_att}"}
            c_reset(rt)
            ss_t0 = _StreamingStatsC()
            ss_t1 = _StreamingStatsC()
            for t in range(len(seq)):
                rc = int(c_fwd(rt, seq[t : t + 1].ctypes.data, 1, 1, gpu_out[t].ctypes.data))
                if rc != 0:
                    return {"ok": False, "error": f"GPU MoE step {t} rc={rc}"}
                if t == 0:
                    c_stats(rt, ctypes.byref(ss_t0))
                elif t == 1:
                    c_stats(rt, ctypes.byref(ss_t1))
            v7 = stats_v7_cls()
            rc_v7 = int(c_gst_v7(rt, ctypes.byref(v7)))
            c_att_v2(rt, None)
            c_destroy(rt)
            rt = None

            denom = np.maximum(1.0, np.abs(cpu_out))
            rel = float(np.max(np.abs(cpu_out - gpu_out) / denom))
            vram_hits = int(v7.v6.v5.v4.v3.vram_moe_hits)
            par_calls = int(v7.moe_dual_bus_parallel_calls)
            pool_disp = int(v7.dual_bus_pool_dispatches)
            lookahead = int(v7.moe_lookahead_prefetch_hits)
            ram_dropped = int(ss_t1.ram_bytes_current) < int(ss_t0.ram_bytes_current)
            ok = bool(
                rc_v7 == 0 and np.all(np.isfinite(gpu_out)) and rel < 1e-4
                and vram_hits > 0 and par_calls > 0 and pool_disp > 0
                and ram_dropped and int(state["bytes"]) == 0
            )
            return {
                "ok": ok,
                "fused_gu": fused_gu,
                "rel_err": float(f"{rel:.3e}"),
                "vram_moe_hits": vram_hits,
                "moe_dual_bus_parallel_calls": par_calls,
                "dual_bus_pool_dispatches": pool_disp,
                "moe_lookahead_prefetch_hits": lookahead,
                "ram_t0_bytes": int(ss_t0.ram_bytes_current),
                "ram_t1_bytes": int(ss_t1.ram_bytes_current),
                "ram_dropped_on_promote": ram_dropped,
                "vram_leak_bytes": int(state["bytes"]),
            }
    finally:
        if rt is not None:
            c_destroy(rt)
        _ = (put_cb, lin_cb, rem_cb)


def b63_concurrent_dual_bus_moe_and_api_auto_profile(quick: bool = False) -> dict[str, Any]:
    """b63: Test 41 Dual-Bus MoE + FastAPI (/auto-profile, /bus-probe, /stats, /metrics) + Card 21."""
    del quick
    from fastapi.testclient import TestClient
    from nexus.api.server import create_app
    from nexus.ui.studio import render_studio_html

    moe_split = _run_dual_bus_moe_check(fused_gu=False)
    moe_fused = _run_dual_bus_moe_check(fused_gu=True)

    app = create_app()
    client = TestClient(app)
    r_ap = client.get("/v1/nexus/auto-profile")
    r_bp = client.get("/v1/nexus/bus-probe")
    r_st = client.get("/v1/nexus/stats")
    r_met = client.get("/metrics")

    ap_json = r_ap.json() if r_ap.status_code == 200 else {}
    bp_json = r_bp.json() if r_bp.status_code == 200 else {}
    st_json = r_st.json() if r_st.status_code == 200 else {}
    met_txt = r_met.text if r_met.status_code == 200 else ""

    v58_metric_stems = (
        "mtp_full_block_loaded",
        "mtp_chain_proposals",
        "mtp_chain_accepted",
        "mtp_early_stops_conf",
        "kv_vram_saved_bytes",
        "kv_stream_prefetch_pages",
        "moe_dual_bus_parallel_calls",
        "moe_lookahead_prefetch_hits",
        "dual_bus_pool_dispatches",
        "effective_bus_multiplier",
    )
    metric_names = re.findall(r"^# TYPE\s+(nexus_[a-z0-9_]+)\s+", met_txt, flags=re.MULTILINE)
    v58_metrics_found = sorted({mn for mn in metric_names if any(stem in mn for stem in v58_metric_stems)})

    studio_html = render_studio_html(version="58.0.0", codename="SUPERNOVA", model_name="nexus", auth_enabled=False)
    has_inner_html = "innerHTML" in studio_html
    url_hits = re.findall(r"https?://[^\s\"'<>]+", studio_html, flags=re.IGNORECASE)
    non_svg_urls = [u for u in url_hits if u.rstrip("/") != "http://www.w3.org/2000/svg"]
    card21_present = all(
        tok in studio_html
        for tok in (
            "cb-pill-supernova21",
            "cb-kpi-supernova21",
            "cb-sub-supernova21",
            "cb-chart-supernova21",
            "cb-kv-supernova21",
            "supernova_full_block_mtp_bus_multiplier_k8v4_and_dual_bus_moe",
            "/v1/nexus/auto-profile",
            "Run All 21",
            "v58.0 SUPERNOVA",
            "21-Proof",
        )
    )
    ok = bool(
        moe_split.get("ok", False)
        and moe_fused.get("ok", False)
        and r_ap.status_code == 200
        and isinstance(ap_json, dict) and len(ap_json) > 0
        and r_bp.status_code == 200
        and bp_json.get("version") == "58.0.0"
        and bp_json.get("codename") == "SUPERNOVA"
        and r_st.status_code == 200
        and "gpu_stats_v7" in st_json
        and r_met.status_code == 200
        and len(v58_metrics_found) >= 6
        and not has_inner_html
        and len(non_svg_urls) == 0
        and card21_present
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "moe_split": moe_split,
        "moe_fused": moe_fused,
        "auto_profile_status": r_ap.status_code,
        "bus_probe_status": r_bp.status_code,
        "bus_probe_version": bp_json.get("version"),
        "bus_probe_codename": bp_json.get("codename"),
        "stats_status": r_st.status_code,
        "stats_has_gpu_stats_v7": "gpu_stats_v7" in st_json,
        "metrics_status": r_met.status_code,
        "v58_metrics_count": len(v58_metrics_found),
        "v58_metrics_found": v58_metrics_found,
        "studio_inner_html_present": has_inner_html,
        "studio_external_cdn_count": len(non_svg_urls),
        "studio_card21_present": card21_present,
    }


def b64_refutation_21_proofs_and_zero_sleep(quick: bool = False) -> dict[str, Any]:
    """b64: Full 21-proof Refutation Lab summary + AST zero-sleep check."""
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
        and len(proofs_map) == 21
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


def run_all(quick: bool = False, anonymize: bool = True) -> dict[str, Any]:
    """Execute NEXUS v58.0 SUPERNOVA benchmarks (b59..b64) and return report dict."""
    t0 = time.perf_counter()
    cases = (
        ("b59_supernova_auto_profile_and_q6k_shuffle_free", b59_supernova_auto_profile_and_q6k_shuffle_free),
        ("b60_opencl_v58_part58_60_and_zero_spill", b60_opencl_v58_part58_60_and_zero_spill),
        ("b61_full_block_mtp_and_prompt_lookup_kl0", b61_full_block_mtp_and_prompt_lookup_kl0),
        ("b62_kv_q8_k8v4_rot_and_streaming_savings", b62_kv_q8_k8v4_rot_and_streaming_savings),
        ("b63_concurrent_dual_bus_moe_and_api_auto_profile", b63_concurrent_dual_bus_moe_and_api_auto_profile),
        ("b64_refutation_21_proofs_and_zero_sleep", b64_refutation_21_proofs_and_zero_sleep),
    )
    benchmarks: dict[str, Any] = {}
    for key, fn in cases:
        benchmarks[key] = fn(quick=quick)

    n_ok = sum(1 for v in benchmarks.values() if bool(v.get("ok", False)))
    b64 = benchmarks["b64_refutation_21_proofs_and_zero_sleep"]
    return {
        "version": "58.0.0",
        "codename": "SUPERNOVA",
        "anonymized": bool(anonymize),
        "quick": bool(quick),
        "zero_sleep": bool(
            b64.get("zero_sleep_bench", {}).get("verified")
            and b64.get("zero_sleep_refutation", {}).get("verified")
        ),
        "num_proofs": int(b64.get("num_proofs", 0)),
        "all_passed": n_ok == len(cases),
        "summary": {"ok": n_ok, "total": len(cases)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v58.0 SUPERNOVA Universal Benchmark (b59..b64)")
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=str(_ROOT / "bench" / "results" / "v58_universal.json"),
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--anonymize", action="store_true", default=True)
    args = parser.parse_args(argv)

    report = run_all(quick=args.quick, anonymize=args.anonymize)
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
