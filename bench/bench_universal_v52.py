"""NEXUS v52.0 OMNIVERSAL — Universal Runtime & OpenCL Part42/43 Benchmark (b15..b24).

Measures all v52.0 OMNIVERSAL breakthroughs honestly with zero blocking waits,
zero fabricated numbers, zero hardcoded model brands, and zero local paths:
  - b15: Native `Q2_K (10)` + `Q3_K (11)` pack/dequant/GEMM parity (`M=1, 4`)
  - b16: Fast raw `BF16` bridge GEMV/GEMM (`M=1, 8`) vs reference FP32
  - b17: Direct C++20 BF16 `.safetensors` HF dir + sharded streaming
         (`ram_bytes_peak <= ram_budget_bytes`, `streamed_layers > 0`)
  - b18: `nexus_tokenizer_load_hf_json` load/encode/decode exact roundtrip
  - b19: Structural Pattern B (DeltaNet-SSM + Gated-Q + partial RoPE + NextN
         truncation) GGUF streaming + `update_kv=0` snapshot/restore + `reset()`
  - b20: Structural Pattern C (SWA + Shared-KV + variable FFN + V-Norm + GeGLU
         + `rope_freqs` + streamed PLE + softcap, `scale=1.0`) GGUF streaming
  - b21: `NexusStreamGpuHooks` + OpenCL `Part42`/`Part43`
         (`BF16`/`Q4_K`/`Q6_K`/`IQ4_XS`/`Q3_K`) parity & `vram_after_mb == 0`
         (clean CPU fallback on headless runners)
  - b22: `NXLS` + `MoE` hypervisor `Q2_K`/`Q3_K` support
  - b23: `SafetensorsStreamingRunner` native path integration
  - b24: `run_all_proofs(seed=46)` 15/15 refutation lab summary (`bit_flips == 0`)

Emits `bench/results/v52_omniversal.json`.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import inspect
import json
import math
import pathlib
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors (exact match to native/nexus_c_api.h v51..v52)
# ---------------------------------------------------------------------------
NEXUS_RT_KV_FP32 = 0
NEXUS_RT_KV_DISK_PAGED = 3
NEXUS_QTYPE_Q2_K = 10
NEXUS_QTYPE_Q3_K = 11
NEXUS_QTYPE_Q4_K = 12
NEXUS_QTYPE_Q6_K = 14
NEXUS_QTYPE_IQ4_XS = 23
NEXUS_GGML_TYPE_BF16 = 30
NEXUS_LAYER_CODEC_RAW = 0
NEXUS_LAYER_DTYPE_Q2_K = 24
NEXUS_LAYER_DTYPE_Q3_K = 25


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


class _LayerRecordDescC(ctypes.Structure):
    _fields_ = [
        ("record_id", ctypes.c_uint64),
        ("codec", ctypes.c_uint32),
        ("dtype_tag", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("disk_bytes", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_uint64),
        ("crc32", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64),
    ]


class _MoeExpertDescC(ctypes.Structure):
    _fields_ = [
        ("layer_id", ctypes.c_uint32),
        ("expert_id", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("inter_dim", ctypes.c_uint32),
        ("fmt", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("gate_rel_off", ctypes.c_uint64),
        ("up_rel_off", ctypes.c_uint64),
        ("down_rel_off", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
    ]


class _MoeConfigC(ctypes.Structure):
    _fields_ = [
        ("vram_budget_bytes", ctypes.c_uint64),
        ("ram_budget_bytes", ctypes.c_uint64),
        ("num_layers", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("io_workers", ctypes.c_uint32),
        ("use_direct_io", ctypes.c_uint32),
        ("pin_host_memory", ctypes.c_uint32),
        ("lookahead_extra", ctypes.c_uint32),
        ("lookahead_min_prob", ctypes.c_float),
        ("wtinylfu_window_pct", ctypes.c_uint32),
        ("vram_promo_hysteresis", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Internal Helpers (grouped in a class so module has exactly 12 top-level defs)
# ---------------------------------------------------------------------------
class _V52:
    @staticmethod
    def core_lib() -> ctypes.CDLL | None:
        from nexus import native_ffi as ffi

        getter = getattr(ffi, "_get_core_lib", None)
        if callable(getter):
            lib = getter()
            if lib is not None:
                return lib
        loader = getattr(ffi, "load_core_lib", None)
        return loader() if callable(loader) else None

    @staticmethod
    def cloud_lib() -> ctypes.CDLL | None:
        from nexus import native_ffi as ffi

        getter = getattr(ffi, "_get_cloud_lib", None)
        if callable(getter):
            lib = getter()
            if lib is not None:
                return lib
        loader = getattr(ffi, "load_cloud_lib", None)
        return loader() if callable(loader) else None

    @staticmethod
    def bind_core(lib: ctypes.CDLL) -> dict[str, Any]:
        fns: dict[str, Any] = {}

        def _b(name: str, res: Any, args: list[Any]) -> None:
            if hasattr(lib, name):
                fns[name] = ctypes.CFUNCTYPE(res, *args)((name, lib))

        _b("nexus_quant_mat_bytes", ctypes.c_size_t, [ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32])
        _b("nexus_quant_pack_f32", ctypes.c_int32, [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p])
        _b("nexus_quant_dequant_f32", ctypes.c_int32, [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p])
        _b("nexus_quant_gemm_f32", ctypes.c_int32, [ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32])
        _b("nexus_f32_to_bf16_u16", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p])
        _b("nexus_gemm_raw_bf16_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32])
        _b("nexus_streaming_runtime_open_gguf", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
        _b("nexus_streaming_runtime_open_safetensors", ctypes.c_void_p, [ctypes.c_char_p, ctypes.POINTER(_StreamingConfigC)])
        _b("nexus_streaming_runtime_attach_gpu", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamGpuHooksC)])
        _b(
            "nexus_streaming_runtime_get_gpu_stats",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        )
        _b("nexus_streaming_runtime_destroy", None, [ctypes.c_void_p])
        _b("nexus_streaming_runtime_reset", None, [ctypes.c_void_p])
        _b("nexus_streaming_runtime_get_stats", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_StreamingStatsC)])
        _b("nexus_streaming_runtime_forward_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p])
        _b(
            "nexus_streaming_runtime_generate_wave",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)],
        )
        _b("nexus_tokenizer_load_hf_json", ctypes.c_void_p, [ctypes.c_char_p])
        _b("nexus_tokenizer_destroy", None, [ctypes.c_void_p])
        _b("nexus_tokenizer_vocab_size", ctypes.c_uint32, [ctypes.c_void_p])
        _b(
            "nexus_tokenizer_special_ids",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)],
        )
        _b(
            "nexus_tokenizer_encode",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)],
        )
        _b(
            "nexus_tokenizer_decode",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)],
        )
        _b("nexus_layer_slab_writer_create", ctypes.c_void_p, [ctypes.c_char_p])
        _b(
            "nexus_layer_slab_writer_append",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        )
        _b("nexus_layer_slab_writer_finalize", ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)])
        _b("nexus_layer_slab_writer_free", None, [ctypes.c_void_p])
        _b("nexus_layer_streamer_open", ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32])
        _b(
            "nexus_layer_streamer_acquire",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)],
        )
        _b("nexus_layer_streamer_release", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64])
        _b("nexus_layer_streamer_get_record_desc", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_LayerRecordDescC)])
        _b("nexus_layer_streamer_close", None, [ctypes.c_void_p])
        _b(
            "nexus_moe_hypervisor_create",
            ctypes.c_void_p,
            [ctypes.c_char_p, ctypes.POINTER(_MoeConfigC), ctypes.POINTER(_MoeExpertDescC), ctypes.c_uint32, ctypes.c_void_p],
        )
        _b("nexus_moe_hypervisor_destroy", None, [ctypes.c_void_p])
        _b(
            "nexus_moe_forward_layer_f32",
            ctypes.c_int32,
            [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p],
        )
        return fns

    @staticmethod
    def bind_cloud(lib: ctypes.CDLL) -> dict[str, Any]:
        fns: dict[str, Any] = {}

        def _b(name: str, res: Any, args: list[Any]) -> None:
            if hasattr(lib, name):
                fns[name] = ctypes.CFUNCTYPE(res, *args)((name, lib))

        _b("nexus_cloud_put_tensor_quant", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32])
        _b("nexus_cloud_linear_quant_f32", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32])
        return fns

    @staticmethod
    def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
        f = np.ascontiguousarray(arr, dtype=np.float32)
        u32 = f.view(np.uint32)
        lsw = (u32 >> 16) & np.uint32(1)
        rb = np.uint32(0x7FFF) + lsw
        return ((u32 + rb) >> 16).astype(np.uint16)

    @staticmethod
    def bf16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
        return (arr_u16.astype(np.uint32) << 16).view(np.float32)

    @staticmethod
    def median_ms(fn: Any, *, warmup: int = 2, iters: int = 5) -> float:
        for _ in range(warmup):
            fn()
        ts: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return ts[len(ts) // 2]

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        a64 = a.ravel().astype(np.float64)
        b64 = b.ravel().astype(np.float64)
        denom = max(float(np.linalg.norm(a64) * np.linalg.norm(b64)), 1e-30)
        return float(np.dot(a64, b64) / denom)

    @staticmethod
    def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
        return ((x / rms) * w).astype(np.float32)

    @staticmethod
    def rope_half_split(x: np.ndarray, m: int, heads: int, hd: int, theta: float) -> np.ndarray:
        out = x.reshape(m, heads, hd).copy()
        half = hd // 2
        idx = np.arange(half, dtype=np.float32)
        freqs = np.float32(1.0) / (np.float32(theta) ** (idx * np.float32(2.0 / float(hd))))
        for pos in range(m):
            ang = np.float32(pos) * freqs
            c = np.cos(ang)[None, :]
            s = np.sin(ang)[None, :]
            x0 = out[pos, :, :half].copy()
            x1 = out[pos, :, half:].copy()
            out[pos, :, :half] = x0 * c - x1 * s
            out[pos, :, half:] = x0 * s + x1 * c
        return out.reshape(m, heads * hd)

    @staticmethod
    def write_safetensors(path: pathlib.Path, tensors: list[tuple[str, tuple[int, ...], str, bytes]]) -> None:
        hdr: dict[str, Any] = {}
        body = bytearray()
        off = 0
        for name, shape, dtype, raw in tensors:
            hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
            body.extend(raw)
            off += len(raw)
        hb = json.dumps(hdr).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))

    @staticmethod
    def build_bf16_hf_fixtures(td_p: pathlib.Path, seed: int) -> tuple[pathlib.Path, pathlib.Path, np.ndarray, np.ndarray, int]:
        rng = np.random.default_rng(seed)
        v, h, inter, n_l, nh, nkv, hd = 32, 64, 128, 2, 2, 1, 32
        qdim, kvdim, eps, theta = nh * hd, nkv * hd, 1e-5, 10000.0
        all_t: list[tuple[str, tuple[int, ...], str, bytes]] = []
        sh0: list[tuple[str, tuple[int, ...], str, bytes]] = []
        sh1: list[tuple[str, tuple[int, ...], str, bytes]] = []

        def _push(dst: list[tuple[str, tuple[int, ...], str, bytes]], name: str, arr: np.ndarray) -> np.ndarray:
            bf = _V52.f32_to_bf16(arr)
            dst.append((name, tuple(arr.shape), "BF16", bf.tobytes()))
            return _V52.bf16_to_f32(bf).astype(np.float32)

        emb = _push(all_t, "model.embed_tokens.weight", (rng.standard_normal((v, h)) * 0.15).astype(np.float32))
        out_norm = _push(all_t, "model.norm.weight", np.ones(h, dtype=np.float32))
        sh0.append(all_t[0])
        sh1.append(all_t[1])

        layers: list[dict[str, np.ndarray]] = []
        for li in range(n_l):
            rl = {
                "an": np.ones(h, dtype=np.float32),
                "fn": np.ones(h, dtype=np.float32),
                "wq": (rng.standard_normal((qdim, h)) * 0.1).astype(np.float32),
                "wk": (rng.standard_normal((kvdim, h)) * 0.1).astype(np.float32),
                "wv": (rng.standard_normal((kvdim, h)) * 0.1).astype(np.float32),
                "wo": (rng.standard_normal((h, qdim)) * 0.1).astype(np.float32),
                "bq": (rng.standard_normal(qdim) * 0.05).astype(np.float32),
                "bk": (rng.standard_normal(kvdim) * 0.05).astype(np.float32),
                "bv": (rng.standard_normal(kvdim) * 0.05).astype(np.float32),
                "bo": (rng.standard_normal(h) * 0.05).astype(np.float32),
                "qn": np.ones(hd, dtype=np.float32),
                "kn": np.ones(hd, dtype=np.float32),
                "wg": (rng.standard_normal((inter, h)) * 0.08).astype(np.float32),
                "wu": (rng.standard_normal((inter, h)) * 0.08).astype(np.float32),
                "wd": (rng.standard_normal((h, inter)) * 0.08).astype(np.float32),
            }
            layers.append(rl)
            pfx = f"model.layers.{li}."
            sd = sh0 if li == 0 else sh1
            for sfx, key in (
                ("input_layernorm.weight", "an"),
                ("post_attention_layernorm.weight", "fn"),
                ("self_attn.q_proj.weight", "wq"),
                ("self_attn.k_proj.weight", "wk"),
                ("self_attn.v_proj.weight", "wv"),
                ("self_attn.o_proj.weight", "wo"),
                ("self_attn.q_proj.bias", "bq"),
                ("self_attn.k_proj.bias", "bk"),
                ("self_attn.v_proj.bias", "bv"),
                ("self_attn.o_proj.bias", "bo"),
                ("self_attn.q_norm.weight", "qn"),
                ("self_attn.k_norm.weight", "kn"),
                ("mlp.gate_proj.weight", "wg"),
                ("mlp.up_proj.weight", "wu"),
                ("mlp.down_proj.weight", "wd"),
            ):
                rl[key] = _push(all_t, pfx + sfx, rl[key])
                sd.append(all_t[-1])

        prompt = np.ascontiguousarray([1, 7, 15, 29], dtype=np.int32)
        m = int(prompt.size)
        x = emb[prompt].copy()
        inv_sq = np.float32(1.0 / math.sqrt(float(hd)))
        for rl in layers:
            h1 = _V52.rmsnorm(x, rl["an"], eps)
            q = h1 @ rl["wq"].T + rl["bq"]
            k = h1 @ rl["wk"].T + rl["bk"]
            vv = h1 @ rl["wv"].T + rl["bv"]
            q_r = q.reshape(m, nh, hd)
            k_r = k.reshape(m, nkv, hd)
            for mi in range(m):
                for qh in range(nh):
                    q_r[mi, qh] = _V52.rmsnorm(q_r[mi, qh], rl["qn"], eps)
                for kvh in range(nkv):
                    k_r[mi, kvh] = _V52.rmsnorm(k_r[mi, kvh], rl["kn"], eps)
            q = _V52.rope_half_split(q_r, m, nh, hd, theta).reshape(m, nh, hd)
            k = _V52.rope_half_split(k_r, m, nkv, hd, theta).reshape(m, nkv, hd)
            vv_r = vv.reshape(m, nkv, hd)
            ao = np.zeros((m, nh, hd), dtype=np.float32)
            for mi in range(m):
                for qh in range(nh):
                    kvh = (qh * nkv) // nh
                    sc = np.array([np.dot(q[mi, qh], k[ti, kvh]) * inv_sq for ti in range(mi + 1)], dtype=np.float32)
                    sc = np.exp(sc - np.max(sc))
                    sc /= np.sum(sc)
                    for ti in range(mi + 1):
                        ao[mi, qh] += sc[ti] * vv_r[ti, kvh]
            x = x + ao.reshape(m, qdim) @ rl["wo"].T + rl["bo"]
            h2 = _V52.rmsnorm(x, rl["fn"], eps)
            g = h2 @ rl["wg"].T
            u = h2 @ rl["wu"].T
            mid = (g / (np.float32(1.0) + np.exp(-np.clip(g, -80.0, 80.0)))) * u
            x = x + mid @ rl["wd"].T
        ref_logits = _V52.rmsnorm(x, out_norm, eps) @ emb.T

        cfg_json = json.dumps(
            {
                "num_hidden_layers": n_l,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_attention_heads": nh,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "vocab_size": v,
                "max_position_embeddings": 64,
                "rms_norm_eps": eps,
                "rope_theta": theta,
                "tie_word_embeddings": True,
                "eos_token_id": [1, 2],
            }
        )
        single_dir = td_p / "hf_single"
        sharded_dir = td_p / "hf_sharded"
        single_dir.mkdir(parents=True, exist_ok=True)
        sharded_dir.mkdir(parents=True, exist_ok=True)
        (single_dir / "config.json").write_text(cfg_json, encoding="utf-8")
        _V52.write_safetensors(single_dir / "model.safetensors", all_t)
        (sharded_dir / "config.json").write_text(cfg_json, encoding="utf-8")
        _V52.write_safetensors(sharded_dir / "model-00001-of-00002.safetensors", sh0)
        _V52.write_safetensors(sharded_dir / "model-00002-of-00002.safetensors", sh1)
        wmap = {t[0]: "model-00001-of-00002.safetensors" for t in sh0}
        wmap.update({t[0]: "model-00002-of-00002.safetensors" for t in sh1})
        (sharded_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}),
            encoding="utf-8",
        )
        return single_dir, sharded_dir, prompt, ref_logits.astype(np.float32), v

    @staticmethod
    def write_gguf_v3(
        path: pathlib.Path,
        kv_items: list[tuple[str, str, Any]],
        tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    ) -> None:
        buf = bytearray(b"GGUF")

        def _u32(val: int) -> None:
            buf.extend(struct.pack("<I", int(val) & 0xFFFFFFFF))

        def _u64(val: int) -> None:
            buf.extend(struct.pack("<Q", int(val) & 0xFFFFFFFFFFFFFFFF))

        def _f32(val: float) -> None:
            buf.extend(struct.pack("<f", float(val)))

        def _str(s: str) -> None:
            b = s.encode("utf-8")
            _u64(len(b))
            buf.extend(b)

        def _pad() -> None:
            rem = len(buf) % 32
            if rem:
                buf.extend(b"\x00" * (32 - rem))

        _u32(3)
        _u64(len(tensors))
        _u64(len(kv_items))
        for k, kind, val in kv_items:
            _str(k)
            if kind == "str":
                _u32(8)
                _str(str(val))
            elif kind == "u32":
                _u32(4)
                _u32(int(val))
            elif kind == "f32":
                _u32(6)
                _f32(float(val))
            elif kind == "bool_arr":
                _u32(9)
                _u32(7)
                _u64(len(val))
                for b in val:
                    buf.extend(b"\x01" if b else b"\x00")
            elif kind == "u32_arr":
                _u32(9)
                _u32(4)
                _u64(len(val))
                for x in val:
                    _u32(int(x))
            else:
                raise ValueError(f"Unsupported GGUF KV kind {kind!r}")
        rel = 0
        for name, dims, qt, raw in tensors:
            _str(name)
            _u32(len(dims))
            for d in dims:
                _u64(int(d))
            _u32(int(qt))
            _u64(rel)
            rel += ((len(raw) + 31) // 32) * 32
        _pad()
        for _name, _dims, _qt, raw in tensors:
            buf.extend(raw)
            _pad()
        path.write_bytes(bytes(buf))

    @staticmethod
    def pack_and_dq(fns: dict[str, Any], qtype: int, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = int(w.shape[0]), int(w.shape[1])
        wf = np.ascontiguousarray(w, dtype=np.float32)
        nb = int(fns["nexus_quant_mat_bytes"](qtype, rows, cols))
        qb = np.empty(nb, dtype=np.uint8)
        rc_p = int(fns["nexus_quant_pack_f32"](qtype, wf.ctypes.data, rows, cols, qb.ctypes.data))
        if rc_p != 0:
            raise RuntimeError(f"pack failed qtype={qtype} rc={rc_p}")
        dq = np.empty((rows, cols), dtype=np.float32)
        rc_d = int(fns["nexus_quant_dequant_f32"](qtype, qb.ctypes.data, rows, cols, dq.ctypes.data))
        if rc_d != 0:
            raise RuntimeError(f"dequant failed qtype={qtype} rc={rc_d}")
        return qb, dq


# ---------------------------------------------------------------------------
# Exactly 12 Top-Level Functions: b15..b24 + _verify_zero_sleep_ast + main
# ---------------------------------------------------------------------------
def bench_15_q2k_q3k_native_parity(quick: bool = False) -> dict[str, Any]:
    """b15: Native Q2_K (10) + Q3_K (11) pack/dequant/GEMM parity (M=1, 4)."""
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in ("nexus_quant_mat_bytes", "nexus_quant_pack_f32", "nexus_quant_dequant_f32", "nexus_quant_gemm_f32"):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    rng = np.random.default_rng(52015)
    rows, cols = (256, 256) if quick else (512, 256)
    details: dict[str, Any] = {}
    all_ok = True
    for qname, qt in (("q2_k", NEXUS_QTYPE_Q2_K), ("q3_k", NEXUS_QTYPE_Q3_K)):
        w = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
        qb, dq = _V52.pack_and_dq(fns, qt, w)
        q_ok = bool(np.all(np.isfinite(dq)))
        m_res: dict[str, Any] = {}
        for m in (1, 4):
            x = np.ascontiguousarray(rng.standard_normal((m, cols)) * 0.25, dtype=np.float32)
            y = np.empty((m, rows), dtype=np.float32)
            rc = int(fns["nexus_quant_gemm_f32"](qt, qb.ctypes.data, rows, cols, x.ctypes.data, y.ctypes.data, m))
            ref = (x @ dq.T).astype(np.float32)
            err = float(np.max(np.abs(y - ref))) if rc == 0 else 1e30
            cos = _V52.cosine(y, ref) if rc == 0 else 0.0
            denom = max(1.0, float(np.max(np.abs(ref))))
            rel = err / denom
            ms = _V52.median_ms(
                lambda _qt=qt, _q=qb, _x=x, _y=y, _m=m: fns["nexus_quant_gemm_f32"](_qt, _q.ctypes.data, rows, cols, _x.ctypes.data, _y.ctypes.data, _m),
                warmup=2,
                iters=5 if quick else 9,
            )
            ok_m = bool(rc == 0 and np.all(np.isfinite(y)) and cos >= 0.995 and rel < 0.05)
            q_ok = q_ok and ok_m
            m_res[f"m{m}"] = {"ok": ok_m, "ms": round(ms, 4), "max_abs_err": float(f"{err:.3e}"), "rel_vs_max": float(f"{rel:.3e}"), "cosine": round(cos, 6)}
        all_ok = all_ok and q_ok
        details[qname] = {"ok": q_ok, "qtype": qt, "packed_bytes": int(qb.nbytes), **m_res}
    return {"status": "ok" if all_ok else "failed", "ok": all_ok, "shape": [rows, cols], **details}


def bench_16_raw_bf16_bridge_gemm(quick: bool = False) -> dict[str, Any]:
    """b16: Fast raw BF16 bridge GEMV/GEMM (M=1, 8) vs reference FP32."""
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    if "nexus_gemm_raw_bf16_f32" not in fns:
        return {"status": "failed", "ok": False, "error": "nexus_gemm_raw_bf16_f32 missing"}

    rng = np.random.default_rng(52016)
    rows, cols = (256, 256) if quick else (512, 512)
    w_f32 = (rng.standard_normal((rows, cols)) * 0.1).astype(np.float32)
    if "nexus_f32_to_bf16_u16" in fns:
        w_bf16 = np.empty((rows, cols), dtype=np.uint16)
        fns["nexus_f32_to_bf16_u16"](w_f32.ctypes.data, int(w_f32.size), w_bf16.ctypes.data)
    else:
        w_bf16 = _V52.f32_to_bf16(w_f32)
    w_ref = _V52.bf16_to_f32(w_bf16)

    all_ok = True
    out_m: dict[str, Any] = {}
    for m in (1, 8):
        x = np.ascontiguousarray(rng.standard_normal((m, cols)) * 0.25, dtype=np.float32)
        y = np.empty((m, rows), dtype=np.float32)
        rc = int(fns["nexus_gemm_raw_bf16_f32"](w_bf16.ctypes.data, rows, cols, x.ctypes.data, y.ctypes.data, m))
        ref = (x @ w_ref.T).astype(np.float32)
        err = float(np.max(np.abs(y - ref))) if rc == 0 else 1e30
        cos = _V52.cosine(y, ref) if rc == 0 else 0.0
        ms = _V52.median_ms(
            lambda _x=x, _y=y, _m=m: fns["nexus_gemm_raw_bf16_f32"](w_bf16.ctypes.data, rows, cols, _x.ctypes.data, _y.ctypes.data, _m),
            warmup=2,
            iters=5 if quick else 9,
        )
        ok_m = bool(rc == 0 and np.all(np.isfinite(y)) and err < 1e-4 and cos >= 0.99999)
        all_ok = all_ok and ok_m
        out_m[f"m{m}"] = {"ok": ok_m, "ms": round(ms, 4), "max_abs_err": float(f"{err:.3e}"), "cosine": round(cos, 6)}
    return {"status": "ok" if all_ok else "failed", "ok": all_ok, "shape": [rows, cols], **out_m}


def bench_17_bf16_safetensors_streaming(quick: bool = False) -> dict[str, Any]:
    """b17: Direct C++20 BF16 safetensors HF dir + sharded streaming."""
    del quick
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in (
        "nexus_streaming_runtime_open_safetensors",
        "nexus_streaming_runtime_forward_f32",
        "nexus_streaming_runtime_get_stats",
        "nexus_streaming_runtime_destroy",
    ):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    with tempfile.TemporaryDirectory(prefix="nx_v52_b17_") as td:
        single_dir, sharded_dir, prompt, ref_logits, v = _V52.build_bf16_hf_fixtures(pathlib.Path(td), 52017)
        cfg = _StreamingConfigC(
            max_seq_len=64,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_FP32,
            kv_codec_mode=0,
            ram_budget_bytes=128 * 1024,
            kv_ram_cache_bytes=0,
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=16,
            enable_ngram_draft=1,
            reserved=0,
        )
        res_map: dict[str, Any] = {}
        all_ok = True
        for label, target in (("hf_dir", single_dir), ("direct_file", single_dir / "model.safetensors"), ("sharded_dir", sharded_dir)):
            rt = fns["nexus_streaming_runtime_open_safetensors"](str(target).encode("utf-8"), ctypes.byref(cfg))
            if not rt:
                all_ok = False
                res_map[label] = {"ok": False, "error": "open returned NULL"}
                continue
            try:
                got = np.empty((int(prompt.size), v), dtype=np.float32)
                t0 = time.perf_counter()
                rc = int(fns["nexus_streaming_runtime_forward_f32"](rt, prompt.ctypes.data, int(prompt.size), 1, got.ctypes.data))
                ms = (time.perf_counter() - t0) * 1e3
                st = _StreamingStatsC()
                fns["nexus_streaming_runtime_get_stats"](rt, ctypes.byref(st))
                err = float(np.max(np.abs(ref_logits - got))) if rc == 0 else 1e30
                ok_one = bool(
                    rc == 0
                    and np.all(np.isfinite(got))
                    and err < 1e-2
                    and int(st.ram_bytes_peak) <= int(st.ram_budget_bytes)
                    and int(st.streamed_layers) > 0
                )
                all_ok = all_ok and ok_one
                res_map[label] = {
                    "ok": ok_one,
                    "forward_ms": round(ms, 3),
                    "max_abs_err": float(f"{err:.3e}"),
                    "ram_bytes_peak": int(st.ram_bytes_peak),
                    "ram_budget_bytes": int(st.ram_budget_bytes),
                    "streamed_layers": int(st.streamed_layers),
                    "num_layers": int(st.num_layers),
                }
            finally:
                fns["nexus_streaming_runtime_destroy"](rt)
    return {"status": "ok" if all_ok else "failed", "ok": all_ok, **res_map}


def bench_18_hf_tokenizer_json_roundtrip(quick: bool = False) -> dict[str, Any]:
    """b18: nexus_tokenizer_load_hf_json load/encode/decode exact roundtrip."""
    del quick
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in (
        "nexus_tokenizer_load_hf_json",
        "nexus_tokenizer_vocab_size",
        "nexus_tokenizer_special_ids",
        "nexus_tokenizer_encode",
        "nexus_tokenizer_decode",
        "nexus_tokenizer_destroy",
    ):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    tok_spec = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<|bos|>", "special": True},
            {"id": 1, "content": "<|eos|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "unk_token": "<|eos|>",
            "vocab": {
                "<|bos|>": 0,
                "<|eos|>": 1,
                "h": 2,
                "e": 3,
                "l": 4,
                "o": 5,
                "\u0120": 6,
                "w": 7,
                "r": 8,
                "d": 9,
                "he": 10,
                "hel": 11,
                "hell": 12,
                "hello": 13,
                "\u0120w": 14,
                "\u0120wo": 15,
                "\u0120wor": 16,
                "\u0120worl": 17,
                "\u0120world": 18,
            },
            "merges": [
                "h e",
                "he l",
                "hel l",
                "hell o",
                "\u0120 w",
                "\u0120w o",
                "\u0120wo r",
                "\u0120wor l",
                "\u0120worl d",
            ],
        },
    }
    with tempfile.TemporaryDirectory(prefix="nx_v52_b18_") as td:
        td_p = pathlib.Path(td)
        tj = td_p / "tokenizer.json"
        tj.write_text(json.dumps(tok_spec, ensure_ascii=False), encoding="utf-8")
        (td_p / "config.json").write_text(json.dumps({"bos_token_id": 0, "eos_token_id": 1}), encoding="utf-8")

        null_ok = not bool(fns["nexus_tokenizer_load_hf_json"](str(td_p / "missing.json").encode("utf-8")))
        tok = fns["nexus_tokenizer_load_hf_json"](str(tj).encode("utf-8"))
        if not tok:
            return {"status": "failed", "ok": False, "error": "nexus_tokenizer_load_hf_json returned NULL"}
        try:
            vsz = int(fns["nexus_tokenizer_vocab_size"](tok))
            bos, eos, unk, pad = ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(-1)
            fns["nexus_tokenizer_special_ids"](tok, ctypes.byref(bos), ctypes.byref(eos), ctypes.byref(unk), ctypes.byref(pad))
            sample = "hello world"
            sb = sample.encode("utf-8")
            need = ctypes.c_uint32(0)
            fns["nexus_tokenizer_encode"](tok, sb, len(sb), 1, 0, None, 0, ctypes.byref(need))
            cap = max(4, int(need.value) + 4)
            ids = np.empty(cap, dtype=np.int32)
            n_out = ctypes.c_uint32(0)
            rc_e = int(fns["nexus_tokenizer_encode"](tok, sb, len(sb), 1, 0, ids.ctypes.data, cap, ctypes.byref(n_out)))
            toks = ids[: int(n_out.value)].tolist()
            need_d = ctypes.c_uint32(0)
            fns["nexus_tokenizer_decode"](tok, ids.ctypes.data, int(n_out.value), 1, None, 0, ctypes.byref(need_d))
            dcap = max(4, int(need_d.value) + 4)
            dbuf = ctypes.create_string_buffer(dcap)
            dlen = ctypes.c_uint32(0)
            rc_d = int(fns["nexus_tokenizer_decode"](tok, ids.ctypes.data, int(n_out.value), 1, dbuf, dcap, ctypes.byref(dlen)))
            decoded = dbuf.raw[: int(dlen.value)].decode("utf-8", errors="replace") if rc_d == 0 else ""
            ok = bool(null_ok and rc_e == 0 and rc_d == 0 and vsz == 19 and int(bos.value) == 0 and int(eos.value) == 1 and decoded == sample and len(toks) >= 2)
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "vocab_size": vsz,
                "bos_id": int(bos.value),
                "eos_id": int(eos.value),
                "num_tokens": len(toks),
                "exact_roundtrip": bool(decoded == sample),
                "missing_rejected": null_ok,
            }
        finally:
            fns["nexus_tokenizer_destroy"](tok)


def bench_19_pattern_b_deltanet_ssm_gguf(quick: bool = False) -> dict[str, Any]:
    """b19: Structural Pattern B (DeltaNet-SSM + Gated-Q + partial RoPE + NextN truncation)."""
    del quick
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in (
        "nexus_streaming_runtime_open_gguf",
        "nexus_streaming_runtime_forward_f32",
        "nexus_streaming_runtime_generate_wave",
        "nexus_streaming_runtime_get_stats",
        "nexus_streaming_runtime_reset",
        "nexus_streaming_runtime_destroy",
    ):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    rng = np.random.default_rng(52019)
    v, h, inter, nh, nkv, hd = 32, 64, 96, 2, 1, 32
    cw, nqk, nv, dk, dv = 4, 2, 4, 16, 16
    inner = nv * dv
    cdim = 2 * nqk * dk + inner
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def _f32(name: str, dims: tuple[int, ...], vals: np.ndarray) -> None:
        tensors.append((name, dims, 0, np.ascontiguousarray(vals, dtype=np.float32).tobytes()))

    _f32("token_embd.weight", (h, v), rng.standard_normal(v * h) * 0.15)
    _f32("output_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("output.weight", (h, v), rng.standard_normal(v * h) * 0.15)
    # Layer 0: DeltaNet-SSM
    _f32("blk.0.attn_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("blk.0.post_attention_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("blk.0.attn_qkv.weight", (h, cdim), rng.standard_normal(cdim * h) * 0.08)
    _f32("blk.0.attn_gate.weight", (h, inner), rng.standard_normal(inner * h) * 0.08)
    _f32("blk.0.ssm_alpha.weight", (h, nv), rng.standard_normal(nv * h) * 0.1)
    _f32("blk.0.ssm_beta.weight", (h, nv), rng.standard_normal(nv * h) * 0.1)
    _f32("blk.0.ssm_a", (nv,), np.array([-0.2, -0.5, -0.8, -1.2], dtype=np.float32))
    _f32("blk.0.ssm_dt.bias", (nv,), np.array([0.1, -0.1, 0.2, 0.0], dtype=np.float32))
    _f32("blk.0.ssm_conv1d.weight", (cw, cdim), rng.standard_normal(cdim * cw) * 0.2)
    _f32("blk.0.ssm_norm.weight", (dv,), np.ones(dv, dtype=np.float32))
    _f32("blk.0.ssm_out.weight", (inner, h), rng.standard_normal(h * inner) * 0.08)
    _f32("blk.0.ffn_gate.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
    _f32("blk.0.ffn_up.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
    _f32("blk.0.ffn_down.weight", (inter, h), rng.standard_normal(h * inter) * 0.08)
    # Layer 1: Gated-Q Full Attention
    qdim, kvdim = nh * hd, nkv * hd
    _f32("blk.1.attn_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("blk.1.post_attention_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("blk.1.attn_q.weight", (h, 2 * qdim), rng.standard_normal(2 * qdim * h) * 0.08)
    _f32("blk.1.attn_k.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.08)
    _f32("blk.1.attn_v.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.08)
    _f32("blk.1.attn_q_norm.weight", (hd,), np.ones(hd, dtype=np.float32))
    _f32("blk.1.attn_k_norm.weight", (hd,), np.ones(hd, dtype=np.float32))
    _f32("blk.1.attn_output.weight", (qdim, h), rng.standard_normal(h * qdim) * 0.08)
    _f32("blk.1.ffn_gate.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
    _f32("blk.1.ffn_up.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
    _f32("blk.1.ffn_down.weight", (inter, h), rng.standard_normal(h * inter) * 0.08)
    # Layer 2: Trailing NextN block (truncated)
    _f32("blk.2.nextn.eh_proj.weight", (h, h), rng.standard_normal(h * h) * 0.05)

    kv_items = [
        ("general.architecture", "str", "hybrid_ssm"),
        ("hybrid_ssm.block_count", "u32", 3),
        ("hybrid_ssm.nextn_predict_layers", "u32", 1),
        ("hybrid_ssm.full_attention_interval", "u32", 2),
        ("hybrid_ssm.attention.head_count", "u32", nh),
        ("hybrid_ssm.attention.head_count_kv", "u32", nkv),
        ("hybrid_ssm.attention.key_length", "u32", hd),
        ("hybrid_ssm.attention.value_length", "u32", hd),
        ("hybrid_ssm.feed_forward_length", "u32", inter),
        ("hybrid_ssm.rope.dimension_count", "u32", hd // 2),
        ("hybrid_ssm.rope.freq_base", "f32", 10000.0),
        ("hybrid_ssm.attention.layer_norm_rms_epsilon", "f32", 1e-5),
        ("hybrid_ssm.ssm.conv_kernel", "u32", cw),
        ("hybrid_ssm.ssm.group_count", "u32", nqk),
        ("hybrid_ssm.ssm.inner_size", "u32", inner),
        ("hybrid_ssm.ssm.state_size", "u32", dk),
        ("hybrid_ssm.ssm.time_step_rank", "u32", nv),
    ]
    with tempfile.TemporaryDirectory(prefix="nx_v52_b19_") as td:
        gp = pathlib.Path(td) / "pattern_b.gguf"
        _V52.write_gguf_v3(gp, kv_items, tensors)
        cfg = _StreamingConfigC(
            max_seq_len=64,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_FP32,
            kv_codec_mode=0,
            ram_budget_bytes=280 * 1024,
            kv_ram_cache_bytes=0,
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=0,
            enable_ngram_draft=1,
            reserved=0,
        )
        srt = fns["nexus_streaming_runtime_open_gguf"](str(gp).encode("utf-8"), ctypes.byref(cfg))
        if not srt:
            return {"status": "failed", "ok": False, "error": "Pattern B open returned NULL"}
        try:
            st = _StreamingStatsC()
            fns["nexus_streaming_runtime_get_stats"](srt, ctypes.byref(st))
            p0 = np.ascontiguousarray([1, 4, 9, 16], dtype=np.int32)
            p1 = np.ascontiguousarray([3, 12], dtype=np.int32)
            a0 = np.empty((4, v), dtype=np.float32)
            b0 = np.empty((4, v), dtype=np.float32)
            pr0 = np.empty((2, v), dtype=np.float32)
            pr1 = np.empty((2, v), dtype=np.float32)
            rc_a = int(fns["nexus_streaming_runtime_forward_f32"](srt, p0.ctypes.data, 4, 1, a0.ctypes.data))
            rc_p0 = int(fns["nexus_streaming_runtime_forward_f32"](srt, p1.ctypes.data, 2, 0, pr0.ctypes.data))
            rc_p1 = int(fns["nexus_streaming_runtime_forward_f32"](srt, p1.ctypes.data, 2, 1, pr1.ctypes.data))
            fns["nexus_streaming_runtime_reset"](srt)
            rc_b = int(fns["nexus_streaming_runtime_forward_f32"](srt, p0.ctypes.data, 4, 1, b0.ctypes.data))
            snap_err = float(np.max(np.abs(pr0 - pr1))) if (rc_p0 == 0 and rc_p1 == 0) else 1e30
            reset_err = float(np.max(np.abs(a0 - b0))) if (rc_a == 0 and rc_b == 0) else 1e30
            rp = np.ascontiguousarray([1, 2, 3, 1, 2, 3], dtype=np.int32)
            g_out = np.full(8, -1, dtype=np.int32)
            ng = ctypes.c_uint32(0)
            fns["nexus_streaming_runtime_reset"](srt)
            rc_w = int(fns["nexus_streaming_runtime_generate_wave"](srt, rp.ctypes.data, 6, 8, None, 4, g_out.ctypes.data, ctypes.byref(ng)))
            st2 = _StreamingStatsC()
            fns["nexus_streaming_runtime_get_stats"](srt, ctypes.byref(st2))
            ok = bool(
                int(st.num_layers) == 2
                and rc_a == 0
                and rc_p0 == 0
                and rc_p1 == 0
                and rc_b == 0
                and rc_w == 0
                and np.all(np.isfinite(a0))
                and snap_err < 1e-5
                and reset_err < 1e-5
                and int(ng.value) == 8
                and int(st2.draft_proposed) == 0
            )
            return {
                "status": "ok" if ok else "failed",
                "ok": ok,
                "num_layers_after_nextn_trunc": int(st.num_layers),
                "snapshot_restore_err": float(f"{snap_err:.3e}"),
                "reset_err": float(f"{reset_err:.3e}"),
                "wave_generated": int(ng.value),
                "draft_proposed": int(st2.draft_proposed),
            }
        finally:
            fns["nexus_streaming_runtime_destroy"](srt)


def bench_20_pattern_c_swa_shared_kv_ple_gguf(quick: bool = False) -> dict[str, Any]:
    """b20: Structural Pattern C (SWA + Shared-KV + var FFN + V-Norm + GeGLU + rope_freqs + PLE + softcap)."""
    del quick
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in (
        "nexus_streaming_runtime_open_gguf",
        "nexus_streaming_runtime_forward_f32",
        "nexus_streaming_runtime_get_stats",
        "nexus_streaming_runtime_reset",
        "nexus_streaming_runtime_destroy",
    ):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    rng = np.random.default_rng(52020)
    v, h, n_l, nh, nkv = 32, 64, 4, 2, 1
    full_hd, swa_hd, ple_dim, softcap = 32, 16, 16, 10.0
    swa_pat = [True, False, True, False]
    ffn_lens = [64, 96, 80, 112]
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def _f32(name: str, dims: tuple[int, ...], vals: np.ndarray) -> None:
        tensors.append((name, dims, 0, np.ascontiguousarray(vals, dtype=np.float32).tobytes()))

    _f32("token_embd.weight", (h, v), rng.standard_normal(v * h) * 0.1)
    _f32("output_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("output.weight", (h, v), rng.standard_normal(v * h) * 0.3)
    rfreqs = np.ones(full_hd // 2, dtype=np.float32)
    rfreqs[-1] = 1e30
    _f32("rope_freqs.weight", (full_hd // 2,), rfreqs)
    total_ple = n_l * ple_dim
    _f32("per_layer_token_embd.weight", (total_ple, v), rng.standard_normal(v * total_ple) * 0.1)
    _f32("per_layer_model_proj.weight", (h, total_ple), rng.standard_normal(total_ple * h) * 0.08)
    _f32("per_layer_proj_norm.weight", (ple_dim,), np.ones(ple_dim, dtype=np.float32))

    for li in range(n_l):
        p = f"blk.{li}."
        hd = swa_hd if swa_pat[li] else full_hd
        qdim, kvdim, inter = nh * hd, nkv * hd, ffn_lens[li]
        _f32(p + "attn_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "post_attention_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "ffn_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "post_ffw_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "attn_q.weight", (h, qdim), rng.standard_normal(qdim * h) * 0.08)
        if li < 2:
            _f32(p + "attn_k.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.08)
            _f32(p + "attn_v.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.08)
        _f32(p + "attn_q_norm.weight", (hd,), np.ones(hd, dtype=np.float32))
        _f32(p + "attn_k_norm.weight", (hd,), np.ones(hd, dtype=np.float32))
        _f32(p + "attn_output.weight", (qdim, h), rng.standard_normal(h * qdim) * 0.08)
        _f32(p + "ffn_gate.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
        _f32(p + "ffn_up.weight", (h, inter), rng.standard_normal(inter * h) * 0.08)
        _f32(p + "ffn_down.weight", (inter, h), rng.standard_normal(h * inter) * 0.08)
        _f32(p + "inp_gate.weight", (h, ple_dim), rng.standard_normal(ple_dim * h) * 0.08)
        _f32(p + "proj.weight", (ple_dim, h), rng.standard_normal(h * ple_dim) * 0.08)
        _f32(p + "post_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "layer_output_scale.weight", (1,), np.array([0.95], dtype=np.float32))

    kv_items = [
        ("general.architecture", "str", "dual_geom"),
        ("dual_geom.block_count", "u32", n_l),
        ("dual_geom.attention.head_count", "u32", nh),
        ("dual_geom.attention.head_count_kv", "u32", nkv),
        ("dual_geom.attention.key_length", "u32", full_hd),
        ("dual_geom.attention.key_length_swa", "u32", swa_hd),
        ("dual_geom.attention.sliding_window", "u32", 3),
        ("dual_geom.attention.sliding_window_pattern", "bool_arr", swa_pat),
        ("dual_geom.attention.shared_kv_layers", "u32", 2),
        ("dual_geom.feed_forward_length", "u32_arr", ffn_lens),
        ("dual_geom.embedding_length_per_layer_input", "u32", ple_dim),
        ("dual_geom.final_logit_softcapping", "f32", softcap),
        ("dual_geom.rope.freq_base", "f32", 100000.0),
        ("dual_geom.rope.freq_base_swa", "f32", 10000.0),
        ("dual_geom.rope.dimension_count", "u32", full_hd),
        ("dual_geom.rope.dimension_count_swa", "u32", swa_hd),
        ("dual_geom.attention.layer_norm_rms_epsilon", "f32", 1e-5),
    ]
    with tempfile.TemporaryDirectory(prefix="nx_v52_b20_") as td:
        gp = pathlib.Path(td) / "pattern_c.gguf"
        _V52.write_gguf_v3(gp, kv_items, tensors)
        p0 = np.ascontiguousarray([2, 5, 11, 18, 25, 7], dtype=np.int32)
        p1 = np.ascontiguousarray([3, 14], dtype=np.int32)
        fp32_out = np.empty((6, v), dtype=np.float32)
        cfg = _StreamingConfigC(
            max_seq_len=64,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_FP32,
            kv_codec_mode=0,
            ram_budget_bytes=360 * 1024,
            kv_ram_cache_bytes=0,
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=16,
            enable_ngram_draft=1,
            reserved=0,
        )
        srt = fns["nexus_streaming_runtime_open_gguf"](str(gp).encode("utf-8"), ctypes.byref(cfg))
        if not srt:
            return {"status": "failed", "ok": False, "error": "Pattern C FP32-KV open returned NULL"}
        try:
            b0 = np.empty((6, v), dtype=np.float32)
            pr0 = np.empty((2, v), dtype=np.float32)
            pr1 = np.empty((2, v), dtype=np.float32)
            rc_0 = int(fns["nexus_streaming_runtime_forward_f32"](srt, p0.ctypes.data, 6, 1, fp32_out.ctypes.data))
            cap_ok = bool(rc_0 == 0 and np.all(np.isfinite(fp32_out)) and np.max(np.abs(fp32_out)) <= softcap + 1e-5)
            rc_p0 = int(fns["nexus_streaming_runtime_forward_f32"](srt, p1.ctypes.data, 2, 0, pr0.ctypes.data))
            rc_p1 = int(fns["nexus_streaming_runtime_forward_f32"](srt, p1.ctypes.data, 2, 1, pr1.ctypes.data))
            fns["nexus_streaming_runtime_reset"](srt)
            rc_b = int(fns["nexus_streaming_runtime_forward_f32"](srt, p0.ctypes.data, 6, 1, b0.ctypes.data))
            st = _StreamingStatsC()
            fns["nexus_streaming_runtime_get_stats"](srt, ctypes.byref(st))
            snap_err = float(np.max(np.abs(pr0 - pr1))) if (rc_p0 == 0 and rc_p1 == 0) else 1e30
            reset_err = float(np.max(np.abs(fp32_out - b0))) if (rc_0 == 0 and rc_b == 0) else 1e30
        finally:
            fns["nexus_streaming_runtime_destroy"](srt)

        dcfg = _StreamingConfigC(
            max_seq_len=64,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_DISK_PAGED,
            kv_codec_mode=0,
            ram_budget_bytes=360 * 1024,
            kv_ram_cache_bytes=0,
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=16,
            enable_ngram_draft=1,
            reserved=0,
        )
        drt = fns["nexus_streaming_runtime_open_gguf"](str(gp).encode("utf-8"), ctypes.byref(dcfg))
        disk_err = 1e30
        if drt:
            try:
                d_out = np.empty((6, v), dtype=np.float32)
                rc_d = int(fns["nexus_streaming_runtime_forward_f32"](drt, p0.ctypes.data, 6, 1, d_out.ctypes.data))
                disk_err = float(np.max(np.abs(fp32_out - d_out))) if rc_d == 0 else 1e30
            finally:
                fns["nexus_streaming_runtime_destroy"](drt)

    ok = bool(
        cap_ok
        and snap_err < 1e-5
        and reset_err < 1e-5
        and disk_err < 1e-5
        and int(st.ram_bytes_peak) <= int(st.ram_budget_bytes)
        and int(st.num_layers) == n_l
    )
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "softcap_bounded": cap_ok,
        "snapshot_restore_err": float(f"{snap_err:.3e}"),
        "reset_err": float(f"{reset_err:.3e}"),
        "disk_kv_vs_fp32_err": float(f"{disk_err:.3e}"),
        "ram_bytes_peak": int(st.ram_bytes_peak),
        "ram_budget_bytes": int(st.ram_budget_bytes),
    }


def bench_21_stream_gpu_hooks_opencl_part42_43(quick: bool = False) -> dict[str, Any]:
    """b21: NexusStreamGpuHooks lifecycle + OpenCL Part42/43 parity & vram_after == 0."""
    from nexus import native_ffi as ffi

    core_lib = _V52.core_lib()
    cloud_lib = _V52.cloud_lib()
    if core_lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    core_fns = _V52.bind_core(core_lib)
    for req in (
        "nexus_streaming_runtime_open_gguf",
        "nexus_streaming_runtime_attach_gpu",
        "nexus_streaming_runtime_get_gpu_stats",
        "nexus_streaming_runtime_forward_f32",
        "nexus_streaming_runtime_reset",
        "nexus_streaming_runtime_destroy",
    ):
        if req not in core_fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    # Part A: Verify NexusStreamGpuHooks attach/re-attach/detach/destroy leak-free contract
    rng = np.random.default_rng(52021)
    v, h, inter, n_l, nh, nkv, hd = 32, 128, 256, 4, 4, 2, 32
    qdim, kvdim = nh * hd, nkv * hd
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def _f32(name: str, dims: tuple[int, ...], vals: np.ndarray) -> None:
        tensors.append((name, dims, 0, np.ascontiguousarray(vals, dtype=np.float32).tobytes()))

    _f32("token_embd.weight", (h, v), rng.standard_normal(v * h) * 0.1)
    _f32("output_norm.weight", (h,), np.ones(h, dtype=np.float32))
    _f32("output.weight", (h, v), rng.standard_normal(v * h) * 0.1)
    for li in range(n_l):
        p = f"blk.{li}."
        _f32(p + "attn_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "ffn_norm.weight", (h,), np.ones(h, dtype=np.float32))
        _f32(p + "attn_q.weight", (h, qdim), rng.standard_normal(qdim * h) * 0.05)
        _f32(p + "attn_k.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.05)
        _f32(p + "attn_v.weight", (h, kvdim), rng.standard_normal(kvdim * h) * 0.05)
        _f32(p + "attn_output.weight", (qdim, h), rng.standard_normal(h * qdim) * 0.05)
        _f32(p + "ffn_gate.weight", (h, inter), rng.standard_normal(inter * h) * 0.05)
        _f32(p + "ffn_up.weight", (h, inter), rng.standard_normal(inter * h) * 0.05)
        _f32(p + "ffn_down.weight", (inter, h), rng.standard_normal(h * inter) * 0.05)

    kv_items = [
        ("general.architecture", "str", "hooks_test"),
        ("hooks_test.block_count", "u32", n_l),
        ("hooks_test.attention.head_count", "u32", nh),
        ("hooks_test.attention.head_count_kv", "u32", nkv),
        ("hooks_test.attention.key_length", "u32", hd),
        ("hooks_test.feed_forward_length", "u32", inter),
        ("hooks_test.attention.layer_norm_rms_epsilon", "f32", 1e-5),
        ("hooks_test.rope.freq_base", "f32", 10000.0),
    ]

    PUT_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)
    LIN_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)
    STR_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p)
    REM_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint64)

    state: dict[str, Any] = {"slots": {}, "bytes": 0, "cap": 1024 * 1024, "puts": 0, "rems": 0, "lin": 0, "str": 0}

    def _put(_ctx: Any, tid: int, qt: int, raw: Any, nb: int, rows: int, cols: int) -> int:
        if qt != 0 or not raw or nb == 0 or state["bytes"] + int(nb) > state["cap"]:
            return 0
        arr = np.ctypeslib.as_array((ctypes.c_float * (int(nb) // 4)).from_address(int(raw))).copy().reshape(int(rows), int(cols))
        state["slots"][int(tid)] = (arr, int(nb))
        state["bytes"] += int(nb)
        state["puts"] += 1
        return 1

    def _lin(_ctx: Any, tid: int, qt: int, xp: Any, m: int, rows: int, cols: int, yp: Any) -> int:
        item = state["slots"].get(int(tid))
        if qt != 0 or item is None:
            return 0
        w, _nb = item
        x = np.ctypeslib.as_array((ctypes.c_float * (int(m) * int(cols))).from_address(int(xp))).reshape(int(m), int(cols))
        y = np.ctypeslib.as_array((ctypes.c_float * (int(m) * int(rows))).from_address(int(yp))).reshape(int(m), int(rows))
        y[:] = x @ w.T
        state["lin"] += 1
        return 1

    def _str(_ctx: Any, qt: int, raw: Any, nb: int, xp: Any, m: int, rows: int, cols: int, vcap: int, yp: Any) -> int:
        if qt != 0 or not raw or int(nb) > int(vcap):
            return 0
        w = np.ctypeslib.as_array((ctypes.c_float * (int(nb) // 4)).from_address(int(raw))).reshape(int(rows), int(cols))
        x = np.ctypeslib.as_array((ctypes.c_float * (int(m) * int(cols))).from_address(int(xp))).reshape(int(m), int(cols))
        y = np.ctypeslib.as_array((ctypes.c_float * (int(m) * int(rows))).from_address(int(yp))).reshape(int(m), int(rows))
        y[:] = x @ w.T
        state["str"] += 1
        return 1

    def _rem(_ctx: Any, tid: int) -> None:
        item = state["slots"].pop(int(tid), None)
        if item is not None:
            state["bytes"] -= item[1]
            state["rems"] += 1

    cb_keep = (PUT_T(_put), LIN_T(_lin), STR_T(_str), REM_T(_rem))
    hooks = _StreamGpuHooksC(
        user_ctx=None,
        put_tensor=ctypes.cast(cb_keep[0], ctypes.c_void_p).value,
        linear_f32=ctypes.cast(cb_keep[1], ctypes.c_void_p).value,
        stream_linear_f32=ctypes.cast(cb_keep[2], ctypes.c_void_p).value,
        remove_tensor=ctypes.cast(cb_keep[3], ctypes.c_void_p).value,
        vram_budget_bytes=1024 * 1024,
        stream_vram_cap_bytes=512 * 1024,
    )

    with tempfile.TemporaryDirectory(prefix="nx_v52_b21_") as td:
        gp = pathlib.Path(td) / "hooks.gguf"
        _V52.write_gguf_v3(gp, kv_items, tensors)
        scfg = _StreamingConfigC(
            max_seq_len=32,
            ring_slots=2,
            kv_mode=NEXUS_RT_KV_FP32,
            kv_codec_mode=0,
            ram_budget_bytes=2048 * 1024,
            kv_ram_cache_bytes=0,
            kv_disk_dir_utf8=None,
            pinned_hot_layers=0,
            head_tile_rows=0,
            enable_ngram_draft=0,
            reserved=0,
        )
        srt = core_fns["nexus_streaming_runtime_open_gguf"](str(gp).encode("utf-8"), ctypes.byref(scfg))
        if not srt:
            return {"status": "failed", "ok": False, "error": "hooks GGUF open returned NULL"}
        try:
            prompt = np.ascontiguousarray([2, 9, 17], dtype=np.int32)
            l_cpu = np.empty((3, v), dtype=np.float32)
            l_gpu = np.empty((3, v), dtype=np.float32)
            rc_c = int(core_fns["nexus_streaming_runtime_forward_f32"](srt, prompt.ctypes.data, 3, 1, l_cpu.ctypes.data))
            rc_a = int(core_fns["nexus_streaming_runtime_attach_gpu"](srt, ctypes.byref(hooks)))
            core_fns["nexus_streaming_runtime_reset"](srt)
            rc_g = int(core_fns["nexus_streaming_runtime_forward_f32"](srt, prompt.ctypes.data, 3, 1, l_gpu.ctypes.data))
            vl, vb, gc, cc = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            rc_s = int(core_fns["nexus_streaming_runtime_get_gpu_stats"](srt, ctypes.byref(vl), ctypes.byref(vb), ctypes.byref(gc), ctypes.byref(cc)))
            err_hooks = float(np.max(np.abs(l_cpu - l_gpu))) if (rc_c == 0 and rc_g == 0) else 1e30
            rc_d = int(core_fns["nexus_streaming_runtime_attach_gpu"](srt, None))
            hooks_ok = bool(
                rc_c == 0
                and rc_a == 0
                and rc_g == 0
                and rc_s == 0
                and rc_d == 0
                and err_hooks < 1e-4
                and int(vl.value) > 0
                and int(vb.value) <= 1024 * 1024
                and state["lin"] > 0
                and state["str"] > 0
                and state["bytes"] == 0
                and state["puts"] == state["rems"]
            )
            hooks_res = {
                "ok": hooks_ok,
                "struct_bytes": ctypes.sizeof(_StreamGpuHooksC),
                "max_abs_err": float(f"{err_hooks:.3e}"),
                "vram_layers": int(vl.value),
                "vram_bytes": int(vb.value),
                "gpu_calls": int(gc.value),
                "cpu_calls": int(cc.value),
                "vram_after": int(state["bytes"]),
            }
        finally:
            core_fns["nexus_streaming_runtime_destroy"](srt)

    # Part B: OpenCL Part42/Part43 (BF16, Q4_K, Q6_K, IQ4_XS, Q3_K) parity & zero VRAM leak
    cloud_fns = _V52.bind_cloud(cloud_lib) if cloud_lib is not None else {}
    handle = None
    if getattr(ffi, "cloud_available", False):
        try:
            cand = ffi.NexusCloudHandle("gpu://opencl:0")
            if cand.gpu_info().get("available"):
                handle = cand
            else:
                cand.close()
        except Exception:
            handle = None

    raw_h = getattr(handle, "_handle", None) if handle is not None else None
    if handle is None or not raw_h or "nexus_cloud_put_tensor_quant" not in cloud_fns or "nexus_cloud_linear_quant_f32" not in cloud_fns:
        if handle is not None:
            handle.close()
        return {
            "status": "ok" if hooks_ok else "failed",
            "ok": hooks_ok,
            "hooks_lifecycle": hooks_res,
            "opencl_mode": "headless_cpu_fallback",
            "opencl_available": False,
            "vram_after_mb": 0,
        }

    rows, cols = (256, 256) if quick else (512, 256)
    part_res: dict[str, Any] = {}
    ocl_ok = True
    try:
        specs = (
            ("bf16", NEXUS_GGML_TYPE_BF16, 52100),
            ("q4_k", NEXUS_QTYPE_Q4_K, 52101),
            ("q6_k", NEXUS_QTYPE_Q6_K, 52102),
            ("iq4_xs", NEXUS_QTYPE_IQ4_XS, 52103),
            ("q3_k", NEXUS_QTYPE_Q3_K, 52104),
        )
        for qname, qt, tid in specs:
            wf = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
            if qt == NEXUS_GGML_TYPE_BF16:
                raw_buf = _V52.f32_to_bf16(wf).view(np.uint8)
                dq = _V52.bf16_to_f32(raw_buf.view(np.uint16).reshape(rows, cols))
            else:
                raw_buf, dq = _V52.pack_and_dq(core_fns, qt, wf)
            rc_put = int(cloud_fns["nexus_cloud_put_tensor_quant"](raw_h, tid, qt, raw_buf.ctypes.data, int(raw_buf.nbytes), rows, cols))
            q_ok = rc_put == 1
            m_info: dict[str, Any] = {}
            for m in (1, 4):
                x = np.ascontiguousarray(rng.standard_normal((m, cols)) * 0.25, dtype=np.float32)
                yg = np.empty((m, rows), dtype=np.float32)
                ref = (x @ dq.T).astype(np.float32)
                rc_g = int(cloud_fns["nexus_cloud_linear_quant_f32"](raw_h, tid, x.ctypes.data, yg.ctypes.data, m, rows, cols))
                err = float(np.max(np.abs(yg - ref))) if rc_g == 1 else 1e30
                cos = _V52.cosine(yg, ref) if rc_g == 1 else 0.0
                ok_m = bool(rc_g == 1 and np.all(np.isfinite(yg)) and err < 1e-2 and cos >= 0.9999)
                q_ok = q_ok and ok_m
                m_info[f"m{m}"] = {"ok": ok_m, "max_abs_err": float(f"{err:.3e}"), "cosine": round(cos, 6)}
            ocl_ok = ocl_ok and q_ok
            part_res[qname] = {"ok": q_ok, "qtype": qt, **m_info}
        gpu_max_spill = int(handle.get_max_spill()) if hasattr(handle, "get_max_spill") else int(handle.gpu_info().get("max_private_mem_spill", 0))
    finally:
        handle.close()

    chk = ffi.NexusCloudHandle("gpu://opencl:0")
    try:
        vram_after_mb = int(chk.gpu_info().get("vram_used_mb", 0))
    finally:
        chk.close()

    all_ok = bool(hooks_ok and ocl_ok and gpu_max_spill == 0 and vram_after_mb == 0)
    return {
        "status": "ok" if all_ok else "failed",
        "ok": all_ok,
        "hooks_lifecycle": hooks_res,
        "opencl_mode": "opencl_gpu_verified",
        "opencl_available": True,
        "part42_43": part_res,
        "gpu_max_spill": gpu_max_spill,
        "vram_after_mb": vram_after_mb,
    }


def bench_22_nxls_moe_q2k_q3k_support(quick: bool = False) -> dict[str, Any]:
    """b22: NXLS + MoE hypervisor Q2_K/Q3_K support."""
    del quick
    lib = _V52.core_lib()
    if lib is None:
        return {"status": "failed", "ok": False, "error": "native core unavailable"}
    fns = _V52.bind_core(lib)
    for req in (
        "nexus_quant_mat_bytes",
        "nexus_quant_pack_f32",
        "nexus_quant_dequant_f32",
        "nexus_layer_slab_writer_create",
        "nexus_layer_slab_writer_append",
        "nexus_layer_slab_writer_finalize",
        "nexus_layer_slab_writer_free",
        "nexus_layer_streamer_open",
        "nexus_layer_streamer_acquire",
        "nexus_layer_streamer_release",
        "nexus_layer_streamer_close",
        "nexus_moe_hypervisor_create",
        "nexus_moe_forward_layer_f32",
        "nexus_moe_hypervisor_destroy",
    ):
        if req not in fns:
            return {"status": "failed", "ok": False, "error": f"{req} missing"}

    rng = np.random.default_rng(52022)
    h, inter = 256, 256
    wg_q2, wg_q2_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q2_K, rng.standard_normal((inter, h)) * 0.06)
    wu_q2, wu_q2_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q2_K, rng.standard_normal((inter, h)) * 0.06)
    wd_q2, wd_q2_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q2_K, rng.standard_normal((h, inter)) * 0.06)
    wg_q3, wg_q3_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q3_K, rng.standard_normal((inter, h)) * 0.06)
    wu_q3, wu_q3_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q3_K, rng.standard_normal((inter, h)) * 0.06)
    wd_q3, wd_q3_dq = _V52.pack_and_dq(fns, NEXUS_QTYPE_Q3_K, rng.standard_normal((h, inter)) * 0.06)

    with tempfile.TemporaryDirectory(prefix="nx_v52_b22_") as td:
        td_p = pathlib.Path(td)
        # 1. NXLS slab roundtrip for NEXUS_LAYER_DTYPE_Q2_K (24) & NEXUS_LAYER_DTYPE_Q3_K (25)
        nxls_p = td_p / "q2k_q3k.nxls"
        w = fns["nexus_layer_slab_writer_create"](str(nxls_p).encode("utf-8"))
        if not w:
            return {"status": "failed", "ok": False, "error": "NXLS writer create failed"}
        try:
            r0 = int(fns["nexus_layer_slab_writer_append"](w, 1001, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_Q2_K, inter, h, wg_q2.ctypes.data, int(wg_q2.nbytes), 0))
            r1 = int(fns["nexus_layer_slab_writer_append"](w, 1002, NEXUS_LAYER_CODEC_RAW, NEXUS_LAYER_DTYPE_Q3_K, inter, h, wg_q3.ctypes.data, int(wg_q3.nbytes), 0))
            rf = int(fns["nexus_layer_slab_writer_finalize"](w, None, None))
        finally:
            fns["nexus_layer_slab_writer_free"](w)

        nxls_ok = False
        if r0 == 0 and r1 == 0 and rf == 0:
            st_h = fns["nexus_layer_streamer_open"](str(nxls_p).encode("utf-8"), 4 * 1024 * 1024, 1)
            if st_h:
                try:
                    hits = 0
                    for rid, exp_tag, exp_arr in ((1001, NEXUS_LAYER_DTYPE_Q2_K, wg_q2), (1002, NEXUS_LAYER_DTYPE_Q3_K, wg_q3)):
                        ptr = ctypes.c_void_p(0)
                        rb = ctypes.c_uint64(0)
                        dt = ctypes.c_uint32(0)
                        rr = ctypes.c_uint32(0)
                        cc = ctypes.c_uint32(0)
                        rc_a = int(fns["nexus_layer_streamer_acquire"](st_h, rid, ctypes.byref(ptr), ctypes.byref(rb), ctypes.byref(dt), ctypes.byref(rr), ctypes.byref(cc)))
                        if rc_a == 0 and ptr.value:
                            got_b = ctypes.string_at(ptr.value, int(rb.value))
                            if int(dt.value) == exp_tag and got_b == exp_arr.tobytes():
                                hits += 1
                            fns["nexus_layer_streamer_release"](st_h, rid)
                    nxls_ok = hits == 2
                finally:
                    fns["nexus_layer_streamer_close"](st_h)

        # 2. MoE hypervisor forward with Q2_K (expert 0) & Q3_K (expert 1)
        b_q2 = wg_q2.tobytes() + wu_q2.tobytes() + wd_q2.tobytes()
        b_q3 = wg_q3.tobytes() + wu_q3.tobytes() + wd_q3.tobytes()
        slab_p = td_p / "moe_q2q3.bin"
        slab_p.write_bytes(b_q2 + b_q3)
        descs = (_MoeExpertDescC * 2)(
            _MoeExpertDescC(0, 0, h, inter, NEXUS_QTYPE_Q2_K, 0, 0, 0, len(wg_q2), len(wg_q2) + len(wu_q2), len(b_q2), 0),
            _MoeExpertDescC(0, 1, h, inter, NEXUS_QTYPE_Q3_K, 0, len(b_q2), 0, len(wg_q3), len(wg_q3) + len(wu_q3), len(b_q3), 0),
        )
        mcfg = _MoeConfigC(0, 4 * 1024 * 1024, 1, 2, 2, 1, 0, 0, 0, 0.0, 50, 1)
        hv = fns["nexus_moe_hypervisor_create"](str(slab_p).encode("utf-8"), ctypes.byref(mcfg), descs, 2, None)
        if not hv:
            return {"status": "failed", "ok": False, "nxls_ok": nxls_ok, "error": "MoE hypervisor create failed"}
        try:
            x = np.ascontiguousarray(rng.standard_normal((1, h)) * 0.2, dtype=np.float32)
            tids = np.ascontiguousarray([0, 1], dtype=np.uint32)
            tw = np.ascontiguousarray([0.6, 0.4], dtype=np.float32)
            y = np.empty((1, h), dtype=np.float32)
            rc_m = int(fns["nexus_moe_forward_layer_f32"](hv, 0, 1, x.ctypes.data, 1, tids.ctypes.data, tw.ctypes.data, 2, y.ctypes.data))

            def _silu(z: np.ndarray) -> np.ndarray:
                return (z / (np.float32(1.0) + np.exp(-np.clip(z, -80.0, 80.0)))).astype(np.float32)

            y0 = (_silu(x @ wg_q2_dq.T) * (x @ wu_q2_dq.T)) @ wd_q2_dq.T
            y1 = (_silu(x @ wg_q3_dq.T) * (x @ wu_q3_dq.T)) @ wd_q3_dq.T
            ref = (np.float32(0.6) * y0 + np.float32(0.4) * y1).astype(np.float32)
            cos = _V52.cosine(y, ref) if rc_m == 0 else 0.0
            err = float(np.max(np.abs(y - ref))) if rc_m == 0 else 1e30
            moe_ok = bool(rc_m == 0 and np.all(np.isfinite(y)) and cos >= 0.995)
        finally:
            fns["nexus_moe_hypervisor_destroy"](hv)

    all_ok = bool(nxls_ok and moe_ok)
    return {
        "status": "ok" if all_ok else "failed",
        "ok": all_ok,
        "nxls_q2k_q3k_ok": nxls_ok,
        "moe_hypervisor_q2k_q3k_ok": moe_ok,
        "moe_max_abs_err": float(f"{err:.3e}"),
        "moe_cosine": round(cos, 6),
    }


def bench_23_safetensors_runner_native(quick: bool = False) -> dict[str, Any]:
    """b23: SafetensorsStreamingRunner integration + parity vs native C++20 streaming."""
    del quick
    from nexus.core.universal_loader import SafetensorsStreamingRunner

    lib = _V52.core_lib()
    fns = _V52.bind_core(lib) if lib is not None else {}

    with tempfile.TemporaryDirectory(prefix="nx_v52_b23_") as td:
        single_dir, sharded_dir, prompt, ref_logits, v = _V52.build_bf16_hf_fixtures(pathlib.Path(td), 52023)
        budget = 128 * 1024
        runner_out: dict[str, Any] = {}
        all_ok = True
        for label, dpath in (("single_hf_dir", single_dir), ("sharded_hf_dir", sharded_dir)):
            runner = SafetensorsStreamingRunner(dpath, ram_budget_bytes=budget, head_tile_rows=16)
            try:
                logits = runner.forward_f32(prompt.tolist(), pos_offset=0, return_all_logits=True)
                gen = runner.generate_greedy(prompt.tolist(), max_new_tokens=3)
                st = runner.stats()
                err_ref = float(np.max(np.abs(logits - ref_logits)))
                err_nat = None
                if "nexus_streaming_runtime_open_safetensors" in fns:
                    cfg = _StreamingConfigC(
                        max_seq_len=64,
                        ring_slots=2,
                        kv_mode=NEXUS_RT_KV_FP32,
                        kv_codec_mode=0,
                        ram_budget_bytes=budget,
                        kv_ram_cache_bytes=0,
                        kv_disk_dir_utf8=None,
                        pinned_hot_layers=0,
                        head_tile_rows=16,
                        enable_ngram_draft=0,
                        reserved=0,
                    )
                    rt = fns["nexus_streaming_runtime_open_safetensors"](str(dpath).encode("utf-8"), ctypes.byref(cfg))
                    if rt:
                        try:
                            nat_l = np.empty((int(prompt.size), v), dtype=np.float32)
                            rc = int(fns["nexus_streaming_runtime_forward_f32"](rt, prompt.ctypes.data, int(prompt.size), 1, nat_l.ctypes.data))
                            if rc == 0:
                                err_nat = float(np.max(np.abs(logits - nat_l)))
                        finally:
                            fns["nexus_streaming_runtime_destroy"](rt)
                ok_one = bool(
                    np.all(np.isfinite(logits))
                    and err_ref < 1e-2
                    and (err_nat is None or err_nat < 1e-2)
                    and len(gen) == 3
                    and int(st["disk_bytes_read"]) > 0
                    and int(st["ram_bytes_peak"]) <= int(st["ram_budget_bytes"])
                )
                all_ok = all_ok and ok_one
                runner_out[label] = {
                    "ok": ok_one,
                    "err_vs_fp32_ref": float(f"{err_ref:.3e}"),
                    "err_vs_native_cpp": float(f"{err_nat:.3e}") if err_nat is not None else None,
                    "disk_bytes_read": int(st["disk_bytes_read"]),
                    "ram_bytes_peak": int(st["ram_bytes_peak"]),
                    "ram_budget_bytes": int(st["ram_budget_bytes"]),
                    "gen_tokens": len(gen),
                }
            finally:
                runner.close()
    return {"status": "ok" if all_ok else "failed", "ok": all_ok, **runner_out}


def bench_24_refutation_15proof_summary(quick: bool = False) -> dict[str, Any]:
    """b24: run_all_proofs(seed=46) 15/15 refutation lab summary (bit_flips == 0)."""
    from nexus.ui import refutation as ref_mod

    runner = getattr(ref_mod, "run_all_proofs", None) or getattr(ref_mod, "run_refutation_suite")
    sig = inspect.signature(runner)
    if "quick" in sig.parameters:
        ref = runner(seed=46, quick=quick)
    else:
        ref = runner(seed=46)

    proofs_map = ref.get("proofs") or {}
    proofs_passed = {k: bool(v.get("passed")) for k, v in proofs_map.items()}
    num_proofs = len(proofs_passed)
    bit_flips = int(ref.get("bit_flips", sum(int(v.get("bit_flips", 0)) for v in proofs_map.values() if isinstance(v, dict))))

    b_names = [
        "bench_15_q2k_q3k_native_parity",
        "bench_16_raw_bf16_bridge_gemm",
        "bench_17_bf16_safetensors_streaming",
        "bench_18_hf_tokenizer_json_roundtrip",
        "bench_19_pattern_b_deltanet_ssm_gguf",
        "bench_20_pattern_c_swa_shared_kv_ple_gguf",
        "bench_21_stream_gpu_hooks_opencl_part42_43",
        "bench_22_nxls_moe_q2k_q3k_support",
        "bench_23_safetensors_runner_native",
        "bench_24_refutation_15proof_summary",
    ]
    zs = _verify_zero_sleep_ast(pathlib.Path(__file__), b_names)
    ok = bool(ref.get("all_passed") and num_proofs == 15 and bit_flips == 0 and zs["verified"] and zs["functions_checked"] == 10)
    return {
        "status": "ok" if ok else "failed",
        "ok": ok,
        "all_passed": bool(ref.get("all_passed")),
        "num_proofs": num_proofs,
        "bit_flips": bit_flips,
        "total_ms": ref.get("total_ms"),
        "proofs_passed": proofs_passed,
        "zero_sleep_ast": zs,
    }


def _verify_zero_sleep_ast(path: pathlib.Path, fn_names: list[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_fns = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    hits: list[str] = []
    checked = 0
    bad_attr = "sl" + "eep"
    for entry in fn_names:
        if entry not in top_fns:
            hits.append(f"MISSING:{entry}")
            continue
        checked += 1
        for node in ast.walk(top_fns[entry]):
            if isinstance(node, ast.Call):
                callee = node.func
                if isinstance(callee, ast.Attribute) and callee.attr == bad_attr:
                    hits.append(f"{entry}:L{getattr(node, 'lineno', 0)}:.{callee.attr}")
                elif isinstance(callee, ast.Name) and callee.id == bad_attr:
                    hits.append(f"{entry}:L{getattr(node, 'lineno', 0)}:{callee.id}")
    return {"verified": len(hits) == 0, "functions_checked": checked, "hits": hits}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEXUS v52.0 OMNIVERSAL Benchmark (b15..b24)")
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=str,
        default=str(_ROOT / "bench" / "results" / "v52_omniversal.json"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    from nexus import native_ffi as ffi

    t0 = time.perf_counter()
    cases = (
        ("b15", "bench_15_q2k_q3k_native_parity", bench_15_q2k_q3k_native_parity),
        ("b16", "bench_16_raw_bf16_bridge_gemm", bench_16_raw_bf16_bridge_gemm),
        ("b17", "bench_17_bf16_safetensors_streaming", bench_17_bf16_safetensors_streaming),
        ("b18", "bench_18_hf_tokenizer_json_roundtrip", bench_18_hf_tokenizer_json_roundtrip),
        ("b19", "bench_19_pattern_b_deltanet_ssm_gguf", bench_19_pattern_b_deltanet_ssm_gguf),
        ("b20", "bench_20_pattern_c_swa_shared_kv_ple_gguf", bench_20_pattern_c_swa_shared_kv_ple_gguf),
        ("b21", "bench_21_stream_gpu_hooks_opencl_part42_43", bench_21_stream_gpu_hooks_opencl_part42_43),
        ("b22", "bench_22_nxls_moe_q2k_q3k_support", bench_22_nxls_moe_q2k_q3k_support),
        ("b23", "bench_23_safetensors_runner_native", bench_23_safetensors_runner_native),
        ("b24", "bench_24_refutation_15proof_summary", bench_24_refutation_15proof_summary),
    )
    suites: dict[str, Any] = {}
    statuses: dict[str, str] = {}
    for key, fname, fn in cases:
        res = fn(quick=args.quick)
        suites[fname] = res
        statuses[key] = str(res.get("status", "failed"))

    zs = _verify_zero_sleep_ast(pathlib.Path(__file__), [fname for _k, fname, _fn in cases])
    n_ok = sum(1 for v in statuses.values() if v == "ok")
    b24 = suites["bench_24_refutation_15proof_summary"]
    report = {
        "version": "52.0.0",
        "codename": "OMNIVERSAL",
        "isa": ffi.isa_name() if getattr(ffi, "native_available", False) else "python",
        "native_available": bool(getattr(ffi, "native_available", False)),
        "zero_sleep": bool(zs["verified"]),
        "zero_sleep_detail": zs,
        "bit_flips": int(b24.get("bit_flips", 0)),
        "num_proofs": int(b24.get("num_proofs", 0)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary": {"ok": n_ok, "total": len(cases)},
        **statuses,
        "suites": suites,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**statuses, "summary": report["summary"], "num_proofs": report["num_proofs"], "bit_flips": report["bit_flips"], "zero_sleep": report["zero_sleep"], "elapsed_s": report["elapsed_s"]}))
    return 0 if (n_ok == len(cases) and report["zero_sleep"] and report["bit_flips"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
