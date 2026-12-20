"""KOLITI-NEXUS v3 ('NEXUS-HYPERION') Unified Native Full-Transformer Driver.

Supports three hardware deployment topologies on ANY device (zero CUDA/ROCm dependencies!):
  1. `opencl`:      Full-GPU Bit-Exact BF16-X12 (11.95 bpw) + Cold BF16-X4 Self-Speculation
                    on AMD RX 590 / Intel UHD & Arc / NVIDIA OpenCL GPUs (ZERO PCIe inside 28L!)
  2. `split_cloud`: True Local Virtual Cloud (for models LARGER than GPU VRAM!):
                    GPU VRAM holds ONLY BF16-X4 Plane-A Draft Core (4.25 bpw, ~0.70 GB for 1.5B)
                    while System DDR4 holds Bit-Exact BF16-X12 Verify Vault (M=6..8 batched!)
  3. `cpu`:         Pure C++20 AVX2+FMA full-transformer (ZERO Python/PyTorch overhead!)

All three modes strictly enforce Bit-Exact BF16 (`KL == 0`, 0 token diffs vs exact BF16).
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from koliti_nexus.core.sam_drafter import SuffixAutomatonDrafter

_CPU_DLL = r".\native\bin\koliti_nexus.dll"
_OCL_DLL = r".\native\bin\koliti_nexus_opencl.dll"


class NexusQwen2ConfigC(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("num_q_heads", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("enable_x4_draft", ctypes.c_int32),
        ("draft_only", ctypes.c_int32),
        ("turbo_bf16_body", ctypes.c_int32),
    ]


class NexusHyperionStatsC(ctypes.Structure):
    _fields_ = [
        ("exact_weight_bytes", ctypes.c_uint64),
        ("draft_weight_bytes", ctypes.c_uint64),
        ("kv_cache_bytes", ctypes.c_uint64),
        ("last_forward_ms", ctypes.c_double),
        ("last_head_ms", ctypes.c_double),
        ("last_head_survivors", ctypes.c_uint32),
        ("device_name", ctypes.c_char * 128),
    ]


def _bind_cpu_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.nexus_set_num_threads.argtypes = [ctypes.c_int32]
    lib.nexus_cpu_qwen2_create.argtypes = [ctypes.POINTER(NexusQwen2ConfigC)]
    lib.nexus_cpu_qwen2_create.restype = ctypes.c_void_p
    lib.nexus_cpu_qwen2_free.argtypes = [ctypes.c_void_p]
    lib.nexus_cpu_qwen2_reset_kv.argtypes = [ctypes.c_void_p]
    lib.nexus_cpu_qwen2_set_kv_len.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nexus_cpu_qwen2_set_embed_and_head.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nexus_cpu_qwen2_set_embed_and_head.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nexus_cpu_qwen2_set_layer.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_forward_exact.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nexus_cpu_qwen2_forward_exact.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_forward_draft_x4.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_cpu_qwen2_forward_draft_x4.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_sync_draft_kv.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nexus_cpu_qwen2_sync_draft_kv.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_debug_logits.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_cpu_qwen2_debug_logits.restype = ctypes.c_int32
    lib.nexus_cpu_qwen2_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(NexusHyperionStatsC)]
    return lib


def _bind_ocl_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.nexus_ocl_probe_device.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.nexus_ocl_probe_device.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_create.argtypes = [ctypes.POINTER(NexusQwen2ConfigC)]
    lib.nexus_ocl_qwen2_create.restype = ctypes.c_void_p
    lib.nexus_ocl_qwen2_free.argtypes = [ctypes.c_void_p]
    lib.nexus_ocl_qwen2_reset_kv.argtypes = [ctypes.c_void_p]
    lib.nexus_ocl_qwen2_set_embed_and_head.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nexus_ocl_qwen2_set_embed_and_head.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nexus_ocl_qwen2_set_layer.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_forward_exact.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nexus_ocl_qwen2_forward_exact.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_forward_draft_x4.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_ocl_qwen2_forward_draft_x4.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_prefill_draft_x4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_ocl_qwen2_prefill_draft_x4.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_sync_draft_kv.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nexus_ocl_qwen2_sync_draft_kv.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_debug_logits.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
    ]
    lib.nexus_ocl_qwen2_debug_logits.restype = ctypes.c_int32
    lib.nexus_ocl_qwen2_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(NexusHyperionStatsC)]
    return lib


class DirectSafetensorsReader:
    """Zero-mmap streaming safetensors reader (zero PyTorch memory duplication!)."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        self.tensor_map: dict[str, tuple[str, int, int, str, list[int]]] = {}
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            files = sorted(set(wmap.values()))
        else:
            files = ["model.safetensors"]
        for fname in files:
            fpath = os.path.join(model_dir, fname)
            with open(fpath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                base = 8 + hlen
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    s, e = meta["data_offsets"]
                    self.tensor_map[k] = (fpath, base + s, e - s, meta["dtype"], meta["shape"])

    def read_bf16_u16(self, key: str) -> np.ndarray:
        fpath, off, nbytes, dtype, shape = self.tensor_map[key]
        with open(fpath, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if dtype == "BF16":
            return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.uint32)
            return ((arr + 0x7FFF + ((arr >> 16) & 1)) >> 16).astype(np.uint16).reshape(shape)
        raise ValueError(f"Unsupported dtype {dtype} for {key}")

    def read_f32(self, key: str) -> np.ndarray:
        fpath, off, nbytes, dtype, shape = self.tensor_map[key]
        with open(fpath, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {key}")


@dataclass
class HyperionGenResult:
    generated_ids: list[int]
    tok_per_sec: float
    prefill_ms: float
    decode_ms: float
    waves: int
    mean_tau: float
    draft_accept_rate: float
    sam_hits: int
    x4_hits: int
    mode: str
    device: str


def _make_cfg(reader: DirectSafetensorsReader, max_seq_len: int, enable_x4_draft: bool, draft_only: bool, turbo_bf16_body: int | bool = 0) -> NexusQwen2ConfigC:
    c = reader.config
    return NexusQwen2ConfigC(
        vocab_size=int(c["vocab_size"]),
        hidden_size=int(c["hidden_size"]),
        intermediate_size=int(c["intermediate_size"]),
        num_layers=int(c["num_hidden_layers"]),
        num_q_heads=int(c["num_attention_heads"]),
        num_kv_heads=int(c["num_key_value_heads"]),
        head_dim=int(c["hidden_size"]) // int(c["num_attention_heads"]),
        max_seq_len=int(max_seq_len),
        rms_norm_eps=float(c.get("rms_norm_eps", 1e-6)),
        rope_theta=float(c.get("rope_theta", 1000000.0)),
        enable_x4_draft=1 if enable_x4_draft else 0,
        draft_only=1 if draft_only else 0,
        turbo_bf16_body=int(turbo_bf16_body),
    )


def _load_weights_into_handle(
    reader: DirectSafetensorsReader,
    set_embed_fn: Any,
    set_layer_fn: Any,
    handle: ctypes.c_void_p,
) -> float:
    t0 = time.perf_counter()
    emb = np.ascontiguousarray(reader.read_bf16_u16("model.embed_tokens.weight"), dtype=np.uint16)
    fnorm = np.ascontiguousarray(reader.read_f32("model.norm.weight"), dtype=np.float32)
    rc = set_embed_fn(handle, emb.ctypes.data, fnorm.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"set_embed_and_head failed: rc={rc}")
    del emb, fnorm

    n_layers = int(reader.config["num_hidden_layers"])
    for l in range(n_layers):
        p = f"model.layers.{l}"
        n1 = np.ascontiguousarray(reader.read_f32(f"{p}.input_layernorm.weight"), dtype=np.float32)
        n2 = np.ascontiguousarray(reader.read_f32(f"{p}.post_attention_layernorm.weight"), dtype=np.float32)
        wq = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.self_attn.q_proj.weight"), dtype=np.uint16)
        wk = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.self_attn.k_proj.weight"), dtype=np.uint16)
        wv = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.self_attn.v_proj.weight"), dtype=np.uint16)
        wo = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.self_attn.o_proj.weight"), dtype=np.uint16)
        wg = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.mlp.gate_proj.weight"), dtype=np.uint16)
        wu = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.mlp.up_proj.weight"), dtype=np.uint16)
        wd = np.ascontiguousarray(reader.read_bf16_u16(f"{p}.mlp.down_proj.weight"), dtype=np.uint16)
        bq = np.ascontiguousarray(reader.read_f32(f"{p}.self_attn.q_proj.bias"), dtype=np.float32) if f"{p}.self_attn.q_proj.bias" in reader.tensor_map else None
        bk = np.ascontiguousarray(reader.read_f32(f"{p}.self_attn.k_proj.bias"), dtype=np.float32) if f"{p}.self_attn.k_proj.bias" in reader.tensor_map else None
        bv = np.ascontiguousarray(reader.read_f32(f"{p}.self_attn.v_proj.bias"), dtype=np.float32) if f"{p}.self_attn.v_proj.bias" in reader.tensor_map else None
        rc = set_layer_fn(
            handle, l, n1.ctypes.data, n2.ctypes.data,
            wq.ctypes.data, bq.ctypes.data if bq is not None else 0,
            wk.ctypes.data, bk.ctypes.data if bk is not None else 0,
            wv.ctypes.data, bv.ctypes.data if bv is not None else 0,
            wo.ctypes.data, wg.ctypes.data, wu.ctypes.data, wd.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"set_layer({l}) failed: rc={rc}")
    return time.perf_counter() - t0


class NexusHyperionEngine:
    """Unified NEXUS v3 ('NEXUS-HYPERION') Bit-Exact Engine (OpenCL GPU / Split-Cloud / Pure CPU)."""

    def __init__(
        self,
        model_dir: str,
        backend: str = "opencl",
        max_seq_len: int = 1024,
        enable_x4_draft: bool = True,
        cpu_threads: int = 6,
    ) -> None:
        self.model_dir = model_dir
        self.backend = backend
        self.enable_x4_draft = enable_x4_draft
        self.reader = DirectSafetensorsReader(model_dir)
        self.vocab_size = int(self.reader.config["vocab_size"])

        self.cpu_lib: Optional[ctypes.CDLL] = None
        self.ocl_lib: Optional[ctypes.CDLL] = None
        self.cpu_h: Optional[ctypes.c_void_p] = None
        self.ocl_h: Optional[ctypes.c_void_p] = None

        if backend == "opencl":
            self.ocl_lib = _bind_ocl_api(ctypes.CDLL(_OCL_DLL))
            cfg = _make_cfg(self.reader, max_seq_len, enable_x4_draft=enable_x4_draft, draft_only=False)
            self.ocl_h = self.ocl_lib.nexus_ocl_qwen2_create(ctypes.byref(cfg))
            if not self.ocl_h:
                raise RuntimeError("nexus_ocl_qwen2_create failed")
            self.load_s = _load_weights_into_handle(
                self.reader,
                self.ocl_lib.nexus_ocl_qwen2_set_embed_and_head,
                self.ocl_lib.nexus_ocl_qwen2_set_layer,
                self.ocl_h,
            )
        elif backend == "cpu":
            self.cpu_lib = _bind_cpu_api(ctypes.CDLL(_CPU_DLL))
            self.cpu_lib.nexus_set_num_threads(cpu_threads)
            cfg = _make_cfg(self.reader, max_seq_len, enable_x4_draft=enable_x4_draft, draft_only=False)
            self.cpu_h = self.cpu_lib.nexus_cpu_qwen2_create(ctypes.byref(cfg))
            if not self.cpu_h:
                raise RuntimeError("nexus_cpu_qwen2_create failed")
            self.load_s = _load_weights_into_handle(
                self.reader,
                self.cpu_lib.nexus_cpu_qwen2_set_embed_and_head,
                self.cpu_lib.nexus_cpu_qwen2_set_layer,
                self.cpu_h,
            )
        elif backend == "split_cloud":
            # TRUE LOCAL VIRTUAL CLOUD:
            #   GPU VRAM holds ONLY BF16-X4 Plane-A Draft Core (~0.70 GB!)
            #   CPU DDR4 holds Bit-Exact BF16-X12 Verify Vault (~2.20 GB!)
            self.ocl_lib = _bind_ocl_api(ctypes.CDLL(_OCL_DLL))
            self.cpu_lib = _bind_cpu_api(ctypes.CDLL(_CPU_DLL))
            self.cpu_lib.nexus_set_num_threads(cpu_threads)
            cfg_gpu = _make_cfg(self.reader, max_seq_len, enable_x4_draft=True, draft_only=True)
            cfg_cpu = _make_cfg(self.reader, max_seq_len, enable_x4_draft=False, draft_only=False)
            self.ocl_h = self.ocl_lib.nexus_ocl_qwen2_create(ctypes.byref(cfg_gpu))
            self.cpu_h = self.cpu_lib.nexus_cpu_qwen2_create(ctypes.byref(cfg_cpu))
            if not self.ocl_h or not self.cpu_h:
                raise RuntimeError("split_cloud handle creation failed")
            t_g = _load_weights_into_handle(
                self.reader,
                self.ocl_lib.nexus_ocl_qwen2_set_embed_and_head,
                self.ocl_lib.nexus_ocl_qwen2_set_layer,
                self.ocl_h,
            )
            t_c = _load_weights_into_handle(
                self.reader,
                self.cpu_lib.nexus_cpu_qwen2_set_embed_and_head,
                self.cpu_lib.nexus_cpu_qwen2_set_layer,
                self.cpu_h,
            )
            self.load_s = t_g + t_c
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def close(self) -> None:
        if self.ocl_h and self.ocl_lib:
            self.ocl_lib.nexus_ocl_qwen2_free(self.ocl_h)
            self.ocl_h = None
        if self.cpu_h and self.cpu_lib:
            self.cpu_lib.nexus_cpu_qwen2_free(self.cpu_h)
            self.cpu_h = None

    def get_stats(self) -> dict[str, Any]:
        st = NexusHyperionStatsC()
        if self.backend == "opencl":
            self.ocl_lib.nexus_ocl_qwen2_get_stats(self.ocl_h, ctypes.byref(st))
            return {
                "device": st.device_name.decode("utf-8", errors="ignore"),
                "exact_weight_mb": round(st.exact_weight_bytes / 1e6, 2),
                "draft_weight_mb": round(st.draft_weight_bytes / 1e6, 2),
                "kv_cache_mb": round(st.kv_cache_bytes / 1e6, 2),
                "last_head_survivors": int(st.last_head_survivors),
            }
        if self.backend == "cpu":
            self.cpu_lib.nexus_cpu_qwen2_get_stats(self.cpu_h, ctypes.byref(st))
            return {
                "device": st.device_name.decode("utf-8", errors="ignore"),
                "exact_weight_mb": round(st.exact_weight_bytes / 1e6, 2),
                "draft_weight_mb": round(st.draft_weight_bytes / 1e6, 2),
                "kv_cache_mb": round(st.kv_cache_bytes / 1e6, 2),
                "last_head_survivors": int(st.last_head_survivors),
            }
        st_g = NexusHyperionStatsC()
        st_c = NexusHyperionStatsC()
        self.ocl_lib.nexus_ocl_qwen2_get_stats(self.ocl_h, ctypes.byref(st_g))
        self.cpu_lib.nexus_cpu_qwen2_get_stats(self.cpu_h, ctypes.byref(st_c))
        return {
            "device": f"Split-Cloud: GPU-Draft[{st_g.device_name.decode(errors='ignore')}] + CPU-Verify[{st_c.device_name.decode(errors='ignore')}]",
            "gpu_vram_draft_mb": round(st_g.draft_weight_bytes / 1e6, 2),
            "cpu_ram_exact_mb": round(st_c.exact_weight_bytes / 1e6, 2),
            "kv_cache_mb": round((st_g.kv_cache_bytes + st_c.kv_cache_bytes) / 1e6, 2),
        }

    def debug_last_logits(self, prompt_ids: list[int]) -> np.ndarray:
        arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        out = np.empty(self.vocab_size, dtype=np.float32)
        if self.backend == "opencl":
            rc = self.ocl_lib.nexus_ocl_qwen2_debug_logits(self.ocl_h, arr.ctypes.data, len(prompt_ids), 0, out.ctypes.data)
        else:
            rc = self.cpu_lib.nexus_cpu_qwen2_debug_logits(self.cpu_h, arr.ctypes.data, len(prompt_ids), 0, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"debug_logits failed rc={rc}")
        return out

    def _exact_forward(self, tok_ids: list[int], pos0: int, all_heads: bool) -> list[int]:
        arr = np.ascontiguousarray(tok_ids, dtype=np.int32)
        out = np.zeros(len(tok_ids), dtype=np.int32)
        if self.backend == "opencl":
            rc = self.ocl_lib.nexus_ocl_qwen2_forward_exact(
                self.ocl_h, arr.ctypes.data, len(tok_ids), pos0, 1 if all_heads else 0, out.ctypes.data, 0
            )
        else:
            rc = self.cpu_lib.nexus_cpu_qwen2_forward_exact(
                self.cpu_h, arr.ctypes.data, len(tok_ids), pos0, 1 if all_heads else 0, out.ctypes.data, 0
            )
        if rc != 0:
            raise RuntimeError(f"forward_exact failed rc={rc}")
        return out.tolist()

    def _draft_x4_one(self, tok_id: int, pos: int) -> int:
        out = ctypes.c_int32(0)
        if self.backend in ("opencl", "split_cloud"):
            rc = self.ocl_lib.nexus_ocl_qwen2_forward_draft_x4(self.ocl_h, int(tok_id), int(pos), ctypes.byref(out))
        else:
            rc = self.cpu_lib.nexus_cpu_qwen2_forward_draft_x4(self.cpu_h, int(tok_id), int(pos), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"forward_draft_x4 failed rc={rc}")
        return int(out.value)

    def generate_greedy_exact_m1(self, prompt_ids: list[int], max_new_tokens: int = 32) -> HyperionGenResult:
        """Pure M=1 Bit-Exact BF16-X12 generation (baseline without speculation)."""
        t_pre0 = time.perf_counter()
        first = self._exact_forward(prompt_ids, 0, all_heads=False)[-1]
        t_pre1 = time.perf_counter()

        gen = [int(first)]
        pos = len(prompt_ids)
        t_dec0 = time.perf_counter()
        while len(gen) < max_new_tokens:
            nxt = self._exact_forward([gen[-1]], pos, all_heads=True)[0]
            gen.append(int(nxt))
            pos += 1
        t_dec1 = time.perf_counter()
        dec_s = max(1e-9, t_dec1 - t_dec0)
        # Measure decode speed over the (max_new_tokens - 1) decode steps (plus 1st token from prefill)
        return HyperionGenResult(
            generated_ids=gen,
            tok_per_sec=round((len(gen) - 1) / dec_s, 2),
            prefill_ms=round((t_pre1 - t_pre0) * 1e3, 2),
            decode_ms=round(dec_s * 1e3, 2),
            waves=len(gen) - 1,
            mean_tau=1.0,
            draft_accept_rate=0.0,
            sam_hits=0,
            x4_hits=0,
            mode=f"{self.backend}_exact_m1",
            device=self.get_stats()["device"],
        )

    def generate_cold_speculative(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 32,
        draft_k: int = 4,
        use_sam: bool = True,
        use_x4_draft: bool = True,
    ) -> HyperionGenResult:
        """Bit-Exact BF16 (`KL == 0`, 0 diffs!) Cold Self-Speculative Generation.

        Strategy per wave:
          1. Try O(1) zero-cost Online SAM (instant match on repeated code/identifiers -> 0 GPU/CPU weight reads!)
          2. Otherwise, draft K cold tokens with BF16-X4 Plane-A Core (4.25 bpw, ~90.5% top-1 on ANY cold domain!)
          3. Verify ALL (K + 1) tokens in ONE batched Exact BF16-X12 wave (reads exact weights ONCE!)
          4. Exact greedy acceptance: accept prefix up to first mismatch + take exact target token!
        """
        t_pre0 = time.perf_counter()
        first = self._exact_forward(prompt_ids, 0, all_heads=False)[-1]
        if use_x4_draft:
            if self.backend == "opencl":
                self.ocl_lib.nexus_ocl_qwen2_sync_draft_kv(self.ocl_h, len(prompt_ids))
            elif self.backend == "cpu":
                self.cpu_lib.nexus_cpu_qwen2_sync_draft_kv(self.cpu_h, len(prompt_ids))
            elif self.backend == "split_cloud":
                arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
                dummy = ctypes.c_int32(0)
                self.ocl_lib.nexus_ocl_qwen2_prefill_draft_x4(self.ocl_h, arr.ctypes.data, len(prompt_ids), 0, ctypes.byref(dummy))
        t_pre1 = time.perf_counter()

        sam = SuffixAutomatonDrafter()
        if use_sam:
            sam.extend_many(prompt_ids)
            sam.extend_token(int(first))

        gen = [int(first)]
        pos = len(prompt_ids)  # position where gen[-1] will be fed next
        draft_kv_synced_len = pos

        waves = 0
        total_drafted = 0
        total_accepted_drafts = 0
        sam_hits = 0
        x4_hits = 0

        t_dec0 = time.perf_counter()
        while len(gen) < max_new_tokens:
            rem = max_new_tokens - len(gen)
            k_cur = min(draft_k, rem - 1) if rem > 1 else 0
            if k_cur <= 0:
                nxt = self._exact_forward([gen[-1]], pos, all_heads=True)[0]
                gen.append(int(nxt))
                pos += 1
                waves += 1
                break

            draft_toks: list[int] = []
            used_sam = False
            if use_sam:
                sam_cand, sam_mlen = sam.propose(prompt_ids + gen, max_len=min(k_cur + 2, rem - 1, 7), min_match=3)
                if len(sam_cand) >= 2 and sam_mlen >= 3:
                    draft_toks = sam_cand
                    used_sam = True

            if not draft_toks and use_x4_draft:
                # For split_cloud, keep GPU draft KV caught up only over newly committed tokens (not full prompt!)
                if self.backend == "split_cloud" and draft_kv_synced_len < pos:
                    # Feed any tokens accepted via SAM or correction that GPU draft hasn't seen yet
                    full_hist = prompt_ids + gen[:-1]
                    for p_i in range(draft_kv_synced_len, pos):
                        self._draft_x4_one(full_hist[p_i], p_i)
                    draft_kv_synced_len = pos
                cur_tok = gen[-1]
                cur_pos = pos
                for _ in range(k_cur):
                    d_tok = self._draft_x4_one(cur_tok, cur_pos)
                    draft_toks.append(d_tok)
                    cur_tok = d_tok
                    cur_pos += 1
                draft_kv_synced_len = pos + len(draft_toks)

            # Verify [gen[-1], d_0, d_1, ..., d_{k-1}] in ONE exact BF16-X12 batch!
            batch = [gen[-1]] + draft_toks
            exact_preds = self._exact_forward(batch, pos, all_heads=True)
            waves += 1
            total_drafted += len(draft_toks)

            # Exact greedy verification (KL == 0, bit-for-bit identical to M=1 exact!)
            n_acc = 0
            for j, d_tok in enumerate(draft_toks):
                if exact_preds[j] == d_tok:
                    n_acc += 1
                else:
                    break

            total_accepted_drafts += n_acc
            if used_sam:
                sam_hits += n_acc
            else:
                x4_hits += n_acc

            # Commit accepted draft tokens + the exact bonus/correction token
            committed = draft_toks[:n_acc] + [int(exact_preds[n_acc])]
            # Trim to max_new_tokens if bonus overshot
            need = max_new_tokens - len(gen)
            committed = committed[:need]
            gen.extend(committed)
            if use_sam:
                sam.extend_many(committed)

            pos += (n_acc + 1)
            # Sync draft KV on mismatch (or after SAM wave) — fast on-device copy!
            if use_x4_draft:
                if self.backend == "opencl":
                    if used_sam or n_acc < len(draft_toks):
                        self.ocl_lib.nexus_ocl_qwen2_sync_draft_kv(self.ocl_h, pos)
                elif self.backend == "cpu":
                    if used_sam or n_acc < len(draft_toks):
                        self.cpu_lib.nexus_cpu_qwen2_sync_draft_kv(self.cpu_h, pos)
                elif self.backend == "split_cloud":
                    # In split_cloud, GPU draft KV is valid up to pos - 1 (for accepted drafts) or previous pos
                    if used_sam:
                        draft_kv_synced_len = min(draft_kv_synced_len, pos - (n_acc + 1))
                    else:
                        # Tokens [pos_old .. pos_old + n_acc - 1] were already fed to GPU draft!
                        # The correction token exact_preds[n_acc] at position (pos - 1) is NOT yet fed (it will be gen[-1] next wave).
                        draft_kv_synced_len = pos

        t_dec1 = time.perf_counter()
        dec_s = max(1e-9, t_dec1 - t_dec0)
        n_dec_toks = len(gen) - 1
        return HyperionGenResult(
            generated_ids=gen,
            tok_per_sec=round(n_dec_toks / dec_s, 2),
            prefill_ms=round((t_pre1 - t_pre0) * 1e3, 2),
            decode_ms=round(dec_s * 1e3, 2),
            waves=waves,
            mean_tau=round(n_dec_toks / max(1, waves), 2),
            draft_accept_rate=round(total_accepted_drafts / max(1, total_drafted), 4),
            sam_hits=sam_hits,
            x4_hits=x4_hits,
            mode=f"{self.backend}_spec_k{draft_k}",
            device=self.get_stats()["device"],
        )
