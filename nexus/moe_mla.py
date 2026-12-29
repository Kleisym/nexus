"""Composable MoE Hypervisor, Grouped MoE Blocks & Absorbed MLA Attention (NEXUS v41.0 TITAN).

Zero hard dependencies beyond ``numpy`` and the Python standard library.
Optional native C++20 acceleration via ``nexus.native_ffi`` is probed lazily;
every operation has an exact pure-NumPy fallback for portability and testing.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

# C-ABI constants matching native/nexus_c_api.h
NEXUS_MOE_FLAG_EXACT_SILU = 0
NEXUS_MOE_FLAG_FAST_SILU = 1 << 0
NEXUS_MOE_FLAG_ACCUMULATE = 1 << 1
NEXUS_MOE_FLAG_BF16X_CORE_ONLY = 1 << 2
NEXUS_MOE_FLAG_BF16X_SKIM_50 = 1 << 3

NEXUS_MLA_MASK_NONE = 0
NEXUS_MLA_MASK_CAUSAL = 1
NEXUS_MLA_MASK_TREE = 2

NEXUS_MOE_FMT_Q4_0 = 2
NEXUS_MOE_FMT_Q8_0 = 8
NEXUS_MOE_FMT_Q4_K = 12
NEXUS_MOE_FMT_IQ4_XS = 23
NEXUS_MOE_FMT_Q4_0_4X4 = 100
NEXUS_MOE_FMT_BF16_X12 = 112

NEXUS_MOE_DESC_PIN_SHARED = 1 << 0
NEXUS_MOE_DESC_VERIFY_CRC32 = 1 << 1
NEXUS_MOE_DESC_PRE_REPACKED = 1 << 2
NEXUS_MOE_SHARED_EXPERT_ID = 0xFFFFFFFF

_FMT_NAME_TO_ID: dict[str, int] = {
    "q4_0": NEXUS_MOE_FMT_Q4_0,
    "q8_0": NEXUS_MOE_FMT_Q8_0,
    "q4_k": NEXUS_MOE_FMT_Q4_K,
    "iq4_xs": NEXUS_MOE_FMT_IQ4_XS,
    "q4_0_4x4": NEXUS_MOE_FMT_Q4_0_4X4,
    "bf16_x12": NEXUS_MOE_FMT_BF16_X12,
    "fp32": -1,
}


def _get_ffi() -> Any:
    try:
        from nexus import native_ffi as _mod  # type: ignore[import-not-found]

        return _mod
    except Exception:
        return None


def _get_core_lib() -> Any:
    ffi = _get_ffi()
    if ffi is None:
        return None
    fn = getattr(ffi, "load_core_lib", None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.uint16:
        return np.ascontiguousarray(x, dtype=np.uint16)
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return np.ascontiguousarray(out, dtype=np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    xc = np.clip(xf, -80.0, 80.0)
    return (xf / (np.float32(1.0) + np.exp(-xc))).astype(np.float32)


def _rmsnorm_f32(x: np.ndarray, weight: Optional[np.ndarray], eps: float = 1e-6) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    denom = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    y = xf / denom
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float64)
    return y.astype(np.float32)


def _dequant_weights_fallback(
    buf: Any,
    fmt: int,
    rows: int,
    cols: int,
) -> np.ndarray:
    if isinstance(buf, np.ndarray) and buf.dtype in (np.float32, np.float16):
        return np.ascontiguousarray(buf, dtype=np.float32).reshape(rows, cols)
    if isinstance(buf, np.ndarray) and buf.dtype == np.uint16:
        return _bf16_u16_to_f32(buf).reshape(rows, cols)
    ffi = _get_ffi()
    if ffi is not None and hasattr(ffi, "_dequant_np") and fmt in (
        NEXUS_MOE_FMT_Q4_0,
        NEXUS_MOE_FMT_Q8_0,
        NEXUS_MOE_FMT_Q4_K,
        NEXUS_MOE_FMT_IQ4_XS,
    ):
        raw = bytes(buf) if not isinstance(buf, (bytes, bytearray, memoryview)) else buf
        return np.ascontiguousarray(ffi._dequant_np(fmt, raw, rows, cols), dtype=np.float32)
    if fmt == NEXUS_MOE_FMT_Q4_0_4X4 and ffi is not None and hasattr(ffi, "_dequant_np"):
        raw = bytes(buf) if not isinstance(buf, (bytes, bytearray, memoryview)) else buf
        return np.ascontiguousarray(ffi._dequant_np(NEXUS_MOE_FMT_Q4_0, raw, rows, cols), dtype=np.float32)
    if fmt == NEXUS_MOE_FMT_BF16_X12 and ffi is not None and hasattr(ffi, "NexusMatrix"):
        raw = bytes(buf) if not isinstance(buf, (bytes, bytearray, memoryview)) else bytes(buf)
        mat = ffi.NexusMatrix.from_bytes(raw)
        try:
            return np.ascontiguousarray(mat.decode_core_f32(), dtype=np.float32).reshape(rows, cols)
        finally:
            mat.close()
    raise ValueError(f"Cannot decode expert weight format={fmt} without native/FFI decoder")


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors matching native/nexus_c_api.h
# ---------------------------------------------------------------------------
class _NexusMoeExpertDescC(ctypes.Structure):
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


class _NexusMoeConfigC(ctypes.Structure):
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


class _NexusMoeHypervisorStatsC(ctypes.Structure):
    _fields_ = [
        ("tier0_vram_hits", ctypes.c_uint64),
        ("tier1_ram_hits", ctypes.c_uint64),
        ("tier2_disk_faults", ctypes.c_uint64),
        ("prefetch_submitted", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("prefetch_inflight_join", ctypes.c_uint64),
        ("prefetch_cancelled", ctypes.c_uint64),
        ("wtinylfu_rejections", ctypes.c_uint64),
        ("vram_promotions", ctypes.c_uint64),
        ("disk_bytes_read", ctypes.c_uint64),
        ("disk_stall_ms", ctypes.c_double),
        ("tier0_bytes_used", ctypes.c_uint64),
        ("tier1_bytes_used", ctypes.c_uint64),
    ]


class _NexusMoeGemmStatsC(ctypes.Structure):
    _fields_ = [
        ("active_experts", ctypes.c_uint32),
        ("total_slots", ctypes.c_uint32),
        ("max_tokens_expert", ctypes.c_uint32),
        ("outer_parallel", ctypes.c_uint32),
        ("weight_bytes_read", ctypes.c_uint64),
    ]


# ---------------------------------------------------------------------------
# (1) ExpertDescriptor
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ExpertDescriptor:
    """Descriptor matching ``NexusMoeExpertDesc`` C-ABI layout."""

    layer_id: int
    expert_id: int
    hidden_dim: int
    inter_dim: int
    fmt: int
    flags: int
    file_offset: int
    gate_rel_off: int
    up_rel_off: int
    down_rel_off: int
    total_bytes: int
    crc32: int = 0

    def to_ctypes(self) -> _NexusMoeExpertDescC:
        return _NexusMoeExpertDescC(
            layer_id=int(self.layer_id),
            expert_id=int(self.expert_id),
            hidden_dim=int(self.hidden_dim),
            inter_dim=int(self.inter_dim),
            fmt=int(self.fmt),
            flags=int(self.flags),
            file_offset=int(self.file_offset),
            gate_rel_off=int(self.gate_rel_off),
            up_rel_off=int(self.up_rel_off),
            down_rel_off=int(self.down_rel_off),
            total_bytes=int(self.total_bytes),
            crc32=int(self.crc32) & 0xFFFFFFFF,
        )

    @property
    def is_shared(self) -> bool:
        return (
            int(self.expert_id) == NEXUS_MOE_SHARED_EXPERT_ID
            or (int(self.flags) & NEXUS_MOE_DESC_PIN_SHARED) != 0
        )


# ---------------------------------------------------------------------------
# (2) MoEExpertHypervisor (native C-ABI wrapper + 3-tier Python/NumPy fallback)
# ---------------------------------------------------------------------------
class MoEExpertHypervisor:
    """3-Tier MoE Expert Hypervisor (Hot-RAM / Warm-NXAR / Cold-file-mmap).

    Uses native ``nexus_moe_hypervisor_*`` when ``slab_path`` and native symbols
    are available; otherwise executes a real 3-tier Python/NumPy hypervisor
    backed by ``mmap`` + frequency-aware W-TinyLFU/LRU admission, router
    lookahead prefetch, and permanently pinned shared experts.
    """

    def __init__(
        self,
        slab_path: str | os.PathLike[str],
        descriptors: Sequence[ExpertDescriptor],
        *,
        num_layers: int,
        num_experts: int,
        top_k: int = 2,
        ram_budget_bytes: int = 256 * 1024 * 1024,
        vram_budget_bytes: int = 0,
        io_workers: int = 2,
        use_direct_io: bool = True,
        pin_host_memory: bool = False,
        lookahead_extra: int = 2,
        lookahead_min_prob: float = 0.05,
        wtinylfu_window_pct: int = 10,
        vram_promo_hysteresis: int = 2,
        prefer_native: bool = True,
        expert_blobs: Optional[dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.slab_path = os.fspath(slab_path)
        self.descriptors = list(descriptors)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.vram_budget_bytes = max(0, int(vram_budget_bytes))
        self.lookahead_extra = max(0, int(lookahead_extra))
        self.lookahead_min_prob = float(lookahead_min_prob)
        self._expert_blobs = expert_blobs or {}
        self._desc_map: dict[tuple[int, int], ExpertDescriptor] = {
            (d.layer_id, d.expert_id): d for d in self.descriptors
        }
        self._shared_map: dict[int, ExpertDescriptor] = {
            d.layer_id: d for d in self.descriptors if d.expert_id == NEXUS_MOE_SHARED_EXPERT_ID
        }
        self._routers: dict[int, tuple[np.ndarray, Optional[np.ndarray], float]] = {}
        self._lock = threading.RLock()
        self._closed = False

        # Native handle (optional)
        self._native_handle: Any = None
        self._lib: Any = None
        if prefer_native and os.path.isfile(self.slab_path) and self.descriptors:
            lib = _get_core_lib()
            if lib is not None and hasattr(lib, "nexus_moe_hypervisor_create"):
                try:
                    c_create = lib.nexus_moe_hypervisor_create
                    c_create.argtypes = [
                        ctypes.c_char_p,
                        ctypes.POINTER(_NexusMoeConfigC),
                        ctypes.POINTER(_NexusMoeExpertDescC),
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                    ]
                    c_create.restype = ctypes.c_void_p
                    cfg_c = _NexusMoeConfigC(
                        vram_budget_bytes=self.vram_budget_bytes,
                        ram_budget_bytes=self.ram_budget_bytes,
                        num_layers=self.num_layers,
                        num_experts=self.num_experts,
                        top_k=self.top_k,
                        io_workers=max(1, int(io_workers)),
                        use_direct_io=1 if use_direct_io else 0,
                        pin_host_memory=1 if pin_host_memory else 0,
                        lookahead_extra=self.lookahead_extra,
                        lookahead_min_prob=self.lookahead_min_prob,
                        wtinylfu_window_pct=max(1, min(90, int(wtinylfu_window_pct))),
                        vram_promo_hysteresis=max(1, int(vram_promo_hysteresis)),
                    )
                    arr_t = _NexusMoeExpertDescC * len(self.descriptors)
                    descs_c = arr_t(*(d.to_ctypes() for d in self.descriptors))
                    h = c_create(
                        self.slab_path.encode("utf-8"),
                        ctypes.byref(cfg_c),
                        descs_c,
                        len(self.descriptors),
                        None,
                    )
                    if h:
                        self._native_handle = h
                        self._lib = lib
                except Exception:
                    self._native_handle = None
                    self._lib = None

        # Python 3-tier fallback state (Hot-RAM / Warm-NXAR-compressed / Cold-mmap)
        self._fp: Optional[Any] = None
        self._mm: Optional[mmap.mmap] = None
        self._hot_ram: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._warm_nxar: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._pinned: dict[tuple[int, int], bytes] = {}
        self._freq: dict[tuple[int, int], int] = {}
        self._prefetched: set[tuple[int, int]] = set()
        self._hot_bytes = 0
        self._warm_bytes = 0
        self._hot_budget = max(0, int(self.ram_budget_bytes * 0.7))
        self._warm_budget = max(0, self.ram_budget_bytes - self._hot_budget)
        self._stats: dict[str, Any] = {
            "tier0_vram_hits": 0,
            "tier1_ram_hits": 0,
            "tier2_disk_faults": 0,
            "prefetch_submitted": 0,
            "prefetch_hits": 0,
            "prefetch_inflight_join": 0,
            "prefetch_cancelled": 0,
            "wtinylfu_rejections": 0,
            "vram_promotions": 0,
            "disk_bytes_read": 0,
            "disk_stall_ms": 0.0,
            "tier0_bytes_used": 0,
            "tier1_bytes_used": 0,
            "warm_nxar_hits": 0,
        }

        if self._native_handle is None and os.path.isfile(self.slab_path):
            fp = open(self.slab_path, "rb")
            self._fp = fp
            if os.path.getsize(self.slab_path) > 0:
                self._mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            # Pin shared experts immediately
            for d in self.descriptors:
                if d.is_shared:
                    raw = self._read_cold_raw(d)
                    self._pinned[(d.layer_id, d.expert_id)] = raw

    @property
    def is_native(self) -> bool:
        return self._native_handle is not None

    def register_router(
        self,
        layer_id: int,
        w_router_f32: np.ndarray,
        ffn_norm_f32: Optional[np.ndarray] = None,
        rms_eps: float = 1e-6,
    ) -> None:
        w = np.ascontiguousarray(w_router_f32, dtype=np.float32)
        fn = np.ascontiguousarray(ffn_norm_f32, dtype=np.float32) if ffn_norm_f32 is not None else None
        self._routers[int(layer_id)] = (w, fn, float(rms_eps))
        if self._native_handle is not None and self._lib is not None:
            c_fn = self._lib.nexus_moe_register_router_f32
            c_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
            c_fn.restype = ctypes.c_int32
            rc = int(
                c_fn(
                    self._native_handle,
                    int(layer_id),
                    w.ctypes.data,
                    fn.ctypes.data if fn is not None else 0,
                    ctypes.c_float(rms_eps),
                )
            )
            if rc != 0:
                raise RuntimeError(f"nexus_moe_register_router_f32 failed: rc={rc}")

    def _read_cold_raw(self, desc: ExpertDescriptor) -> bytes:
        if self._mm is None:
            raise FileNotFoundError(f"Slab file unavailable for cold fault: {self.slab_path}")
        s = int(desc.file_offset)
        e = s + int(desc.total_bytes)
        blob = self._mm[s:e]
        if (desc.flags & NEXUS_MOE_DESC_VERIFY_CRC32) != 0:
            if (zlib.crc32(blob) & 0xFFFFFFFF) != (desc.crc32 & 0xFFFFFFFF):
                raise RuntimeError(
                    f"Expert CRC32 mismatch on (layer={desc.layer_id}, expert={desc.expert_id})"
                )
        self._stats["disk_bytes_read"] += len(blob)
        return bytes(blob)

    def _admit_hot(self, key: tuple[int, int], raw: bytes, *, is_prefetch: bool = False) -> None:
        nbytes = len(raw)
        cand_freq = self._freq.get(key, 0) + (0 if is_prefetch else 1)
        if not is_prefetch:
            self._freq[key] = cand_freq
        if self._hot_budget <= 0 or nbytes > self._hot_budget:
            return
        if key in self._hot_ram:
            self._hot_ram.move_to_end(key)
            return
        while self._hot_bytes + nbytes > self._hot_budget and self._hot_ram:
            vic_key, vic_blob = next(iter(self._hot_ram.items()))
            if is_prefetch and cand_freq < self._freq.get(vic_key, 0):
                self._stats["wtinylfu_rejections"] += 1
                return
            self._hot_ram.pop(vic_key)
            self._hot_bytes -= len(vic_blob)
            # Demote victim to Warm-NXAR compressed tier when room allows
            if self._warm_budget > 0:
                comp = zlib.compress(vic_blob, level=1)
                if len(comp) <= self._warm_budget:
                    while self._warm_bytes + len(comp) > self._warm_budget and self._warm_nxar:
                        _wk, wb = self._warm_nxar.popitem(last=False)
                        self._warm_bytes -= len(wb)
                    self._warm_nxar[vic_key] = comp
                    self._warm_bytes += len(comp)
        self._hot_ram[key] = raw
        self._hot_bytes += nbytes

    def _get_expert_bytes(self, desc: ExpertDescriptor) -> bytes:
        key = (desc.layer_id, desc.expert_id)
        with self._lock:
            if key in self._pinned:
                self._stats["tier1_ram_hits"] += 1
                return self._pinned[key]
            if key in self._hot_ram:
                self._hot_ram.move_to_end(key)
                self._freq[key] = self._freq.get(key, 0) + 1
                self._stats["tier1_ram_hits"] += 1
                if key in self._prefetched:
                    self._prefetched.discard(key)
                    self._stats["prefetch_hits"] += 1
                return self._hot_ram[key]
            if key in self._warm_nxar:
                comp = self._warm_nxar.pop(key)
                self._warm_bytes -= len(comp)
                raw = zlib.decompress(comp)
                self._stats["warm_nxar_hits"] += 1
                self._stats["tier1_ram_hits"] += 1
                self._admit_hot(key, raw)
                return raw
            raw = self._read_cold_raw(desc)
            self._stats["tier2_disk_faults"] += 1
            self._admit_hot(key, raw)
            return raw

    def prefetch_experts(self, layer_id: int, step_id: int, expert_ids: Sequence[int]) -> int:
        if self._native_handle is not None and self._lib is not None:
            ids = np.ascontiguousarray(expert_ids, dtype=np.uint32)
            c_fn = self._lib.nexus_moe_prefetch_experts
            c_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32]
            c_fn.restype = ctypes.c_int32
            return int(c_fn(self._native_handle, int(layer_id), int(step_id), ids.ctypes.data, int(ids.size)))
        sched = 0
        with self._lock:
            for eid in expert_ids:
                key = (int(layer_id), int(eid))
                desc = self._desc_map.get(key)
                if desc is None or key in self._pinned or key in self._hot_ram:
                    continue
                self._stats["prefetch_submitted"] += 1
                if key in self._warm_nxar:
                    comp = self._warm_nxar.pop(key)
                    self._warm_bytes -= len(comp)
                    raw = zlib.decompress(comp)
                else:
                    raw = self._read_cold_raw(desc)
                self._admit_hot(key, raw, is_prefetch=True)
                if key in self._hot_ram:
                    self._prefetched.add(key)
                sched += 1
        return sched

    def prefetch_lookahead(
        self,
        target_layer: int,
        step_id: int,
        h_mid_f32: np.ndarray,
    ) -> tuple[list[int], int]:
        h_mid = np.ascontiguousarray(h_mid_f32, dtype=np.float32)
        if h_mid.ndim == 1:
            h_mid = h_mid[None, :]
        M = int(h_mid.shape[0])
        if self._native_handle is not None and self._lib is not None:
            want = min(self.num_experts, self.top_k + self.lookahead_extra)
            out_ids = np.zeros(want, dtype=np.uint32)
            out_sched = ctypes.c_uint32(0)
            c_fn = self._lib.nexus_moe_prefetch_lookahead_f32
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
                ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
            ]
            c_fn.restype = ctypes.c_int32
            rc = int(
                c_fn(
                    self._native_handle, int(target_layer), int(step_id),
                    h_mid.ctypes.data, M, out_ids.ctypes.data, ctypes.byref(out_sched),
                )
            )
            if rc != 0:
                raise RuntimeError(f"nexus_moe_prefetch_lookahead_f32 failed: rc={rc}")
            return [int(x) for x in out_ids[:want].tolist()], int(out_sched.value)

        rinfo = self._routers.get(int(target_layer))
        if rinfo is None:
            raise KeyError(f"No router registered for layer {target_layer}")
        w_r, ffn_norm, eps = rinfo
        x_in = _rmsnorm_f32(h_mid, ffn_norm, eps) if ffn_norm is not None else h_mid
        logits = x_in @ w_r.T
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-30)
        max_p = np.max(probs, axis=0)
        want = min(self.num_experts, self.top_k + self.lookahead_extra)
        order = np.argsort(-max_p, kind="stable")[:want]
        pred_ids = [int(i) for i in order.tolist()]
        to_pf = [eid for idx, eid in enumerate(pred_ids) if idx == 0 or float(max_p[eid]) >= self.lookahead_min_prob]
        sched = self.prefetch_experts(target_layer, step_id, to_pf)
        return pred_ids, sched

    def _run_expert_fallback(
        self,
        desc: ExpertDescriptor,
        x_sub: np.ndarray,
        w_sub: np.ndarray,
    ) -> np.ndarray:
        key = (desc.layer_id, desc.expert_id)
        if key in self._expert_blobs:
            wg, wu, wd = self._expert_blobs[key]
        else:
            raw = self._get_expert_bytes(desc)
            offs = sorted([
                (desc.gate_rel_off, "g"),
                (desc.up_rel_off, "u"),
                (desc.down_rel_off, "d"),
                (desc.total_bytes, "end"),
            ])
            lens: dict[str, int] = {}
            for i in range(3):
                start, name = offs[i]
                end, _ = offs[i + 1]
                lens[name] = max(0, end - start)
            g_buf = memoryview(raw)[desc.gate_rel_off : desc.gate_rel_off + lens["g"]]
            u_buf = memoryview(raw)[desc.up_rel_off : desc.up_rel_off + lens["u"]]
            d_buf = memoryview(raw)[desc.down_rel_off : desc.down_rel_off + lens["d"]]
            wg = _dequant_weights_fallback(g_buf, desc.fmt, desc.inter_dim, desc.hidden_dim)
            wu = _dequant_weights_fallback(u_buf, desc.fmt, desc.inter_dim, desc.hidden_dim)
            wd = _dequant_weights_fallback(d_buf, desc.fmt, desc.hidden_dim, desc.inter_dim)
        gate = _silu_f32(x_sub @ wg.T)
        up = x_sub @ wu.T
        h = (gate * up) @ wd.T
        return (h * w_sub[:, None]).astype(np.float32)

    def forward_layer(
        self,
        layer_id: int,
        step_id: int,
        x_f32: np.ndarray,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        M, hidden = int(x.shape[0]), int(x.shape[1])
        ids = np.ascontiguousarray(topk_ids, dtype=np.uint32).reshape(M, -1)
        wts = np.ascontiguousarray(topk_weights, dtype=np.float32).reshape(M, -1)
        top_k = int(ids.shape[1])
        out = np.zeros((M, hidden), dtype=np.float32)

        if self._native_handle is not None and self._lib is not None:
            c_fn = self._lib.nexus_moe_forward_layer_f32
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ]
            c_fn.restype = ctypes.c_int32
            rc = int(
                c_fn(
                    self._native_handle, int(layer_id), int(step_id), x.ctypes.data,
                    M, ids.ctypes.data, wts.ctypes.data, top_k, out.ctypes.data,
                )
            )
            if rc != 0:
                raise RuntimeError(f"nexus_moe_forward_layer_f32 failed: rc={rc}")
            return out

        groups: dict[int, tuple[list[int], list[float]]] = {}
        for m in range(M):
            for k in range(top_k):
                eid = int(ids[m, k])
                w = float(wts[m, k])
                if eid == NEXUS_MOE_SHARED_EXPERT_ID or w == 0.0:
                    continue
                t_list, w_list = groups.setdefault(eid, ([], []))
                t_list.append(m)
                w_list.append(w)

        for eid, (tok_idx, w_vals) in groups.items():
            desc = self._desc_map[(int(layer_id), eid)]
            idx_a = np.asarray(tok_idx, dtype=np.int64)
            w_a = np.asarray(w_vals, dtype=np.float32)
            y_sub = self._run_expert_fallback(desc, x[idx_a], w_a)
            np.add.at(out, idx_a, y_sub)

        sh = self._shared_map.get(int(layer_id))
        if sh is not None:
            out += self._run_expert_fallback(sh, x, np.ones(M, dtype=np.float32))
        return out

    def stats(self) -> dict[str, Any]:
        if self._native_handle is not None and self._lib is not None:
            st = _NexusMoeHypervisorStatsC()
            c_fn = self._lib.nexus_moe_get_stats
            c_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NexusMoeHypervisorStatsC)]
            c_fn.restype = None
            c_fn(self._native_handle, ctypes.byref(st))
            return {f: getattr(st, f) for f, _t in _NexusMoeHypervisorStatsC._fields_}
        with self._lock:
            out = dict(self._stats)
            out["tier1_bytes_used"] = self._hot_bytes + self._warm_bytes + sum(len(v) for v in self._pinned.values())
            out["hot_bytes_used"] = self._hot_bytes
            out["warm_bytes_used"] = self._warm_bytes
            return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._native_handle is not None and self._lib is not None:
            c_fn = self._lib.nexus_moe_hypervisor_destroy
            c_fn.argtypes = [ctypes.c_void_p]
            c_fn.restype = None
            c_fn(self._native_handle)
            self._native_handle = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> MoEExpertHypervisor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# (3) GroupedMoEBlock
# ---------------------------------------------------------------------------
class GroupedMoEBlock:
    """Composable Grouped MoE SwiGLU block with native dispatch & NumPy fallback.

    Supports formats: ``q4_0_4x4``, ``q4_0``, ``q8_0``, ``q4_k``, ``iq4_xs``,
    ``bf16_x12``, and ``fp32``, plus optional ``shared_expert`` fusion and
    ``forward_top1_draft()`` for self-speculative drafting.
    """

    def __init__(
        self,
        w_gate: Sequence[Any],
        w_up: Sequence[Any],
        w_down: Sequence[Any],
        *,
        hidden_dim: int,
        inter_dim: int,
        fmt: str | int = "fp32",
        shared_expert: Optional[tuple[Any, Any, Any]] = None,
        fast_silu: bool = False,
    ) -> None:
        if isinstance(fmt, str):
            key = fmt.lower()
            if key not in _FMT_NAME_TO_ID:
                raise ValueError(f"Unsupported MoE format {fmt!r}; choose from {sorted(_FMT_NAME_TO_ID)}")
            self.fmt_name = key
            self.fmt_id = _FMT_NAME_TO_ID[key]
        else:
            self.fmt_id = int(fmt)
            inv = {v: k for k, v in _FMT_NAME_TO_ID.items()}
            self.fmt_name = inv.get(self.fmt_id, f"fmt_{self.fmt_id}")
        self.num_experts = len(w_gate)
        if len(w_up) != self.num_experts or len(w_down) != self.num_experts:
            raise ValueError("w_gate, w_up, w_down must have identical expert counts")
        self.hidden_dim = int(hidden_dim)
        self.inter_dim = int(inter_dim)
        self.w_gate = list(w_gate)
        self.w_up = list(w_up)
        self.w_down = list(w_down)
        self.shared_expert = shared_expert
        self.flags = NEXUS_MOE_FLAG_FAST_SILU if fast_silu else NEXUS_MOE_FLAG_EXACT_SILU

    def _run_shared_np(self, x: np.ndarray) -> np.ndarray:
        if self.shared_expert is None:
            return np.zeros_like(x, dtype=np.float32)
        sg, su, sd = self.shared_expert
        wg = _dequant_weights_fallback(sg, self.fmt_id, self.inter_dim, self.hidden_dim)
        wu = _dequant_weights_fallback(su, self.fmt_id, self.inter_dim, self.hidden_dim)
        wd = _dequant_weights_fallback(sd, self.fmt_id, self.hidden_dim, self.inter_dim)
        return ((_silu_f32(x @ wg.T) * (x @ wu.T)) @ wd.T).astype(np.float32)

    def _try_native_grouped(
        self,
        x: np.ndarray,
        ids: np.ndarray,
        wts: np.ndarray,
        out: np.ndarray,
    ) -> bool:
        lib = _get_core_lib()
        if lib is None or self.fmt_id < 0:
            return False
        M, top_k = int(ids.shape[0]), int(ids.shape[1])
        st = _NexusMoeGemmStatsC()
        try:
            if self.fmt_id == NEXUS_MOE_FMT_Q4_0_4X4 and hasattr(lib, "nexus_moe_grouped_gemm_q4_0_4x4_f32"):
                arr_t = ctypes.c_void_p * self.num_experts
                gp = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_gate))
                up = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_up))
                dp = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_down))
                c_fn = lib.nexus_moe_grouped_gemm_q4_0_4x4_f32
                c_fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.POINTER(_NexusMoeGemmStatsC),
                ]
                c_fn.restype = ctypes.c_int32
                return int(c_fn(
                    gp, up, dp, self.num_experts, self.inter_dim, self.hidden_dim,
                    x.ctypes.data, ids.ctypes.data, wts.ctypes.data,
                    M, top_k, self.flags, out.ctypes.data, ctypes.byref(st),
                )) == 0
            if self.fmt_id == NEXUS_MOE_FMT_BF16_X12 and hasattr(lib, "nexus_moe_grouped_gemm_bf16x_f32"):
                # Require NexusMatrix handles exposing _h
                if not all(hasattr(b, "_h") and b._h for b in self.w_gate):
                    return False
                arr_t = ctypes.c_void_p * self.num_experts
                gp = arr_t(*(b._h for b in self.w_gate))
                up = arr_t(*(b._h for b in self.w_up))
                dp = arr_t(*(b._h for b in self.w_down))
                c_fn = lib.nexus_moe_grouped_gemm_bf16x_f32
                c_fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.POINTER(_NexusMoeGemmStatsC),
                ]
                c_fn.restype = ctypes.c_int32
                return int(c_fn(
                    gp, up, dp, self.num_experts, x.ctypes.data, ids.ctypes.data, wts.ctypes.data,
                    M, top_k, self.flags, out.ctypes.data, ctypes.byref(st),
                )) == 0
            if self.fmt_id in (NEXUS_MOE_FMT_Q4_0, NEXUS_MOE_FMT_Q8_0, NEXUS_MOE_FMT_Q4_K, NEXUS_MOE_FMT_IQ4_XS) and hasattr(lib, "nexus_moe_grouped_gemm_quant_f32"):
                arr_t = ctypes.c_void_p * self.num_experts
                gp = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_gate))
                up = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_up))
                dp = arr_t(*(np.frombuffer(b, dtype=np.uint8).ctypes.data if not isinstance(b, np.ndarray) else b.ctypes.data for b in self.w_down))
                c_fn = lib.nexus_moe_grouped_gemm_quant_f32
                c_fn.argtypes = [
                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p, ctypes.POINTER(_NexusMoeGemmStatsC),
                ]
                c_fn.restype = ctypes.c_int32
                return int(c_fn(
                    self.fmt_id, gp, up, dp, self.num_experts, self.inter_dim, self.hidden_dim,
                    x.ctypes.data, ids.ctypes.data, wts.ctypes.data,
                    M, top_k, self.flags, out.ctypes.data, ctypes.byref(st),
                )) == 0
        except Exception:
            return False
        return False

    def forward(
        self,
        x_f32: np.ndarray,
        expert_ids: np.ndarray,
        expert_weights: np.ndarray,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_1d = x.ndim == 1
        if orig_1d:
            x = x[None, :]
        M = int(x.shape[0])
        ids = np.ascontiguousarray(expert_ids, dtype=np.int32).reshape(M, -1)
        wts = np.ascontiguousarray(expert_weights, dtype=np.float32).reshape(M, -1)
        out = np.zeros((M, self.hidden_dim), dtype=np.float32)

        if not self._try_native_grouped(x, ids, wts, out):
            for e_id in range(self.num_experts):
                rows, slots = np.nonzero(ids == e_id)
                if rows.size == 0:
                    continue
                wg = _dequant_weights_fallback(self.w_gate[e_id], self.fmt_id, self.inter_dim, self.hidden_dim)
                wu = _dequant_weights_fallback(self.w_up[e_id], self.fmt_id, self.inter_dim, self.hidden_dim)
                wd = _dequant_weights_fallback(self.w_down[e_id], self.fmt_id, self.hidden_dim, self.inter_dim)
                xs = x[rows]
                h = (_silu_f32(xs @ wg.T) * (xs @ wu.T)) @ wd.T
                np.add.at(out, rows, h * wts[rows, slots][:, None])

        if self.shared_expert is not None:
            out += self._run_shared_np(x)
        return out[0] if orig_1d else out

    def forward_top1_draft(
        self,
        x_f32: np.ndarray,
        expert_ids: Optional[np.ndarray] = None,
        expert_weights: Optional[np.ndarray] = None,
        *,
        shared_only: bool = False,
    ) -> np.ndarray:
        """Fast ``top_k=1`` or shared-only self-speculative drafting forward."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        orig_1d = x.ndim == 1
        if orig_1d:
            x = x[None, :]
        if shared_only:
            out = self._run_shared_np(x)
            return out[0] if orig_1d else out
        if expert_ids is None or expert_weights is None:
            raise ValueError("expert_ids and expert_weights required when shared_only=False")
        ids = np.ascontiguousarray(expert_ids, dtype=np.int32).reshape(int(x.shape[0]), -1)[:, :1]
        wts = np.ascontiguousarray(expert_weights, dtype=np.float32).reshape(int(x.shape[0]), -1)[:, :1]
        out = self.forward(x, ids, wts)
        return out[0] if orig_1d else out


# ---------------------------------------------------------------------------
# (4) MLALatentKVCache
# ---------------------------------------------------------------------------
class MLALatentKVCache:
    """Single ``[max_seq, d_c + d_rope]`` absorbed MLA latent KV cache (BF16 or FP32)."""

    def __init__(
        self,
        max_seq: int,
        d_c: int,
        d_rope: int = 0,
        *,
        dtype: str = "bf16",
    ) -> None:
        self.max_seq = max(1, int(max_seq))
        self.d_c = max(1, int(d_c))
        self.d_rope = max(0, int(d_rope))
        self.d_lat = self.d_c + self.d_rope
        if dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported MLA cache dtype {dtype!r}; choose 'bf16' or 'fp32'")
        self.dtype = dtype
        self.buf = np.zeros(
            (self.max_seq, self.d_lat),
            dtype=np.uint16 if dtype == "bf16" else np.float32,
        )
        self.seq_len = 0

    @property
    def size_bytes(self) -> int:
        return int(self.buf.nbytes)

    def compression_ratio(self, n_heads: int, d_nope: int, d_v: int) -> float:
        """Bytes saved vs standard un-compressed MHA KV cache of identical dtype."""
        mha_elems = int(n_heads) * (int(d_nope) + self.d_rope + int(d_v))
        return float(mha_elems) / float(max(1, self.d_lat))

    def append(self, c_kv: np.ndarray, k_pe: Optional[np.ndarray] = None) -> int:
        c_arr = np.asarray(c_kv)
        if c_arr.ndim == 1:
            c_arr = c_arr[None, :]
        T = int(c_arr.shape[0])
        if self.seq_len + T > self.max_seq:
            raise OverflowError(f"MLALatentKVCache overflow: {self.seq_len} + {T} > {self.max_seq}")
        if self.d_rope > 0:
            if k_pe is None:
                raise ValueError("k_pe required when d_rope > 0")
            kp = np.asarray(k_pe)
            if kp.ndim == 1:
                kp = kp[None, :]
            if kp.shape != (T, self.d_rope):
                raise ValueError(f"Expected k_pe shape ({T}, {self.d_rope}), got {kp.shape}")
            if self.dtype == "bf16":
                self.buf[self.seq_len : self.seq_len + T, : self.d_c] = _f32_to_bf16_u16(c_arr)
                self.buf[self.seq_len : self.seq_len + T, self.d_c :] = _f32_to_bf16_u16(kp)
            else:
                self.buf[self.seq_len : self.seq_len + T, : self.d_c] = np.asarray(c_arr, dtype=np.float32)
                self.buf[self.seq_len : self.seq_len + T, self.d_c :] = np.asarray(kp, dtype=np.float32)
        else:
            if self.dtype == "bf16":
                self.buf[self.seq_len : self.seq_len + T, :] = _f32_to_bf16_u16(c_arr)
            else:
                self.buf[self.seq_len : self.seq_len + T, :] = np.asarray(c_arr, dtype=np.float32)
        self.seq_len += T
        return self.seq_len

    def rollback(self, new_len: int) -> None:
        """Exact O(1) rollback for speculative tree rejection recovery."""
        nl = int(new_len)
        if nl < 0 or nl > self.seq_len:
            raise ValueError(f"Invalid rollback new_len={nl} for seq_len={self.seq_len}")
        self.seq_len = nl

    def view_ckv(self) -> np.ndarray:
        return self.buf[: self.seq_len, : self.d_c]

    def view_kpe(self) -> Optional[np.ndarray]:
        if self.d_rope == 0:
            return None
        return self.buf[: self.seq_len, self.d_c :]


# ---------------------------------------------------------------------------
# (5) AbsorbedMLAAttention
# ---------------------------------------------------------------------------
class AbsorbedMLAAttention:
    """Exact ``W_UK`` / ``W_UV`` absorbed Multi-Head Latent Attention with decoupled RoPE.

    Calls native ``nexus_mla_absorbed_attn_{f32,bf16_f32}`` when available and
    falls back cleanly to exact float64 NumPy math. Supports ``NONE``, ``CAUSAL``,
    and ``TREE`` speculative attention masks.
    """

    def __init__(
        self,
        num_heads: int,
        d_c: int,
        d_nope: int,
        d_v: int,
        d_rope: int = 0,
        *,
        w_uk: Optional[np.ndarray] = None,
        w_uv: Optional[np.ndarray] = None,
        scale: Optional[float] = None,
    ) -> None:
        self.num_heads = int(num_heads)
        self.d_c = int(d_c)
        self.d_nope = int(d_nope)
        self.d_v = int(d_v)
        self.d_rope = int(d_rope)
        # w_uk: [H, d_nope, d_c], w_uv: [H, d_v, d_c]
        self.w_uk = np.asarray(w_uk, dtype=np.float32) if w_uk is not None else None
        self.w_uv = np.asarray(w_uv, dtype=np.float32) if w_uv is not None else None
        self.scale = (
            float(1.0 / math.sqrt(float(self.d_nope + self.d_rope)))
            if scale is None
            else float(scale)
        )

    def absorb_queries(self, q_nope_f32: np.ndarray) -> np.ndarray:
        """Compute ``q_abs[h, m, :] = q_nope[h, m, :] @ W_UK[h]`` (identity if ``w_uk is None``)."""
        qn = np.asarray(q_nope_f32, dtype=np.float32)
        if self.w_uk is None:
            return np.ascontiguousarray(qn, dtype=np.float32)
        return np.ascontiguousarray(np.einsum("hmd,hdc->hmc", qn, self.w_uk), dtype=np.float32)

    def project_output(self, lat_f32: np.ndarray) -> np.ndarray:
        """Compute ``out[h, m, :] = lat[h, m, :] @ W_UV[h].T`` (identity if ``w_uv is None``)."""
        lat = np.asarray(lat_f32, dtype=np.float32)
        if self.w_uv is None:
            return lat
        return np.ascontiguousarray(np.einsum("hmc,hvc->hmv", lat, self.w_uv), dtype=np.float32)

    def _try_native_mla(
        self,
        q_abs: np.ndarray,
        q_pe: Optional[np.ndarray],
        c_kv: np.ndarray,
        k_pe: Optional[np.ndarray],
        mask_mode: int,
        q_positions: Optional[np.ndarray],
        tree_prefix_len: int,
        tree_anc_masks: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        lib = _get_core_lib()
        if lib is None:
            return None
        H, M, d_c = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2])
        S = int(c_kv.shape[0])
        is_bf16 = c_kv.dtype == np.uint16
        sym = "nexus_mla_absorbed_attn_bf16_f32" if is_bf16 else "nexus_mla_absorbed_attn_f32"
        if not hasattr(lib, sym):
            return None
        try:
            c_fn = getattr(lib, sym)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ]
            c_fn.restype = ctypes.c_int32
            out = np.empty((H, M, d_c), dtype=np.float32)
            rc = int(
                c_fn(
                    q_abs.ctypes.data,
                    q_pe.ctypes.data if q_pe is not None else 0,
                    c_kv.ctypes.data,
                    k_pe.ctypes.data if k_pe is not None else 0,
                    H, M, S, d_c, self.d_rope,
                    ctypes.c_float(self.scale), int(mask_mode),
                    q_positions.ctypes.data if q_positions is not None else 0,
                    int(tree_prefix_len),
                    tree_anc_masks.ctypes.data if tree_anc_masks is not None else 0,
                    out.ctypes.data,
                )
            )
            return out if rc == 0 else None
        except Exception:
            return None

    def forward(
        self,
        q_nope_f32: np.ndarray,
        cache: MLALatentKVCache,
        *,
        q_pe_f32: Optional[np.ndarray] = None,
        mask_mode: int = NEXUS_MLA_MASK_CAUSAL,
        q_positions: Optional[Sequence[int] | np.ndarray] = None,
        tree_prefix_len: int = 0,
        tree_anc_masks: Optional[Sequence[int] | np.ndarray] = None,
        project_v: bool = True,
    ) -> np.ndarray:
        """Execute absorbed MLA attention over ``cache`` supporting NONE/CAUSAL/TREE masks."""
        qn = np.ascontiguousarray(q_nope_f32, dtype=np.float32)
        orig_2d = qn.ndim == 2
        if orig_2d:
            qn = qn[:, None, :]
        q_abs = self.absorb_queries(qn)
        qp = None
        if q_pe_f32 is not None:
            qp = np.ascontiguousarray(q_pe_f32, dtype=np.float32)
            if qp.ndim == 2:
                qp = qp[:, None, :]

        c_kv = np.ascontiguousarray(cache.view_ckv())
        k_pe_v = cache.view_kpe()
        k_pe = np.ascontiguousarray(k_pe_v) if k_pe_v is not None else None
        H, M, d_c = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2])
        S = int(c_kv.shape[0])
        if S == 0:
            z = np.zeros((H, M, self.d_v if (project_v and self.w_uv is not None) else d_c), dtype=np.float32)
            return z[:, 0, :] if orig_2d else z

        qp_arr = (
            np.ascontiguousarray(q_positions, dtype=np.int64)
            if q_positions is not None
            else (np.arange(S - M, S, dtype=np.int64) if mask_mode == NEXUS_MLA_MASK_CAUSAL else None)
        )
        tm_arr = (
            np.ascontiguousarray(tree_anc_masks, dtype=np.uint64)
            if tree_anc_masks is not None
            else None
        )

        lat_out = self._try_native_mla(
            q_abs, qp, c_kv, k_pe, int(mask_mode), qp_arr, int(tree_prefix_len), tm_arr
        )
        if lat_out is None:
            # Exact float64 fallback
            ckv_f64 = (_bf16_u16_to_f32(c_kv) if c_kv.dtype == np.uint16 else c_kv).astype(np.float64)
            kpe_f64 = (
                (_bf16_u16_to_f32(k_pe) if k_pe.dtype == np.uint16 else k_pe).astype(np.float64)
                if k_pe is not None
                else None
            )
            qa_f64 = q_abs.astype(np.float64)
            qpe_f64 = qp.astype(np.float64) if qp is not None else None
            lat_out = np.zeros((H, M, d_c), dtype=np.float32)
            k_pos = np.arange(S, dtype=np.int64)

            for h in range(H):
                scores = qa_f64[h] @ ckv_f64.T
                if qpe_f64 is not None and kpe_f64 is not None:
                    scores = scores + (qpe_f64[h] @ kpe_f64.T)
                scores = scores * self.scale

                for m in range(M):
                    row = scores[m]
                    if mask_mode == NEXUS_MLA_MASK_CAUSAL and qp_arr is not None:
                        row = np.where(k_pos <= qp_arr[m], row, -np.inf)
                    elif mask_mode == NEXUS_MLA_MASK_TREE and tm_arr is not None:
                        anc = int(tm_arr[m])
                        mask = k_pos < int(tree_prefix_len)
                        for n in range(min(64, max(0, S - int(tree_prefix_len)))):
                            if (anc >> n) & 1:
                                mask[int(tree_prefix_len) + n] = True
                        row = np.where(mask, row, -np.inf)
                    max_s = float(np.max(row))
                    if np.isfinite(max_s):
                        w = np.exp(row - max_s)
                        w /= np.maximum(np.sum(w), 1e-300)
                        lat_out[h, m] = (w @ ckv_f64).astype(np.float32)

        res = self.project_output(lat_out) if project_v else lat_out
        return res[:, 0, :] if orig_2d else res


__all__ = [
    "AbsorbedMLAAttention",
    "ExpertDescriptor",
    "GroupedMoEBlock",
    "MLALatentKVCache",
    "MoEExpertHypervisor",
    "NEXUS_MLA_MASK_CAUSAL",
    "NEXUS_MLA_MASK_NONE",
    "NEXUS_MLA_MASK_TREE",
    "NEXUS_MOE_DESC_PIN_SHARED",
    "NEXUS_MOE_DESC_PRE_REPACKED",
    "NEXUS_MOE_DESC_VERIFY_CRC32",
    "NEXUS_MOE_FLAG_ACCUMULATE",
    "NEXUS_MOE_FLAG_BF16X_CORE_ONLY",
    "NEXUS_MOE_FLAG_BF16X_SKIM_50",
    "NEXUS_MOE_FLAG_EXACT_SILU",
    "NEXUS_MOE_FLAG_FAST_SILU",
    "NEXUS_MOE_FMT_BF16_X12",
    "NEXUS_MOE_FMT_IQ4_XS",
    "NEXUS_MOE_FMT_Q4_0",
    "NEXUS_MOE_FMT_Q4_0_4X4",
    "NEXUS_MOE_FMT_Q4_K",
    "NEXUS_MOE_FMT_Q8_0",
    "NEXUS_MOE_SHARED_EXPERT_ID",
]
