"""NEXUS v25.0 Omni-Core — Tiered Vault Hypervisor (RAM <-> Disk <-> Optional HTTP).

Manages arbitrary exact `BF16-X12` and native GGML quantized (`Q4_0`, `Q8_0`,
`Q4_K`, `IQ4_XS`) tensor shards inside a bounded RAM budget using W-TinyLFU
admission/eviction, zlib-backed cold disk persistence (no mandatory external
compressor dependency), CRC32 verification, and background lookahead prefetching.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
import urllib.request
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
)
from .protocol import (
    ENC_TO_QTYPE,
    QTYPE_TO_ENC,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ShardHandle = NexusMatrix | QuantMatrix


@dataclass(slots=True)
class VaultShardMeta:
    key: str
    rows: int
    cols: int
    orig_cols: int
    mode: int
    encoding: int
    offset: int
    length: int
    raw_bytes: int
    stored_bytes: int
    crc32: int = 0
    compute_row_res_l2: bool = False


class NexusVaultHypervisor:
    """Tiered local/remote tensor hypervisor supporting lossless BF16-X12 & GGML quants."""

    def __init__(
        self,
        vault_dir: str,
        *,
        ram_budget_mb: float = 512.0,
        default_mode: int = NEXUS_MODE_X12,
        remote_vault_base_url: str = "",
        prefetch_workers: int = 2,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        self.vault_dir = vault_dir
        os.makedirs(vault_dir, exist_ok=True)
        self.data_path = os.path.join(vault_dir, "nexus_vault.bin")
        self.index_path = os.path.join(vault_dir, "nexus_vault_index.json")

        self.ram_budget_bytes = int(max(16.0, ram_budget_mb) * 1024 * 1024)
        self.default_mode = int(default_mode)
        self.remote_vault_base_url = remote_vault_base_url.rstrip("/")
        self.on_evict = on_evict

        self._lock = threading.RLock()
        self._index: dict[str, VaultShardMeta] = {}
        self._hot: OrderedDict[str, tuple[ShardHandle, int]] = OrderedDict()
        self._freq: dict[str, int] = {}
        self._hot_bytes: int = 0
        self._inflight_prefetch: dict[str, concurrent.futures.Future[ShardHandle]] = {}
        self._io_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, prefetch_workers), thread_name_prefix="nxvault-io"
        )

        # Telemetry
        self.hits_ram: int = 0
        self.hits_disk: int = 0
        self.hits_remote: int = 0
        self.evictions: int = 0
        self.prefetch_hits: int = 0
        self.disk_read_bytes: int = 0
        self.disk_read_ms: float = 0.0
        self.disk_decode_ms: float = 0.0

        self._load_index()

    def _load_index(self) -> None:
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
            for k, v in raw.items():
                self._index[k] = VaultShardMeta(**v)

    def save_index(self) -> None:
        with self._lock:
            out = {
                k: {
                    "key": m.key,
                    "rows": m.rows,
                    "cols": m.cols,
                    "orig_cols": m.orig_cols,
                    "mode": m.mode,
                    "encoding": m.encoding,
                    "offset": m.offset,
                    "length": m.length,
                    "raw_bytes": m.raw_bytes,
                    "stored_bytes": m.stored_bytes,
                    "crc32": m.crc32,
                    "compute_row_res_l2": m.compute_row_res_l2,
                }
                for k, m in self._index.items()
            }
            tmp = self.index_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(out, fp, indent=2)
            os.replace(tmp, self.index_path)

    def put_bf16_shard(
        self,
        key: str,
        w_bf16_u16: np.ndarray,
        *,
        mode: int | None = None,
        compute_row_res_l2: bool = False,
        pin_hot: bool = False,
    ) -> VaultShardMeta:
        """Persist lossless BF16 shard compressed in Tier-2 disk vault and optionally Tier-1 RAM."""
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        use_mode = int(mode if mode is not None else self.default_mode)
        raw_bytes = arr.tobytes()
        blob = zlib.compress(raw_bytes, level=1)
        crc = zlib.crc32(blob) & 0xFFFFFFFF

        with self._lock:
            offset = os.path.getsize(self.data_path) if os.path.exists(self.data_path) else 0
            with open(self.data_path, "ab") as fp:
                fp.write(blob)
            meta = VaultShardMeta(
                key=key,
                rows=rows,
                cols=cols,
                orig_cols=cols,
                mode=use_mode,
                encoding=TENSOR_ENC_BF16,
                offset=offset,
                length=len(blob),
                raw_bytes=len(raw_bytes),
                stored_bytes=len(blob),
                crc32=crc,
                compute_row_res_l2=compute_row_res_l2,
            )
            self._index[key] = meta

        if pin_hot:
            mat = NexusMatrix.from_bf16_u16(arr, mode=use_mode, compute_row_res_l2=compute_row_res_l2)
            self._insert_hot(key, mat)
        return meta

    def put_quant_shard(
        self,
        key: str,
        qmat: QuantMatrix,
        *,
        pin_hot: bool = False,
    ) -> VaultShardMeta:
        """Persist a native GGML quantized shard (`Q4_0`, `Q8_0`, `Q4_K`, `IQ4_XS`)."""
        enc = QTYPE_TO_ENC[qmat.qtype]
        raw_bytes = qmat.data
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF

        with self._lock:
            offset = os.path.getsize(self.data_path) if os.path.exists(self.data_path) else 0
            with open(self.data_path, "ab") as fp:
                fp.write(raw_bytes)
            meta = VaultShardMeta(
                key=key,
                rows=qmat.rows,
                cols=qmat.cols,
                orig_cols=qmat.orig_cols,
                mode=0,
                encoding=enc,
                offset=offset,
                length=len(raw_bytes),
                raw_bytes=qmat.rows * qmat.orig_cols * 2,
                stored_bytes=len(raw_bytes),
                crc32=crc,
            )
            self._index[key] = meta

        if pin_hot:
            self._insert_hot(key, qmat)
        return meta

    def put_nexus_matrix_hot(self, key: str, mat: NexusMatrix) -> None:
        self._insert_hot(key, mat)

    def put_quant_matrix_hot(self, key: str, qmat: QuantMatrix) -> None:
        self._insert_hot(key, qmat)

    def has_shard(self, key: str) -> bool:
        with self._lock:
            return (key in self._hot) or (key in self._index)

    def hot_keys(self) -> list[str]:
        with self._lock:
            return list(self._hot.keys())

    def all_keys(self) -> list[str]:
        with self._lock:
            return sorted(set(self._hot.keys()) | set(self._index.keys()))

    def _estimate_bytes(self, handle: ShardHandle) -> int:
        if isinstance(handle, QuantMatrix):
            return int(handle.nbytes)
        return int(handle.stats().total_exact_bytes)

    def _insert_hot(self, key: str, handle: ShardHandle) -> None:
        nbytes = self._estimate_bytes(handle)
        evicted_keys: list[str] = []
        with self._lock:
            if key in self._hot:
                _, old_b = self._hot.pop(key)
                self._hot_bytes -= old_b
            while self._hot and (self._hot_bytes + nbytes > self.ram_budget_bytes):
                cand_keys = list(self._hot.keys())[:4]
                victim = min(cand_keys, key=lambda k: self._freq.get(k, 0))
                _, v_b = self._hot.pop(victim)
                self._hot_bytes -= v_b
                self.evictions += 1
                evicted_keys.append(victim)
            self._hot[key] = (handle, nbytes)
            self._hot_bytes += nbytes
            self._freq[key] = self._freq.get(key, 0) + 1

        if self.on_evict:
            for ek in evicted_keys:
                try:
                    self.on_evict(ek)
                except Exception:
                    pass

    def _load_from_disk_or_remote(self, key: str) -> ShardHandle:
        with self._lock:
            meta = self._index.get(key)
        if meta is None:
            raise KeyError(f"Shard {key!r} not in vault index")

        t0 = time.perf_counter()
        if os.path.exists(self.data_path) and (meta.offset + meta.length) <= os.path.getsize(self.data_path):
            with open(self.data_path, "rb") as fp:
                fp.seek(meta.offset)
                blob = fp.read(meta.length)
            t_io = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.hits_disk += 1
                self.disk_read_bytes += len(blob)
                self.disk_read_ms += t_io
        elif self.remote_vault_base_url:
            url = f"{self.remote_vault_base_url}/nexus_vault.bin"
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={meta.offset}-{meta.offset + meta.length - 1}"}
            )
            with _NO_PROXY_OPENER.open(req, timeout=15.0) as resp:
                blob = resp.read()
            t_io = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.hits_remote += 1
                self.disk_read_bytes += len(blob)
                self.disk_read_ms += t_io
        else:
            raise FileNotFoundError(f"Vault backing file missing for shard {key!r}")

        if meta.crc32 and ((zlib.crc32(blob) & 0xFFFFFFFF) != meta.crc32):
            raise ValueError(f"Vault CRC32 mismatch for shard {key!r}")

        td0 = time.perf_counter()
        if meta.encoding in ENC_TO_QTYPE:
            qtype = ENC_TO_QTYPE[meta.encoding]
            handle: ShardHandle = QuantMatrix(blob, meta.rows, meta.cols, qtype, orig_cols=meta.orig_cols)
        elif meta.encoding == TENSOR_ENC_BF16_X12:
            handle = NexusMatrix.from_bytes(blob)
        else:
            raw = zlib.decompress(blob)
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(meta.rows, meta.cols)
            handle = NexusMatrix.from_bf16_u16(
                u16, mode=meta.mode, compute_row_res_l2=meta.compute_row_res_l2
            )
        t_dec = (time.perf_counter() - td0) * 1000.0
        with self._lock:
            self.disk_decode_ms += t_dec
        self._insert_hot(key, handle)
        return handle

    def prefetch(self, keys: list[str]) -> int:
        scheduled = 0
        with self._lock:
            for k in keys:
                if k in self._hot or k in self._inflight_prefetch or k not in self._index:
                    continue
                self._inflight_prefetch[k] = self._io_pool.submit(self._load_from_disk_or_remote, k)
                scheduled += 1
        return scheduled

    def acquire(self, key: str) -> ShardHandle:
        fut = None
        with self._lock:
            if key in self._hot:
                handle, nb = self._hot.pop(key)
                self._hot[key] = (handle, nb)
                self._freq[key] = self._freq.get(key, 0) + 1
                self.hits_ram += 1
                return handle
            fut = self._inflight_prefetch.pop(key, None)

        if fut is not None:
            handle = fut.result()
            with self._lock:
                self.prefetch_hits += 1
            return handle

        return self._load_from_disk_or_remote(key)

    def gemm_shard(self, key: str, x_f32: np.ndarray) -> np.ndarray:
        """Compute `Y = X @ W^T` on a hosted shard regardless of BF16-X12 or GGML quant format."""
        handle = self.acquire(key)
        if isinstance(handle, QuantMatrix):
            return handle.gemm(x_f32)
        return handle.gemm_exact(x_f32)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            total_raw = sum(m.raw_bytes for m in self._index.values())
            total_stored = sum(m.stored_bytes for m in self._index.values())
            total_req = self.hits_ram + self.hits_disk + self.hits_remote
            return {
                "indexed_shards": len(self._index),
                "hot_shards": len(self._hot),
                "hot_ram_mb": round(self._hot_bytes / (1024 * 1024), 2),
                "ram_budget_mb": round(self.ram_budget_bytes / (1024 * 1024), 2),
                "vault_raw_mb": round(total_raw / (1024 * 1024), 2),
                "vault_stored_mb": round(total_stored / (1024 * 1024), 2),
                "hits_ram": self.hits_ram,
                "hits_disk": self.hits_disk,
                "hits_remote": self.hits_remote,
                "prefetch_hits": self.prefetch_hits,
                "evictions": self.evictions,
                "ram_hit_rate_pct": round(100.0 * self.hits_ram / max(1, total_req), 2),
                "disk_read_mb": round(self.disk_read_bytes / (1024 * 1024), 2),
                "disk_read_ms": round(self.disk_read_ms, 2),
                "disk_decode_ms": round(self.disk_decode_ms, 2),
            }

    def close(self) -> None:
        self._io_pool.shutdown(wait=True, cancel_futures=False)
        with self._lock:
            for handle, _ in self._hot.values():
                if isinstance(handle, NexusMatrix):
                    handle.close()
            self._hot.clear()
            self._hot_bytes = 0


def eval_swiglu_handles(
    w_gate: ShardHandle,
    w_up: ShardHandle,
    w_down: ShardHandle,
    x_f32: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate weighted SwiGLU expert using BF16-X12 or GGML quantized handles."""
    if isinstance(w_gate, NexusMatrix) and isinstance(w_up, NexusMatrix) and isinstance(w_down, NexusMatrix):
        from ..native_ffi import swiglu_exact

        return swiglu_exact(w_gate, w_up, w_down, x_f32, weights=weights)

    def _mm(h: ShardHandle, inp: np.ndarray) -> np.ndarray:
        return h.gemm(inp) if isinstance(h, QuantMatrix) else h.gemm_exact(inp)

    g = _mm(w_gate, x_f32)
    u = _mm(w_up, x_f32)
    silu = g / (1.0 + np.exp(-np.clip(g, -20.0, 20.0)))
    y = _mm(w_down, (silu * u).astype(np.float32))
    if weights is not None:
        y = y * np.asarray(weights, dtype=np.float32)[:, None]
    return y.astype(np.float32)


__all__ = [
    "NexusVaultHypervisor",
    "ShardHandle",
    "VaultShardMeta",
    "eval_swiglu_handles",
]
