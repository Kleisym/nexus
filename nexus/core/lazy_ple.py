"""NEXUS v44.0 SINGULARITY — Bounded-RAM Positional Lazy PLE Store.

Serves huge Per-Layer Embedding (PLE) tables straight from disk shards via
positional reads (`native/nexus_hybrid_kernels.cpp` `NexusPleReader`, with an
exact Python direct-seek + bounded `OrderedDict` LRU fallback) so gigabyte-scale
PLE tables consume only a caller-chosen RAM budget (e.g. 16 MiB) instead of
mapping or loading the entire shard into memory.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO, Optional, Sequence

import numpy as np

from ..gguf_loader import GGML_BLOCK_TABLE, GGMLType
from ..native_ffi import (
    NEXUS_QTYPE_IQ1_S,
    NEXUS_QTYPE_IQ2_XS,
    NEXUS_QTYPE_IQ2_XXS,
    NEXUS_QTYPE_IQ3_S,
    NEXUS_QTYPE_IQ4_NL,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q6_K,
    NEXUS_QTYPE_Q8_0,
    NativePleReader,
    _dequant_np,
    bf16_u16_to_f32,
)

_QUANT_DEQUANT_IDS = {
    int(GGMLType.Q4_0): NEXUS_QTYPE_Q4_0,
    int(GGMLType.Q8_0): NEXUS_QTYPE_Q8_0,
    int(GGMLType.Q4_K): NEXUS_QTYPE_Q4_K,
    int(GGMLType.Q6_K): NEXUS_QTYPE_Q6_K,
    int(GGMLType.IQ2_XXS): NEXUS_QTYPE_IQ2_XXS,
    int(GGMLType.IQ2_XS): NEXUS_QTYPE_IQ2_XS,
    int(GGMLType.IQ1_S): NEXUS_QTYPE_IQ1_S,
    int(GGMLType.IQ4_NL): NEXUS_QTYPE_IQ4_NL,
    int(GGMLType.IQ3_S): NEXUS_QTYPE_IQ3_S,
    int(GGMLType.IQ4_XS): NEXUS_QTYPE_IQ4_XS,
}


class LazyPleStore:
    """Bounded-RAM positional Per-Layer Embedding reader backed by disk shard(s)."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        data_offset: int,
        n_rows: int,
        row_elems: int,
        ggml_type: int,
        num_layers: int = 1,
        ple_dim: Optional[int] = None,
        ram_budget_mb: float = 16.0,
        use_native: bool = True,
    ) -> None:
        self.path = Path(path)
        self.data_offset = int(data_offset)
        self.n_rows = int(n_rows)
        self.row_elems = int(row_elems)
        self.ggml_type = int(ggml_type)
        self.num_layers = max(1, int(num_layers))
        if ple_dim is None:
            if self.num_layers > 1 and (self.row_elems % self.num_layers) == 0:
                self.ple_dim = self.row_elems // self.num_layers
            else:
                self.ple_dim = self.row_elems
        else:
            self.ple_dim = int(ple_dim)

        if self.ggml_type not in GGML_BLOCK_TABLE:
            raise ValueError(f"Unsupported PLE ggml_type={self.ggml_type}")
        blk_elems, blk_bytes = GGML_BLOCK_TABLE[self.ggml_type]
        if self.row_elems <= 0 or (self.row_elems % blk_elems) != 0:
            raise ValueError(
                f"PLE row_elems={self.row_elems} not divisible by block size {blk_elems} "
                f"for ggml_type={self.ggml_type}"
            )
        self.row_bytes = (self.row_elems // blk_elems) * blk_bytes
        self.table_disk_bytes = int(self.n_rows) * int(self.row_bytes)
        self.ram_budget_bytes = max(0, int(float(ram_budget_mb) * 1024.0 * 1024.0))

        self._native: Optional[NativePleReader] = None
        if use_native:
            try:
                nr = NativePleReader.open(
                    str(self.path),
                    data_offset=self.data_offset,
                    n_rows=self.n_rows,
                    row_elems=self.row_elems,
                    ggml_type=self.ggml_type,
                    max_cache_bytes=self.ram_budget_bytes,
                )
                if nr is not None and nr.is_native:
                    self._native = nr
            except Exception:
                self._native = None

        self._lock = threading.RLock()
        self._fp: Optional[BinaryIO] = None
        self._max_slots = (self.ram_budget_bytes // self.row_bytes) if self.row_bytes > 0 else 0
        self._lru: OrderedDict[int, bytes] = OrderedDict()
        self._ram_bytes_current = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._disk_bytes_read = 0
        self._closed = False

    @classmethod
    def from_gguf_tensor(
        cls,
        reader: Any,
        tensor_name: str,
        *,
        num_layers: int = 1,
        ple_dim: Optional[int] = None,
        ram_budget_mb: float = 16.0,
        use_native: bool = True,
    ) -> LazyPleStore:
        """Bind directly to a tensor inside a `GGUFReader` or `ShardedGGUFReader` without loading it."""
        if hasattr(reader, "tensor_file_location"):
            shard_path, abs_off, info = reader.tensor_file_location(tensor_name)
        else:
            info = reader.read_tensor_info(tensor_name)
            shard_path = reader.path
            abs_off = int(reader.data_offset) + int(info.offset)
        if not info.dims:
            raise ValueError(f"PLE tensor {tensor_name!r} has empty dims")
        row_elems = int(info.dims[0])
        n_rows = int(np.prod(info.dims[1:])) if len(info.dims) > 1 else 1
        return cls(
            shard_path,
            data_offset=abs_off,
            n_rows=n_rows,
            row_elems=row_elems,
            ggml_type=int(info.ggml_type),
            num_layers=num_layers,
            ple_dim=ple_dim,
            ram_budget_mb=ram_budget_mb,
            use_native=use_native,
        )

    def _decode_raw_row(self, raw: bytes) -> np.ndarray:
        gt = self.ggml_type
        if gt == int(GGMLType.F32):
            return np.frombuffer(raw, dtype="<f4", count=self.row_elems).copy()
        if gt == int(GGMLType.F16):
            return np.frombuffer(raw, dtype="<f2", count=self.row_elems).astype(np.float32)
        if gt == int(GGMLType.BF16):
            return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2", count=self.row_elems).copy())
        if gt in _QUANT_DEQUANT_IDS:
            return _dequant_np(_QUANT_DEQUANT_IDS[gt], raw, 1, self.row_elems)[0]
        raise ValueError(f"Unsupported PLE ggml_type={gt}")

    def _read_rows_py(self, ids: np.ndarray) -> np.ndarray:
        out = np.empty((int(ids.size), self.row_elems), dtype=np.float32)
        with self._lock:
            if self._closed:
                raise RuntimeError("LazyPleStore is closed")
            if self._fp is None:
                self._fp = open(self.path, "rb")
            for i, rid in enumerate(ids.tolist()):
                if rid < 0 or rid >= self.n_rows:
                    raise IndexError(f"PLE row_id {rid} out of range [0, {self.n_rows})")
                cached = self._lru.get(rid)
                if cached is not None:
                    self._lru.move_to_end(rid)
                    self._cache_hits += 1
                    raw = cached
                else:
                    self._cache_misses += 1
                    self._fp.seek(self.data_offset + rid * self.row_bytes)
                    raw = self._fp.read(self.row_bytes)
                    if len(raw) != self.row_bytes:
                        raise EOFError(f"Short PLE read for row {rid} in {self.path}")
                    self._disk_bytes_read += self.row_bytes
                    if self._max_slots > 0:
                        if len(self._lru) >= self._max_slots:
                            _old_k, old_v = self._lru.popitem(last=False)
                            self._ram_bytes_current = max(0, self._ram_bytes_current - len(old_v))
                        self._lru[rid] = raw
                        self._ram_bytes_current += len(raw)
                out[i] = self._decode_raw_row(raw)
        return out

    def lookup(self, token_ids: Sequence[int], layer_idx: Optional[int] = None) -> np.ndarray:
        """Fetch `[T, row_elems]` or per-layer slice `[T, ple_dim]` rows on demand."""
        ids = np.clip(np.asarray([int(t) for t in token_ids], dtype=np.int64), 0, max(0, self.n_rows - 1))
        if ids.size == 0:
            width = self.ple_dim if layer_idx is not None else self.row_elems
            return np.empty((0, width), dtype=np.float32)

        if self._native is not None:
            rows = self._native.read_rows_f32(ids.astype(np.uint32, copy=False))
        else:
            rows = self._read_rows_py(ids)

        if layer_idx is not None and self.row_elems >= self.ple_dim * self.num_layers and self.num_layers > 1:
            li = int(layer_idx) % self.num_layers
            c0 = li * self.ple_dim
            return np.ascontiguousarray(rows[:, c0 : c0 + self.ple_dim])
        if layer_idx is not None and rows.shape[1] > self.ple_dim:
            return np.ascontiguousarray(rows[:, : self.ple_dim])
        return rows

    def stats(self) -> dict[str, Any]:
        if self._native is not None:
            st = self._native.stats()
            ram_cur = int(st.get("ram_bytes_current", 0))
            ram_bud = int(st.get("ram_budget_bytes", self.ram_budget_bytes))
            hits = int(st.get("cache_hits", 0))
            misses = int(st.get("cache_misses", 0))
            disk_r = int(st.get("disk_bytes_read", 0))
            slots = int(st.get("cache_slots", 0))
            backend = "native_ple_reader"
        else:
            with self._lock:
                ram_cur = int(self._ram_bytes_current)
                ram_bud = int(self.ram_budget_bytes)
                hits = int(self._cache_hits)
                misses = int(self._cache_misses)
                disk_r = int(self._disk_bytes_read)
                slots = len(self._lru)
            backend = "python_seek_lru"
        denom = max(1, ram_bud if ram_bud > 0 else max(1, ram_cur))
        return {
            "path": str(self.path),
            "backend": backend,
            "ggml_type": self.ggml_type,
            "n_rows": self.n_rows,
            "row_elems": self.row_elems,
            "ple_dim": self.ple_dim,
            "num_layers": self.num_layers,
            "row_bytes": self.row_bytes,
            "table_disk_bytes": self.table_disk_bytes,
            "ram_bytes_current": ram_cur,
            "ram_budget_bytes": ram_bud,
            "ram_savings_x": round(float(self.table_disk_bytes) / float(denom), 3),
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_slots": slots,
            "disk_bytes_read": disk_r,
        }

    def close(self) -> None:
        if self._native is not None:
            try:
                self._native.close()
            finally:
                self._native = None
        with self._lock:
            self._closed = True
            self._lru.clear()
            self._ram_bytes_current = 0
            if self._fp is not None and not self._fp.closed:
                self._fp.close()
            self._fp = None

    def __enter__(self) -> LazyPleStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["LazyPleStore"]
