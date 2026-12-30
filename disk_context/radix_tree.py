"""Crash-safe persistent Blake2b-128 Radix Prefix Tree for disk-backed KV pages.

Maps chained token-block hashes to ``layer_idx -> page_id`` entries inside
``LbaKvVault``. Persisted atomically to ``kv_radix.nxrt`` inside ``vault_dir``
with ``fsync`` before ``os.replace`` and an embedded CRC32 integrity check
(zero pickle usage). Supports recursive descendant eviction and mode-safe load.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import sys
import threading
import time
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .codecs import KVCacheCorruptionError, _get_core_lib, _get_ctypes_fn

_CHAIN_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
]

RADIX_FILENAME = "kv_radix.nxrt"
_RADIX_MAGIC = b"NXRT2900"
_RADIX_HDR = struct.Struct("<8sII")  # magic, payload_len, payload_crc32


def _blake2b_128(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _fsync_fd(fd: int) -> None:
    if os.name == "nt":
        return
    if sys.platform == "darwin":
        try:
            import fcntl

            fullfsync = getattr(fcntl, "F_FULLFSYNC", 51)
            fcntl.fcntl(fd, fullfsync)
            return
        except OSError:
            pass
    if hasattr(os, "fsync"):
        os.fsync(fd)


def _fsync_dir(dir_path: Path) -> None:
    if os.name == "nt" or not hasattr(os, "fsync"):
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            _fsync_fd(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


@dataclass
class PrefixMatch:
    """Result returned by ``DiskPrefixRadixTree.match_prefix(token_ids)``."""

    matched_tokens: int
    block_hashes: list[bytes] = field(default_factory=list)
    layer_pages: dict[int, list[int]] = field(default_factory=dict)


@dataclass(slots=True)
class _RadixNode:
    block_hash: bytes
    parent_hash: bytes
    num_tokens: int
    layer_pages: dict[int, int] = field(default_factory=dict)
    pin_count: int = 0
    last_access_ns: int = 0


class DiskPrefixRadixTree:
    """Blake2b-128 chained block-hash radix index persisted to ``kv_radix.nxrt``."""

    def __init__(
        self,
        vault_dir: str | os.PathLike[str],
        *,
        model_fingerprint: str = "generic",
        page_size: int = 64,
        kv_mode: str = "bf16_exact",
        on_pin: Optional[Callable[[int], None]] = None,
        on_unpin: Optional[Callable[[int], None]] = None,
        read_only: bool = False,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.path = self.vault_dir / RADIX_FILENAME
        self.model_fingerprint = str(model_fingerprint)
        self.page_size = max(1, int(page_size))
        self.kv_mode = str(kv_mode)
        self.read_only = bool(read_only)
        self._on_pin = on_pin
        self._on_unpin = on_unpin

        self.root_hash = _blake2b_128(
            b"NXKV_V29"
            + self.model_fingerprint.encode("utf-8")
            + struct.pack("<I", self.page_size)
            + self.kv_mode.encode("utf-8")
        )

        self._lock = threading.RLock()
        self._nodes: dict[bytes, _RadixNode] = {}
        self._children: dict[bytes, set[bytes]] = {}
        self._page_to_refs: dict[int, list[tuple[bytes, int]]] = {}
        self._preserve_foreign: bool = False
        self._dirty = False

        if self.path.is_file():
            self._load()

    def _chain_hash(self, parent_hash: bytes, block_tokens: Sequence[int]) -> bytes:
        arr = (
            np.ascontiguousarray(block_tokens, dtype=np.int64).ravel()
            if isinstance(block_tokens, np.ndarray)
            else np.asarray(block_tokens, dtype=np.int64).ravel()
        )
        n = int(arr.size)
        if n > 0:
            lib = _get_core_lib()
            c_fn = (
                _get_ctypes_fn(lib, "nexus_prefix_chain_blake2b128", ctypes.c_int32, _CHAIN_ARGTYPES)
                if lib is not None and hasattr(lib, "nexus_prefix_chain_blake2b128")
                else None
            )
            if c_fn is not None and len(parent_hash) == 16:
                out16 = np.empty(16, dtype=np.uint8)
                n_blk = ctypes.c_uint32(0)
                ph_arr = np.frombuffer(parent_hash, dtype=np.uint8)
                rc = int(c_fn(ph_arr.ctypes.data, arr.ctypes.data, n, n, out16.ctypes.data, ctypes.byref(n_blk)))
                if rc == 0 and int(n_blk.value) == 1:
                    return out16.tobytes()
        return _blake2b_128(parent_hash + struct.pack("<I", n) + arr.tobytes())

    def _chunk_tokens(self, token_ids: Sequence[int]) -> list[Sequence[int]]:
        n = len(token_ids)
        return [token_ids[i : i + self.page_size] for i in range(0, n, self.page_size)]

    def match_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        """Walk chained Blake2b-128 block hashes and return the longest cached prefix."""
        chunks = self._chunk_tokens(token_ids)
        if not chunks:
            return PrefixMatch(matched_tokens=0)

        matched_tokens = 0
        hashes: list[bytes] = []
        raw_layer_lists: dict[int, list[int]] = {}
        prev = self.root_hash
        now = time.monotonic_ns()

        with self._lock:
            for chunk in chunks:
                h = self._chain_hash(prev, chunk)
                node = self._nodes.get(h)
                if node is None or node.num_tokens != len(chunk):
                    break
                node.last_access_ns = now
                hashes.append(h)
                matched_tokens += node.num_tokens
                block_idx = len(hashes) - 1
                for li, pid in node.layer_pages.items():
                    lst = raw_layer_lists.get(li)
                    if lst is None:
                        if block_idx == 0:
                            raw_layer_lists[li] = [pid]
                    elif len(lst) == block_idx:
                        lst.append(pid)
                prev = h

        return PrefixMatch(
            matched_tokens=matched_tokens,
            block_hashes=hashes,
            layer_pages=raw_layer_lists,
        )

    def insert_blocks(
        self,
        token_ids: Sequence[int],
        layer_idx: int,
        page_ids: Sequence[int],
    ) -> list[bytes]:
        """Register ``page_ids`` for ``layer_idx`` under chained hashes of ``token_ids``."""
        chunks = self._chunk_tokens(token_ids)
        pids = [int(p) for p in page_ids]
        if len(chunks) != len(pids):
            full_chunks = [c for c in chunks if len(c) == self.page_size]
            if len(full_chunks) == len(pids):
                chunks = full_chunks
            else:
                raise ValueError(
                    f"Block count mismatch: {len(chunks)} token chunks vs {len(pids)} page_ids"
                )

        li = int(layer_idx)
        prev = self.root_hash
        out_hashes: list[bytes] = []
        now = time.monotonic_ns()

        with self._lock:
            for chunk, pid in zip(chunks, pids):
                h = self._chain_hash(prev, chunk)
                node = self._nodes.get(h)
                if node is None:
                    node = _RadixNode(
                        block_hash=h,
                        parent_hash=prev,
                        num_tokens=len(chunk),
                        layer_pages={},
                        pin_count=0,
                        last_access_ns=now,
                    )
                    self._nodes[h] = node
                    self._children.setdefault(prev, set()).add(h)
                old_pid = node.layer_pages.get(li)
                if old_pid is not None and old_pid != pid:
                    self._remove_page_ref_locked(old_pid, h, li)
                node.layer_pages[li] = pid
                node.last_access_ns = now
                self._page_to_refs.setdefault(pid, [])
                if (h, li) not in self._page_to_refs[pid]:
                    self._page_to_refs[pid].append((h, li))
                out_hashes.append(h)
                prev = h
            self._dirty = True
        return out_hashes

    def _remove_page_ref_locked(self, pid: int, h: bytes, li: int) -> None:
        refs = self._page_to_refs.get(pid)
        if refs is not None:
            try:
                refs.remove((h, li))
            except ValueError:
                pass
            if not refs:
                self._page_to_refs.pop(pid, None)

    def _remove_subtree_locked(self, root_h: bytes) -> None:
        """Recursively remove orphaned unpinned descendant nodes while preserving skeleton ancestors of pinned nodes."""
        root_node = self._nodes.get(root_h)
        if root_node is None:
            self._children.pop(root_h, None)
            return

        # Collect full subtree rooted at root_h and keep any pinned node + all its ancestors up to root_h
        subtree: list[bytes] = []
        stack = [root_h]
        keep_set: set[bytes] = set()
        while stack:
            cur_h = stack.pop()
            node = self._nodes.get(cur_h)
            if node is None:
                continue
            subtree.append(cur_h)
            if node.pin_count > 0:
                walk = cur_h
                while walk in self._nodes and walk not in keep_set:
                    keep_set.add(walk)
                    if walk == root_h:
                        break
                    walk = self._nodes[walk].parent_hash
            stack.extend(self._children.get(cur_h, ()))

        # Remove only nodes not in keep_set (post-order: deepest first)
        for cur_h in reversed(subtree):
            if cur_h in keep_set:
                continue
            node = self._nodes.pop(cur_h, None)
            self._children.pop(cur_h, None)
            if node is None:
                continue
            parent_set = self._children.get(node.parent_hash)
            if parent_set is not None:
                parent_set.discard(cur_h)
                if not parent_set:
                    self._children.pop(node.parent_hash, None)
            for li, pid in list(node.layer_pages.items()):
                self._remove_page_ref_locked(pid, cur_h, li)

    def pin_path(self, block_hashes: Sequence[bytes]) -> None:
        """Pin every block node along ``block_hashes`` (and underlying vault pages if wired)."""
        to_pin_pages: list[int] = []
        with self._lock:
            for h in block_hashes:
                node = self._nodes.get(bytes(h))
                if node is None:
                    continue
                node.pin_count += 1
                to_pin_pages.extend(node.layer_pages.values())
                self._dirty = True
        if self._on_pin is not None:
            for pid in to_pin_pages:
                self._on_pin(pid)

    def unpin_path(self, block_hashes: Sequence[bytes]) -> None:
        """Release one pin reference on every block node along ``block_hashes``."""
        to_unpin_pages: list[int] = []
        with self._lock:
            for h in block_hashes:
                node = self._nodes.get(bytes(h))
                if node is None or node.pin_count <= 0:
                    continue
                node.pin_count -= 1
                to_unpin_pages.extend(node.layer_pages.values())
                self._dirty = True
        if self._on_unpin is not None:
            for pid in to_unpin_pages:
                self._on_unpin(pid)

    def evict_page(self, page_id: int) -> None:
        """Remove references to an evicted vault page and recursively prune orphaned descendants."""
        pid = int(page_id)
        with self._lock:
            refs = self._page_to_refs.pop(pid, None)
            if not refs:
                return
            for h, li in refs:
                node = self._nodes.get(h)
                if node is None:
                    continue
                if node.layer_pages.get(li) == pid:
                    node.layer_pages.pop(li, None)
                if not node.layer_pages and node.pin_count == 0:
                    # C10: recursively evict all unpinned descendants rooted at h
                    self._remove_subtree_locked(h)
            self._dirty = True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pinned_nodes = sum(1 for n in self._nodes.values() if n.pin_count > 0)
            total_links = sum(len(n.layer_pages) for n in self._nodes.values())
            return {
                "path": str(self.path),
                "root_hash": self.root_hash.hex(),
                "nodes": len(self._nodes),
                "pinned_nodes": pinned_nodes,
                "layer_page_links": total_links,
                "page_size": self.page_size,
                "kv_mode": self.kv_mode,
                "model_fingerprint": self.model_fingerprint,
                "preserve_foreign_namespace": self._preserve_foreign,
            }

    def save(self) -> None:
        """Atomically persist the radix tree to ``kv_radix.nxrt`` (fsync before replace)."""
        if self.read_only:
            return
        with self._lock:
            if self._preserve_foreign:
                # C10: never silently wipe another mode/page_size radix tree persisted at path
                if self._dirty:
                    warnings.warn(
                        f"Skipping save of {self.path} to preserve existing foreign-namespace radix data "
                        f"(current mode={self.kv_mode!r}, page_size={self.page_size}).",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            payload_obj = {
                "version": 1,
                "root_hash": self.root_hash.hex(),
                "model_fingerprint": self.model_fingerprint,
                "page_size": self.page_size,
                "kv_mode": self.kv_mode,
                "nodes": [
                    {
                        "h": n.block_hash.hex(),
                        "p": n.parent_hash.hex(),
                        "t": n.num_tokens,
                        "lp": {str(k): int(v) for k, v in n.layer_pages.items()},
                        "pin": n.pin_count,
                        "ts": n.last_access_ns,
                    }
                    for n in self._nodes.values()
                ],
            }
            payload = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            hdr = _RADIX_HDR.pack(_RADIX_MAGIC, len(payload), crc)
            tmp = self.path.with_suffix(".nxrt.tmp")
            with open(tmp, "wb") as fp:
                fp.write(hdr)
                fp.write(payload)
                fp.flush()
                _fsync_fd(fp.fileno())
            os.replace(tmp, self.path)
            _fsync_dir(self.vault_dir)
            self._dirty = False

    def _load(self) -> None:
        raw = self.path.read_bytes()
        if len(raw) < _RADIX_HDR.size:
            return
        magic, plen, exp_crc = _RADIX_HDR.unpack_from(raw, 0)
        if magic != _RADIX_MAGIC or _RADIX_HDR.size + plen != len(raw):
            raise KVCacheCorruptionError(f"Invalid radix file header in {self.path}")
        payload = raw[_RADIX_HDR.size :]
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != (exp_crc & 0xFFFFFFFF):
            raise KVCacheCorruptionError(
                f"Radix CRC32 mismatch in {self.path}: actual=0x{actual_crc:08x}, expected=0x{exp_crc:08x}"
            )
        obj = json.loads(payload.decode("utf-8"))
        # C10: mode-safe load — preserve foreign-namespace radix file with warning
        if obj.get("root_hash") != self.root_hash.hex():
            self._preserve_foreign = True
            warnings.warn(
                f"Radix tree namespace mismatch in {self.path}: file has "
                f"(model={obj.get('model_fingerprint')!r}, page_size={obj.get('page_size')}, "
                f"kv_mode={obj.get('kv_mode')!r}), requested "
                f"(model={self.model_fingerprint!r}, page_size={self.page_size}, "
                f"kv_mode={self.kv_mode!r}). Preserving existing file without overwriting.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        with self._lock:
            self._nodes.clear()
            self._children.clear()
            self._page_to_refs.clear()
            for item in obj.get("nodes", []):
                h = bytes.fromhex(item["h"])
                p = bytes.fromhex(item["p"])
                lp = {int(k): int(v) for k, v in item.get("lp", {}).items()}
                node = _RadixNode(
                    block_hash=h,
                    parent_hash=p,
                    num_tokens=int(item["t"]),
                    layer_pages=lp,
                    pin_count=int(item.get("pin", 0)),
                    last_access_ns=int(item.get("ts", 0)),
                )
                self._nodes[h] = node
                self._children.setdefault(p, set()).add(h)
                for li, pid in lp.items():
                    self._page_to_refs.setdefault(pid, []).append((h, li))
            self._dirty = False

    def close(self) -> None:
        if not self.read_only:
            self.save()


__all__ = ["DiskPrefixRadixTree", "PrefixMatch", "RADIX_FILENAME"]
