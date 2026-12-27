"""Crash-safe persistent Blake2b-128 Radix Prefix Tree for disk-backed KV pages.

Maps chained token-block hashes to ``layer_idx -> page_id`` entries inside
``LbaKvVault``. Persisted atomically to ``kv_radix.nxrt`` inside ``vault_dir``
with an embedded CRC32 integrity check (zero pickle usage).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .codecs import KVCacheCorruptionError

RADIX_FILENAME = "kv_radix.nxrt"
_RADIX_MAGIC = b"NXRT2900"
_RADIX_HDR = struct.Struct("<8sII")  # magic, payload_len, payload_crc32


def _blake2b_128(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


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
        self._page_to_refs: dict[int, list[tuple[bytes, int]]] = {}
        self._dirty = False

        if self.path.is_file():
            self._load()

    def _chain_hash(self, parent_hash: bytes, block_tokens: Sequence[int]) -> bytes:
        arr = np.asarray(block_tokens, dtype=np.int64).ravel()
        return _blake2b_128(parent_hash + struct.pack("<I", int(arr.size)) + arr.tobytes())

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
            # Support callers passing only full blocks when token_ids has a trailing partial block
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
                old_pid = node.layer_pages.get(li)
                if old_pid is not None and old_pid != pid:
                    refs = self._page_to_refs.get(old_pid)
                    if refs is not None:
                        try:
                            refs.remove((h, li))
                        except ValueError:
                            pass
                        if not refs:
                            self._page_to_refs.pop(old_pid, None)
                node.layer_pages[li] = pid
                node.last_access_ns = now
                self._page_to_refs.setdefault(pid, [])
                if (h, li) not in self._page_to_refs[pid]:
                    self._page_to_refs[pid].append((h, li))
                out_hashes.append(h)
                prev = h
            self._dirty = True
        return out_hashes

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
        """Remove references to an evicted vault page so prefix matches never dangle."""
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
                    self._nodes.pop(h, None)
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
            }

    def save(self) -> None:
        """Atomically persist the radix tree to ``kv_radix.nxrt``."""
        if self.read_only:
            return
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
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
            os.replace(tmp, self.path)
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
        # Only restore nodes if the namespace (model_fingerprint, page_size, kv_mode) matches
        if obj.get("root_hash") != self.root_hash.hex():
            return
        with self._lock:
            self._nodes.clear()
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
                for li, pid in lp.items():
                    self._page_to_refs.setdefault(pid, []).append((h, li))
            self._dirty = False

    def close(self) -> None:
        if not self.read_only:
            self.save()


__all__ = ["DiskPrefixRadixTree", "PrefixMatch", "RADIX_FILENAME"]
