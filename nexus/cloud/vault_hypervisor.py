"""NEXUS v28.0 OMNI-SINGULARITY — Tiered Vault Hypervisor (RAM <-> NXAR Disk <-> Optional HTTP).

Manages exact `BF16-X12` and native GGML quantized (`Q4_0`, `Q8_0`, `Q4_K`,
`IQ4_XS`) tensor shards plus lossless `NXAR` blobs inside a bounded RAM budget
using W-TinyLFU admission/eviction, lazy/composed `nexus.nexter.NxarVault` +
`EntropyGate` + `ThrashGuardFSM` (graceful raw/zlib fallback when `nxar_vault`
is unavailable), CRC32 verification, and background lookahead prefetching.
"""

from __future__ import annotations

import base64
import concurrent.futures
import importlib
import itertools
import json
import os
import threading
import time
import urllib.request
import weakref
import zlib
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..core.planner import ThrashGuardFSM as _PlannerThrashGuardFSM
from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    crc32_ieee_update_fast as _crc32_ieee_update_fast,
)
from .protocol import (
    ENC_TO_QTYPE,
    QTYPE_TO_ENC,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
)


def _fast_crc32(data: bytes | memoryview) -> int:
    try:
        return int(_crc32_ieee_update_fast(0, data)) & 0xFFFFFFFF
    except Exception:
        return zlib.crc32(data) & 0xFFFFFFFF

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ShardHandle = NexusMatrix | QuantMatrix


_NEXTER_VAULT_CACHE: tuple[Any, Any, Any, Any] | None = None
_HOST_UNIT_LOCK = threading.Lock()
_HOST_UNIT_CACHE: dict[tuple[int, str, float], tuple[float, dict[str, Any]]] = {}
_HOST_UNIT_TTL_S = 10.0

# Single process-wide lazy write-behind daemon thread (replaces per-vault OS threads).
_SHARED_WB_LOCK = threading.Lock()
_SHARED_WB_CV = threading.Condition(_SHARED_WB_LOCK)
_SHARED_WB_QUEUE: deque[tuple[weakref.ref[Any], str, bytes, bytes | memoryview, int, int, tuple[Any, int] | None]] = deque()
_SHARED_WB_THREAD: threading.Thread | None = None


def _shared_wb_loop() -> None:
    while True:
        batch: list[tuple[weakref.ref[Any], str, bytes, bytes | memoryview, int, int, tuple[Any, int] | None]] = []
        with _SHARED_WB_CV:
            while not _SHARED_WB_QUEUE:
                _SHARED_WB_CV.wait()
            while _SHARED_WB_QUEUE:
                batch.append(_SHARED_WB_QUEUE.popleft())

        by_vault: dict[int, tuple[Any, list[tuple[str, bytes, bytes | memoryview, int, int, tuple[Any, int] | None]]]] = {}
        for vref, key, desc_b, blob_b, offset, gen, wb_pin in batch:
            vault = vref()
            if vault is None:
                if wb_pin is not None:
                    try:
                        wb_pin[0].unpin_gen(wb_pin[1])
                    except Exception:
                        pass
                continue
            vid = id(vault)
            ent = by_vault.get(vid)
            if ent is None:
                by_vault[vid] = (vault, [(key, desc_b, blob_b, offset, gen, wb_pin)])
            else:
                ent[1].append((key, desc_b, blob_b, offset, gen, wb_pin))

        for vault, items in by_vault.values():
            max_gen = 0
            try:
                crcs: list[int] = [_fast_crc32(blob_b) for _, _, blob_b, _, _, _ in items]
                with vault._lock:
                    for (key, _, _, _, gen, _), crc in zip(items, crcs):
                        if gen > max_gen:
                            max_gen = gen
                        meta = vault._index.get(key)
                        if meta is not None and meta.crc32 == 0:
                            meta.crc32 = crc
                nxar_vault = vault._ensure_nxar_vault() if vault._has_nxar_put_blob else None
                with vault._io_lock:
                    if not vault._wb_stop:
                        fp = vault._ensure_data_fp()
                        for key, desc_b, blob_b, offset, _gen, _pin in items:
                            if nxar_vault is not None and vault._has_nxar_put_blob:
                                try:
                                    b_arg = blob_b if isinstance(blob_b, bytes) else bytes(blob_b)
                                    nxar_vault.put_blob(key, b_arg, desc_b)
                                except Exception:
                                    pass
                            fp.seek(offset)
                            fp.write(blob_b)
                            end_pos = offset + len(blob_b)
                            if end_pos > vault._data_size:
                                vault._data_size = end_pos
                        fp.flush()
            except Exception:
                for _k, _d, _b, _o, gen, _pin in items:
                    if gen > max_gen:
                        max_gen = gen
            finally:
                for _k, _d, blob_b, _o, _gen, wb_pin in items:
                    if wb_pin is not None:
                        if isinstance(blob_b, memoryview):
                            try:
                                blob_b.release()
                            except Exception:
                                pass
                        try:
                            wb_pin[0].unpin_gen(wb_pin[1])
                        except Exception:
                            pass
                if max_gen > 0:
                    with _SHARED_WB_CV:
                        if max_gen > vault._wb_done_gen:
                            vault._wb_done_gen = max_gen
                        _SHARED_WB_CV.notify_all()


def _ensure_shared_wb_thread() -> None:
    global _SHARED_WB_THREAD
    with _SHARED_WB_LOCK:
        if _SHARED_WB_THREAD is None or not _SHARED_WB_THREAD.is_alive():
            th = threading.Thread(
                target=_shared_wb_loop,
                daemon=True,
                name="nxvault-shared-wb",
            )
            _SHARED_WB_THREAD = th
            th.start()


def _volume_cache_key(disk_path: str) -> str:
    abs_p = os.path.abspath(disk_path)
    if os.name == "nt":
        drive = os.path.splitdrive(abs_p)[0].upper()
        return drive or abs_p
    try:
        return str(os.stat(abs_p).st_dev)
    except OSError:
        return abs_p


def _try_load_nexter_vault() -> tuple[Any, Any, Any, Any]:
    """Lazily resolve and cache (NxarVault, EntropyGate, ThrashGuardFSM, detect_host_nexter_unit)."""
    global _NEXTER_VAULT_CACHE
    if _NEXTER_VAULT_CACHE is not None:
        return _NEXTER_VAULT_CACHE
    nxar_cls = None
    entropy_cls = None
    fsm_cls = None
    detect_fn = None
    for mod_name in ("nexus.nexter", "nexus.nexter.nxar_vault", "nexus.nexter.entropy_gate", "nexus.nexter.spec"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        nxar_cls = nxar_cls or getattr(mod, "NxarVault", None)
        entropy_cls = entropy_cls or getattr(mod, "EntropyGate", None)
        fsm_cls = fsm_cls or getattr(mod, "ThrashGuardFSM", None)
        detect_fn = detect_fn or getattr(mod, "detect_host_nexter_unit", None)
    _NEXTER_VAULT_CACHE = (nxar_cls, entropy_cls, fsm_cls or _PlannerThrashGuardFSM, detect_fn)
    return _NEXTER_VAULT_CACHE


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
    codec: str = "zlib"
    descriptor_b64: str = ""


class NexusVaultHypervisor:
    """Tiered local/remote tensor & NXAR hypervisor with EntropyGate + ThrashGuardFSM."""

    def __init__(
        self,
        vault_dir: str,
        *,
        ram_budget_mb: float = 512.0,
        default_mode: int = NEXUS_MODE_X12,
        remote_vault_base_url: str = "",
        prefetch_workers: int = 2,
        on_evict: Callable[[str], None] | None = None,
        fresh_dir: bool = False,
    ) -> None:
        self.vault_dir = vault_dir
        self.data_path = os.path.join(vault_dir, "nexus_vault.bin")
        self.index_path = os.path.join(vault_dir, "nexus_vault_index.json")

        self.ram_budget_bytes = int(max(16.0, ram_budget_mb) * 1024 * 1024)
        self.default_mode = int(default_mode)
        self.remote_vault_base_url = remote_vault_base_url.rstrip("/")
        self.on_evict = on_evict

        nxar_cls, entropy_cls, fsm_cls, detect_fn = _try_load_nexter_vault()
        self._nxar_vault_cls = nxar_cls
        self._detect_nexter_unit = detect_fn
        self._thrash_guard: Any = fsm_cls()
        self._entropy_gate: Any = None
        if entropy_cls is not None:
            try:
                self._entropy_gate = entropy_cls(thrash_guard=self._thrash_guard)
            except Exception:
                try:
                    self._entropy_gate = entropy_cls()
                except Exception:
                    self._entropy_gate = None

        # Defer vault_dir mkdir and NxarVault init until first cold/blob write (or existing index read).
        self._nxar_vault: Any = None
        self._nxar_init_attempted: bool = False
        self._nxar_backend_name = "nxar_vault" if nxar_cls is not None else "fallback_raw_zlib"
        self._has_nxar_put_blob: bool = nxar_cls is not None and callable(getattr(nxar_cls, "put_blob", None))

        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._index: dict[str, VaultShardMeta] = {}
        self._nxar_blobs: dict[str, tuple[bytes, bytes | memoryview]] = {}
        self._nxar_pins: dict[str, tuple[Any, int, int, int]] = {}  # key -> (slab, slot_gen, blob_off, blob_len)
        self._hot: OrderedDict[str, tuple[ShardHandle, int]] = OrderedDict()
        self._freq: dict[str, int] = {}
        self._hot_bytes: int = 0
        self._inflight_prefetch: dict[str, concurrent.futures.Future[ShardHandle]] = {}
        self._prefetch_workers = max(1, int(prefetch_workers))
        self._io_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._data_fp: Any = None
        if fresh_dir:
            self._data_size: int = 0
        else:
            self._data_size = os.path.getsize(self.data_path) if os.path.exists(self.data_path) else 0
        self._logical_data_end: int = self._data_size
        self._wb_enqueued_gen: int = 0
        self._wb_done_gen: int = 0
        self._wb_stop: bool = False
        self._cached_unit_dict: dict[str, Any] | None = None
        self._cached_unit_ts: float = 0.0

        # Telemetry
        self.hits_ram: int = 0
        self.hits_disk: int = 0
        self.hits_remote: int = 0
        self.evictions: int = 0
        self.prefetch_hits: int = 0
        self.disk_read_bytes: int = 0
        self.disk_read_ms: float = 0.0
        self.disk_decode_ms: float = 0.0
        self.entropy_bypass_count: int = 0
        self.tier_migrations: int = 0

        if not fresh_dir:
            self._load_index()

    def _ensure_vault_dir(self) -> None:
        os.makedirs(self.vault_dir, exist_ok=True)

    def _ensure_nxar_vault(self) -> Any:
        if self._nxar_vault is not None or self._nxar_init_attempted:
            return self._nxar_vault
        with self._lock:
            if self._nxar_vault is not None or self._nxar_init_attempted:
                return self._nxar_vault
            self._nxar_init_attempted = True
            nxar_cls = self._nxar_vault_cls
            if nxar_cls is None:
                self._nxar_backend_name = "fallback_raw_zlib"
                self._has_nxar_put_blob = False
                return None
            nxar_dir = os.path.join(self.vault_dir, "nxar")
            try:
                os.makedirs(nxar_dir, exist_ok=True)
                self._nxar_vault = nxar_cls(nxar_dir, entropy_gate=self._entropy_gate)
                self._nxar_backend_name = "nxar_vault"
            except Exception:
                try:
                    self._nxar_vault = nxar_cls(nxar_dir)
                    self._nxar_backend_name = "nxar_vault"
                except Exception:
                    self._nxar_vault = None
                    self._nxar_backend_name = "fallback_raw_zlib"
            self._has_nxar_put_blob = self._nxar_vault is not None and callable(
                getattr(self._nxar_vault, "put_blob", None)
            )
            return self._nxar_vault

    def _load_index(self) -> None:
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
            for k, v in raw.items():
                v.setdefault("codec", "zlib")
                v.setdefault("descriptor_b64", "")
                self._index[k] = VaultShardMeta(**v)

    def save_index(self) -> None:
        self.flush()
        self._ensure_vault_dir()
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
                    "codec": m.codec,
                    "descriptor_b64": m.descriptor_b64,
                }
                for k, m in self._index.items()
            }
            tmp = self.index_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(out, fp, indent=2)
            os.replace(tmp, self.index_path)

    def _should_compress_cold(self, raw_bytes: bytes) -> bool:
        """Gate cold compression via EntropyGate + ThrashGuardFSM."""
        try:
            if self._entropy_gate is not None:
                for meth in ("should_compress", "decide", "allow"):
                    fn = getattr(self._entropy_gate, meth, None)
                    if callable(fn):
                        res = fn(raw_bytes)
                        if isinstance(res, tuple):
                            res = res[0]
                        if isinstance(res, str):
                            return res.upper().startswith("COMPRESS")
                        return bool(res)
            action, _ = self._thrash_guard.decide(raw_bytes)
            return str(action).upper().startswith("COMPRESS")
        except Exception:
            return True

    def _encode_cold_bytes(self, key: str, raw_bytes: bytes) -> tuple[bytes, str, bytes]:
        """Encode cold payload using NxarVault when available, else EntropyGate raw/zlib fallback."""
        if not self._should_compress_cold(raw_bytes):
            self.entropy_bypass_count += 1
            return raw_bytes, "raw", b""

        nxar_vault = self._ensure_nxar_vault()
        if nxar_vault is not None:
            for meth_pair in (("compress_blob", "decompress_blob"), ("encode", "decode"), ("compress", "decompress")):
                enc_fn = getattr(nxar_vault, meth_pair[0], None)
                if callable(enc_fn):
                    try:
                        out = enc_fn(raw_bytes)
                        if isinstance(out, tuple) and len(out) == 2:
                            blob, desc = bytes(out[0]), bytes(out[1])
                        else:
                            blob, desc = bytes(out), b""
                        if len(blob) < len(raw_bytes):
                            return blob, "nxar", desc
                        self.entropy_bypass_count += 1
                        return raw_bytes, "raw", b""
                    except Exception:
                        break
            # Some NxarVault implementations expose key-addressed put(key, data)
            put_fn = getattr(nxar_vault, "put", None)
            if callable(put_fn):
                try:
                    desc_obj = put_fn(key, raw_bytes)
                    if isinstance(desc_obj, bytes):
                        return desc_obj, "nxar_ref", desc_obj
                    if hasattr(desc_obj, "to_bytes") and callable(desc_obj.to_bytes):
                        db = bytes(desc_obj.to_bytes())
                        return db, "nxar_ref", db
                except Exception:
                    pass

        blob = zlib.compress(raw_bytes, level=1)
        if len(blob) >= len(raw_bytes):
            self.entropy_bypass_count += 1
            return raw_bytes, "raw", b""
        return blob, "zlib", b""

    def _decode_cold_bytes(self, key: str, blob: bytes, codec: str) -> bytes:
        if codec == "raw":
            return blob
        if codec == "nxar_ref":
            nxar_vault = self._ensure_nxar_vault()
            if nxar_vault is not None:
                get_fn = getattr(nxar_vault, "get", None)
                if callable(get_fn):
                    return bytes(get_fn(key))
        if codec == "nxar":
            nxar_vault = self._ensure_nxar_vault()
            if nxar_vault is not None:
                for meth in ("decompress_blob", "decode", "decompress"):
                    dec_fn = getattr(nxar_vault, meth, None)
                    if callable(dec_fn):
                        return bytes(dec_fn(blob))
        if codec == "zlib":
            return zlib.decompress(blob)
        # Auto-fallback for legacy entries
        try:
            return zlib.decompress(blob)
        except zlib.error:
            return blob

    def put_bf16_shard(
        self,
        key: str,
        w_bf16_u16: np.ndarray,
        *,
        mode: int | None = None,
        compute_row_res_l2: bool = False,
        pin_hot: bool = False,
    ) -> VaultShardMeta:
        """Persist lossless BF16 shard via NxarVault + EntropyGate (or raw/zlib fallback)."""
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        use_mode = int(mode if mode is not None else self.default_mode)
        raw_bytes = arr.tobytes()

        nxar_vault = self._ensure_nxar_vault()
        if nxar_vault is not None and callable(getattr(nxar_vault, "put_tensor", None)):
            desc = nxar_vault.put_tensor(key, arr)
            desc_bytes = desc.pack() if hasattr(desc, "pack") else b""
            stored_len = int(getattr(desc, "physical_size_bytes", len(raw_bytes)))
            crc = int(getattr(desc, "crc32", 0))
            if stored_len >= len(raw_bytes):
                self.entropy_bypass_count += 1
            with self._lock:
                meta = VaultShardMeta(
                    key=key,
                    rows=rows,
                    cols=cols,
                    orig_cols=cols,
                    mode=use_mode,
                    encoding=TENSOR_ENC_BF16,
                    offset=0,
                    length=stored_len,
                    raw_bytes=len(raw_bytes),
                    stored_bytes=stored_len,
                    crc32=crc,
                    compute_row_res_l2=compute_row_res_l2,
                    codec="nxar_vault",
                    descriptor_b64=base64.b64encode(desc_bytes).decode("ascii") if desc_bytes else "",
                )
                self._index[key] = meta
        else:
            blob, codec, desc_b = self._encode_cold_bytes(key, raw_bytes)
            crc = _fast_crc32(blob)
            with self._lock:
                offset = self._append_data(blob)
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
                    codec=codec,
                    descriptor_b64=base64.b64encode(desc_b).decode("ascii") if desc_b else "",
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
        crc = _fast_crc32(raw_bytes)

        with self._lock:
            offset = self._append_data(raw_bytes)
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
                codec="raw",
            )
            self._index[key] = meta

        if pin_hot:
            self._insert_hot(key, qmat)
        return meta

    def _ensure_data_fp(self) -> Any:
        if self._data_fp is None or self._data_fp.closed:
            self._ensure_vault_dir()
            mode = "r+b" if os.path.exists(self.data_path) else "w+b"
            self._data_fp = open(self.data_path, mode)
            self._data_fp.seek(0, os.SEEK_END)
            self._data_size = self._data_fp.tell()
        return self._data_fp

    def _ensure_wb_thread(self) -> None:
        _ensure_shared_wb_thread()

    def flush(self) -> None:
        """Deterministically drain this vault's async write-behind NXAR blobs to disk."""
        with _SHARED_WB_CV:
            target = self._wb_enqueued_gen
            if self._wb_done_gen >= target:
                return
            while self._wb_done_gen < target and not self._wb_stop:
                _SHARED_WB_CV.wait(timeout=0.05)

    def _append_data(self, raw: bytes) -> int:
        self.flush()
        with self._io_lock:
            fp = self._ensure_data_fp()
            fp.seek(0, os.SEEK_END)
            offset = fp.tell()
            fp.write(raw)
            fp.flush()
            self._data_size = offset + len(raw)
            self._logical_data_end = max(self._logical_data_end, self._data_size)
            return offset

    def _read_data(self, offset: int, length: int) -> bytes:
        with self._io_lock:
            fp = self._ensure_data_fp()
            fp.seek(offset)
            return fp.read(length)

    def _ensure_io_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._io_pool is None:
            self._io_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._prefetch_workers, thread_name_prefix="nxvault-io"
            )
        return self._io_pool

    def _unpin_nxar_locked(self, key: str) -> None:
        pin = self._nxar_pins.pop(key, None)
        if pin is not None:
            slab, slot_gen, _off, _ln = pin
            old = self._nxar_blobs.get(key)
            if old is not None and isinstance(old[1], memoryview):
                try:
                    old[1].release()
                except Exception:
                    pass
            try:
                slab.unpin_gen(slot_gen)
            except Exception:
                pass

    def put_nxar_blob(
        self,
        key: str,
        blob: bytes | memoryview,
        descriptor: bytes | memoryview = b"",
        *,
        sealed_pin: tuple[Any, int, int, int] | None = None,
    ) -> dict[str, Any]:
        """Store a lossless NXAR blob + 48B descriptor in RAM with async write-behind CRC + flush.

        When `sealed_pin=(slab, slot_gen, payload_off, payload_len)` is supplied for an
        immutable SHM slot, pins `slot_gen` by refcount and stores a zero-copy `memoryview`
        instead of allocating `bytes(blob)`.
        """
        desc_b = descriptor if isinstance(descriptor, bytes) else bytes(descriptor)
        wb_pin: tuple[Any, int] | None = None
        wb_blob: bytes | memoryview
        stored_pin: tuple[Any, int, int, int] | None = None
        if sealed_pin is not None and isinstance(blob, memoryview):
            slab, slot_gen, p_off, p_len = sealed_pin
            if slab.pin_gen(slot_gen):
                stored_pin = sealed_pin
                # Create independent zero-copy view so caller can safely release its sub-view.
                blob_b: bytes | memoryview = memoryview(blob)
                if slab.pin_gen(slot_gen):
                    wb_pin = (slab, slot_gen)
                    wb_blob = memoryview(blob)
                else:
                    wb_blob = bytes(blob)
            else:
                blob_b = bytes(blob)
                wb_blob = blob_b
        else:
            blob_b = blob if isinstance(blob, bytes) else bytes(blob)
            wb_blob = blob_b
        with self._lock:
            self._unpin_nxar_locked(key)
            if stored_pin is not None:
                self._nxar_pins[key] = stored_pin
            offset = self._logical_data_end
            self._logical_data_end = offset + len(blob_b)
            self._nxar_blobs[key] = (desc_b, blob_b)
            self._index[key] = VaultShardMeta(
                key=key,
                rows=1,
                cols=len(blob_b),
                orig_cols=len(blob_b),
                mode=0,
                encoding=TENSOR_ENC_BF16,
                offset=offset,
                length=len(blob_b),
                raw_bytes=len(blob_b),
                stored_bytes=len(blob_b),
                crc32=0,
                codec="nxar_blob",
                descriptor_b64=base64.b64encode(desc_b).decode("ascii") if desc_b else "",
            )
            with _SHARED_WB_CV:
                if not self._wb_stop:
                    self._wb_enqueued_gen += 1
                    _SHARED_WB_QUEUE.append((weakref.ref(self), key, desc_b, wb_blob, offset, self._wb_enqueued_gen, wb_pin))
                    _SHARED_WB_CV.notify()
                    start_wb = _SHARED_WB_THREAD is None or not _SHARED_WB_THREAD.is_alive()
                else:
                    start_wb = False
                    if wb_pin is not None:
                        if isinstance(wb_blob, memoryview):
                            wb_blob.release()
                        wb_pin[0].unpin_gen(wb_pin[1])
        if start_wb:
            self._ensure_wb_thread()
        return {"key": key, "blob_bytes": len(blob_b), "descriptor_bytes": len(desc_b), "crc32": 0}

    def get_nxar_blob_with_pin(self, key: str) -> tuple[bytes, bytes | memoryview, tuple[Any, int, int, int] | None] | None:
        """Non-blocking RAM lookup returning `(desc, blob_or_view, sealed_pin_or_none)`."""
        with self._lock:
            cached = self._nxar_blobs.get(key)
            if cached is not None:
                self.hits_ram += 1
                return cached[0], cached[1], self._nxar_pins.get(key)
        return None

    def get_nxar_blob_if_hot(self, key: str) -> tuple[bytes, bytes | memoryview] | None:
        """Non-blocking RAM-only lookup for hot NXAR blobs (avoids thread-pool bounce)."""
        with self._lock:
            cached = self._nxar_blobs.get(key)
            if cached is not None:
                self.hits_ram += 1
                return cached
        return None

    def get_nxar_blob(self, key: str) -> tuple[bytes, bytes] | None:
        """Fetch `(descriptor_bytes, blob_bytes)` for a stored NXAR blob."""
        with self._lock:
            cached = self._nxar_blobs.get(key)
            if cached is not None:
                self.hits_ram += 1
                return cached
        self.flush()
        with self._lock:
            meta = self._index.get(key)
            if meta is None or meta.codec != "nxar_blob":
                return None
            if (self._data_fp is not None or os.path.exists(self.data_path)) and (meta.offset + meta.length) <= self._data_size:
                blob = self._read_data(meta.offset, meta.length)
            else:
                return None
        if meta.crc32 and (_fast_crc32(blob) != meta.crc32):
            raise ValueError(f"NXAR blob CRC32 mismatch for {key!r}")
        desc = base64.b64decode(meta.descriptor_b64.encode("ascii")) if meta.descriptor_b64 else b""
        with self._lock:
            self.hits_disk += 1
            self.disk_read_bytes += len(blob)
        return desc, blob

    def is_hot(self, key: str) -> bool:
        with self._lock:
            return key in self._hot

    def put_nexus_matrix_hot(self, key: str, mat: NexusMatrix) -> None:
        self._insert_hot(key, mat)

    def put_quant_matrix_hot(self, key: str, qmat: QuantMatrix) -> None:
        self._insert_hot(key, qmat)

    def has_shard(self, key: str) -> bool:
        with self._lock:
            return (key in self._hot) or (key in self._index) or (key in self._nxar_blobs)

    def hot_keys(self) -> list[str]:
        with self._lock:
            return list(self._hot.keys())

    def all_keys(self) -> list[str]:
        with self._lock:
            return sorted(set(self._hot.keys()) | set(self._index.keys()) | set(self._nxar_blobs.keys()))

    def warm_write_behind(self) -> None:
        """Pre-start the write-behind daemon thread off the timed first-PUT path."""
        self._ensure_wb_thread()

    def migrate_tier(self, key: str, action: str) -> dict[str, Any]:
        """Execute explicit tier migration hint: promote, demote, or evict."""
        act = str(action).strip().lower()
        if act == "promote":
            if key in self._index and key not in self._hot:
                self.acquire(key)
                self.tier_migrations += 1
                return {"key": key, "action": act, "tier": "hot_ram"}
            return {"key": key, "action": act, "tier": "hot_ram" if key in self._hot else "missing"}
        if act == "demote":
            with self._lock:
                entry = self._hot.pop(key, None)
                if entry is not None:
                    _, nb = entry
                    self._hot_bytes -= nb
                    self.evictions += 1
                    self.tier_migrations += 1
                    return {"key": key, "action": act, "tier": "cold_disk" if key in self._index else "dropped"}
            return {"key": key, "action": act, "tier": "cold_disk" if key in self._index else "missing"}
        if act == "evict":
            with self._lock:
                removed = False
                entry = self._hot.pop(key, None)
                if entry is not None:
                    _, nb = entry
                    self._hot_bytes -= nb
                    self.evictions += 1
                    removed = True
                if key in self._nxar_blobs:
                    self._nxar_blobs.pop(key, None)
                    self._unpin_nxar_locked(key)
                    removed = True
                if key in self._index:
                    self._index.pop(key, None)
                    removed = True
                if removed:
                    self.tier_migrations += 1
            return {"key": key, "action": act, "removed": removed}
        raise ValueError(f"Unsupported tier migration action: {action!r}")

    def migrate_prefix(self, prefix: str, action: str) -> dict[str, Any]:
        """Batch-demote or evict all shards/blobs matching a model namespace prefix."""
        act = str(action).strip().lower()
        if act not in ("demote", "evict"):
            raise ValueError(f"Unsupported prefix tier migration action: {action!r}")
        pref = str(prefix)
        with self._lock:
            keys = sorted(
                {k for k in self._hot if k.startswith(pref)}
                | {k for k in self._nxar_blobs if k.startswith(pref)}
                | {k for k in self._index if k.startswith(pref)}
            )
            affected = 0
            freed_bytes = 0
            for key in keys:
                entry = self._hot.pop(key, None)
                if entry is not None:
                    handle, nb = entry
                    self._hot_bytes -= nb
                    freed_bytes += nb
                    self.evictions += 1
                    if act == "evict" and isinstance(handle, NexusMatrix):
                        handle.close()
                    affected += 1
                if act == "evict":
                    if key in self._nxar_blobs:
                        self._nxar_blobs.pop(key, None)
                        self._unpin_nxar_locked(key)
                        affected += 1
                    if key in self._index:
                        self._index.pop(key, None)
                        affected += 1
            if affected:
                self.tier_migrations += affected
        return {
            "prefix": pref,
            "action": act,
            "keys_matched": len(keys),
            "affected": affected,
            "freed_hot_bytes": freed_bytes,
        }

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
            # W-TinyLFU aging when frequency table grows large
            if len(self._freq) > 16384:
                self._freq = {k: v >> 1 for k, v in self._freq.items() if (v >> 1) > 0}
            while self._hot and (self._hot_bytes + nbytes > self.ram_budget_bytes):
                victim = min(itertools.islice(self._hot.keys(), 4), key=lambda k: self._freq.get(k, 0))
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
        if meta.codec == "nxar_vault":
            nxar_vault = self._ensure_nxar_vault()
            if nxar_vault is not None and callable(getattr(nxar_vault, "stream_decode_bf16", None)):
                u16 = np.ascontiguousarray(nxar_vault.stream_decode_bf16(key), dtype=np.uint16).reshape(
                    meta.rows, meta.cols
                )
                t_io = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self.hits_disk += 1
                    self.disk_read_bytes += meta.stored_bytes
                    self.disk_read_ms += t_io
                td0 = time.perf_counter()
                handle: ShardHandle = NexusMatrix.from_bf16_u16(
                    u16, mode=meta.mode, compute_row_res_l2=meta.compute_row_res_l2
                )
                with self._lock:
                    self.disk_decode_ms += (time.perf_counter() - td0) * 1000.0
                self._insert_hot(key, handle)
                return handle

        if os.path.exists(self.data_path) and (meta.offset + meta.length) <= max(self._data_size, os.path.getsize(self.data_path)):
            with self._lock:
                blob = self._read_data(meta.offset, meta.length)
                t_io = (time.perf_counter() - t0) * 1000.0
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

        if meta.crc32 and (_fast_crc32(blob) != meta.crc32):
            raise ValueError(f"Vault CRC32 mismatch for shard {key!r}")

        td0 = time.perf_counter()
        if meta.encoding in ENC_TO_QTYPE:
            qtype = ENC_TO_QTYPE[meta.encoding]
            handle: ShardHandle = QuantMatrix(blob, meta.rows, meta.cols, qtype, orig_cols=meta.orig_cols)
        elif meta.encoding == TENSOR_ENC_BF16_X12:
            handle = NexusMatrix.from_bytes(blob)
        else:
            raw = self._decode_cold_bytes(key, blob, meta.codec)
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
                self._inflight_prefetch[k] = self._ensure_io_pool().submit(self._load_from_disk_or_remote, k)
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
            bytes_saved = max(0, total_raw - total_stored)
            cold_bpw = round(16.0 * total_stored / max(1, total_raw), 3) if total_raw > 0 else 0.0
            total_req = self.hits_ram + self.hits_disk + self.hits_remote
            ram_util = min(1.0, self._hot_bytes / max(1, self.ram_budget_bytes))
            nexter_unit: dict[str, Any]
            if self._detect_nexter_unit is not None:
                now = time.monotonic()
                eff_bpb = max(0.1, cold_bpw / 2.0) if cold_bpw > 0 else 8.0
                if self._cached_unit_dict is None or (now - self._cached_unit_ts) >= _HOST_UNIT_TTL_S:
                    cache_key = (
                        id(self._detect_nexter_unit),
                        _volume_cache_key(self.vault_dir),
                        round(self.ram_budget_bytes / (1024 * 1024), 2),
                    )
                    with _HOST_UNIT_LOCK:
                        hit = _HOST_UNIT_CACHE.get(cache_key)
                        if hit is not None and (now - hit[0]) < _HOST_UNIT_TTL_S:
                            self._cached_unit_ts = hit[0]
                            self._cached_unit_dict = dict(hit[1])
                        else:
                            try:
                                base_unit = self._detect_nexter_unit(
                                    label="vault-host",
                                    disk_path=self.vault_dir,
                                    ram_budget_mb=self.ram_budget_bytes / (1024 * 1024),
                                    entropy_bpb_eff=eff_bpb,
                                ).to_dict()
                            except Exception:
                                base_unit = {}
                            _HOST_UNIT_CACHE[cache_key] = (now, base_unit)
                            self._cached_unit_ts = now
                            self._cached_unit_dict = dict(base_unit)
                nexter_unit = dict(self._cached_unit_dict)
                clamped_bpb = min(8.0, eff_bpb)
                nexter_unit["h_rep_bpb"] = round(clamped_bpb, 6)
                m_cap = float(nexter_unit.get("m_cap_gib", 0.0) or 0.0)
                if m_cap > 0.0:
                    nexter_unit["effective_capacity_gib"] = round(m_cap * (8.0 / clamped_bpb), 6)
            else:
                nexter_unit = {}
            nexter_unit.update(
                {
                    "ram_hot_bytes": self._hot_bytes,
                    "ram_budget_bytes": self.ram_budget_bytes,
                    "ram_utilization": round(ram_util, 4),
                    "cold_stored_bytes": total_stored,
                    "cold_raw_bytes": total_raw,
                    "cold_bpw": cold_bpw,
                    "vault_bytes_saved": bytes_saved,
                    "nxar_backend": self._nxar_backend_name,
                    "thrash_guard_state": str(getattr(self._thrash_guard, "state", "NORMAL")),
                    "entropy_bypass_count": self.entropy_bypass_count,
                    "tier_migrations": self.tier_migrations,
                }
            )
            return {
                "indexed_shards": len(self._index),
                "hot_shards": len(self._hot),
                "hot_ram_mb": round(self._hot_bytes / (1024 * 1024), 2),
                "ram_budget_mb": round(self.ram_budget_bytes / (1024 * 1024), 2),
                "vault_raw_mb": round(total_raw / (1024 * 1024), 2),
                "vault_stored_mb": round(total_stored / (1024 * 1024), 2),
                "vault_bytes_saved": bytes_saved,
                "vault_cold_bpw": cold_bpw,
                "entropy_bypass_count": self.entropy_bypass_count,
                "tier_migrations": self.tier_migrations,
                "nxar_backend": self._nxar_backend_name,
                "thrash_guard_state": str(getattr(self._thrash_guard, "state", "NORMAL")),
                "nexter_unit": nexter_unit,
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
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True, cancel_futures=False)
            self._io_pool = None
        self.flush()
        with _SHARED_WB_CV:
            self._wb_stop = True
            _SHARED_WB_CV.notify_all()
        with self._lock:
            with self._io_lock:
                if self._data_fp is not None:
                    try:
                        self._data_fp.close()
                    except Exception:
                        pass
                    self._data_fp = None
            for handle, _ in self._hot.values():
                if isinstance(handle, NexusMatrix):
                    handle.close()
            self._hot.clear()
            self._hot_bytes = 0
            for nk in list(self._nxar_pins.keys()):
                self._unpin_nxar_locked(nk)
            self._nxar_blobs.clear()
            if self._nxar_vault is not None and callable(getattr(self._nxar_vault, "close", None)):
                try:
                    self._nxar_vault.close()
                except Exception:
                    pass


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
