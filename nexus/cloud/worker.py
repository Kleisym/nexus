"""NEXUS v28.0 OMNI-SINGULARITY — Zero-Trust Async Multiplexed NXC2 Worker Node.

Hosts lossless `BF16-X12`, native GGML quantized (`Q4_0`, `Q8_0`, `Q4_K`,
`IQ4_XS`), and `NXAR` shards inside `NexusVaultHypervisor` and serves:
  - OP_AUTH_HANDSHAKE : mutual HMAC/Ed25519 auth + ReplayGuard + CapabilityToken + HKDF session key
  - OP_CAP_RENEW      : renew scoped CapabilityToken inside an authenticated session
  - OP_PING           : sub-ms RTT + live RAM/shard/capability telemetry
  - OP_TENSOR_PUT     : ingest BF16, BF16-X12, or GGML quantized shard
  - OP_EXPERT_PUT     : alias for storing MoE expert shards
  - OP_DENSE_LINEAR   : exact/native Y = X @ W^T (supports OMNI-SPLIT row shards)
  - OP_MOE_BATCH      : coalesced MoE SwiGLU batch compute with local FP32 reduction
  - OP_PREFETCH_HINT  : async disk -> RAM promotion
  - OP_SHARD_STATUS   : live residency & eviction deltas
  - OP_CRDT_GOSSIP    : thread-safe MeshStateCRDT merge with digest short-circuit
  - OP_PEER_TELEMETRY : live NexterVector + VRAM/RAM/inflight/thermal snapshot
  - OP_NXAR_PUT/GET   : lossless NXAR blob + 48B descriptor vault storage
  - OP_NEXTER_JOB     : verified lsd_radix_sort, freivalds_verify, crt_ntt_convolve
  - OP_TIER_MIGRATE   : promote/demote/evict tier hint
  - OP_SHUTDOWN       : graceful teardown
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import importlib
import json
import os
import secrets
import struct
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .._version import __version__

from ..native_ffi import (
    NEXUS_MODE_X12,
    NexusMatrix,
    QuantMatrix,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    get_num_threads,
    isa_name,
    native_available,
    set_num_threads,
)
from .protocol import (
    DEFAULT_SHM_SLAB_BYTES,
    DTYPE_BF16,
    DTYPE_FP32,
    ENC_TO_QTYPE,
    FLAG_BF16_X,
    FLAG_ERR,
    FLAG_FP32_Y,
    FLAG_REDUCE_LOCAL,
    FLAG_SHM_REF,
    HOST_BOOT_ID,
    LOCAL_HOST_NAMES,
    MAX_FRAME_PAYLOAD_BYTES,
    NXC2_MAGIC_REQ,
    NXC2_MAGIC_RSP,
    OP_AUTH_HANDSHAKE,
    OP_CAP_RENEW,
    OP_CRDT_GOSSIP,
    OP_DENSE_LINEAR,
    OP_EXPERT_PUT,
    OP_MOE_BATCH,
    OP_NEXTER_JOB,
    OP_NXAR_GET,
    OP_NXAR_PUT,
    OP_PEER_TELEMETRY,
    OP_PING,
    OP_PIPELINE_FORWARD,
    OP_PREFETCH_HINT,
    OP_SHARD_STATUS,
    OP_SHUTDOWN,
    OP_STATUS_BITSET,
    OP_TENSOR_PUT,
    OP_TIER_MIGRATE,
    SHM_THRESHOLD_BYTES,
    STATUS_AUTH_FAILED,
    STATUS_BAD_PAYLOAD,
    STATUS_CAP_DENIED,
    STATUS_INTERNAL_ERR,
    STATUS_MISSING_SHARD,
    STATUS_OK,
    STATUS_PAYLOAD_TOO_LARGE,
    STATUS_REPLAY_DETECTED,
    STATUS_ROUTE_FAILED,
    TENSOR_ENC_BF16,
    TENSOR_ENC_BF16_X12,
    Nxc2Header,
    PayloadTooLargeError,
    SeqReplayWindow,
    ShmRingSlab,
    aes_gmac_available,
    close_shm_cache,
    create_tuned_loopback_socket,
    gmac_nonce,
    header_auth_aad,
    hkdf_sha256,
    is_loopback_ip,
    load_security_types,
    make_frame_parts,
    open_cached_shm,
    pack_pipeline_forward_payload,
    pack_shm_ref,
    pack_shm_sealed_ref,
    read_frame,
    register_shm_doorbell,
    shard_key_to_u64,
    tune_tcp_socket,
    unpack_moe_batch_payload,
    unpack_nxar_put_payload,
    unpack_pipeline_forward_payload,
    unpack_prefetch_list,
    unpack_shm_ref,
    unpack_shm_sealed_ref,
    unpack_tensor_put_payload,
    unregister_shm_doorbell,
    verify_frame_payload,
    write_frame_parts,
)
from .vault_hypervisor import NexusVaultHypervisor, eval_swiglu_handles

_OP_REQUIRED_SCOPE: dict[int, str] = {
    OP_PING: "read",
    OP_PEER_TELEMETRY: "read",
    OP_SHARD_STATUS: "read",
    OP_STATUS_BITSET: "read",
    OP_NXAR_GET: "read",
    OP_TENSOR_PUT: "write",
    OP_EXPERT_PUT: "write",
    OP_NXAR_PUT: "write",
    OP_PREFETCH_HINT: "compute",
    OP_DENSE_LINEAR: "compute",
    OP_MOE_BATCH: "compute",
    OP_NEXTER_JOB: "compute",
    OP_PIPELINE_FORWARD: "compute",
    OP_CRDT_GOSSIP: "mesh",
    OP_TIER_MIGRATE: "admin",
    OP_SHUTDOWN: "admin",
    OP_CAP_RENEW: "read",
}


# ---------------------------------------------------------------------------
# Built-in MeshStateCRDT & Nexter Job Helpers (lazy override by nexus.nexter)
# ---------------------------------------------------------------------------
class LocalMeshStateCRDT:
    """Thread-safe Last-Write-Wins element map CRDT with SHA-256 digest short-circuit."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self._lock = threading.RLock()
        self._entries: dict[str, tuple[Any, float, str]] = {}

    def set(self, key: str, value: Any, *, timestamp: float | None = None, origin: str | None = None) -> None:
        ts = time.time() if timestamp is None else float(timestamp)
        org = self.node_id if origin is None else str(origin)
        with self._lock:
            cur = self._entries.get(key)
            if cur is None or (ts, org) >= (cur[1], cur[2]):
                self._entries[key] = (value, ts, org)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            item = self._entries.get(key)
            return default if item is None else item[0]

    def digest(self) -> str:
        with self._lock:
            canon = [
                [k, v, round(ts, 6), org]
                for k, (v, ts, org) in sorted(self._entries.items(), key=lambda kv: kv[0])
            ]
        raw = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                k: {"value": v, "ts": ts, "node_id": org}
                for k, (v, ts, org) in self._entries.items()
            }

    def merge(self, remote_entries: dict[str, Any]) -> int:
        updated = 0
        with self._lock:
            for k, rec in remote_entries.items():
                if isinstance(rec, dict) and "ts" in rec:
                    val = rec.get("value")
                    ts = float(rec.get("ts", 0.0))
                    org = str(rec.get("node_id", ""))
                elif isinstance(rec, (list, tuple)) and len(rec) == 3:
                    val, ts, org = rec[0], float(rec[1]), str(rec[2])
                else:
                    val, ts, org = rec, 0.0, ""
                cur = self._entries.get(k)
                if cur is None or (ts, org) > (cur[1], cur[2]):
                    self._entries[k] = (val, ts, org)
                    updated += 1
        return updated


_NEXTER_ATTR_CACHE: dict[tuple[str, ...], Any] = {}


def _load_nexter_attr(*names: str) -> Any:
    if names in _NEXTER_ATTR_CACHE:
        return _NEXTER_ATTR_CACHE[names]
    found = None
    for mod_name in ("nexus.nexter", "nexus.nexter.crdt", "nexus.nexter.algorithms"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for name in names:
            val = getattr(mod, name, None)
            if val is not None:
                found = val
                break
        if found is not None:
            break
    _NEXTER_ATTR_CACHE[names] = found
    return found


def _make_crdt(node_id: str) -> Any:
    cls = _load_nexter_attr("MeshStateCRDT")
    if cls is not None:
        try:
            return cls(node_id)
        except Exception:
            pass
    return LocalMeshStateCRDT(node_id)


def _crdt_upsert_peer_safe(crdt: Any, peer_id: str, info: dict[str, Any]) -> None:
    if hasattr(crdt, "upsert_peer") and callable(crdt.upsert_peer):
        crdt.upsert_peer(peer_id, info)
    elif hasattr(crdt, "set") and callable(crdt.set):
        crdt.set(f"peer.{peer_id}", info)


def _crdt_set_meta_safe(crdt: Any, key: str, value: Any) -> None:
    if hasattr(crdt, "shard_meta") and hasattr(crdt, "hlc"):
        crdt.shard_meta.set(key, value, crdt.hlc.now())
        if hasattr(crdt, "_invalidate"):
            crdt._invalidate()
    elif hasattr(crdt, "set") and callable(crdt.set):
        crdt.set(key, value)


@dataclass(slots=True)
class _FreivaldsResult:
    ok: bool
    k_rounds: int
    mismatches: int


def _run_lsd_radix_sort(values: list[int]) -> list[int]:
    arr = np.asarray(values, dtype=np.int64)
    if arr.size == 0:
        return []
    sorter_cls = _load_nexter_attr("LSDRadixSorter")
    u = np.ascontiguousarray(arr.astype(np.uint64) ^ np.uint64(1 << 63), dtype=np.uint64)
    if sorter_cls is not None:
        try:
            sorted_u = sorter_cls().sort(u)
            return [int(x) for x in (np.asarray(sorted_u, dtype=np.uint64) ^ np.uint64(1 << 63)).astype(np.int64).tolist()]
        except Exception:
            pass
    for shift in range(0, 64, 8):
        keys = (u >> np.uint64(shift)) & np.uint64(0xFF)
        if np.all(keys == keys[0]):
            continue
        order = np.argsort(keys, kind="stable")
        u = u[order]
    return [int(x) for x in (u ^ np.uint64(1 << 63)).astype(np.int64).tolist()]


def _run_freivalds_verify(a: np.ndarray, b: np.ndarray, c: np.ndarray, k_rounds: int) -> dict[str, Any]:
    k_imm = int(max(1, k_rounds))
    verifier_cls = _load_nexter_attr("FreivaldsVerifier")
    if verifier_cls is not None:
        verifier = verifier_cls(k_rounds=k_imm)
        res = verifier.verify(a, b, c, k_rounds=k_imm, rtol=1e-4, atol=1e-4)
        # Contract: read `.ok` (NOT `.passed`) and preserve immutable `k_rounds`.
        return {"ok": bool(res.ok), "k_rounds": int(res.k_rounds), "source": "nexus.nexter"}

    rng = np.random.default_rng(0)
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)
    n = b64.shape[1]
    mismatches = 0
    for _ in range(k_imm):
        r = rng.integers(0, 2, size=(n, 1)).astype(np.float64)
        lhs = a64 @ (b64 @ r)
        rhs = c64 @ r
        if not np.allclose(lhs, rhs, rtol=1e-4, atol=1e-4):
            mismatches += 1
            break
    out = _FreivaldsResult(ok=(mismatches == 0), k_rounds=k_imm, mismatches=mismatches)
    return {"ok": out.ok, "k_rounds": out.k_rounds, "mismatches": out.mismatches, "source": "fallback"}


def _run_crt_ntt_convolve(a: list[int], b: list[int]) -> dict[str, Any]:
    conv_cls = _load_nexter_attr("CRTNTTConvolver")
    if conv_cls is not None and a and b:
        try:
            a_arr = np.asarray(a, dtype=np.uint64)
            b_arr = np.asarray(b, dtype=np.uint64)
            # Contract: unpack exact `(hi, lo)` 2-tuple order
            hi, lo = conv_cls().convolve(a_arr, b_arr)
            return {
                "hi": [int(x) for x in np.asarray(hi, dtype=np.uint64).tolist()],
                "lo": [int(x) for x in np.asarray(lo, dtype=np.uint64).tolist()],
                "source": "nexus.nexter",
            }
        except Exception:
            pass
    n_out = max(0, len(a) + len(b) - 1)
    if n_out == 0:
        return {"hi": [], "lo": [], "source": "fallback"}
    acc = [0] * n_out
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            acc[i + j] += int(ai) * int(bj)
    hi = [int(v >> 64) for v in acc]
    lo = [int(v & 0xFFFFFFFFFFFFFFFF) for v in acc]
    return {"hi": hi, "lo": lo, "source": "fallback"}


def _crdt_digest_safe(crdt: Any) -> str:
    fn = getattr(crdt, "digest", None)
    if callable(fn):
        return str(fn())
    return ""


def _crdt_snapshot_safe(crdt: Any) -> dict[str, Any]:
    for name in ("to_dict", "snapshot"):
        attr = getattr(crdt, name, None)
        if callable(attr):
            return dict(attr())
    return {}


def _crdt_merge_safe(crdt: Any, entries: dict[str, Any]) -> bool:
    fn = getattr(crdt, "merge", None)
    if callable(fn):
        res = fn(entries)
        return bool(res)
    return False


_LAST_NUM_THREADS: int = -1
_CACHED_ISA_NAME: str | None = None


def _cached_isa_name() -> str:
    global _CACHED_ISA_NAME
    if _CACHED_ISA_NAME is None:
        _CACHED_ISA_NAME = isa_name()
    return _CACHED_ISA_NAME


class NexusWorkerServer:
    """Zero-trust async multiplexed NXC2 worker backed by NexusVaultHypervisor."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9101,
        node_id: str = "worker-0",
        ram_budget_mb: float = 512.0,
        vault_dir: str | None = None,
        threads: int = 2,
        default_mode: int = NEXUS_MODE_X12,
        require_auth: bool = False,
        identity: Any | None = None,
        cluster_secret: str | None = None,
        replay_guard: Any | None = None,
        max_payload_bytes: int = MAX_FRAME_PAYLOAD_BYTES,
        crdt: Any | None = None,
        _psk_bytes: bytes | None = None,
        fresh_dir: bool | None = None,
    ) -> None:
        global _LAST_NUM_THREADS
        self.host = host
        self.bound_port: int = int(port)
        self.port: int = int(port)
        self.node_id = node_id
        is_fresh = bool(fresh_dir) if fresh_dir is not None else (vault_dir is None)
        self.vault_dir = vault_dir or tempfile.mkdtemp(prefix=f"nxworker_{node_id}_")
        if threads > 0 and native_available:
            cur_threads = int(get_num_threads())
            if int(threads) != cur_threads:
                set_num_threads(int(threads))
            _LAST_NUM_THREADS = int(threads)
        elif threads > 0 and int(threads) != _LAST_NUM_THREADS:
            set_num_threads(int(threads))
            _LAST_NUM_THREADS = int(threads)
        self.threads = int(threads)
        self.max_payload_bytes = int(max_payload_bytes)

        node_id_cls, replay_cls, cap_cls = load_security_types()
        self._cap_cls = cap_cls
        self.require_auth = bool(require_auth)
        self.cluster_secret = cluster_secret
        if _psk_bytes is not None:
            self._cap_signing_key = bytes(_psk_bytes)
        elif cluster_secret:
            self._cap_signing_key = hashlib.sha256(cluster_secret.encode("utf-8")).digest()
        else:
            self._cap_signing_key = secrets.token_bytes(32)
        if identity is not None:
            self.identity = identity
        elif cluster_secret:
            try:
                self.identity = node_id_cls(node_id, cluster_secret=self._cap_signing_key)
            except TypeError:
                self.identity = node_id_cls(node_id)
        else:
            self.identity = node_id_cls(node_id)
        self.replay_guard = replay_guard if replay_guard is not None else replay_cls()

        self.crdt = crdt if crdt is not None else _make_crdt(node_id)
        self._crdt_lock = threading.RLock()

        self.evicted_recent: list[str] = []
        self.vault = NexusVaultHypervisor(
            self.vault_dir,
            ram_budget_mb=ram_budget_mb,
            default_mode=default_mode,
            on_evict=lambda k: self.evicted_recent.append(k),
            fresh_dir=is_fresh,
        )
        self.id_to_key: dict[int, str] = {}
        self.moe_triplets: dict[tuple[int, int], tuple[str, str, str]] = {}
        self.ops_completed: int = 0
        self.inflight_ops: int = 0
        self.wire_rx_bytes: int = 0
        self.wire_tx_bytes: int = 0
        self._server: asyncio.AbstractServer | None = None
        self._stop_event: asyncio.Event | None = None
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._ping_cache_key: tuple[Any, ...] | None = None
        self._ping_cache_bytes: bytes = b""
        self._ping_cache_ts: float = 0.0
        self._shm_tx: ShmRingSlab | None = None
        self._shm_rx_cache: dict[str, ShmRingSlab] = {}
        self._doorbell_ids: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._fwd_peers: dict[str, dict[str, Any]] = {}

        # Advertise self in replicated CRDT
        _crdt_upsert_peer_safe(self.crdt, node_id, {"node_id": node_id, "alive": True, "threads": self.threads})

    def _ensure_shm_tx(self) -> ShmRingSlab:
        if self._shm_tx is None or self._shm_tx._closed:
            self._shm_tx = ShmRingSlab(size=DEFAULT_SHM_SLAB_BYTES, create=True)
        return self._shm_tx

    def warm_shm_tx(self) -> ShmRingSlab:
        """Pre-allocate the 2 MiB SHM TX slab off the serial handshake event-loop path."""
        return self._ensure_shm_tx()

    def _register_key(self, key: str) -> int:
        sid = shard_key_to_u64(key)
        self.id_to_key[sid] = key
        if key.startswith("moe.L"):
            parts = key.split(".")
            if len(parts) == 4 and parts[1].startswith("L") and parts[2].startswith("E"):
                li = int(parts[1][1:])
                ei = int(parts[2][1:])
                role = parts[3]
                g, u, d = self.moe_triplets.get((li, ei), ("", "", ""))
                if role == "gate":
                    g = key
                elif role == "up":
                    u = key
                elif role == "down":
                    d = key
                self.moe_triplets[(li, ei)] = (g, u, d)
        return sid

    def _issue_capability(self, subject: str, scopes: list[str], ttl_s: float = 3600.0) -> Any:
        if hasattr(self.identity, "issue_token") and callable(self.identity.issue_token):
            return self.identity.issue_token(
                subject,
                scopes,
                ttl_s=ttl_s,
                max_payload_bytes=self.max_payload_bytes,
            )
        if hasattr(self._cap_cls, "issue"):
            return self._cap_cls.issue(
                subject=subject,
                issuer=self.node_id,
                scopes=scopes,
                ttl_s=ttl_s,
                signing_key=self._cap_signing_key,
            )
        return None

    def _build_session_ticket(self, subject: str, scopes: list[str], ttl_s: float = 3600.0) -> str:
        body = json.dumps(
            {
                "sub": subject,
                "iss": self.node_id,
                "scopes": scopes,
                "exp": round(time.time() + float(ttl_s), 3),
                "jti": secrets.token_hex(8),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        sig = self.identity.sign(b"nxc2-ticket-v1|" + body) if hasattr(self.identity, "sign") else hmac.new(
            self._cap_signing_key, b"nxc2-ticket-v1|" + body, hashlib.sha256
        ).digest()
        return base64.b64encode(body).decode("ascii") + "." + base64.b64encode(sig).decode("ascii")

    def _verify_session_ticket(self, ticket: str, subject: str) -> tuple[bool, list[str]]:
        try:
            body_b64, sig_b64 = str(ticket).split(".", 1)
            body = base64.b64decode(body_b64.encode("ascii"))
            sig = base64.b64decode(sig_b64.encode("ascii"))
            msg = b"nxc2-ticket-v1|" + body
            if hasattr(self.identity, "verify"):
                try:
                    ok = bool(self.identity.verify(msg, sig, peer_node_id=self.node_id))
                except TypeError:
                    ok = bool(self.identity.verify(msg, sig))
            else:
                expected = hmac.new(self._cap_signing_key, msg, hashlib.sha256).digest()
                ok = hmac.compare_digest(sig, expected)
            if not ok:
                return False, []
            data = json.loads(body.decode("utf-8"))
            if str(data.get("iss", "")) != self.node_id or str(data.get("sub", "")) != subject:
                return False, []
            if time.time() >= float(data.get("exp", 0.0)):
                return False, []
            return True, [str(s) for s in data.get("scopes", [])]
        except Exception:
            return False, []

    def _get_ping_compact_bytes(self) -> bytes:
        return (
            f'{{"id":"{self.node_id}","o":{self.ops_completed},"s":{len(self.vault._index)},"ok":1}}'
        ).encode("utf-8")

    def _get_ping_bytes(self) -> bytes:
        """Return cached OP_PING capabilities JSON bytes, invalidated on state changes or TTL."""
        now = time.monotonic()
        crdt_dig = getattr(self.crdt, "_cached_digest", None)
        if crdt_dig is None:
            crdt_dig = _crdt_digest_safe(self.crdt)
        key = (
            self.ops_completed,
            len(self.vault._index),
            len(self.vault._hot),
            len(self.vault._nxar_blobs),
            self.require_auth,
            crdt_dig,
        )
        if self._ping_cache_key == key and self._ping_cache_bytes and (now - self._ping_cache_ts) < 2.0:
            return self._ping_cache_bytes
        raw = json.dumps(self._build_capabilities_payload()).encode("utf-8")
        self._ping_cache_key = key
        self._ping_cache_bytes = raw
        self._ping_cache_ts = now
        return raw

    def _build_capabilities_payload(
        self,
        vt: dict[str, Any] | None = None,
        *,
        include_vault: bool = True,
        crdt_digest: str | None = None,
    ) -> dict[str, Any]:
        if not self.vault._hot and not self.vault._nxar_blobs:
            shards_count = len(self.vault._index)
        else:
            shards_count = len(self.vault.all_keys())
        payload: dict[str, Any] = {
            "node_id": self.node_id,
            "protocol": "NXC2",
            "ops": self.ops_completed,
            "threads": self.threads,
            "native_lib": native_available,
            "isa": _cached_isa_name(),
            "ram_budget_mb": round(self.vault.ram_budget_bytes / (1024 * 1024), 2),
            "shards_count": shards_count,
            "require_auth": self.require_auth,
            "crdt_digest": _crdt_digest_safe(self.crdt) if crdt_digest is None else crdt_digest,
        }
        if include_vault:
            payload["vault"] = vt if vt is not None else self.vault.telemetry()
        return payload

    def _build_lightweight_telemetry_dict(self, *, crdt_digest: str | None = None) -> dict[str, Any]:
        """Lightweight handshake telemetry without invoking detect_host_nexter_unit()."""
        ram_budget_mb = round(self.vault.ram_budget_bytes / (1024 * 1024), 2)
        ram_hot_bytes = int(self.vault._hot_bytes)
        return {
            "node_id": self.node_id,
            "ops": self.ops_completed,
            "inflight": self.inflight_ops,
            "threads": self.threads,
            "ram_used_mb": round(ram_hot_bytes / (1024 * 1024), 2),
            "ram_budget_mb": ram_budget_mb,
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "thermal_c": 45.0,
            "crdt_digest": _crdt_digest_safe(self.crdt) if crdt_digest is None else crdt_digest,
            "nexter_vector": {
                "node_id": self.node_id,
                "threads": self.threads,
                "inflight": self.inflight_ops,
                "ram_hot_bytes": ram_hot_bytes,
                "ram_budget_bytes": int(self.vault.ram_budget_bytes),
                "vault_bytes_saved": 0,
                "vault_cold_bpw": 0.0,
                "entropy_bypass_count": int(self.vault.entropy_bypass_count),
                "thrash_guard_state": str(getattr(self.vault._thrash_guard, "state", "NORMAL")),
            },
            "vault": {},
        }

    def _build_telemetry_dict(self, vt: dict[str, Any] | None = None) -> dict[str, Any]:
        vault_tel = vt if vt is not None else self.vault.telemetry()
        return {
            "node_id": self.node_id,
            "ops": self.ops_completed,
            "inflight": self.inflight_ops,
            "threads": self.threads,
            "ram_used_mb": vault_tel["hot_ram_mb"],
            "ram_budget_mb": vault_tel["ram_budget_mb"],
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "thermal_c": 45.0,
            "crdt_digest": _crdt_digest_safe(self.crdt),
            "nexter_vector": {
                "node_id": self.node_id,
                "threads": self.threads,
                "inflight": self.inflight_ops,
                "ram_hot_bytes": vault_tel["nexter_unit"]["ram_hot_bytes"],
                "ram_budget_bytes": vault_tel["nexter_unit"]["ram_budget_bytes"],
                "vault_bytes_saved": vault_tel["vault_bytes_saved"],
                "vault_cold_bpw": vault_tel["vault_cold_bpw"],
                "entropy_bypass_count": vault_tel["entropy_bypass_count"],
                "thrash_guard_state": vault_tel["thrash_guard_state"],
            },
            "vault": vault_tel,
        }

    def _handle_auth_handshake(
        self,
        payload: bytes,
        *,
        peer_is_loopback: bool = False,
        conn_id: int = 0,
    ) -> tuple[int, bytes, dict[str, Any] | None]:
        try:
            req = json.loads(payload.decode("utf-8"))
        except Exception:
            return STATUS_BAD_PAYLOAD, b'{"error":"invalid_auth_json"}', None

        client_id = str(req.get("node_id", ""))
        nonce = str(req.get("nonce", ""))
        ts = float(req.get("timestamp", 0.0))
        req_scopes = list(req.get("scopes", ["*"]))
        if not client_id or not nonce:
            return STATUS_AUTH_FAILED, b'{"error":"missing_identity_or_nonce"}', None

        if not self.replay_guard.check_and_record(f"{client_id}:{nonce}", ts):
            return STATUS_REPLAY_DETECTED, b'{"error":"replay_detected"}', None

        transcript = f"{client_id}|{nonce}|{ts:.3f}".encode("utf-8")
        peer_pk_b64 = req.get("public_key_b64")
        peer_pk: bytes | None = None
        verified = False
        resumed = False
        ikm = b""

        psk = self._cap_signing_key if self.cluster_secret else b""
        ticket_in = req.get("session_ticket")
        if ticket_in and self.cluster_secret:
            t_ok, t_scopes = self._verify_session_ticket(str(ticket_in), client_id)
            if t_ok:
                client_mac_hex = str(req.get("client_mac", ""))
                expected = hmac.new(psk, transcript, hashlib.sha256).hexdigest()
                if client_mac_hex and hmac.compare_digest(client_mac_hex, expected):
                    verified = True
                    resumed = True
                    ikm = psk
                    if not req.get("scopes"):
                        req_scopes = t_scopes
        elif ticket_in and peer_pk_b64 and req.get("client_sig_b64"):
            t_ok, t_scopes = self._verify_session_ticket(str(ticket_in), client_id)
            if t_ok:
                try:
                    peer_pk_str = str(peer_pk_b64)
                    peer_pk = base64.b64decode(peer_pk_str.encode("ascii"))
                    sig = base64.b64decode(str(req["client_sig_b64"]).encode("ascii"))
                    if hasattr(self.identity, "verify"):
                        try:
                            verified = bool(
                                self.identity.verify(
                                    transcript, sig, peer_node_id=client_id, peer_pubkey_b64=peer_pk_str
                                )
                            )
                        except TypeError:
                            verified = bool(self.identity.verify(transcript, sig, peer_pk))
                    if verified:
                        from .protocol import identity_pubkey_bytes

                        resumed = True
                        ikm = hashlib.sha256(peer_pk + identity_pubkey_bytes(self.identity)).digest()
                        if not req.get("scopes"):
                            req_scopes = t_scopes
                except Exception:
                    verified = False

        if not verified and self.cluster_secret:
            client_mac_hex = str(req.get("client_mac", ""))
            expected = hmac.new(psk, transcript, hashlib.sha256).hexdigest()
            if client_mac_hex and hmac.compare_digest(client_mac_hex, expected):
                verified = True
                ikm = psk
        elif not verified and peer_pk_b64 and req.get("client_sig_b64"):
            try:
                peer_pk_str = str(peer_pk_b64)
                peer_pk = base64.b64decode(peer_pk_str.encode("ascii"))
                sig = base64.b64decode(str(req["client_sig_b64"]).encode("ascii"))
                if hasattr(self.identity, "verify"):
                    try:
                        # nexus.nexter.security.NodeIdentity requires pinned keys (no unpinned TOFU).
                        verified = bool(
                            self.identity.verify(
                                transcript, sig, peer_node_id=client_id, peer_pubkey_b64=peer_pk_str
                            )
                        )
                    except TypeError:
                        verified = bool(self.identity.verify(transcript, sig, peer_pk))
                if verified:
                    from .protocol import identity_pubkey_bytes

                    ikm = hashlib.sha256(peer_pk + identity_pubkey_bytes(self.identity)).digest()
            except Exception:
                verified = False

        if not verified:
            return STATUS_AUTH_FAILED, b'{"error":"invalid_credentials"}', None

        server_nonce = secrets.token_hex(16)
        salt = (nonce + ":" + server_nonce).encode("utf-8")
        session_key = hkdf_sha256(ikm, salt=salt, info=b"nxc2-session-v1", length=32)
        cap_tok = self._issue_capability(client_id, req_scopes)
        cap_dict = cap_tok.to_dict() if hasattr(cap_tok, "to_dict") else {"subject": client_id, "scopes": req_scopes}
        ticket_out = self._build_session_ticket(client_id, req_scopes) if req.get("want_ticket", False) else ""

        srv_transcript = f"{self.node_id}|{client_id}|{nonce}|{server_nonce}".encode("utf-8")
        srv_mac = hmac.new(session_key, srv_transcript, hashlib.sha256).hexdigest()
        srv_pk_b64 = (
            self.identity.public_key_b64()
            if hasattr(self.identity, "public_key_b64")
            else ""
        )
        req_scheme = str(req.get("mac_scheme", "hmac_sha256"))
        neg_scheme = "aes_gmac" if (req_scheme == "aes_gmac" and aes_gmac_available()) else "hmac_sha256"
        # Strictly verify actual client socket peer IP is loopback (never trusts self.host == 0.0.0.0).
        req_boot = str(req.get("host_boot_id", ""))
        same_host = bool(
            req.get("local_host", False)
            and peer_is_loopback
            and req_boot
            and req_boot.split("-", 2)[1:2] == HOST_BOOT_ID.split("-", 2)[1:2]
        )
        shm_tx_name = ""
        doorbell_id = ""
        if same_host:
            # Lazy SHM slab allocation: only advertise if already allocated; otherwise allocate on first >=32 KiB transfer.
            if self._shm_tx is not None and not self._shm_tx._closed:
                shm_tx_name = self._shm_tx.name
            if req_boot == HOST_BOOT_ID and self._loop is not None:
                doorbell_id = f"{self.node_id}:{secrets.token_hex(8)}"

        # Merge piggybacked coordinator CRDT entries before computing the single digest.
        remote_crdt = req.get("crdt_entries")
        with self._crdt_lock:
            if isinstance(remote_crdt, dict) and remote_crdt:
                _crdt_merge_safe(self.crdt, remote_crdt)
            crdt_digest = _crdt_digest_safe(self.crdt)
            crdt_snap = _crdt_snapshot_safe(self.crdt)

        sess: dict[str, Any] = {
            "authenticated": True,
            "peer_node_id": client_id,
            "peer_public_key": peer_pk,
            "session_key": session_key,
            "mac_scheme": neg_scheme,
            "same_host": same_host,
            "peer_boot_id": req_boot,
            "cap_token": cap_tok,
            "req_replay": SeqReplayWindow(),
            "doorbell_id": doorbell_id,
        }
        if doorbell_id and self._loop is not None:
            def _on_doorbell(
                d_hdr: Nxc2Header,
                d_payload: bytes,
                reply_cb: Any,
                _sess: dict[str, Any] = sess,
                _cid: int = conn_id,
            ) -> None:
                asyncio.create_task(self._dispatch_doorbell_frame(_sess, _cid, d_hdr, d_payload, reply_cb))

            register_shm_doorbell(doorbell_id, self._loop, _on_doorbell)
            self._doorbell_ids.add(doorbell_id)

        rsp: dict[str, Any] = {
            "status": "authenticated",
            "resumed": resumed,
            "node_id": self.node_id,
            "server_nonce": server_nonce,
            "server_mac": srv_mac,
            "public_key_b64": srv_pk_b64,
            "mac_scheme": neg_scheme,
            "host_boot_id": HOST_BOOT_ID,
            "same_host": same_host,
            "capability_token": cap_dict,
            "crdt_digest": crdt_digest,
            "capabilities": self._build_capabilities_payload(include_vault=False, crdt_digest=crdt_digest),
            "telemetry": self._build_lightweight_telemetry_dict(crdt_digest=crdt_digest),
        }
        if ticket_out:
            rsp["session_ticket"] = ticket_out
        if shm_tx_name:
            rsp["shm_tx_name"] = shm_tx_name
        if doorbell_id:
            rsp["shm_doorbell_id"] = doorbell_id
        if isinstance(crdt_snap, dict) and len(crdt_snap) <= 16:
            rsp["crdt_entries"] = crdt_snap
        return STATUS_OK, json.dumps(rsp, separators=(",", ":")).encode("utf-8"), sess

    def _handle_cap_renew(self, sess: dict[str, Any], payload: bytes | memoryview) -> tuple[int, bytes]:
        try:
            req = json.loads(bytes(payload).decode("utf-8"))
        except Exception:
            return STATUS_BAD_PAYLOAD, b'{"error":"invalid_renew_json"}'
        nonce = str(req.get("nonce", ""))
        ts = float(req.get("timestamp", time.time()))
        if not nonce or not self.replay_guard.check_and_record(f"renew:{sess['peer_node_id']}:{nonce}", ts):
            return STATUS_REPLAY_DETECTED, b'{"error":"replay_detected"}'
        cur_cap = sess.get("cap_token")
        scopes = list(req.get("scopes", getattr(cur_cap, "scopes", ("*",))))
        new_cap = self._issue_capability(sess["peer_node_id"], scopes)
        sess["cap_token"] = new_cap
        return STATUS_OK, json.dumps({"capability_token": new_cap.to_dict()}).encode("utf-8")

    def _handle_tensor_put(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes]:
        del hdr
        key, encoding, mode, pin_hot, rows, cols, orig_cols, body = unpack_tensor_put_payload(payload)
        self._register_key(key)
        if encoding == TENSOR_ENC_BF16_X12:
            mat = NexusMatrix.from_bytes(body)
            self.vault.put_nexus_matrix_hot(key, mat)
        elif encoding in ENC_TO_QTYPE:
            qtype = ENC_TO_QTYPE[encoding]
            qmat = QuantMatrix(body, rows, cols, qtype, orig_cols=orig_cols)
            self.vault.put_quant_shard(key, qmat, pin_hot=pin_hot)
        elif encoding == TENSOR_ENC_BF16:
            u16 = np.frombuffer(body, dtype=np.uint16).reshape(rows, cols)
            self.vault.put_bf16_shard(key, u16, mode=mode or NEXUS_MODE_X12, pin_hot=pin_hot)
        else:
            return STATUS_BAD_PAYLOAD, f"unsupported encoding={encoding}".encode("utf-8")
        return STATUS_OK, b""

    def _handle_dense_linear(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes, int]:
        key = self.id_to_key.get(hdr.aux_u64)
        if not key or not self.vault.has_shard(key):
            return STATUS_MISSING_SHARD, b"", 0
        m_tokens = hdr.m_tokens
        h_dim = hdr.hidden_dim
        if hdr.flags & FLAG_BF16_X:
            x_u16 = np.frombuffer(payload, dtype=np.uint16).reshape(m_tokens, h_dim)
            x_f32 = bf16_u16_to_f32(x_u16)
        else:
            x_f32 = np.frombuffer(payload, dtype=np.float32).reshape(m_tokens, h_dim)

        y_f32 = self.vault.gemm_shard(key, x_f32)
        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return STATUS_OK, np.ascontiguousarray(y_f32, dtype=np.float32).tobytes(), FLAG_FP32_Y
        return STATUS_OK, f32_to_bf16_u16(y_f32).tobytes(), 0

    def _handle_moe_batch(self, hdr: Nxc2Header, payload: bytes) -> tuple[int, bytes, int]:
        m_w = hdr.m_tokens
        h_dim = hdr.hidden_dim
        r_w = hdr.n_routes
        li = hdr.layer_id

        _, r_tok, r_exp, r_wgt, x_u16 = unpack_moe_batch_payload(payload, m_w, h_dim, r_w)
        x_f32 = bf16_u16_to_f32(x_u16)
        y_acc = np.zeros((m_w, h_dim), dtype=np.float32)

        exp_groups: dict[int, list[tuple[int, float]]] = {}
        for i in range(r_w):
            ei = int(r_exp[i])
            exp_groups.setdefault(ei, []).append((int(r_tok[i]), float(r_wgt[i])))

        for ei, items in exp_groups.items():
            trip = self.moe_triplets.get((li, ei))
            if not trip or not all(trip):
                return STATUS_MISSING_SHARD, b"", 0
            gk, uk, dk = trip
            if not (self.vault.has_shard(gk) and self.vault.has_shard(uk) and self.vault.has_shard(dk)):
                return STATUS_MISSING_SHARD, b"", 0
            mg = self.vault.acquire(gk)
            mu = self.vault.acquire(uk)
            md = self.vault.acquire(dk)
            tok_slots = np.asarray([t for t, _ in items], dtype=np.int64)
            w_arr = np.asarray([w for _, w in items], dtype=np.float32)
            x_sub = np.ascontiguousarray(x_f32[tok_slots], dtype=np.float32)
            y_sub = eval_swiglu_handles(mg, mu, md, x_sub, weights=w_arr)
            for idx_local, slot in enumerate(tok_slots):
                y_acc[slot] += y_sub[idx_local]

        self.ops_completed += 1
        if hdr.flags & FLAG_FP32_Y:
            return STATUS_OK, y_acc.tobytes(), FLAG_FP32_Y | FLAG_REDUCE_LOCAL
        return STATUS_OK, f32_to_bf16_u16(y_acc).tobytes(), FLAG_REDUCE_LOCAL

    def _handle_crdt_gossip(self, payload: bytes | memoryview) -> tuple[int, bytes]:
        req = json.loads(bytes(payload).decode("utf-8")) if payload else {}
        remote_digest = str(req.get("digest", ""))
        remote_entries = req.get("entries")
        with self._crdt_lock:
            local_digest = _crdt_digest_safe(self.crdt)
            if remote_digest and remote_digest == local_digest and not remote_entries:
                return STATUS_OK, json.dumps({"in_sync": True, "digest": local_digest}).encode("utf-8")
            merged = 0
            if isinstance(remote_entries, dict) and remote_entries:
                merged = _crdt_merge_safe(self.crdt, remote_entries)
            new_digest = _crdt_digest_safe(self.crdt)
            in_sync = bool(remote_digest) and (remote_digest == new_digest)
            rsp: dict[str, Any] = {"in_sync": in_sync, "digest": new_digest, "merged": merged}
            if not in_sync:
                rsp["entries"] = _crdt_snapshot_safe(self.crdt)
        return STATUS_OK, json.dumps(rsp).encode("utf-8")

    def _handle_peer_telemetry(self) -> tuple[int, bytes]:
        return STATUS_OK, json.dumps(self._build_telemetry_dict()).encode("utf-8")

    def _handle_nexter_job(self, payload: bytes | memoryview) -> tuple[int, bytes]:
        req = json.loads(bytes(payload).decode("utf-8"))
        job = str(req.get("job", ""))
        args = req.get("args", {})
        if job == "lsd_radix_sort":
            sorted_vals = _run_lsd_radix_sort(list(args.get("values", [])))
            self.ops_completed += 1
            return STATUS_OK, json.dumps({"job": job, "sorted": sorted_vals}).encode("utf-8")
        if job == "freivalds_verify":
            a = np.asarray(args["A"], dtype=np.float64)
            b = np.asarray(args["B"], dtype=np.float64)
            c = np.asarray(args["C"], dtype=np.float64)
            k_rounds = int(args.get("k_rounds", 8))
            res = _run_freivalds_verify(a, b, c, k_rounds)
            self.ops_completed += 1
            return STATUS_OK, json.dumps({"job": job, **res}).encode("utf-8")
        if job == "crt_ntt_convolve":
            res = _run_crt_ntt_convolve(list(args.get("a", [])), list(args.get("b", [])))
            self.ops_completed += 1
            return STATUS_OK, json.dumps({"job": job, **res}).encode("utf-8")
        return STATUS_BAD_PAYLOAD, json.dumps({"error": f"unknown_job:{job}"}).encode("utf-8")

    @staticmethod
    def _parse_host_port(hp: str) -> tuple[str, int]:
        s = hp.strip()
        if s.startswith("tcp://"):
            s = s[6:]
        if s.startswith("["):
            rb = s.find("]")
            if rb < 0 or rb + 2 >= len(s) or s[rb + 1] != ":":
                raise ValueError(f"invalid_stage_endpoint:{hp}")
            return s[1:rb], int(s[rb + 2 :])
        host, port_s = s.rsplit(":", 1)
        return host, int(port_s)

    async def _forward_pipeline_rpc(
        self,
        host_port: str,
        req_hdr: Nxc2Header,
        req_payload: bytes,
        *,
        timeout: float = 15.0,
    ) -> tuple[Nxc2Header, bytes]:
        """Forward one pipeline hop over a cached per-peer TCP connection with independent per-hop auth."""
        for attempt in range(2):
            entry = self._fwd_peers.get(host_port)
            if entry is None:
                host, port = self._parse_host_port(host_port)
                if host in LOCAL_HOST_NAMES:
                    raw_sock = create_tuned_loopback_socket(host, port, is_server=False)
                    try:
                        await asyncio.wait_for(asyncio.get_running_loop().sock_connect(raw_sock, (host, port)), timeout=timeout)
                        reader, writer = await asyncio.wait_for(
                            asyncio.open_connection(sock=raw_sock, limit=64 * 1024 * 1024), timeout=timeout
                        )
                    except Exception:
                        raw_sock.close()
                        raise
                else:
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_connection(host, port, limit=64 * 1024 * 1024), timeout=timeout
                    )
                    sock = writer.get_extra_info("socket")
                    if sock is not None:
                        tune_tcp_socket(sock, is_loopback=False)
                entry = {
                    "reader": reader,
                    "writer": writer,
                    "lock": asyncio.Lock(),
                    "session_key": None,
                    "mac_scheme": "hmac_sha256",
                    "authenticated": not self.require_auth,
                    "next_req_id": 1,
                }
                self._fwd_peers[host_port] = entry

            lock: asyncio.Lock = entry["lock"]
            async with lock:
                try:
                    reader = entry["reader"]
                    writer = entry["writer"]
                    if self.require_auth and not entry["authenticated"]:
                        nonce = secrets.token_hex(16)
                        ts = time.time()
                        tx = f"{self.node_id}|{nonce}|{ts:.3f}".encode("utf-8")
                        auth_req: dict[str, Any] = {
                            "node_id": self.node_id,
                            "nonce": nonce,
                            "timestamp": ts,
                            "scopes": ["*"],
                            "mac_scheme": "hmac_sha256",
                            "local_host": False,
                        }
                        if not self.cluster_secret:
                            raise PermissionError("forward_auth_missing_cluster_secret")
                        psk = self._cap_signing_key
                        auth_req["client_mac"] = hmac.new(psk, tx, hashlib.sha256).hexdigest()
                        ar_rid = int(entry["next_req_id"])
                        entry["next_req_id"] = ar_rid + 1
                        ar_parts, ar_len = make_frame_parts(
                            magic=NXC2_MAGIC_REQ,
                            op=OP_AUTH_HANDSHAKE,
                            req_id=ar_rid,
                            payload=json.dumps(auth_req, separators=(",", ":")).encode("utf-8"),
                        )
                        write_frame_parts(writer, ar_parts, ar_len)
                        await writer.drain()
                        ar_hdr, ar_body = await asyncio.wait_for(
                            read_frame(reader, max_payload_bytes=self.max_payload_bytes), timeout=timeout
                        )
                        if ar_hdr.status != STATUS_OK:
                            raise PermissionError(f"forward_auth_failed_status={ar_hdr.status}")
                        ar_json = json.loads(ar_body.decode("utf-8"))
                        srv_nonce = str(ar_json.get("server_nonce", ""))
                        srv_node = str(ar_json.get("node_id", ""))
                        srv_mac = str(ar_json.get("server_mac", ""))
                        skey = hkdf_sha256(psk, salt=f"{nonce}:{srv_nonce}".encode("utf-8"), info=b"nxc2-session-v1", length=32)
                        exp_mac = hmac.new(skey, f"{srv_node}|{self.node_id}|{nonce}|{srv_nonce}".encode("utf-8"), hashlib.sha256).hexdigest()
                        if not srv_mac or not hmac.compare_digest(srv_mac, exp_mac):
                            raise PermissionError("forward_auth_server_mac_mismatch")
                        entry["session_key"] = skey
                        entry["authenticated"] = True

                    rid = int(entry["next_req_id"])
                    entry["next_req_id"] = rid + 1
                    use_key = entry["session_key"] if self.require_auth else None
                    parts, body_len = make_frame_parts(
                        magic=NXC2_MAGIC_REQ,
                        op=req_hdr.op,
                        req_id=rid,
                        payload=req_payload,
                        flags=req_hdr.flags,
                        layer_id=req_hdr.layer_id,
                        m_tokens=req_hdr.m_tokens,
                        hidden_dim=req_hdr.hidden_dim,
                        ffn_dim=req_hdr.ffn_dim,
                        n_routes=req_hdr.n_routes,
                        compute_ms=req_hdr.compute_ms,
                        session_key=use_key,
                        mac_scheme="hmac_sha256",
                    )
                    write_frame_parts(writer, parts, body_len)
                    await writer.drain()
                    rsp_hdr, rsp_body = await asyncio.wait_for(
                        read_frame(reader, max_payload_bytes=self.max_payload_bytes), timeout=timeout
                    )
                    if use_key is not None and rsp_hdr.is_signed:
                        unwrapped, ok = verify_frame_payload(
                            rsp_body,
                            signed=True,
                            session_key=use_key,
                            aad=header_auth_aad(rsp_hdr),
                            require_signed=True,
                            zero_copy=False,
                        )
                        if not ok:
                            raise PermissionError("peer_mac_verify_failed")
                        rsp_body = bytes(unwrapped)
                    return rsp_hdr, rsp_body
                except Exception:
                    self._fwd_peers.pop(host_port, None)
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass
                    if attempt == 0:
                        continue
                    raise
        raise ConnectionError(f"forward_exhausted:{host_port}")

    async def _handle_pipeline_forward(
        self,
        hdr: Nxc2Header,
        payload: bytes | memoryview,
    ) -> tuple[int, int, bytes, float]:
        t0 = time.perf_counter()
        try:
            meta, stages, act_mv = unpack_pipeline_forward_payload(payload)
        except Exception as exc:
            return STATUS_BAD_PAYLOAD, FLAG_ERR, json.dumps({"error": str(exc)}).encode("utf-8"), 0.0

        cur_stage = meta["cur_stage"]
        n_stages = meta["n_stages"]
        ttl_hops = meta["ttl_hops"]
        act_dtype = meta["act_dtype"]
        reply_mode = meta["reply_mode"]
        sd = stages[cur_stage]
        elem_sz = 4 if act_dtype == DTYPE_FP32 else 2
        m_tokens = hdr.m_tokens
        stage_op = sd.op if sd.op else OP_DENSE_LINEAR

        try:
            if stage_op == OP_DENSE_LINEAR:
                if sd.cols <= 0 or (len(act_mv) % (sd.cols * elem_sz)) != 0:
                    raise ValueError("pipeline_act_shape_mismatch")
                m_tokens = len(act_mv) // (sd.cols * elem_sz)
                if act_dtype == DTYPE_FP32:
                    x_f32 = np.frombuffer(act_mv, dtype=np.float32).reshape(m_tokens, sd.cols)
                else:
                    x_f32 = bf16_u16_to_f32(np.frombuffer(act_mv, dtype=np.uint16).reshape(m_tokens, sd.cols))
                key = self.id_to_key.get(sd.tensor_id)
                if not key or not self.vault.has_shard(key):
                    hdr.layer_id = cur_stage
                    hdr.aux_u64 = cur_stage
                    return STATUS_ROUTE_FAILED, FLAG_ERR, b'{"error":"local_stage_missing"}', 0.0
                y_f32 = np.ascontiguousarray(await asyncio.to_thread(self.vault.gemm_shard, key, x_f32), dtype=np.float32)
                if sd.act_mode == 1:
                    y_f32 = y_f32 / (1.0 + np.exp(-np.clip(y_f32, -30.0, 30.0)))
                elif sd.act_mode == 2:
                    import math as _m

                    y_f32 = (0.5 * y_f32 * (1.0 + np.vectorize(_m.erf, otypes=[np.float32])(y_f32 * 0.7071067811865475))).astype(np.float32)
                elif sd.act_mode == 3 and y_f32.shape == x_f32.shape:
                    y_f32 = y_f32 + x_f32
                out_cols = int(y_f32.shape[1])
            elif stage_op == OP_MOE_BATCH:
                moe_hdr = Nxc2Header(
                    magic=hdr.magic,
                    version=hdr.version,
                    op=OP_MOE_BATCH,
                    flags=FLAG_BF16_X | FLAG_FP32_Y,
                    req_id=hdr.req_id,
                    layer_id=sd.layer_id,
                    expert_id=0,
                    m_tokens=m_tokens,
                    hidden_dim=sd.cols,
                    ffn_dim=sd.rows,
                    n_routes=hdr.n_routes,
                    payload_bytes=len(act_mv),
                    status=0,
                    reserved=0,
                    compute_ms=0.0,
                    aux_u64=0,
                    pad_u32=0,
                )
                st_m, body_m, _ = await asyncio.to_thread(self._handle_moe_batch, moe_hdr, bytes(act_mv))
                if st_m != STATUS_OK:
                    hdr.layer_id = cur_stage
                    hdr.aux_u64 = cur_stage
                    return STATUS_ROUTE_FAILED, FLAG_ERR, b'{"error":"local_moe_stage_failed"}', 0.0
                y_f32 = np.frombuffer(body_m, dtype=np.float32).reshape(m_tokens, -1)
                out_cols = int(y_f32.shape[1])
            else:
                hdr.layer_id = cur_stage
                hdr.aux_u64 = cur_stage
                return STATUS_ROUTE_FAILED, FLAG_ERR, b'{"error":"unsupported_pipeline_stage_op"}', 0.0
        except Exception as exc:
            hdr.layer_id = cur_stage
            hdr.aux_u64 = cur_stage
            return STATUS_ROUTE_FAILED, FLAG_ERR, json.dumps({"error": str(exc), "failed_stage": cur_stage}).encode("utf-8"), 0.0

        self.ops_completed += 1
        total_ms = float(hdr.compute_ms) + (time.perf_counter() - t0) * 1000.0
        if act_dtype == DTYPE_BF16:
            y_wire = f32_to_bf16_u16(y_f32).tobytes()
            y_flag = 0
        else:
            y_wire = np.ascontiguousarray(y_f32, dtype=np.float32).tobytes()
            y_flag = FLAG_FP32_Y

        if cur_stage + 1 >= n_stages:
            ret_fp32 = (act_dtype == DTYPE_FP32) or bool(hdr.flags & FLAG_FP32_Y)
            if ret_fp32:
                out_bytes = np.ascontiguousarray(y_f32, dtype=np.float32).tobytes()
                out_flags = FLAG_FP32_Y
            else:
                out_bytes = y_wire
                out_flags = 0
            hdr.layer_id = sd.layer_id
            hdr.m_tokens = m_tokens
            hdr.hidden_dim = out_cols
            hdr.aux_u64 = cur_stage
            return STATUS_OK, out_flags, out_bytes, total_ms

        next_stage = cur_stage + 1
        next_sd = stages[next_stage]
        fwd_payload = pack_pipeline_forward_payload(
            stages,
            y_wire,
            cur_stage=next_stage,
            ttl_hops=ttl_hops - 1,
            act_dtype=act_dtype,
            reply_mode=reply_mode,
        )
        fwd_hdr = Nxc2Header(
            magic=NXC2_MAGIC_REQ,
            version=2,
            op=OP_PIPELINE_FORWARD,
            flags=hdr.flags,
            req_id=0,
            layer_id=next_sd.layer_id,
            expert_id=0,
            m_tokens=m_tokens,
            hidden_dim=next_sd.cols,
            ffn_dim=next_sd.rows,
            n_routes=0,
            payload_bytes=len(fwd_payload),
            status=0,
            reserved=0,
            compute_ms=total_ms,
            aux_u64=0,
            pad_u32=0,
        )
        try:
            peer_rsp, peer_body = await self._forward_pipeline_rpc(next_sd.host_port, fwd_hdr, fwd_payload)
        except Exception as exc:
            hdr.layer_id = next_stage
            hdr.m_tokens = m_tokens
            hdr.hidden_dim = out_cols
            hdr.aux_u64 = cur_stage
            if reply_mode == 1:
                err_j = json.dumps({
                    "error": str(exc),
                    "failed_stage": next_stage,
                    "last_completed_stage": cur_stage,
                    "y_bytes": len(y_wire),
                }).encode("utf-8")
                return STATUS_ROUTE_FAILED, FLAG_ERR | y_flag, err_j, total_ms
            return STATUS_ROUTE_FAILED, FLAG_ERR | y_flag, y_wire, total_ms

        if peer_rsp.status != STATUS_OK or (peer_rsp.flags & FLAG_ERR):
            hdr.layer_id = peer_rsp.layer_id
            hdr.m_tokens = m_tokens
            hdr.hidden_dim = out_cols
            hdr.aux_u64 = cur_stage
            if reply_mode == 1:
                return STATUS_ROUTE_FAILED, FLAG_ERR | y_flag, peer_body, float(peer_rsp.compute_ms)
            return STATUS_ROUTE_FAILED, FLAG_ERR | y_flag, y_wire, float(peer_rsp.compute_ms)

        hdr.layer_id = peer_rsp.layer_id
        hdr.m_tokens = peer_rsp.m_tokens
        hdr.hidden_dim = peer_rsp.hidden_dim
        hdr.aux_u64 = peer_rsp.aux_u64
        return STATUS_OK, peer_rsp.flags, peer_body, float(peer_rsp.compute_ms)

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        write_lock: asyncio.Lock,
        hdr: Nxc2Header,
        status: int,
        rsp_flags: int,
        rsp_payload: bytes | memoryview,
        comp_ms: float,
        session_key: bytes | None = None,
        *,
        rsp_parts: Sequence[bytes | memoryview] | None = None,
        mac_scheme: str = "hmac_sha256",
        ctrl_flags: int = 0,
        shm_sealed: bool = False,
        mac_data: bytes | memoryview | None = None,
    ) -> None:
        if status != STATUS_OK:
            rsp_flags |= FLAG_ERR
        use_key = session_key if hdr.op not in (OP_AUTH_HANDSHAKE,) else None
        rsp_nonce = gmac_nonce(1, hdr.req_id) if (use_key is not None and mac_scheme == "aes_gmac") else None
        parts, body_len = make_frame_parts(
            magic=NXC2_MAGIC_RSP,
            op=hdr.op,
            req_id=hdr.req_id,
            payload=rsp_payload,
            payload_parts=rsp_parts,
            flags=rsp_flags,
            layer_id=hdr.layer_id,
            expert_id=hdr.expert_id,
            m_tokens=hdr.m_tokens,
            hidden_dim=hdr.hidden_dim,
            ffn_dim=hdr.ffn_dim,
            n_routes=hdr.n_routes,
            status=status,
            compute_ms=comp_ms,
            aux_u64=hdr.aux_u64,
            ctrl_flags=ctrl_flags,
            shm_sealed=shm_sealed,
            session_key=use_key,
            mac_scheme=mac_scheme,
            nonce=rsp_nonce,
            mac_data=mac_data,
        )
        async with write_lock:
            write_frame_parts(writer, parts, body_len)
            transport = writer.transport
            if transport is None or transport.get_write_buffer_size() > 0:
                await writer.drain()
        self.wire_tx_bytes += 64 + body_len

    async def _dispatch_frame(
        self,
        sess: dict[str, Any],
        conn_id: int,
        hdr: Nxc2Header,
        payload: bytes | memoryview,
        *,
        peer_is_loopback: bool = False,
    ) -> tuple[int, int, bytes | memoryview, Sequence[bytes | memoryview] | None, int, bytes | memoryview | None, bool, dict[str, Any] | None]:
        """Verify, authorize, and execute one NXC2 frame (shared by TCP and SHM doorbell)."""
        status = STATUS_OK
        rsp_flags = 0
        rsp_ctrl = 0
        rsp_shm_sealed = False
        rsp_mac_data: bytes | memoryview | None = None
        rsp_payload: bytes | memoryview = b""
        rsp_parts: Sequence[bytes | memoryview] | None = None
        should_shutdown = False
        new_sess_out: dict[str, Any] | None = None
        resolved_shm: bytes | memoryview | None = None
        rx_slab_info: tuple[Any, int, int, int] | None = None

        def _resolve_req_mac(body_ref: bytes | memoryview) -> bytes | memoryview | None:
            nonlocal resolved_shm, rx_slab_info
            if not hdr.is_shm_ref:
                return None
            if hdr.is_shm_sealed:
                s_name, s_off, s_len, s_gen = unpack_shm_sealed_ref(body_ref)
            else:
                s_name, s_off, s_len = unpack_shm_ref(body_ref)
                s_gen = 0
            slab_r = open_cached_shm(self._shm_rx_cache, s_name, peer_boot_id=sess.get("peer_boot_id"))
            rx_slab_info = (slab_r, s_off, s_len, s_gen)
            resolved_shm = slab_r.read_view(s_off, s_len)
            return resolved_shm

        self.inflight_ops += 1
        try:
            if hdr.op == OP_AUTH_HANDSHAKE:
                status, rsp_payload, new_sess_out = self._handle_auth_handshake(
                    bytes(payload), peer_is_loopback=peer_is_loopback, conn_id=conn_id
                )
            elif self.require_auth:
                if not sess["authenticated"] or sess["session_key"] is None:
                    status = STATUS_AUTH_FAILED
                    rsp_payload = b'{"error":"auth_required"}'
                else:
                    req_sealed_ok = bool(hdr.is_shm_sealed and hdr.is_shm_ref and sess.get("same_host"))
                    unwrapped, ok = verify_frame_payload(
                        payload,
                        signed=hdr.is_signed,
                        session_key=sess["session_key"],
                        peer_public_key=sess["peer_public_key"],
                        aad=header_auth_aad(hdr),
                        require_signed=True,
                        zero_copy=True,
                        mac_data_resolver=_resolve_req_mac if hdr.is_shm_ref else None,
                        sealed_shm_ref=req_sealed_ok,
                    )
                    if not ok:
                        status = STATUS_AUTH_FAILED
                        rsp_payload = b'{"error":"bad_frame_signature"}'
                    else:
                        req_replay: SeqReplayWindow | None = sess.get("req_replay")
                        if req_replay is not None and not req_replay.check_and_record(hdr.req_id):
                            status = STATUS_REPLAY_DETECTED
                            rsp_payload = b'{"error":"req_id_replay"}'
                        else:
                            payload = unwrapped
                            req_scope = _OP_REQUIRED_SCOPE.get(hdr.op, "admin")
                            cap = sess.get("cap_token")
                            cap_expired = bool(cap.is_expired()) if (cap is not None and hasattr(cap, "is_expired")) else False
                            cap_ok = bool(cap.allows(req_scope)) if (cap is not None and hasattr(cap, "allows")) else (cap is not None)
                            if cap is None or cap_expired or not cap_ok:
                                status = STATUS_CAP_DENIED
                                rsp_payload = f'{{"error":"cap_denied","scope":"{req_scope}"}}'.encode("utf-8")

            if status == STATUS_OK and hdr.op != OP_AUTH_HANDSHAKE and hdr.is_shm_ref:
                if not sess.get("same_host"):
                    status = STATUS_AUTH_FAILED
                    rsp_payload = b'{"error":"shm_denied_non_loopback"}'
                else:
                    if resolved_shm is None:
                        if hdr.is_shm_sealed:
                            s_name, s_off, s_len, s_gen = unpack_shm_sealed_ref(payload)
                        else:
                            s_name, s_off, s_len = unpack_shm_ref(payload)
                            s_gen = 0
                        slab_r = open_cached_shm(
                            self._shm_rx_cache, s_name, peer_boot_id=sess.get("peer_boot_id")
                        )
                        rx_slab_info = (slab_r, s_off, s_len, s_gen)
                        resolved_shm = slab_r.read_view(s_off, s_len)
                    # Copy once before cross-thread dispatch; OP_NXAR_PUT runs inline and pins/copies once.
                    payload = resolved_shm if hdr.op == OP_NXAR_PUT else bytes(resolved_shm)

            if status == STATUS_OK and hdr.op != OP_AUTH_HANDSHAKE:
                if hdr.op == OP_CAP_RENEW:
                    status, rsp_payload = self._handle_cap_renew(sess, payload)
                elif hdr.op == OP_PING:
                    rsp_payload = (
                        self._get_ping_compact_bytes()
                        if hdr.is_ping_compact
                        else self._get_ping_bytes()
                    )
                elif hdr.op in (OP_TENSOR_PUT, OP_EXPERT_PUT):
                    status, rsp_payload = await asyncio.to_thread(self._handle_tensor_put, hdr, payload)
                elif hdr.op == OP_DENSE_LINEAR:
                    key_dl = self.id_to_key.get(hdr.aux_u64)
                    meta_dl = self.vault._index.get(key_dl) if key_dl else None
                    inline_ok = False
                    if key_dl and self.vault.is_hot(key_dl):
                        if meta_dl is not None:
                            inline_ok = (hdr.m_tokens * meta_dl.rows * meta_dl.cols) <= 2_000_000
                        else:
                            h_dl = self.vault._hot.get(key_dl)
                            if h_dl is not None:
                                mat_dl = h_dl[0]
                                r_dl = int(getattr(mat_dl, "rows", 0))
                                c_dl = int(getattr(mat_dl, "cols", 0))
                                inline_ok = (hdr.m_tokens * r_dl * c_dl) <= 2_000_000
                    if inline_ok:
                        status, rsp_payload, rsp_flags = self._handle_dense_linear(hdr, payload)
                    else:
                        status, rsp_payload, rsp_flags = await asyncio.to_thread(
                            self._handle_dense_linear, hdr, payload
                        )
                elif hdr.op == OP_MOE_BATCH:
                    status, rsp_payload, rsp_flags = await asyncio.to_thread(
                        self._handle_moe_batch, hdr, payload
                    )
                elif hdr.op == OP_PREFETCH_HINT:
                    pairs = unpack_prefetch_list(payload)
                    keys_to_pf: list[str] = []
                    for li, ei in pairs:
                        trip = self.moe_triplets.get((li, ei))
                        if trip:
                            keys_to_pf.extend(k for k in trip if k)
                    self.vault.prefetch(keys_to_pf)
                elif hdr.op in (OP_SHARD_STATUS, OP_STATUS_BITSET):
                    ev = list(self.evicted_recent)
                    self.evicted_recent.clear()
                    info = {
                        "node_id": self.node_id,
                        "hot_keys": self.vault.hot_keys(),
                        "all_keys": self.vault.all_keys(),
                        "evicted_since_last": ev,
                        "vault": self.vault.telemetry(),
                    }
                    rsp_payload = json.dumps(info, separators=(",", ":")).encode("utf-8")
                elif hdr.op == OP_CRDT_GOSSIP:
                    status, rsp_payload = self._handle_crdt_gossip(payload)
                elif hdr.op == OP_PEER_TELEMETRY:
                    status, rsp_payload = self._handle_peer_telemetry()
                elif hdr.op == OP_NXAR_PUT:
                    key, desc, blob = unpack_nxar_put_payload(payload, copy=False)
                    sealed_pin: tuple[Any, int, int, int] | None = None
                    if (
                        hdr.is_shm_sealed
                        and hdr.is_shm_ref
                        and rx_slab_info is not None
                        and rx_slab_info[3] > 0
                        and isinstance(blob, memoryview)
                    ):
                        slab_r, s_off, _s_len, s_gen = rx_slab_info
                        blob_off = s_off + 8 + len(key.encode("utf-8")) + len(desc)
                        sealed_pin = (slab_r, s_gen, blob_off, len(blob))
                    try:
                        self.vault.put_nxar_blob(key, blob, desc, sealed_pin=sealed_pin)
                    finally:
                        if isinstance(desc, memoryview):
                            desc.release()
                        if isinstance(blob, memoryview):
                            blob.release()
                        desc = b""
                        blob = b""
                    self._register_key(key)
                    rsp_payload = b""
                elif hdr.op == OP_NXAR_GET:
                    key = bytes(payload).decode("utf-8")
                    got = self.vault.get_nxar_blob_if_hot(key)
                    if got is None:
                        got = await asyncio.to_thread(self.vault.get_nxar_blob, key)
                    if got is None:
                        status = STATUS_MISSING_SHARD
                        rsp_payload = b'{"error":"nxar_missing"}'
                    else:
                        desc_g, blob_g = got
                        hdr_g = struct.pack("<II", len(desc_g), len(blob_g))
                        raw_len_g = len(hdr_g) + len(desc_g) + len(blob_g)
                        if sess.get("same_host") and raw_len_g >= SHM_THRESHOLD_BYTES:
                            slab = self._ensure_shm_tx()
                            slot = slab.write_slot(
                                (hdr_g, desc_g, blob_g),
                                reserve=True,
                                reader_releases=True,
                                owner_tag=conn_id,
                            )
                            if slot is not None:
                                off, sz, gen_g = slot
                                rsp_ctrl |= FLAG_SHM_REF
                                if hdr.is_shm_sealed and sess.get("same_host"):
                                    rsp_shm_sealed = True
                                    rsp_payload = pack_shm_sealed_ref(slab.name, off, sz, gen_g)
                                    rsp_mac_data = None
                                else:
                                    rsp_payload = pack_shm_ref(slab.name, off, sz)
                                    rsp_mac_data = slab.read_view(off, sz)
                            else:
                                rsp_parts = (hdr_g, desc_g, blob_g)
                        else:
                            rsp_parts = (hdr_g, desc_g, blob_g)
                elif hdr.op == OP_NEXTER_JOB:
                    status, rsp_payload = await asyncio.to_thread(self._handle_nexter_job, payload)
                elif hdr.op == OP_PIPELINE_FORWARD:
                    status, rsp_flags, rsp_payload, _pipe_ms = await self._handle_pipeline_forward(hdr, payload)
                elif hdr.op == OP_TIER_MIGRATE:
                    req = json.loads(bytes(payload).decode("utf-8"))
                    if req.get("prefix"):
                        res = await asyncio.to_thread(
                            self.vault.migrate_prefix, str(req["prefix"]), str(req["action"])
                        )
                    else:
                        res = await asyncio.to_thread(
                            self.vault.migrate_tier, str(req["key"]), str(req["action"])
                        )
                    rsp_payload = json.dumps(res, separators=(",", ":")).encode("utf-8")
                elif hdr.op == OP_SHUTDOWN:
                    rsp_payload = b'{"status":"shutting_down"}'
                    should_shutdown = True
                else:
                    status = STATUS_BAD_PAYLOAD
        except Exception as exc:
            status = STATUS_INTERNAL_ERR
            rsp_payload = str(exc).encode("utf-8")
        finally:
            self.inflight_ops = max(0, self.inflight_ops - 1)
            if isinstance(payload, memoryview):
                payload.release()
            if isinstance(resolved_shm, memoryview):
                resolved_shm.release()

        return status, rsp_flags, rsp_payload, rsp_parts, rsp_ctrl, rsp_shm_sealed, rsp_mac_data, should_shutdown, new_sess_out

    async def _dispatch_doorbell_frame(
        self,
        sess: dict[str, Any],
        conn_id: int,
        hdr: Nxc2Header,
        payload: bytes,
        reply_cb: Any,
    ) -> None:
        self.wire_rx_bytes += 64 + len(payload)
        t0 = time.perf_counter()
        rsp_mac_data: bytes | memoryview | None = None
        try:
            status, rsp_flags, rsp_payload, rsp_parts, rsp_ctrl, rsp_shm_sealed, rsp_mac_data, should_shutdown, _ = (
                await self._dispatch_frame(sess, conn_id, hdr, payload, peer_is_loopback=True)
            )
            if status != STATUS_OK:
                rsp_flags |= FLAG_ERR
            use_key = sess["session_key"] if self.require_auth else None
            mac_scheme = str(sess.get("mac_scheme", "hmac_sha256"))
            rsp_nonce = gmac_nonce(1, hdr.req_id) if (use_key is not None and mac_scheme == "aes_gmac") else None
            comp_ms = float((time.perf_counter() - t0) * 1000.0)
            parts, body_len = make_frame_parts(
                magic=NXC2_MAGIC_RSP,
                op=hdr.op,
                req_id=hdr.req_id,
                payload=rsp_payload,
                payload_parts=rsp_parts,
                flags=rsp_flags,
                layer_id=hdr.layer_id,
                expert_id=hdr.expert_id,
                m_tokens=hdr.m_tokens,
                hidden_dim=hdr.hidden_dim,
                ffn_dim=hdr.ffn_dim,
                n_routes=hdr.n_routes,
                status=status,
                compute_ms=comp_ms,
                aux_u64=hdr.aux_u64,
                ctrl_flags=rsp_ctrl,
                shm_sealed=rsp_shm_sealed,
                session_key=use_key,
                mac_scheme=mac_scheme,
                nonce=rsp_nonce,
                mac_data=rsp_mac_data,
            )
            rsp_hdr_obj = Nxc2Header.unpack(parts[0])
            rsp_body = parts[1] if (len(parts) == 2 and isinstance(parts[1], bytes)) else b"".join(
                p if isinstance(p, bytes) else bytes(p) for p in parts[1:]
            )
            self.wire_tx_bytes += 64 + body_len
            reply_cb(rsp_hdr_obj, rsp_body)
            if should_shutdown and self._stop_event is not None:
                self._stop_event.set()
        finally:
            if isinstance(rsp_mac_data, memoryview):
                rsp_mac_data.release()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peername = writer.get_extra_info("peername")
        peer_ip = str(peername[0]) if (isinstance(peername, (tuple, list)) and peername) else ""
        peer_is_loopback = is_loopback_ip(peer_ip)
        sock = writer.get_extra_info("socket")
        if sock is not None and not (peer_is_loopback and self.host in LOCAL_HOST_NAMES):
            tune_tcp_socket(sock, is_loopback=peer_is_loopback)
        write_lock = asyncio.Lock()
        conn_id = id(writer)
        self._client_writers.add(writer)
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._client_tasks.add(cur_task)

        sess: dict[str, Any] = {
            "authenticated": not self.require_auth,
            "peer_node_id": "",
            "peer_public_key": None,
            "session_key": None,
            "mac_scheme": "hmac_sha256",
            "same_host": (not self.require_auth and peer_is_loopback),
            "cap_token": None,
            "req_replay": None,
            "doorbell_id": "",
        }

        try:
            while True:
                try:
                    hdr, payload = await read_frame(reader, max_payload_bytes=self.max_payload_bytes)
                except PayloadTooLargeError as exc:
                    err_hdr = Nxc2Header(
                        magic=NXC2_MAGIC_RSP,
                        version=2,
                        op=OP_PING,
                        flags=FLAG_ERR,
                        req_id=0,
                        layer_id=0,
                        expert_id=0,
                        m_tokens=0,
                        hidden_dim=0,
                        ffn_dim=0,
                        n_routes=0,
                        payload_bytes=0,
                        status=STATUS_PAYLOAD_TOO_LARGE,
                        reserved=0,
                        compute_ms=0.0,
                        aux_u64=0,
                        pad_u32=0,
                    )
                    try:
                        await self._send_response(
                            writer,
                            write_lock,
                            err_hdr,
                            STATUS_PAYLOAD_TOO_LARGE,
                            FLAG_ERR,
                            str(exc).encode("utf-8"),
                            0.0,
                            None,
                        )
                    except Exception:
                        pass
                    # Unread oversized payload remains in TCP stream, so close socket immediately.
                    break
                except (asyncio.IncompleteReadError, asyncio.CancelledError, ConnectionError):
                    break

                self.wire_rx_bytes += 64 + len(payload)
                t0 = time.perf_counter()
                rsp_mac_data: bytes | memoryview | None = None
                status, rsp_flags, rsp_payload, rsp_parts, rsp_ctrl, rsp_shm_sealed, rsp_mac_data, should_shutdown, new_sess = (
                    await self._dispatch_frame(
                        sess, conn_id, hdr, payload, peer_is_loopback=peer_is_loopback
                    )
                )
                if new_sess is not None:
                    old_db = str(sess.get("doorbell_id", ""))
                    if old_db:
                        unregister_shm_doorbell(old_db)
                        self._doorbell_ids.discard(old_db)
                    sess = new_sess

                comp_ms = float((time.perf_counter() - t0) * 1000.0)
                try:
                    await self._send_response(
                        writer,
                        write_lock,
                        hdr,
                        status,
                        rsp_flags,
                        rsp_payload,
                        comp_ms,
                        sess["session_key"] if self.require_auth else None,
                        rsp_parts=rsp_parts,
                        mac_scheme=str(sess.get("mac_scheme", "hmac_sha256")),
                        ctrl_flags=rsp_ctrl,
                        shm_sealed=rsp_shm_sealed,
                        mac_data=rsp_mac_data,
                    )
                finally:
                    if isinstance(rsp_mac_data, memoryview):
                        rsp_mac_data.release()
                        rsp_mac_data = None

                if should_shutdown and self._stop_event is not None:
                    self._stop_event.set()
                    break
        except asyncio.CancelledError:
            pass
        finally:
            db_id = str(sess.get("doorbell_id", ""))
            if db_id:
                unregister_shm_doorbell(db_id)
                self._doorbell_ids.discard(db_id)
            if self._shm_tx is not None:
                self._shm_tx.release_owner(conn_id)
            self._client_writers.discard(writer)
            if cur_task is not None:
                self._client_tasks.discard(cur_task)
            try:
                writer.close()
                await writer.wait_closed()
            except (Exception, asyncio.CancelledError):
                pass

    async def start(self, *, eager_disk_threads: bool = False) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        if eager_disk_threads:
            self.vault.warm_write_behind()
        if self.host in LOCAL_HOST_NAMES:
            raw_sock = create_tuned_loopback_socket(self.host, self.bound_port, is_server=True)
            self._server = await asyncio.start_server(
                self._handle_client, sock=raw_sock, limit=64 * 1024 * 1024
            )
        else:
            self._server = await asyncio.start_server(
                self._handle_client, self.host, self.bound_port, limit=64 * 1024 * 1024
            )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def serve_forever(self) -> None:
        if self._server is None:
            raise RuntimeError("Worker server not started")
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        """Stop listener and immediately sever all active client sockets/tasks for deterministic EOF."""
        for db_id in list(self._doorbell_ids):
            unregister_shm_doorbell(db_id)
        self._doorbell_ids.clear()
        if self._stop_event is not None:
            self._stop_event.set()
        server = self._server
        self._server = None
        if server is not None:
            server.close()

        writers = list(self._client_writers)
        self._client_writers.clear()
        for writer in writers:
            try:
                transport = writer.transport
                if transport is not None:
                    transport.abort()
                writer.close()
            except Exception:
                pass

        cur = asyncio.current_task()
        tasks = [t for t in list(self._client_tasks) if t is not cur]
        self._client_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if server is not None:
            try:
                await server.wait_closed()
            except Exception:
                pass

        for ent in list(self._fwd_peers.values()):
            w = ent.get("writer")
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
        self._fwd_peers.clear()
        if self._shm_tx is not None:
            self._shm_tx.close()
            self._shm_tx = None
        close_shm_cache(self._shm_rx_cache)
        self.vault.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=f"NEXUS v{__version__} NXC2 Worker Node")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--node-id", default="worker-0")
    ap.add_argument("--ram-mb", type=float, default=512.0)
    ap.add_argument("--vault-dir", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--require-auth", action="store_true")
    ap.add_argument("--cluster-secret", default=os.environ.get("NEXUS_CLUSTER_SECRET"))
    args = ap.parse_args(argv)

    srv = NexusWorkerServer(
        host=args.host,
        port=args.port,
        node_id=args.node_id,
        ram_budget_mb=args.ram_mb,
        vault_dir=args.vault_dir or None,
        threads=args.threads,
        require_auth=bool(args.require_auth),
        cluster_secret=args.cluster_secret,
    )

    async def _run() -> None:
        await srv.start()
        print(
            f"[nexus-worker] {srv.node_id} NXC2 listening on {srv.host}:{srv.port} "
            f"(vault={srv.vault_dir}, ram={srv.vault.ram_budget_bytes // (1024 * 1024)}MB, auth={srv.require_auth})",
            flush=True,
        )
        try:
            await srv.serve_forever()
        except asyncio.CancelledError:
            pass
        finally:
            await srv.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
