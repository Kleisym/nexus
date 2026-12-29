"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Security & Authentication.

Hardens control-plane frames, capability delegation, and session transport:
  - ``NodeIdentity``: Ed25519 (lazy ``cryptography``) with HMAC-SHA256 fallback;
    NO unpinned TOFU and NO ``assert`` guards (always raises ``ClusterAuthError``).
  - ``CapabilityToken``: canonical-JSON signed least-privilege bearer token.
  - ``SessionKeyDeriver``: stdlib RFC 5869 HKDF-SHA256 per-session MAC key KDF.
  - ``ReplayGuard``: TTL eviction FIRST before enforcing ``max_entries`` cap
    (immune to nonce-flooding eviction of live entries).
  - ``SignedEnvelope``: binary header + JSON meta + body authenticated end-to-end.
"""

from __future__ import annotations

import base64
import hashlib
import heapq
import hmac
import json
import math
import secrets
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    _HAS_ED25519 = True
except ImportError:  # pragma: no cover
    _HAS_ED25519 = False
    InvalidSignature = Exception  # type: ignore[misc,assignment]
    Ed25519PrivateKey = None  # type: ignore[misc,assignment]
    Ed25519PublicKey = None  # type: ignore[misc,assignment]
    Encoding = None  # type: ignore[misc,assignment]
    PublicFormat = None  # type: ignore[misc,assignment]

_ENVELOPE_MAGIC = b"NXSE"
_ENVELOPE_VER = 1
_ENVELOPE_HDR = struct.Struct(">4sBBHI")  # magic, ver, scheme, sig_len, meta_len (12 bytes)
_SCHEME_ED25519 = 1
_SCHEME_HMAC_SESSION = 2
_SCHEME_HMAC_CLUSTER = 3
_SCHEME_BLAKE2B128_SESSION = 4
_SCHEME_BLAKE2B128_CLUSTER = 5
_SCHEME_SIG_LENS: dict[int, int] = {
    _SCHEME_ED25519: 64,
    _SCHEME_HMAC_SESSION: 32,
    _SCHEME_HMAC_CLUSTER: 32,
    _SCHEME_BLAKE2B128_SESSION: 16,
    _SCHEME_BLAKE2B128_CLUSTER: 16,
}

SCOPE_READ = "read"
SCOPE_WRITE = "write"
SCOPE_COMPUTE = "compute"
SCOPE_MESH = "mesh"
SCOPE_ADMIN = "admin"
SCOPE_PREFIX_SLOT = "prefix_slot"
SCOPE_MOE_EXPERT = "moe_expert"
SCOPE_GPU_PLUGIN = "gpu_plugin"
SCOPE_KV_STREAM = "kv_stream"
V42_CAPABILITY_SCOPES: frozenset[str] = frozenset(
    {
        SCOPE_PREFIX_SLOT,
        SCOPE_MOE_EXPERT,
        SCOPE_GPU_PLUGIN,
        SCOPE_KV_STREAM,
    }
)
KNOWN_CAPABILITY_SCOPES: frozenset[str] = frozenset(
    {
        SCOPE_READ,
        SCOPE_WRITE,
        SCOPE_COMPUTE,
        SCOPE_MESH,
        SCOPE_ADMIN,
        *V42_CAPABILITY_SCOPES,
    }
)


class ClusterAuthError(PermissionError):
    """Raised on any signature, capability, pinning, envelope, or replay failure."""


def backend_name() -> str:
    return "ed25519" if _HAS_ED25519 else "hmac-sha256"


def generate_cluster_secret() -> bytes:
    """Generate a 32-byte cryptographically random shared secret."""
    return secrets.token_bytes(32)


def hmac_sign(secret: bytes, message: bytes) -> bytes:
    if not secret:
        raise ClusterAuthError("HMAC secret must be non-empty")
    return hmac.new(secret, message, hashlib.sha256).digest()


def hmac_verify(secret: bytes, message: bytes, signature: bytes) -> bool:
    if not secret or not signature:
        return False
    expected = hmac_sign(secret, message)
    return hmac.compare_digest(expected, signature)


def blake2b128_mac(secret: bytes, message: bytes) -> bytes:
    """Compute a 16-byte RFC 7693 keyed BLAKE2b-128 MAC (folding secrets > 64B)."""
    if not secret:
        raise ClusterAuthError("BLAKE2b-128 MAC secret must be non-empty")
    raw_secret = bytes(secret)
    key = (
        hashlib.blake2b(raw_secret, digest_size=64).digest()
        if len(raw_secret) > 64
        else raw_secret
    )
    return hashlib.blake2b(bytes(message), digest_size=16, key=key).digest()


def blake2b128_verify(secret: bytes, message: bytes, signature: bytes) -> bool:
    """Constant-time verification of a 16-byte RFC 7693 keyed BLAKE2b-128 MAC."""
    if not secret or not signature or len(signature) != 16:
        return False
    expected = blake2b128_mac(secret, message)
    return hmac.compare_digest(expected, bytes(signature))


def blake2b128_prefix_chain(
    root_hash: bytes,
    token_ids: Sequence[int] | Any,
    page_size: int,
) -> Any:
    """Compute chained 16-byte BLAKE2b-128 block hashes matching native ABI.

    Uses ``nexus.native_ffi.prefix_chain_blake2b128`` when available and valid,
    falling back to an exact byte-identical ``hashlib.blake2b`` implementation.
    """
    import numpy as np

    rh = bytes(root_hash)
    if len(rh) != 16:
        raise ValueError(f"root_hash must be 16 bytes, got {len(rh)}")
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")
    toks = np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
    n_tok = int(toks.size)
    if n_tok == 0:
        return np.empty((0, 16), dtype=np.uint8)
    n_blk = (n_tok + ps - 1) // ps

    try:
        from nexus import native_ffi as ffi

        fn = getattr(ffi, "prefix_chain_blake2b128", None)
        if callable(fn):
            cand = fn(rh, toks, ps)
            if (
                cand is not None
                and isinstance(cand, np.ndarray)
                and cand.dtype == np.uint8
                and cand.shape == (n_blk, 16)
            ):
                return cand
    except Exception:
        pass

    out = np.empty((n_blk, 16), dtype=np.uint8)
    prev = rh
    tok_u64_le = toks.astype("<u8", copy=False)
    for bi in range(n_blk):
        off = bi * ps
        chunk = tok_u64_le[off : off + ps]
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(prev)
        hasher.update(struct.pack("<I", int(chunk.size)))
        hasher.update(chunk.tobytes())
        prev = hasher.digest()
        out[bi] = np.frombuffer(prev, dtype=np.uint8)
    return out


# ---------------------------------------------------------------------------
# HKDF-SHA256 (RFC 5869, stdlib only)
# ---------------------------------------------------------------------------
class SessionKeyDeriver:
    """RFC 5869 HKDF-SHA256 per-session MAC key deriver."""

    @staticmethod
    def _extract(salt: bytes, ikm: bytes) -> bytes:
        key = salt if salt else b"\x00" * 32
        return hmac.new(key, ikm, hashlib.sha256).digest()

    @staticmethod
    def _expand(prk: bytes, info: bytes, length: int) -> bytes:
        if length < 1 or length > 255 * 32:
            raise ValueError(f"HKDF output length out of range: {length}")
        blocks: list[bytes] = []
        prev = b""
        counter = 1
        while sum(len(b) for b in blocks) < length:
            prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
            blocks.append(prev)
            counter += 1
        return b"".join(blocks)[:length]

    @classmethod
    def derive(
        cls,
        shared_or_secret: bytes,
        client_nonce: bytes,
        server_nonce: bytes,
        context: bytes = b"nxc2-session",
        *,
        length: int = 32,
    ) -> bytes:
        if not shared_or_secret:
            raise ClusterAuthError("shared_or_secret must be non-empty")
        if not client_nonce or not server_nonce:
            raise ClusterAuthError("client_nonce and server_nonce must be non-empty")
        salt = hashlib.sha256(bytes(client_nonce) + b"|" + bytes(server_nonce)).digest()
        prk = cls._extract(salt, bytes(shared_or_secret))
        info = bytes(context) + b"|c=" + bytes(client_nonce) + b"|s=" + bytes(server_nonce)
        return cls._expand(prk, info, int(length))

    @classmethod
    def derive_with_epoch(
        cls,
        shared_or_secret: bytes,
        client_nonce: bytes,
        server_nonce: bytes,
        key_epoch: int = 0,
        context: bytes = b"nxc2-session",
        *,
        length: int = 32,
    ) -> bytes:
        """Derive a session key domain-separated by ``key_epoch``."""
        ep = int(key_epoch)
        if ep < 0:
            raise ClusterAuthError("key_epoch must be >= 0")
        ep_ctx = bytes(context) + f"|e={ep}".encode("ascii")
        return cls.derive(
            shared_or_secret,
            client_nonce,
            server_nonce,
            context=ep_ctx,
            length=length,
        )


# ---------------------------------------------------------------------------
# Capability Token
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CapabilityToken:
    """Signed least-privilege bearer capability for cluster operations."""

    token_id: str
    subject_node_id: str
    issuer_node_id: str
    scopes: tuple[str, ...]
    max_payload_bytes: int
    issued_at: float
    expires_at: float
    signature_hex: str = ""
    key_epoch: int = 0

    def canonical_payload(self) -> bytes:
        obj: dict[str, Any] = {
            "token_id": self.token_id,
            "subject_node_id": self.subject_node_id,
            "issuer_node_id": self.issuer_node_id,
            "scopes": list(sorted(self.scopes)),
            "max_payload_bytes": int(self.max_payload_bytes),
            "issued_at": round(float(self.issued_at), 6),
            "expires_at": round(float(self.expires_at), 6),
        }
        if int(self.key_epoch) != 0:
            obj["key_epoch"] = int(self.key_epoch)
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def is_expired(self, now_s: float | None = None) -> bool:
        now = time.time() if now_s is None else float(now_s)
        return now >= float(self.expires_at)

    def allows(self, scope: str, payload_bytes: int = 0) -> bool:
        if payload_bytes < 0:
            return False
        if "*" not in self.scopes and scope not in self.scopes:
            return False
        if payload_bytes > self.max_payload_bytes:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "token_id": self.token_id,
            "subject_node_id": self.subject_node_id,
            "issuer_node_id": self.issuer_node_id,
            "scopes": list(self.scopes),
            "max_payload_bytes": int(self.max_payload_bytes),
            "issued_at": float(self.issued_at),
            "expires_at": float(self.expires_at),
            "signature_hex": self.signature_hex,
        }
        if int(self.key_epoch) != 0:
            out["key_epoch"] = int(self.key_epoch)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityToken:
        raw_epoch = data.get("key_epoch", 0)
        if isinstance(raw_epoch, bool):
            raise ClusterAuthError("CapabilityToken key_epoch must be an integer")
        try:
            key_epoch = int(raw_epoch or 0)
        except (TypeError, ValueError) as exc:
            raise ClusterAuthError(f"CapabilityToken invalid key_epoch: {exc}") from exc
        if key_epoch < 0:
            raise ClusterAuthError("CapabilityToken key_epoch must be >= 0")
        return cls(
            token_id=str(data["token_id"]),
            subject_node_id=str(data["subject_node_id"]),
            issuer_node_id=str(data["issuer_node_id"]),
            scopes=tuple(str(s) for s in data.get("scopes", ())),
            max_payload_bytes=int(data.get("max_payload_bytes", 0)),
            issued_at=float(data["issued_at"]),
            expires_at=float(data["expires_at"]),
            signature_hex=str(data.get("signature_hex", "")),
            key_epoch=key_epoch,
        )


# ---------------------------------------------------------------------------
# Node Identity (NO unpinned TOFU, NO assert statements)
# ---------------------------------------------------------------------------
class NodeIdentity:
    """Ed25519 signing identity (with HMAC-SHA256 fallback when configured)."""

    def __init__(
        self,
        node_id: str,
        cluster_secret: bytes | None = None,
        pinned_peers: Mapping[str, str] | None = None,
        private_key_bytes: bytes | None = None,
    ) -> None:
        if not node_id:
            raise ClusterAuthError("node_id must be non-empty")
        self.node_id = str(node_id)
        self._lock = threading.RLock()
        self._key_epoch: int = 0
        self._cluster_secret: bytes | None = bytes(cluster_secret) if cluster_secret is not None else None
        self._prev_cluster_secret: bytes | None = None
        self._prev_secret_expires_at: float = 0.0
        self.pinned_peers: dict[str, str] = {str(k): str(v) for k, v in (pinned_peers or {}).items()}
        self._ed_priv: Any = None
        self._ed_pub_raw: bytes = b""

        if self._cluster_secret is None and _HAS_ED25519:
            if private_key_bytes is not None:
                if len(private_key_bytes) != 32:
                    raise ClusterAuthError("Ed25519 private_key_bytes must be 32 bytes")
                self._ed_priv = Ed25519PrivateKey.from_private_bytes(bytes(private_key_bytes))
            else:
                self._ed_priv = Ed25519PrivateKey.generate()
            self._ed_pub_raw = self._ed_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        elif self._cluster_secret is None:
            if private_key_bytes is not None:
                self._cluster_secret = hashlib.sha256(bytes(private_key_bytes)).digest()
            else:
                self._cluster_secret = generate_cluster_secret()

    @property
    def scheme(self) -> str:
        return "ed25519" if self._ed_priv is not None else "hmac-sha256"

    @property
    def key_epoch(self) -> int:
        with self._lock:
            return self._key_epoch

    def _active_cluster_secrets(self, *, now_s: float | None = None) -> tuple[bytes, bytes | None]:
        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            if self._prev_cluster_secret is not None and now >= self._prev_secret_expires_at:
                self._prev_cluster_secret = None
                self._prev_secret_expires_at = 0.0
            if self._cluster_secret is None:
                raise ClusterAuthError("Identity has no cluster secret configured")
            return self._cluster_secret, self._prev_cluster_secret

    def rotate_cluster_secret(
        self,
        new_secret: bytes | None = None,
        *,
        grace_s: float = 300.0,
        now_s: float | None = None,
    ) -> int:
        """Rotate the shared cluster secret with an optional verification grace window."""
        if grace_s < 0.0:
            raise ClusterAuthError("grace_s must be >= 0")
        now = time.time() if now_s is None else float(now_s)
        nxt = generate_cluster_secret() if new_secret is None else bytes(new_secret)
        if not nxt:
            raise ClusterAuthError("New cluster secret must be non-empty")
        with self._lock:
            if self._ed_priv is not None and self._cluster_secret is None:
                raise ClusterAuthError(
                    "Cannot rotate cluster secret on an Ed25519 identity without a cluster secret"
                )
            old = self._cluster_secret
            if grace_s > 0.0 and old is not None:
                self._prev_cluster_secret = old
                self._prev_secret_expires_at = now + float(grace_s)
            else:
                self._prev_cluster_secret = None
                self._prev_secret_expires_at = 0.0
            self._cluster_secret = nxt
            self._key_epoch += 1
            return self._key_epoch

    def retire_previous_secret(self) -> None:
        """Immediately clear any previous secret held during a rotation grace window."""
        with self._lock:
            self._prev_cluster_secret = None
            self._prev_secret_expires_at = 0.0

    def in_rotation_grace(self, *, now_s: float | None = None) -> bool:
        """Return ``True`` while a previous cluster secret remains within its grace window."""
        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            if self._prev_cluster_secret is not None and now >= self._prev_secret_expires_at:
                self._prev_cluster_secret = None
                self._prev_secret_expires_at = 0.0
            return self._prev_cluster_secret is not None

    def pin_peer(self, peer_node_id: str, pubkey_b64: str) -> None:
        """Explicitly pin a trusted peer's Ed25519 public key (base64)."""
        if not peer_node_id or not pubkey_b64:
            raise ClusterAuthError("peer_node_id and pubkey_b64 must be non-empty")
        if pubkey_b64.startswith("hmac:"):
            raise ClusterAuthError("Cannot pin an HMAC fingerprint as an Ed25519 public key")
        with self._lock:
            self.pinned_peers[str(peer_node_id)] = str(pubkey_b64)

    def unpin_peer(self, peer_node_id: str) -> None:
        with self._lock:
            self.pinned_peers.pop(str(peer_node_id), None)

    def public_key_b64(self) -> str:
        with self._lock:
            if self._ed_priv is not None:
                return base64.b64encode(self._ed_pub_raw).decode("ascii")
            if self._cluster_secret is None:
                raise ClusterAuthError("Identity has neither Ed25519 key nor cluster secret")
            fp = hashlib.sha256(self._cluster_secret).digest()[:16]
            return "hmac:" + base64.b64encode(fp).decode("ascii")

    def sign(self, message: bytes) -> bytes:
        with self._lock:
            if self._ed_priv is not None:
                return bytes(self._ed_priv.sign(bytes(message)))
            if self._cluster_secret is None:
                raise ClusterAuthError("Identity cannot sign: missing HMAC cluster secret")
            return hmac_sign(self._cluster_secret, bytes(message))

    def sign_blake2b128(self, message: bytes) -> bytes:
        """Compute a 16-byte keyed BLAKE2b-128 MAC using the current cluster secret."""
        with self._lock:
            if self._cluster_secret is None:
                raise ClusterAuthError(
                    "Identity cannot sign BLAKE2b-128: missing cluster secret"
                )
            return blake2b128_mac(self._cluster_secret, bytes(message))

    def verify_blake2b128(
        self,
        message: bytes,
        signature: bytes,
        *,
        now_s: float | None = None,
    ) -> bool:
        """Verify a 16-byte BLAKE2b-128 MAC against current (or grace) cluster secret."""
        cur, prev = self._active_cluster_secrets(now_s=now_s)
        msg = bytes(message)
        sig = bytes(signature)
        if blake2b128_verify(cur, msg, sig):
            return True
        if prev is not None and blake2b128_verify(prev, msg, sig):
            return True
        return False

    @staticmethod
    def verify_with_pubkey(pubkey_b64: str, message: bytes, signature: bytes) -> bool:
        if not _HAS_ED25519 or not pubkey_b64 or pubkey_b64.startswith("hmac:"):
            return False
        try:
            raw = base64.b64decode(pubkey_b64.encode("ascii"), validate=True)
            if len(raw) != 32:
                return False
            pub = Ed25519PublicKey.from_public_bytes(raw)
            pub.verify(bytes(signature), bytes(message))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False

    def _resolve_pinned_pubkey(
        self,
        peer_node_id: str | None,
        peer_pubkey_b64: str | None,
    ) -> str:
        if peer_node_id is None or peer_node_id == self.node_id:
            if peer_pubkey_b64 is not None and not hmac.compare_digest(peer_pubkey_b64, self.public_key_b64()):
                raise ClusterAuthError(f"Self pubkey mismatch for node {self.node_id!r}")
            return self.public_key_b64()

        with self._lock:
            pinned = self.pinned_peers.get(str(peer_node_id))
        if pinned is None:
            raise ClusterAuthError(
                f"Unpinned peer {peer_node_id!r} rejected (no TOFU allowed; call pin_peer first)"
            )
        if peer_pubkey_b64 is not None and not hmac.compare_digest(peer_pubkey_b64, pinned):
            raise ClusterAuthError(f"Pinned pubkey mismatch for peer {peer_node_id!r}")
        return pinned

    def verify(
        self,
        message: bytes,
        signature: bytes,
        *,
        peer_node_id: str | None = None,
        peer_pubkey_b64: str | None = None,
        now_s: float | None = None,
    ) -> bool:
        """Verify ``signature`` over ``message`` strictly against pinned keys or shared secret."""
        if self._ed_priv is not None:
            pk = self._resolve_pinned_pubkey(peer_node_id, peer_pubkey_b64)
            return self.verify_with_pubkey(pk, bytes(message), bytes(signature))
        cur, prev = self._active_cluster_secrets(now_s=now_s)
        msg = bytes(message)
        sig = bytes(signature)
        if hmac_verify(cur, msg, sig):
            return True
        if prev is not None and hmac_verify(prev, msg, sig):
            return True
        return False

    def issue_token(
        self,
        subject_node_id: str,
        scopes: tuple[str, ...] | list[str],
        *,
        ttl_s: float = 3600.0,
        max_payload_bytes: int = 64 << 20,
        token_id: str | None = None,
        now_s: float | None = None,
    ) -> CapabilityToken:
        now = time.time() if now_s is None else float(now_s)
        if ttl_s <= 0.0:
            raise ClusterAuthError("CapabilityToken ttl_s must be positive")
        with self._lock:
            epoch = self._key_epoch
            unsigned = CapabilityToken(
                token_id=token_id or uuid.uuid4().hex,
                subject_node_id=str(subject_node_id),
                issuer_node_id=self.node_id,
                scopes=tuple(sorted(set(str(s) for s in scopes))),
                max_payload_bytes=max(0, int(max_payload_bytes)),
                issued_at=now,
                expires_at=now + float(ttl_s),
                signature_hex="",
                key_epoch=epoch,
            )
            sig = self.sign(unsigned.canonical_payload())
        return CapabilityToken(
            token_id=unsigned.token_id,
            subject_node_id=unsigned.subject_node_id,
            issuer_node_id=unsigned.issuer_node_id,
            scopes=unsigned.scopes,
            max_payload_bytes=unsigned.max_payload_bytes,
            issued_at=unsigned.issued_at,
            expires_at=unsigned.expires_at,
            signature_hex=sig.hex(),
            key_epoch=unsigned.key_epoch,
        )

    def verify_token(
        self,
        token: CapabilityToken,
        *,
        required_scope: str | None = None,
        payload_bytes: int = 0,
        expected_subject: str | None = None,
        now_s: float | None = None,
    ) -> bool:
        if token.is_expired(now_s=now_s):
            return False
        if expected_subject is not None and not hmac.compare_digest(
            token.subject_node_id, str(expected_subject)
        ):
            return False
        if not token.signature_hex:
            return False
        try:
            sig = bytes.fromhex(token.signature_hex)
        except ValueError:
            return False
        try:
            ok = self.verify(
                token.canonical_payload(),
                sig,
                peer_node_id=token.issuer_node_id,
                now_s=now_s,
            )
        except ClusterAuthError:
            return False
        if not ok:
            return False
        if required_scope is not None and not token.allows(required_scope, payload_bytes=payload_bytes):
            return False
        return True


# ---------------------------------------------------------------------------
# Replay Guard (expires_at = ts + max_skew_s, bounded min-heap eviction)
# ---------------------------------------------------------------------------
class ReplayGuard:
    """Thread-safe anti-replay guard immune to future-timestamp replay and flood eviction."""

    def __init__(
        self,
        *,
        max_skew_s: float = 120.0,
        max_entries: int = 8192,
        evict_lru_on_full: bool = False,
    ) -> None:
        self.max_skew_s = max(1.0, float(max_skew_s))
        self.max_entries = max(16, int(max_entries))
        self.evict_lru_on_full = bool(evict_lru_on_full)
        self._lock = threading.Lock()
        self._seen: dict[str, float] = {}
        self._exp_heap: list[tuple[float, str]] = []
        self._accepted = 0
        self._replayed = 0
        self._expired_rejected = 0
        self._overflow_rejected = 0
        self._evicted = 0

    def _compact_heap_locked(self) -> None:
        self._exp_heap = [(exp, nonce) for nonce, exp in self._seen.items()]
        heapq.heapify(self._exp_heap)

    def _evict_expired_locked(self, now: float) -> int:
        evicted = 0
        # Keep entries valid at exact boundary ``now == ts + max_skew_s`` (evict strictly < now).
        while self._exp_heap and self._exp_heap[0][0] < now:
            exp, nonce = heapq.heappop(self._exp_heap)
            cur_exp = self._seen.get(nonce)
            if cur_exp is not None and cur_exp == exp and cur_exp < now:
                del self._seen[nonce]
                evicted += 1
        if len(self._exp_heap) > max(2 * self.max_entries, 256):
            self._compact_heap_locked()
        self._evicted += evicted
        return evicted

    def _evict_oldest_live_locked(self) -> bool:
        while self._exp_heap:
            exp, nonce = heapq.heappop(self._exp_heap)
            cur_exp = self._seen.get(nonce)
            if cur_exp is not None and cur_exp == exp:
                del self._seen[nonce]
                self._evicted += 1
                return True
        return False

    def purge_expired(self, *, now_s: float | None = None) -> int:
        """Explicitly purge all entries whose skew window has expired."""
        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            return self._evict_expired_locked(now)

    def stats(self) -> dict[str, int]:
        """Return a snapshot of ReplayGuard counters."""
        with self._lock:
            return {
                "active": len(self._seen),
                "heap_size": len(self._exp_heap),
                "accepted": self._accepted,
                "replayed": self._replayed,
                "expired_rejected": self._expired_rejected,
                "overflow_rejected": self._overflow_rejected,
                "evicted": self._evicted,
            }

    def check_and_record(self, nonce: str, ts_s: float, *, now_s: float | None = None) -> bool:
        """Return ``True`` iff fresh and recorded; ``False`` if replay/expired/saturated."""
        if not nonce or isinstance(ts_s, bool):
            return False
        now = time.time() if now_s is None else float(now_s)
        try:
            ts = float(ts_s)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(now) and math.isfinite(ts)):
            return False
        if abs(now - ts) > self.max_skew_s:
            with self._lock:
                self._expired_rejected += 1
            return False
        expires_at = ts + self.max_skew_s
        with self._lock:
            # Step 1: TTL eviction FIRST using true expiration ``ts + max_skew_s``.
            self._evict_expired_locked(now)
            # Step 2: Reject duplicate nonce.
            if nonce in self._seen:
                self._replayed += 1
                return False
            # Step 3: Fail-closed by default when full of active unexpired nonces.
            if len(self._seen) >= self.max_entries:
                if not self.evict_lru_on_full:
                    self._overflow_rejected += 1
                    return False
                if not self._evict_oldest_live_locked():
                    self._overflow_rejected += 1
                    return False
            self._seen[nonce] = expires_at
            heapq.heappush(self._exp_heap, (expires_at, nonce))
            if len(self._exp_heap) > max(2 * self.max_entries, 256):
                self._compact_heap_locked()
            self._accepted += 1
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._seen)


# ---------------------------------------------------------------------------
# Authenticated Binary Envelope
# ---------------------------------------------------------------------------
class SignedEnvelope:
    """Binary envelope signing ``header + canonical_meta_json + body``."""

    @staticmethod
    def pack_signed(
        identity: NodeIdentity,
        meta: Mapping[str, Any],
        body: bytes = b"",
        session_key: bytes | None = None,
        mac_scheme: str = "hmac-sha256",
    ) -> bytes:
        meta_obj = dict(meta)
        meta_obj.setdefault("sender_id", identity.node_id)
        meta_obj.setdefault("ts", time.time())
        meta_obj.setdefault("nonce", uuid.uuid4().hex)
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        body_bytes = bytes(body)
        scheme_name = str(mac_scheme).lower()
        if scheme_name == "hmac-sha256":
            use_b2b = False
        elif scheme_name in ("blake2b-128", "blake2b128"):
            use_b2b = True
        else:
            raise ClusterAuthError(f"Unsupported SignedEnvelope mac_scheme: {mac_scheme!r}")

        if session_key is not None:
            if use_b2b:
                scheme = _SCHEME_BLAKE2B128_SESSION
                sig_len = 16
                hdr = _ENVELOPE_HDR.pack(_ENVELOPE_MAGIC, _ENVELOPE_VER, scheme, sig_len, len(meta_bytes))
                sig = blake2b128_mac(session_key, hdr + meta_bytes + body_bytes)
            else:
                scheme = _SCHEME_HMAC_SESSION
                sig_len = 32
                hdr = _ENVELOPE_HDR.pack(_ENVELOPE_MAGIC, _ENVELOPE_VER, scheme, sig_len, len(meta_bytes))
                sig = hmac_sign(session_key, hdr + meta_bytes + body_bytes)
        elif use_b2b:
            scheme = _SCHEME_BLAKE2B128_CLUSTER
            sig_len = 16
            hdr = _ENVELOPE_HDR.pack(_ENVELOPE_MAGIC, _ENVELOPE_VER, scheme, sig_len, len(meta_bytes))
            sig = identity.sign_blake2b128(hdr + meta_bytes + body_bytes)
        else:
            scheme = _SCHEME_ED25519 if identity.scheme == "ed25519" else _SCHEME_HMAC_CLUSTER
            sig_len = 64 if scheme == _SCHEME_ED25519 else 32
            hdr = _ENVELOPE_HDR.pack(_ENVELOPE_MAGIC, _ENVELOPE_VER, scheme, sig_len, len(meta_bytes))
            sig = identity.sign(hdr + meta_bytes + body_bytes)

        if len(sig) != sig_len:
            raise ClusterAuthError(f"Unexpected signature length {len(sig)} != {sig_len}")
        return hdr + meta_bytes + body_bytes + sig

    @staticmethod
    def unpack_and_verify(
        blob: bytes | memoryview,
        *,
        verify_fn: Callable[[dict[str, Any], bytes, bytes], bool] | None = None,
        session_key: bytes | None = None,
        replay_guard: ReplayGuard | None = None,
        now_s: float | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        raw = bytes(blob)
        if len(raw) < _ENVELOPE_HDR.size:
            raise ClusterAuthError("SignedEnvelope truncated header")
        magic, ver, scheme, sig_len, meta_len = _ENVELOPE_HDR.unpack_from(raw, 0)
        if magic != _ENVELOPE_MAGIC or ver != _ENVELOPE_VER:
            raise ClusterAuthError("SignedEnvelope invalid magic or version")
        expected_sig_len = _SCHEME_SIG_LENS.get(scheme)
        if expected_sig_len is None:
            raise ClusterAuthError(f"SignedEnvelope unknown scheme={scheme}")
        if sig_len != expected_sig_len:
            raise ClusterAuthError(
                f"SignedEnvelope invalid signature length {sig_len} for scheme={scheme}"
            )
        body_end = len(raw) - sig_len
        meta_start = _ENVELOPE_HDR.size
        meta_end = meta_start + meta_len
        if meta_end > body_end:
            raise ClusterAuthError("SignedEnvelope invalid field lengths")

        signed_portion = raw[:body_end]
        meta_bytes = raw[meta_start:meta_end]
        body_bytes = raw[meta_end:body_end]
        sig = raw[body_end:]

        try:
            meta = json.loads(meta_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ClusterAuthError(f"SignedEnvelope corrupt metadata JSON: {exc}") from exc
        if not isinstance(meta, dict):
            raise ClusterAuthError("SignedEnvelope metadata must be a JSON object")

        if scheme == _SCHEME_HMAC_SESSION:
            if session_key is None:
                raise ClusterAuthError("SignedEnvelope requires session_key for verification")
            if not hmac_verify(session_key, signed_portion, sig):
                raise ClusterAuthError("SignedEnvelope HMAC session signature invalid")
        elif scheme == _SCHEME_BLAKE2B128_SESSION:
            if session_key is None:
                raise ClusterAuthError("SignedEnvelope requires session_key for verification")
            if not blake2b128_verify(session_key, signed_portion, sig):
                raise ClusterAuthError("SignedEnvelope BLAKE2b-128 session signature invalid")
        else:
            if verify_fn is None:
                raise ClusterAuthError("SignedEnvelope requires verify_fn for signature verification")
            if not bool(verify_fn(meta, signed_portion, sig)):
                raise ClusterAuthError("SignedEnvelope signature verification failed")

        if replay_guard is not None:
            nonce = str(meta.get("nonce", ""))
            raw_ts = meta.get("ts")
            if raw_ts is None or isinstance(raw_ts, bool):
                raise ClusterAuthError("SignedEnvelope missing or malformed timestamp")
            try:
                ts_val = float(raw_ts)
            except (TypeError, ValueError) as exc:
                raise ClusterAuthError(f"SignedEnvelope malformed timestamp: {exc}") from exc
            if not math.isfinite(ts_val):
                raise ClusterAuthError("SignedEnvelope non-finite timestamp rejected")
            if not replay_guard.check_and_record(nonce, ts_val, now_s=now_s):
                raise ClusterAuthError("SignedEnvelope replay or timestamp skew rejected")

        return meta, body_bytes


__all__ = [
    "CapabilityToken",
    "ClusterAuthError",
    "KNOWN_CAPABILITY_SCOPES",
    "NodeIdentity",
    "ReplayGuard",
    "SCOPE_ADMIN",
    "SCOPE_COMPUTE",
    "SCOPE_GPU_PLUGIN",
    "SCOPE_KV_STREAM",
    "SCOPE_MESH",
    "SCOPE_MOE_EXPERT",
    "SCOPE_PREFIX_SLOT",
    "SCOPE_READ",
    "SCOPE_WRITE",
    "SessionKeyDeriver",
    "SignedEnvelope",
    "V42_CAPABILITY_SCOPES",
    "backend_name",
    "blake2b128_mac",
    "blake2b128_prefix_chain",
    "blake2b128_verify",
    "generate_cluster_secret",
    "hmac_sign",
    "hmac_verify",
]
