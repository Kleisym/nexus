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
import hmac
import json
import secrets
import struct
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping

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

    def canonical_payload(self) -> bytes:
        obj = {
            "token_id": self.token_id,
            "subject_node_id": self.subject_node_id,
            "issuer_node_id": self.issuer_node_id,
            "scopes": list(sorted(self.scopes)),
            "max_payload_bytes": int(self.max_payload_bytes),
            "issued_at": round(float(self.issued_at), 6),
            "expires_at": round(float(self.expires_at), 6),
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def is_expired(self, now_s: float | None = None) -> bool:
        now = time.time() if now_s is None else float(now_s)
        return now >= float(self.expires_at)

    def allows(self, scope: str, payload_bytes: int = 0) -> bool:
        if "*" not in self.scopes and scope not in self.scopes:
            return False
        if payload_bytes > self.max_payload_bytes:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "subject_node_id": self.subject_node_id,
            "issuer_node_id": self.issuer_node_id,
            "scopes": list(self.scopes),
            "max_payload_bytes": int(self.max_payload_bytes),
            "issued_at": float(self.issued_at),
            "expires_at": float(self.expires_at),
            "signature_hex": self.signature_hex,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityToken:
        return cls(
            token_id=str(data["token_id"]),
            subject_node_id=str(data["subject_node_id"]),
            issuer_node_id=str(data["issuer_node_id"]),
            scopes=tuple(str(s) for s in data.get("scopes", ())),
            max_payload_bytes=int(data.get("max_payload_bytes", 0)),
            issued_at=float(data["issued_at"]),
            expires_at=float(data["expires_at"]),
            signature_hex=str(data.get("signature_hex", "")),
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
        self._cluster_secret: bytes | None = bytes(cluster_secret) if cluster_secret is not None else None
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

    def pin_peer(self, peer_node_id: str, pubkey_b64: str) -> None:
        """Explicitly pin a trusted peer's Ed25519 public key (base64)."""
        if not peer_node_id or not pubkey_b64:
            raise ClusterAuthError("peer_node_id and pubkey_b64 must be non-empty")
        if pubkey_b64.startswith("hmac:"):
            raise ClusterAuthError("Cannot pin an HMAC fingerprint as an Ed25519 public key")
        self.pinned_peers[str(peer_node_id)] = str(pubkey_b64)

    def unpin_peer(self, peer_node_id: str) -> None:
        self.pinned_peers.pop(str(peer_node_id), None)

    def public_key_b64(self) -> str:
        if self._ed_priv is not None:
            return base64.b64encode(self._ed_pub_raw).decode("ascii")
        if self._cluster_secret is None:
            raise ClusterAuthError("Identity has neither Ed25519 key nor cluster secret")
        fp = hashlib.sha256(self._cluster_secret).digest()[:16]
        return "hmac:" + base64.b64encode(fp).decode("ascii")

    def sign(self, message: bytes) -> bytes:
        if self._ed_priv is not None:
            return bytes(self._ed_priv.sign(bytes(message)))
        if self._cluster_secret is None:
            raise ClusterAuthError("Identity cannot sign: missing HMAC cluster secret")
        return hmac_sign(self._cluster_secret, bytes(message))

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
    ) -> bool:
        """Verify ``signature`` over ``message`` strictly against pinned keys or shared secret."""
        if self._ed_priv is not None:
            pk = self._resolve_pinned_pubkey(peer_node_id, peer_pubkey_b64)
            return self.verify_with_pubkey(pk, bytes(message), bytes(signature))
        if self._cluster_secret is None:
            raise ClusterAuthError("Identity cannot verify: missing HMAC cluster secret")
        return hmac_verify(self._cluster_secret, bytes(message), bytes(signature))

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
        unsigned = CapabilityToken(
            token_id=token_id or uuid.uuid4().hex,
            subject_node_id=str(subject_node_id),
            issuer_node_id=self.node_id,
            scopes=tuple(sorted(set(str(s) for s in scopes))),
            max_payload_bytes=max(0, int(max_payload_bytes)),
            issued_at=now,
            expires_at=now + float(ttl_s),
            signature_hex="",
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
        )

    def verify_token(
        self,
        token: CapabilityToken,
        *,
        required_scope: str | None = None,
        payload_bytes: int = 0,
        now_s: float | None = None,
    ) -> bool:
        if token.is_expired(now_s=now_s):
            return False
        if not token.signature_hex:
            return False
        try:
            sig = bytes.fromhex(token.signature_hex)
        except ValueError:
            return False
        try:
            ok = self.verify(token.canonical_payload(), sig, peer_node_id=token.issuer_node_id)
        except ClusterAuthError:
            return False
        if not ok:
            return False
        if required_scope is not None and not token.allows(required_scope, payload_bytes=payload_bytes):
            return False
        return True


# ---------------------------------------------------------------------------
# Replay Guard (TTL eviction FIRST before max_entries cap)
# ---------------------------------------------------------------------------
class ReplayGuard:
    """Thread-safe anti-replay guard with TTL-first eviction against flooding."""

    def __init__(self, *, max_skew_s: float = 120.0, max_entries: int = 8192) -> None:
        self.max_skew_s = max(1.0, float(max_skew_s))
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._seen: OrderedDict[str, float] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.max_skew_s
        while self._seen:
            oldest_key, oldest_ts = next(iter(self._seen.items()))
            if oldest_ts <= cutoff:
                self._seen.pop(oldest_key)
            else:
                break

    def check_and_record(self, nonce: str, ts_s: float, *, now_s: float | None = None) -> bool:
        """Return ``True`` iff fresh and recorded; ``False`` if replay/expired/saturated."""
        if not nonce:
            return False
        now = time.time() if now_s is None else float(now_s)
        ts = float(ts_s)
        if abs(now - ts) > self.max_skew_s:
            return False
        with self._lock:
            # Step 1: TTL eviction FIRST so expired entries never crowd out live ones.
            self._evict_expired(now)
            # Step 2: Reject duplicate nonce.
            if nonce in self._seen:
                return False
            # Step 3: Fail-closed when full of active unexpired nonces (prevents flood replay).
            if len(self._seen) >= self.max_entries:
                return False
            self._seen[nonce] = now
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
    ) -> bytes:
        meta_obj = dict(meta)
        meta_obj.setdefault("sender_id", identity.node_id)
        meta_obj.setdefault("ts", time.time())
        meta_obj.setdefault("nonce", uuid.uuid4().hex)
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        body_bytes = bytes(body)

        if session_key is not None:
            scheme = _SCHEME_HMAC_SESSION
            sig_len = 32
            hdr = _ENVELOPE_HDR.pack(_ENVELOPE_MAGIC, _ENVELOPE_VER, scheme, sig_len, len(meta_bytes))
            sig = hmac_sign(session_key, hdr + meta_bytes + body_bytes)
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
        body_end = len(raw) - sig_len
        meta_start = _ENVELOPE_HDR.size
        meta_end = meta_start + meta_len
        if sig_len == 0 or meta_end > body_end:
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
        else:
            if verify_fn is None:
                raise ClusterAuthError("SignedEnvelope requires verify_fn for signature verification")
            if not bool(verify_fn(meta, signed_portion, sig)):
                raise ClusterAuthError("SignedEnvelope signature verification failed")

        if replay_guard is not None:
            nonce = str(meta.get("nonce", ""))
            ts = meta.get("ts")
            if ts is None or not replay_guard.check_and_record(nonce, float(ts), now_s=now_s):
                raise ClusterAuthError("SignedEnvelope replay or timestamp skew rejected")

        return meta, body_bytes


__all__ = [
    "CapabilityToken",
    "ClusterAuthError",
    "NodeIdentity",
    "ReplayGuard",
    "SessionKeyDeriver",
    "SignedEnvelope",
    "backend_name",
    "generate_cluster_secret",
    "hmac_sign",
    "hmac_verify",
]
