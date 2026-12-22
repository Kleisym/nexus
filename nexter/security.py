"""Control-Plane Signing & Anti-Replay Authentication (Ed25519 + HMAC-SHA256 fallback).

Hardens NXC2 worker registration, heartbeats, and execution frames against spoofing
and replay (SM(f) authenticated quorum model from Rounds 6 & 8).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import OrderedDict
from typing import Dict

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


class ClusterAuthError(PermissionError):
    """Raised when an NXC2 control/data signature or replay nonce fails verification."""


def backend_name() -> str:
    return "ed25519" if _HAS_ED25519 else "hmac-sha256"


def generate_cluster_secret() -> bytes:
    """Generate a 32-byte cryptographically random shared cluster secret."""
    return secrets.token_bytes(32)


def hmac_sign(secret: bytes, message: bytes) -> bytes:
    return hmac.new(secret, message, hashlib.sha256).digest()


def hmac_verify(secret: bytes, message: bytes, signature: bytes) -> bool:
    expected = hmac_sign(secret, message)
    return hmac.compare_digest(expected, signature)


class NodeIdentity:
    """Node signing identity using Ed25519 (when cryptography is installed) or HMAC-SHA256."""

    def __init__(self, node_id: str, *, shared_secret: bytes | None = None) -> None:
        self.node_id = node_id
        self._shared_secret = shared_secret
        self._ed_priv = None
        self._ed_pub_raw = b""
        if _HAS_ED25519 and shared_secret is None:
            self._ed_priv = Ed25519PrivateKey.generate()
            self._ed_pub_raw = self._ed_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        elif self._shared_secret is None:
            self._shared_secret = generate_cluster_secret()

    @property
    def scheme(self) -> str:
        return "ed25519" if self._ed_priv is not None else "hmac-sha256"

    def public_key_b64(self) -> str:
        if self._ed_priv is not None:
            return base64.b64encode(self._ed_pub_raw).decode("ascii")
        # Never expose the HMAC secret; return a non-secret key fingerprint instead.
        fp = hashlib.sha256(self._shared_secret or b"").digest()[:16]
        return "hmac:" + base64.b64encode(fp).decode("ascii")

    def sign(self, message: bytes) -> bytes:
        if self._ed_priv is not None:
            return self._ed_priv.sign(message)
        assert self._shared_secret is not None
        return hmac_sign(self._shared_secret, message)

    @staticmethod
    def verify_with_pubkey(pubkey_b64: str, message: bytes, signature: bytes) -> bool:
        if not _HAS_ED25519 or pubkey_b64.startswith("hmac:"):
            return False
        try:
            raw = base64.b64decode(pubkey_b64.encode("ascii"))
            pub = Ed25519PublicKey.from_public_bytes(raw)
            pub.verify(signature, message)
            return True
        except (InvalidSignature, ValueError):
            return False

    def verify(self, message: bytes, signature: bytes, *, peer_pubkey_b64: str | None = None) -> bool:
        if self._ed_priv is not None:
            pk = peer_pubkey_b64 or self.public_key_b64()
            return self.verify_with_pubkey(pk, message, signature)
        assert self._shared_secret is not None
        return hmac_verify(self._shared_secret, message, signature)


class ReplayGuard:
    """Bounded sliding-window anti-replay nonce & timestamp verifier."""

    def __init__(self, *, max_skew_s: float = 120.0, max_entries: int = 8192) -> None:
        self.max_skew_s = float(max_skew_s)
        self.max_entries = max(64, int(max_entries))
        self._seen: OrderedDict[str, float] = OrderedDict()

    def check_and_record(self, nonce: str, ts_s: float, *, now_s: float | None = None) -> bool:
        now = time.time() if now_s is None else float(now_s)
        if abs(now - float(ts_s)) > self.max_skew_s:
            return False
        if nonce in self._seen:
            return False
        self._seen[nonce] = now
        while len(self._seen) > self.max_entries:
            self._seen.popitem(last=False)
        return True
