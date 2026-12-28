"""NEXUS v28.0 OMNI-SINGULARITY — Nexter v5.0 Thread-Safe CRDT Mesh State.

Implements lock-safe, commutative, associative, and idempotent state-based CRDTs
using Hybrid Logical Clocks (HLC) for NTP-skew-safe deterministic ordering and
epoch-bounded tombstone garbage collection for OR-Sets.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from typing import Any, Dict, Iterable, Sequence, Tuple

HLCTimestamp = Tuple[int, int, str]


class HLC:
    """Thread-safe Hybrid Logical Clock: ``(wall_ms, logical, node_id)``."""

    def __init__(self, node_id: str) -> None:
        self.node_id = str(node_id)
        self._lock = threading.RLock()
        self._wall_ms = 0
        self._logical = 0

    def now(self) -> HLCTimestamp:
        """Advance and return a strictly monotonic local HLC timestamp."""
        phys_ms = time.time_ns() // 1_000_000
        with self._lock:
            if phys_ms > self._wall_ms:
                self._wall_ms = phys_ms
                self._logical = 0
            else:
                self._logical += 1
            return (self._wall_ms, self._logical, self.node_id)

    def update(self, remote_ts: HLCTimestamp) -> HLCTimestamp:
        """Merge a received remote HLC timestamp safely under NTP skew."""
        r_wall, r_log, _ = int(remote_ts[0]), int(remote_ts[1]), str(remote_ts[2])
        phys_ms = time.time_ns() // 1_000_000
        with self._lock:
            l_wall, l_log = self._wall_ms, self._logical
            new_wall = max(phys_ms, l_wall, r_wall)
            if new_wall == l_wall == r_wall:
                new_log = max(l_log, r_log) + 1
            elif new_wall == l_wall:
                new_log = l_log + 1
            elif new_wall == r_wall:
                new_log = r_log + 1
            else:
                new_log = 0
            self._wall_ms = new_wall
            self._logical = new_log
            return (new_wall, new_log, self.node_id)

    def current(self) -> HLCTimestamp:
        with self._lock:
            return (self._wall_ms, self._logical, self.node_id)

    @staticmethod
    def compare(a: HLCTimestamp, b: HLCTimestamp) -> int:
        ta = (int(a[0]), int(a[1]), str(a[2]))
        tb = (int(b[0]), int(b[1]), str(b[2]))
        return -1 if ta < tb else (1 if ta > tb else 0)


class GCounter:
    """Thread-safe grow-only distributed counter (merge = pointwise max)."""

    def __init__(self, counts: Dict[str, int] | None = None) -> None:
        self._lock = threading.RLock()
        self._counts: Dict[str, int] = {str(k): int(v) for k, v in (counts or {}).items()}

    def inc(self, node_id: str, delta: int = 1) -> int:
        if delta < 0:
            raise ValueError("GCounter delta must be >= 0")
        with self._lock:
            self._counts[str(node_id)] = self._counts.get(str(node_id), 0) + int(delta)
            return sum(self._counts.values())

    def value(self) -> int:
        with self._lock:
            return sum(self._counts.values())

    def merge(self, other: GCounter | Dict[str, int]) -> bool:
        if other is self:
            return False
        if isinstance(other, GCounter):
            with other._lock:
                if not other._counts:
                    return False
                other_snap = dict(other._counts)
        else:
            if not other:
                return False
            other_snap = other
        changed = False
        with self._lock:
            for k, v in other_snap.items():
                sk = str(k)
                iv = int(v)
                cur = self._counts.get(sk, 0)
                if iv > cur:
                    self._counts[sk] = iv
                    changed = True
        return changed

    def to_dict(self) -> Dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> GCounter:
        return cls({str(k): int(v) for k, v in data.items()})


class PNCounter:
    """Thread-safe increment/decrement counter built from two GCounters."""

    def __init__(self, pos: GCounter | None = None, neg: GCounter | None = None) -> None:
        self._pos = pos if pos is not None else GCounter()
        self._neg = neg if neg is not None else GCounter()

    def inc(self, node_id: str, delta: int = 1) -> int:
        self._pos.inc(node_id, delta)
        return self.value()

    def dec(self, node_id: str, delta: int = 1) -> int:
        self._neg.inc(node_id, delta)
        return self.value()

    def value(self) -> int:
        return self._pos.value() - self._neg.value()

    def merge(self, other: PNCounter) -> bool:
        c1 = self._pos.merge(other._pos)
        c2 = self._neg.merge(other._neg)
        return c1 or c2

    def to_dict(self) -> Dict[str, Dict[str, int]]:
        return {"p": self._pos.to_dict(), "n": self._neg.to_dict()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PNCounter:
        return cls(GCounter.from_dict(data.get("p", {})), GCounter.from_dict(data.get("n", {})))


def _normalize_hlc(ts: Any, node_id: str) -> HLCTimestamp:
    if isinstance(ts, (tuple, list)) and len(ts) == 3:
        return (int(ts[0]), int(ts[1]), str(ts[2]))
    return (int(ts), 0, str(node_id))


class LWWMap:
    """Thread-safe Last-Write-Wins map ordered by HLC ``(wall_ms, logical, node_id)``."""

    def __init__(self, entries: Dict[str, Tuple[HLCTimestamp, Any]] | None = None) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[str, Tuple[HLCTimestamp, Any]] = dict(entries or {})

    def set(self, key: str, value: Any, hlc_ts: HLCTimestamp) -> bool:
        ts = _normalize_hlc(hlc_ts, hlc_ts[2] if len(hlc_ts) == 3 else "")
        with self._lock:
            cur = self._entries.get(str(key))
            if cur is None or ts >= cur[0]:
                changed = cur is None or cur[0] != ts or cur[1] != value
                self._entries[str(key)] = (ts, value)
                return changed
            return False

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._entries.get(str(key))
            return default if entry is None else entry[1]

    def get_with_ts(self, key: str) -> Tuple[HLCTimestamp, Any] | None:
        with self._lock:
            return self._entries.get(str(key))

    def items(self) -> Dict[str, Any]:
        with self._lock:
            return {k: v[1] for k, v in sorted(self._entries.items())}

    def merge(self, other: LWWMap | Dict[str, Any]) -> bool:
        if other is self:
            return False
        if isinstance(other, LWWMap):
            with other._lock:
                if not other._entries:
                    return False
                other_snap = dict(other._entries)
            changed = False
            with self._lock:
                for sk, (ts, val) in other_snap.items():
                    cur = self._entries.get(sk)
                    if cur is None or ts > cur[0]:
                        self._entries[sk] = (ts, val)
                        changed = True
            return changed
        if not other:
            return False
        changed = False
        other_snap = other
        with self._lock:
            for k, rec in other_snap.items():
                sk = str(k)
                if len(rec) == 3 and not isinstance(rec[0], (list, tuple)):
                    ts: HLCTimestamp = (int(rec[0]), 0, str(rec[1]))
                    val = rec[2]
                else:
                    ts = _normalize_hlc(
                        rec[0], rec[0][2] if isinstance(rec[0], (list, tuple)) and len(rec[0]) == 3 else ""
                    )
                    val = rec[1]
                cur = self._entries.get(sk)
                if cur is None or ts > cur[0]:
                    self._entries[sk] = (ts, val)
                    changed = True
        return changed

    def to_dict(self) -> Dict[str, list[Any]]:
        with self._lock:
            return {k: [[v[0][0], v[0][1], v[0][2]], v[1]] for k, v in sorted(self._entries.items())}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LWWMap:
        entries: Dict[str, Tuple[HLCTimestamp, Any]] = {}
        for k, rec in data.items():
            if len(rec) == 3 and not isinstance(rec[0], (list, tuple)):
                entries[str(k)] = ((int(rec[0]), 0, str(rec[1])), rec[2])
            else:
                entries[str(k)] = (_normalize_hlc(rec[0], ""), rec[1])
        return cls(entries)


class ORSet:
    """Thread-safe Observed-Remove Set with add-wins semantics and tombstone GC."""

    def __init__(
        self,
        adds: Dict[str, Dict[str, int]] | None = None,
        tombstones: Dict[str, int] | None = None,
        node_id: str = "local",
    ) -> None:
        self._lock = threading.RLock()
        self.node_id = str(node_id)
        self._seq: int = 0
        self._adds: Dict[str, Dict[str, int]] = {
            str(k): {str(t): int(ep) for t, ep in v.items()} for k, v in (adds or {}).items()
        }
        self._tombstones: Dict[str, int] = {str(t): int(ep) for t, ep in (tombstones or {}).items()}

    def add(self, item: str, *, tag: str | None = None, epoch: int = 0) -> str:
        ep = int(epoch)
        with self._lock:
            if tag is None:
                self._seq += 1
                t = f"{self.node_id}:{self._seq}"
            else:
                t = str(tag)
            item_tags = self._adds.setdefault(str(item), {})
            prev = item_tags.get(t)
            if prev is None or ep > prev:
                item_tags[t] = ep
        return t

    def remove(self, item: str, *, epoch: int = 0) -> int:
        ep = int(epoch)
        removed = 0
        with self._lock:
            item_tags = self._adds.get(str(item))
            if item_tags:
                for t in list(item_tags.keys()):
                    prev = self._tombstones.get(t)
                    if prev is None or ep > prev:
                        self._tombstones[t] = max(ep, item_tags[t])
                    removed += 1
        return removed

    def gc_tombstones(self, min_epoch: int) -> int:
        """Prune tombstones and shadowed add tags strictly older than ``min_epoch``."""
        cutoff = int(min_epoch)
        pruned = 0
        with self._lock:
            stale = [t for t, ep in self._tombstones.items() if ep < cutoff]
            stale_set = set(stale)
            for t in stale:
                self._tombstones.pop(t, None)
                pruned += 1
            for item in list(self._adds.keys()):
                item_tags = self._adds[item]
                for t in list(item_tags.keys()):
                    if t in stale_set:
                        item_tags.pop(t, None)
                if not item_tags:
                    self._adds.pop(item, None)
        return pruned

    def elements(self) -> set[str]:
        with self._lock:
            return {
                item
                for item, tags in self._adds.items()
                if any(t not in self._tombstones for t in tags)
            }

    def contains(self, item: str) -> bool:
        with self._lock:
            tags = self._adds.get(str(item))
            return bool(tags and any(t not in self._tombstones for t in tags))

    def tombstone_count(self) -> int:
        with self._lock:
            return len(self._tombstones)

    def merge(self, other: ORSet | Dict[str, Any]) -> bool:
        if other is self:
            return False
        if isinstance(other, ORSet):
            with other._lock:
                if not other._adds and not other._tombstones:
                    return False
                other_snap = {
                    "adds": {k: dict(v) for k, v in other._adds.items()},
                    "tombstones": dict(other._tombstones),
                }
        else:
            if not other or (not other.get("adds") and not other.get("tombstones")):
                return False
            other_snap = other
        changed = False
        with self._lock:
            for item, tags in other_snap.get("adds", {}).items():
                dst = self._adds.setdefault(str(item), {})
                if isinstance(tags, dict):
                    for t, ep in tags.items():
                        st = str(t)
                        iep = int(ep)
                        if st not in dst or iep > dst[st]:
                            dst[st] = iep
                            changed = True
                else:
                    for t in tags:
                        st = str(t)
                        if st not in dst:
                            dst[st] = 0
                            changed = True
            raw_tombs = other_snap.get("tombstones", {})
            if isinstance(raw_tombs, dict):
                for t, ep in raw_tombs.items():
                    st = str(t)
                    iep = int(ep)
                    if st not in self._tombstones or iep > self._tombstones[st]:
                        self._tombstones[st] = iep
                        changed = True
            else:
                for t in raw_tombs:
                    st = str(t)
                    if st not in self._tombstones:
                        self._tombstones[st] = 0
                        changed = True
        return changed

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "adds": {k: dict(sorted(v.items())) for k, v in sorted(self._adds.items())},
                "tombstones": dict(sorted(self._tombstones.items())),
            }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ORSet:
        raw_adds = data.get("adds", {})
        adds: Dict[str, Dict[str, int]] = {}
        for k, v in raw_adds.items():
            if isinstance(v, dict):
                adds[str(k)] = {str(t): int(ep) for t, ep in v.items()}
            else:
                adds[str(k)] = {str(t): 0 for t in v}
        raw_tombs = data.get("tombstones", {})
        if isinstance(raw_tombs, dict):
            tombs = {str(t): int(ep) for t, ep in raw_tombs.items()}
        else:
            tombs = {str(t): 0 for t in raw_tombs}
        return cls(adds, tombs)


# ---------------------------------------------------------------------------
# Unified MeshStateCRDT
# ---------------------------------------------------------------------------
_EMPTY_CRDT_DIGEST: str = hashlib.sha256(
    json.dumps(
        {
            "bytes_saved_counter": {},
            "failover_counter": {},
            "ops_counter": {},
            "peer_telemetry": {},
            "shard_meta": {},
            "shard_owners": {},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()[:16]


class MeshStateCRDT:
    """Thread-safe replicated cluster mesh state with HLC, deltas, and Po2C."""

    def __init__(self, node_id: str) -> None:
        self.node_id = str(node_id)
        self._lock = threading.RLock()
        self.hlc = HLC(self.node_id)
        self.epoch: int = 1
        self.shard_owners: Dict[str, ORSet] = {}
        self.shard_meta = LWWMap()
        self.peer_telemetry = LWWMap()
        self.ops_counter = GCounter()
        self.bytes_saved_counter = GCounter()
        self.failover_counter = GCounter()
        self._cached_digest: str | None = _EMPTY_CRDT_DIGEST
        self._cached_state_dict: Dict[str, Any] | None = None

    def _is_empty_locked(self) -> bool:
        return not (
            self.ops_counter._counts
            or self.bytes_saved_counter._counts
            or self.failover_counter._counts
            or self.shard_meta._entries
            or self.peer_telemetry._entries
            or self.shard_owners
        )

    def _invalidate(self) -> None:
        self._cached_digest = None
        self._cached_state_dict = None

    def advance_epoch(self) -> int:
        with self._lock:
            self.epoch += 1
            return self.epoch

    def record_ops(self, count: int = 1, bytes_saved: int = 0) -> None:
        with self._lock:
            if count > 0:
                self.ops_counter.inc(self.node_id, count)
            if bytes_saved > 0:
                self.bytes_saved_counter.inc(self.node_id, bytes_saved)
            self._invalidate()

    def record_failover(self, count: int = 1) -> None:
        with self._lock:
            if count > 0:
                self.failover_counter.inc(self.node_id, count)
                self._invalidate()

    def upsert_peer(self, peer_id: str, telemetry: Dict[str, Any], *, ts: HLCTimestamp | None = None) -> None:
        with self._lock:
            stamp = self.hlc.update(ts) if ts is not None else self.hlc.now()
            rec = dict(telemetry)
            rec.setdefault("last_seen_s", time.time())
            self.peer_telemetry.set(str(peer_id), rec, stamp)
            self._invalidate()

    def add_shard_owner(
        self,
        shard_key: str,
        owner_node_id: str,
        *,
        meta: Dict[str, Any] | None = None,
        tag: str | None = None,
    ) -> str:
        with self._lock:
            stamp = self.hlc.now()
            orset = self.shard_owners.setdefault(str(shard_key), ORSet(node_id=self.node_id))
            assigned = orset.add(str(owner_node_id), tag=tag, epoch=self.epoch)
            if meta is not None:
                self.shard_meta.set(str(shard_key), dict(meta), stamp)
            self._invalidate()
            return assigned

    def remove_shard_owner(self, shard_key: str, owner_node_id: str) -> int:
        with self._lock:
            orset = self.shard_owners.get(str(shard_key))
            if orset is None:
                return 0
            n = orset.remove(str(owner_node_id), epoch=self.epoch)
            if n:
                self._invalidate()
            return n

    def gc_tombstones(self, min_epoch: int) -> int:
        pruned = 0
        with self._lock:
            for orset in self.shard_owners.values():
                pruned += orset.gc_tombstones(min_epoch)
            if pruned:
                self._invalidate()
        return pruned

    def owners_of(self, shard_key: str) -> list[str]:
        with self._lock:
            orset = self.shard_owners.get(str(shard_key))
            return sorted(orset.elements()) if orset is not None else []

    def live_owners(
        self,
        shard_key: str,
        *,
        max_stale_s: float = 15.0,
        now_s: float | None = None,
    ) -> list[str]:
        """Return shard owners whose telemetry heartbeat is within ``max_stale_s``."""
        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            owners = self.owners_of(shard_key)
            live: list[str] = []
            for oid in owners:
                info = self.peer_telemetry.get(oid)
                if not isinstance(info, dict):
                    continue
                if not info.get("alive", True):
                    continue
                last_seen = float(info.get("last_seen_s", 0.0))
                if (now - last_seen) <= float(max_stale_s):
                    live.append(oid)
            return live

    def select_peer_po2c(
        self,
        candidates: Sequence[str],
        *,
        rng: random.Random | None = None,
    ) -> str | None:
        """Power-of-Two-Choices peer selection minimizing ``(inflight, temp_c, rtt_ms)``."""
        unique = list(dict.fromkeys(str(c) for c in candidates))
        if not unique:
            return None
        if len(unique) == 1:
            return unique[0]
        chooser = rng if rng is not None else random
        picked = chooser.sample(unique, 2)

        def _cost(pid: str) -> tuple[float, float, float]:
            info = self.peer_telemetry.get(pid)
            if not isinstance(info, dict):
                return (0.0, 0.0, 0.0)
            return (
                float(info.get("inflight", 0.0)),
                float(info.get("temp_c", 0.0)),
                float(info.get("rtt_ms", 0.0)),
            )

        return picked[0] if _cost(picked[0]) <= _cost(picked[1]) else picked[1]

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            if self._cached_state_dict is not None:
                return self._cached_state_dict
            state = {
                "ops_counter": self.ops_counter.to_dict(),
                "bytes_saved_counter": self.bytes_saved_counter.to_dict(),
                "failover_counter": self.failover_counter.to_dict(),
                "shard_meta": self.shard_meta.to_dict(),
                "peer_telemetry": self.peer_telemetry.to_dict(),
                "shard_owners": {k: v.to_dict() for k, v in sorted(self.shard_owners.items())},
            }
            self._cached_state_dict = state
            return state

    @classmethod
    def from_dict(cls, node_id: str, data: Dict[str, Any]) -> MeshStateCRDT:
        inst = cls(node_id)
        inst.merge(data)
        return inst

    def digest(self) -> str:
        """Cached fast SHA-256 hex digest (first 16 hex chars) for anti-entropy sync."""
        with self._lock:
            if self._cached_digest is not None:
                return self._cached_digest
            if self._is_empty_locked():
                self._cached_digest = _EMPTY_CRDT_DIGEST
                return _EMPTY_CRDT_DIGEST
            raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
            dig = hashlib.sha256(raw).hexdigest()[:16]
            self._cached_digest = dig
            return dig

    def delta_since(self, known_digest: str | None) -> Dict[str, Any] | None:
        """Return serialized state delta if ``known_digest`` differs, else ``None``."""
        with self._lock:
            if known_digest is not None and self._cached_digest == known_digest:
                return None
            cur = self.digest()
            if known_digest is not None and cur == known_digest:
                return None
            return {
                "digest": cur,
                "source_node_id": self.node_id,
                "state": self.to_dict(),
            }

    def merge(self, other: MeshStateCRDT | Dict[str, Any]) -> bool:
        """Merge another replica or serialized dict in place; return ``True`` if state changed."""
        if isinstance(other, MeshStateCRDT):
            if other is self:
                return False
            with other._lock:
                if other._is_empty_locked():
                    return False
                other_dig = other._cached_digest
            if other_dig is None:
                other_dig = other.digest()
            if other_dig == _EMPTY_CRDT_DIGEST:
                return False
            with self._lock:
                if self._cached_digest is not None and other_dig == self._cached_digest:
                    return False
            payload = other.to_dict()
            remote_hlc = other.hlc.current()
        else:
            if not other:
                return False
            payload = other.get("state", other)
            if not payload or not (
                payload.get("ops_counter")
                or payload.get("bytes_saved_counter")
                or payload.get("failover_counter")
                or payload.get("shard_meta")
                or payload.get("peer_telemetry")
                or payload.get("shard_owners")
            ):
                return False
            remote_hlc = None

        changed = False
        with self._lock:
            if remote_hlc is not None:
                self.hlc.update(remote_hlc)
            if self.ops_counter.merge(payload.get("ops_counter", {})):
                changed = True
            if self.bytes_saved_counter.merge(payload.get("bytes_saved_counter", {})):
                changed = True
            if self.failover_counter.merge(payload.get("failover_counter", {})):
                changed = True
            if self.shard_meta.merge(payload.get("shard_meta", {})):
                changed = True
            if self.peer_telemetry.merge(payload.get("peer_telemetry", {})):
                changed = True
            for sk, os_data in payload.get("shard_owners", {}).items():
                orset = self.shard_owners.setdefault(str(sk), ORSet(node_id=self.node_id))
                if orset.merge(os_data):
                    changed = True
            if changed:
                self._invalidate()
        return changed

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            active_shards = sum(1 for o in self.shard_owners.values() if o.elements())
            return {
                "node_id": self.node_id,
                "digest": self.digest(),
                "epoch": self.epoch,
                "ops": self.ops_counter.value(),
                "bytes_saved": self.bytes_saved_counter.value(),
                "failovers": self.failover_counter.value(),
                "peers": len(self.peer_telemetry.items()),
                "shards": active_shards,
            }


def verify_convergence(replicas: Iterable[MeshStateCRDT]) -> bool:
    """Return ``True`` iff all replicas agree on the exact same SHA-256 digest."""
    digests = {r.digest() for r in replicas}
    return len(digests) <= 1


__all__ = [
    "GCounter",
    "HLC",
    "HLCTimestamp",
    "LWWMap",
    "MeshStateCRDT",
    "ORSet",
    "PNCounter",
    "verify_convergence",
]
