"""Lock-Free Convergent CRDT Primitives for NEXUS Local-Cloud Cluster State.

Implements commutative, associative, and idempotent state-based CRDTs (CvRDTs):
  - GCounter   : grow-only distributed counter
  - PNCounter  : increment/decrement distributed counter
  - LWWMap     : Last-Write-Wins map with deterministic (timestamp_ns, node_id) tie-breaker
  - ORSet      : Observed-Remove Set (add-wins semantics)
  - ClusterStateCRDT : unified shard residency, node health, and telemetry replica state
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any, Dict, Iterable, Set, Tuple


class GCounter:
    """Grow-only counter (merge = pointwise max)."""

    def __init__(self, counts: Dict[str, int] | None = None) -> None:
        self._counts: Dict[str, int] = dict(counts or {})

    def inc(self, node_id: str, delta: int = 1) -> int:
        if delta < 0:
            raise ValueError("GCounter delta must be >= 0")
        self._counts[node_id] = self._counts.get(node_id, 0) + int(delta)
        return self.value()

    def value(self) -> int:
        return sum(self._counts.values())

    def merge(self, other: GCounter) -> None:
        for k, v in other._counts.items():
            if v > self._counts.get(k, 0):
                self._counts[k] = int(v)

    def to_dict(self) -> Dict[str, int]:
        return dict(sorted(self._counts.items()))

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> GCounter:
        return cls({str(k): int(v) for k, v in data.items()})


class PNCounter:
    """Increment/decrement counter built from two GCounters."""

    def __init__(self, pos: GCounter | None = None, neg: GCounter | None = None) -> None:
        self._pos = pos or GCounter()
        self._neg = neg or GCounter()

    def inc(self, node_id: str, delta: int = 1) -> int:
        self._pos.inc(node_id, delta)
        return self.value()

    def dec(self, node_id: str, delta: int = 1) -> int:
        self._neg.inc(node_id, delta)
        return self.value()

    def value(self) -> int:
        return self._pos.value() - self._neg.value()

    def merge(self, other: PNCounter) -> None:
        self._pos.merge(other._pos)
        self._neg.merge(other._neg)

    def to_dict(self) -> Dict[str, Dict[str, int]]:
        return {"p": self._pos.to_dict(), "n": self._neg.to_dict()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PNCounter:
        return cls(GCounter.from_dict(data.get("p", {})), GCounter.from_dict(data.get("n", {})))


class LWWMap:
    """Last-Write-Wins key-value map with deterministic (ts_ns, node_id) ordering."""

    def __init__(self, entries: Dict[str, Tuple[int, str, Any]] | None = None) -> None:
        self._entries: Dict[str, Tuple[int, str, Any]] = dict(entries or {})

    def set(self, key: str, value: Any, node_id: str, ts_ns: int | None = None) -> None:
        ts = time.time_ns() if ts_ns is None else int(ts_ns)
        cur = self._entries.get(key)
        if cur is None or (ts, node_id) >= (cur[0], cur[1]):
            self._entries[key] = (ts, str(node_id), value)

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._entries.get(key)
        return default if entry is None else entry[2]

    def items(self) -> Dict[str, Any]:
        return {k: v[2] for k, v in sorted(self._entries.items())}

    def merge(self, other: LWWMap) -> None:
        for k, (ts, nid, val) in other._entries.items():
            cur = self._entries.get(k)
            if cur is None or (ts, nid) > (cur[0], cur[1]):
                self._entries[k] = (int(ts), str(nid), val)

    def to_dict(self) -> Dict[str, list[Any]]:
        return {k: [v[0], v[1], v[2]] for k, v in sorted(self._entries.items())}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LWWMap:
        entries: Dict[str, Tuple[int, str, Any]] = {}
        for k, rec in data.items():
            entries[str(k)] = (int(rec[0]), str(rec[1]), rec[2])
        return cls(entries)


class ORSet:
    """Observed-Remove Set with add-wins semantics."""

    def __init__(
        self,
        adds: Dict[str, Set[str]] | None = None,
        tombstones: Set[str] | None = None,
    ) -> None:
        self._adds: Dict[str, Set[str]] = {k: set(v) for k, v in (adds or {}).items()}
        self._tombstones: Set[str] = set(tombstones or set())

    def add(self, item: str, tag: str | None = None) -> str:
        t = tag or uuid.uuid4().hex
        self._adds.setdefault(item, set()).add(t)
        return t

    def remove(self, item: str) -> None:
        tags = self._adds.get(item)
        if tags:
            self._tombstones.update(tags)

    def elements(self) -> Set[str]:
        out: Set[str] = set()
        for item, tags in self._adds.items():
            if tags - self._tombstones:
                out.add(item)
        return out

    def contains(self, item: str) -> bool:
        tags = self._adds.get(item)
        return bool(tags and (tags - self._tombstones))

    def merge(self, other: ORSet) -> None:
        for item, tags in other._adds.items():
            self._adds.setdefault(item, set()).update(tags)
        self._tombstones.update(other._tombstones)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adds": {k: sorted(v) for k, v in sorted(self._adds.items())},
            "tombstones": sorted(self._tombstones),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ORSet:
        adds = {str(k): set(str(t) for t in v) for k, v in data.get("adds", {}).items()}
        tombs = set(str(t) for t in data.get("tombstones", []))
        return cls(adds, tombs)


class ClusterStateCRDT:
    """Unified replicated state for a NEXUS x nexter local cloud cube."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.jobs_completed = GCounter()
        self.bytes_saved = GCounter()
        self.failovers = GCounter()
        self.node_info = LWWMap()
        self.block_owners: Dict[str, ORSet] = {}
        self.block_meta = LWWMap()

    def record_job(self, count: int = 1, bytes_saved: int = 0) -> None:
        if count > 0:
            self.jobs_completed.inc(self.node_id, count)
        if bytes_saved > 0:
            self.bytes_saved.inc(self.node_id, bytes_saved)

    def record_failover(self, count: int = 1) -> None:
        if count > 0:
            self.failovers.inc(self.node_id, count)

    def upsert_node(self, node_id: str, info: Dict[str, Any], ts_ns: int | None = None) -> None:
        self.node_info.set(node_id, info, self.node_id, ts_ns=ts_ns)

    def add_block_owner(
        self, block_id: str, owner_node: str, meta: Dict[str, Any] | None = None, tag: str | None = None
    ) -> None:
        s = self.block_owners.setdefault(block_id, ORSet())
        s.add(owner_node, tag=tag)
        if meta is not None:
            self.block_meta.set(block_id, meta, self.node_id)

    def remove_block_owner(self, block_id: str, owner_node: str) -> None:
        s = self.block_owners.get(block_id)
        if s is not None:
            s.remove(owner_node)

    def owners_of(self, block_id: str) -> list[str]:
        s = self.block_owners.get(block_id)
        return sorted(s.elements()) if s is not None else []

    def all_blocks(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for bid in sorted(self.block_owners.keys()):
            owners = sorted(self.block_owners[bid].elements())
            if owners:
                out[bid] = {
                    "owners": owners,
                    "meta": self.block_meta.get(bid, {}),
                }
        return out

    def merge_dict(self, payload: Dict[str, Any]) -> None:
        self.jobs_completed.merge(GCounter.from_dict(payload.get("jobs_completed", {})))
        self.bytes_saved.merge(GCounter.from_dict(payload.get("bytes_saved", {})))
        self.failovers.merge(GCounter.from_dict(payload.get("failovers", {})))
        self.node_info.merge(LWWMap.from_dict(payload.get("node_info", {})))
        self.block_meta.merge(LWWMap.from_dict(payload.get("block_meta", {})))
        for bid, os_data in payload.get("block_owners", {}).items():
            other_set = ORSet.from_dict(os_data)
            self.block_owners.setdefault(str(bid), ORSet()).merge(other_set)

    def merge(self, other: ClusterStateCRDT) -> None:
        self.merge_dict(other.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "jobs_completed": self.jobs_completed.to_dict(),
            "bytes_saved": self.bytes_saved.to_dict(),
            "failovers": self.failovers.to_dict(),
            "node_info": self.node_info.to_dict(),
            "block_meta": self.block_meta.to_dict(),
            "block_owners": {k: v.to_dict() for k, v in sorted(self.block_owners.items())},
        }

    def digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def summary(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "digest": self.digest(),
            "jobs_completed": self.jobs_completed.value(),
            "bytes_saved": self.bytes_saved.value(),
            "failovers": self.failovers.value(),
            "nodes": len(self.node_info.items()),
            "blocks": len(self.all_blocks()),
        }


def verify_convergence(states: Iterable[ClusterStateCRDT]) -> bool:
    digests = {s.digest() for s in states}
    return len(digests) <= 1
