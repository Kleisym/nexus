"""L1/L2-Resident 4-Way Set-Associative NgramMapK4V Drafter for NEXUS v42.0.

Uses native C++20 `nexus_ngram_k4v_*` exports when bound in `nexus.native_ffi`,
and otherwise runs a bit-exact pure-Python fallback mirroring:
  - Power-of-2 4-way set-associative buckets (zero tombstones, LRU eviction)
  - Identical 64-bit mixing hash over 4-int32 keys
  - Exact (count desc, recency desc) winner kept sorted at index 0
  - Saturating 0xFFFF halving + re-sort
  - Internal `tail4` rolling 4-token context buffer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .. import native_ffi as _ffi

_MASK64 = 0xFFFFFFFFFFFFFFFF
_MASK32 = 0xFFFFFFFF
_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_DEFAULT_SLOTS = 4096
_MIN_SLOTS = 4
_MAX_SLOTS = 1 << 22
NEXUS_TREE_SRC_NGRAM_K4V = 1 << 4


def _mix64(k: int) -> int:
    k &= _MASK64
    k = (k ^ (k >> 30)) & _MASK64
    k = (k * 0xBF58476D1CE4E5B9) & _MASK64
    k = (k ^ (k >> 27)) & _MASK64
    k = (k * 0x94D049BB133111EB) & _MASK64
    k = (k ^ (k >> 31)) & _MASK64
    return k


def _hash_key4(k0: int, k1: int, k2: int, k3: int) -> int:
    lo = ((k0 & _MASK32) << 32) | (k1 & _MASK32)
    hi = ((k2 & _MASK32) << 32) | (k3 & _MASK32)
    return _mix64(lo ^ _mix64(hi ^ 0x9E3779B97F4A7C15))


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _fits_i32(tok: int) -> bool:
    return _I32_MIN <= int(tok) <= _I32_MAX


def _resolve_native_k4v_fns() -> Optional[dict[str, Any]]:
    if not bool(getattr(_ffi, "native_available", False)):
        return None
    required = (
        "ngram_k4v_create",
        "ngram_k4v_free",
        "ngram_k4v_reset",
        "ngram_k4v_extend_one",
        "ngram_k4v_lookup_top4",
        "ngram_k4v_propose",
        "ngram_k4v_stats",
    )
    fns: dict[str, Any] = {}
    for name in required:
        fn = getattr(_ffi, name, None)
        if not callable(fn):
            return None
        fns[name] = fn
    ext_batch = getattr(_ffi, "ngram_k4v_extend_batch", None)
    fns["ngram_k4v_extend_batch"] = ext_batch if callable(ext_batch) else None
    return fns


@dataclass(slots=True)
class _PyK4VSlot:
    key: tuple[int, int, int, int] = (0, 0, 0, 0)
    val: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    cnt: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    recency: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    last_seen: int = 0
    total_cnt: int = 0
    used: int = 0
    occupied: bool = False


def _beats(ca: int, ra: int, cb: int, rb: int) -> bool:
    return (ca > cb) or (ca == cb and ra > rb)


def _sort_slot_desc(s: _PyK4VSlot) -> None:
    for i in range(1, s.used):
        j = i
        while j > 0 and _beats(s.cnt[j], s.recency[j], s.cnt[j - 1], s.recency[j - 1]):
            s.val[j], s.val[j - 1] = s.val[j - 1], s.val[j]
            s.cnt[j], s.cnt[j - 1] = s.cnt[j - 1], s.cnt[j]
            s.recency[j], s.recency[j - 1] = s.recency[j - 1], s.recency[j]
            j -= 1


def _halve_slot(s: _PyK4VSlot) -> None:
    total = 0
    for j in range(s.used):
        old_c = s.cnt[j]
        nc = old_c >> 1
        if nc == 0 and old_c != 0:
            nc = 1
        s.cnt[j] = nc
        total += nc
    halved_tot = s.total_cnt >> 1
    s.total_cnt = min(0xFFFF, max(total, halved_tot))
    _sort_slot_desc(s)


class NgramMapK4VDrafter:
    """Zero-weight 4-gram top-4 drafter with native-or-Python exact parity."""

    def __init__(self, num_slots: int = _DEFAULT_SLOTS, *, use_native: bool = True) -> None:
        req = _DEFAULT_SLOTS if int(num_slots) <= 0 else int(num_slots)
        req = max(_MIN_SLOTS, min(_MAX_SLOTS, req))
        cap = _next_pow2(req)
        self.num_slots = cap
        self._set_mask = (cap >> 2) - 1
        self._native_fns: Optional[dict[str, Any]] = _resolve_native_k4v_fns() if use_native else None
        self._native: Any = None
        if self._native_fns is not None:
            try:
                h = self._native_fns["ngram_k4v_create"](self.num_slots)
                if h:
                    self._native = h
                else:
                    self._native_fns = None
            except Exception:
                self._native = None
                self._native_fns = None

        self._slots: list[_PyK4VSlot] = [_PyK4VSlot() for _ in range(cap)] if not self.using_native else []
        self._slots_used: int = 0
        self._clock: int = 0
        self._tail4: list[int] = []
        self._updates: int = 0
        self._lookups: int = 0
        self._hits: int = 0
        self._evictions: int = 0

    @property
    def using_native(self) -> bool:
        return self._native is not None and self._native_fns is not None

    def close(self) -> None:
        h = self._native
        fns = self._native_fns
        self._native = None
        if h is not None and fns is not None:
            try:
                fns["ngram_k4v_free"](h)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self, *, clear_table: bool = True) -> None:
        self._tail4.clear()
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            fns["ngram_k4v_reset"](self._native, 1 if clear_table else 0)
            return
        if clear_table:
            self._slots = [_PyK4VSlot() for _ in range(self.num_slots)]
            self._slots_used = 0
            self._clock = 0
            self._updates = 0
            self._lookups = 0
            self._hits = 0
            self._evictions = 0

    def _next_tick(self) -> int:
        self._clock = (self._clock + 1) & _MASK32
        if self._clock == 0:
            for s in self._slots:
                s.last_seen = 0
                s.recency = [0, 0, 0, 0]
            self._clock = 1
        return self._clock

    def _find_slot(self, key: tuple[int, int, int, int]) -> Optional[_PyK4VSlot]:
        base = (_hash_key4(key[0], key[1], key[2], key[3]) & self._set_mask) << 2
        slots = self._slots
        for w in range(4):
            s = slots[base + w]
            if s.occupied and s.key == key:
                return s
        return None

    def _update_key4(self, key: tuple[int, int, int, int], nxt: int) -> None:
        tick = self._next_tick()
        base = (_hash_key4(key[0], key[1], key[2], key[3]) & self._set_mask) << 2
        slots = self._slots
        match_w = -1
        empty_w = -1
        lru_w = 0
        lru_seen = 0xFFFFFFFF
        for w in range(4):
            s = slots[base + w]
            if not s.occupied:
                if empty_w < 0:
                    empty_w = w
                continue
            if s.key == key:
                match_w = w
                break
            if s.last_seen < lru_seen:
                lru_seen = s.last_seen
                lru_w = w

        if match_w >= 0:
            target = slots[base + match_w]
        elif empty_w >= 0:
            target = slots[base + empty_w]
            target.key = key
            target.val = [0, 0, 0, 0]
            target.cnt = [0, 0, 0, 0]
            target.recency = [0, 0, 0, 0]
            target.total_cnt = 0
            target.used = 0
            target.occupied = True
            self._slots_used += 1
        else:
            target = slots[base + lru_w]
            target.key = key
            target.val = [0, 0, 0, 0]
            target.cnt = [0, 0, 0, 0]
            target.recency = [0, 0, 0, 0]
            target.total_cnt = 0
            target.used = 0
            target.occupied = True
            self._evictions += 1

        target.last_seen = tick
        self._updates += 1

        found = -1
        for j in range(target.used):
            if target.val[j] == nxt:
                found = j
                break

        if found >= 0:
            if target.cnt[found] == 0xFFFF or target.total_cnt == 0xFFFF:
                _halve_slot(target)
                found = -1
                for j in range(target.used):
                    if target.val[j] == nxt:
                        found = j
                        break
            if found >= 0:
                target.cnt[found] += 1
                target.recency[found] = tick
                target.total_cnt += 1
                j = found
                while j > 0 and _beats(target.cnt[j], target.recency[j], target.cnt[j - 1], target.recency[j - 1]):
                    target.val[j], target.val[j - 1] = target.val[j - 1], target.val[j]
                    target.cnt[j], target.cnt[j - 1] = target.cnt[j - 1], target.cnt[j]
                    target.recency[j], target.recency[j - 1] = target.recency[j - 1], target.recency[j]
                    j -= 1
                return

        if target.total_cnt == 0xFFFF:
            _halve_slot(target)

        if target.used < 4:
            j = target.used
            target.used += 1
            target.val[j] = nxt
            target.cnt[j] = 1
            target.recency[j] = tick
            target.total_cnt += 1
            while j > 0 and _beats(target.cnt[j], target.recency[j], target.cnt[j - 1], target.recency[j - 1]):
                target.val[j], target.val[j - 1] = target.val[j - 1], target.val[j]
                target.cnt[j], target.cnt[j - 1] = target.cnt[j - 1], target.cnt[j]
                target.recency[j], target.recency[j - 1] = target.recency[j - 1], target.recency[j]
                j -= 1
        else:
            target.total_cnt += 1
            if target.cnt[3] > 1:
                target.cnt[3] -= 1
            else:
                target.val[3] = nxt
                target.cnt[3] = 1
                target.recency[3] = tick
                j = 3
                while j > 0 and _beats(target.cnt[j], target.recency[j], target.cnt[j - 1], target.recency[j - 1]):
                    target.val[j], target.val[j - 1] = target.val[j - 1], target.val[j]
                    target.cnt[j], target.cnt[j - 1] = target.cnt[j - 1], target.cnt[j]
                    target.recency[j], target.recency[j - 1] = target.recency[j - 1], target.recency[j]
                    j -= 1

    def extend_one(self, tok: int) -> None:
        ti = int(tok)
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            fns["ngram_k4v_extend_one"](self._native, ti)
            if _fits_i32(ti):
                if len(self._tail4) == 4:
                    self._tail4 = [self._tail4[1], self._tail4[2], self._tail4[3], ti]
                else:
                    self._tail4.append(ti)
            else:
                self._tail4.clear()
            return
        if not _fits_i32(ti):
            self._tail4.clear()
            return
        if len(self._tail4) == 4:
            key = (self._tail4[0], self._tail4[1], self._tail4[2], self._tail4[3])
            self._update_key4(key, ti)
            self._tail4[0] = self._tail4[1]
            self._tail4[1] = self._tail4[2]
            self._tail4[2] = self._tail4[3]
            self._tail4[3] = ti
        else:
            self._tail4.append(ti)

    def extend_batch(self, toks: Sequence[int]) -> None:
        if not toks:
            return
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            ints = [int(t) for t in toks]
            ext_batch = fns["ngram_k4v_extend_batch"]
            if ext_batch is not None:
                ext_batch(self._native, ints)
                for ti in ints[-4:]:
                    if not _fits_i32(ti):
                        self._tail4.clear()
                    elif len(self._tail4) == 4:
                        self._tail4 = [self._tail4[1], self._tail4[2], self._tail4[3], ti]
                    else:
                        self._tail4.append(ti)
            else:
                ext_one = fns["ngram_k4v_extend_one"]
                for ti in ints:
                    ext_one(self._native, ti)
                self._tail4 = ints[-4:] if all(_fits_i32(x) for x in ints[-4:]) else []
            return
        for t in toks:
            self.extend_one(t)

    def lookup_top4(self, key4: Optional[Sequence[int]] = None) -> Optional[dict[str, Any]]:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            k_arg = [int(x) for x in key4] if key4 is not None else None
            if k_arg is not None and len(k_arg) != 4:
                return None
            return fns["ngram_k4v_lookup_top4"](self._native, k_arg)
        self._lookups += 1
        if key4 is not None:
            if len(key4) != 4:
                return None
            vals = [int(x) for x in key4]
            if not all(_fits_i32(v) for v in vals):
                return None
            key = (vals[0], vals[1], vals[2], vals[3])
        else:
            if len(self._tail4) < 4:
                return None
            key = (self._tail4[0], self._tail4[1], self._tail4[2], self._tail4[3])
        s = self._find_slot(key)
        if s is None or s.used == 0:
            return None
        self._hits += 1
        return {
            "tokens": list(s.val[: s.used]),
            "counts": list(s.cnt[: s.used]),
            "recency": list(s.recency[: s.used]),
            "total_cnt": int(s.total_cnt),
            "used": int(s.used),
        }

    def propose(
        self,
        suffix: Optional[Sequence[int]] = None,
        max_len: int = 8,
        min_count: int = 1,
        min_conf: float = 0.0,
    ) -> list[int]:
        ml = max(0, int(max_len))
        if ml == 0:
            return []
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            s_arg = [int(x) for x in suffix] if suffix is not None else None
            out = fns["ngram_k4v_propose"](
                self._native, s_arg, ml, max(1, int(min_count)), float(min_conf)
            )
            return [int(x) for x in out] if out else []

        if suffix is not None and len(suffix) > 0:
            if len(suffix) < 4:
                return []
            ctx = [int(x) for x in suffix[-4:]]
            if not all(_fits_i32(v) for v in ctx):
                return []
        else:
            if len(self._tail4) < 4:
                return []
            ctx = list(self._tail4)

        eff_min_cnt = max(1, int(min_count))
        eff_min_conf = float(min_conf)
        out_toks: list[int] = []
        for _ in range(ml):
            self._lookups += 1
            s = self._find_slot((ctx[0], ctx[1], ctx[2], ctx[3]))
            if s is None or s.used == 0 or s.total_cnt == 0:
                break
            c0 = s.cnt[0]
            if c0 < eff_min_cnt:
                break
            conf = float(c0) / float(s.total_cnt)
            if eff_min_conf > 0.0 and conf < eff_min_conf:
                break
            self._hits += 1
            nxt = int(s.val[0])
            out_toks.append(nxt)
            ctx[0] = ctx[1]
            ctx[1] = ctx[2]
            ctx[2] = ctx[3]
            ctx[3] = nxt
        return out_toks

    def stats(self) -> dict[str, Any]:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            st = fns["ngram_k4v_stats"](self._native)
            if isinstance(st, dict):
                return dict(st)
        return {
            "num_slots": int(self.num_slots),
            "slots_used": int(self._slots_used),
            "table_bytes": int(self.num_slots * 64),
            "updates": int(self._updates),
            "lookups": int(self._lookups),
            "hits": int(self._hits),
            "evictions": int(self._evictions),
        }


__all__ = ["NEXUS_TREE_SRC_NGRAM_K4V", "NgramMapK4VDrafter"]
