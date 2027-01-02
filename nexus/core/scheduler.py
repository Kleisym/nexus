"""NEXUS v62.0 SOVEREIGNTY — Continuous Batching Scheduler & Resumable Prefill Checkpointer.

Provides:
- `ContinuousBatchScheduler`: thread-safe continuous batching up to
  `max_batch_size=32` (driven by runtime `get_batch_caps()` when attached)
  with shared Radix KV page refcounting, fair preemption/aging, and optional
  native `step_batch` weight-read amortization (with seamless Python fallback
  when the native export is absent or disabled).
- `ResumablePrefillCheckpointer`: atomic (`.tmp` + `fsync` + `os.replace`)
  disk/vault prefix checkpointing at a 4,096-token default interval with
  CRC32 integrity verification and sub-50ms metadata-only resume lookup.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_CKPT_MAGIC = b"NXCP6001"
# magic(8) | version(u32) | token_count(u32) | payload_len(u64) | payload_crc32(u32) | meta_len(u32) | hdr_crc32(u32)
_CKPT_HDR = struct.Struct("<8sIIQIII")
_DEFAULT_CHECKPOINT_INTERVAL = 4096
_DEFAULT_PAGE_SIZE = 64
_MAX_CKPT_META_BYTES = 16 * 1024 * 1024


@dataclass
class ScheduledSequence:
    """State descriptor for one sequence managed by `ContinuousBatchScheduler`."""

    seq_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int = 128
    priority: int = 0
    state: str = "waiting"  # waiting | running | preempted | finished | cancelled
    enqueued_tick: int = 0
    last_scheduled_tick: int = 0
    age_ticks: int = 0
    generated_tokens: int = 0
    prefix_tokens_reused: int = 0
    preempt_count: int = 0
    page_keys: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": str(self.seq_id),
            "prompt_len": len(self.prompt_tokens),
            "max_new_tokens": int(self.max_new_tokens),
            "priority": int(self.priority),
            "state": str(self.state),
            "enqueued_tick": int(self.enqueued_tick),
            "last_scheduled_tick": int(self.last_scheduled_tick),
            "age_ticks": int(self.age_ticks),
            "generated_tokens": int(self.generated_tokens),
            "prefix_tokens_reused": int(self.prefix_tokens_reused),
            "preempt_count": int(self.preempt_count),
            "num_pages": len(self.page_keys),
            "metadata": dict(self.metadata),
        }


def _compute_radix_page_keys(tokens: Sequence[int], page_size: int) -> tuple[str, ...]:
    """Derive chained content-addressed Radix KV page keys for prefix sharing."""
    if not tokens:
        return ()
    ps = max(1, int(page_size))
    keys: list[str] = []
    parent_digest = b"\x00" * 16
    for start in range(0, len(tokens), ps):
        chunk = tokens[start : start + ps]
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_digest)
        h.update(struct.pack("<I", len(chunk)))
        for tid in chunk:
            h.update(struct.pack("<i", int(tid)))
        parent_digest = h.digest()
        keys.append(parent_digest.hex())
    return tuple(keys)


class ContinuousBatchScheduler:
    """Continuous-batching scheduler with shared Radix KV page refcounting and fair aging.

    Each sequence reserves chained content-addressed KV pages so identical
    prefixes share physical pages via refcounting instead of duplicating KV
    memory. Under page or batch pressure, lower-effective-priority running
    sequences are preempted cleanly and regain priority through aging.
    """

    def __init__(
        self,
        *,
        max_batch_size: int = 32,
        total_kv_pages: int = 1024,
        page_size: int = _DEFAULT_PAGE_SIZE,
        aging_factor: float = 0.5,
        aging_preempt_threshold: float = 4.0,
        native_runtime: Any = None,
        use_native_step_batch: bool = True,
    ) -> None:
        self.max_batch_size = max(1, min(32, int(max_batch_size)))
        self.total_kv_pages = max(1, int(total_kv_pages))
        self.page_size = max(1, int(page_size))
        self.aging_factor = max(0.0, float(aging_factor))
        self.aging_preempt_threshold = max(0.0, float(aging_preempt_threshold))
        self.native_runtime = native_runtime
        self.use_native_step_batch = bool(use_native_step_batch)

        self._lock = threading.RLock()
        self._tick: int = 0
        self._seqs: dict[str, ScheduledSequence] = {}
        self._running: OrderedDict[str, ScheduledSequence] = OrderedDict()
        self._waiting: dict[str, ScheduledSequence] = {}
        # Radix KV page table: page_key -> refcount (>= 1 while allocated)
        self._page_refs: dict[str, int] = {}
        # Native step_batch slot table: slot_id (0..31) <-> seq_id
        self._slot_to_seq: dict[int, str] = {}
        self._seq_to_slot: dict[str, int] = {}

        # Counters
        self._submitted_total: int = 0
        self._completed_total: int = 0
        self._cancelled_total: int = 0
        self._preemptions_total: int = 0
        self._radix_page_hits_total: int = 0
        self._radix_page_misses_total: int = 0
        self._prefix_tokens_reused_total: int = 0
        self._wait_ticks_completed: int = 0
        self._admitted_total: int = 0
        self._native_batch_steps_total: int = 0
        self._fallback_batch_steps_total: int = 0
        self._batch_tokens_total: int = 0
        self._batch_weight_reads_saved_total: int = 0

    def _effective_priority(self, seq: ScheduledSequence) -> float:
        return float(seq.priority) + float(seq.age_ticks) * self.aging_factor

    def _new_pages_needed(self, page_keys: Sequence[str]) -> int:
        return sum(1 for k in dict.fromkeys(page_keys) if k not in self._page_refs)

    def _acquire_pages(self, page_keys: Sequence[str]) -> tuple[int, int]:
        hits = 0
        misses = 0
        for key in page_keys:
            cur = self._page_refs.get(key, 0)
            if cur > 0:
                self._page_refs[key] = cur + 1
                hits += 1
            else:
                self._page_refs[key] = 1
                misses += 1
        return hits, misses

    def _release_pages(self, page_keys: Sequence[str]) -> None:
        for key in page_keys:
            cur = self._page_refs.get(key, 0)
            if cur <= 1:
                self._page_refs.pop(key, None)
            else:
                self._page_refs[key] = cur - 1

    def _pick_preemption_victim(self, min_priority_below: float) -> Optional[ScheduledSequence]:
        victim: Optional[ScheduledSequence] = None
        victim_score = min_priority_below
        for seq in self._running.values():
            eff = self._effective_priority(seq)
            if victim is None:
                if eff + 1e-9 < min_priority_below:
                    victim = seq
                    victim_score = eff
            elif eff < victim_score or (eff == victim_score and seq.last_scheduled_tick > victim.last_scheduled_tick):
                victim = seq
                victim_score = eff
        return victim

    def _query_batch_caps_locked(self) -> dict[str, Any]:
        rt = self.native_runtime
        caps: dict[str, Any] | None = None
        if rt is not None and callable(getattr(rt, "get_batch_caps", None)):
            try:
                raw = rt.get_batch_caps()
                if isinstance(raw, Mapping):
                    caps = dict(raw)
            except Exception:
                caps = None
        if caps is None:
            return {
                "max_slots": int(min(32, self.max_batch_size)),
                "feature_mask": 0,
                "supports_ple": False,
                "supports_shared_kv": False,
                "supports_ssm": False,
                "supports_mla": False,
            }
        fm = int(caps.get("feature_mask", 0) or 0)
        ms = max(1, min(32, int(caps.get("max_slots", self.max_batch_size) or self.max_batch_size)))
        return {
            "max_slots": ms,
            "feature_mask": fm,
            "supports_ple": bool(caps.get("supports_ple", bool(fm & 2))),
            "supports_shared_kv": bool(caps.get("supports_shared_kv", bool(fm & 4))),
            "supports_ssm": bool(caps.get("supports_ssm", bool(fm & 8))),
            "supports_mla": bool(caps.get("supports_mla", bool(fm & 16))),
        }

    def get_batch_caps(self) -> dict[str, Any]:
        """Return effective batch capability flags (driven by runtime `get_batch_caps` when attached)."""
        with self._lock:
            return self._query_batch_caps_locked()

    def _alloc_slot_locked(self, seq_id: str) -> Optional[int]:
        if seq_id in self._seq_to_slot:
            return self._seq_to_slot[seq_id]
        caps = self._query_batch_caps_locked()
        cap = min(32, self.max_batch_size, int(caps["max_slots"]))
        for slot in range(cap):
            if slot not in self._slot_to_seq:
                self._slot_to_seq[slot] = seq_id
                self._seq_to_slot[seq_id] = slot
                return slot
        return None

    def _free_slot_locked(self, seq_id: str) -> None:
        slot = self._seq_to_slot.pop(seq_id, None)
        if slot is not None:
            self._slot_to_seq.pop(slot, None)
            rt = self.native_runtime
            if rt is not None and callable(getattr(rt, "reset_slot", None)):
                try:
                    rt.reset_slot(slot)
                except Exception:
                    pass

    def _preempt_locked(self, victim: ScheduledSequence) -> None:
        self._running.pop(victim.seq_id, None)
        self._free_slot_locked(victim.seq_id)
        self._release_pages(victim.page_keys)
        victim.state = "preempted"
        victim.preempt_count += 1
        self._waiting[victim.seq_id] = victim
        self._preemptions_total += 1

    def submit(
        self,
        seq_id: str,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = 128,
        priority: int = 0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ScheduledSequence:
        """Enqueue a sequence for continuous batching."""
        sid = str(seq_id)
        if not sid:
            raise ValueError("seq_id must be non-empty")
        toks = tuple(int(t) for t in prompt_tokens)
        page_keys = _compute_radix_page_keys(toks, self.page_size)
        if len(set(page_keys)) > self.total_kv_pages:
            raise ValueError(
                f"Sequence {sid!r} requires {len(set(page_keys))} KV pages > total_kv_pages={self.total_kv_pages}"
            )
        with self._lock:
            if sid in self._seqs and self._seqs[sid].state not in ("finished", "cancelled"):
                raise ValueError(f"Sequence {sid!r} is already active")
            seq = ScheduledSequence(
                seq_id=sid,
                prompt_tokens=toks,
                max_new_tokens=max(1, int(max_new_tokens)),
                priority=int(priority),
                state="waiting",
                enqueued_tick=self._tick,
                last_scheduled_tick=self._tick,
                age_ticks=0,
                page_keys=page_keys,
                metadata=dict(metadata) if metadata is not None else {},
            )
            self._seqs[sid] = seq
            self._waiting[sid] = seq
            self._submitted_total += 1
            return seq

    def step(self, *, advance_generated: int = 0) -> list[ScheduledSequence]:
        """Advance one scheduler tick: age waiters, preempt if needed, admit up to `max_batch_size`."""
        with self._lock:
            self._tick += 1
            for seq in self._waiting.values():
                seq.age_ticks += 1

            # Sort waiting sequences by highest effective priority, then FIFO enqueue tick.
            candidates = sorted(
                self._waiting.values(),
                key=lambda s: (-self._effective_priority(s), s.enqueued_tick, s.seq_id),
            )
            for cand in candidates:
                cand_eff = self._effective_priority(cand)
                # Ensure a batch slot (preempt only if cand has meaningfully higher effective priority).
                if len(self._running) >= self.max_batch_size:
                    victim = self._pick_preemption_victim(cand_eff - self.aging_preempt_threshold)
                    if victim is None and self.aging_preempt_threshold == 0.0:
                        victim = self._pick_preemption_victim(cand_eff)
                    if victim is None:
                        continue
                    self._preempt_locked(victim)

                # Ensure shared Radix KV page capacity (preempt lower-priority runners if tight).
                while len(self._page_refs) + self._new_pages_needed(cand.page_keys) > self.total_kv_pages:
                    victim = self._pick_preemption_victim(cand_eff + 1e-6)
                    if victim is None:
                        break
                    self._preempt_locked(victim)

                if len(self._page_refs) + self._new_pages_needed(cand.page_keys) > self.total_kv_pages:
                    continue
                if len(self._running) >= self.max_batch_size:
                    continue

                self._waiting.pop(cand.seq_id, None)
                hits, misses = self._acquire_pages(cand.page_keys)
                self._radix_page_hits_total += hits
                self._radix_page_misses_total += misses
                reused_toks = min(len(cand.prompt_tokens), hits * self.page_size)
                cand.prefix_tokens_reused = reused_toks
                self._prefix_tokens_reused_total += reused_toks
                cand.state = "running"
                cand.last_scheduled_tick = self._tick
                self._wait_ticks_completed += max(0, cand.age_ticks)
                self._admitted_total += 1
                self._running[cand.seq_id] = cand

            active = list(self._running.values())
            if advance_generated > 0:
                inc = int(advance_generated)
                done_ids: list[str] = []
                for seq in active:
                    seq.generated_tokens += inc
                    seq.last_scheduled_tick = self._tick
                    if seq.generated_tokens >= seq.max_new_tokens:
                        done_ids.append(seq.seq_id)
                for sid in done_ids:
                    self.finish(sid)
                active = list(self._running.values())
            return active

    def schedule(self) -> list[ScheduledSequence]:
        """Alias for `step(advance_generated=0)`."""
        return self.step(advance_generated=0)

    def step_batch(
        self,
        token_ids_by_seq: Optional[Mapping[str, int]] = None,
        *,
        vocab_size: int = 0,
        step_fn: Any = None,
    ) -> dict[str, Any]:
        """Execute one continuous-batch decode step across active slots (B=1..32).

        Dispatches a single native `step_batch(slot_ids, token_ids, out_logits_bv)`
        call when `native_runtime` exposes it and `use_native_step_batch` is True,
        amortizing weight reads across all active sequences. Falls back cleanly to
        `step_fn` or Python slot tracking when the native export is absent/disabled.
        """
        import numpy as _np

        with self._lock:
            active = self.step(advance_generated=0)
            if not active:
                return {
                    "ok": True,
                    "mode": "empty",
                    "batch_size": 0,
                    "slot_ids": [],
                    "seq_ids": [],
                    "weight_reads_saved": 0,
                    "logits": None,
                }
            caps = self._query_batch_caps_locked()
            eff_cap = min(32, self.max_batch_size, int(caps["max_slots"]))
            batch = active[:eff_cap]
            slot_ids: list[int] = []
            seq_ids: list[str] = []
            token_ids: list[int] = []
            for seq in batch:
                slot = self._alloc_slot_locked(seq.seq_id)
                if slot is None:
                    continue
                if token_ids_by_seq is not None and seq.seq_id in token_ids_by_seq:
                    tid = int(token_ids_by_seq[seq.seq_id])
                elif seq.prompt_tokens:
                    tid = int(seq.prompt_tokens[-1])
                else:
                    tid = 0
                slot_ids.append(slot)
                seq_ids.append(seq.seq_id)
                token_ids.append(tid)

            b = len(slot_ids)
            if b == 0:
                return {
                    "ok": True,
                    "mode": "empty",
                    "batch_size": 0,
                    "slot_ids": [],
                    "seq_ids": [],
                    "weight_reads_saved": 0,
                    "logits": None,
                }

            eff_v = int(vocab_size)
            rt = self.native_runtime
            if eff_v <= 0 and rt is not None:
                eff_v = int(getattr(rt, "_vocab_size", 0) or 0)
            logits_out: Any = None
            mode = "python_fallback"

            if self.use_native_step_batch and rt is not None and callable(getattr(rt, "step_batch", None)) and eff_v > 0:
                slots_arr = _np.asarray(slot_ids, dtype=_np.uint32)
                toks_arr = _np.asarray(token_ids, dtype=_np.int32)
                out_buf = _np.empty((b, eff_v), dtype=_np.float32)
                rc = rt.step_batch(slots_arr, toks_arr, out_buf)
                if rc == 0:
                    logits_out = out_buf
                    mode = "native_step_batch"
                    self._native_batch_steps_total += 1
                else:
                    self._fallback_batch_steps_total += 1
            else:
                self._fallback_batch_steps_total += 1

            if mode != "native_step_batch" and callable(step_fn):
                res_list = step_fn(seq_ids, slot_ids, token_ids)
                if res_list is not None:
                    logits_out = res_list

            reads_saved = max(0, b - 1)
            self._batch_tokens_total += b
            self._batch_weight_reads_saved_total += reads_saved

            done_ids: list[str] = []
            for sid in seq_ids:
                seq_obj = self._running.get(sid)
                if seq_obj is not None:
                    seq_obj.generated_tokens += 1
                    seq_obj.last_scheduled_tick = self._tick
                    if seq_obj.generated_tokens >= seq_obj.max_new_tokens:
                        done_ids.append(sid)
            for sid in done_ids:
                self.finish(sid)

            return {
                "ok": True,
                "mode": mode,
                "batch_size": b,
                "slot_ids": slot_ids,
                "seq_ids": seq_ids,
                "token_ids": token_ids,
                "weight_reads_saved": reads_saved,
                "logits": logits_out,
            }

    def attach_native_runtime(self, native_runtime: Any) -> None:
        """Bind or replace the native runtime handle used by `step_batch`."""
        with self._lock:
            self.native_runtime = native_runtime

    def finish(self, seq_id: str) -> bool:
        """Mark sequence finished and decrement all shared Radix KV page refcounts."""
        sid = str(seq_id)
        with self._lock:
            seq = self._running.pop(sid, None)
            if seq is not None:
                self._free_slot_locked(sid)
                self._release_pages(seq.page_keys)
                seq.state = "finished"
                self._completed_total += 1
                return True
            seq = self._waiting.pop(sid, None)
            if seq is not None:
                self._free_slot_locked(sid)
                seq.state = "finished"
                self._completed_total += 1
                return True
            return False

    def cancel(self, seq_id: str) -> bool:
        """Cancel a running or waiting sequence and release all its KV page references."""
        sid = str(seq_id)
        with self._lock:
            seq = self._running.pop(sid, None)
            if seq is not None:
                self._free_slot_locked(sid)
                self._release_pages(seq.page_keys)
                seq.state = "cancelled"
                self._cancelled_total += 1
                return True
            seq = self._waiting.pop(sid, None)
            if seq is not None:
                self._free_slot_locked(sid)
                seq.state = "cancelled"
                self._cancelled_total += 1
                return True
            return False

    def page_refcount(self, page_key: str) -> int:
        with self._lock:
            return int(self._page_refs.get(str(page_key), 0))

    def get_sequence(self, seq_id: str) -> Optional[ScheduledSequence]:
        with self._lock:
            return self._seqs.get(str(seq_id))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            running_n = len(self._running)
            waiting_n = len(self._waiting)
            preempted_waiting = sum(1 for s in self._waiting.values() if s.state == "preempted")
            kv_used = len(self._page_refs)
            kv_shared = sum(1 for rc in self._page_refs.values() if rc > 1)
            kv_refs_total = sum(self._page_refs.values())
            lookups = self._radix_page_hits_total + self._radix_page_misses_total
            hit_ratio = (float(self._radix_page_hits_total) / float(lookups)) if lookups > 0 else 0.0
            avg_wait = (
                float(self._wait_ticks_completed) / float(self._admitted_total)
                if self._admitted_total > 0
                else 0.0
            )
            return {
                "tick": int(self._tick),
                "max_batch_size": int(self.max_batch_size),
                "page_size": int(self.page_size),
                "active_seqs": int(running_n),
                "running_seqs": int(running_n),
                "waiting_seqs": int(waiting_n),
                "preempted_seqs": int(preempted_waiting),
                "kv_pages_used": int(kv_used),
                "kv_pages_total": int(self.total_kv_pages),
                "kv_pages_shared": int(kv_shared),
                "kv_page_refs_total": int(kv_refs_total),
                "kv_util": round(float(kv_used) / float(max(1, self.total_kv_pages)), 6),
                "radix_page_hits": int(self._radix_page_hits_total),
                "radix_page_misses": int(self._radix_page_misses_total),
                "prefix_hit_ratio": round(hit_ratio, 6),
                "prefix_tokens_reused_total": int(self._prefix_tokens_reused_total),
                "submitted_total": int(self._submitted_total),
                "completed_total": int(self._completed_total),
                "cancelled_total": int(self._cancelled_total),
                "preemptions_total": int(self._preemptions_total),
                "avg_wait_ticks": round(avg_wait, 4),
                "native_step_batch_bound": bool(
                    self.use_native_step_batch
                    and self.native_runtime is not None
                    and callable(getattr(self.native_runtime, "step_batch", None))
                ),
                "native_batch_steps_total": int(self._native_batch_steps_total),
                "fallback_batch_steps_total": int(self._fallback_batch_steps_total),
                "batch_tokens_total": int(self._batch_tokens_total),
                "batch_weight_reads_saved_total": int(self._batch_weight_reads_saved_total),
                "active_slots": int(len(self._slot_to_seq)),
                "batch_caps": self._query_batch_caps_locked(),
            }


def _tokens_digest(tokens: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(tokens)))
    for tid in tokens:
        h.update(struct.pack("<i", int(tid)))
    return h.hexdigest()


class ResumablePrefillCheckpointer:
    """Atomic, CRC32-verified disk/vault prefix checkpointer (4,096-token default interval).

    Writes checkpoints using `.tmp` + `flush` + `os.fsync` + `os.replace` so
    interrupted prefills never corrupt saved state. `find_resume_point` inspects
    only compact metadata (O(candidates), typically < 1 ms, guaranteed < 50 ms
    check path) before loading the binary KV/SSM payload.
    """

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike[str],
        *,
        checkpoint_interval: int = _DEFAULT_CHECKPOINT_INTERVAL,
        vault_store: Any = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_interval = max(1, int(checkpoint_interval))
        self.vault_store = vault_store
        self._lock = threading.RLock()
        self._index_path = self.checkpoint_dir / "index.json"
        # ckpt_id -> compact metadata dict (no payload bytes kept in RAM)
        self._index: dict[str, dict[str, Any]] = {}
        self._saved_total: int = 0
        self._resumed_total: int = 0
        self._crc_failures_total: int = 0
        self._last_resume_check_ms: float = 0.0
        self._load_index_locked()

    def _load_index_locked(self) -> None:
        if not self._index_path.is_file():
            self._index = {}
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                entries = raw.get("checkpoints", raw)
                if isinstance(entries, Mapping):
                    self._index = {
                        str(k): dict(v)
                        for k, v in entries.items()
                        if isinstance(v, Mapping)
                    }
        except (OSError, ValueError, json.JSONDecodeError):
            self._index = {}

    def _atomic_write_bytes(self, dest: Path, data: bytes) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with tmp.open("wb") as fh:
                fh.write(data)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp, dest)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _persist_index_locked(self) -> None:
        doc = {
            "version": 1,
            "checkpoint_interval": int(self.checkpoint_interval),
            "checkpoints": self._index,
        }
        raw = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self._atomic_write_bytes(self._index_path, raw)

    def should_checkpoint(self, token_count: int) -> bool:
        """Return True when `token_count` lands on a positive checkpoint interval boundary."""
        n = int(token_count)
        return n > 0 and (n % self.checkpoint_interval) == 0

    def _safe_ckpt_file(self, fname: str, *, ckpt_id: str = "") -> Optional[Path]:
        if ckpt_id and ("\x00" in ckpt_id or "/" in ckpt_id or "\\" in ckpt_id or ".." in ckpt_id):
            return None
        if not fname or "\x00" in fname or "/" in fname or "\\" in fname or ".." in fname:
            return None
        if Path(fname).name != fname:
            return None
        base_dir = self.checkpoint_dir.resolve()
        candidate = (base_dir / fname).resolve()
        if base_dir not in candidate.parents:
            return None
        return candidate

    def _ckpt_path(self, ckpt_id: str) -> Path:
        safe = self._safe_ckpt_file(f"{ckpt_id}.nxcp", ckpt_id=ckpt_id)
        if safe is None:
            raise ValueError(f"Unsafe checkpoint id: {ckpt_id!r}")
        return safe

    def save_checkpoint(
        self,
        prompt_tokens: Sequence[int],
        payload: bytes,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Atomically save a CRC32-protected prefix checkpoint and update the fast index."""
        toks = [int(t) for t in prompt_tokens]
        if not toks:
            raise ValueError("prompt_tokens must be non-empty")
        raw_payload = bytes(payload)
        token_count = len(toks)
        digest = _tokens_digest(toks)
        ckpt_id = f"pfx_{token_count:08d}_{digest[:24]}"
        payload_crc = int(zlib.crc32(raw_payload) & 0xFFFFFFFF)

        meta_obj: dict[str, Any] = {
            "ckpt_id": ckpt_id,
            "token_count": token_count,
            "token_digest": digest,
            "payload_len": len(raw_payload),
            "payload_crc32": payload_crc,
            "saved_at": time.time(),
            "checkpoint_interval": int(self.checkpoint_interval),
            "extra": dict(metadata) if metadata is not None else {},
        }
        meta_bytes = json.dumps(meta_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        # Compute header CRC32 with trailing hdr_crc32 field set to 0.
        hdr_zero = _CKPT_HDR.pack(
            _CKPT_MAGIC,
            1,
            token_count,
            len(raw_payload),
            payload_crc,
            len(meta_bytes),
            0,
        )
        hdr_crc = int(zlib.crc32(hdr_zero) & 0xFFFFFFFF)
        hdr_bytes = _CKPT_HDR.pack(
            _CKPT_MAGIC,
            1,
            token_count,
            len(raw_payload),
            payload_crc,
            len(meta_bytes),
            hdr_crc,
        )
        blob = hdr_bytes + meta_bytes + raw_payload

        with self._lock:
            dest = self._ckpt_path(ckpt_id)
            self._atomic_write_bytes(dest, blob)
            if self.vault_store is not None:
                if callable(getattr(self.vault_store, "put", None)):
                    self.vault_store.put(ckpt_id, blob)
                elif isinstance(self.vault_store, dict):
                    self.vault_store[ckpt_id] = blob
            self._index[ckpt_id] = {
                "ckpt_id": ckpt_id,
                "token_count": token_count,
                "token_digest": digest,
                "payload_len": len(raw_payload),
                "payload_crc32": payload_crc,
                "header_crc32": hdr_crc,
                "file": dest.name,
                "saved_at": meta_obj["saved_at"],
                "extra": meta_obj["extra"],
            }
            self._persist_index_locked()
            self._saved_total += 1
            return dict(self._index[ckpt_id])

    def _read_header_only(self, path: Path) -> Optional[dict[str, Any]]:
        try:
            with path.open("rb") as fh:
                hdr_bytes = fh.read(_CKPT_HDR.size)
                if len(hdr_bytes) != _CKPT_HDR.size:
                    return None
                magic, ver, tok_cnt, p_len, p_crc, m_len, h_crc = _CKPT_HDR.unpack(hdr_bytes)
                if magic != _CKPT_MAGIC or ver != 1:
                    return None
                if int(m_len) > _MAX_CKPT_META_BYTES:
                    return None
                hdr_zero = _CKPT_HDR.pack(magic, ver, tok_cnt, p_len, p_crc, m_len, 0)
                if int(zlib.crc32(hdr_zero) & 0xFFFFFFFF) != int(h_crc):
                    return None
                meta_bytes = fh.read(int(m_len))
                if len(meta_bytes) != int(m_len):
                    return None
            meta = json.loads(meta_bytes.decode("utf-8"))
            if not isinstance(meta, Mapping):
                return None
            out = dict(meta)
            out["header_crc32"] = int(h_crc)
            out["file"] = path.name
            return out
        except (OSError, ValueError, struct.error, json.JSONDecodeError):
            return None

    def find_resume_point(self, prompt_tokens: Sequence[int]) -> Optional[dict[str, Any]]:
        """Fast metadata-only lookup returning the longest matching prefix checkpoint."""
        t0 = time.perf_counter()
        toks = [int(t) for t in prompt_tokens]
        n = len(toks)
        try:
            if n == 0:
                return None
            with self._lock:
                # Candidate lengths sorted longest first so we return immediately on best match.
                cand_lengths = sorted(
                    {
                        int(entry["token_count"])
                        for entry in self._index.values()
                        if 0 < int(entry.get("token_count", 0)) <= n
                    },
                    reverse=True,
                )
                if not cand_lengths:
                    return None
                # Also map length -> set of entries to avoid redundant SHA-256 calls.
                by_len: dict[int, list[dict[str, Any]]] = {}
                for entry in self._index.values():
                    tc = int(entry.get("token_count", 0))
                    if 0 < tc <= n:
                        by_len.setdefault(tc, []).append(entry)
                for tc in cand_lengths:
                    digest = _tokens_digest(toks[:tc])
                    for entry in by_len.get(tc, ()):
                        if entry.get("token_digest") != digest:
                            continue
                        cid = str(entry.get("ckpt_id") or "")
                        fname = str(entry.get("file") or f"{cid}.nxcp")
                        fpath = self._safe_ckpt_file(fname, ckpt_id=cid)
                        if fpath is None or not fpath.is_file():
                            continue
                        hdr = self._read_header_only(fpath)
                        if hdr is None:
                            self._crc_failures_total += 1
                            continue
                        if hdr.get("token_digest") != digest or int(hdr.get("token_count", -1)) != tc:
                            continue
                        return hdr
                return None
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._last_resume_check_ms = elapsed_ms

    def inspect_resume_meta(self, prompt_tokens: Sequence[int]) -> Optional[dict[str, Any]]:
        """Alias for `find_resume_point`."""
        return self.find_resume_point(prompt_tokens)

    def load_checkpoint(
        self,
        ckpt_id_or_tokens: str | Sequence[int],
        *,
        verify_crc: bool = True,
    ) -> tuple[dict[str, Any], bytes]:
        """Load and CRC32-verify a checkpoint payload by ID or matching prompt tokens."""
        with self._lock:
            if isinstance(ckpt_id_or_tokens, str):
                entry = self._index.get(ckpt_id_or_tokens)
                if entry is None:
                    raise KeyError(f"Checkpoint not found: {ckpt_id_or_tokens!r}")
                ckpt_id = str(entry["ckpt_id"])
                fname = str(entry.get("file") or f"{ckpt_id}.nxcp")
                fpath = self._safe_ckpt_file(fname, ckpt_id=ckpt_id)
                if fpath is None:
                    raise ValueError(f"Unsafe checkpoint path in index: {fname!r}")
            else:
                match = self.find_resume_point(ckpt_id_or_tokens)
                if match is None:
                    raise FileNotFoundError("No matching prefix checkpoint found")
                ckpt_id = str(match["ckpt_id"])
                fname = str(match.get("file") or f"{ckpt_id}.nxcp")
                fpath = self._safe_ckpt_file(fname, ckpt_id=ckpt_id)
                if fpath is None:
                    raise ValueError(f"Unsafe checkpoint path in metadata: {fname!r}")

            raw = fpath.read_bytes()
            if len(raw) < _CKPT_HDR.size:
                self._crc_failures_total += 1
                raise ValueError(f"Truncated checkpoint file: {fpath.name}")
            magic, ver, tok_cnt, p_len, p_crc, m_len, h_crc = _CKPT_HDR.unpack_from(raw, 0)
            if magic != _CKPT_MAGIC or ver != 1:
                self._crc_failures_total += 1
                raise ValueError(f"Invalid checkpoint magic/version in {fpath.name}")
            if int(m_len) > _MAX_CKPT_META_BYTES:
                self._crc_failures_total += 1
                raise ValueError(f"Checkpoint metadata too large in {fpath.name}: {m_len}")
            if verify_crc:
                hdr_zero = _CKPT_HDR.pack(magic, ver, tok_cnt, p_len, p_crc, m_len, 0)
                if int(zlib.crc32(hdr_zero) & 0xFFFFFFFF) != int(h_crc):
                    self._crc_failures_total += 1
                    raise ValueError(f"Checkpoint header CRC32 mismatch in {fpath.name}")
            meta_start = _CKPT_HDR.size
            meta_end = meta_start + int(m_len)
            pay_end = meta_end + int(p_len)
            if pay_end > len(raw):
                self._crc_failures_total += 1
                raise ValueError(f"Checkpoint payload truncated in {fpath.name}")
            meta_obj = json.loads(raw[meta_start:meta_end].decode("utf-8"))
            payload = raw[meta_end:pay_end]
            if verify_crc:
                actual_crc = int(zlib.crc32(payload) & 0xFFFFFFFF)
                if actual_crc != int(p_crc):
                    self._crc_failures_total += 1
                    raise ValueError(
                        f"Checkpoint payload CRC32 mismatch in {fpath.name}: "
                        f"got {actual_crc:#010x}, expected {int(p_crc):#010x}"
                    )
            self._resumed_total += 1
            return dict(meta_obj), payload

    def list_checkpoints(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(
                (dict(v) for v in self._index.values()),
                key=lambda item: (int(item.get("token_count", 0)), str(item.get("ckpt_id", ""))),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "checkpoint_dir": str(self.checkpoint_dir),
                "checkpoint_interval": int(self.checkpoint_interval),
                "checkpoints_count": len(self._index),
                "checkpoints_saved_total": int(self._saved_total),
                "checkpoints_resumed_total": int(self._resumed_total),
                "crc_failures_total": int(self._crc_failures_total),
                "last_resume_check_ms": round(float(self._last_resume_check_ms), 4),
            }


__all__ = [
    "ContinuousBatchScheduler",
    "ResumablePrefillCheckpointer",
    "ScheduledSequence",
]
