"""NEXUS v54.0 AETHER — Universal Lossless Speculative Pair Runner.

Provides architecture-agnostic speculative decoding (`KL == 0.0` mathematically)
across dense, hybrid, sliding-window, recurrent/state-space, and mixture-of-experts
backends with zero external dependencies beyond NumPy:

  1. Paired Draft-Target mode (`draft_backend` + `target_backend`):
     - Runs `K` draft steps collecting draft tokens and draft logit vectors.
     - Verifies `[pending] + draft_ids` (`M = 1 + K`) in a single target forward.
     - Applies exact speculative rejection sampling (`KL == 0.0`) for both
       greedy (`temperature <= 0`) and stochastic (`temperature > 0`) decoding.
     - Rewinds both backends cleanly to `pos + accepted + 1`, preferring O(1)
       `rewind_to_pos(new_pos)` and falling back to in-memory
       `save_state_mem()` / `load_state_mem()` snapshot rollback (or `reset()`
       replay) for non-rewindable recurrent/convolutional backends.
  2. Zero-Config Self-Draft mode (`draft_backend=None`):
     - Built-in fast suffix + 4-gram K4V drafter (with optional native SAM
       delegation when already loaded in-process).
     - Adaptive draft horizon `K` in `[min_k, max_k]`.
     - Automatic break-even backoff skipping drafting for `backoff_cooldown`
       steps whenever EMA acceptance drops below `break_even_threshold` after
       warmup, preventing slowdowns on high-entropy streams.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import sys
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

_K4V_MAX_KEYS = 16384
_K4V_MAX_WAYS = 4
_K4V_SAT_MAX = 0xFFFF
_POS_INDEX_MAX_KEYS = 16384
_POS_DEQUE_MAXLEN = 8
_SELF_MAX_HISTORY = 65536
_SELF_MAX_MATCH_LEN = 16
_WARMUP_WAVES = 3
_MISS_WARMUP_STEPS = 8
_EMA_EXPAND_THRESHOLD = 0.65
_EMA_SHRINK_THRESHOLD = 0.35


@dataclass
class SpeculativePairConfig:
    """Configuration for `SpeculativePairRunner`."""

    min_k: int = 2
    max_k: int = 8
    initial_k: int = 4
    ema_alpha: float = 0.25
    break_even_threshold: float = 0.15
    backoff_cooldown: int = 8
    seed: int = 1337
    temperature: float = 0.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        self.min_k = max(1, int(self.min_k))
        self.max_k = max(self.min_k, int(self.max_k))
        self.initial_k = max(self.min_k, min(self.max_k, int(self.initial_k)))
        self.ema_alpha = min(1.0, max(1e-4, float(self.ema_alpha)))
        self.break_even_threshold = min(1.0, max(0.0, float(self.break_even_threshold)))
        self.backoff_cooldown = max(0, int(self.backoff_cooldown))
        self.seed = int(self.seed)
        self.temperature = max(0.0, float(self.temperature))
        self.top_p = min(1.0, max(1e-6, float(self.top_p)))


@dataclass
class SpeculativePairStats:
    """Runtime telemetry snapshot for `SpeculativePairRunner`."""

    mode: str = "self_ngram"
    waves: int = 0
    proposed: int = 0
    accepted: int = 0
    acceptance_rate: float = 0.0
    effective_tokens_per_wave: float = 0.0
    current_k: int = 4
    backoff_skips: int = 0
    kl_mode: str = "EXACT_ZERO"
    rewinds: int = 0
    snapshot_rollbacks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "waves": int(self.waves),
            "proposed": int(self.proposed),
            "accepted": int(self.accepted),
            "acceptance_rate": float(self.acceptance_rate),
            "effective_tokens_per_wave": float(self.effective_tokens_per_wave),
            "current_k": int(self.current_k),
            "backoff_skips": int(self.backoff_skips),
            "kl_mode": self.kl_mode,
            "rewinds": int(self.rewinds),
            "snapshot_rollbacks": int(self.snapshot_rollbacks),
        }


def _softmax_f64(logits: np.ndarray, temperature: float = 1.0, top_p: float = 1.0) -> np.ndarray:
    """Compute finite-checked normalized probabilities in float64."""
    arr = np.asarray(logits, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Logits vector must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Logits vector contains non-finite values")
    temp = float(temperature)
    scaled = arr / temp if (temp > 0.0 and temp != 1.0) else arr
    shifted = scaled - float(np.max(scaled))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if not np.isfinite(denom) or denom <= 0.0:
        out = np.zeros(arr.size, dtype=np.float64)
        out[int(np.argmax(arr))] = 1.0
        return out
    probs = exps / denom

    tp = float(top_p)
    if 0.0 < tp < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        cut = int(np.searchsorted(csum, tp, side="left")) + 1
        cut = max(1, min(cut, sorted_p.size))
        kept = order[:cut]
        filtered = np.zeros(arr.size, dtype=np.float64)
        filtered[kept] = probs[kept]
        fsum = float(np.sum(filtered))
        if np.isfinite(fsum) and fsum > 0.0:
            probs = filtered / fsum
    return probs


def _sample_from_probs(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Sample a token index from a normalized probability vector."""
    csum = np.cumsum(probs, dtype=np.float64)
    total = float(csum[-1])
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(probs))
    u = float(rng.random()) * total
    idx = int(np.searchsorted(csum, u, side="right"))
    if idx >= probs.size:
        idx = probs.size - 1
    if probs[idx] <= 0.0:
        nz = np.flatnonzero(probs > 0.0)
        if nz.size > 0:
            return int(nz[-1])
        return int(np.argmax(probs))
    return idx


def verify_wave_exact(
    draft_tokens: Sequence[int],
    draft_logits_list: Sequence[np.ndarray | None] | None,
    target_logits: np.ndarray,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
    *,
    top_p: float = 1.0,
) -> tuple[list[int], int]:
    """Verify `K` drafted tokens against target logits `[K + 1, V]` with `KL == 0.0`.

    Args:
        draft_tokens: Sequence of `K` candidate token IDs proposed by the drafter.
        draft_logits_list: Optional length-`K` sequence of draft logit vectors `[V]`.
            When `None` or an entry is `None` while `temperature > 0`, that step is
            treated as a deterministic one-hot draft distribution `q[d] = 1.0`,
            which remains mathematically exact (`KL == 0.0`).
        target_logits: Target model logits of shape `[K + 1, V]` (or `[V]` when `K == 0`).
        temperature: Sampling temperature (`<= 0.0` uses exact greedy argmax).
        rng: Optional NumPy random generator for reproducible stochastic verification.
        top_p: Optional nucleus probability threshold applied to target probabilities.

    Returns:
        `(emitted_tokens, accepted_count)` where `1 <= len(emitted_tokens) <= K + 1`
        and `0 <= accepted_count <= K`.
    """
    k_len = len(draft_tokens)
    t_arr = np.asarray(target_logits, dtype=np.float64)
    if t_arr.ndim == 1 and k_len == 0:
        t_arr = t_arr[None, :]
    if t_arr.ndim != 2:
        raise ValueError(f"Expected 2D target_logits [K+1, V], got shape {t_arr.shape}")
    if t_arr.shape[0] != k_len + 1:
        raise ValueError(
            f"Expected target_logits shape[0] == {k_len + 1}, got {t_arr.shape[0]}"
        )
    vocab_size = int(t_arr.shape[1])
    if vocab_size <= 0:
        raise ValueError("target_logits vocabulary dimension must be positive")
    if not bool(np.all(np.isfinite(t_arr))):
        raise ValueError("target_logits contains non-finite values")

    draft_ids = [int(tok) for tok in draft_tokens]
    for tok in draft_ids:
        if tok < 0 or tok >= vocab_size:
            raise ValueError(f"Draft token {tok} out of vocabulary range [0, {vocab_size})")

    temp = float(temperature)
    if temp <= 0.0:
        preds = np.argmax(t_arr, axis=-1)
        for j in range(k_len):
            if int(preds[j]) != draft_ids[j]:
                return [int(preds[i]) for i in range(j + 1)], j
        return [int(p) for p in preds], k_len

    if draft_logits_list is not None and len(draft_logits_list) != k_len:
        raise ValueError(
            f"Expected draft_logits_list length {k_len}, got {len(draft_logits_list)}"
        )

    gen = rng if rng is not None else np.random.default_rng()
    emitted: list[int] = []
    accepted = 0

    for j in range(k_len):
        p = _softmax_f64(t_arr[j], temperature=temp, top_p=top_p)
        d_tok = draft_ids[j]
        raw_q = draft_logits_list[j] if draft_logits_list is not None else None
        if raw_q is None:
            q = np.zeros(vocab_size, dtype=np.float64)
            q[d_tok] = 1.0
        else:
            q_arr = np.asarray(raw_q, dtype=np.float64).ravel()
            if q_arr.size != vocab_size:
                raise ValueError(
                    f"Draft logits vocab size {q_arr.size} != target vocab size {vocab_size}"
                )
            q = _softmax_f64(q_arr, temperature=temp, top_p=1.0)

        p_d = float(p[d_tok])
        q_d = float(q[d_tok])
        if p_d <= 0.0:
            acc_prob = 0.0
        elif q_d <= p_d:
            acc_prob = 1.0
        else:
            acc_prob = min(1.0, p_d / max(q_d, 1e-12))

        if float(gen.random()) < acc_prob:
            emitted.append(d_tok)
            accepted += 1
            continue

        residual = np.maximum(p - q, 0.0)
        res_sum = float(np.sum(residual))
        if not np.isfinite(res_sum) or res_sum <= 1e-12:
            resample_probs = p
        else:
            resample_probs = residual / res_sum
        emitted.append(_sample_from_probs(resample_probs, gen))
        return emitted, accepted

    p_bonus = _softmax_f64(t_arr[k_len], temperature=temp, top_p=top_p)
    emitted.append(_sample_from_probs(p_bonus, gen))
    return emitted, accepted


def _as_2d_logits(raw: Any, expected_m: int) -> np.ndarray:
    """Normalize backend forward output to a 2D float64 array `[expected_m, V]`."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        if expected_m != 1:
            raise ValueError(
                f"Backend returned 1D logits of shape {arr.shape} for {expected_m} tokens"
            )
        return arr[None, :]
    if arr.ndim == 2:
        if arr.shape[0] != expected_m:
            raise ValueError(
                f"Backend returned {arr.shape[0]} logit rows for {expected_m} tokens"
            )
        return arr
    raise ValueError(f"Unsupported logits array shape {arr.shape}")


class _SelfNgramDrafter:
    """Fast zero-dependency suffix + 4-gram K4V drafter.

    Optionally delegates suffix proposals to native SAM bindings when
    `nexus.native_ffi` is already loaded in-process and exposes them, while
    always keeping the pure-Python suffix/K4V engine as a zero-dependency path.
    """

    def __init__(self, *, use_native_sam: bool = True) -> None:
        self._history: list[int] = []
        self._base_idx: int = 0
        self._pos2: dict[tuple[int, int], deque[int]] = {}
        self._pos3: dict[tuple[int, int, int], deque[int]] = {}
        self._k4v: dict[tuple[int, int, int, int], list[list[int]]] = {}
        self._k4v_totals: dict[tuple[int, int, int, int], int] = {}
        self._clock: int = 0

        self._sam_fns: Optional[dict[str, Any]] = None
        self._sam_handle: Any = None
        if use_native_sam:
            self._try_init_native_sam()

    def _try_init_native_sam(self) -> None:
        ffi = sys.modules.get("nexus.native_ffi")
        if ffi is None or not bool(getattr(ffi, "native_available", False)):
            return
        names = (
            "sam_create",
            "sam_free",
            "sam_reset",
            "sam_extend_one",
            "sam_extend_batch",
            "sam_propose_with_period",
        )
        fns: dict[str, Any] = {}
        for name in names:
            fn = getattr(ffi, name, None)
            if not callable(fn):
                return
            fns[name] = fn
        try:
            handle = fns["sam_create"](_SELF_MAX_HISTORY)
        except Exception:
            return
        if handle:
            self._sam_fns = fns
            self._sam_handle = handle

    def close(self) -> None:
        handle = self._sam_handle
        fns = self._sam_fns
        self._sam_handle = None
        self._sam_fns = None
        if handle and fns is not None:
            try:
                fns["sam_free"](handle)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        self._history.clear()
        self._base_idx = 0
        self._pos2.clear()
        self._pos3.clear()
        self._k4v.clear()
        self._k4v_totals.clear()
        self._clock = 0
        if self._sam_handle and self._sam_fns is not None:
            try:
                self._sam_fns["sam_reset"](self._sam_handle, 0)
            except Exception:
                self.close()

    def _trim_history_if_needed(self) -> None:
        overflow = len(self._history) - _SELF_MAX_HISTORY
        if overflow >= 4096:
            del self._history[:overflow]
            self._base_idx += overflow

    def _record_k4v(self, key: tuple[int, int, int, int], nxt: int) -> None:
        self._clock += 1
        tick = self._clock
        bucket = self._k4v.get(key)
        if bucket is None:
            if len(self._k4v) >= _K4V_MAX_KEYS:
                oldest_key = next(iter(self._k4v))
                self._k4v.pop(oldest_key, None)
                self._k4v_totals.pop(oldest_key, None)
            self._k4v[key] = [[nxt, 1, tick]]
            self._k4v_totals[key] = 1
            return

        total = self._k4v_totals.get(key, 0)
        found_idx = -1
        for i, entry in enumerate(bucket):
            if entry[0] == nxt:
                found_idx = i
                break

        if total >= _K4V_SAT_MAX or (found_idx >= 0 and bucket[found_idx][1] >= _K4V_SAT_MAX):
            new_total = 0
            for entry in bucket:
                entry[1] = max(1, entry[1] >> 1)
                new_total += entry[1]
            total = new_total

        if found_idx >= 0:
            bucket[found_idx][1] += 1
            bucket[found_idx][2] = tick
            total += 1
        elif len(bucket) < _K4V_MAX_WAYS:
            bucket.append([nxt, 1, tick])
            total += 1
        else:
            total += 1
            if bucket[-1][1] > 1:
                bucket[-1][1] -= 1
            else:
                bucket[-1] = [nxt, 1, tick]

        bucket.sort(key=lambda e: (e[1], e[2]), reverse=True)
        self._k4v_totals[key] = min(_K4V_SAT_MAX, total)

    def _record_pos(self, table: dict[Any, deque[int]], key: Any, end_pos: int) -> None:
        dq = table.get(key)
        if dq is None:
            if len(table) >= _POS_INDEX_MAX_KEYS:
                oldest_key = next(iter(table))
                table.pop(oldest_key, None)
            dq = deque(maxlen=_POS_DEQUE_MAXLEN)
            table[key] = dq
        dq.append(end_pos)

    def _extend_one_py(self, token_id: int) -> None:
        tok = int(token_id)
        h = self._history
        end_pos = self._base_idx + len(h)
        if len(h) >= 4:
            self._record_k4v((h[-4], h[-3], h[-2], h[-1]), tok)
        h.append(tok)
        if len(h) >= 2:
            self._record_pos(self._pos2, (h[-2], h[-1]), end_pos)
        if len(h) >= 3:
            self._record_pos(self._pos3, (h[-3], h[-2], h[-1]), end_pos)
        self._trim_history_if_needed()

    def extend_one(self, token_id: int) -> None:
        tok = int(token_id)
        self._extend_one_py(tok)
        if self._sam_handle and self._sam_fns is not None:
            try:
                self._sam_fns["sam_extend_one"](self._sam_handle, tok, 16)
            except Exception:
                self.close()

    def extend_batch(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        ints = [int(t) for t in token_ids]
        for tok in ints:
            self._extend_one_py(tok)
        if self._sam_handle and self._sam_fns is not None:
            try:
                self._sam_fns["sam_extend_batch"](self._sam_handle, ints)
            except Exception:
                self.close()

    def _suffix_match_propose(
        self,
        table: dict[Any, deque[int]],
        key: Any,
        min_match: int,
        max_len: int,
    ) -> list[int]:
        dq = table.get(key)
        if not dq:
            return []
        h = self._history
        base = self._base_idx
        h_len = len(h)
        cur_end = h_len - 1
        if cur_end <= 0:
            return []

        best_len = 0
        best_rel = -1
        for abs_pos in reversed(dq):
            rel = abs_pos - base
            if rel < 0 or rel >= cur_end:
                continue
            mlen = 0
            limit = min(_SELF_MAX_MATCH_LEN, rel + 1, h_len)
            while mlen < limit and h[rel - mlen] == h[cur_end - mlen]:
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_rel = rel
                if best_len >= _SELF_MAX_MATCH_LEN:
                    break

        if best_rel < 0 or best_len < min_match:
            return []

        start = best_rel + 1
        avail = h_len - start
        if avail <= 0:
            return []
        out = [h[start + i] for i in range(min(max_len, avail))]
        period = cur_end - best_rel
        if len(out) < max_len and period > 0 and best_len >= period:
            while len(out) < max_len:
                idx = (start + len(out)) % h_len
                if len(out) >= period:
                    out.append(out[-period])
                else:
                    out.append(h[idx])
        return out

    def propose(self, max_len: int) -> list[int]:
        k = max(0, int(max_len))
        if k == 0 or len(self._history) < 2:
            return []

        out: list[int] = []
        if self._sam_handle and self._sam_fns is not None:
            try:
                toks, _period, _mlen, _roll = self._sam_fns["sam_propose_with_period"](
                    self._sam_handle,
                    None,
                    k,
                    2,
                    True,
                )
                if toks:
                    out = [int(t) for t in toks[:k]]
            except Exception:
                self.close()

        h = self._history
        if not out and len(h) >= 3:
            out = self._suffix_match_propose(self._pos3, (h[-3], h[-2], h[-1]), 3, k)

        if len(out) < k and (len(h) + len(out)) >= 4:
            tail = (h[-4:] + out)[-4:]
            while len(out) < k:
                bucket = self._k4v.get((tail[0], tail[1], tail[2], tail[3]))
                if not bucket:
                    break
                nxt = bucket[0][0]
                out.append(nxt)
                tail[0], tail[1], tail[2], tail[3] = tail[1], tail[2], tail[3], nxt

        if not out and len(h) >= 2:
            out = self._suffix_match_propose(self._pos2, (h[-2], h[-1]), 2, k)

        return out[:k]


class _BackendAdapter:
    """Thin duck-typed adapter normalizing native and synthetic backends."""

    def __init__(self, backend: Any) -> None:
        self._owner = backend
        self._lock: Any = None
        if (
            not callable(getattr(backend, "forward", None))
            and not callable(getattr(backend, "forward_f32", None))
            and getattr(backend, "_rt", None) is not None
        ):
            self._backend = backend._rt
            self._lock = getattr(backend, "_thread_lock", None)
            self._invalidate_owner_cache = True
        else:
            self._backend = backend
            self._invalidate_owner_cache = False

        self._fn_forward = getattr(self._backend, "forward", None)
        self._fn_forward_f32 = getattr(self._backend, "forward_f32", None)
        self._fn_forward_last_f32 = getattr(self._backend, "forward_last_f32", None)
        self._fn_prefill_chunk_f32 = getattr(self._backend, "prefill_chunk_f32", None)
        self._fn_rewind = getattr(self._backend, "rewind_to_pos", None)
        self._fn_save_mem = getattr(self._backend, "save_state_mem", None)
        self._fn_load_mem = getattr(self._backend, "load_state_mem", None)
        self._fn_reset = getattr(self._backend, "reset", None)
        if not (
            callable(self._fn_forward)
            or callable(self._fn_forward_f32)
            or callable(self._backend)
        ):
            raise TypeError(
                "Backend must implement `forward(...)`, `forward_f32(...)`, or be callable"
            )
        self._rewind_confirmed: Optional[bool] = None
        self._pos: int = 0

    def has_rewind(self) -> bool:
        return callable(self._fn_rewind)

    def has_save_load(self) -> bool:
        return callable(self._fn_save_mem) and callable(self._fn_load_mem)

    def has_reset(self) -> bool:
        return callable(self._fn_reset)

    def _clear_owner_live_state(self) -> None:
        if self._invalidate_owner_cache:
            try:
                self._owner._live_token_ids = []
                self._owner._last_logits = None
            except Exception:
                pass

    def reset(self) -> None:
        self._clear_owner_live_state()
        if callable(self._fn_reset):
            self._fn_reset()
        self._pos = 0

    def _call_forward(self, token_ids: Sequence[int]) -> np.ndarray:
        toks = [int(t) for t in token_ids]
        if not toks:
            raise ValueError("Cannot forward empty token sequence")
        if callable(self._fn_forward):
            try:
                raw = self._fn_forward(toks, update_kv=True)
            except TypeError:
                raw = self._fn_forward(toks)
        elif callable(self._fn_forward_f32):
            raw = self._fn_forward_f32(toks, update_kv=True)
        else:
            raw = self._backend(toks)
        self._pos += len(toks)
        return _as_2d_logits(raw, len(toks))

    def forward_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        return self._call_forward(token_ids)

    def forward_no_logits(self, token_ids: Sequence[int]) -> None:
        toks = [int(t) for t in token_ids]
        if not toks:
            return
        if callable(self._fn_prefill_chunk_f32):
            self._fn_prefill_chunk_f32(
                toks,
                pos_start=self._pos,
                update_kv=True,
                return_logits=False,
            )
            self._pos += len(toks)
            return
        if callable(self._fn_forward_last_f32):
            self._fn_forward_last_f32(toks, pos_start=self._pos)
            self._pos += len(toks)
            return
        self._call_forward(toks)

    def maybe_snapshot(self) -> tuple[bool, Any]:
        if self.has_save_load() and self._rewind_confirmed is not True:
            return True, self._fn_save_mem()
        return False, None

    def rollback_to(
        self,
        new_pos: int,
        *,
        has_snapshot: bool,
        snapshot: Any,
        committed_since_snapshot: Sequence[int],
        full_prefix: Sequence[int],
    ) -> tuple[int, int]:
        """Rewind backend state to `new_pos`.

        Returns `(rewinds_delta, snapshot_rollbacks_delta)`.
        """
        if self._pos == new_pos:
            return 0, 0
        if self._pos < new_pos:
            raise RuntimeError(
                f"Cannot roll back forward from pos={self._pos} to new_pos={new_pos}"
            )

        if self.has_rewind() and self._rewind_confirmed is not False:
            try:
                rc = self._fn_rewind(int(new_pos))
            except Exception:
                rc = 0
            ok = (isinstance(rc, bool) and rc) or (
                isinstance(rc, (int, np.integer)) and int(rc) > 0
            )
            if ok:
                self._rewind_confirmed = True
                self._pos = int(new_pos)
                return 1, 0
            self._rewind_confirmed = False

        if has_snapshot and self.has_save_load():
            self._fn_load_mem(snapshot)
            self._pos = int(new_pos) - len(committed_since_snapshot)
            if committed_since_snapshot:
                self.forward_no_logits(committed_since_snapshot)
            return 0, 1

        if self.has_reset():
            self.reset()
            if full_prefix:
                self.forward_no_logits(full_prefix)
            return 1, 0

        raise RuntimeError(
            "Backend must support `rewind_to_pos`, `save_state_mem`/`load_state_mem`, "
            "or `reset` for lossless speculative rollback"
        )


class SpeculativePairRunner:
    """Lossless (`KL == 0.0`) speculative decoding runner.

    Supports both paired draft-target decoding (`draft_backend` provided) and
    zero-config self-drafting (`draft_backend=None`) with adaptive horizon `K`
    and automatic break-even backoff.
    """

    def __init__(
        self,
        target_backend: Any,
        draft_backend: Any = None,
        config: Optional[SpeculativePairConfig] = None,
    ) -> None:
        self.config = config if config is not None else SpeculativePairConfig()
        self._target = _BackendAdapter(target_backend)
        self._draft = _BackendAdapter(draft_backend) if draft_backend is not None else None
        self._mode = "paired_draft_target" if self._draft is not None else "self_ngram"
        self._self_drafter = _SelfNgramDrafter() if self._draft is None else None
        self._rng = np.random.default_rng(self.config.seed & 0xFFFFFFFFFFFFFFFF)

        self._waves = 0
        self._proposed = 0
        self._accepted = 0
        self._wave_emitted = 0
        self._current_k = self.config.initial_k
        self._backoff_skips = 0
        self._rewinds = 0
        self._snapshot_rollbacks = 0

        self._ema_accept: Optional[float] = None
        self._spec_waves_since_probe = 0
        self._miss_streak = 0
        self._cooldown_remaining = 0

    def close(self) -> None:
        if self._self_drafter is not None:
            self._self_drafter.close()

    def __enter__(self) -> "SpeculativePairRunner":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def reset_stats(self) -> None:
        self._waves = 0
        self._proposed = 0
        self._accepted = 0
        self._wave_emitted = 0
        self._current_k = self.config.initial_k
        self._backoff_skips = 0
        self._rewinds = 0
        self._snapshot_rollbacks = 0
        self._ema_accept = None
        self._spec_waves_since_probe = 0
        self._miss_streak = 0
        self._cooldown_remaining = 0

    def stats_obj(self) -> SpeculativePairStats:
        acc_rate = (self._accepted / self._proposed) if self._proposed > 0 else 0.0
        eff_tpw = (self._wave_emitted / self._waves) if self._waves > 0 else 0.0
        return SpeculativePairStats(
            mode=self._mode,
            waves=self._waves,
            proposed=self._proposed,
            accepted=self._accepted,
            acceptance_rate=acc_rate,
            effective_tokens_per_wave=eff_tpw,
            current_k=self._current_k,
            backoff_skips=self._backoff_skips,
            kl_mode="EXACT_ZERO",
            rewinds=self._rewinds,
            snapshot_rollbacks=self._snapshot_rollbacks,
        )

    def stats(self) -> dict[str, Any]:
        return self.stats_obj().to_dict()

    def _update_controller(self, proposed_len: int, accepted_len: int) -> None:
        cfg = self.config
        if proposed_len <= 0:
            self._miss_streak += 1
            if cfg.backoff_cooldown > 0 and self._miss_streak >= _MISS_WARMUP_STEPS:
                self._cooldown_remaining = cfg.backoff_cooldown
                self._miss_streak = 0
            return

        self._miss_streak = 0
        wave_rate = float(accepted_len) / float(proposed_len)
        if self._ema_accept is None:
            self._ema_accept = wave_rate
        else:
            alpha = cfg.ema_alpha
            self._ema_accept = alpha * wave_rate + (1.0 - alpha) * self._ema_accept

        self._spec_waves_since_probe += 1

        if self._ema_accept > _EMA_EXPAND_THRESHOLD:
            self._current_k = min(cfg.max_k, self._current_k + 1)
        elif self._ema_accept < _EMA_SHRINK_THRESHOLD:
            self._current_k = max(cfg.min_k, self._current_k - 1)

        if (
            cfg.backoff_cooldown > 0
            and self._spec_waves_since_probe >= _WARMUP_WAVES
            and self._ema_accept < cfg.break_even_threshold
        ):
            self._cooldown_remaining = cfg.backoff_cooldown
            self._current_k = cfg.min_k
            self._spec_waves_since_probe = 0

    def _run_draft_wave(
        self,
        pending: int,
        k: int,
        temperature: float,
    ) -> tuple[list[int], list[np.ndarray]]:
        assert self._draft is not None
        draft_ids: list[int] = []
        draft_logits: list[np.ndarray] = []
        cur_tok = pending
        for _ in range(k):
            logits_2d = self._draft.forward_logits([cur_tok])
            row = logits_2d[0]
            if temperature <= 0.0:
                nxt = int(np.argmax(row))
            else:
                probs = _softmax_f64(row, temperature=temperature, top_p=1.0)
                nxt = _sample_from_probs(probs, self._rng)
            draft_ids.append(nxt)
            draft_logits.append(row)
            cur_tok = nxt
        return draft_ids, draft_logits

    def _generate_stream_locked(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: Optional[int],
        temperature: Optional[float],
        stop_fn: Optional[Callable[[int], bool]],
    ) -> Iterator[int]:
        prompt = [int(t) for t in prompt_ids]
        if not prompt:
            raise ValueError("prompt_ids must be non-empty")
        budget = max(0, int(max_new_tokens))
        if budget <= 0:
            return

        cfg = self.config
        eff_temp = cfg.temperature if temperature is None else max(0.0, float(temperature))

        self._target.reset()
        if self._draft is not None:
            self._draft.reset()
        if self._self_drafter is not None:
            self._self_drafter.reset()
            self._self_drafter.extend_batch(prompt)

        prefix = prompt[:-1]
        if prefix:
            self._target.forward_no_logits(prefix)
            if self._draft is not None:
                self._draft.forward_no_logits(prefix)

        history = list(prompt)
        pos = len(prompt) - 1
        pending = prompt[-1]
        draft_sync_pos = pos
        emitted_total = 0

        self._ema_accept = None
        self._spec_waves_since_probe = 0
        self._miss_streak = 0
        self._cooldown_remaining = 0

        while emitted_total < budget:
            remaining = budget - emitted_total
            max_draft_allowed = min(self._current_k, remaining - 1)

            if self._cooldown_remaining > 0 and max_draft_allowed > 0:
                self._backoff_skips += 1
                self._cooldown_remaining -= 1
                t_logits = self._target.forward_logits([pending])
                emitted, _ = verify_wave_exact(
                    (),
                    None,
                    t_logits,
                    temperature=eff_temp,
                    rng=self._rng,
                    top_p=cfg.top_p,
                )
                tok = emitted[0]
                if self._self_drafter is not None:
                    self._self_drafter.extend_one(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    return
                if stop_fn is not None and stop_fn(tok):
                    return
                yield tok
                emitted_total += 1
                history.append(tok)
                pos += 1
                pending = tok
                continue

            if max_draft_allowed <= 0:
                t_logits = self._target.forward_logits([pending])
                emitted, _ = verify_wave_exact(
                    (),
                    None,
                    t_logits,
                    temperature=eff_temp,
                    rng=self._rng,
                    top_p=cfg.top_p,
                )
                tok = emitted[0]
                if self._self_drafter is not None:
                    self._self_drafter.extend_one(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    return
                if stop_fn is not None and stop_fn(tok):
                    return
                yield tok
                emitted_total += 1
                history.append(tok)
                pos += 1
                pending = tok
                continue

            has_t_snap = False
            t_snap: Any = None
            has_d_snap = False
            d_snap: Any = None

            if self._draft is not None:
                if draft_sync_pos < pos:
                    self._draft.forward_no_logits(history[draft_sync_pos:pos])
                    draft_sync_pos = pos
                has_t_snap, t_snap = self._target.maybe_snapshot()
                has_d_snap, d_snap = self._draft.maybe_snapshot()
                draft_ids, draft_logits_list = self._run_draft_wave(
                    pending, max_draft_allowed, eff_temp
                )
            else:
                assert self._self_drafter is not None
                has_t_snap, t_snap = self._target.maybe_snapshot()
                draft_ids = self._self_drafter.propose(max_draft_allowed)
                draft_logits_list = None

            if not draft_ids:
                self._update_controller(0, 0)
                t_logits = self._target.forward_logits([pending])
                emitted, _ = verify_wave_exact(
                    (),
                    None,
                    t_logits,
                    temperature=eff_temp,
                    rng=self._rng,
                    top_p=cfg.top_p,
                )
                tok = emitted[0]
                if self._self_drafter is not None:
                    self._self_drafter.extend_one(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    return
                if stop_fn is not None and stop_fn(tok):
                    return
                yield tok
                emitted_total += 1
                history.append(tok)
                pos += 1
                pending = tok
                continue

            wave_k = len(draft_ids)
            verify_batch = [pending] + draft_ids
            target_logits = self._target.forward_logits(verify_batch)
            emitted, accepted = verify_wave_exact(
                draft_ids,
                draft_logits_list,
                target_logits,
                temperature=eff_temp,
                rng=self._rng,
                top_p=cfg.top_p,
            )

            self._waves += 1
            self._proposed += wave_k
            self._accepted += accepted
            self._wave_emitted += len(emitted)
            self._update_controller(wave_k, accepted)

            if self._self_drafter is not None:
                self._self_drafter.extend_batch(emitted)

            stop_requested = False
            for tok in emitted:
                if eos_token_id is not None and tok == eos_token_id:
                    stop_requested = True
                    break
                if stop_fn is not None and stop_fn(tok):
                    stop_requested = True
                    break
                yield tok
                emitted_total += 1
                if emitted_total >= budget:
                    stop_requested = True
                    break

            if stop_requested:
                return

            new_pos = pos + accepted + 1
            committed = [pending] + emitted[:-1]
            history.extend(emitted)
            full_prefix = history[:new_pos]

            rw_d, rb_d = self._target.rollback_to(
                new_pos,
                has_snapshot=has_t_snap,
                snapshot=t_snap,
                committed_since_snapshot=committed,
                full_prefix=full_prefix,
            )
            self._rewinds += rw_d
            self._snapshot_rollbacks += rb_d

            if self._draft is not None:
                if self._draft._pos < new_pos:
                    self._draft.forward_no_logits([draft_ids[wave_k - 1]])
                elif self._draft._pos > new_pos:
                    rw_d, rb_d = self._draft.rollback_to(
                        new_pos,
                        has_snapshot=has_d_snap,
                        snapshot=d_snap,
                        committed_since_snapshot=committed,
                        full_prefix=full_prefix,
                    )
                    self._rewinds += rw_d
                    self._snapshot_rollbacks += rb_d
                draft_sync_pos = new_pos

            pos = new_pos
            pending = emitted[-1]

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_fn: Optional[Callable[[int], bool]] = None,
    ) -> Iterator[int]:
        """Yield generated token IDs with exact (`KL == 0.0`) speculative verification.

        Stops without emitting the trigger token when `eos_token_id` is reached
        or `stop_fn(token_id)` returns truthy.
        """
        t_lock = self._target._lock
        d_lock = self._draft._lock if self._draft is not None else None
        if t_lock is not None and d_lock is not None and t_lock is not d_lock:
            first, second = (t_lock, d_lock) if id(t_lock) < id(d_lock) else (d_lock, t_lock)
            with first:
                with second:
                    yield from self._generate_stream_locked(
                        prompt_ids, max_new_tokens, eos_token_id, temperature, stop_fn
                    )
        elif t_lock is not None:
            with t_lock:
                yield from self._generate_stream_locked(
                    prompt_ids, max_new_tokens, eos_token_id, temperature, stop_fn
                )
        elif d_lock is not None:
            with d_lock:
                yield from self._generate_stream_locked(
                    prompt_ids, max_new_tokens, eos_token_id, temperature, stop_fn
                )
        else:
            yield from self._generate_stream_locked(
                prompt_ids, max_new_tokens, eos_token_id, temperature, stop_fn
            )

    def generate_tokens(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_fn: Optional[Callable[[int], bool]] = None,
    ) -> list[int]:
        """Generate up to `max_new_tokens` token IDs with exact (`KL == 0.0`) verification."""
        return list(
            self.generate_stream(
                prompt_ids,
                max_new_tokens,
                eos_token_id=eos_token_id,
                temperature=temperature,
                stop_fn=stop_fn,
            )
        )


__all__ = [
    "SpeculativePairConfig",
    "SpeculativePairRunner",
    "SpeculativePairStats",
    "verify_wave_exact",
]
