"""Zero-FLOP Online Suffix Automaton (SAM) Draft Accelerator for NEXUS v25.0 Omni-Core.

Builds an exact O(N) Suffix Automaton over the live token stream (prompt + generated
tokens). On repetitive code, JSON schemas, identifiers, tool calls, or multi-turn
edits, predicts exact continuation spans in microseconds with zero matrix multiplies.

Paired with exact target verification:
  - Always verified 100% losslessly (KL == 0, bit-exact greedy parity).
  - Contributes free high-acceptance branches to both linear and tree speculation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .. import native_ffi as _ffi


def _resolve_native_sam_fns() -> dict[str, Any] | None:
    """Resolve optional native C++20 `nexus_sam_*` bindings from `nexus.native_ffi`."""
    if not bool(getattr(_ffi, "native_available", False)):
        return None
    required = (
        "sam_create",
        "sam_free",
        "sam_reset",
        "sam_extend_one",
        "sam_propose_with_period",
        "sam_len",
    )
    optional = ("sam_extend_batch", "sam_rollovers", "sam_get_tail")
    fns: dict[str, Any] = {}
    for name in required:
        fn = getattr(_ffi, name, None)
        if not callable(fn):
            return None
        fns[name] = fn
    for name in optional:
        fn = getattr(_ffi, name, None)
        fns[name] = fn if callable(fn) else None
    return fns


@dataclass(slots=True)
class _SamState:
    length: int = 0
    link: int = -1
    endpos: int = -1
    prev_endpos: int = -1
    next_map: dict[int, int] = field(default_factory=dict)


class SuffixAutomatonDrafter:
    """Exact online Suffix Automaton over integer token IDs (O(1) amortized extend)."""

    def __init__(self, max_tokens: int = 131072) -> None:
        self.max_tokens = max(0, int(max_tokens))
        self._native_fns: dict[str, Any] | None = _resolve_native_sam_fns()
        self._native: Any = None
        self._tail: list[int] = []
        self._rollovers: int = 0
        self._tokens: list[int] = []
        self.states: list[_SamState] = [_SamState(length=0, link=-1, endpos=-1)]
        self.last: int = 0
        if self._native_fns is not None:
            try:
                handle = self._native_fns["sam_create"](self.max_tokens)
                if handle:
                    self._native = handle
                else:
                    self._native_fns = None
            except Exception:
                self._native = None
                self._native_fns = None

    @property
    def using_native(self) -> bool:
        return self._native is not None and self._native_fns is not None

    @property
    def native_handle(self) -> Any:
        return self._native if self.using_native else None

    def jacobi_record(self, toks: list[int], max_win: int = 16) -> int:
        if not self.using_native or not toks:
            return -1
        fn = getattr(_ffi, "spec_jacobi_record", None)
        if not callable(fn):
            return -1
        return int(fn(self._native, toks, max_win=max_win))

    def ngram_record(self, toks: list[int]) -> int:
        if not self.using_native or not toks:
            return -1
        fn = getattr(_ffi, "spec_ngram_record", None)
        if not callable(fn):
            return -1
        return int(fn(self._native, toks))

    @property
    def tokens(self) -> list[int]:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            n = int(fns["sam_len"](self._native))
            if n <= 0:
                return []
            get_tail = fns["sam_get_tail"]
            if get_tail is not None:
                return [int(x) for x in get_tail(self._native, n)]
            return list(self._tail)
        return self._tokens

    @tokens.setter
    def tokens(self, value: list[int]) -> None:
        self._tokens = list(value)
        self._tail = list(value[-3:]) if value else []

    @property
    def rollovers(self) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            rfn = fns["sam_rollovers"]
            if rfn is not None:
                return int(rfn(self._native))
        return self._rollovers

    @rollovers.setter
    def rollovers(self, value: int) -> None:
        self._rollovers = int(value)

    @property
    def tail3(self) -> list[int]:
        """O(1) tiny 3-token tail buffer avoiding full token-list copies."""
        return self._tail

    def get_tail(self, k: int = 3) -> list[int]:
        kk = max(0, int(k))
        if kk == 0:
            return []
        if kk <= 3:
            return self._tail[-kk:]
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            get_tail = fns["sam_get_tail"]
            if get_tail is not None:
                return [int(x) for x in get_tail(self._native, kk)]
        return self._tokens[-kk:]

    def __len__(self) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["sam_len"](self._native))
        return len(self._tokens)

    def close(self) -> None:
        h = self._native
        fns = self._native_fns
        self._native = None
        if h is not None and fns is not None:
            try:
                fns["sam_free"](h)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        self._tail = []
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            fns["sam_reset"](self._native)
            return
        self._tokens = []
        self.states = [_SamState(length=0, link=-1, endpos=-1)]
        self.last = 0

    def _push_tail(self, tok_i: int) -> None:
        self._tail.append(tok_i)
        if len(self._tail) > 3:
            del self._tail[:-3]

    def _rollover_if_needed(self) -> None:
        """Compact SAM history cleanly while keeping active recent suffix matches intact."""
        if self.max_tokens <= 0 or len(self._tokens) < self.max_tokens:
            return
        # Retain half the window (at least 16 tokens when capacity permits) so
        # recent active suffix matches continue seamlessly across rollover.
        keep = min(len(self._tokens) - 1, max(16, self.max_tokens // 2))
        if keep <= 0:
            self.reset()
            self._rollovers += 1
            return
        tail = self._tokens[-keep:]
        self._rollovers += 1
        self._tokens = []
        self.states = [_SamState(length=0, link=-1, endpos=-1)]
        self.last = 0
        for t in tail:
            self._append_single(int(t))

    def _append_single(self, tok_i: int, max_ep_steps: int = 16) -> None:
        pos = len(self._tokens)
        self._tokens.append(tok_i)
        self._push_tail(tok_i)
        cur = len(self.states)
        self.states.append(_SamState(length=self.states[self.last].length + 1, link=0, endpos=pos))
        p = self.last
        while p != -1 and tok_i not in self.states[p].next_map:
            self.states[p].next_map[tok_i] = cur
            p = self.states[p].link
        if p == -1:
            self.states[cur].link = 0
        else:
            q = self.states[p].next_map[tok_i]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = len(self.states)
                q_st = self.states[q]
                self.states.append(
                    _SamState(
                        length=self.states[p].length + 1,
                        link=q_st.link,
                        endpos=q_st.endpos,
                        prev_endpos=q_st.prev_endpos,
                        next_map=dict(q_st.next_map),
                    )
                )
                while p != -1 and self.states[p].next_map.get(tok_i) == q:
                    self.states[p].next_map[tok_i] = clone
                    p = self.states[p].link
                self.states[q].link = clone
                self.states[cur].link = clone
        self.last = cur

        # Keep endpos + prev_endpos fresh along suffix link chain (bounded depth for speed)
        s = self.states[cur].link
        steps = 0
        while s > 0 and steps < max_ep_steps:
            st_s = self.states[s]
            if st_s.endpos != pos:
                st_s.prev_endpos = st_s.endpos
                st_s.endpos = pos
            s = st_s.link
            steps += 1

    def extend_token(self, tok: int) -> None:
        ti = int(tok)
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            fns["sam_extend_one"](self._native, ti)
            self._push_tail(ti)
            return
        self._rollover_if_needed()
        self._append_single(ti)

    def extend_many(self, toks: list[int]) -> None:
        if not toks:
            return
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            ints = [int(t) for t in toks]
            ext_batch = fns["sam_extend_batch"]
            if ext_batch is not None:
                ext_batch(self._native, ints)
            else:
                ext_one = fns["sam_extend_one"]
                for ti in ints:
                    ext_one(self._native, ti)
            if len(ints) >= 3:
                self._tail = ints[-3:]
            else:
                for ti in ints:
                    self._push_tail(ti)
            return
        ep_steps = 6 if len(toks) > 16 else 16
        for t in toks:
            self._rollover_if_needed()
            self._append_single(int(t), max_ep_steps=ep_steps)

    def propose(
        self,
        suffix: list[int] | None,
        max_len: int = 8,
        min_match: int = 2,
        *,
        is_live_tail: bool = False,
    ) -> tuple[list[int], int]:
        """Find the longest matching suffix in the SAM and return its continuation tokens.

        Supports optional ``min_match=1`` fallback and LZ77 self-overlapping cyclic
        extension when the matched suffix repeats with period ``0 < period < max_len``.

        Returns:
            (proposed_tokens, matched_suffix_len)
        """
        cont, best_match_len, _period = self.propose_with_period(
            suffix, max_len=max_len, min_match=min_match, is_live_tail=is_live_tail
        )
        return cont, best_match_len

    def propose_with_period(
        self,
        suffix: list[int] | None,
        max_len: int = 8,
        min_match: int = 2,
        *,
        is_live_tail: bool = False,
    ) -> tuple[list[int], int, int]:
        """Find longest matching suffix continuation and detect verified repeating period.

        Returns:
            (proposed_tokens, matched_suffix_len, period)
            where ``period = (n - 1) - best_endpos`` when ``overlap_ok`` and
            ``best_match_len >= max(4, period)`` (guards ``period == 1`` against
            2-token false jumps), else ``0``.
        """
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            mm = max(1, int(min_match))
            ml = int(max_len)
            if ml <= 0 or (not is_live_tail and not suffix):
                return [], 0, 0
            res = fns["sam_propose_with_period"](
                self._native, suffix, ml, mm, bool(is_live_tail)
            )
            cont_r, mlen_r, per_r = res[0], res[1], res[2]
            return [int(x) for x in cont_r], int(mlen_r), int(per_r)

        tokens = self._tokens
        n = len(tokens)
        mm = max(1, int(min_match))
        ml = int(max_len)
        if not suffix:
            if not is_live_tail:
                return [], 0, 0
            eff_suf = tokens[max(0, n - 32) :]
        else:
            eff_suf = suffix
        if ml <= 0 or n < mm + 1 or not eff_suf:
            return [], 0, 0

        suf_len = len(eff_suf)
        tail_start = suf_len - 32 if suf_len > 32 else 0
        tail_len = suf_len - tail_start
        states = self.states
        best_match_len = 0
        best_endpos = -1
        best_prev_ep = -1

        tail_matches_live = is_live_tail
        if not tail_matches_live and n >= tail_len:
            base = n - tail_len
            tail_matches_live = True
            for i in range(tail_len):
                if tokens[base + i] != eff_suf[tail_start + i]:
                    tail_matches_live = False
                    break

        # O(depth) suffix-link fast path when query tail matches the live stream tail.
        if tail_matches_live and n >= tail_len:
            st = states[self.last].link
            while st > 0:
                st_obj = states[st]
                if st_obj.length < mm:
                    break
                if 0 <= st_obj.endpos < n - 1:
                    ep = st_obj.endpos
                    pep = st_obj.prev_endpos
                elif 0 <= st_obj.prev_endpos < n - 1:
                    ep = st_obj.prev_endpos
                    pep = -1
                else:
                    ep = -1
                    pep = -1
                if ep >= 0:
                    best_match_len = min(st_obj.length, tail_len)
                    best_endpos = ep
                    best_prev_ep = pep
                    break
                st = st_obj.link
            if best_endpos < 0:
                return [], 0, 0
        else:
            for start in range(tail_len):
                span_len = tail_len - start
                if span_len < mm or span_len <= best_match_len:
                    break
                st = 0
                ok = True
                for i in range(tail_start + start, suf_len):
                    nxt = states[st].next_map.get(eff_suf[i])
                    if nxt is None:
                        ok = False
                        break
                    st = nxt
                if ok:
                    st_obj = states[st]
                    if 0 <= st_obj.endpos < n - 1:
                        ep = st_obj.endpos
                        pep = st_obj.prev_endpos
                    elif 0 <= st_obj.prev_endpos < n - 1:
                        ep = st_obj.prev_endpos
                        pep = -1
                    else:
                        ep = -1
                        pep = -1
                    if ep >= 0:
                        best_match_len = span_len
                        best_endpos = ep
                        best_prev_ep = pep
                        break
                    lnk = st_obj.link
                    while lnk > 0 and states[lnk].length >= mm:
                        st_l = states[lnk]
                        if 0 <= st_l.endpos < n - 1:
                            ep2 = st_l.endpos
                            pep2 = st_l.prev_endpos
                        elif 0 <= st_l.prev_endpos < n - 1:
                            ep2 = st_l.prev_endpos
                            pep2 = -1
                        else:
                            ep2 = -1
                            pep2 = -1
                        if ep2 >= 0:
                            best_match_len = st_l.length
                            best_endpos = ep2
                            best_prev_ep = pep2
                            break
                        lnk = st_l.link
                    if best_endpos >= 0:
                        break

        if best_endpos < 0:
            return [], 0, 0

        cont = tokens[best_endpos + 1 : min(n, best_endpos + 1 + ml)]
        period = (n - 1) - best_endpos
        overlap_ok = False
        if (
            best_match_len >= 2
            and period > 0
            and best_endpos + 1 >= best_match_len
            and n >= best_match_len
            and tail_len >= best_match_len
        ):
            n_base = n - best_match_len
            ep_base = best_endpos - best_match_len + 1
            sf_base = suf_len - best_match_len
            overlap_ok = True
            if not tail_matches_live:
                for i in range(best_match_len):
                    if tokens[n_base + i] != eff_suf[sf_base + i]:
                        overlap_ok = False
                        break
            if overlap_ok:
                for i in range(best_match_len):
                    if tokens[ep_base + i] != tokens[n_base + i]:
                        overlap_ok = False
                        break
        period_out = period if (overlap_ok and best_match_len >= max(4, period)) else 0
        if overlap_ok and period < ml and len(cont) == period:
            while len(cont) < ml:
                cont.append(cont[len(cont) - period])
        if (
            len(cont) < ml
            and 0 <= best_prev_ep < n - 1
            and (n - 1 - best_prev_ep) > period
        ):
            alt_end = min(n, best_prev_ep + 1 + ml)
            if (alt_end - (best_prev_ep + 1)) > len(cont):
                cont = tokens[best_prev_ep + 1 : alt_end]
                period_out = 0
        return cont, best_match_len, period_out


__all__ = ["SuffixAutomatonDrafter"]
