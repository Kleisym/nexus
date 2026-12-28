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
        self.rollovers: int = 0
        self.reset()

    def reset(self) -> None:
        self.tokens: list[int] = []
        self.states: list[_SamState] = [_SamState(length=0, link=-1, endpos=-1)]
        self.last: int = 0

    def _rollover_if_needed(self) -> None:
        """Compact SAM history cleanly while keeping active recent suffix matches intact."""
        if self.max_tokens <= 0 or len(self.tokens) < self.max_tokens:
            return
        # Retain half the window (at least 16 tokens when capacity permits) so
        # recent active suffix matches continue seamlessly across rollover.
        keep = min(len(self.tokens) - 1, max(16, self.max_tokens // 2))
        if keep <= 0:
            self.reset()
            self.rollovers += 1
            return
        tail = self.tokens[-keep:]
        self.rollovers += 1
        self.tokens = []
        self.states = [_SamState(length=0, link=-1, endpos=-1)]
        self.last = 0
        for t in tail:
            self._append_single(int(t))

    def _append_single(self, tok_i: int) -> None:
        pos = len(self.tokens)
        self.tokens.append(tok_i)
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
        while s > 0 and steps < 16:
            st_s = self.states[s]
            if st_s.endpos != pos:
                st_s.prev_endpos = st_s.endpos
                st_s.endpos = pos
            s = st_s.link
            steps += 1

    def extend_token(self, tok: int) -> None:
        self._rollover_if_needed()
        self._append_single(int(tok))

    def extend_many(self, toks: list[int]) -> None:
        for t in toks:
            self.extend_token(int(t))

    def propose(self, suffix: list[int], max_len: int = 8, min_match: int = 2) -> tuple[list[int], int]:
        """Find the longest matching suffix in the SAM and return its continuation tokens.

        Supports optional ``min_match=1`` fallback and LZ77 self-overlapping cyclic
        extension when the matched suffix repeats with period ``0 < period < max_len``.

        Returns:
            (proposed_tokens, matched_suffix_len)
        """
        cont, best_match_len, _period = self.propose_with_period(suffix, max_len=max_len, min_match=min_match)
        return cont, best_match_len

    def propose_with_period(
        self, suffix: list[int], max_len: int = 8, min_match: int = 2
    ) -> tuple[list[int], int, int]:
        """Find longest matching suffix continuation and detect verified repeating period.

        Returns:
            (proposed_tokens, matched_suffix_len, period)
            where ``period = (n - 1) - best_endpos`` when ``best_match_len >= 2 * period``
            (two consecutive verified periods in stream), else ``0``.
        """
        n = len(self.tokens)
        mm = max(1, int(min_match))
        ml = int(max_len)
        if ml <= 0 or n < mm + 1 or not suffix:
            return [], 0, 0

        tail = suffix[-16:]
        tail_len = len(tail)
        states = self.states
        best_match_len = 0
        best_endpos = -1
        best_prev_ep = -1

        # O(depth) suffix-link fast path when query tail matches the live stream tail.
        if n >= tail_len and self.tokens[n - tail_len : n] == tail:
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
                for tok in tail[start:]:
                    nxt = states[st].next_map.get(tok)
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

        cont = list(self.tokens[best_endpos + 1 : min(n, best_endpos + 1 + ml)])
        period = (n - 1) - best_endpos
        overlap_ok = (
            best_match_len >= 2
            and period > 0
            and best_endpos + 1 >= best_match_len
            and n >= best_match_len
            and tail_len >= best_match_len
            and self.tokens[n - best_match_len : n] == tail[-best_match_len:]
            and self.tokens[best_endpos - best_match_len + 1 : best_endpos + 1] == self.tokens[n - best_match_len : n]
        )
        period_out = period if (overlap_ok and best_match_len >= 2 * period) else 0
        if overlap_ok and period < ml and len(cont) == period:
            while len(cont) < ml:
                cont.append(cont[len(cont) - period])
        if (
            len(cont) < ml
            and 0 <= best_prev_ep < n - 1
            and (n - 1 - best_prev_ep) > period
        ):
            alt_cont = list(self.tokens[best_prev_ep + 1 : min(n, best_prev_ep + 1 + ml)])
            if len(alt_cont) > len(cont):
                cont = alt_cont
                period_out = 0
        return cont, best_match_len, period_out


__all__ = ["SuffixAutomatonDrafter"]
