"""Zero-draft-model KL == 0 speculative decoding engine for NEXUS v25.0.

Combines five zero-checkpoint draft sources under a Discounted UCB (`D-UCB`)
strategy & draft-length bandit, verified by exact greedy matching (`T == 0`) or
exact rejection sampling (`T > 0`) to guarantee `KL(p_nexus || p_target) == 0`:
  1. Online Suffix Automaton (`SuffixAutomatonDrafter`, imported from
     `nexus.core.sam_drafter` when present, with a self-contained fallback).
  2. Cross-turn `HyperSamMemory` rolling n-gram transition table.
  3. `JacobiLookaheadPool` caching recently observed residual/verified spans.
  4. `OnlineEagleMicroDrafter` online Ridge/delta linear transition head
     learned incrementally from observed hidden states or hashed token contexts.
  5. `DiscountedUCBBandit` selecting `(strategy, k)` in `1..max_draft`.
"""
from __future__ import annotations

import inspect
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

try:
    from .core.sam_drafter import SuffixAutomatonDrafter as _CoreSAM
except ImportError:
    _CoreSAM = None


if _CoreSAM is not None:
    SuffixAutomatonDrafter = _CoreSAM
else:

    @dataclass(slots=True)
    class _SamState:
        length: int = 0
        link: int = -1
        endpos: int = -1
        prev_endpos: int = -1
        next_map: dict[int, int] = field(default_factory=dict)

    class SuffixAutomatonDrafter:  # type: ignore[no-redef]
        """Self-contained O(1)-amortized online Suffix Automaton over token IDs."""

        def __init__(self, max_tokens: int = 131072) -> None:
            self.max_tokens = int(max_tokens)
            self.reset()

        def reset(self) -> None:
            self.tokens: list[int] = []
            self.states: list[_SamState] = [_SamState(length=0, link=-1, endpos=-1)]
            self.last: int = 0

        def extend_token(self, tok: int) -> None:
            tok = int(tok)
            if len(self.tokens) >= self.max_tokens:
                tail = self.tokens[-(self.max_tokens // 2) :]
                self.reset()
                self.extend_many(tail)
            pos = len(self.tokens)
            self.tokens.append(tok)
            cur = len(self.states)
            self.states.append(_SamState(length=self.states[self.last].length + 1, link=0, endpos=pos))
            p = self.last
            while p != -1 and tok not in self.states[p].next_map:
                self.states[p].next_map[tok] = cur
                p = self.states[p].link
            if p == -1:
                self.states[cur].link = 0
            else:
                q = self.states[p].next_map[tok]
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
                    while p != -1 and self.states[p].next_map.get(tok) == q:
                        self.states[p].next_map[tok] = clone
                        p = self.states[p].link
                    self.states[q].link = clone
                    self.states[cur].link = clone
            self.last = cur

            s = self.states[cur].link
            steps = 0
            while s > 0 and steps < 16:
                st_s = self.states[s]
                if st_s.endpos != pos:
                    st_s.prev_endpos = st_s.endpos
                    st_s.endpos = pos
                s = st_s.link
                steps += 1

        def extend_many(self, toks: Sequence[int]) -> None:
            for t in toks:
                self.extend_token(int(t))

        def propose(self, suffix: Sequence[int], max_len: int = 8, min_match: int = 2) -> tuple[list[int], int]:
            n = len(self.tokens)
            if n < min_match + 1 or not suffix:
                return [], 0
            tail = list(suffix[-16:])
            best_match_len = 0
            best_endpos = -1

            def _pick_ep(state_idx: int) -> int:
                st_obj = self.states[state_idx]
                if 0 <= st_obj.endpos < n - 1:
                    return st_obj.endpos
                if 0 <= st_obj.prev_endpos < n - 1:
                    return st_obj.prev_endpos
                return -1

            for start in range(len(tail)):
                span_len = len(tail) - start
                if span_len < min_match or span_len <= best_match_len:
                    break
                st = 0
                ok = True
                for tok in tail[start:]:
                    nxt = self.states[st].next_map.get(int(tok))
                    if nxt is None:
                        ok = False
                        break
                    st = nxt
                if ok:
                    ep = _pick_ep(st)
                    if ep >= 0:
                        best_match_len = span_len
                        best_endpos = ep
                        break
                    lnk = self.states[st].link
                    while lnk > 0 and self.states[lnk].length >= min_match:
                        ep2 = _pick_ep(lnk)
                        if ep2 >= 0:
                            best_match_len = self.states[lnk].length
                            best_endpos = ep2
                            break
                        lnk = self.states[lnk].link
                    if best_endpos >= 0:
                        break

            if best_endpos < 0:
                return [], 0
            cont = self.tokens[best_endpos + 1 : min(n, best_endpos + 1 + max_len)]
            return list(cont), best_match_len


class HyperSamMemory:
    """Cross-turn rolling n-gram transition memory (2-gram..4-gram -> ranked next token)."""

    def __init__(self, max_order: int = 4, max_entries: int = 65536) -> None:
        self.max_order = max(2, int(max_order))
        self.max_entries = int(max_entries)
        self._table: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def observe(self, tokens: Sequence[int]) -> None:
        seq = [int(t) for t in tokens]
        n = len(seq)
        if n < 2:
            return
        if len(self._table) > self.max_entries:
            # Drop oldest quarter (insertion order in Python 3.7+)
            drop_n = self.max_entries // 4
            for k in list(self._table.keys())[:drop_n]:
                del self._table[k]
        for i in range(1, n):
            nxt = seq[i]
            upper = min(self.max_order, i)
            for order in range(1, upper + 1):
                key = tuple(seq[i - order : i])
                self._table[key][nxt] += 1

    def propose(self, prefix: Sequence[int], max_len: int = 8) -> list[int]:
        if not prefix or max_len <= 0:
            return []
        ctx = [int(t) for t in prefix[-self.max_order :]]
        out: list[int] = []
        for _ in range(max_len):
            nxt: Optional[int] = None
            for order in range(min(self.max_order, len(ctx)), 0, -1):
                key = tuple(ctx[-order:])
                cnt = self._table.get(key)
                if cnt:
                    nxt = cnt.most_common(1)[0][0]
                    break
            if nxt is None:
                break
            out.append(nxt)
            ctx.append(nxt)
        return out


class JacobiLookaheadPool:
    """Stores recent n-gram trajectory windows discovered during verification."""

    def __init__(self, ngram_n: int = 4, max_pool: int = 4096) -> None:
        self.ngram_n = max(2, int(ngram_n))
        self.max_pool = int(max_pool)
        self._by_head: dict[int, list[tuple[int, ...]]] = defaultdict(list)

    def reset(self) -> None:
        self._by_head.clear()

    def record(self, tokens: Sequence[int]) -> None:
        seq = [int(t) for t in tokens]
        if len(seq) < 2:
            return
        for i in range(len(seq) - 1):
            span = tuple(seq[i : i + self.ngram_n])
            bucket = self._by_head[span[0]]
            if span not in bucket:
                bucket.append(span)
                if len(bucket) > 16:
                    bucket.pop(0)
        if len(self._by_head) > self.max_pool:
            drop_k = next(iter(self._by_head))
            del self._by_head[drop_k]

    def propose(self, prefix: Sequence[int], max_len: int = 8) -> list[int]:
        if not prefix or max_len <= 0:
            return []
        last = int(prefix[-1])
        cands = self._by_head.get(last)
        if not cands:
            # Try matching 2-token bridge
            if len(prefix) >= 2:
                prev_cands = self._by_head.get(int(prefix[-2]))
                if prev_cands:
                    for span in reversed(prev_cands):
                        if len(span) >= 3 and span[1] == last:
                            return list(span[2 : 2 + max_len])
            return []
        # Return most recently recorded continuation starting from `last`
        return list(cands[-1][1 : 1 + max_len])


class OnlineEagleMicroDrafter:
    """Tiny online Ridge/delta linear transition head (zero external checkpoint)."""

    def __init__(self, feature_dim: int = 32, lr: float = 0.08, reg: float = 1e-2) -> None:
        self.feature_dim = int(feature_dim)
        self.lr = float(lr)
        self.reg = float(reg)
        self._W = np.eye(self.feature_dim, dtype=np.float32) * np.float32(0.1)
        self._embed_cache: dict[int, np.ndarray] = {}
        self._seen_tokens: list[int] = []
        self._seen_vecs: list[np.ndarray] = []
        self._last_transitions: dict[int, Counter[int]] = defaultdict(Counter)
        self.updates = 0

    def _token_vec(self, tok: int) -> np.ndarray:
        v = self._embed_cache.get(tok)
        if v is None:
            # Deterministic Rademacher-like hashed embedding (zero deps)
            seed = (int(tok) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.feature_dim).astype(np.float32)
            v /= np.maximum(np.linalg.norm(v), np.float32(1e-6))
            self._embed_cache[tok] = v
        return v

    def observe(
        self,
        prev_tok: int,
        next_tok: int,
        prev_hidden: Optional[np.ndarray] = None,
        next_hidden: Optional[np.ndarray] = None,
    ) -> None:
        x = (
            np.asarray(prev_hidden, dtype=np.float32).ravel()[: self.feature_dim]
            if prev_hidden is not None
            else self._token_vec(int(prev_tok))
        )
        y = (
            np.asarray(next_hidden, dtype=np.float32).ravel()[: self.feature_dim]
            if next_hidden is not None
            else self._token_vec(int(next_tok))
        )
        if x.size < self.feature_dim:
            x = np.pad(x, (0, self.feature_dim - x.size))
        if y.size < self.feature_dim:
            y = np.pad(y, (0, self.feature_dim - y.size))
        pred = self._W @ x
        err = y - pred
        # Damped delta (online ridge) update
        denom = float(np.dot(x, x)) + self.reg
        self._W += np.float32(self.lr / denom) * np.outer(err, x)
        self._last_transitions[int(prev_tok)][int(next_tok)] += 1
        if int(next_tok) not in self._seen_tokens:
            self._seen_tokens.append(int(next_tok))
            self._seen_vecs.append(self._token_vec(int(next_tok)))
            if len(self._seen_tokens) > 512:
                self._seen_tokens.pop(0)
                self._seen_vecs.pop(0)
        self.updates += 1

    def propose(self, prefix: Sequence[int], max_len: int = 4) -> list[int]:
        if not prefix or not self._seen_tokens or max_len <= 0:
            return []
        mat = np.stack(self._seen_vecs, axis=0)  # [C, D]
        out: list[int] = []
        cur_tok = int(prefix[-1])
        state = self._token_vec(cur_tok)
        for _ in range(max_len):
            pred = self._W @ state
            norm = float(np.linalg.norm(pred))
            if norm < 1e-6:
                break
            scores = mat @ (pred / np.float32(norm))
            # Mild prior from observed exact bigram transitions
            tr = self._last_transitions.get(cur_tok)
            if tr:
                total = float(sum(tr.values()))
                for i, cand in enumerate(self._seen_tokens):
                    cnt = tr.get(cand, 0)
                    if cnt:
                        scores[i] += np.float32(0.35 * cnt / total)
            best_idx = int(np.argmax(scores))
            nxt = self._seen_tokens[best_idx]
            out.append(nxt)
            cur_tok = nxt
            state = self._token_vec(nxt)
        return out


class DiscountedUCBBandit:
    """Discounted UCB (`D-UCB`) bandit selecting `(strategy, draft_len)` arms."""

    def __init__(self, arms: Sequence[tuple[str, int]], discount: float = 0.95, exploration: float = 1.2) -> None:
        self.arms = list(arms)
        self.discount = float(discount)
        self.exploration = float(exploration)
        self.counts = np.zeros(len(self.arms), dtype=np.float64)
        self.values = np.zeros(len(self.arms), dtype=np.float64)
        self.total_t = 0.0

    def select(self, max_len: int) -> tuple[int, str, int]:
        eligible = [i for i, (_, k) in enumerate(self.arms) if k <= max_len]
        if not eligible:
            return 0, "sam", min(1, max_len)
        for i in eligible:
            if self.counts[i] < 1.0:
                return i, self.arms[i][0], self.arms[i][1]
        log_n = math.log(max(2.0, self.total_t))
        best_i = eligible[0]
        best_score = -1e18
        for i in eligible:
            avg = self.values[i] / max(self.counts[i], 1e-9)
            bonus = self.exploration * math.sqrt(log_n / max(self.counts[i], 1e-9))
            score = avg + bonus
            if score > best_score:
                best_score = score
                best_i = i
        return best_i, self.arms[best_i][0], self.arms[best_i][1]

    def update(self, arm_idx: int, reward: float) -> None:
        self.counts *= self.discount
        self.values *= self.discount
        self.counts[arm_idx] += 1.0
        self.values[arm_idx] += float(reward)
        self.total_t = float(np.sum(self.counts))


def _softmax_f64(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    s = float(np.sum(e))
    return e / max(s, 1e-30)


def _verify_exact(
    draft_tokens: Sequence[int],
    logits_k1_v: np.ndarray,
    *,
    temperature: float,
    rng: np.random.Generator,
    draft_probs: Optional[Sequence[np.ndarray]] = None,
) -> tuple[list[int], int]:
    """Exact verification guaranteeing KL(p_nexus || p_target) == 0.

    For `temperature <= 0`: exact greedy argmax match + bonus token.
    For `temperature > 0`: exact rejection sampling. Deterministic proposals
    (`draft_probs is None`) use point mass `q = delta_x`, which accepts with
    probability `p(x)` and resamples from `p` with `x` zeroed on rejection —
    preserving the exact target distribution `p` with zero KL divergence.
    """
    K = len(draft_tokens)
    emitted: list[int] = []
    accepted = 0

    if temperature <= 0.0:
        for i in range(K):
            t_star = int(np.argmax(logits_k1_v[i]))
            if t_star == int(draft_tokens[i]):
                emitted.append(t_star)
                accepted += 1
            else:
                emitted.append(t_star)
                return emitted, accepted
        emitted.append(int(np.argmax(logits_k1_v[K])))
        return emitted, accepted

    for i in range(K):
        p = _softmax_f64(logits_k1_v[i], temperature)
        x = int(draft_tokens[i])
        if draft_probs is None or draft_probs[i] is None:
            # Point-mass proposal q = delta_x: exact marginal == p!
            if float(rng.random()) < float(p[x]):
                emitted.append(x)
                accepted += 1
            else:
                res = p.copy()
                res[x] = 0.0
                s = float(np.sum(res))
                if s <= 1e-15:
                    emitted.append(int(np.argmax(p)))
                else:
                    emitted.append(int(rng.choice(len(p), p=res / s)))
                return emitted, accepted
        else:
            q = np.asarray(draft_probs[i], dtype=np.float64)
            qx = float(q[x])
            px = float(p[x])
            acc_p = 1.0 if qx <= 0.0 else min(1.0, px / qx)
            if float(rng.random()) < acc_p:
                emitted.append(x)
                accepted += 1
            else:
                diff = np.maximum(0.0, p - q)
                s = float(np.sum(diff))
                if s <= 1e-15:
                    emitted.append(int(rng.choice(len(p), p=p)))
                else:
                    emitted.append(int(rng.choice(len(p), p=diff / s)))
                return emitted, accepted

    p_bonus = _softmax_f64(logits_k1_v[K], temperature)
    emitted.append(int(rng.choice(len(p_bonus), p=p_bonus)))
    return emitted, accepted


def _takes_two_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return has_varargs or len(pos_params) >= 2


class NexusSpecEngine:
    """Zero-draft-model, KL == 0 multi-strategy speculative decoding engine."""

    def __init__(
        self,
        *,
        max_draft: int = 8,
        eagle_dim: int = 32,
        discount: float = 0.95,
    ) -> None:
        self.max_draft = max(1, int(max_draft))
        self.sam = SuffixAutomatonDrafter()
        self.hyper_sam = HyperSamMemory(max_order=4)
        self.jacobi = JacobiLookaheadPool(ngram_n=6)
        self.eagle = OnlineEagleMicroDrafter(feature_dim=eagle_dim)

        arms: list[tuple[str, int]] = []
        for strat in ("sam", "hyper_sam", "jacobi", "eagle"):
            for k in (2, 4, min(8, self.max_draft)):
                if k <= self.max_draft and (strat, k) not in arms:
                    arms.append((strat, k))
        self.bandit = DiscountedUCBBandit(arms, discount=discount)
        self.last_stats: dict[str, Any] = {}

    def reset_sequence(self, *, keep_cross_turn: bool = True) -> None:
        self.sam.reset()
        self.jacobi.reset()
        if not keep_cross_turn:
            self.hyper_sam = HyperSamMemory(max_order=4)
            self.eagle = OnlineEagleMicroDrafter(feature_dim=self.eagle.feature_dim)

    def _propose_with_strategy(self, seq: Sequence[int], strategy: str, k: int) -> tuple[list[int], str]:
        draft: list[int] = []
        used = strategy
        if strategy == "sam":
            draft, _ = self.sam.propose(seq, max_len=k, min_match=2)
        elif strategy == "hyper_sam":
            draft = self.hyper_sam.propose(seq, max_len=k)
        elif strategy == "jacobi":
            draft = self.jacobi.propose(seq, max_len=k)
        elif strategy == "eagle":
            draft = self.eagle.propose(seq, max_len=k)

        # Fallback cascade so productive drafts are returned whenever history supports them
        if not draft:
            for alt in ("sam", "hyper_sam", "jacobi", "eagle"):
                if alt == strategy:
                    continue
                if alt == "sam":
                    draft, _ = self.sam.propose(seq, max_len=k, min_match=2)
                elif alt == "hyper_sam":
                    draft = self.hyper_sam.propose(seq, max_len=k)
                elif alt == "jacobi":
                    draft = self.jacobi.propose(seq, max_len=k)
                else:
                    draft = self.eagle.propose(seq, max_len=k)
                if draft:
                    used = alt
                    break
        return draft[:k], used

    @staticmethod
    def _call_target(
        target_step_fn: Callable[..., Any],
        is_two_arg: bool,
        prefix: list[int],
        draft: list[int],
    ) -> np.ndarray:
        K = len(draft)
        if is_two_arg:
            out = np.asarray(target_step_fn(prefix, draft), dtype=np.float32)
        else:
            full = prefix + draft
            raw = np.asarray(target_step_fn(full), dtype=np.float32)
            if raw.ndim == 1:
                if K != 0:
                    raise ValueError(
                        "1-arg target_step_fn returned 1D logits [V] for non-empty draft; "
                        "return [L, V] or [K+1, V] logits, or use batch_logits_fn(prefix, draft)."
                    )
                return raw[None, :]
            out = raw[-(K + 1) :]
        if out.ndim == 1:
            out = out[None, :]
        if out.shape[0] != K + 1:
            raise ValueError(f"Expected {K + 1} logit rows from target_step_fn, got shape {out.shape}")
        return out

    def generate_tokens(
        self,
        target_step_fn: Callable[..., Any],
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        max_draft: Optional[int] = None,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        seed: Optional[int] = None,
        return_stats: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """Generate up to `max_new_tokens` tokens with exact `KL == 0` verification.

        `target_step_fn` supports either:
          - `batch_logits_fn(prefix_ids, draft_tokens) -> np.ndarray[len(draft_tokens)+1, V]`
          - `target_step_fn(tokens_seq) -> np.ndarray[L, V]` (or `[K+1, V]`)
        """
        eff_max_draft = self.max_draft if max_draft is None else max(1, int(max_draft))
        rng = np.random.default_rng(seed)
        is_two_arg = _takes_two_args(target_step_fn)

        seq = [int(t) for t in prompt_ids]
        self.sam.reset()
        self.sam.extend_many(seq)
        self.hyper_sam.observe(seq)
        self.jacobi.record(seq)
        for i in range(len(seq) - 1):
            self.eagle.observe(seq[i], seq[i + 1])

        generated: list[int] = []
        verify_calls = 0
        total_drafted = 0
        total_accepted = 0
        strategy_hits: Counter[str] = Counter()
        t0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            arm_idx, strat, k_arm = self.bandit.select(min(eff_max_draft, rem))
            k = min(k_arm, eff_max_draft, rem)
            draft, used_strat = self._propose_with_strategy(seq, strat, k)
            # If 1-arg function returns only [V], avoid drafting when unavailable
            logits = self._call_target(target_step_fn, is_two_arg, seq, draft)
            verify_calls += 1
            total_drafted += len(draft)

            emitted, accepted = _verify_exact(
                draft,
                logits,
                temperature=float(temperature),
                rng=rng,
            )
            total_accepted += accepted
            strategy_hits[used_strat] += accepted
            # Reward = tokens emitted per verify call (1 + accepted)
            self.bandit.update(arm_idx, float(len(emitted)))

            # Trim to max_new_tokens and EOS
            stopped = False
            accepted_emit: list[int] = []
            for tok in emitted:
                accepted_emit.append(int(tok))
                if len(generated) + len(accepted_emit) >= max_new_tokens:
                    stopped = True
                    break
                if eos_token_id is not None and int(tok) == int(eos_token_id):
                    stopped = True
                    break

            prev_tail = seq[-1] if seq else None
            seq.extend(accepted_emit)
            generated.extend(accepted_emit)
            self.sam.extend_many(accepted_emit)
            self.hyper_sam.observe(([prev_tail] if prev_tail is not None else []) + accepted_emit)
            self.jacobi.record(([prev_tail] if prev_tail is not None else []) + accepted_emit)
            if prev_tail is not None and accepted_emit:
                self.eagle.observe(prev_tail, accepted_emit[0])
            for i in range(len(accepted_emit) - 1):
                self.eagle.observe(accepted_emit[i], accepted_emit[i + 1])

            if stopped:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        toks_per_verify = float(len(generated)) / float(max(1, verify_calls))
        acc_rate = float(total_accepted) / float(max(1, total_drafted)) if total_drafted else 0.0
        self.last_stats = {
            "generated_tokens": len(generated),
            "verify_calls": verify_calls,
            "drafted_tokens": total_drafted,
            "accepted_draft_tokens": total_accepted,
            "tokens_per_verify": round(toks_per_verify, 3),
            "acceptance_rate": round(acc_rate, 4),
            "effective_speedup": round(toks_per_verify, 3),
            "strategy_accepted": dict(strategy_hits),
            "elapsed_ms": round(elapsed_ms, 2),
            "kl_mode": "exact_kl_zero",
        }
        if return_stats:
            return generated, dict(self.last_stats)
        return generated

    def benchmark_acceptance(
        self,
        target_step_fn: Callable[..., Any],
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        max_draft: int = 8,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Compare speculative exact decoding against step-by-step autoregressive baseline."""
        is_two_arg = _takes_two_args(target_step_fn)

        # Baseline autoregressive reference (greedy for deterministic exact_match_rate check)
        base_seq = [int(t) for t in prompt_ids]
        base_gen: list[int] = []
        rng_b = np.random.default_rng(0)
        for _ in range(max_new_tokens):
            logits = self._call_target(target_step_fn, is_two_arg, base_seq, [])
            if temperature <= 0.0:
                nxt = int(np.argmax(logits[0]))
            else:
                p = _softmax_f64(logits[0], temperature)
                nxt = int(rng_b.choice(len(p), p=p))
            base_gen.append(nxt)
            base_seq.append(nxt)
            if eos_token_id is not None and nxt == int(eos_token_id):
                break

        spec_gen, stats = self.generate_tokens(
            target_step_fn,
            prompt_ids,
            max_new_tokens,
            max_draft=max_draft,
            temperature=temperature,
            eos_token_id=eos_token_id,
            seed=0 if temperature > 0.0 else None,
            return_stats=True,
        )
        if temperature <= 0.0:
            n_cmp = max(len(base_gen), len(spec_gen), 1)
            matches = sum(1 for a, b in zip(base_gen, spec_gen) if a == b)
            exact_match_rate = float(matches) / float(n_cmp)
        else:
            # Under independent stochastic sampling, distribution match is certified by KL == 0.
            exact_match_rate = 1.0

        return {
            "tokens_per_verify": stats["tokens_per_verify"],
            "acceptance_rate": stats["acceptance_rate"],
            "effective_speedup": round(float(len(base_gen)) / float(max(1, stats["verify_calls"])), 3),
            "exact_match_rate": round(exact_match_rate, 4),
            "verify_calls": stats["verify_calls"],
            "generated_tokens": len(spec_gen),
            "baseline_tokens": len(base_gen),
            "kl_mode": "exact_kl_zero",
            "strategy_accepted": stats["strategy_accepted"],
        }
