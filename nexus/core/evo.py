"""NEXUS-EVO: Online Self-Evolving Speculative Engine & Plugin Registry (KL == 0).

Components:
  1. HyperSamMemory          : Cross-session Suffix Automaton + persistent 2/3-gram table.
  2. OnlineEagleMicroDrafter : Lightweight (<1% model size) NumPy/BLAS residual hidden-state
                               predictor that self-distills online from exact verifier outputs.
  3. Ucb1DraftBandit         : Discounted-UCB (D-UCB) bandit selector over pluggable drafters.
  4. NexusInfinityRegistry   : 4-axis extension registry (codecs, drafters, certifiers, backends).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .sam_drafter import SuffixAutomatonDrafter


# ---------------------------------------------------------------------------
# 1. Persistent Cross-Session Hyper-SAM
# ---------------------------------------------------------------------------
class HyperSamMemory:
    """Zero-FLOP cross-session memory combining exact SAM + persistent n-gram continuations."""

    def __init__(self, persist_path: str | None = None, max_ngrams: int = 65536) -> None:
        self.persist_path = persist_path
        self.max_ngrams = int(max_ngrams)
        self.live_sam = SuffixAutomatonDrafter()
        self.ngram2: dict[tuple[int, int], dict[int, int]] = {}
        self.ngram3: dict[tuple[int, int, int], dict[int, int]] = {}
        # O(1) cached (best_tok, best_cnt, total_cnt) summaries
        self._ngram2_best: dict[tuple[int, int], tuple[int, int, int]] = {}
        self._ngram3_best: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        self._native_ngram_synced: bool = True
        if persist_path and os.path.exists(persist_path):
            self.load(persist_path)

    def reset_session(self) -> None:
        """Reset per-prompt live SAM while preserving cross-session persistent n-grams."""
        self.live_sam.reset()

    def _bump_ngram(
        self,
        table: dict[Any, dict[int, int]],
        best_cache: dict[Any, tuple[int, int, int]],
        key: Any,
        ti: int,
    ) -> None:
        d = table.get(key)
        if d is None:
            table[key] = {ti: 1}
            best_cache[key] = (ti, 1, 1)
            return
        new_c = d.get(ti, 0) + 1
        d[ti] = new_c
        prev = best_cache.get(key)
        if prev is None:
            bt, bc = max(d.items(), key=lambda kv: kv[1])
            best_cache[key] = (int(bt), int(bc), int(sum(d.values())))
        else:
            bt, bc, tot = prev
            if new_c > bc or (new_c == bc and ti < bt):
                best_cache[key] = (ti, new_c, tot + 1)
            else:
                best_cache[key] = (bt, bc, tot + 1)

    def top_ngram3(self, key: tuple[int, int, int]) -> tuple[int, int, int] | None:
        cached = self._ngram3_best.get(key)
        if cached is not None:
            return cached
        d = self.ngram3.get(key)
        if not d:
            return None
        bt, bc = max(d.items(), key=lambda kv: kv[1])
        rec = (int(bt), int(bc), int(sum(d.values())))
        self._ngram3_best[key] = rec
        return rec

    def top_ngram2(self, key: tuple[int, int]) -> tuple[int, int, int] | None:
        cached = self._ngram2_best.get(key)
        if cached is not None:
            return cached
        d = self.ngram2.get(key)
        if not d:
            return None
        bt, bc = max(d.items(), key=lambda kv: kv[1])
        rec = (int(bt), int(bc), int(sum(d.values())))
        self._ngram2_best[key] = rec
        return rec

    def observe_tokens(self, tokens: list[int], *, update_persistent: bool = True) -> None:
        if not tokens:
            return
        ints = [int(t) for t in tokens]
        if update_persistent:
            using_nat = bool(self.live_sam.using_native)
            if using_nat:
                self.live_sam.ngram_record(ints)
            if not using_nat or self.persist_path is not None or not self._native_ngram_synced:
                prev = list(self.live_sam.tail3)
                for ti in ints:
                    if len(prev) >= 2:
                        self._bump_ngram(self.ngram2, self._ngram2_best, (prev[-2], prev[-1]), ti)
                        if len(prev) >= 3:
                            self._bump_ngram(self.ngram3, self._ngram3_best, (prev[-3], prev[-2], prev[-1]), ti)
                    prev.append(ti)
                    if len(prev) > 3:
                        del prev[:-3]
        self.live_sam.extend_many(ints)

    def propose_chain(
        self, seq: list[int], max_len: int = 8, *, skip_live_sam: bool = False
    ) -> tuple[list[int], str]:
        """Propose zero-FLOP continuation from live SAM first, falling back to persistent memory."""
        if not skip_live_sam:
            cand, mlen = self.live_sam.propose(seq, max_len=max_len, min_match=2)
            if len(cand) >= 2:
                return cand, f"live_sam(L={mlen})"

        if len(seq) < 2:
            return [], "none"
        out: list[int] = []
        ctx = list(seq[-3:])
        for _ in range(max_len):
            nxt = None
            if len(ctx) >= 3:
                top3 = self.top_ngram3((ctx[-3], ctx[-2], ctx[-1]))
                if top3 is not None:
                    best_t, best_c, tot = top3
                    if best_c >= 2 and (best_c / tot) >= 0.55:
                        nxt = best_t
            if nxt is None and len(ctx) >= 2:
                top2 = self.top_ngram2((ctx[-2], ctx[-1]))
                if top2 is not None:
                    best_t, best_c, tot = top2
                    if best_c >= 3 and (best_c / tot) >= 0.65:
                        nxt = best_t
            if nxt is None:
                break
            out.append(nxt)
            ctx.append(nxt)
        return out, ("persistent_ngram" if out else "none")

    def save(self, path: str | os.PathLike[str] | None = None) -> None:
        raw_p = path or self.persist_path
        if not raw_p:
            return
        p = os.fspath(raw_p)
        parent = os.path.dirname(p)
        if parent:
            os.makedirs(parent, exist_ok=True)
        data = {
            "ngram2": {f"{a},{b}": v for (a, b), v in list(self.ngram2.items())[: self.max_ngrams]},
            "ngram3": {f"{a},{b},{c}": v for (a, b, c), v in list(self.ngram3.items())[: self.max_ngrams]},
        }
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(data, fp)
        os.replace(tmp, p)

    def _sync_native_ngrams(self) -> bool:
        if not self.live_sam.using_native or not self.live_sam.native_handle:
            return False
        from .. import native_ffi as _ffi

        fn_load = getattr(_ffi, "spec_ngram_load_kv", None)
        if not callable(fn_load):
            return False
        ok = True
        for key_len, tbl in ((2, self.ngram2), (3, self.ngram3)):
            if not tbl:
                continue
            keys_list: list[int] = []
            vals_list: list[int] = []
            cnts_list: list[int] = []
            for k_tup, d in tbl.items():
                for tk, cnt in d.items():
                    c_i = int(cnt)
                    if c_i <= 0:
                        continue
                    keys_list.extend(int(x) for x in k_tup)
                    vals_list.append(int(tk))
                    cnts_list.append(c_i)
            if vals_list:
                rc = int(fn_load(self.live_sam.native_handle, keys_list, key_len, vals_list, cnts_list))
                if rc != 0:
                    ok = False
        self._native_ngram_synced = ok
        return ok

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        self._native_ngram_synced = False
        for ks, v in data.get("ngram2", {}).items():
            a, b = (int(x) for x in ks.split(","))
            d2 = {int(tk): int(c) for tk, c in v.items()}
            self.ngram2[(a, b)] = d2
            if d2:
                bt, bc = max(d2.items(), key=lambda kv: kv[1])
                self._ngram2_best[(a, b)] = (int(bt), int(bc), int(sum(d2.values())))
        for ks, v in data.get("ngram3", {}).items():
            a, b, c = (int(x) for x in ks.split(","))
            d3 = {int(tk): int(c) for tk, c in v.items()}
            self.ngram3[(a, b, c)] = d3
            if d3:
                bt, bc = max(d3.items(), key=lambda kv: kv[1])
                self._ngram3_best[(a, b, c)] = (int(bt), int(bc), int(sum(d3.values())))
        self._sync_native_ngrams()


# ---------------------------------------------------------------------------
# 2. Online Self-Distilling Micro-Drafter (Pure NumPy/BLAS)
# ---------------------------------------------------------------------------
class OnlineEagleMicroDrafter:
    """Lightweight online self-evolving residual hidden-state & token drafter."""

    def __init__(
        self,
        hidden_dim: int,
        embed_lookup_fn: Callable[[int], np.ndarray],
        *,
        bottleneck_rank: int = 128,
        lr: float = 0.015,
        l2_anchor: float = 1e-4,
        seed: int = 2026,
    ) -> None:
        self.H = int(hidden_dim)
        self.R = int(bottleneck_rank)
        self.lr = float(lr)
        self.l2_anchor = float(l2_anchor)
        self.embed_lookup = embed_lookup_fn

        rng = np.random.default_rng(seed)
        scale = 0.02 / math.sqrt(max(1, self.H))
        self.W_h = rng.normal(0.0, scale, size=(self.H, self.R)).astype(np.float32)
        self.W_e = rng.normal(0.0, scale, size=(self.H, self.R)).astype(np.float32)
        self.W_out = np.zeros((self.R, self.H), dtype=np.float32)

        self.max_shortlist = 4096
        self.tok_to_slot: dict[int, int] = {}
        self.slot_to_tok: list[int] = []
        # Pre-allocate classifier shortlist buffers to eliminate O(V^2 H) vstack copies.
        self._W_cls_buf = np.zeros((self.max_shortlist, self.H), dtype=np.float32)
        self._b_cls_buf = np.zeros((self.max_shortlist,), dtype=np.float32)
        self.W_cls = self._W_cls_buf[:0]
        self.b_cls = self._b_cls_buf[:0]

        self.online_updates: int = 0
        self.loss_ema: float = 0.0
        self.hit_ema: float = 0.0
        self._replay: list[tuple[np.ndarray, int, np.ndarray | None, int]] = []
        self._replay_max: int = 512
        self._replay_rng = np.random.default_rng(seed + 17)
        self.W_h_anchor = self.W_h.copy()
        self.W_e_anchor = self.W_e.copy()
        self.W_out_anchor = self.W_out.copy()

    def param_bytes(self) -> int:
        return int(self.W_h.nbytes + self.W_e.nbytes + self.W_out.nbytes + self.W_cls.nbytes + self.b_cls.nbytes)

    def _norm(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return (v / (n + 1e-6)).astype(np.float32, copy=False)

    def _ensure_token_slot(self, tok_id: int) -> int:
        slot = self.tok_to_slot.get(tok_id)
        if slot is not None:
            return slot
        if len(self.slot_to_tok) >= self.max_shortlist:
            return -1
        slot = len(self.slot_to_tok)
        self.tok_to_slot[tok_id] = slot
        self.slot_to_tok.append(tok_id)
        row_init = self._norm(self.embed_lookup(tok_id)) * 1.5
        self._W_cls_buf[slot] = row_init
        self._b_cls_buf[slot] = np.float32(0.0)
        n_slots = slot + 1
        self.W_cls = self._W_cls_buf[:n_slots]
        self.b_cls = self._b_cls_buf[:n_slots]
        return slot

    def predict_next(
        self, h_curr: np.ndarray, tok_curr: int, *, topk: int = 2
    ) -> tuple[np.ndarray, list[tuple[int, float]]]:
        """Predict next hidden state h_next_hat and top-k (token_id, prob)."""
        hn = self._norm(h_curr)
        en = self._norm(self.embed_lookup(tok_curr))
        pre = hn @ self.W_h + en @ self.W_e
        sig = 1.0 / (1.0 + np.exp(-np.clip(pre, -20.0, 20.0)))
        act = pre * sig
        h_next = self._norm(hn + act @ self.W_out)

        if self.W_cls.shape[0] == 0:
            return h_next, []
        logits = self.W_cls @ h_next + self.b_cls
        z = logits - float(np.max(logits))
        ex = np.exp(z)
        probs = ex / float(np.sum(ex) + 1e-12)
        k = min(topk, probs.size)
        top_slots = np.argpartition(probs, -k)[-k:]
        top_slots = top_slots[np.argsort(probs[top_slots])[::-1]]
        return h_next, [(self.slot_to_tok[int(s)], float(probs[int(s)])) for s in top_slots]

    def draft_chain(
        self, h_start: np.ndarray, last_tok: int, k_steps: int = 6, min_conf: float = 0.25
    ) -> list[tuple[int, float]]:
        """Autoregressively roll out K micro-draft tokens."""
        out: list[tuple[int, float]] = []
        h = h_start
        tok = last_tok
        for _ in range(k_steps):
            h_nxt, top = self.predict_next(h, tok, topk=1)
            if not top or top[0][1] < min_conf:
                break
            tok, prob = top[0]
            out.append((tok, prob))
            h = h_nxt
        return out

    def _apply_one_sgd(
        self,
        h_curr: np.ndarray,
        tok_curr: int,
        h_next_exact: np.ndarray | None,
        exact_next_tok: int,
        *,
        lr_scale: float = 1.0,
    ) -> tuple[float, float]:
        slot = self._ensure_token_slot(int(exact_next_tok))
        if slot < 0:
            return 0.0, 0.0

        hn = self._norm(h_curr)
        en = self._norm(self.embed_lookup(int(tok_curr)))
        pre = hn @ self.W_h + en @ self.W_e
        sig = 1.0 / (1.0 + np.exp(-np.clip(pre, -20.0, 20.0)))
        act = pre * sig
        dsilu = sig * (1.0 + pre * (1.0 - sig))

        h_raw = hn + act @ self.W_out
        h_norm_val = float(np.linalg.norm(h_raw)) + 1e-6
        h_pred = h_raw / h_norm_val

        logits = self.W_cls @ h_pred + self.b_cls
        z = logits - float(np.max(logits))
        ex = np.exp(z)
        probs = ex / float(np.sum(ex) + 1e-12)
        pred_top1 = int(np.argmax(probs))
        hit = 1.0 if pred_top1 == slot else 0.0
        loss_ce = -math.log(max(float(probs[slot]), 1e-9))

        dlogits = probs.astype(np.float32)
        dlogits[slot] -= 1.0
        w_rej = 2.0 if hit < 0.5 else 0.5
        dlogits *= w_rej

        grad_h_pred = dlogits @ self.W_cls
        if h_next_exact is not None:
            ht = self._norm(h_next_exact)
            grad_h_pred = grad_h_pred + 0.5 * (h_pred - ht)

        step_lr = self.lr * lr_scale
        lr_cls = step_lr * 2.5
        self.W_cls -= lr_cls * (np.outer(dlogits, h_pred) + self.l2_anchor * self.W_cls)
        self.b_cls -= lr_cls * dlogits

        grad_h_raw = np.clip(grad_h_pred / h_norm_val, -1.0, 1.0)
        grad_W_out = np.outer(act, grad_h_raw)
        grad_act = grad_h_raw @ self.W_out.T
        grad_pre = grad_act * dsilu

        mu = self.l2_anchor * 5.0
        self.W_out -= step_lr * (grad_W_out + mu * (self.W_out - self.W_out_anchor))
        self.W_h -= step_lr * (np.outer(hn, grad_pre) + mu * (self.W_h - self.W_h_anchor))
        self.W_e -= step_lr * (np.outer(en, grad_pre) + mu * (self.W_e - self.W_e_anchor))
        return loss_ce, hit

    def online_distill_step(
        self,
        h_curr: np.ndarray,
        tok_curr: int,
        h_next_exact: np.ndarray | None,
        exact_next_tok: int,
    ) -> dict[str, float]:
        """Online rejection-focused distillation + experience replay + EMA anchor."""
        loss_ce, hit = self._apply_one_sgd(h_curr, tok_curr, h_next_exact, exact_next_tok, lr_scale=1.0)

        if len(self._replay) >= 8:
            ri = int(self._replay_rng.integers(0, len(self._replay)))
            rh, rt, rhn, rnt = self._replay[ri]
            self._apply_one_sgd(rh, rt, rhn, rnt, lr_scale=0.5)

        item = (
            h_curr.copy(),
            int(tok_curr),
            (h_next_exact.copy() if h_next_exact is not None else None),
            int(exact_next_tok),
        )
        if len(self._replay) < self._replay_max:
            self._replay.append(item)
        else:
            idx_rep = int(self._replay_rng.integers(0, self._replay_max))
            self._replay[idx_rep] = item

        beta = 0.005
        self.W_out_anchor += beta * (self.W_out - self.W_out_anchor)
        self.W_h_anchor += beta * (self.W_h - self.W_h_anchor)
        self.W_e_anchor += beta * (self.W_e - self.W_e_anchor)

        self.online_updates += 1
        self.loss_ema = loss_ce if self.online_updates == 1 else (0.9 * self.loss_ema + 0.1 * loss_ce)
        self.hit_ema = hit if self.online_updates == 1 else (0.9 * self.hit_ema + 0.1 * hit)
        return {"updated": 1.0, "loss_ce": loss_ce, "hit": hit}


# ---------------------------------------------------------------------------
# 3. Discounted-UCB1 Multi-Armed Bandit Drafter Selector
# ---------------------------------------------------------------------------
@dataclass
class _BanditArm:
    name: str
    pulls: int = 0
    total_reward: float = 0.0
    total_accepted: int = 0
    total_drafted: int = 0
    total_ms: float = 0.0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / max(1, self.pulls)


class Ucb1DraftBandit:
    """Discounted-UCB (D-UCB) non-stationary bandit selector over pluggable drafters."""

    def __init__(self, arm_names: list[str], c_explore: float = 0.7, gamma: float = 0.985) -> None:
        self.arms: dict[str, _BanditArm] = {n: _BanditArm(name=n) for n in arm_names}
        self.c_explore = float(c_explore)
        self.gamma = float(gamma)
        self.disc_n: dict[str, float] = {n: 0.0 for n in arm_names}
        self.disc_r: dict[str, float] = {n: 0.0 for n in arm_names}
        self.total_pulls: int = 0

    def register_arm(self, name: str) -> None:
        if name not in self.arms:
            self.arms[name] = _BanditArm(name=name)
            self.disc_n[name] = 0.0
            self.disc_r[name] = 0.0

    def select(self, available: list[str] | None = None) -> str:
        cands = [self.arms[n] for n in (available or list(self.arms.keys())) if n in self.arms]
        for arm in cands:
            if arm.pulls == 0:
                return arm.name
        tot_dn = max(2.0, sum(self.disc_n[a.name] for a in cands))
        log_t = math.log(tot_dn)
        best = max(
            cands,
            key=lambda a: (self.disc_r[a.name] / max(1e-6, self.disc_n[a.name]))
            + self.c_explore * math.sqrt(log_t / max(1e-6, self.disc_n[a.name])),
        )
        return best.name

    def update(self, name: str, *, accepted: int, drafted: int, draft_ms: float) -> None:
        for k in self.disc_n:
            self.disc_n[k] *= self.gamma
            self.disc_r[k] *= self.gamma
        arm = self.arms[name]
        reward = float(accepted + 1) / (1.0 + max(0.0, draft_ms) / 20.0)
        arm.pulls += 1
        arm.total_reward += reward
        arm.total_accepted += int(accepted)
        arm.total_drafted += int(drafted)
        arm.total_ms += float(draft_ms)
        self.disc_n[name] += 1.0
        self.disc_r[name] += reward
        self.total_pulls += 1

    def summary(self) -> dict[str, Any]:
        return {
            name: {
                "pulls": a.pulls,
                "mean_reward": round(a.mean_reward, 3),
                "accepted": a.total_accepted,
                "drafted": a.total_drafted,
                "alpha": round(a.total_accepted / max(1, a.total_drafted), 4),
                "avg_ms": round(a.total_ms / max(1, a.pulls), 3),
            }
            for name, a in self.arms.items()
        }


# ---------------------------------------------------------------------------
# 4. Pluggable 4-Axis Extension Registry
# ---------------------------------------------------------------------------
class NexusInfinityRegistry:
    """Versioned plugin registry allowing unbounded upgrades along 4 orthogonal axes."""

    def __init__(self) -> None:
        self.codecs: dict[str, Any] = {}
        self.drafters: dict[str, Any] = {}
        self.certifiers: dict[str, Any] = {}
        self.backends: dict[str, Any] = {}

    def register_codec(self, name: str, impl: Any) -> None:
        self.codecs[name] = impl

    def register_drafter(self, name: str, impl: Any) -> None:
        self.drafters[name] = impl

    def register_certifier(self, name: str, impl: Any) -> None:
        self.certifiers[name] = impl

    def register_backend(self, name: str, impl: Any) -> None:
        self.backends[name] = impl

    def manifest(self) -> dict[str, list[str]]:
        return {
            "codecs": sorted(self.codecs.keys()),
            "drafters": sorted(self.drafters.keys()),
            "certifiers": sorted(self.certifiers.keys()),
            "backends": sorted(self.backends.keys()),
        }


__all__ = [
    "HyperSamMemory",
    "NexusInfinityRegistry",
    "OnlineEagleMicroDrafter",
    "Ucb1DraftBandit",
]
