"""Zero-draft-model KL == 0 speculative linear & tree engine for NEXUS v28.0.

Composes canonical primitives from `nexus.core`:
  - `SuffixAutomatonDrafter` (`nexus.core.sam_drafter`)
  - `HyperSamMemory`, `OnlineEagleMicroDrafter`, `Ucb1DraftBandit` (`nexus.core.evo`)
  - `SpecTree`, `verify_linear_exact`, `verify_tree_exact`,
    `compact_kv_indices`, `optimal_draft_horizon_dense` (`nexus.core.verify`)
  - `CoalesceCandidate`, `coalesce_moe_tree` (`nexus.core.spectral`)
  - `moe_spec_gate` (`nexus.core.planner`)

Adds:
  - `JacobiLookaheadPool` trajectory cache
  - Live break-even `ema_t_m1`/`ema_t_ver` 4%-hysteresis gate (adaptive cooldown
    `24` if `alpha < 0.45` else `12`)
  - `synced_pos` lazy draft-KV sync tracker
  - True multi-branch `generate_tree(...)` with exact KV compaction.
"""
from __future__ import annotations

import inspect
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import native_ffi as _ffi
from .core.evo import HyperSamMemory, OnlineEagleMicroDrafter, Ucb1DraftBandit
from .core.ngram_k4v import NgramMapK4VDrafter
from .core.planner import moe_spec_gate
from .core.sam_drafter import SuffixAutomatonDrafter
from .core.spec_router import AdaptiveSpecRouter, HwTier, ModelArchClass, SpecStrategy
from .core.spectral import CoalesceCandidate, coalesce_moe_tree
from .core.ssm_spec import SsmSpecStateManager
from .core.verify import (
    SpecTree,
    compact_kv_indices,
    optimal_draft_horizon_dense,
    spec_tree_from_c_buf,
    verify_linear_exact as _core_verify_linear_exact,
    verify_tree_exact,
    verify_tree_exact_v2,
)

# Backward-compatible alias for canonical D-UCB bandit.
DiscountedUCBBandit = Ucb1DraftBandit


class JacobiLookaheadPool:
    """Stores recent n-gram trajectory windows with O(1) dict lookup."""

    def __init__(self, ngram_n: int = 6, max_pool: int = 4096) -> None:
        self.ngram_n = max(2, int(ngram_n))
        self.max_pool = int(max_pool)
        self._by_1: dict[int, tuple[int, ...]] = {}
        self._by_2: dict[tuple[int, int], tuple[int, ...]] = {}
        self._by_3: dict[tuple[int, int, int], tuple[int, ...]] = {}

    def reset(self) -> None:
        self._by_1.clear()
        self._by_2.clear()
        self._by_3.clear()

    @staticmethod
    def _put(table: dict[Any, tuple[int, ...]], key: Any, cont: tuple[int, ...], max_pool: int) -> None:
        if not cont:
            return
        prev = table.get(key)
        if prev is None or len(cont) >= 4 or len(cont) >= len(prev):
            if prev is not None:
                del table[key]
            table[key] = cont
            if len(table) > max_pool:
                del table[next(iter(table))]

    def record(self, tokens: Sequence[int], *, max_window: int = 4096) -> None:
        n_tok = len(tokens)
        if n_tok < 2:
            return
        if max_window > 0 and n_tok > max_window:
            seq = [int(t) for t in tokens[-max_window:]]
        else:
            seq = [int(t) for t in tokens]
        seq_len = len(seq)
        n_win = self.ngram_n
        max_pool = self.max_pool
        by_1 = self._by_1
        by_2 = self._by_2
        by_3 = self._by_3
        put = self._put
        for i in range(seq_len - 1):
            span = tuple(seq[i : i + n_win])
            slen = len(span)
            put(by_1, span[0], span[1:], max_pool)
            if slen >= 3:
                put(by_2, (span[0], span[1]), span[2:], max_pool)
                if slen >= 4:
                    put(by_3, (span[0], span[1], span[2]), span[3:], max_pool)

    def propose(self, prefix: Sequence[int], max_len: int = 8) -> list[int]:
        if not prefix or max_len <= 0:
            return []
        last = int(prefix[-1])
        if len(prefix) >= 3:
            c3 = self._by_3.get((int(prefix[-3]), int(prefix[-2]), last))
            if c3:
                return list(c3[:max_len])
        if len(prefix) >= 2:
            c2 = self._by_2.get((int(prefix[-2]), last))
            if c2:
                return list(c2[:max_len])
        c1 = self._by_1.get(last)
        if c1:
            return list(c1[:max_len])
        return []


def _make_hashed_embed_fn(dim: int) -> Callable[[int], np.ndarray]:
    cache: dict[int, np.ndarray] = {}

    def _lookup(tok: int) -> np.ndarray:
        ti = int(tok)
        v = cache.get(ti)
        if v is None:
            seed = (ti * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(dim).astype(np.float32)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                v /= np.float32(n)
            if len(cache) < 8192:
                cache[ti] = v
        return v

    return _lookup


def _softmax_f64(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return e / max(float(np.sum(e)), 1e-30)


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


def _point_mass_probs(tokens: Sequence[int], vocab_size: int) -> list[np.ndarray]:
    """Build exact point-mass proposal distributions `q = delta_x` for KL == 0 verification."""
    out: list[np.ndarray] = []
    for tok in tokens:
        q = np.zeros(vocab_size, dtype=np.float64)
        q[int(tok)] = 1.0
        out.append(q)
    return out


def verify_linear_exact(
    draft_tokens: Sequence[int],
    draft_probs_list: Sequence[np.ndarray] | None,
    target_logits: np.ndarray,
    *,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], int]:
    """Verify K drafted tokens against target logits [K+1, V] with KL == 0.

    Adds an O(1)-RAM point-mass fast branch when `temperature > 0` and
    `draft_probs_list is None` (q = delta_x: accept prob p[x], residual = p
    with p[x] zeroed and renormalized) to avoid allocating K dense float64[V] arrays.
    """
    if temperature <= 0.0 or draft_probs_list is not None:
        return _core_verify_linear_exact(
            draft_tokens,
            draft_probs_list,
            target_logits,
            temperature=temperature,
            rng=rng,
        )

    k_len = len(draft_tokens)
    if target_logits.shape[0] != k_len + 1:
        raise ValueError(f"Expected target_logits shape[0]=={k_len + 1}, got {target_logits.shape[0]}")
    if rng is None:
        rng = np.random.default_rng()

    emitted: list[int] = []
    accepted = 0
    for i in range(k_len):
        p = _softmax_f64(target_logits[i], temperature)
        x = int(draft_tokens[i])
        px = float(p[x])
        if float(rng.random()) < px:
            emitted.append(x)
            accepted += 1
        else:
            p[x] = 0.0
            rem = float(np.sum(p))
            if rem <= 1e-15:
                next_tok = x
            else:
                p /= rem
                next_tok = int(rng.choice(len(p), p=p))
            emitted.append(next_tok)
            return emitted, accepted

    p_bonus = _softmax_f64(target_logits[k_len], temperature)
    emitted.append(int(rng.choice(len(p_bonus), p=p_bonus)))
    return emitted, accepted


def verify_linear_exact_torch(
    draft_tokens: Sequence[int],
    target_logits: Any,
    *,
    temperature: float = 0.0,
    generator: Any = None,
) -> tuple[list[int], int]:
    """Device-native exact KL == 0 verifier on CUDA/ROCm/MPS/CPU torch tensors.

    Avoids pulling `[K+1, V]` logits over PCIe to CPU NumPy and avoids `float64`
    on Apple MPS devices (uses single-pass `float32` softmax on MPS).
    """
    import torch

    k_len = len(draft_tokens)
    if target_logits.shape[0] != k_len + 1:
        raise ValueError(f"Expected target_logits shape[0]=={k_len + 1}, got {target_logits.shape[0]}")

    dev = target_logits.device
    if temperature <= 0.0:
        preds = torch.argmax(target_logits, dim=-1).tolist()
        if k_len == 0:
            return [int(preds[0])], 0
        for i in range(k_len):
            if int(preds[i]) != int(draft_tokens[i]):
                return [int(x) for x in preds[: i + 1]], i
        return [int(x) for x in preds], k_len

    inv_t = 1.0 / max(float(temperature), 1e-6)
    work_dtype = torch.float32 if dev.type == "mps" else torch.float64
    emitted: list[int] = []
    accepted = 0
    for i in range(k_len):
        z = target_logits[i].to(work_dtype) * inv_t
        z = z - z.max()
        p = torch.exp(z.clamp_min(-80.0))
        p = p / p.sum().clamp_min(1e-30)
        x = int(draft_tokens[i])
        px = float(p[x].item())
        u = float(torch.rand((), device=dev, generator=generator).item())
        if u < px:
            emitted.append(x)
            accepted += 1
        else:
            p[x] = 0.0
            rem = float(p.sum().item())
            if rem <= 1e-15:
                emitted.append(x)
            else:
                p = p / rem
                nxt = int(torch.multinomial(p.to(torch.float32), num_samples=1, generator=generator).item())
                emitted.append(nxt)
            return emitted, accepted

    zb = target_logits[k_len].to(work_dtype) * inv_t
    zb = zb - zb.max()
    pb = torch.exp(zb.clamp_min(-80.0))
    pb = pb / pb.sum().clamp_min(1e-30)
    emitted.append(int(torch.multinomial(pb.to(torch.float32), num_samples=1, generator=generator).item()))
    return emitted, accepted


class NexusSpecEngine:
    """Zero-draft-model, KL == 0 multi-strategy speculative linear & tree engine."""

    def __init__(
        self,
        *,
        max_draft: int = 8,
        eagle_dim: int = 32,
        discount: float = 0.95,
        embed_lookup_fn: Optional[Callable[[int], np.ndarray]] = None,
        persist_path: Optional[str] = None,
        adaptive_horizon: bool = True,
        enable_eagle: Optional[bool] = None,
        has_recurrent_state: bool = False,
        ssm_state_bytes: int = 0,
        max_ssm_copy_bytes: int = 1024 * 1024,
        big_little_heterogeneous: bool = False,
        auto_calibrate_m1: Optional[bool] = None,
        self_drafter: Any = None,
        ssm_manager: Optional[SsmSpecStateManager] = None,
        enable_ngram_k4v: bool = True,
        ngram_k4v_slots: int = 4096,
        hw_tier: int = int(HwTier.AUTO),
        arch_class: Optional[int] = None,
    ) -> None:
        self.max_draft = max(1, int(max_draft))
        self.eagle_dim = int(eagle_dim)
        self.adaptive_horizon = bool(adaptive_horizon)
        self.enable_eagle = (embed_lookup_fn is not None) if enable_eagle is None else bool(enable_eagle)
        self.has_recurrent_state = bool(has_recurrent_state)
        self.ssm_state_bytes = max(0, int(ssm_state_bytes))
        self.max_ssm_copy_bytes = max(0, int(max_ssm_copy_bytes))
        self.big_little_heterogeneous = bool(big_little_heterogeneous)
        self.auto_calibrate_m1 = auto_calibrate_m1
        self.self_drafter = self_drafter
        self.ssm_manager = ssm_manager
        self._embed_lookup = embed_lookup_fn or _make_hashed_embed_fn(self.eagle_dim)
        self.hyper_sam = HyperSamMemory(persist_path=persist_path)
        self.sam = self.hyper_sam.live_sam
        self.ngram_k4v: Optional[NgramMapK4VDrafter] = (
            NgramMapK4VDrafter(num_slots=int(ngram_k4v_slots)) if enable_ngram_k4v else None
        )
        if arch_class is not None:
            eff_arch_class = int(arch_class)
        elif self.has_recurrent_state and self.ssm_manager is not None:
            eff_arch_class = int(ModelArchClass.HYBRID_SSM_REVERSIBLE)
        elif self.has_recurrent_state or self.ssm_state_bytes > self.max_ssm_copy_bytes:
            eff_arch_class = int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK)
        else:
            eff_arch_class = int(ModelArchClass.DENSE)
        self.spec_router = AdaptiveSpecRouter(
            hw_tier=int(hw_tier),
            arch_class=eff_arch_class,
            has_mtp_or_self_drafter=(self_drafter is not None),
            ssm_state_bytes=self.ssm_state_bytes,
            max_draft_k=self.max_draft,
        )
        self.jacobi = JacobiLookaheadPool(ngram_n=max(12, self.max_draft + 4))
        self.eagle = OnlineEagleMicroDrafter(
            hidden_dim=self.eagle_dim,
            embed_lookup_fn=self._embed_lookup,
            bottleneck_rank=min(32, max(8, self.eagle_dim)),
        )
        self.bandit = Ucb1DraftBandit(
            arm_names=["sam", "hyper_sam", "jacobi", "eagle"],
            c_explore=0.7,
            gamma=float(discount),
        )
        self._last_hidden: Optional[np.ndarray] = None

        # Live break-even 4%-hysteresis gate state
        self.ema_t_m1: float = 0.0
        self.ema_t_ver: float = 0.0
        self.ema_t_draft: float = 0.0
        self.ema_emit: float = 1.0
        self.ema_alpha: float = 0.5
        self.spec_paused: bool = False
        self.cooldown_left: int = 0
        self.pause_events: int = 0
        self._pause_backoff_level: int = 0
        self._spec_verify_calls: int = 0

        # Lazy draft-KV sync tracker
        self.synced_pos: int = 0
        self.last_stats: dict[str, Any] = {}
        cbuf_cls = getattr(_ffi, "NexusSpecTreeBufC", None)
        self._spec_cbuf = cbuf_cls() if cbuf_cls is not None else None

    def sync_draft_pos(self, pos: int) -> None:
        """Record latest verified KV position synced to the draft state."""
        self.synced_pos = max(0, int(pos))

    def reset_sequence(self, *, keep_cross_turn: bool = True) -> None:
        self.jacobi.reset()
        self.hyper_sam.reset_session()
        if self.sam is not self.hyper_sam.live_sam:
            self.sam.reset()
        if self.ngram_k4v is not None:
            self.ngram_k4v.reset(clear_table=not keep_cross_turn)
        self._last_hidden = None
        self.synced_pos = 0
        if not keep_cross_turn:
            self.hyper_sam = HyperSamMemory()
            self.sam = self.hyper_sam.live_sam
            self.eagle = OnlineEagleMicroDrafter(
                hidden_dim=self.eagle_dim,
                embed_lookup_fn=self._embed_lookup,
                bottleneck_rank=min(32, max(8, self.eagle_dim)),
            )
            self.spec_router.reset(keep_calibration=False)
            self.ema_t_m1 = 0.0
            self.ema_t_ver = 0.0
            self.ema_t_draft = 0.0
            self.ema_emit = 1.0
            self.ema_alpha = 0.5
            self.spec_paused = False
            self.cooldown_left = 0
            self._pause_backoff_level = 0
            self._spec_verify_calls = 0

    def _observe_hidden_transitions(self, prev_tok: Optional[int], tokens: Sequence[int]) -> None:
        if not tokens:
            return
        cur_prev = prev_tok
        for tok in tokens:
            ti = int(tok)
            h_cur = self._embed_lookup(ti)
            if cur_prev is not None:
                h_prev = self._last_hidden if self._last_hidden is not None else self._embed_lookup(cur_prev)
                self.eagle.online_distill_step(h_prev, cur_prev, h_cur, ti)
            self._last_hidden = h_cur
            cur_prev = ti

    def _eagle_ready(self) -> bool:
        return self.enable_eagle and self.eagle.online_updates >= 16 and self.eagle.hit_ema >= 0.25

    def _propose_with_strategy(self, seq: Sequence[int], strategy: str, k: int) -> tuple[list[int], str]:
        seq_tail = list(seq[-16:])

        def _run(name: str) -> list[int]:
            if name == "sam":
                cand, _ = self.sam.propose(seq_tail, max_len=k, min_match=2)
                if not cand:
                    cand, _ = self.sam.propose(seq_tail, max_len=k, min_match=1)
                return cand
            if name == "hyper_sam":
                cand, _ = self.hyper_sam.propose_chain(seq_tail, max_len=k)
                return cand
            if name == "jacobi":
                return self.jacobi.propose(seq_tail, max_len=k)
            if name == "ngram_k4v" and self.ngram_k4v is not None:
                return self.ngram_k4v.propose(seq_tail, max_len=k)
            if name == "eagle" and seq_tail and self._eagle_ready():
                h_start = self._last_hidden if self._last_hidden is not None else self._embed_lookup(int(seq_tail[-1]))
                pairs = self.eagle.draft_chain(h_start, int(seq_tail[-1]), k_steps=k, min_conf=0.20)
                return [tok for tok, _ in pairs]
            return []

        draft = _run(strategy)
        used = strategy
        if not draft:
            for alt in ("sam", "ngram_k4v", "hyper_sam", "jacobi", "eagle"):
                if alt == strategy:
                    continue
                draft = _run(alt)
                if draft:
                    used = alt
                    break
        return draft[:k], used

    def _has_sam_cycle_conflict(self, seq_tail: Sequence[int], cand: Sequence[int], period: int) -> bool:
        """Check one full cycle of ngram3 transitions for strict majority conflict (O(1) cached lookup)."""
        if not cand or period <= 0 or not self.hyper_sam.ngram3:
            return False
        top3_fn = self.hyper_sam.top_ngram3
        check_len = min(max(int(period), 3), len(cand))
        ctx = list(seq_tail[-3:])
        for i in range(check_len):
            tok = int(cand[i])
            if len(ctx) >= 3:
                top3 = top3_fn((int(ctx[-3]), int(ctx[-2]), int(ctx[-1])))
                if top3 is not None:
                    best_t, best_c, tot = top3
                    if best_t != tok and best_c >= 2 and (best_c / tot) >= 0.65:
                        return True
            ctx.append(tok)
        return False

    def _validate_sam_continuation(self, seq_tail: Sequence[int], cand: list[int], max_len: int) -> list[int]:
        """Validate copied SAM tokens against strictly dominant hyper_sam ngram3 counts (KL == 0)."""
        if not cand or max_len <= 0 or not self.hyper_sam.ngram3:
            return cand[:max_len]
        top3_fn = self.hyper_sam.top_ngram3
        top2_fn = self.hyper_sam.top_ngram2
        ctx = list(seq_tail[-16:])
        out: list[int] = []
        cur_cand = cand
        i = 0
        while i < len(cur_cand) and len(out) < max_len:
            tok = int(cur_cand[i])
            if len(ctx) >= 3:
                top3 = top3_fn((int(ctx[-3]), int(ctx[-2]), int(ctx[-1])))
                if top3 is not None:
                    best_t, best_c, tot = top3
                    if best_t != tok and best_c >= 2 and (best_c / tot) >= 0.65:
                        tok = int(best_t)
                        out.append(tok)
                        ctx.append(tok)
                        rem_len = max_len - len(out)
                        if rem_len > 0:
                            re_tail = ctx[-16:]
                            re_cand, re_mlen = self.sam.propose(re_tail, max_len=rem_len, min_match=2)
                            ext: list[int]
                            if re_cand and re_mlen >= 2:
                                ext = list(re_cand[:rem_len])
                            else:
                                h_cand, _ = self.hyper_sam.propose_chain(
                                    re_tail,
                                    max_len=rem_len,
                                    skip_live_sam=True,
                                )
                                ext = list(h_cand[:rem_len]) if h_cand else []
                            if len(ext) < rem_len:
                                has_ngram2 = bool(getattr(self.hyper_sam, "ngram2", None))
                                sim_ctx = re_tail + ext
                                while len(ext) < rem_len:
                                    nxt_tok: Optional[int] = None
                                    if len(sim_ctx) >= 3:
                                        nt3 = top3_fn((int(sim_ctx[-3]), int(sim_ctx[-2]), int(sim_ctx[-1])))
                                        if nt3 is not None:
                                            bt3, bc3, tot3 = nt3
                                            if bc3 >= 1 and (bc3 / max(1, tot3)) >= 0.5:
                                                nxt_tok = int(bt3)
                                    if nxt_tok is None and has_ngram2 and len(sim_ctx) >= 2:
                                        nt2 = top2_fn((int(sim_ctx[-2]), int(sim_ctx[-1])))
                                        if nt2 is not None:
                                            bt2, bc2, tot2 = nt2
                                            if bc2 >= 1 and (bc2 / max(1, tot2)) >= 0.5:
                                                nxt_tok = int(bt2)
                                    if nxt_tok is None:
                                        s_len = len(sim_ctx)
                                        max_p = min(s_len // 2, 16)
                                        for p in range(1, max_p + 1):
                                            if p == 1:
                                                if s_len >= 3 and sim_ctx[-1] == sim_ctx[-2] == sim_ctx[-3]:
                                                    nxt_tok = int(sim_ctx[-1])
                                                    break
                                            elif sim_ctx[s_len - p :] == sim_ctx[s_len - 2 * p : s_len - p]:
                                                nxt_tok = int(sim_ctx[s_len - p])
                                                break
                                    if nxt_tok is None:
                                        break
                                    ext.append(nxt_tok)
                                    sim_ctx.append(nxt_tok)
                            if ext:
                                cur_cand = ext
                                i = 0
                                continue
                        i += 1
                        continue
            out.append(tok)
            ctx.append(tok)
            i += 1
        return out

    def _update_breakeven_gate(
        self,
        *,
        draft_len: int,
        emitted_len: int,
        accepted_len: int,
        verify_ms: float,
        draft_ms: float = 0.0,
        verify_calls: Optional[int] = None,
    ) -> None:
        decay = 0.75
        if draft_len == 0:
            self.ema_t_m1 = verify_ms if self.ema_t_m1 <= 0.0 else (decay * self.ema_t_m1 + (1.0 - decay) * verify_ms)
            if self.spec_paused and self.cooldown_left > 0:
                self.cooldown_left -= 1
                if self.cooldown_left == 0:
                    self.spec_paused = False
            return

        self._spec_verify_calls += 1
        step_alpha = float(accepted_len) / float(max(1, draft_len))
        self.ema_alpha = decay * self.ema_alpha + (1.0 - decay) * step_alpha
        self.ema_emit = decay * self.ema_emit + (1.0 - decay) * float(emitted_len)
        self.ema_t_ver = verify_ms if self.ema_t_ver <= 0.0 else (decay * self.ema_t_ver + (1.0 - decay) * verify_ms)
        if draft_ms > 0.0:
            self.ema_t_draft = (
                draft_ms if self.ema_t_draft <= 0.0 else (decay * self.ema_t_draft + (1.0 - decay) * draft_ms)
            )

        if self.ema_t_m1 > 0.0:
            cost_per_tok = (self.ema_t_ver + self.ema_t_draft) / max(1.0, self.ema_emit)
            vc = self._spec_verify_calls if verify_calls is None else int(verify_calls)
            if (
                not self.spec_paused
                and cost_per_tok > self.ema_t_m1 * 1.04
                and (self.ema_alpha < 0.35 or vc >= 4)
            ):
                self.spec_paused = True
                backoff_steps = (24, 64, 256)
                lvl = min(self._pause_backoff_level, len(backoff_steps) - 1)
                self.cooldown_left = backoff_steps[lvl]
                self._pause_backoff_level = min(self._pause_backoff_level + 1, len(backoff_steps) - 1)
                self.pause_events += 1
            elif self.spec_paused and cost_per_tok <= self.ema_t_m1 * 0.96:
                self.spec_paused = False
                self.cooldown_left = 0
                self._pause_backoff_level = 0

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

    def _build_spec_tree_buf(
        self,
        seq: Sequence[int],
        *,
        max_nodes: int = 12,
        max_depth: int = 6,
        hot_experts: Optional[set[int]] = None,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
        cyclic_jump_nodes: Optional[int] = None,
        cyclic_jump_depth: Optional[int] = None,
        head_topk_ids: Optional[Sequence[int] | np.ndarray] = None,
        head_topk_probs: Optional[Sequence[float] | np.ndarray] = None,
    ) -> tuple[Any | None, SpecTree | None]:
        """Build a native `NexusSpecTreeBufC` when eligible (zero SpecTree round-trip), else Python `SpecTree`."""
        root_tok = int(seq[-1]) if seq else 0
        budget = min(max(2, int(max_nodes)), 63)
        depth_lim = max(1, int(max_depth))

        if (
            hot_experts is None
            and not self._eagle_ready()
            and self.sam is self.hyper_sam.live_sam
            and self.sam.using_native
            and getattr(self.hyper_sam, "_native_ngram_synced", False)
            and bool(getattr(_ffi, "native_available", False))
        ):
            fn_bt = getattr(_ffi, "spec_build_tree", None)
            sam_h = self.sam.native_handle
            if callable(fn_bt) and sam_h:
                cbuf = fn_bt(
                    sam_h,
                    root_tok,
                    suffix=None,
                    is_live_tail=True,
                    max_nodes=budget,
                    max_depth=depth_lim,
                    cyclic_jump_nodes=int(cyclic_jump_nodes or 0),
                    cyclic_jump_depth=int(cyclic_jump_depth or 0),
                    head_topk_ids=head_topk_ids,
                    head_topk_probs=head_topk_probs,
                    out_buf=self._spec_cbuf,
                )
                if cbuf is not None and int(cbuf.num_nodes) >= 1:
                    return cbuf, None
        return None, self._build_spec_tree_py(
            seq,
            max_nodes=budget,
            max_depth=depth_lim,
            hot_experts=hot_experts,
            expert_predictor_fn=expert_predictor_fn,
            cyclic_jump_nodes=cyclic_jump_nodes,
            cyclic_jump_depth=cyclic_jump_depth,
            head_topk_ids=head_topk_ids,
            head_topk_probs=head_topk_probs,
        )

    def _build_spec_tree(
        self,
        seq: Sequence[int],
        *,
        max_nodes: int = 12,
        max_depth: int = 6,
        hot_experts: Optional[set[int]] = None,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
        cyclic_jump_nodes: Optional[int] = None,
        cyclic_jump_depth: Optional[int] = None,
        head_topk_ids: Optional[Sequence[int] | np.ndarray] = None,
        head_topk_probs: Optional[Sequence[float] | np.ndarray] = None,
    ) -> SpecTree:
        """Build a topological multi-branch `SpecTree` across all zero-checkpoint drafters."""
        cbuf, tree = self._build_spec_tree_buf(
            seq,
            max_nodes=max_nodes,
            max_depth=max_depth,
            hot_experts=hot_experts,
            expert_predictor_fn=expert_predictor_fn,
            cyclic_jump_nodes=cyclic_jump_nodes,
            cyclic_jump_depth=cyclic_jump_depth,
            head_topk_ids=head_topk_ids,
            head_topk_probs=head_topk_probs,
        )
        if cbuf is not None:
            return spec_tree_from_c_buf(cbuf)
        assert tree is not None
        return tree

    def _build_spec_tree_py(
        self,
        seq: Sequence[int],
        *,
        max_nodes: int = 12,
        max_depth: int = 6,
        hot_experts: Optional[set[int]] = None,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
        cyclic_jump_nodes: Optional[int] = None,
        cyclic_jump_depth: Optional[int] = None,
        head_topk_ids: Optional[Sequence[int] | np.ndarray] = None,
        head_topk_probs: Optional[Sequence[float] | np.ndarray] = None,
    ) -> SpecTree:
        """Pure-Python fallback multi-branch `SpecTree` builder."""
        root_tok = int(seq[-1]) if seq else 0
        budget = min(max(2, int(max_nodes)), 63)
        depth_lim = max(1, int(max_depth))
        tree = SpecTree.create(root_tok)

        seq_tail = list(seq[-16:])
        probe_len = (
            max(depth_lim, min(62, int(cyclic_jump_depth)))
            if cyclic_jump_depth is not None
            else depth_lim
        )
        sam_raw, sam_mlen, sam_period = self.sam.propose_with_period(
            None, max_len=probe_len, min_match=2, is_live_tail=True
        )
        sam_cycle_clean = (
            sam_period > 0
            and sam_mlen >= 2 * sam_period
            and bool(sam_raw)
            and not self._has_sam_cycle_conflict(seq_tail, sam_raw, sam_period)
        )
        if sam_cycle_clean and cyclic_jump_depth is not None and cyclic_jump_depth > depth_lim:
            depth_lim = min(62, int(cyclic_jump_depth))
            jump_budget = int(cyclic_jump_nodes) if cyclic_jump_nodes is not None else (depth_lim + 1)
            budget = min(63, max(budget, jump_budget))
        elif len(sam_raw) > depth_lim:
            sam_raw = sam_raw[:depth_lim]
        if not sam_raw:
            sam_raw, sam_mlen, sam_period = self.sam.propose_with_period(
                None, max_len=depth_lim, min_match=1, is_live_tail=True
            )
            sam_cycle_clean = False
        if sam_cycle_clean:
            sam_cand = sam_raw[:depth_lim]
            sam_modified = False
        else:
            sam_cand = self._validate_sam_continuation(seq_tail, sam_raw, depth_lim) if sam_raw else []
            sam_modified = sam_cand != sam_raw

        # Only short-circuit linearly when the single chain fills budget or verifies a conflict-free cycle.
        chain_cap = min(depth_lim, budget - 1)
        if (
            hot_experts is None
            and not sam_modified
            and sam_mlen >= 3
            and len(sam_cand) >= chain_cap
            and ((1 + chain_cap) >= budget or sam_cycle_clean)
        ):
            parent = 0
            for tok in sam_cand[:chain_cap]:
                parent = tree.add_child(parent, int(tok), is_sam=True)
            return tree

        hsam_cand, _ = self.hyper_sam.propose_chain(
            seq_tail,
            max_len=depth_lim,
            skip_live_sam=(self.sam is self.hyper_sam.live_sam),
        )
        k4v_cand = self.ngram_k4v.propose(seq_tail, max_len=depth_lim) if self.ngram_k4v is not None else []
        jac_cand = self.jacobi.propose(seq_tail, max_len=depth_lim)
        eagle_cand: list[int] = []
        eagle_alt_cand: list[int] = []
        if self._eagle_ready():
            h_start = self._last_hidden if self._last_hidden is not None else self._embed_lookup(root_tok)
            h_nxt, top2 = self.eagle.predict_next(h_start, root_tok, topk=2)
            if top2 and top2[0][1] >= 0.20:
                eagle_pairs = self.eagle.draft_chain(h_nxt, top2[0][0], k_steps=max(0, min(4, depth_lim) - 1), min_conf=0.20)
                eagle_cand = [top2[0][0], *(tok for tok, _ in eagle_pairs)]
                if len(top2) >= 2 and top2[1][1] >= 0.15:
                    alt_pairs = self.eagle.draft_chain(h_nxt, top2[1][0], k_steps=max(0, min(3, depth_lim) - 1), min_conf=0.20)
                    eagle_alt_cand = [top2[1][0], *(tok for tok, _ in alt_pairs)]

        # Insert branches sharing common prefixes cleanly in topological order.
        branches: list[tuple[list[int], bool, float]] = [(sam_cand, True, 0.88)]
        if sam_modified and sam_raw:
            branches.append((sam_raw, True, 0.68))
        branches.extend([
            (k4v_cand, True, 0.72),
            (hsam_cand, True, 0.65),
            (jac_cand, True, 0.55),
            (eagle_cand, False, 0.42),
            (eagle_alt_cand, False, 0.28),
        ])
        non_empty = [br for br in branches if br[0]]

        node_probs: list[float] = [1.0]
        child_lookup: dict[tuple[int, int], int] = {}

        for chain, is_sam, base_p in non_empty:
            parent = 0
            p_acc = 1.0
            for depth_i, tok in enumerate(chain):
                if depth_i >= depth_lim or tree.num_nodes >= budget:
                    break
                ti = int(tok)
                existing = child_lookup.get((parent, ti))
                if existing is not None:
                    parent = existing
                    p_acc = node_probs[parent]
                    continue
                nid = tree.add_child(parent, ti, is_sam=is_sam)
                child_lookup[(parent, ti)] = nid
                p_acc *= base_p
                node_probs.append(p_acc)
                parent = nid

        # EAGLE-2 style confidence-guided expansion at disagreement points using spare budget.
        if tree.num_nodes < budget and (self.hyper_sam.ngram3 or self.hyper_sam.ngram2):
            ngram3 = self.hyper_sam.ngram3
            ngram2 = self.hyper_sam.ngram2
            primary_chain = sam_cand or hsam_cand or jac_cand
            walk_ctx = list(seq_tail)
            parent = 0
            runner_ups: list[tuple[float, int, int, list[int]]] = []
            for depth_i in range(min(depth_lim, len(primary_chain) + 1)):
                if tree.num_nodes >= budget:
                    break
                seen_kids = {tree.token_ids[ch] for ch in tree.children[parent]}
                d_tbl: Optional[dict[int, int]] = None
                if len(walk_ctx) >= 3:
                    d_tbl = ngram3.get((int(walk_ctx[-3]), int(walk_ctx[-2]), int(walk_ctx[-1])))
                if not d_tbl and len(walk_ctx) >= 2:
                    d_tbl = ngram2.get((int(walk_ctx[-2]), int(walk_ctx[-1])))
                if d_tbl:
                    tot = sum(d_tbl.values())
                    if tot > 0:
                        fork_room = max(0, 4 - len(seen_kids))
                        added_here = 0
                        for alt_tok, alt_c in sorted(d_tbl.items(), key=lambda kv: kv[1], reverse=True)[:4]:
                            if added_here >= fork_room:
                                break
                            ati = int(alt_tok)
                            if ati in seen_kids:
                                continue
                            share = float(alt_c) / float(tot)
                            if alt_c >= 1:
                                runner_ups.append((node_probs[parent] * share, parent, depth_i, [ati]))
                                added_here += 1
                if depth_i >= len(primary_chain):
                    break
                nxt_tok = int(primary_chain[depth_i])
                nxt_nid = child_lookup.get((parent, nxt_tok))
                if nxt_nid is None:
                    break
                walk_ctx.append(nxt_tok)
                parent = nxt_nid

            runner_ups.sort(key=lambda item: item[0], reverse=True)
            for conf_p, br_parent, br_depth, seed_toks in runner_ups:
                if tree.num_nodes >= budget or br_depth >= depth_lim:
                    break
                if len(tree.children[br_parent]) >= 4:
                    continue
                alt_tok = seed_toks[0]
                if (br_parent, alt_tok) in child_lookup:
                    continue
                alt_nid = tree.add_child(br_parent, alt_tok, is_sam=True)
                child_lookup[(br_parent, alt_tok)] = alt_nid
                node_probs.append(conf_p)
                rem_d = depth_lim - br_depth - 1
                if rem_d > 0 and tree.num_nodes < budget:
                    # Reconstruct short prefix for extending the alternate branch.
                    prefix_rev: list[int] = [alt_tok]
                    p_walk = br_parent
                    while p_walk > 0 and len(prefix_rev) < 16:
                        prefix_rev.append(tree.token_ids[p_walk])
                        p_walk = tree.parents[p_walk]
                    ext_tail = (seq_tail + list(reversed(prefix_rev)))[-16:]
                    ext, _ = self.sam.propose(ext_tail, max_len=min(rem_d, 4), min_match=2)
                    if not ext:
                        ext, _ = self.hyper_sam.propose_chain(ext_tail, max_len=min(rem_d, 4), skip_live_sam=True)
                    cur_p = alt_nid
                    cur_prob = conf_p
                    for et in ext:
                        if tree.num_nodes >= budget:
                            break
                        eti = int(et)
                        ex_nid = child_lookup.get((cur_p, eti))
                        if ex_nid is not None:
                            cur_p = ex_nid
                            cur_prob = node_probs[cur_p]
                            continue
                        cur_nid = tree.add_child(cur_p, eti, is_sam=True)
                        child_lookup[(cur_p, eti)] = cur_nid
                        cur_prob *= 0.7
                        node_probs.append(cur_prob)
                        cur_p = cur_nid

        # Optional routing-coalesced MoE pruning of the draft tree
        if hot_experts is not None and tree.num_nodes > 2:
            cands = [
                CoalesceCandidate(
                    node_id=i,
                    parent_id=tree.parents[i],
                    path_prob=node_probs[i],
                    predicted_experts=(
                        expert_predictor_fn(i, tree.token_ids[i])
                        if expert_predictor_fn is not None
                        else frozenset()
                    ),
                )
                for i in range(tree.num_nodes)
            ]
            coal = coalesce_moe_tree(cands, hot_experts, max_nodes=budget)
            selected = set(coal["selected_node_ids"])
            if len(selected) < tree.num_nodes and 0 in selected:
                new_tree = SpecTree.create(tree.token_ids[0])
                remap: dict[int, int] = {0: 0}
                for old_id in range(1, tree.num_nodes):
                    if old_id in selected and tree.parents[old_id] in remap:
                        remap[old_id] = new_tree.add_child(
                            remap[tree.parents[old_id]],
                            tree.token_ids[old_id],
                            is_sam=tree.is_sam[old_id],
                        )
                return new_tree
        return tree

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
        keep_cross_turn: bool = True,
        adaptive_horizon: Optional[bool] = None,
        has_recurrent_state: Optional[bool] = None,
        ssm_state_bytes: Optional[int] = None,
        max_ssm_copy_bytes: Optional[int] = None,
        big_little_heterogeneous: Optional[bool] = None,
        auto_calibrate_m1: Optional[bool] = None,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """Generate up to `max_new_tokens` tokens with exact `KL == 0` linear verification."""
        eff_max_draft = self.max_draft if max_draft is None else max(1, int(max_draft))
        base_streak_cap = max(eff_max_draft, min(32, eff_max_draft * 4))
        high_streak_cap = max(eff_max_draft, min(64, eff_max_draft * 8))
        use_adaptive = self.adaptive_horizon if adaptive_horizon is None else bool(adaptive_horizon)
        eff_has_recurrent = self.has_recurrent_state if has_recurrent_state is None else bool(has_recurrent_state)
        eff_ssm_bytes = self.ssm_state_bytes if ssm_state_bytes is None else max(0, int(ssm_state_bytes))
        eff_max_ssm_bytes = self.max_ssm_copy_bytes if max_ssm_copy_bytes is None else max(0, int(max_ssm_copy_bytes))
        eff_big_little = self.big_little_heterogeneous if big_little_heterogeneous is None else bool(big_little_heterogeneous)
        raw_auto_cal = self.auto_calibrate_m1 if auto_calibrate_m1 is None else auto_calibrate_m1
        eff_auto_cal = (eff_big_little or max_new_tokens >= 128) if raw_auto_cal is None else bool(raw_auto_cal)
        bypass_reason: Optional[str] = (
            "recurrent_ssm_state"
            if ((eff_has_recurrent or eff_ssm_bytes > eff_max_ssm_bytes) and self.ssm_manager is None)
            else None
        )
        cur_cap = eff_max_draft
        accept_streak = 0
        rng = np.random.default_rng(seed)
        is_two_arg = _takes_two_args(target_step_fn)

        seq = [int(t) for t in prompt_ids]
        if not keep_cross_turn:
            self.hyper_sam = HyperSamMemory()
            self.sam = self.hyper_sam.live_sam
            self.spec_router.reset(keep_calibration=False)
        else:
            self.hyper_sam.reset_session()
            if self.sam is not self.hyper_sam.live_sam:
                self.sam.reset()
        self.hyper_sam.observe_tokens(seq)
        if self.sam is not self.hyper_sam.live_sam:
            self.sam.extend_many(seq)
        if self.ngram_k4v is not None:
            self.ngram_k4v.reset(clear_table=not keep_cross_turn)
            self.ngram_k4v.extend_batch(seq)
        self.jacobi.record(seq)
        if self.sam.using_native:
            self.sam.jacobi_record(seq, max_win=self.jacobi.ngram_n)
        self._last_hidden = None
        if seq and self.enable_eagle:
            warm = seq[-8:]
            self._observe_hidden_transitions(warm[0], warm[1:])
        self.synced_pos = len(seq)

        generated: list[int] = []
        verify_calls = 0
        total_drafted = 0
        total_accepted = 0
        strategy_hits: Counter[str] = Counter()
        t0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            arm_name = ""
            used_strat = ""
            sd_prop: Any = None
            has_quant_drafter = (
                self.self_drafter is not None
                and getattr(self.self_drafter, "strategy_name", "") == "quant_draft"
                and hasattr(self.self_drafter, "draft")
            )
            router_dec = self.spec_router.decide(rem) if (eff_auto_cal or bypass_reason is not None) else None

            if bypass_reason is not None:
                draft: list[int] = []
                used_strat = "bypass_ssm_m1"
                td_ms = 0.0
            elif eff_auto_cal and self.ema_t_m1 <= 0.0 and verify_calls == 0:
                draft = []
                used_strat = "calibrate_m1"
                td_ms = 0.0
            elif self.spec_paused:
                draft = []
                used_strat = "paused_m1"
                td_ms = 0.0
            else:
                td0 = time.perf_counter()
                if self.ema_alpha >= 0.45:
                    k = min(cur_cap, rem)
                else:
                    gamma = (
                        0.04
                        if self.ema_t_m1 <= 0.0
                        else max(0.01, (self.ema_t_ver - self.ema_t_m1) / max(self.ema_t_m1 * max(1.0, self.ema_emit), 1e-3))
                    )
                    k_opt = optimal_draft_horizon_dense(self.ema_alpha, gamma, k_max=cur_cap)
                    k = min(cur_cap, rem, max(min(cur_cap, 4), k_opt))

                seq_tail = seq[-16:]
                cyclic_jump_len = (
                    min(rem, high_streak_cap)
                    if (use_adaptive and accept_streak >= 1 and bypass_reason is None)
                    else k
                )
                k4v_fast: list[int] = []
                if (
                    router_dec is not None
                    and router_dec.strategy == SpecStrategy.NGRAM_K4V
                    and self.ngram_k4v is not None
                ):
                    k4v_fast = self.ngram_k4v.propose(seq_tail, max_len=k)
                if k4v_fast:
                    draft = k4v_fast[:k]
                    used_strat = "ngram_k4v"
                    arm_name = ""
                else:
                    sam_cand, sam_mlen, sam_period = self.sam.propose_with_period(
                        None, max_len=max(k, cyclic_jump_len), min_match=2, is_live_tail=True
                    )
                    sam_cycle_clean = (
                        sam_period > 0
                        and sam_mlen >= 2 * sam_period
                        and bool(sam_cand)
                        and not self._has_sam_cycle_conflict(seq_tail, sam_cand, sam_period)
                    )
                    if sam_cycle_clean and use_adaptive and accept_streak >= 1 and bypass_reason is None:
                        # Wave-1-verified cyclic jump: finish periodic spans in 2 verify calls total.
                        k = max(k, cyclic_jump_len)
                        sam_cand = sam_cand[:k]
                    elif sam_cycle_clean:
                        sam_cand = sam_cand[:k]
                    elif sam_cand:
                        sam_cand = self._validate_sam_continuation(seq_tail, sam_cand[:k], k)
                    if sam_mlen >= 4 and len(sam_cand) >= min(k, max(4, k // 2)):
                        draft = sam_cand[:k]
                        used_strat = "sam"
                        arm_name = "sam"
                    elif has_quant_drafter:
                        try:
                            sd_prop = self.self_drafter.draft(
                                seq, k, temperature=float(temperature), rng=rng
                            )
                            sd_toks = list(getattr(sd_prop, "tokens", ()) or ())
                            if sd_toks:
                                draft = [int(t) for t in sd_toks[:k]]
                                used_strat = "quant_draft"
                                arm_name = ""
                            else:
                                draft = []
                                used_strat = "none"
                        except Exception:
                            sd_prop = None
                            draft = []
                            used_strat = "none"
                    elif sam_mlen >= 3 and len(sam_cand) >= min(k, max(4, k // 2)):
                        draft = sam_cand[:k]
                        used_strat = "sam"
                        arm_name = "sam"
                    else:
                        cands: dict[str, list[int]] = {}
                        if sam_cand:
                            cands["sam"] = sam_cand
                        else:
                            sam_fb, _ = self.sam.propose(None, max_len=k, min_match=1, is_live_tail=True)
                            if sam_fb:
                                cands["sam"] = self._validate_sam_continuation(seq_tail, sam_fb, k)
                        hsam_cand, _ = self.hyper_sam.propose_chain(
                            seq_tail,
                            max_len=k,
                            skip_live_sam=(self.sam is self.hyper_sam.live_sam),
                        )
                        if hsam_cand:
                            cands["hyper_sam"] = hsam_cand
                        jac_cand = self.jacobi.propose(seq_tail, max_len=k)
                        if jac_cand:
                            cands["jacobi"] = jac_cand
                        k4v_cand = self.ngram_k4v.propose(seq_tail, max_len=k) if self.ngram_k4v is not None else []
                        if seq_tail and self._eagle_ready():
                            h_start = self._last_hidden if self._last_hidden is not None else self._embed_lookup(int(seq_tail[-1]))
                            pairs = self.eagle.draft_chain(h_start, int(seq_tail[-1]), k_steps=k, min_conf=0.20)
                            if pairs:
                                cands["eagle"] = [tok for tok, _ in pairs]
                        if not cands and k4v_cand:
                            arm_name = ""
                            used_strat = "ngram_k4v"
                            draft = k4v_cand[:k]
                        elif not cands and self.self_drafter is not None and hasattr(self.self_drafter, "draft"):
                            try:
                                sd_prop = self.self_drafter.draft(seq, k)
                                sd_toks = list(getattr(sd_prop, "tokens", ()) or ())
                                if sd_toks:
                                    cands["self_draft"] = [int(t) for t in sd_toks[:k]]
                            except Exception:
                                pass
                        if cands:
                            if "self_draft" in cands and len(cands) == 1:
                                arm_name = "self_draft"
                                used_strat = "self_draft"
                                draft = cands["self_draft"][:k]
                            else:
                                arm_name = self.bandit.select(available=list(cands.keys()))
                                used_strat = arm_name
                                draft = cands[arm_name][:k]
                        elif used_strat != "ngram_k4v":
                            draft = []
                            used_strat = "none"
                td_ms = (time.perf_counter() - td0) * 1e3

            tv0 = time.perf_counter()
            logits = self._call_target(target_step_fn, is_two_arg, seq, draft)
            tv_ms = (time.perf_counter() - tv0) * 1e3
            verify_calls += 1
            total_drafted += len(draft)

            if (
                used_strat == "quant_draft"
                and float(temperature) > 0.0
                and sd_prop is not None
                and draft
            ):
                sp_flags = getattr(sd_prop, "is_sparse_dist", None)
                sp_tree = getattr(sd_prop, "tree", None)
                if sp_flags is not None and sp_tree is not None and any(sp_flags):
                    emitted, acc_nodes = verify_tree_exact_v2(
                        sp_tree,
                        logits,
                        temperature=float(temperature),
                        is_sparse_dist=sp_flags,
                        draft_top_ids=getattr(sd_prop, "draft_top_ids", None),
                        draft_top_probs=getattr(sd_prop, "draft_top_probs", None),
                        rng=rng,
                    )
                    accepted = max(0, len(acc_nodes) - 1)
                else:
                    meta_sd = getattr(sd_prop, "metadata", None) or {}
                    dp_list = meta_sd.get("draft_probs_list")
                    emitted, accepted = verify_linear_exact(
                        draft,
                        dp_list,
                        logits,
                        temperature=float(temperature),
                        rng=rng,
                    )
            else:
                emitted, accepted = verify_linear_exact(
                    draft,
                    None,
                    logits,
                    temperature=float(temperature),
                    rng=rng,
                )
            total_accepted += accepted
            self._update_breakeven_gate(
                draft_len=len(draft),
                emitted_len=len(emitted),
                accepted_len=accepted,
                verify_ms=tv_ms,
                draft_ms=td_ms if used_strat == "quant_draft" else 0.0,
                verify_calls=verify_calls,
            )
            if len(draft) == 0:
                obs_strat = SpecStrategy.BYPASS
            elif used_strat == "ngram_k4v":
                obs_strat = SpecStrategy.NGRAM_K4V
            elif used_strat in ("sam", "hyper_sam", "jacobi"):
                obs_strat = SpecStrategy.SAM
            elif used_strat in ("eagle", "self_draft", "quant_draft"):
                obs_strat = SpecStrategy.SELF_SPEC_MTP_TREE
            else:
                obs_strat = SpecStrategy.SAM
            self.spec_router.observe(
                obs_strat, len(draft), accepted, len(emitted), td_ms, tv_ms, 0.0
            )
            if draft:
                strategy_hits[used_strat] += accepted
                if arm_name and arm_name in self.bandit.arms:
                    self.bandit.update(used_strat, accepted=accepted, drafted=len(draft), draft_ms=td_ms)
                if use_adaptive:
                    if accepted == len(draft):
                        accept_streak += 1
                        if bypass_reason is None and (accept_streak >= 2 or self.ema_alpha >= 0.85):
                            # Geometric progression: 8 -> 16 -> 40 -> 64 (64 tokens in 3 verify calls).
                            cur_cap = min(high_streak_cap, eff_max_draft * (1 + accept_streak * accept_streak))
                        else:
                            cur_cap = min(base_streak_cap, eff_max_draft * (1 + accept_streak))
                    else:
                        accept_streak = 0
                        cur_cap = eff_max_draft
            elif use_adaptive:
                accept_streak = 0
                cur_cap = eff_max_draft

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
            self.hyper_sam.observe_tokens(accepted_emit)
            if self.sam is not self.hyper_sam.live_sam:
                self.sam.extend_many(accepted_emit)
            if self.ngram_k4v is not None:
                self.ngram_k4v.extend_batch(accepted_emit)
            jac_slice = seq[-(len(accepted_emit) + self.jacobi.ngram_n) :]
            self.jacobi.record(jac_slice)
            if self.sam.using_native:
                self.sam.jacobi_record(jac_slice, max_win=self.jacobi.ngram_n)
            if self.enable_eagle and (used_strat == "eagle" or accepted < len(draft)):
                self._observe_hidden_transitions(prev_tail, accepted_emit)
            elif accepted_emit and self.enable_eagle:
                self._last_hidden = self._embed_lookup(accepted_emit[-1])
            self.synced_pos = len(seq)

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
            "bandit_summary": self.bandit.summary(),
            "synced_pos": self.synced_pos,
            "spec_paused": self.spec_paused,
            "cooldown_left": self.cooldown_left,
            "pause_events": self.pause_events,
            "pause_backoff_level": self._pause_backoff_level,
            "spec_bypass_reason": bypass_reason,
            "ema_t_m1_ms": round(self.ema_t_m1, 4),
            "ema_t_ver_ms": round(self.ema_t_ver, 4),
            "ema_t_draft_ms": round(self.ema_t_draft, 4),
            "elapsed_ms": round(elapsed_ms, 2),
            "kl_mode": "exact_kl_zero",
            "ngram_k4v_stats": self.ngram_k4v.stats() if self.ngram_k4v is not None else None,
            "quant_draft_stats": (
                self.self_drafter.stats()
                if (
                    self.self_drafter is not None
                    and getattr(self.self_drafter, "strategy_name", "") == "quant_draft"
                    and hasattr(self.self_drafter, "stats")
                )
                else None
            ),
            "spec_router_telemetry": self.spec_router.telemetry(),
        }
        if return_stats:
            return generated, dict(self.last_stats)
        return generated

    def generate_tree(
        self,
        target_tree_fn: Callable[..., Any],
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        max_nodes: int = 12,
        max_depth: int = 6,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        seed: Optional[int] = None,
        kv_cache: Any = None,
        is_moe: bool = False,
        resident_experts: int = 0,
        total_experts: int = 0,
        hot_experts: Optional[set[int]] = None,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
        return_stats: bool = True,
        adaptive_horizon: Optional[bool] = None,
        has_recurrent_state: Optional[bool] = None,
        ssm_state_bytes: Optional[int] = None,
        max_ssm_copy_bytes: Optional[int] = None,
        big_little_heterogeneous: Optional[bool] = None,
        auto_calibrate_m1: Optional[bool] = None,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """Multi-branch speculative tree decoding with exact `KL == 0` verification."""
        rng = np.random.default_rng(seed)
        is_two_arg = _takes_two_args(target_tree_fn)
        use_adaptive = self.adaptive_horizon if adaptive_horizon is None else bool(adaptive_horizon)
        eff_has_recurrent = self.has_recurrent_state if has_recurrent_state is None else bool(has_recurrent_state)
        eff_ssm_bytes = self.ssm_state_bytes if ssm_state_bytes is None else max(0, int(ssm_state_bytes))
        eff_max_ssm_bytes = self.max_ssm_copy_bytes if max_ssm_copy_bytes is None else max(0, int(max_ssm_copy_bytes))
        eff_big_little = self.big_little_heterogeneous if big_little_heterogeneous is None else bool(big_little_heterogeneous)
        raw_auto_cal = self.auto_calibrate_m1 if auto_calibrate_m1 is None else auto_calibrate_m1
        eff_auto_cal = (eff_big_little or max_new_tokens >= 128) if raw_auto_cal is None else bool(raw_auto_cal)
        bypass_reason: Optional[str] = (
            "recurrent_ssm_state"
            if ((eff_has_recurrent or eff_ssm_bytes > eff_max_ssm_bytes) and self.ssm_manager is None)
            else None
        )
        eff_max_depth = max(1, int(max_depth))
        eff_max_nodes = min(63, max(2, int(max_nodes)))
        base_depth_cap = max(eff_max_depth, min(32, eff_max_depth * 4))
        high_depth_cap = max(eff_max_depth, 62) if eff_max_depth <= 62 else 62
        base_node_cap = min(63, max(eff_max_nodes, eff_max_nodes * 4))
        high_node_cap = min(63, max(eff_max_nodes, high_depth_cap + 1, eff_max_nodes * 8))
        cur_max_depth = eff_max_depth
        cur_max_nodes = eff_max_nodes
        accept_streak = 0

        use_native_only = (
            self.sam is self.hyper_sam.live_sam
            and self.sam.using_native
            and getattr(self.hyper_sam, "_native_ngram_synced", False)
            and self.hyper_sam.persist_path is None
            and not self._eagle_ready()
            and hot_experts is None
        )
        accepts_cbuf = bool(getattr(target_tree_fn, "accepts_c_buf", False))
        fn_verify_cbuf = getattr(_ffi, "spec_verify_tree_exact_f32", None)
        can_verify_cbuf = bool(callable(fn_verify_cbuf) and getattr(_ffi, "native_available", False))

        seq = [int(t) for t in prompt_ids]
        self.hyper_sam.reset_session()
        if self.sam is not self.hyper_sam.live_sam:
            self.sam.reset()
        self.hyper_sam.observe_tokens(seq)
        if self.sam is not self.hyper_sam.live_sam:
            self.sam.extend_many(seq)
        if self.ngram_k4v is not None:
            self.ngram_k4v.reset(clear_table=False)
            self.ngram_k4v.extend_batch(seq)
        if self.sam.using_native:
            self.sam.jacobi_record(seq, max_win=self.jacobi.ngram_n)
        if not use_native_only:
            self.jacobi.record(seq)
        self._last_hidden = None
        if seq and self.enable_eagle:
            # Keep initial prompt distillation bounded for low TTFT overhead.
            warm = seq[-8:]
            self._observe_hidden_transitions(warm[0], warm[1:])
        self.synced_pos = len(seq)

        generated: list[int] = []
        verify_calls = 0
        total_draft_nodes = 0
        total_accepted = 0
        kv_compactions = 0
        moe_gate_blocks = 0
        t0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            allow_tree = (
                bypass_reason is None
                and not self.spec_paused
                and not (eff_auto_cal and self.ema_t_m1 <= 0.0 and verify_calls == 0)
            )
            if allow_tree and is_moe and total_experts > 0:
                gate = moe_spec_gate(
                    resident_experts=resident_experts,
                    total_experts=total_experts,
                    draft_accept_rate=self.ema_alpha,
                    draft_len=max(1, min(max_depth, rem)),
                )
                if not gate["allow_spec"]:
                    allow_tree = False
                    moe_gate_blocks += 1

            cbuf: Any | None = None
            tree: SpecTree | None = None
            sd_tree_prop: Any = None
            td_tree_ms = 0.0
            has_nxq_tree = (
                self.self_drafter is not None
                and callable(getattr(self.self_drafter, "draft_tree", None))
            )
            if allow_tree and seq:
                if has_nxq_tree:
                    td0 = time.perf_counter()
                    try:
                        sd_tree_prop = self.self_drafter.draft_tree(
                            seq, temperature=float(temperature), rng=rng
                        )
                        if sd_tree_prop is not None and getattr(sd_tree_prop, "tree", None) is not None:
                            tree = sd_tree_prop.tree
                    except Exception:
                        sd_tree_prop = None
                        tree = None
                    td_tree_ms = (time.perf_counter() - td0) * 1e3
                if tree is None:
                    can_cyclic_jump = use_adaptive and accept_streak >= 1 and bypass_reason is None
                    cbuf, tree = self._build_spec_tree_buf(
                        seq,
                        max_nodes=min(cur_max_nodes, rem + 1),
                        max_depth=min(cur_max_depth, rem),
                        hot_experts=hot_experts,
                        expert_predictor_fn=expert_predictor_fn,
                        cyclic_jump_nodes=min(high_node_cap, rem + 1) if can_cyclic_jump else None,
                        cyclic_jump_depth=min(high_depth_cap, rem) if can_cyclic_jump else None,
                    )
                    if cbuf is not None and not accepts_cbuf:
                        tree = spec_tree_from_c_buf(cbuf)
            else:
                tree = SpecTree.create(int(seq[-1]) if seq else 0)

            tree_arg: Any = cbuf if (cbuf is not None and accepts_cbuf) else tree
            tv0 = time.perf_counter()
            if is_two_arg:
                logits = np.asarray(target_tree_fn(seq, tree_arg), dtype=np.float32)
            else:
                logits = np.asarray(target_tree_fn(tree_arg), dtype=np.float32)
            tv_ms = (time.perf_counter() - tv0) * 1e3
            if logits.ndim == 1:
                logits = logits[None, :]
            verify_calls += 1
            n_tree_nodes = int(cbuf.num_nodes) if cbuf is not None else int(tree.num_nodes)  # type: ignore[union-attr]
            draft_nodes = max(0, n_tree_nodes - 1)
            total_draft_nodes += draft_nodes

            # Direct C-buffer exact verification for BOTH T == 0 and T > 0 (strict KL == 0).
            nat_ver: Optional[tuple[list[int], list[int]]] = None
            if cbuf is not None and can_verify_cbuf and 0 < n_tree_nodes <= 64:
                # Enforce strict KL == 0 invariant: all(is_sam[1:]) and no parent_draft_probs.
                if all(int(cbuf.is_sam[i]) != 0 for i in range(1, n_tree_nodes)):
                    seed_u64 = (
                        int(rng.integers(1, (1 << 63) - 1, dtype=np.int64))
                        if float(temperature) > 0.0
                        else 0
                    )
                    nat_ver = fn_verify_cbuf(
                        cbuf, logits, temperature=float(temperature), rng_seed=seed_u64
                    )
            if sd_tree_prop is not None and tree is not None:
                emitted, accepted_nodes = verify_tree_exact_v2(
                    tree,
                    logits,
                    temperature=float(temperature),
                    is_sparse_dist=getattr(sd_tree_prop, "is_sparse_dist", None),
                    draft_top_ids=getattr(sd_tree_prop, "draft_top_ids", None),
                    draft_top_probs=getattr(sd_tree_prop, "draft_top_probs", None),
                    rng=rng,
                )
            elif nat_ver is not None:
                emitted, accepted_nodes = nat_ver
            else:
                if tree is None:
                    tree = spec_tree_from_c_buf(cbuf)
                emitted, accepted_nodes = verify_tree_exact(
                    tree,
                    logits,
                    temperature=float(temperature),
                    rng=rng,
                )
            accepted_draft = max(0, len(accepted_nodes) - 1)
            total_accepted += accepted_draft
            self._update_breakeven_gate(
                draft_len=draft_nodes,
                emitted_len=len(emitted),
                accepted_len=accepted_draft,
                verify_ms=tv_ms,
                draft_ms=td_tree_ms if sd_tree_prop is not None else 0.0,
                verify_calls=verify_calls,
            )
            if use_adaptive:
                if cbuf is not None:
                    tree_depth_used = max((int(cbuf.depths[i]) for i in range(n_tree_nodes)), default=0)
                else:
                    tree_depth_used = max(tree.depths) if (tree is not None and tree.depths) else 0
                if draft_nodes > 0 and accepted_draft >= min(max(cur_max_depth, tree_depth_used), rem):
                    accept_streak += 1
                    if bypass_reason is None and (accept_streak >= 2 or self.ema_alpha >= 0.85):
                        scale = 1 + accept_streak * accept_streak
                        cur_max_depth = min(high_depth_cap, eff_max_depth * scale)
                        cur_max_nodes = min(
                            high_node_cap,
                            max(cur_max_depth + 1, eff_max_nodes * scale),
                        )
                    else:
                        cur_max_depth = min(base_depth_cap, eff_max_depth * (1 + accept_streak))
                        cur_max_nodes = min(
                            base_node_cap,
                            max(cur_max_depth + 1, eff_max_nodes * (1 + accept_streak)),
                        )
                else:
                    accept_streak = 0
                    cur_max_depth = eff_max_depth
                    cur_max_nodes = eff_max_nodes

            prefix_len = max(0, len(seq) - 1)
            copies = compact_kv_indices(prefix_len, accepted_nodes)
            if copies:
                kv_compactions += 1
            if kv_cache is not None and hasattr(kv_cache, "compact_tree_slots") and kv_cache.num_tokens >= prefix_len + n_tree_nodes:
                kv_cache.compact_tree_slots(prefix_len, accepted_nodes)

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
            self.hyper_sam.observe_tokens(accepted_emit)
            if self.sam is not self.hyper_sam.live_sam:
                self.sam.extend_many(accepted_emit)
            if self.ngram_k4v is not None:
                self.ngram_k4v.extend_batch(accepted_emit)
            jac_slice = seq[-(len(accepted_emit) + self.jacobi.ngram_n) :]
            if self.sam.using_native:
                self.sam.jacobi_record(jac_slice, max_win=self.jacobi.ngram_n)
            if not use_native_only:
                self.jacobi.record(jac_slice)
            if self.enable_eagle and (accepted_draft < draft_nodes or accepted_draft == 0):
                self._observe_hidden_transitions(prev_tail, accepted_emit)
            elif accepted_emit and self.enable_eagle:
                self._last_hidden = self._embed_lookup(accepted_emit[-1])
            self.synced_pos = len(seq)

            if stopped:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        toks_per_verify = float(len(generated)) / float(max(1, verify_calls))
        acc_rate = float(total_accepted) / float(max(1, total_draft_nodes)) if total_draft_nodes else 0.0
        self.last_stats = {
            "generated_tokens": len(generated),
            "verify_calls": verify_calls,
            "drafted_nodes": total_draft_nodes,
            "accepted_draft_tokens": total_accepted,
            "tokens_per_verify": round(toks_per_verify, 3),
            "acceptance_rate": round(acc_rate, 4),
            "effective_speedup": round(toks_per_verify, 3),
            "kv_compactions": kv_compactions,
            "moe_gate_blocks": moe_gate_blocks,
            "synced_pos": self.synced_pos,
            "spec_paused": self.spec_paused,
            "cooldown_left": self.cooldown_left,
            "pause_backoff_level": self._pause_backoff_level,
            "spec_bypass_reason": bypass_reason,
            "elapsed_ms": round(elapsed_ms, 2),
            "kl_mode": "exact_kl_zero_tree",
            "ngram_k4v_stats": self.ngram_k4v.stats() if self.ngram_k4v is not None else None,
            "spec_router_telemetry": self.spec_router.telemetry(),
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


__all__ = [
    "AdaptiveSpecRouter",
    "DiscountedUCBBandit",
    "HyperSamMemory",
    "JacobiLookaheadPool",
    "NexusSpecEngine",
    "NgramMapK4VDrafter",
    "OnlineEagleMicroDrafter",
    "SpecStrategy",
    "SsmSpecStateManager",
    "SuffixAutomatonDrafter",
    "Ucb1DraftBandit",
    "verify_linear_exact",
    "verify_linear_exact_torch",
]
