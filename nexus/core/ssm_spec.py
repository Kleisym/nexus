"""Exact CoW / Rank-1 Reversible Recurrent State Manager for NEXUS v42.0.

Uses native C++20 `nexus_ssm_spec_*` exports when bound in `nexus.native_ffi`,
and otherwise runs an exact-parity NumPy fallback supporting:
  - Unified Rank-1 recurrence: S_t = alpha_t * S_{t-1} + k_t * w_t^T
    (scalar [H] and vector [H, d_k] forget gates alpha_t)
  - Gated DeltaNet: u_t = (alpha_t * S_{t-1})^T k_t; w_t = beta_t * (v_t - u_t)
    (immune to Sherman-Morrison singularity even when beta * ||k||^2 == 1)
  - Lazy per-head CoW snapshots bounded by `cow_budget_bytes`
  - Forward replay for multiple forget-gate zeros (alpha == 0) in one wave
  - 0-ULP conv1d shift-register undo
  - O(1) zero-copy wave commit
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .. import native_ffi as _ffi

NEXUS_SSM_MODE_HYBRID_EXACT = 0
NEXUS_SSM_MODE_BIT_EXACT_COW = 1
NEXUS_SSM_MODE_INVERSE_ONLY = 2

NEXUS_SSM_RC_OK = 0
NEXUS_SSM_RC_COW_BUDGET_FULL = 1
NEXUS_SSM_RC_SINGULAR_ALPHA = -3


@dataclass
class SsmSpecConfig:
    """Configuration matching C `NexusSsmSpecConfig`."""

    num_layers: int
    num_heads: int
    d_k: int
    d_v: int
    conv_dim: int = 0
    conv_width: int = 0
    max_draft_k: int = 8
    alpha_is_vector: bool = False
    mode: int = NEXUS_SSM_MODE_HYBRID_EXACT
    alpha_min: float = 0.25
    prod_alpha_min: float = 0.10
    cow_budget_bytes: int = 16 * 1024 * 1024


@dataclass
class _PyHeadMeta:
    cow_gen: int = 0
    cow_buf: Optional[np.ndarray] = None
    cow_base_step: int = 0
    cum_min_alpha: float = 1.0


@dataclass
class _PyLayerLog:
    cur_step: int = 0
    alpha_log: list[np.ndarray] = field(default_factory=list)
    k_log: list[np.ndarray] = field(default_factory=list)
    w_log: list[np.ndarray] = field(default_factory=list)
    amin_log: list[np.ndarray] = field(default_factory=list)
    conv_evicted: list[Optional[np.ndarray]] = field(default_factory=list)
    heads: list[_PyHeadMeta] = field(default_factory=list)


def _resolve_native_ssm_fns() -> Optional[dict[str, Any]]:
    if not bool(getattr(_ffi, "native_available", False)):
        return None
    required = (
        "ssm_spec_create",
        "ssm_spec_free",
        "ssm_spec_begin_wave",
        "ssm_spec_step_rank1_f32",
        "ssm_spec_step_deltanet_f32",
        "ssm_spec_rollback_layer_f32",
        "ssm_spec_commit",
        "ssm_spec_stats",
    )
    fns: dict[str, Any] = {}
    for name in required:
        fn = getattr(_ffi, name, None)
        if not callable(fn):
            return None
        fns[name] = fn
    return fns


def _alpha_min_abs(alpha_h: np.ndarray, is_vec: bool) -> float:
    if not is_vec:
        val = float(alpha_h.reshape(-1)[0])
        return abs(val) if np.isfinite(val) else -1.0
    if not bool(np.all(np.isfinite(alpha_h))):
        return -1.0
    return float(np.min(np.abs(alpha_h)))


def _rank1_fwd(S_h: np.ndarray, alpha_h: np.ndarray, is_vec: bool, k_h: np.ndarray, w_h: np.ndarray) -> None:
    if is_vec:
        S_h[:] = alpha_h[:, None] * S_h + k_h[:, None] * w_h[None, :]
    else:
        S_h[:] = np.float32(alpha_h.reshape(-1)[0]) * S_h + k_h[:, None] * w_h[None, :]


def _rank1_inv(S_h: np.ndarray, alpha_h: np.ndarray, is_vec: bool, k_h: np.ndarray, w_h: np.ndarray) -> None:
    S_d = S_h.astype(np.float64)
    k_d = k_h.astype(np.float64)
    w_d = w_h.astype(np.float64)
    if is_vec:
        a_d = alpha_h.astype(np.float64)[:, None]
    else:
        a_d = float(alpha_h.reshape(-1)[0])
    S_h[:] = ((S_d - k_d[:, None] * w_d[None, :]) / a_d).astype(np.float32)


class SsmSpecStateManager:
    """Reversible recurrent state manager with native-or-NumPy exact parity."""

    def __init__(self, config: SsmSpecConfig, *, use_native: bool = True) -> None:
        if config.num_layers <= 0 or config.num_heads <= 0 or config.d_k <= 0 or config.d_v <= 0 or config.max_draft_k <= 0:
            raise ValueError("SsmSpecConfig dimensions and max_draft_k must be > 0")
        self.cfg = SsmSpecConfig(
            num_layers=int(config.num_layers),
            num_heads=int(config.num_heads),
            d_k=int(config.d_k),
            d_v=int(config.d_v),
            conv_dim=max(0, int(config.conv_dim)),
            conv_width=max(0, int(config.conv_width)),
            max_draft_k=int(config.max_draft_k),
            alpha_is_vector=bool(config.alpha_is_vector),
            mode=int(config.mode),
            alpha_min=float(config.alpha_min) if (np.isfinite(config.alpha_min) and config.alpha_min >= 0.0) else 0.25,
            prod_alpha_min=float(config.prod_alpha_min) if (np.isfinite(config.prod_alpha_min) and config.prod_alpha_min >= 0.0) else 0.10,
            cow_budget_bytes=max(0, int(config.cow_budget_bytes)),
        )
        if self.cfg.mode not in (NEXUS_SSM_MODE_HYBRID_EXACT, NEXUS_SSM_MODE_BIT_EXACT_COW, NEXUS_SSM_MODE_INVERSE_ONLY):
            self.cfg.mode = NEXUS_SSM_MODE_HYBRID_EXACT

        self._native_fns: Optional[dict[str, Any]] = _resolve_native_ssm_fns() if use_native else None
        self._native: Any = None
        if self._native_fns is not None:
            try:
                h = self._native_fns["ssm_spec_create"](self.cfg)
                if h:
                    self._native = h
                else:
                    self._native_fns = None
            except Exception:
                self._native = None
                self._native_fns = None

        self._head_bytes = self.cfg.d_k * self.cfg.d_v * 4
        alpha_sh = self.cfg.d_k if self.cfg.alpha_is_vector else 1
        self._full_state_bytes = (
            self.cfg.num_layers * self.cfg.num_heads * self.cfg.d_k * self.cfg.d_v * 4
            + self.cfg.num_layers * self.cfg.conv_dim * self.cfg.conv_width * 4
        )
        self._delta_log_bytes = (
            self.cfg.num_layers
            * self.cfg.max_draft_k
            * (self.cfg.num_heads * (alpha_sh + self.cfg.d_k + self.cfg.d_v) * 4 + self.cfg.conv_dim * 4)
        )
        self._wave_gen = 1
        self._cow_bytes_used = 0
        self._cow_bytes_peak = 0
        self._waves_total = 0
        self._inv_head_rollbacks = 0
        self._cow_head_rollbacks = 0
        self._replay_head_rollbacks = 0
        self._zero_copy_commits = 0
        self._max_cond_amp = 1.0
        self._layers: list[_PyLayerLog] = [
            _PyLayerLog(
                cur_step=0,
                alpha_log=[np.empty(0, dtype=np.float32)] * self.cfg.max_draft_k,
                k_log=[np.empty(0, dtype=np.float32)] * self.cfg.max_draft_k,
                w_log=[np.empty(0, dtype=np.float32)] * self.cfg.max_draft_k,
                amin_log=[np.ones(self.cfg.num_heads, dtype=np.float64)] * self.cfg.max_draft_k,
                conv_evicted=[None] * self.cfg.max_draft_k,
                heads=[_PyHeadMeta() for _ in range(self.cfg.num_heads)],
            )
            for _ in range(self.cfg.num_layers)
        ]

    @property
    def using_native(self) -> bool:
        return self._native is not None and self._native_fns is not None

    def close(self) -> None:
        h = self._native
        fns = self._native_fns
        self._native = None
        if h is not None and fns is not None:
            try:
                fns["ssm_spec_free"](h)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _reset_wave_markers(self) -> None:
        self._wave_gen += 1
        self._cow_bytes_used = 0
        for layer in self._layers:
            layer.cur_step = 0
            for hm in layer.heads:
                hm.cum_min_alpha = 1.0

    def begin_wave(self) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["ssm_spec_begin_wave"](self._native))
        self._reset_wave_markers()
        self._waves_total += 1
        return NEXUS_SSM_RC_OK

    def _step_common(
        self,
        layer_idx: int,
        state: np.ndarray,
        alpha: np.ndarray,
        k: np.ndarray,
        w: Optional[np.ndarray],
        conv_state: Optional[np.ndarray],
        conv_in: Optional[np.ndarray],
        *,
        is_deltanet: bool,
        beta: Optional[np.ndarray] = None,
        v: Optional[np.ndarray] = None,
        out_w: Optional[np.ndarray] = None,
    ) -> int:
        li = int(layer_idx)
        if li < 0 or li >= self.cfg.num_layers:
            return -1
        L = self._layers[li]
        s = L.cur_step
        if s >= self.cfg.max_draft_k:
            return -1

        H, dk, dv = self.cfg.num_heads, self.cfg.d_k, self.cfg.d_v
        a_vec = self.cfg.alpha_is_vector
        allow_cow = self.cfg.mode != NEXUS_SSM_MODE_INVERSE_ONLY
        force_cow = self.cfg.mode == NEXUS_SSM_MODE_BIT_EXACT_COW

        alpha_arr = np.asarray(alpha, dtype=np.float32).reshape(H, dk if a_vec else 1)
        k_arr = np.asarray(k, dtype=np.float32).reshape(H, dk)
        if is_deltanet:
            assert beta is not None and v is not None
            beta_arr = np.asarray(beta, dtype=np.float32).reshape(H)
            v_arr = np.asarray(v, dtype=np.float32).reshape(H, dv)
        else:
            assert w is not None
            w_arr = np.asarray(w, dtype=np.float32).reshape(H, dv)

        # Atomic Phase 1: pre-check CoW budget across all heads before mutating any state.
        amins = np.empty(H, dtype=np.float64)
        need_cow = [False] * H
        new_cow_cnt = 0
        for h in range(H):
            am = _alpha_min_abs(alpha_arr[h], a_vec)
            amins[h] = am
            if allow_cow and L.heads[h].cow_gen != self._wave_gen:
                if force_cow:
                    need_cow[h] = True
                    new_cow_cnt += 1
                else:
                    next_cum = (L.heads[h].cum_min_alpha * am) if am >= 0.0 else -1.0
                    if am < 0.0 or am < self.cfg.alpha_min or next_cum < self.cfg.prod_alpha_min:
                        need_cow[h] = True
                        new_cow_cnt += 1

        if new_cow_cnt > 0:
            if self._cow_bytes_used + new_cow_cnt * self._head_bytes > self.cfg.cow_budget_bytes:
                return NEXUS_SSM_RC_COW_BUDGET_FULL

        # Phase 2: CoW snapshots, delta log, and forward update.
        w_save = np.empty((H, dv), dtype=np.float32)
        for h in range(H):
            S_h = state[h]
            hm = L.heads[h]
            if need_cow[h]:
                hm.cow_buf = np.array(S_h, dtype=np.float32, copy=True)
                hm.cow_gen = self._wave_gen
                hm.cow_base_step = s
                hm.cum_min_alpha = 1.0
                self._cow_bytes_used += self._head_bytes
                if self._cow_bytes_used > self._cow_bytes_peak:
                    self._cow_bytes_peak = self._cow_bytes_used

            if is_deltanet:
                a_col = alpha_arr[h] if a_vec else np.float32(alpha_arr[h, 0])
                ak = (a_col * k_arr[h]).astype(np.float32)
                u_h = ak @ S_h
                w_h = (beta_arr[h] * (v_arr[h] - u_h)).astype(np.float32)
                w_save[h] = w_h
                if out_w is not None:
                    out_w[h] = w_h
            else:
                w_h = w_arr[h]
                w_save[h] = w_h

            _rank1_fwd(S_h, alpha_arr[h], a_vec, k_arr[h], w_h)

            if hm.cow_gen != self._wave_gen:
                hm.cum_min_alpha = (hm.cum_min_alpha * amins[h]) if amins[h] >= 0.0 else 0.0

        L.alpha_log[s] = alpha_arr.copy()
        L.k_log[s] = k_arr.copy()
        L.w_log[s] = w_save
        L.amin_log[s] = amins

        if self.cfg.conv_dim > 0 and self.cfg.conv_width > 0 and conv_state is not None and conv_in is not None:
            cin = np.asarray(conv_in, dtype=np.float32).reshape(self.cfg.conv_dim)
            ev = conv_state[:, 0].copy()
            if self.cfg.conv_width > 1:
                conv_state[:, :-1] = conv_state[:, 1:]
            conv_state[:, -1] = cin
            L.conv_evicted[s] = ev
        else:
            L.conv_evicted[s] = None

        L.cur_step = s + 1
        return NEXUS_SSM_RC_OK

    def step_rank1(
        self,
        layer_idx: int,
        state: np.ndarray,
        alpha: np.ndarray,
        k: np.ndarray,
        w: np.ndarray,
        conv_state: Optional[np.ndarray] = None,
        conv_in: Optional[np.ndarray] = None,
    ) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["ssm_spec_step_rank1_f32"](
                self._native, int(layer_idx), state, alpha, k, w, conv_state, conv_in
            ))
        return self._step_common(
            layer_idx, state, alpha, k, w, conv_state, conv_in, is_deltanet=False
        )

    def step_deltanet(
        self,
        layer_idx: int,
        state: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        conv_state: Optional[np.ndarray] = None,
        conv_in: Optional[np.ndarray] = None,
        out_w: Optional[np.ndarray] = None,
    ) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["ssm_spec_step_deltanet_f32"](
                self._native, int(layer_idx), state, alpha, beta, k, v, conv_state, conv_in, out_w
            ))
        return self._step_common(
            layer_idx, state, alpha, k, None, conv_state, conv_in,
            is_deltanet=True, beta=beta, v=v, out_w=out_w
        )

    def rollback_layer(
        self,
        layer_idx: int,
        target_step: int,
        state: np.ndarray,
        conv_state: Optional[np.ndarray] = None,
    ) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["ssm_spec_rollback_layer_f32"](
                self._native, int(layer_idx), int(target_step), state, conv_state
            ))
        li = int(layer_idx)
        tgt = int(target_step)
        if li < 0 or li >= self.cfg.num_layers:
            return -1
        L = self._layers[li]
        cur = L.cur_step
        if tgt < 0 or tgt > cur:
            return -1
        if tgt == cur:
            return NEXUS_SSM_RC_OK

        H = self.cfg.num_heads
        a_vec = self.cfg.alpha_is_vector

        # Pre-check invertibility
        for h in range(H):
            hm = L.heads[h]
            has_cow = hm.cow_gen == self._wave_gen and hm.cow_buf is not None
            inv_end = hm.cow_base_step if has_cow else cur
            if tgt < inv_end:
                for s in range(tgt, inv_end):
                    am = float(L.amin_log[s][h])
                    if not np.isfinite(am) or am <= 0.0:
                        return NEXUS_SSM_RC_SINGULAR_ALPHA

        for h in range(H):
            S_h = state[h]
            hm = L.heads[h]
            has_cow = hm.cow_gen == self._wave_gen and hm.cow_buf is not None
            if has_cow:
                assert hm.cow_buf is not None
                base = hm.cow_base_step
                S_h[:] = hm.cow_buf
                if tgt == base:
                    self._cow_head_rollbacks += 1
                    hm.cum_min_alpha = 1.0
                elif tgt > base:
                    for s in range(base, tgt):
                        _rank1_fwd(S_h, L.alpha_log[s][h], a_vec, L.k_log[s][h], L.w_log[s][h])
                    self._replay_head_rollbacks += 1
                    cum = 1.0
                    for s in range(base, tgt):
                        am = float(L.amin_log[s][h])
                        cum *= am if am >= 0.0 else 0.0
                    hm.cum_min_alpha = cum
                else:
                    prod_a = 1.0
                    for s in range(base - 1, tgt - 1, -1):
                        _rank1_inv(S_h, L.alpha_log[s][h], a_vec, L.k_log[s][h], L.w_log[s][h])
                        prod_a *= float(L.amin_log[s][h])
                    if prod_a > 0.0:
                        self._max_cond_amp = max(self._max_cond_amp, 1.0 / prod_a)
                    self._cow_head_rollbacks += 1
                    self._inv_head_rollbacks += 1
                    hm.cow_gen = 0
                    cum = 1.0
                    for s in range(0, tgt):
                        am = float(L.amin_log[s][h])
                        cum *= am if am >= 0.0 else 0.0
                    hm.cum_min_alpha = cum
            else:
                prod_a = 1.0
                for s in range(cur - 1, tgt - 1, -1):
                    _rank1_inv(S_h, L.alpha_log[s][h], a_vec, L.k_log[s][h], L.w_log[s][h])
                    prod_a *= float(L.amin_log[s][h])
                if prod_a > 0.0:
                    self._max_cond_amp = max(self._max_cond_amp, 1.0 / prod_a)
                self._inv_head_rollbacks += 1
                cum = 1.0
                for s in range(0, tgt):
                    am = float(L.amin_log[s][h])
                    cum *= am if am >= 0.0 else 0.0
                hm.cum_min_alpha = cum

        if self.cfg.conv_dim > 0 and self.cfg.conv_width > 0 and conv_state is not None:
            for s in range(cur - 1, tgt - 1, -1):
                ev = L.conv_evicted[s]
                if ev is not None:
                    if self.cfg.conv_width > 1:
                        conv_state[:, 1:] = conv_state[:, :-1]
                    conv_state[:, 0] = ev

        L.cur_step = tgt
        return NEXUS_SSM_RC_OK

    def commit(self, accepted_steps: int) -> int:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            return int(fns["ssm_spec_commit"](self._native, int(accepted_steps)))
        del accepted_steps
        self._reset_wave_markers()
        self._zero_copy_commits += 1
        return NEXUS_SSM_RC_OK

    def stats(self) -> dict[str, Any]:
        if self.using_native:
            fns = self._native_fns
            assert fns is not None
            st = fns["ssm_spec_stats"](self._native)
            if isinstance(st, dict):
                return dict(st)
        ratio = (float(self._full_state_bytes) / float(self._delta_log_bytes)) if self._delta_log_bytes > 0 else 0.0
        return {
            "full_state_bytes": int(self._full_state_bytes),
            "delta_log_bytes": int(self._delta_log_bytes),
            "cow_bytes_used": int(self._cow_bytes_used),
            "cow_bytes_peak": int(self._cow_bytes_peak),
            "waves_total": int(self._waves_total),
            "inv_head_rollbacks": int(self._inv_head_rollbacks),
            "cow_head_rollbacks": int(self._cow_head_rollbacks),
            "replay_head_rollbacks": int(self._replay_head_rollbacks),
            "zero_copy_commits": int(self._zero_copy_commits),
            "max_cond_amp": float(self._max_cond_amp),
            "mem_reduction_ratio": float(ratio),
        }


__all__ = [
    "NEXUS_SSM_MODE_BIT_EXACT_COW",
    "NEXUS_SSM_MODE_HYBRID_EXACT",
    "NEXUS_SSM_MODE_INVERSE_ONLY",
    "NEXUS_SSM_RC_COW_BUDGET_FULL",
    "NEXUS_SSM_RC_OK",
    "NEXUS_SSM_RC_SINGULAR_ALPHA",
    "SsmSpecConfig",
    "SsmSpecStateManager",
]
