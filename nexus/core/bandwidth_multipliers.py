"""Research & Algorithmic Bandwidth-Multiplier Division primitives.

Unifies mathematically real software bandwidth-avoidance and read-amortization
techniques using pure NumPy and the Python standard library (zero sleeps, zero
fabricated constants, reusing existing exact speculative verifiers and online
suffix/n-gram drafters):

  1. SparseKvPageSelector  : Query-aware per-page min/max key-bound selector
                              (exact upper-bound scoring, fixed top-K page
                              budget + sink/local pinning, optional certified
                              mass pruning, GQA support, full byte accounting).
  2. LowRankKeySketch       : Pre-RoPE truncated-SVD key sketch with exact
                              high-residual landmark rows and sparse value
                              gather accounting.
  3. OnlineSparsityPredictor: Online hot-neuron EMA frequency + contextual
                              sketch predictor with bit-exact ``tau == 0.0``
                              zero-skip mode and opt-in threshold/top-K modes
                              emitting measured fidelity certificates.
  4. LutQuantMatrix         : Packed sub-4-bit lookup-table matmul kernels and
                              exact byte accounting for ternary 1.58-bit
                              (``i2_s``), 2-bit bit-serial LUT (``tmac_q2``),
                              and block-32 E2M1 + UE8M0 (``mxfp4``).
  5. MultiTokenReadAmortizer: Exact ``KL == 0.0`` linear and tree speculative
                              read amortizer reusing ``SuffixAutomatonDrafter``,
                              ``NgramMapK4VDrafter``, ``SpecTree``, and exact
                              rejection verifiers with break-even backoff.
  6. EffectiveBandwidthAudit: Honest roofline audit strictly separating the
                              invariant physical bus ceiling from orthogonal
                              byte-weighted software multipliers.

Mathematically Real Software Multipliers (2x-100x+ effective tok/s in code):
  - KV byte avoidance: skipping uninformative pages or gathering sparse values.
  - Activation byte avoidance: skipping zero or predicted-cold FFN columns.
  - Bit-width reduction: 2.0-4.25 bpw packed LUT weights vs 16 bpw FP16/BF16.
  - Read amortization: verifying M tokens per single weight read (KL == 0.0).
  - Prefix KV reuse & async DMA overlap: avoiding redundant prefill KV work
    and hiding I/O behind compute up to ``min(io_ms, compute_ms)``.

Physical Limits:
  Software cannot physically widen copper DDR, GDDR, PCIe, or SATA traces,
  raise clock or pin transfer rates, or compress truly incompressible data
  below its Shannon entropy ``H(X)``. Every physical single-pass step obeys
  ``tok/s <= bus_bw_bytes_s / bytes_read_per_step``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from .ngram_k4v import NgramMapK4VDrafter
from .sam_drafter import SuffixAutomatonDrafter
from .verify import SpecTree, verify_linear_exact, verify_tree_exact

PHYSICAL_LIMITS_NOTE = (
    "Software cannot physically widen copper DDR, GDDR, PCIe, or SATA traces, "
    "raise clock or pin transfer rates, or compress incompressible data below "
    "its Shannon entropy H(X). Apparent 2x-100x+ speedups come strictly from "
    "reducing bytes read per emitted token (sparsity, sub-4-bit packing, prefix "
    "reuse), amortizing one weight read across multiple exact tokens (KL == 0.0), "
    "or overlapping I/O latency with compute."
)

_E2M1_MAG = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_SIGNED = np.asarray(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
_TRIT_CODE_TO_VAL = np.asarray([0.0, 1.0, -1.0, 0.0], dtype=np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute numerically stable cosine similarity handling zero vectors."""
    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    if av.size == 0 and bv.size == 0:
        return 1.0
    na = float(np.linalg.norm(av))
    nb = float(np.linalg.norm(bv))
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(av, bv)) / (na * nb), -1.0, 1.0))


def _softmax_stable(scores: np.ndarray) -> np.ndarray:
    """Compute finite-safe float64 softmax over a 1D score vector."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not bool(np.any(finite_mask)):
        return np.zeros_like(arr, dtype=np.float64)
    max_val = float(np.max(arr[finite_mask]))
    shifted = np.where(finite_mask, arr - max_val, -np.inf)
    exps = np.where(finite_mask, np.exp(np.clip(shifted, -700.0, 0.0)), 0.0)
    denom = float(np.sum(exps))
    if denom <= 0.0 or not math.isfinite(denom):
        out = np.zeros_like(arr, dtype=np.float64)
        out[int(np.argmax(np.where(finite_mask, arr, -np.inf)))] = 1.0
        return out
    return exps / denom


def _validate_finite_array(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr)
    if out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains non-finite values")
    return out


# ---------------------------------------------------------------------------
# 1. Query-Aware Min/Max Page-Bound Sparse KV Selector
# ---------------------------------------------------------------------------
@dataclass
class KvPageIndex:
    """Per-page axis-aligned min/max key envelopes for sparse page selection."""

    k_min: np.ndarray
    k_max: np.ndarray
    page_lens: np.ndarray
    page_starts: np.ndarray
    page_size: int
    head_dim: int
    num_tokens: int
    sink_pages: int = 1
    local_pages: int = 1
    elem_bytes: int = 4
    metadata_elem_bytes: int = 2

    @property
    def num_pages(self) -> int:
        return int(self.page_lens.shape[0])

    @property
    def metadata_bytes_per_page(self) -> int:
        return int(2 * self.head_dim * self.metadata_elem_bytes)

    @property
    def metadata_bytes_total(self) -> int:
        return int(self.num_pages * self.metadata_bytes_per_page)

    @classmethod
    def from_keys(
        cls,
        keys: np.ndarray,
        page_size: int = 16,
        *,
        sink_pages: int = 1,
        local_pages: int = 1,
        elem_bytes: int = 4,
        metadata_elem_bytes: int = 2,
    ) -> KvPageIndex:
        """Build min/max page envelopes from key matrix ``[N, d]``."""
        ps = int(page_size)
        if ps <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}")
        eb = int(elem_bytes)
        mb = int(metadata_elem_bytes)
        if eb <= 0 or mb <= 0:
            raise ValueError("elem_bytes and metadata_elem_bytes must be positive")
        sp = max(0, int(sink_pages))
        lp = max(0, int(local_pages))

        k_arr = _validate_finite_array("keys", np.asarray(keys, dtype=np.float32))
        if k_arr.ndim != 2:
            raise ValueError(f"Expected 2D keys [N, d], got shape {k_arr.shape}")
        n_tok, d = int(k_arr.shape[0]), int(k_arr.shape[1])
        if d <= 0:
            raise ValueError(f"head_dim must be positive, got {d}")
        if n_tok == 0:
            return cls(
                k_min=np.empty((0, d), dtype=np.float32),
                k_max=np.empty((0, d), dtype=np.float32),
                page_lens=np.empty((0,), dtype=np.int32),
                page_starts=np.empty((0,), dtype=np.int32),
                page_size=ps,
                head_dim=d,
                num_tokens=0,
                sink_pages=sp,
                local_pages=lp,
                elem_bytes=eb,
                metadata_elem_bytes=mb,
            )

        n_pages = (n_tok + ps - 1) // ps
        k_min = np.empty((n_pages, d), dtype=np.float32)
        k_max = np.empty((n_pages, d), dtype=np.float32)
        page_lens = np.empty((n_pages,), dtype=np.int32)
        page_starts = np.empty((n_pages,), dtype=np.int32)
        for p in range(n_pages):
            start = p * ps
            end = min(n_tok, start + ps)
            blk = k_arr[start:end]
            k_min[p] = np.min(blk, axis=0)
            k_max[p] = np.max(blk, axis=0)
            page_starts[p] = start
            page_lens[p] = end - start

        return cls(
            k_min=k_min,
            k_max=k_max,
            page_lens=page_lens,
            page_starts=page_starts,
            page_size=ps,
            head_dim=d,
            num_tokens=n_tok,
            sink_pages=sp,
            local_pages=lp,
            elem_bytes=eb,
            metadata_elem_bytes=mb,
        )


@dataclass
class SparseKvSelection:
    """Selection report produced by ``SparseKvPageSelector``."""

    kept_pages: np.ndarray
    scores_ub: np.ndarray
    scores_lb: np.ndarray
    pages_total: int
    pages_kept: int
    tokens_total: int
    tokens_kept: int
    kv_bytes_full: int
    kv_bytes_read: int
    metadata_bytes_read: int
    kv_bytes_total_read: int
    kv_skip_ratio: float
    byte_reduction_x: float
    total_byte_reduction_x: float
    exact_full_scan: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kept_pages": [int(p) for p in self.kept_pages],
            "pages_total": int(self.pages_total),
            "pages_kept": int(self.pages_kept),
            "tokens_total": int(self.tokens_total),
            "tokens_kept": int(self.tokens_kept),
            "kv_bytes_full": int(self.kv_bytes_full),
            "kv_bytes_read": int(self.kv_bytes_read),
            "metadata_bytes_read": int(self.metadata_bytes_read),
            "kv_bytes_total_read": int(self.kv_bytes_total_read),
            "kv_skip_ratio": float(self.kv_skip_ratio),
            "byte_reduction_x": float(self.byte_reduction_x),
            "total_byte_reduction_x": float(self.total_byte_reduction_x),
            "exact_full_scan": bool(self.exact_full_scan),
        }


@dataclass
class SparseKvAttentionResult:
    """Output and measured accuracy/byte metrics for sparse paged attention."""

    output: np.ndarray
    selection: SparseKvSelection
    attn_recall_top_pages: float
    softmax_mass_captured: float
    cos_sim: float
    max_abs_err: float


class SparseKvPageSelector:
    """Query-aware min/max key-bound sparse KV page selector.

    Computes the exact per-page dot-product upper bound:
      ``UB[p] = (1 / sqrt(d)) * sum_d max(q[d] * k_min[p, d], q[d] * k_max[p, d])``
    guaranteeing ``max_{t in page p} (q . k_t / sqrt(d)) <= UB[p]`` with zero
    false negatives on the true maximum-logit page.
    """

    def score_pages(
        self,
        index: KvPageIndex,
        query: np.ndarray,
        *,
        max_q_pos: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores_ub, scores_lb)`` in float64 for every page in ``index``."""
        q_arr = _validate_finite_array("query", np.asarray(query, dtype=np.float64))
        if q_arr.ndim == 1:
            q_2d = q_arr[None, :]
        elif q_arr.ndim == 2:
            q_2d = q_arr
        else:
            raise ValueError(f"Expected 1D [d] or 2D [H_q, d] query, got shape {q_arr.shape}")
        if int(q_2d.shape[1]) != index.head_dim:
            raise ValueError(
                f"Query head_dim {q_2d.shape[1]} != index head_dim {index.head_dim}"
            )
        if q_2d.shape[0] == 0:
            raise ValueError("query must contain at least one head")
        n_pages = index.num_pages
        if n_pages == 0:
            empty = np.empty((0,), dtype=np.float64)
            return empty, empty

        inv_sqrt_d = 1.0 / math.sqrt(float(index.head_dim))
        k_min = index.k_min.astype(np.float64, copy=False)
        k_max = index.k_max.astype(np.float64, copy=False)

        # Broadcast [H_q, 1, d] x [1, P, d] for exact per-head box extrema.
        prod_min = q_2d[:, None, :] * k_min[None, :, :]
        prod_max = q_2d[:, None, :] * k_max[None, :, :]
        ub_heads = np.sum(np.maximum(prod_min, prod_max), axis=-1) * inv_sqrt_d
        lb_heads = np.sum(np.minimum(prod_min, prod_max), axis=-1) * inv_sqrt_d
        scores_ub = np.max(ub_heads, axis=0)
        scores_lb = np.max(lb_heads, axis=0)

        if max_q_pos is not None:
            pos = int(max_q_pos)
            causal_excl = index.page_starts > pos
            scores_ub = np.where(causal_excl, -np.inf, scores_ub)
            scores_lb = np.where(causal_excl, -np.inf, scores_lb)
        return scores_ub, scores_lb

    def select(
        self,
        index: KvPageIndex,
        query: np.ndarray,
        *,
        budget_pages: int = 8,
        sink_pages: Optional[int] = None,
        local_pages: Optional[int] = None,
        max_q_pos: Optional[int] = None,
        exact_zero_skip: bool = False,
        cert_eps_mass: Optional[float] = None,
    ) -> SparseKvSelection:
        """Select kept KV pages via pinned sink/local windows and top-K bounds."""
        budget = int(budget_pages)
        if budget < 0:
            raise ValueError(f"budget_pages must be non-negative, got {budget_pages}")
        if cert_eps_mass is not None:
            eps = float(cert_eps_mass)
            if not (0.0 < eps < 1.0):
                raise ValueError(f"cert_eps_mass must lie in (0, 1), got {cert_eps_mass}")
        else:
            eps = None

        n_pages = index.num_pages
        scores_ub, scores_lb = self.score_pages(index, query, max_q_pos=max_q_pos)
        if n_pages == 0:
            return SparseKvSelection(
                kept_pages=np.empty((0,), dtype=np.int32),
                scores_ub=scores_ub,
                scores_lb=scores_lb,
                pages_total=0,
                pages_kept=0,
                tokens_total=0,
                tokens_kept=0,
                kv_bytes_full=0,
                kv_bytes_read=0,
                metadata_bytes_read=0,
                kv_bytes_total_read=0,
                kv_skip_ratio=0.0,
                byte_reduction_x=1.0,
                total_byte_reduction_x=1.0,
                exact_full_scan=True,
            )

        eligible = np.flatnonzero(np.isfinite(scores_ub))
        if eligible.size == 0:
            return SparseKvSelection(
                kept_pages=np.empty((0,), dtype=np.int32),
                scores_ub=scores_ub,
                scores_lb=scores_lb,
                pages_total=n_pages,
                pages_kept=0,
                tokens_total=index.num_tokens,
                tokens_kept=0,
                kv_bytes_full=int(index.num_tokens * 2 * index.head_dim * index.elem_bytes),
                kv_bytes_read=0,
                metadata_bytes_read=int(index.metadata_bytes_total),
                kv_bytes_total_read=int(index.metadata_bytes_total),
                kv_skip_ratio=1.0,
                byte_reduction_x=float("inf"),
                total_byte_reduction_x=(
                    float(index.num_tokens * 2 * index.head_dim * index.elem_bytes)
                    / float(index.metadata_bytes_total)
                    if index.metadata_bytes_total > 0
                    else float("inf")
                ),
                exact_full_scan=False,
            )

        sp = index.sink_pages if sink_pages is None else max(0, int(sink_pages))
        lp = index.local_pages if local_pages is None else max(0, int(local_pages))

        if exact_zero_skip:
            kept = eligible.astype(np.int32)
        else:
            pinned: set[int] = set()
            for p in eligible[:sp]:
                pinned.add(int(p))
            if lp > 0:
                for p in eligible[-lp:]:
                    pinned.add(int(p))
            remaining = [int(p) for p in eligible if int(p) not in pinned]
            remaining.sort(key=lambda p: (-float(scores_ub[p]), p))

            if eps is not None:
                chosen = set(pinned)
                max_ref = float(np.max(scores_ub[eligible]))
                # Expand deterministically by UB until worst-case omitted mass <= eps.
                for idx_r in range(len(remaining) + 1):
                    excl = remaining[idx_r:]
                    if not excl:
                        break
                    incl_arr = np.asarray(sorted(chosen), dtype=np.int32)
                    excl_arr = np.asarray(excl, dtype=np.int32)
                    w_incl = np.sum(
                        index.page_lens[incl_arr].astype(np.float64)
                        * np.exp(np.clip(scores_lb[incl_arr] - max_ref, -700.0, 0.0))
                    ) if incl_arr.size > 0 else 0.0
                    w_excl = np.sum(
                        index.page_lens[excl_arr].astype(np.float64)
                        * np.exp(np.clip(scores_ub[excl_arr] - max_ref, -700.0, 0.0))
                    )
                    denom = w_incl + w_excl
                    if denom > 0.0 and (w_excl / denom) <= eps:
                        break
                    chosen.add(remaining[idx_r])
                kept = np.asarray(sorted(chosen), dtype=np.int32)
            elif len(pinned) + budget >= eligible.size:
                kept = eligible.astype(np.int32)
            else:
                chosen = set(pinned)
                for p in remaining[:budget]:
                    chosen.add(p)
                kept = np.asarray(sorted(chosen), dtype=np.int32)

        tokens_eligible = int(np.sum(index.page_lens[eligible]))
        tokens_kept = int(np.sum(index.page_lens[kept]))
        kv_bytes_per_tok = 2 * index.head_dim * index.elem_bytes
        kv_bytes_full = int(tokens_eligible * kv_bytes_per_tok)
        kv_bytes_read = int(tokens_kept * kv_bytes_per_tok)
        meta_bytes = int(index.metadata_bytes_total)
        kv_bytes_total_read = kv_bytes_read + meta_bytes
        skip_ratio = (
            1.0 - (float(kv_bytes_read) / float(kv_bytes_full))
            if kv_bytes_full > 0
            else 0.0
        )
        byte_red_x = (
            float(kv_bytes_full) / float(kv_bytes_read)
            if kv_bytes_read > 0
            else (float("inf") if kv_bytes_full > 0 else 1.0)
        )
        total_byte_red_x = (
            float(kv_bytes_full) / float(kv_bytes_total_read)
            if kv_bytes_total_read > 0
            else (float("inf") if kv_bytes_full > 0 else 1.0)
        )

        return SparseKvSelection(
            kept_pages=kept,
            scores_ub=scores_ub,
            scores_lb=scores_lb,
            pages_total=n_pages,
            pages_kept=int(kept.size),
            tokens_total=tokens_eligible,
            tokens_kept=tokens_kept,
            kv_bytes_full=kv_bytes_full,
            kv_bytes_read=kv_bytes_read,
            metadata_bytes_read=meta_bytes,
            kv_bytes_total_read=kv_bytes_total_read,
            kv_skip_ratio=float(skip_ratio),
            byte_reduction_x=float(byte_red_x),
            total_byte_reduction_x=float(total_byte_red_x),
            exact_full_scan=bool(kept.size == eligible.size),
        )

    def select_gqa(
        self,
        indices: Sequence[KvPageIndex],
        queries: np.ndarray,
        *,
        budget_pages: int = 8,
        max_q_pos: Optional[int] = None,
        exact_zero_skip: bool = False,
    ) -> list[SparseKvSelection]:
        """Select sparse KV pages per KV head for grouped-query attention."""
        n_kv = len(indices)
        if n_kv == 0:
            raise ValueError("indices must be non-empty")
        q_arr = _validate_finite_array("queries", np.asarray(queries, dtype=np.float64))
        if q_arr.ndim != 2:
            raise ValueError(f"Expected 2D queries [n_q_heads, d], got shape {q_arr.shape}")
        n_q = int(q_arr.shape[0])
        if n_q % n_kv != 0:
            raise ValueError(
                f"n_q_heads ({n_q}) must be divisible by n_kv_heads ({n_kv})"
            )
        group = n_q // n_kv
        return [
            self.select(
                indices[h],
                q_arr[h * group : (h + 1) * group],
                budget_pages=budget_pages,
                max_q_pos=max_q_pos,
                exact_zero_skip=exact_zero_skip,
            )
            for h in range(n_kv)
        ]

    def attend(
        self,
        index: KvPageIndex,
        keys: np.ndarray,
        values: np.ndarray,
        query: np.ndarray,
        *,
        budget_pages: int = 8,
        sink_pages: Optional[int] = None,
        local_pages: Optional[int] = None,
        max_q_pos: Optional[int] = None,
        exact_zero_skip: bool = False,
        cert_eps_mass: Optional[float] = None,
        compute_metrics: bool = True,
    ) -> SparseKvAttentionResult:
        """Compute sparse paged attention reading only kept pages and audit fidelity."""
        k_arr = _validate_finite_array("keys", np.asarray(keys, dtype=np.float64))
        v_arr = _validate_finite_array("values", np.asarray(values, dtype=np.float64))
        q_in = _validate_finite_array("query", np.asarray(query, dtype=np.float64))
        if k_arr.shape != (index.num_tokens, index.head_dim):
            raise ValueError(
                f"keys shape {k_arr.shape} != expected {(index.num_tokens, index.head_dim)}"
            )
        if v_arr.ndim != 2 or int(v_arr.shape[0]) != index.num_tokens:
            raise ValueError(
                f"values shape {v_arr.shape} must have first dim {index.num_tokens}"
            )
        is_single = q_in.ndim == 1
        q_2d = q_in[None, :] if is_single else q_in
        sel = self.select(
            index,
            q_2d,
            budget_pages=budget_pages,
            sink_pages=sink_pages,
            local_pages=local_pages,
            max_q_pos=max_q_pos,
            exact_zero_skip=exact_zero_skip,
            cert_eps_mass=cert_eps_mass,
        )
        v_dim = int(v_arr.shape[1])
        if index.num_tokens == 0 or sel.kept_pages.size == 0:
            zero_out = np.zeros((v_dim,) if is_single else (q_2d.shape[0], v_dim), dtype=np.float32)
            return SparseKvAttentionResult(
                output=zero_out,
                selection=sel,
                attn_recall_top_pages=1.0,
                softmax_mass_captured=1.0,
                cos_sim=1.0,
                max_abs_err=0.0,
            )

        tok_indices_list: list[np.ndarray] = []
        for p in sel.kept_pages:
            s = int(index.page_starts[p])
            e = s + int(index.page_lens[p])
            if max_q_pos is not None:
                e = min(e, int(max_q_pos) + 1)
            if e > s:
                tok_indices_list.append(np.arange(s, e, dtype=np.int32))
        if not tok_indices_list:
            zero_out = np.zeros((v_dim,) if is_single else (q_2d.shape[0], v_dim), dtype=np.float32)
            return SparseKvAttentionResult(
                output=zero_out,
                selection=sel,
                attn_recall_top_pages=1.0,
                softmax_mass_captured=1.0,
                cos_sim=1.0,
                max_abs_err=0.0,
            )
        kept_tok_idx = np.concatenate(tok_indices_list)
        inv_sqrt_d = 1.0 / math.sqrt(float(index.head_dim))

        k_kept = k_arr[kept_tok_idx]
        v_kept = v_arr[kept_tok_idx]
        out_heads = np.empty((q_2d.shape[0], v_dim), dtype=np.float64)
        for h in range(q_2d.shape[0]):
            scores = (k_kept @ q_2d[h]) * inv_sqrt_d
            probs = _softmax_stable(scores)
            out_heads[h] = probs @ v_kept

        recall = 1.0
        mass_cap = 1.0
        cos = 1.0
        max_err = 0.0
        if compute_metrics:
            end_lim = index.num_tokens if max_q_pos is None else min(index.num_tokens, int(max_q_pos) + 1)
            ref_k = k_arr[:end_lim]
            ref_v = v_arr[:end_lim]
            ref_heads = np.empty_like(out_heads)
            kept_tok_set_mask = np.zeros((end_lim,), dtype=bool)
            valid_kept = kept_tok_idx[kept_tok_idx < end_lim]
            kept_tok_set_mask[valid_kept] = True
            kept_page_set = {int(p) for p in sel.kept_pages}
            head_recalls: list[float] = []
            head_masses: list[float] = []
            for h in range(q_2d.shape[0]):
                ref_scores = (ref_k @ q_2d[h]) * inv_sqrt_d
                ref_probs = _softmax_stable(ref_scores)
                ref_heads[h] = ref_probs @ ref_v
                head_masses.append(float(np.sum(ref_probs[kept_tok_set_mask])))
                page_mass = np.zeros((index.num_pages,), dtype=np.float64)
                for p in range(index.num_pages):
                    s = int(index.page_starts[p])
                    e = min(end_lim, s + int(index.page_lens[p]))
                    if e > s:
                        page_mass[p] = float(np.sum(ref_probs[s:e]))
                top_n = min(int(sel.kept_pages.size), int(np.count_nonzero(page_mass > 0.0)))
                if top_n > 0:
                    true_top = set(int(p) for p in np.argsort(-page_mass)[:top_n])
                    head_recalls.append(float(len(true_top & kept_page_set)) / float(len(true_top)))
                else:
                    head_recalls.append(1.0)
            recall = float(np.mean(head_recalls))
            mass_cap = float(np.mean(head_masses))
            cos = _cosine_similarity(out_heads, ref_heads)
            max_err = float(np.max(np.abs(out_heads - ref_heads)))

        out = out_heads[0].astype(np.float32) if is_single else out_heads.astype(np.float32)
        return SparseKvAttentionResult(
            output=out,
            selection=sel,
            attn_recall_top_pages=recall,
            softmax_mass_captured=mass_cap,
            cos_sim=cos,
            max_abs_err=max_err,
        )


# ---------------------------------------------------------------------------
# 2. Pre-RoPE Low-Rank Key Sketch + Sparse Value Gather
# ---------------------------------------------------------------------------
@dataclass
class ShadowKvResult:
    """Result and byte/fidelity report for low-rank key sketch + sparse V gather."""

    output: np.ndarray
    selected_indices: np.ndarray
    tokens_total: int
    tokens_kept: int
    v_bytes_full: int
    v_bytes_read: int
    v_skip_ratio: float
    sketch_k_bytes: int
    full_k_bytes: int
    sketch_byte_reduction_x: float
    kv_bytes_full: int
    kv_bytes_read: int
    total_byte_reduction_x: float
    softmax_mass_captured: float
    cos_sim: float
    max_abs_err: float


class LowRankKeySketch:
    """Factorized pre-RoPE key sketch ``K ~= (U_r * S_r) @ V_r`` with exact outliers."""

    def __init__(
        self,
        u_s: np.ndarray,
        v_r: np.ndarray,
        outlier_indices: np.ndarray,
        outlier_keys: np.ndarray,
        *,
        num_tokens: int,
        head_dim: int,
        rank: int,
        sink_tokens: int,
        local_tokens: int,
        elem_bytes_full: int,
        sketch_elem_bytes: int,
    ) -> None:
        self.u_s = u_s
        self.v_r = v_r
        self.outlier_indices = outlier_indices
        self.outlier_keys = outlier_keys
        self.num_tokens = int(num_tokens)
        self.head_dim = int(head_dim)
        self.rank = int(rank)
        self.sink_tokens = int(sink_tokens)
        self.local_tokens = int(local_tokens)
        self.elem_bytes_full = int(elem_bytes_full)
        self.sketch_elem_bytes = int(sketch_elem_bytes)

    @property
    def full_k_bytes(self) -> int:
        return int(self.num_tokens * self.head_dim * self.elem_bytes_full)

    @property
    def sketch_k_bytes(self) -> int:
        m = int(self.outlier_indices.size)
        data_b = (self.num_tokens * self.rank + self.rank * self.head_dim + m * self.head_dim) * self.sketch_elem_bytes
        idx_b = m * 4
        return int(data_b + idx_b)

    @property
    def sketch_byte_reduction_x(self) -> float:
        sk = self.sketch_k_bytes
        if sk <= 0:
            return float("inf") if self.full_k_bytes > 0 else 1.0
        return float(self.full_k_bytes) / float(sk)

    @classmethod
    def fit(
        cls,
        keys: np.ndarray,
        rank: int = 16,
        *,
        outlier_count: int = 0,
        sink_tokens: int = 4,
        local_tokens: int = 16,
        elem_bytes_full: int = 4,
        sketch_elem_bytes: int = 2,
    ) -> LowRankKeySketch:
        """Fit a truncated-SVD key sketch and capture highest-residual exact rows."""
        k_arr = _validate_finite_array("keys", np.asarray(keys, dtype=np.float64))
        if k_arr.ndim != 2:
            raise ValueError(f"Expected 2D keys [N, d], got shape {k_arr.shape}")
        n_tok, d = int(k_arr.shape[0]), int(k_arr.shape[1])
        if d <= 0:
            raise ValueError(f"head_dim must be positive, got {d}")
        req_r = max(1, int(rank))
        sp = max(0, int(sink_tokens))
        lp = max(0, int(local_tokens))
        eb = max(1, int(elem_bytes_full))
        sb = max(1, int(sketch_elem_bytes))

        if n_tok == 0:
            return cls(
                u_s=np.empty((0, 0), dtype=np.float32),
                v_r=np.empty((0, d), dtype=np.float32),
                outlier_indices=np.empty((0,), dtype=np.int32),
                outlier_keys=np.empty((0, d), dtype=np.float32),
                num_tokens=0,
                head_dim=d,
                rank=0,
                sink_tokens=sp,
                local_tokens=lp,
                elem_bytes_full=eb,
                sketch_elem_bytes=sb,
            )

        r = min(req_r, n_tok, d)
        u, s, vt = np.linalg.svd(k_arr, full_matrices=False)
        u_s = (u[:, :r] * s[:r]).astype(np.float32)
        v_r = vt[:r, :].astype(np.float32)

        m = min(max(0, int(outlier_count)), n_tok)
        if m > 0:
            k_hat = u_s.astype(np.float64) @ v_r.astype(np.float64)
            res = np.linalg.norm(k_arr - k_hat, axis=-1)
            out_idx = np.sort(np.argsort(-res)[:m]).astype(np.int32)
            out_keys = k_arr[out_idx].astype(np.float32)
        else:
            out_idx = np.empty((0,), dtype=np.int32)
            out_keys = np.empty((0, d), dtype=np.float32)

        return cls(
            u_s=u_s,
            v_r=v_r,
            outlier_indices=out_idx,
            outlier_keys=out_keys,
            num_tokens=n_tok,
            head_dim=d,
            rank=r,
            sink_tokens=sp,
            local_tokens=lp,
            elem_bytes_full=eb,
            sketch_elem_bytes=sb,
        )

    def attend(
        self,
        query: np.ndarray,
        values: np.ndarray,
        *,
        top_k: int = 32,
        sink_tokens: Optional[int] = None,
        local_tokens: Optional[int] = None,
        max_q_pos: Optional[int] = None,
        compute_metrics: bool = True,
        ref_keys: Optional[np.ndarray] = None,
    ) -> ShadowKvResult:
        """Score in the rank-r key subspace and gather V only for selected tokens."""
        q_arr = _validate_finite_array("query", np.asarray(query, dtype=np.float64)).ravel()
        v_arr = _validate_finite_array("values", np.asarray(values, dtype=np.float64))
        if q_arr.size != self.head_dim:
            raise ValueError(f"query size {q_arr.size} != head_dim {self.head_dim}")
        if v_arr.ndim != 2 or int(v_arr.shape[0]) != self.num_tokens:
            raise ValueError(
                f"values shape {v_arr.shape} must have first dim {self.num_tokens}"
            )
        k_budget = max(0, int(top_k))
        v_dim = int(v_arr.shape[1])

        if self.num_tokens == 0:
            return ShadowKvResult(
                output=np.zeros((v_dim,), dtype=np.float32),
                selected_indices=np.empty((0,), dtype=np.int32),
                tokens_total=0,
                tokens_kept=0,
                v_bytes_full=0,
                v_bytes_read=0,
                v_skip_ratio=0.0,
                sketch_k_bytes=0,
                full_k_bytes=0,
                sketch_byte_reduction_x=1.0,
                kv_bytes_full=0,
                kv_bytes_read=0,
                total_byte_reduction_x=1.0,
                softmax_mass_captured=1.0,
                cos_sim=1.0,
                max_abs_err=0.0,
            )

        end_lim = self.num_tokens if max_q_pos is None else min(self.num_tokens, int(max_q_pos) + 1)
        end_lim = max(0, end_lim)
        if end_lim == 0:
            v_full = int(self.num_tokens * v_dim * self.elem_bytes_full)
            kv_full = self.full_k_bytes + v_full
            return ShadowKvResult(
                output=np.zeros((v_dim,), dtype=np.float32),
                selected_indices=np.empty((0,), dtype=np.int32),
                tokens_total=0,
                tokens_kept=0,
                v_bytes_full=0,
                v_bytes_read=0,
                v_skip_ratio=1.0,
                sketch_k_bytes=self.sketch_k_bytes,
                full_k_bytes=self.full_k_bytes,
                sketch_byte_reduction_x=self.sketch_byte_reduction_x,
                kv_bytes_full=kv_full,
                kv_bytes_read=self.sketch_k_bytes,
                total_byte_reduction_x=(
                    float(kv_full) / float(self.sketch_k_bytes) if self.sketch_k_bytes > 0 else float("inf")
                ),
                softmax_mass_captured=1.0,
                cos_sim=1.0,
                max_abs_err=0.0,
            )

        inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))
        q_r = self.v_r.astype(np.float64) @ q_arr
        scores = (self.u_s[:end_lim].astype(np.float64) @ q_r) * inv_sqrt_d

        valid_out_mask = self.outlier_indices < end_lim
        valid_out_idx = self.outlier_indices[valid_out_mask]
        if valid_out_idx.size > 0:
            exact_out_scores = (self.outlier_keys[valid_out_mask].astype(np.float64) @ q_arr) * inv_sqrt_d
            scores[valid_out_idx] = exact_out_scores

        sp = self.sink_tokens if sink_tokens is None else max(0, int(sink_tokens))
        lp = self.local_tokens if local_tokens is None else max(0, int(local_tokens))
        pinned: set[int] = set(int(i) for i in range(min(sp, end_lim)))
        if lp > 0:
            pinned.update(int(i) for i in range(max(0, end_lim - lp), end_lim))
        pinned.update(int(i) for i in valid_out_idx)

        remaining = [i for i in range(end_lim) if i not in pinned]
        remaining.sort(key=lambda i: (-float(scores[i]), i))
        chosen = set(pinned)
        for i in remaining[:k_budget]:
            chosen.add(i)
        sel = np.asarray(sorted(chosen), dtype=np.int32)

        probs = _softmax_stable(scores[sel])
        out = probs @ v_arr[sel]

        v_bytes_full = int(end_lim * v_dim * self.elem_bytes_full)
        v_bytes_read = int(sel.size * v_dim * self.elem_bytes_full)
        v_skip_ratio = 1.0 - (float(v_bytes_read) / float(v_bytes_full)) if v_bytes_full > 0 else 0.0
        full_k = int(end_lim * self.head_dim * self.elem_bytes_full)
        kv_full = full_k + v_bytes_full
        kv_read = self.sketch_k_bytes + v_bytes_read
        total_red_x = float(kv_full) / float(kv_read) if kv_read > 0 else float("inf")

        mass_cap = 1.0
        cos = 1.0
        max_err = 0.0
        if compute_metrics:
            if ref_keys is not None:
                rk = np.asarray(ref_keys, dtype=np.float64)[:end_lim]
                ref_scores = (rk @ q_arr) * inv_sqrt_d
            else:
                rk_hat = self.u_s[:end_lim].astype(np.float64) @ self.v_r.astype(np.float64)
                ref_scores = (rk_hat @ q_arr) * inv_sqrt_d
                if valid_out_idx.size > 0:
                    ref_scores[valid_out_idx] = (
                        self.outlier_keys[valid_out_mask].astype(np.float64) @ q_arr
                    ) * inv_sqrt_d
            ref_probs = _softmax_stable(ref_scores)
            ref_out = ref_probs @ v_arr[:end_lim]
            mass_cap = float(np.sum(ref_probs[sel]))
            cos = _cosine_similarity(out, ref_out)
            max_err = float(np.max(np.abs(out - ref_out)))

        return ShadowKvResult(
            output=out.astype(np.float32),
            selected_indices=sel,
            tokens_total=end_lim,
            tokens_kept=int(sel.size),
            v_bytes_full=v_bytes_full,
            v_bytes_read=v_bytes_read,
            v_skip_ratio=float(v_skip_ratio),
            sketch_k_bytes=self.sketch_k_bytes,
            full_k_bytes=full_k,
            sketch_byte_reduction_x=(
                float(full_k) / float(self.sketch_k_bytes)
                if self.sketch_k_bytes > 0
                else float("inf")
            ),
            kv_bytes_full=kv_full,
            kv_bytes_read=kv_read,
            total_byte_reduction_x=float(total_red_x),
            softmax_mass_captured=mass_cap,
            cos_sim=cos,
            max_abs_err=max_err,
        )


# ---------------------------------------------------------------------------
# 3. Online Activation-Sparsity Column/Neuron Predictor
# ---------------------------------------------------------------------------
@dataclass
class FidelityCertificate:
    """Measured fidelity certificate emitted for every sparse FFN evaluation."""

    exact_mode: bool
    max_abs_err: float
    cos_sim: float
    predicted_recall: float
    support_recall: float
    dropped_nonzeros: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SparseFfnResult:
    """Result and weight-byte-skip telemetry for sparse column FFN execution."""

    y: np.ndarray
    active_indices: np.ndarray
    active_neurons: int
    total_neurons: int
    weight_bytes_full: int
    weight_bytes_read: int
    bytes_skipped_ratio: float
    byte_reduction_x: float
    exact_mode: bool
    certificate: FidelityCertificate


class OnlineSparsityPredictor:
    """Online hot-neuron EMA + contextual ridge/LMS activation predictor.

    Default ``tau == 0.0`` with ``keep_k is None`` operates in strictly exact
    zero-skip mode (skips only provably zero activations ``h[n] == 0.0``).
    Opt-in ``tau > 0.0`` or ``keep_k`` skips small or predicted-cold neurons
    and reports measured weight-bytes-skipped and fidelity certificates.
    """

    def __init__(
        self,
        input_dim: int,
        inter_dim: int,
        *,
        tau: float = 0.0,
        ema_decay: float = 0.90,
        hot_fraction: float = 0.25,
        proj_dim: int = 32,
        learning_rate: float = 0.15,
        min_warmup_steps: int = 4,
        seed: int = 1337,
    ) -> None:
        in_d = int(input_dim)
        mid_d = int(inter_dim)
        if in_d <= 0 or mid_d <= 0:
            raise ValueError("input_dim and inter_dim must be positive")
        if float(tau) < 0.0 or not math.isfinite(float(tau)):
            raise ValueError(f"tau must be finite and >= 0.0, got {tau}")
        decay = float(ema_decay)
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"ema_decay must lie in [0, 1), got {ema_decay}")
        hf = float(hot_fraction)
        if not (0.0 <= hf <= 1.0):
            raise ValueError(f"hot_fraction must lie in [0, 1], got {hot_fraction}")

        self.input_dim = in_d
        self.inter_dim = mid_d
        self.tau = float(tau)
        self.ema_decay = decay
        self.hot_fraction = hf
        self.proj_dim = min(max(1, int(proj_dim)), in_d)
        self.learning_rate = max(1e-4, float(learning_rate))
        self.min_warmup_steps = max(0, int(min_warmup_steps))
        self.steps_observed = 0

        rng = np.random.default_rng(int(seed))
        proj = rng.standard_normal((self.proj_dim, in_d), dtype=np.float64)
        proj /= math.sqrt(float(in_d))
        self._proj = proj.astype(np.float32)
        self._w_pred = np.zeros((mid_d, self.proj_dim), dtype=np.float32)
        self.hot_ema = np.zeros((mid_d,), dtype=np.float32)
        self.mag_ema = np.zeros((mid_d,), dtype=np.float32)

    def _project_x(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64).ravel()
        xp = self._proj.astype(np.float64) @ xv
        nrm = float(np.linalg.norm(xp))
        if nrm > 1e-8:
            xp = xp / nrm
        return xp

    def observe(self, x: np.ndarray, h: np.ndarray) -> None:
        """Update online hot-neuron EMA and contextual predictor from ``(x, h)``."""
        xv = _validate_finite_array("x", np.asarray(x, dtype=np.float64)).ravel()
        hv = _validate_finite_array("h", np.asarray(h, dtype=np.float64)).ravel()
        if xv.size != self.input_dim:
            raise ValueError(f"x size {xv.size} != input_dim {self.input_dim}")
        if hv.size != self.inter_dim:
            raise ValueError(f"h size {hv.size} != inter_dim {self.inter_dim}")

        abs_h = np.abs(hv)
        active = (abs_h > self.tau).astype(np.float64)
        if self.steps_observed == 0:
            self.hot_ema = active.astype(np.float32)
            self.mag_ema = abs_h.astype(np.float32)
        else:
            d = self.ema_decay
            self.hot_ema = (d * self.hot_ema.astype(np.float64) + (1.0 - d) * active).astype(np.float32)
            self.mag_ema = (d * self.mag_ema.astype(np.float64) + (1.0 - d) * abs_h).astype(np.float32)

        xp = self._project_x(xv)
        pred = self._w_pred.astype(np.float64) @ xp
        err = abs_h - pred
        # Normalized LMS update (stable regardless of activation scale).
        self._w_pred = (
            self._w_pred.astype(np.float64) + self.learning_rate * err[:, None] * xp[None, :]
        ).astype(np.float32)
        self.steps_observed += 1

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        """Predict non-negative activation magnitudes for each intermediate neuron."""
        xv = _validate_finite_array("x", np.asarray(x, dtype=np.float64)).ravel()
        if xv.size != self.input_dim:
            raise ValueError(f"x size {xv.size} != input_dim {self.input_dim}")
        xp = self._project_x(xv)
        ctx = np.maximum(0.0, self._w_pred.astype(np.float64) @ xp)
        return 0.7 * ctx + 0.3 * self.mag_ema.astype(np.float64)

    def select_active(
        self,
        x: np.ndarray,
        h: Optional[np.ndarray] = None,
        *,
        keep_k: Optional[int] = None,
    ) -> np.ndarray:
        """Select active neuron indices via exact zero-skip, threshold, or online top-K."""
        if keep_k is not None:
            kk = int(keep_k)
            if kk < 0:
                raise ValueError(f"keep_k must be non-negative, got {keep_k}")
            kk = min(kk, self.inter_dim)
            if self.steps_observed < self.min_warmup_steps:
                # Fail open during warmup so unseen neurons are never silently dropped.
                if h is not None:
                    hv = _validate_finite_array("h", np.asarray(h, dtype=np.float64)).ravel()
                    return np.flatnonzero(np.abs(hv) > self.tau).astype(np.int32)
                return np.arange(self.inter_dim, dtype=np.int32)
            if kk == 0:
                return np.empty((0,), dtype=np.int32)
            if kk >= self.inter_dim:
                return np.arange(self.inter_dim, dtype=np.int32)

            hot_k = min(kk, int(math.ceil(self.hot_fraction * float(kk))))
            hot_order = np.argsort(-self.hot_ema.astype(np.float64), kind="stable")
            chosen = set(int(i) for i in hot_order[:hot_k])
            if len(chosen) < kk:
                scores = self.predict_scores(x)
                pred_order = np.argsort(-scores, kind="stable")
                for idx in pred_order:
                    ii = int(idx)
                    if ii not in chosen:
                        chosen.add(ii)
                        if len(chosen) >= kk:
                            break
            return np.asarray(sorted(chosen), dtype=np.int32)

        if h is None:
            raise ValueError("h is required when keep_k is None")
        hv = _validate_finite_array("h", np.asarray(h, dtype=np.float64)).ravel()
        if hv.size != self.inter_dim:
            raise ValueError(f"h size {hv.size} != inter_dim {self.inter_dim}")
        return np.flatnonzero(np.abs(hv) > self.tau).astype(np.int32)

    def apply_down_proj(
        self,
        w_down: np.ndarray,
        x: np.ndarray,
        h: np.ndarray,
        *,
        keep_k: Optional[int] = None,
        weight_elem_bytes: int = 2,
        observe_after: bool = False,
    ) -> SparseFfnResult:
        """Compute ``W_down @ h`` reading only selected columns and emit a certificate."""
        w_arr = _validate_finite_array("w_down", np.asarray(w_down, dtype=np.float32))
        if w_arr.ndim != 2 or int(w_arr.shape[1]) != self.inter_dim:
            raise ValueError(
                f"w_down shape {w_arr.shape} must have second dim {self.inter_dim}"
            )
        hv = _validate_finite_array("h", np.asarray(h, dtype=np.float32)).ravel()
        if hv.size != self.inter_dim:
            raise ValueError(f"h size {hv.size} != inter_dim {self.inter_dim}")
        eb = max(1, int(weight_elem_bytes))
        out_dim = int(w_arr.shape[0])

        active_idx = self.select_active(x, hv, keep_k=keep_k)
        # In exact tau == 0.0 mode, never drop non-zero elements.
        exact_mode = (self.tau == 0.0) and (
            keep_k is None or self.steps_observed < self.min_warmup_steps
        )
        if active_idx.size == 0:
            y = np.zeros((out_dim,), dtype=np.float32)
        else:
            # Explicit column-gather dot product matches skipping cold weight columns.
            y = (w_arr[:, active_idx].astype(np.float64) @ hv[active_idx].astype(np.float64)).astype(np.float32)

        w_full_b = int(out_dim * self.inter_dim * eb)
        w_read_b = int(out_dim * int(active_idx.size) * eb)
        skip_ratio = 1.0 - (float(w_read_b) / float(w_full_b)) if w_full_b > 0 else 0.0
        red_x = (
            float(w_full_b) / float(w_read_b)
            if w_read_b > 0
            else (float("inf") if w_full_b > 0 else 1.0)
        )

        # Compute exact dense reference for honest fidelity certification.
        y_ref = (w_arr.astype(np.float64) @ hv.astype(np.float64)).astype(np.float32)
        max_err = float(np.max(np.abs(y.astype(np.float64) - y_ref.astype(np.float64)))) if y.size > 0 else 0.0
        cos = _cosine_similarity(y, y_ref)

        abs_h = np.abs(hv.astype(np.float64))
        total_nz = int(np.count_nonzero(abs_h > 0.0))
        sel_mask = np.zeros((self.inter_dim,), dtype=bool)
        sel_mask[active_idx] = True
        dropped_nz = int(np.count_nonzero((abs_h > 0.0) & (~sel_mask)))
        mass_total = float(np.sum(abs_h))
        mass_kept = float(np.sum(abs_h[active_idx])) if active_idx.size > 0 else 0.0
        mass_recall = (mass_kept / mass_total) if mass_total > 0.0 else 1.0
        if total_nz == 0:
            support_recall = 1.0
        elif keep_k is not None and keep_k < total_nz:
            oracle_top = set(int(i) for i in np.argsort(-abs_h, kind="stable")[: int(keep_k)])
            support_recall = float(len(oracle_top & set(int(i) for i in active_idx))) / float(len(oracle_top))
        else:
            support_recall = float(total_nz - dropped_nz) / float(total_nz)

        cert = FidelityCertificate(
            exact_mode=bool(exact_mode and dropped_nz == 0),
            max_abs_err=max_err,
            cos_sim=cos,
            predicted_recall=float(mass_recall),
            support_recall=float(support_recall),
            dropped_nonzeros=dropped_nz,
        )
        if observe_after:
            self.observe(x, hv)

        return SparseFfnResult(
            y=y,
            active_indices=active_idx,
            active_neurons=int(active_idx.size),
            total_neurons=self.inter_dim,
            weight_bytes_full=w_full_b,
            weight_bytes_read=w_read_b,
            bytes_skipped_ratio=float(skip_ratio),
            byte_reduction_x=float(red_x),
            exact_mode=cert.exact_mode,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# 4. Sub-4-Bit LUT Matmul Accounting & Reference Kernels
# ---------------------------------------------------------------------------
@dataclass
class LutMatmulAudit:
    """Measured byte-reduction and accuracy audit for a packed LUT matrix."""

    scheme: str
    rows: int
    cols: int
    padded_cols: int
    packed_bytes: int
    bpw: float
    raw_bytes_f16: int
    raw_bytes_bf16: int
    byte_reduction_vs_fp16_x: float
    byte_reduction_vs_bf16_x: float
    lut_vs_dequant_max_abs_err: float
    dequant_cos_sim: float
    dequant_max_abs_err: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_ue8m0(exp_u8: np.ndarray) -> np.ndarray:
    """Decode UE8M0 biased exponent bytes to float32 scale with ``255 -> 0.0``."""
    e = np.asarray(exp_u8, dtype=np.uint8)
    out = np.zeros(e.shape, dtype=np.float32)
    valid = e < 255
    if bool(np.any(valid)):
        out[valid] = np.ldexp(np.ones(int(np.count_nonzero(valid)), dtype=np.float32), e[valid].astype(np.int32) - 127)
    return out


class LutQuantMatrix:
    """Packed sub-4-bit matrix with real byte-indexed partial-sum LUT matmul.

    Supported schemes:
      - ``i2_s``   : Ternary ``{-1, 0, +1}`` 4 trits/byte (``{00:0, 01:+1, 10:-1}``)
                     with FP32 scale per block-128 (2.25 bpw) or per row (~2.0 bpw).
      - ``tmac_q2``: 2-bit group-32 packed bytes (4 weights/byte) with FP16 scale
                     (2.5 bpw symmetric ``code - 1.5``, or 3.0 bpw asymmetric with
                     explicit FP16 zero-point).
      - ``mxfp4``  : Block-32 E2M1 + UE8M0 (17 B / 32 elems = 4.25 bpw,
                     ``e == 255`` safely decoded as ``0.0``).
    """

    def __init__(
        self,
        *,
        scheme: str,
        rows: int,
        cols: int,
        padded_cols: int,
        block_size: int,
        packed_data: np.ndarray,
        scales: np.ndarray,
        zeros: Optional[np.ndarray] = None,
        asymmetric: bool = False,
    ) -> None:
        self.scheme = str(scheme)
        self.rows = int(rows)
        self.cols = int(cols)
        self.padded_cols = int(padded_cols)
        self.block_size = int(block_size)
        self.packed_data = packed_data
        self.scales = scales
        self.zeros = zeros
        self.asymmetric = bool(asymmetric)

    @property
    def packed_bytes(self) -> int:
        total = int(self.packed_data.nbytes + self.scales.nbytes)
        if self.zeros is not None:
            total += int(self.zeros.nbytes)
        return total

    @property
    def raw_bytes_f16(self) -> int:
        return int(self.rows * self.cols * 2)

    @property
    def raw_bytes_bf16(self) -> int:
        return int(self.rows * self.cols * 2)

    @property
    def bpw(self) -> float:
        elems = self.rows * self.cols
        if elems <= 0:
            return 0.0
        return (8.0 * float(self.packed_bytes)) / float(elems)

    @property
    def byte_reduction_vs_fp16_x(self) -> float:
        pb = self.packed_bytes
        if pb <= 0:
            return 1.0
        return float(self.raw_bytes_f16) / float(pb)

    @property
    def byte_reduction_vs_bf16_x(self) -> float:
        pb = self.packed_bytes
        if pb <= 0:
            return 1.0
        return float(self.raw_bytes_bf16) / float(pb)

    @classmethod
    def from_float(
        cls,
        weight: np.ndarray,
        scheme: str = "i2_s",
        *,
        block_size: int = 128,
        asymmetric: bool = False,
    ) -> LutQuantMatrix:
        """Pack a 2D float matrix into ``i2_s``, ``tmac_q2``, or ``mxfp4`` format."""
        w = _validate_finite_array("weight", np.asarray(weight, dtype=np.float32))
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
        rows, cols = int(w.shape[0]), int(w.shape[1])
        if rows <= 0 or cols <= 0:
            raise ValueError("weight dimensions must be positive")
        sch = str(scheme).strip().lower()

        if sch == "i2_s":
            if block_size == 0:
                align = 4
                pad_cols = ((cols + align - 1) // align) * align
                eff_bs = pad_cols
            else:
                bs = int(block_size)
                if bs <= 0 or bs % 4 != 0:
                    raise ValueError(f"i2_s block_size must be 0 (row) or positive multiple of 4, got {block_size}")
                pad_cols = ((cols + bs - 1) // bs) * bs
                eff_bs = bs
            wp = np.pad(w, ((0, 0), (0, pad_cols - cols)), mode="constant") if pad_cols != cols else w
            n_blocks = pad_cols // eff_bs
            wb = wp.reshape(rows, n_blocks, eff_bs)
            absmean = np.mean(np.abs(wb), axis=-1, keepdims=True)
            inv = np.divide(np.float32(1.0), absmean, out=np.zeros_like(absmean), where=(absmean > 0.0))
            trits = np.clip(np.rint(wb * inv), -1.0, 1.0).astype(np.int8)
            # Least-squares optimal block scale recovers pure ternary sources exactly.
            t_f = trits.astype(np.float32)
            num = np.sum(wb * t_f, axis=-1)
            den = np.sum(t_f * t_f, axis=-1)
            scales = np.divide(num, den, out=np.zeros_like(num), where=(den > 0.0)).astype(np.float32)
            codes = np.where(trits == 1, 1, np.where(trits == -1, 2, 0)).astype(np.uint8)
            c4 = codes.reshape(rows, pad_cols // 4, 4)
            packed = (
                (c4[:, :, 0] << np.uint8(6))
                | (c4[:, :, 1] << np.uint8(4))
                | (c4[:, :, 2] << np.uint8(2))
                | c4[:, :, 3]
            ).astype(np.uint8)
            return cls(
                scheme="i2_s",
                rows=rows,
                cols=cols,
                padded_cols=pad_cols,
                block_size=eff_bs,
                packed_data=packed,
                scales=scales,
            )

        if sch == "tmac_q2":
            bs = 32
            pad_cols = ((cols + bs - 1) // bs) * bs
            wp = np.pad(w, ((0, 0), (0, pad_cols - cols)), mode="constant") if pad_cols != cols else w
            n_blocks = pad_cols // bs
            wb = wp.reshape(rows, n_blocks, bs)
            if asymmetric:
                wmin = np.min(wb, axis=-1)
                wmax = np.max(wb, axis=-1)
                span = wmax - wmin
                scales = (span / np.float32(3.0)).astype(np.float16)
                zeros = wmin.astype(np.float16)
                s_f = scales.astype(np.float32)[..., None]
                z_f = zeros.astype(np.float32)[..., None]
                inv = np.divide(np.float32(1.0), s_f, out=np.zeros_like(s_f), where=(s_f > 0.0))
                codes = np.clip(np.rint((wb - z_f) * inv), 0, 3).astype(np.uint8)
            else:
                amax = np.max(np.abs(wb), axis=-1)
                scales = (amax / np.float32(1.5)).astype(np.float16)
                zeros = None
                s_f = scales.astype(np.float32)[..., None]
                inv = np.divide(np.float32(1.0), s_f, out=np.zeros_like(s_f), where=(s_f > 0.0))
                codes = np.clip(np.rint(wb * inv + np.float32(1.5)), 0, 3).astype(np.uint8)
            c4 = codes.reshape(rows, pad_cols // 4, 4)
            packed = (
                (c4[:, :, 0] << np.uint8(6))
                | (c4[:, :, 1] << np.uint8(4))
                | (c4[:, :, 2] << np.uint8(2))
                | c4[:, :, 3]
            ).astype(np.uint8)
            return cls(
                scheme="tmac_q2",
                rows=rows,
                cols=cols,
                padded_cols=pad_cols,
                block_size=bs,
                packed_data=packed,
                scales=scales,
                zeros=zeros,
                asymmetric=asymmetric,
            )

        if sch == "mxfp4":
            bs = 32
            pad_cols = ((cols + bs - 1) // bs) * bs
            wp = np.pad(w, ((0, 0), (0, pad_cols - cols)), mode="constant") if pad_cols != cols else w
            n_blocks = pad_cols // bs
            wb = wp.reshape(rows, n_blocks, bs)
            amax = np.max(np.abs(wb), axis=-1)
            exp_u8 = np.zeros((rows, n_blocks), dtype=np.uint8)
            nz = amax > 0.0
            if bool(np.any(nz)):
                raw_e = np.ceil(np.log2(amax[nz] / np.float32(6.0))) + 127.0
                exp_u8[nz] = np.clip(raw_e, 0.0, 254.0).astype(np.uint8)
            scales_f32 = _decode_ue8m0(exp_u8)
            inv_s = np.divide(np.float32(1.0), scales_f32, out=np.zeros_like(scales_f32), where=(scales_f32 > 0.0))
            normed = wb * inv_s[..., None]
            signs = (normed < 0.0).astype(np.uint8) << np.uint8(3)
            mags = np.abs(normed)[..., None]
            diffs = np.abs(mags - _E2M1_MAG[None, None, None, :])
            mag_idx = np.argmin(diffs, axis=-1).astype(np.uint8)
            nibbles = (signs | mag_idx).reshape(rows, pad_cols // 2, 2)
            packed = (nibbles[:, :, 0] | (nibbles[:, :, 1] << np.uint8(4))).astype(np.uint8)
            return cls(
                scheme="mxfp4",
                rows=rows,
                cols=cols,
                padded_cols=pad_cols,
                block_size=bs,
                packed_data=packed,
                scales=exp_u8,
            )

        raise ValueError(f"Unsupported LutQuantMatrix scheme {scheme!r}")

    def dequant_f32(self, *, strip_pad: bool = True) -> np.ndarray:
        """Dequantize packed bytes back to FP32 for reference/parity checks."""
        if self.scheme == "i2_s":
            b = self.packed_data
            c0 = (b >> 6) & 0x03
            c1 = (b >> 4) & 0x03
            c2 = (b >> 2) & 0x03
            c3 = b & 0x03
            trits = _TRIT_CODE_TO_VAL[np.stack([c0, c1, c2, c3], axis=-1).reshape(self.rows, self.padded_cols)]
            n_blocks = self.padded_cols // self.block_size
            out = (trits.reshape(self.rows, n_blocks, self.block_size) * self.scales[..., None]).reshape(
                self.rows, self.padded_cols
            )
            return out[:, : self.cols].astype(np.float32) if strip_pad else out.astype(np.float32)

        if self.scheme == "tmac_q2":
            b = self.packed_data
            c0 = (b >> 6) & 0x03
            c1 = (b >> 4) & 0x03
            c2 = (b >> 2) & 0x03
            c3 = b & 0x03
            q = np.stack([c0, c1, c2, c3], axis=-1).reshape(self.rows, self.padded_cols).astype(np.float32)
            n_blocks = self.padded_cols // self.block_size
            qb = q.reshape(self.rows, n_blocks, self.block_size)
            sf = self.scales.astype(np.float32)[..., None]
            if self.asymmetric and self.zeros is not None:
                zf = self.zeros.astype(np.float32)[..., None]
                out = (qb * sf + zf).reshape(self.rows, self.padded_cols)
            else:
                out = ((qb - np.float32(1.5)) * sf).reshape(self.rows, self.padded_cols)
            return out[:, : self.cols].astype(np.float32) if strip_pad else out.astype(np.float32)

        if self.scheme == "mxfp4":
            b = self.packed_data
            lo = b & 0x0F
            hi = (b >> 4) & 0x0F
            vals = _E2M1_SIGNED[np.stack([lo, hi], axis=-1).reshape(self.rows, self.padded_cols)]
            n_blocks = self.padded_cols // self.block_size
            scales_f32 = _decode_ue8m0(self.scales)
            out = (vals.reshape(self.rows, n_blocks, self.block_size) * scales_f32[..., None]).reshape(
                self.rows, self.padded_cols
            )
            return out[:, : self.cols].astype(np.float32) if strip_pad else out.astype(np.float32)

        raise ValueError(f"Unsupported scheme {self.scheme!r}")

    def _build_byte_lut(self, xp: np.ndarray) -> np.ndarray:
        """Build 256-entry partial-sum activation LUT per packed byte lane."""
        byte_vals = np.arange(256, dtype=np.uint8)
        if self.scheme == "i2_s":
            xg = xp.reshape(-1, 4).astype(np.float64)
            codes = np.stack(
                [
                    (byte_vals >> 6) & 0x03,
                    (byte_vals >> 4) & 0x03,
                    (byte_vals >> 2) & 0x03,
                    byte_vals & 0x03,
                ],
                axis=-1,
            )
            tmat = _TRIT_CODE_TO_VAL[codes].astype(np.float64)  # [256, 4]
            return xg @ tmat.T  # [n_groups, 256]

        if self.scheme == "tmac_q2":
            xg = xp.reshape(-1, 4).astype(np.float64)
            codes = np.stack(
                [
                    (byte_vals >> 6) & 0x03,
                    (byte_vals >> 4) & 0x03,
                    (byte_vals >> 2) & 0x03,
                    byte_vals & 0x03,
                ],
                axis=-1,
            ).astype(np.float64)
            return xg @ codes.T  # [n_groups, 256]

        if self.scheme == "mxfp4":
            xg = xp.reshape(-1, 2).astype(np.float64)
            lo = _E2M1_SIGNED[byte_vals & 0x0F].astype(np.float64)
            hi = _E2M1_SIGNED[(byte_vals >> 4) & 0x0F].astype(np.float64)
            pair_tbl = np.stack([lo, hi], axis=-1)  # [256, 2]
            return xg @ pair_tbl.T  # [n_pairs, 256]

        raise ValueError(f"Unsupported scheme {self.scheme!r}")

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Execute multiplication-free packed-byte LUT matrix-vector product."""
        xv = _validate_finite_array("x", np.asarray(x, dtype=np.float32)).ravel()
        if xv.size != self.cols:
            raise ValueError(f"x size {xv.size} != matrix cols {self.cols}")
        xp = np.pad(xv, (0, self.padded_cols - self.cols), mode="constant") if self.padded_cols != self.cols else xv
        lut = self._build_byte_lut(xp)
        n_groups = lut.shape[0]
        g_idx = np.arange(n_groups, dtype=np.int32)[None, :]
        gathered = lut[g_idx, self.packed_data]  # [rows, n_groups]
        n_blocks = self.padded_cols // self.block_size

        if self.scheme == "i2_s":
            b_sums = gathered.reshape(self.rows, n_blocks, -1).sum(axis=-1)
            return (b_sums * self.scales.astype(np.float64)).sum(axis=-1).astype(np.float32)

        if self.scheme == "tmac_q2":
            b_sums = gathered.reshape(self.rows, n_blocks, -1).sum(axis=-1)
            x_block_sums = xp.astype(np.float64).reshape(n_blocks, self.block_size).sum(axis=-1)
            sf = self.scales.astype(np.float64)
            if self.asymmetric and self.zeros is not None:
                zf = self.zeros.astype(np.float64)
                return (b_sums * sf + zf * x_block_sums[None, :]).sum(axis=-1).astype(np.float32)
            return ((b_sums - 1.5 * x_block_sums[None, :]) * sf).sum(axis=-1).astype(np.float32)

        if self.scheme == "mxfp4":
            b_sums = gathered.reshape(self.rows, n_blocks, -1).sum(axis=-1)
            sf = _decode_ue8m0(self.scales).astype(np.float64)
            return (b_sums * sf).sum(axis=-1).astype(np.float32)

        raise ValueError(f"Unsupported scheme {self.scheme!r}")

    def matmul(self, x_mat: np.ndarray) -> np.ndarray:
        """Compute ``X @ W^T`` for 1D ``[K]`` or 2D ``[M, K]`` via packed LUT gathers."""
        arr = _validate_finite_array("x_mat", np.asarray(x_mat, dtype=np.float32))
        if arr.ndim == 1:
            return self.matvec(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D [K] or 2D [M, K] input, got shape {arr.shape}")
        if int(arr.shape[1]) != self.cols:
            raise ValueError(f"x_mat cols {arr.shape[1]} != matrix cols {self.cols}")
        out = np.empty((arr.shape[0], self.rows), dtype=np.float32)
        for i in range(arr.shape[0]):
            out[i] = self.matvec(arr[i])
        return out

    def audit(self, reference_weight: np.ndarray, sample_x: np.ndarray) -> LutMatmulAudit:
        """Measure exact byte ratios and LUT-vs-dequant / reference errors."""
        w_ref = _validate_finite_array("reference_weight", np.asarray(reference_weight, dtype=np.float32))
        x_arr = _validate_finite_array("sample_x", np.asarray(sample_x, dtype=np.float32))
        w_dq = self.dequant_f32(strip_pad=True)
        y_lut = self.matmul(x_arr)
        y_dq = (x_arr.astype(np.float64) @ w_dq.astype(np.float64).T).astype(np.float32)
        lut_err = float(np.max(np.abs(y_lut.astype(np.float64) - y_dq.astype(np.float64))))
        dq_cos = _cosine_similarity(w_dq, w_ref)
        dq_err = float(np.max(np.abs(w_dq.astype(np.float64) - w_ref.astype(np.float64))))
        return LutMatmulAudit(
            scheme=self.scheme,
            rows=self.rows,
            cols=self.cols,
            padded_cols=self.padded_cols,
            packed_bytes=self.packed_bytes,
            bpw=self.bpw,
            raw_bytes_f16=self.raw_bytes_f16,
            raw_bytes_bf16=self.raw_bytes_bf16,
            byte_reduction_vs_fp16_x=self.byte_reduction_vs_fp16_x,
            byte_reduction_vs_bf16_x=self.byte_reduction_vs_bf16_x,
            lut_vs_dequant_max_abs_err=lut_err,
            dequant_cos_sim=dq_cos,
            dequant_max_abs_err=dq_err,
        )


# ---------------------------------------------------------------------------
# 5. Exact KL == 0.0 Multi-Token Read Amortizer
# ---------------------------------------------------------------------------
@dataclass
class AmortizationStepReport:
    """Per-wave accounting record for exact ``KL == 0.0`` read amortization."""

    mode: str
    wave_tokens_verified: int
    emitted_tokens: list[int]
    draft_accepted: int
    bytes_read_wave: int
    bytes_per_emitted_tok: float
    amortization_x: float
    kl_divergence: float
    bit_flips: int
    backoff_active: bool


@dataclass
class AmortizationStats:
    """Cumulative read-amortization telemetry across waves."""

    waves: int = 0
    backoff_waves: int = 0
    total_verified_tokens: int = 0
    total_emitted_tokens: int = 0
    total_draft_accepted: int = 0
    total_bytes_read: int = 0
    mean_tau: float = 0.0
    bytes_per_emitted_tok: float = 0.0
    effective_read_multiplier_x: float = 1.0
    kl_divergence: float = 0.0
    bit_flips: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def empirical_kl_divergence(
    empirical_counts: Sequence[int] | np.ndarray,
    target_probs: Sequence[float] | np.ndarray,
) -> float:
    """Compute ``KL(p_emp || p_target)`` in nats (0.0 on exact match)."""
    counts = np.asarray(empirical_counts, dtype=np.float64).ravel()
    q = np.asarray(target_probs, dtype=np.float64).ravel()
    if counts.size != q.size or counts.size == 0:
        raise ValueError("empirical_counts and target_probs must be non-empty and equal length")
    total = float(np.sum(counts))
    if total <= 0.0:
        raise ValueError("empirical_counts sum must be positive")
    p = counts / total
    mask = p > 0.0
    safe_q = np.maximum(q[mask], 1e-15)
    return float(max(0.0, np.sum(p[mask] * np.log(p[mask] / safe_q))))


def _validate_spec_tree(tree: SpecTree) -> None:
    """Ensure SpecTree is topologically ordered and cycle-free."""
    n = tree.num_nodes
    if n <= 0:
        raise ValueError("SpecTree must contain at least a root node")
    if n > 64:
        raise ValueError("SpecTree bitmask supports at most 64 nodes")
    if tree.parents[0] != -1:
        raise ValueError("SpecTree root parent must be -1")
    for i in range(1, n):
        p = int(tree.parents[i])
        if not (0 <= p < i):
            raise ValueError(f"SpecTree node {i} violates topological order with parent {p}")


class MultiTokenReadAmortizer:
    """Exact ``KL == 0.0`` suffix/n-gram linear & tree read amortizer.

    Reuses ``SuffixAutomatonDrafter``, ``NgramMapK4VDrafter``, ``SpecTree``,
    ``verify_linear_exact``, and ``verify_tree_exact`` without duplicating
    their underlying algorithms.
    """

    def __init__(
        self,
        weight_bytes_single: int,
        *,
        extra_kv_bytes_per_draft_tok: int = 0,
        max_draft_k: int = 6,
        min_match: int = 2,
        warmup_waves: int = 4,
        break_even_tau: float = 1.15,
        backoff_cooldown: int = 8,
        ema_alpha: float = 0.25,
        seed: int = 1337,
        use_native_ngram: bool = False,
        sam_drafter: Optional[SuffixAutomatonDrafter] = None,
        ngram_drafter: Optional[NgramMapK4VDrafter] = None,
    ) -> None:
        w_bytes = int(weight_bytes_single)
        if w_bytes <= 0:
            raise ValueError(f"weight_bytes_single must be positive, got {weight_bytes_single}")
        self.weight_bytes_single = w_bytes
        self.extra_kv_bytes_per_draft_tok = max(0, int(extra_kv_bytes_per_draft_tok))
        self.max_draft_k = max(0, int(max_draft_k))
        self.min_match = max(1, int(min_match))
        self.warmup_waves = max(1, int(warmup_waves))
        self.break_even_tau = max(1.0, float(break_even_tau))
        self.backoff_cooldown = max(0, int(backoff_cooldown))
        self.ema_alpha = min(1.0, max(1e-4, float(ema_alpha)))
        self._rng = np.random.default_rng(int(seed))

        self._owns_sam = sam_drafter is None
        self._owns_ngram = ngram_drafter is None
        self._sam = sam_drafter if sam_drafter is not None else SuffixAutomatonDrafter(max_tokens=131072)
        self._ngram = ngram_drafter if ngram_drafter is not None else NgramMapK4VDrafter(use_native=use_native_ngram)
        self._history: list[int] = []

        self._waves = 0
        self._backoff_waves = 0
        self._backoff_remaining = 0
        self._ema_tau = 1.0
        self._total_verified = 0
        self._total_emitted = 0
        self._total_accepted = 0
        self._total_bytes_read = 0
        self._bit_flips = 0
        self._max_kl = 0.0

    def close(self) -> None:
        if self._owns_sam and self._sam is not None:
            self._sam.close()
        if self._owns_ngram and self._ngram is not None:
            self._ngram.close()

    def __enter__(self) -> MultiTokenReadAmortizer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def reset(self) -> None:
        self._sam.reset()
        self._ngram.reset(clear_table=True)
        self._history.clear()
        self._waves = 0
        self._backoff_waves = 0
        self._backoff_remaining = 0
        self._ema_tau = 1.0
        self._total_verified = 0
        self._total_emitted = 0
        self._total_accepted = 0
        self._total_bytes_read = 0
        self._bit_flips = 0
        self._max_kl = 0.0

    def observe_tokens(self, tokens: Sequence[int]) -> None:
        """Feed prompt or verified tokens into SAM and 4-gram K4V history."""
        if not tokens:
            return
        ints = [int(t) for t in tokens]
        self._history.extend(ints)
        self._sam.extend_many(ints)
        self._ngram.extend_batch(ints)

    def _is_in_backoff(self) -> bool:
        return self._backoff_remaining > 0

    def propose_linear(self, max_k: Optional[int] = None) -> tuple[list[int], bool]:
        """Propose up to ``max_k`` continuation tokens; returns ``(tokens, backoff_active)``."""
        if self._is_in_backoff():
            return [], True
        lim = self.max_draft_k if max_k is None else max(0, int(max_k))
        if lim == 0 or not self._history:
            return [], False
        cont, _mlen = self._sam.propose(
            self._history[-32:], max_len=lim, min_match=self.min_match, is_live_tail=True
        )
        if not cont:
            k4v_cont = self._ngram.propose(max_len=lim)
            if k4v_cont:
                cont = [int(t) for t in k4v_cont]
        return [int(t) for t in cont[:lim]], False

    def propose_tree(
        self,
        root_token_id: int,
        *,
        max_depth: Optional[int] = None,
        max_alt_branches: int = 3,
    ) -> tuple[SpecTree, bool]:
        """Build a deduplicated multi-branch ``SpecTree`` from SAM + K4V proposals."""
        tree = SpecTree.create(int(root_token_id))
        if self._is_in_backoff():
            return tree, True
        lim = self.max_draft_k if max_depth is None else max(0, int(max_depth))
        if lim == 0 or not self._history:
            return tree, False

        primary, _mlen = self._sam.propose(
            self._history[-32:], max_len=lim, min_match=self.min_match, is_live_tail=True
        )
        cur = 0
        seen_at_root: set[int] = set()
        for tok in primary[:lim]:
            ti = int(tok)
            if cur == 0:
                seen_at_root.add(ti)
            cur = tree.add_child(cur, ti, is_sam=True)

        # Add secondary distinct K4V top-4 branches under root (deduplicated).
        if max_alt_branches > 0 and len(self._history) >= 4 and tree.num_nodes < 64:
            key4 = [int(self._history[-4 + i]) for i in range(4)]
            top4_info = self._ngram.lookup_top4(key4)
            top4_tokens = top4_info.get("tokens", ()) if isinstance(top4_info, dict) else ()
            added = 0
            for tok in top4_tokens:
                ti = int(tok)
                if ti in seen_at_root or tree.num_nodes >= 64:
                    continue
                seen_at_root.add(ti)
                tree.add_child(0, ti, is_sam=True)
                added += 1
                if added >= int(max_alt_branches):
                    break
        return tree, False

    def _record_wave(
        self,
        *,
        mode: str,
        verified_count: int,
        emitted: list[int],
        accepted: int,
        backoff_active: bool,
        bit_flips: int = 0,
        kl_divergence: float = 0.0,
    ) -> AmortizationStepReport:
        extra_toks = max(0, int(verified_count) - 1)
        bytes_wave = int(self.weight_bytes_single + extra_toks * self.extra_kv_bytes_per_draft_tok)
        tau = len(emitted)
        b_per_tok = float(bytes_wave) / float(max(1, tau))
        amort_x = (float(tau) * float(self.weight_bytes_single)) / float(bytes_wave)

        self._waves += 1
        if backoff_active:
            self._backoff_waves += 1
            if self._backoff_remaining > 0:
                self._backoff_remaining -= 1
        else:
            if self._waves == 1:
                self._ema_tau = float(tau)
            else:
                self._ema_tau = (1.0 - self.ema_alpha) * self._ema_tau + self.ema_alpha * float(tau)
            if (
                self.backoff_cooldown > 0
                and self._waves >= self.warmup_waves
                and self._ema_tau < self.break_even_tau
            ):
                self._backoff_remaining = self.backoff_cooldown

        self._total_verified += int(verified_count)
        self._total_emitted += tau
        self._total_accepted += int(accepted)
        self._total_bytes_read += bytes_wave
        self._bit_flips += int(bit_flips)
        self._max_kl = max(self._max_kl, float(kl_divergence))

        if emitted:
            self.observe_tokens(emitted)

        return AmortizationStepReport(
            mode=mode,
            wave_tokens_verified=int(verified_count),
            emitted_tokens=emitted,
            draft_accepted=int(accepted),
            bytes_read_wave=bytes_wave,
            bytes_per_emitted_tok=b_per_tok,
            amortization_x=amort_x,
            kl_divergence=float(kl_divergence),
            bit_flips=int(bit_flips),
            backoff_active=backoff_active,
        )

    def verify_linear_wave(
        self,
        draft_tokens: Sequence[int],
        target_logits: np.ndarray,
        *,
        draft_probs_list: Optional[Sequence[np.ndarray]] = None,
        temperature: float = 0.0,
        backoff_active: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> AmortizationStepReport:
        """Verify a linear draft wave exactly (``KL == 0.0``) and record byte amortization."""
        t_logits = _validate_finite_array("target_logits", np.asarray(target_logits, dtype=np.float64))
        d_ids = [int(t) for t in draft_tokens]
        if t_logits.ndim != 2 or int(t_logits.shape[0]) != len(d_ids) + 1:
            raise ValueError(
                f"Expected target_logits shape [{len(d_ids) + 1}, V], got {t_logits.shape}"
            )
        gen = self._rng if rng is None else rng
        if float(temperature) > 0.0 and draft_probs_list is None:
            vocab = int(t_logits.shape[1])
            probs_list: list[np.ndarray] = []
            for tok in d_ids:
                q = np.zeros((vocab,), dtype=np.float64)
                q[tok] = 1.0
                probs_list.append(q)
        else:
            probs_list = list(draft_probs_list) if draft_probs_list is not None else []
        emitted, accepted = verify_linear_exact(
            d_ids,
            (probs_list if float(temperature) > 0.0 else None),
            t_logits,
            temperature=float(temperature),
            rng=gen,
        )
        return self._record_wave(
            mode="linear",
            verified_count=len(d_ids) + 1,
            emitted=emitted,
            accepted=accepted,
            backoff_active=backoff_active,
        )

    def verify_tree_wave(
        self,
        tree: SpecTree,
        target_logits: np.ndarray,
        *,
        temperature: float = 0.0,
        backoff_active: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> AmortizationStepReport:
        """Verify a ``SpecTree`` exactly (``KL == 0.0``) and record byte amortization."""
        _validate_spec_tree(tree)
        t_logits = _validate_finite_array("target_logits", np.asarray(target_logits, dtype=np.float64))
        if t_logits.ndim != 2 or int(t_logits.shape[0]) != tree.num_nodes:
            raise ValueError(
                f"Expected target_logits shape [{tree.num_nodes}, V], got {t_logits.shape}"
            )
        gen = self._rng if rng is None else rng
        emitted, accepted_nodes = verify_tree_exact(
            tree,
            t_logits,
            temperature=float(temperature),
            rng=gen,
        )
        accepted_drafts = max(0, len(accepted_nodes) - 1)
        return self._record_wave(
            mode="tree",
            verified_count=tree.num_nodes,
            emitted=emitted,
            accepted=accepted_drafts,
            backoff_active=backoff_active,
        )

    def stats(self) -> AmortizationStats:
        """Return cumulative exact read-amortization metrics."""
        if self._waves == 0 or self._total_emitted == 0:
            return AmortizationStats()
        mean_tau = float(self._total_emitted) / float(self._waves)
        b_per_tok = float(self._total_bytes_read) / float(self._total_emitted)
        eff_x = (float(self._total_emitted) * float(self.weight_bytes_single)) / float(
            max(1, self._total_bytes_read)
        )
        return AmortizationStats(
            waves=self._waves,
            backoff_waves=self._backoff_waves,
            total_verified_tokens=self._total_verified,
            total_emitted_tokens=self._total_emitted,
            total_draft_accepted=self._total_accepted,
            total_bytes_read=self._total_bytes_read,
            mean_tau=mean_tau,
            bytes_per_emitted_tok=b_per_tok,
            effective_read_multiplier_x=eff_x,
            kl_divergence=self._max_kl,
            bit_flips=self._bit_flips,
        )


# ---------------------------------------------------------------------------
# 6. Unified Honest EffectiveBandwidthAudit
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EffectiveBandwidthAudit:
    """Honest roofline audit separating physical bus ceilings from software multipliers."""

    raw_physical_bus_gbps: float
    baseline_bytes_per_tok: float
    physical_bus_ceiling_tok_s: float
    weight_fraction: float
    kv_fraction: float
    kv_read_reduction_x: float
    activation_skip_multiplier_x: float
    quant_byte_reduction_x: float
    spec_amortization_x: float
    prefix_reuse_multiplier_x: float
    async_dma_overlap_efficiency: float
    dma_overlap_gain_x: float
    effective_weight_bytes_per_emitted_tok: float
    effective_kv_bytes_per_emitted_tok: float
    effective_bytes_per_emitted_tok: float
    effective_tok_s_multiplier_x: float
    effective_decode_tok_s_ceiling: float
    effective_decode_tok_s_with_dma: float
    kl_divergence: float
    kl_exact_certified: bool
    physical_limits_note: str = PHYSICAL_LIMITS_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_effective_bandwidth_audit(
    *,
    raw_physical_bus_gbps: float,
    baseline_bytes_per_tok: float,
    weight_fraction: float = 0.80,
    kv_fraction: float = 0.20,
    kv_read_reduction_x: float = 1.0,
    activation_skip_multiplier_x: float = 1.0,
    quant_byte_reduction_x: float = 1.0,
    spec_amortization_x: float = 1.0,
    prefix_reuse_multiplier_x: float = 1.0,
    io_ms: float = 0.0,
    compute_ms: float = 0.0,
    kl_divergence: float = 0.0,
) -> EffectiveBandwidthAudit:
    """Build an orthogonal byte-weighted ``EffectiveBandwidthAudit``.

    Computes ``effective_tok_s_multiplier_x`` strictly from byte fractions:
      ``w_eff = (B * w_frac) / (quant_x * act_x * spec_x)``
      ``kv_eff = (B * kv_frac) / (kv_x * prefix_x * spec_x)``
      ``effective_tok_s_multiplier_x = B / (w_eff + kv_eff)``
    while keeping ``physical_bus_ceiling_tok_s`` strictly invariant to software levers.
    """
    bw_gbps = float(raw_physical_bus_gbps)
    base_b = float(baseline_bytes_per_tok)
    if bw_gbps <= 0.0 or not math.isfinite(bw_gbps):
        raise ValueError(f"raw_physical_bus_gbps must be finite and > 0, got {raw_physical_bus_gbps}")
    if base_b <= 0.0 or not math.isfinite(base_b):
        raise ValueError(f"baseline_bytes_per_tok must be finite and > 0, got {baseline_bytes_per_tok}")

    wf = float(weight_fraction)
    kf = float(kv_fraction)
    if wf < 0.0 or kf < 0.0 or (wf + kf) <= 0.0:
        raise ValueError("weight_fraction and kv_fraction must be non-negative with positive sum")
    frac_sum = wf + kf
    wf /= frac_sum
    kf /= frac_sum

    kv_x = float(kv_read_reduction_x)
    act_x = float(activation_skip_multiplier_x)
    quant_x = float(quant_byte_reduction_x)
    spec_x = float(spec_amortization_x)
    pfx_x = float(prefix_reuse_multiplier_x)
    for nm, val in (
        ("kv_read_reduction_x", kv_x),
        ("activation_skip_multiplier_x", act_x),
        ("quant_byte_reduction_x", quant_x),
        ("spec_amortization_x", spec_x),
        ("prefix_reuse_multiplier_x", pfx_x),
    ):
        if val < 1.0 or not math.isfinite(val):
            raise ValueError(f"{nm} must be finite and >= 1.0, got {val}")

    io_t = max(0.0, float(io_ms))
    cmp_t = max(0.0, float(compute_ms))
    if io_t > 0.0:
        overlap_eff = 1.0 - max(0.0, io_t - cmp_t) / io_t
        overlap_eff = min(1.0, max(0.0, overlap_eff))
    else:
        overlap_eff = 0.0
    if io_t > 0.0 and cmp_t > 0.0:
        dma_gain_x = (io_t + cmp_t) / max(io_t, cmp_t)
    else:
        dma_gain_x = 1.0

    kl_val = float(kl_divergence)
    if kl_val < 0.0 or not math.isfinite(kl_val):
        raise ValueError(f"kl_divergence must be finite and >= 0.0, got {kl_divergence}")

    phys_ceiling = (bw_gbps * 1e9) / base_b
    w_eff = (base_b * wf) / (quant_x * act_x * spec_x)
    kv_eff = (base_b * kf) / (kv_x * pfx_x * spec_x)
    b_eff = w_eff + kv_eff
    eff_mult_x = base_b / b_eff
    eff_tok_s = phys_ceiling * eff_mult_x
    eff_tok_s_dma = eff_tok_s * dma_gain_x

    return EffectiveBandwidthAudit(
        raw_physical_bus_gbps=bw_gbps,
        baseline_bytes_per_tok=base_b,
        physical_bus_ceiling_tok_s=phys_ceiling,
        weight_fraction=wf,
        kv_fraction=kf,
        kv_read_reduction_x=kv_x,
        activation_skip_multiplier_x=act_x,
        quant_byte_reduction_x=quant_x,
        spec_amortization_x=spec_x,
        prefix_reuse_multiplier_x=pfx_x,
        async_dma_overlap_efficiency=overlap_eff,
        dma_overlap_gain_x=dma_gain_x,
        effective_weight_bytes_per_emitted_tok=w_eff,
        effective_kv_bytes_per_emitted_tok=kv_eff,
        effective_bytes_per_emitted_tok=b_eff,
        effective_tok_s_multiplier_x=eff_mult_x,
        effective_decode_tok_s_ceiling=eff_tok_s,
        effective_decode_tok_s_with_dma=eff_tok_s_dma,
        kl_divergence=kl_val,
        kl_exact_certified=(kl_val == 0.0),
        physical_limits_note=PHYSICAL_LIMITS_NOTE,
    )


__all__ = [
    "AmortizationStats",
    "AmortizationStepReport",
    "EffectiveBandwidthAudit",
    "FidelityCertificate",
    "KvPageIndex",
    "LowRankKeySketch",
    "LutMatmulAudit",
    "LutQuantMatrix",
    "MultiTokenReadAmortizer",
    "OnlineSparsityPredictor",
    "PHYSICAL_LIMITS_NOTE",
    "ShadowKvResult",
    "SparseFfnResult",
    "SparseKvAttentionResult",
    "SparseKvPageSelector",
    "SparseKvSelection",
    "build_effective_bandwidth_audit",
    "empirical_kl_divergence",
]
