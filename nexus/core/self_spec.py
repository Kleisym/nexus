"""Zero-external-draft-model self-speculative drafters for NEXUS v41.0 TITAN.

All four drafters are strictly proposal-only: every emitted token is verified
against the exact target distribution via `verify_tree_exact_v2` /
`verify_linear_exact` so output fidelity satisfies strict KL == 0.0.

Implemented drafters:
  1. `LayerSkipSelfDrafter`: selects kept layers via native
     `nexus_spec_self_draft_select_layers` (with Python gap-constrained fallback),
     bridges skipped Pre-Norm gaps with a closed-form ridge diagonal scaling
     vector `g_i`, and keeps prefix KV strictly read-only.
  2. `MoESparseSelfDrafter`: cheap `top_k=1` or `shared_only` expert proposer
     verified in one `top_k=K` `GroupedMoEBlock` pass, using
     `coalesce_moe_tree` to prune cold-expert branches.
  3. `MTPNativeDrafter`: sequential MTP (`eh_proj`), parallel Medusa heads, or
     low-rank bottleneck MTP head fed with true penultimate hidden state `h_t^(L)`.
  4. `PrecisionTierSelfDrafter`: zero-extra-RAM BF16-X4/X8 core-only draft view
     (`NexusMatrix.gemm_draft_view` / `swiglu_draft_view_f32`) or sparse-FFN
     draft proposer verified by exact BF16-X12 / Q4_0_4X4 target weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .. import native_ffi as _ffi
from .spectral import CoalesceCandidate, coalesce_moe_tree
from .verify import SpecTree


def _rms_norm_f32(x: np.ndarray, weight: Optional[np.ndarray] = None, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    ms = np.mean(arr * arr, axis=-1, keepdims=True)
    y = arr * (np.float32(1.0) / np.sqrt(ms + np.float32(eps)))
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float32)
    return y


def _silu_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / (np.float32(1.0) + np.exp(-np.clip(arr, -60.0, 60.0)))


def _softmax_f32(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return (e / max(float(np.sum(e)), 1e-30)).astype(np.float32)


def _select_layers_py(
    layer_cos_drifts: Sequence[float] | np.ndarray,
    *,
    keep_ratio: float = 0.5,
    max_gap: int = 4,
) -> list[int]:
    """Gap-constrained Python fallback selecting first, last, and highest-drift layers."""
    drifts = np.asarray(layer_cos_drifts, dtype=np.float32).ravel()
    n = int(drifts.size)
    if n <= 0:
        return []
    if n <= 2:
        return list(range(n))
    kr = min(1.0, max(0.0, float(keep_ratio)))
    target_k = max(2, min(n, int(round(n * kr))))
    gap_lim = max(1, int(max_gap))

    selected: set[int] = {0, n - 1}
    # First satisfy hard max_gap constraint greedily with highest drift in each span.
    ordered = sorted(selected)
    changed = True
    while changed:
        changed = False
        ordered = sorted(selected)
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            if b - a > gap_lim:
                cand_slice = range(a + 1, b)
                best_idx = max(cand_slice, key=lambda idx: float(drifts[idx]))
                selected.add(int(best_idx))
                changed = True
                break

    # Fill remaining keep_ratio budget with highest cosine-drift interior layers.
    remaining = sorted(
        (idx for idx in range(1, n - 1) if idx not in selected),
        key=lambda idx: float(drifts[idx]),
        reverse=True,
    )
    for idx in remaining:
        if len(selected) >= target_k:
            break
        selected.add(int(idx))
    return sorted(selected)


def fit_ridge_diag_bridge(
    h_in: np.ndarray,
    h_out: np.ndarray,
    *,
    ridge_lambda: float = 1e-2,
    min_gain: float = 0.25,
    max_gain: float = 4.0,
) -> np.ndarray:
    """Closed-form ridge diagonal bridge `g_i` shrunk toward identity `1.0`.

    Minimizes `sum_t (g_i * h_in[t, i] - h_out[t, i])^2 + lam * (g_i - 1)^2`
    yielding `g_i = (sum h_in*h_out + lam) / (sum h_in^2 + lam)`.
    """
    x = np.asarray(h_in, dtype=np.float64)
    y = np.asarray(h_out, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
        y = y[None, :]
    if x.shape != y.shape:
        raise ValueError(f"Ridge bridge shape mismatch: {x.shape} vs {y.shape}")
    lam = max(1e-8, float(ridge_lambda))
    num = np.sum(x * y, axis=0) + lam
    den = np.sum(x * x, axis=0) + lam
    g = np.clip(num / den, float(min_gain), float(max_gain))
    return np.ascontiguousarray(g, dtype=np.float32)


@dataclass
class SelfDraftProposal:
    """Structured output returned by any v41.0 self-speculative drafter."""

    tokens: list[int]
    tree: Optional[SpecTree] = None
    is_sparse_dist: Optional[list[bool]] = None
    draft_top_ids: Optional[list[Optional[np.ndarray]]] = None
    draft_top_probs: Optional[list[Optional[np.ndarray]]] = None
    strategy: str = "self_spec"
    metadata: dict[str, Any] = field(default_factory=dict)


class _BaseSelfDrafter:
    """Shared helper protocol for self-speculative drafters."""

    strategy_name: str = "self_spec"

    def set_last_hidden(self, h_last: Optional[np.ndarray]) -> None:
        self._last_hidden = (
            np.ascontiguousarray(h_last, dtype=np.float32).copy()
            if h_last is not None
            else None
        )

    def reset(self) -> None:
        self._last_hidden = None


# ---------------------------------------------------------------------------
# 1. LayerSkipSelfDrafter (native layer selection + ridge bridge + RO prefix KV)
# ---------------------------------------------------------------------------
class LayerSkipSelfDrafter(_BaseSelfDrafter):
    """Self-speculative layer-skipping drafter with closed-form ridge bridges."""

    strategy_name = "layer_skip"

    def __init__(
        self,
        num_layers: int,
        *,
        keep_ratio: float = 0.5,
        max_gap: int = 4,
        selected_layers: Optional[Sequence[int]] = None,
        layer_cos_drifts: Optional[Sequence[float] | np.ndarray] = None,
        ridge_lambda: float = 1e-2,
    ) -> None:
        self.num_layers = max(1, int(num_layers))
        self.keep_ratio = float(keep_ratio)
        self.max_gap = max(1, int(max_gap))
        self.ridge_lambda = float(ridge_lambda)
        self._last_hidden: Optional[np.ndarray] = None
        if selected_layers is not None:
            self.selected_layers = sorted({max(0, min(self.num_layers - 1, int(i))) for i in selected_layers})
        elif layer_cos_drifts is not None:
            self.selected_layers = self.select_layers(layer_cos_drifts)
        else:
            drifts = np.ones(self.num_layers, dtype=np.float32)
            self.selected_layers = self.select_layers(drifts)
        # Gap key `(start_skipped, end_skipped_excl)` -> diagonal gain vector `g_i`.
        self.ridge_bridges: dict[tuple[int, int], np.ndarray] = {}
        self.skipped_spans: list[tuple[int, int]] = self._compute_skipped_spans(
            self.num_layers, self.selected_layers
        )

    @staticmethod
    def _compute_skipped_spans(num_layers: int, selected: Sequence[int]) -> list[tuple[int, int]]:
        sel = set(int(i) for i in selected)
        spans: list[tuple[int, int]] = []
        i = 0
        while i < num_layers:
            if i in sel:
                i += 1
                continue
            j = i
            while j < num_layers and j not in sel:
                j += 1
            spans.append((i, j))
            i = j
        return spans

    def select_layers(self, layer_cos_drifts: Sequence[float] | np.ndarray) -> list[int]:
        """Select retained layers via native `nexus_spec_self_draft_select_layers` or fallback."""
        drifts = np.ascontiguousarray(layer_cos_drifts, dtype=np.float32).ravel()
        nat = _ffi.spec_self_draft_select_layers(
            drifts,
            keep_ratio=self.keep_ratio,
            max_gap=self.max_gap,
        )
        if nat is not None and len(nat) > 0:
            chosen = sorted({int(i) for i in nat if 0 <= int(i) < self.num_layers})
        else:
            chosen = _select_layers_py(drifts, keep_ratio=self.keep_ratio, max_gap=self.max_gap)
        self.selected_layers = chosen
        self.skipped_spans = self._compute_skipped_spans(self.num_layers, self.selected_layers)
        return list(self.selected_layers)

    def calibrate_from_hidden_states(
        self,
        layer_inputs: Sequence[np.ndarray],
        *,
        ridge_lambda: Optional[float] = None,
    ) -> dict[tuple[int, int], np.ndarray]:
        """Calibrate `layer_cos_drifts`, `selected_layers`, and ridge diagonal bridges.

        `layer_inputs[i]` is the hidden state `[T, H]` entering layer `i`;
        `layer_inputs[num_layers]` (when present) is the output after the last layer.
        """
        n = min(self.num_layers, len(layer_inputs) - 1)
        if n <= 0:
            return self.ridge_bridges
        drifts = np.zeros(self.num_layers, dtype=np.float32)
        for i in range(n):
            a = np.asarray(layer_inputs[i], dtype=np.float32).reshape(-1, layer_inputs[i].shape[-1])
            b = np.asarray(layer_inputs[i + 1], dtype=np.float32).reshape(-1, layer_inputs[i + 1].shape[-1])
            na = np.linalg.norm(a, axis=-1) + 1e-8
            nb = np.linalg.norm(b, axis=-1) + 1e-8
            cos = np.sum(a * b, axis=-1) / (na * nb)
            drifts[i] = float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))
        self.select_layers(drifts)
        lam = self.ridge_lambda if ridge_lambda is None else float(ridge_lambda)
        self.ridge_bridges.clear()
        for start, end in self.skipped_spans:
            if start < len(layer_inputs) and end < len(layer_inputs):
                self.ridge_bridges[(start, end)] = fit_ridge_diag_bridge(
                    layer_inputs[start], layer_inputs[end], ridge_lambda=lam
                )
        return dict(self.ridge_bridges)

    def apply_bridge(self, h: np.ndarray, span: tuple[int, int]) -> np.ndarray:
        """Apply diagonal ridge gain `g_i` across a skipped Pre-Norm gap (identity if uncalibrated)."""
        g = self.ridge_bridges.get(span)
        if g is None:
            return h
        return np.asarray(h, dtype=np.float32) * g

    def forward_draft_hidden(
        self,
        h_init: np.ndarray,
        layer_fn: Callable[[int, np.ndarray, bool], np.ndarray],
        *,
        kv_readonly: bool = True,
    ) -> np.ndarray:
        """Run only `selected_layers`, bridging skipped gaps with ridge gain and read-only prefix KV."""
        h = np.asarray(h_init, dtype=np.float32)
        sel = set(self.selected_layers)
        i = 0
        while i < self.num_layers:
            if i in sel:
                h = np.asarray(layer_fn(i, h, kv_readonly), dtype=np.float32)
                i += 1
            else:
                j = i
                while j < self.num_layers and j not in sel:
                    j += 1
                h = self.apply_bridge(h, (i, j))
                i = j
        return h

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: int,
        *,
        embed_fn: Optional[Callable[[int], np.ndarray]] = None,
        layer_fn: Optional[Callable[[int, np.ndarray, bool], np.ndarray]] = None,
        lm_head_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        draft_step_fn: Optional[Callable[[list[int], int], int]] = None,
        temperature: float = 0.0,
        top_s: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> SelfDraftProposal:
        """Propose up to `k_steps` tokens using skipped layers + read-only prefix KV."""
        k = max(0, int(k_steps))
        if k == 0 or not prefix_tokens:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)

        cur_seq = [int(t) for t in prefix_tokens]
        out_tokens: list[int] = []
        top_ids_list: list[Optional[np.ndarray]] = [None]
        top_probs_list: list[Optional[np.ndarray]] = [None]
        sparse_flags: list[bool] = [False]
        use_sparse = top_s > 0 and temperature > 0.0
        gen_rng = rng if (rng is not None or temperature <= 0.0) else np.random.default_rng()

        for step in range(k):
            if draft_step_fn is not None:
                nxt = int(draft_step_fn(cur_seq, step))
                out_tokens.append(nxt)
                cur_seq.append(nxt)
                top_ids_list.append(None)
                top_probs_list.append(None)
                sparse_flags.append(False)
                continue
            if embed_fn is None or layer_fn is None or lm_head_fn is None:
                break
            h0 = np.asarray(embed_fn(int(cur_seq[-1])), dtype=np.float32)
            h_d = self.forward_draft_hidden(h0, layer_fn, kv_readonly=True)
            logits = np.asarray(lm_head_fn(h_d), dtype=np.float32).ravel()
            if temperature <= 0.0:
                nxt = int(np.argmax(logits))
                out_tokens.append(nxt)
                cur_seq.append(nxt)
                top_ids_list.append(None)
                top_probs_list.append(None)
                sparse_flags.append(False)
            else:
                probs = _softmax_f32(logits, temperature=temperature)
                if use_sparse:
                    s_eff = min(int(top_s), int(probs.size), 64)
                    idx = np.argpartition(probs, -s_eff)[-s_eff:]
                    idx = idx[np.argsort(-probs[idx])]
                    sp_p = probs[idx].astype(np.float32)
                    sp_p /= max(float(np.sum(sp_p)), 1e-30)
                    assert gen_rng is not None
                    pick = int(gen_rng.choice(s_eff, p=sp_p))
                    nxt = int(idx[pick])
                    sparse_flags[-1] = True
                    top_ids_list[-1] = idx.astype(np.int32)
                    top_probs_list[-1] = sp_p
                else:
                    assert gen_rng is not None
                    nxt = int(gen_rng.choice(int(probs.size), p=probs))
                out_tokens.append(nxt)
                cur_seq.append(nxt)
                top_ids_list.append(None)
                top_probs_list.append(None)
                sparse_flags.append(False)

        return SelfDraftProposal(
            tokens=out_tokens,
            is_sparse_dist=sparse_flags if use_sparse else None,
            draft_top_ids=top_ids_list if use_sparse else None,
            draft_top_probs=top_probs_list if use_sparse else None,
            strategy=self.strategy_name,
            metadata={"selected_layers": list(self.selected_layers), "kv_readonly": True},
        )


# ---------------------------------------------------------------------------
# 2. MoESparseSelfDrafter (top_k=1 / shared_only draft -> single top_k=K verify)
# ---------------------------------------------------------------------------
class MoESparseSelfDrafter(_BaseSelfDrafter):
    """MoE self-speculative drafter proposing with `top_k=1` or `shared_only`."""

    strategy_name = "moe_sparse"

    def __init__(
        self,
        *,
        draft_top_k: int = 1,
        shared_only: bool = False,
        target_top_k: int = 2,
        moe_block: Any = None,
    ) -> None:
        self.draft_top_k = max(1, int(draft_top_k))
        self.shared_only = bool(shared_only)
        self.target_top_k = max(self.draft_top_k, int(target_top_k))
        self.moe_block = moe_block
        self._last_hidden: Optional[np.ndarray] = None

    def _get_grouped_moe_cls(self) -> Any:
        try:
            from ..moe_mla import GroupedMoEBlock  # type: ignore[import-not-found]

            return GroupedMoEBlock
        except Exception:
            return None

    def run_draft_moe(self, x_f32: np.ndarray, moe_block: Any = None) -> np.ndarray:
        """Execute cheap `top_k=1` or `shared_only` MoE pass without mutating target top_k."""
        blk = moe_block if moe_block is not None else self.moe_block
        if blk is None:
            raise ValueError("moe_block is required for MoESparseSelfDrafter.run_draft_moe")
        x = np.asarray(x_f32, dtype=np.float32)
        if self.shared_only:
            shared_fn = getattr(blk, "forward_shared_only", None)
            if callable(shared_fn):
                return np.asarray(shared_fn(x), dtype=np.float32)
            shared_exp = getattr(blk, "shared_expert", None)
            if callable(shared_exp):
                return np.asarray(shared_exp(x), dtype=np.float32)
        draft_fn = getattr(blk, "forward_topk_override", None)
        if callable(draft_fn):
            return np.asarray(draft_fn(x, top_k=self.draft_top_k), dtype=np.float32)
        # Try temporary top_k override on `GroupedMoEBlock`-compatible objects.
        has_tk = hasattr(blk, "top_k")
        orig_tk = getattr(blk, "top_k", self.target_top_k)
        try:
            if has_tk:
                setattr(blk, "top_k", self.draft_top_k)
            return np.asarray(blk(x), dtype=np.float32)
        finally:
            if has_tk:
                setattr(blk, "top_k", orig_tk)

    def build_and_coalesce_tree(
        self,
        root_token_id: int,
        candidate_chains: Sequence[Sequence[int]],
        hot_experts: set[int],
        *,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
        max_nodes: int = 16,
    ) -> SpecTree:
        """Merge candidate draft chains into a `SpecTree` pruned via `coalesce_moe_tree`."""
        tree = SpecTree.create(int(root_token_id))
        node_probs: list[float] = [1.0]
        child_map: dict[tuple[int, int], int] = {}
        budget = min(63, max(2, int(max_nodes)))

        for chain in candidate_chains:
            parent = 0
            prob = 1.0
            for tok in chain:
                if tree.num_nodes >= budget * 2 or tree.num_nodes >= 63:
                    break
                ti = int(tok)
                ex = child_map.get((parent, ti))
                if ex is not None:
                    parent = ex
                    prob = node_probs[parent]
                    continue
                nid = tree.add_child(parent, ti, is_sam=True)
                child_map[(parent, ti)] = nid
                prob *= 0.8
                node_probs.append(prob)
                parent = nid

        if tree.num_nodes <= 2:
            return tree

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
        selected = set(int(x) for x in coal["selected_node_ids"])
        if len(selected) >= tree.num_nodes or 0 not in selected:
            return tree

        pruned = SpecTree.create(tree.token_ids[0])
        remap: dict[int, int] = {0: 0}
        for old_id in range(1, tree.num_nodes):
            if old_id in selected and tree.parents[old_id] in remap:
                remap[old_id] = pruned.add_child(
                    remap[tree.parents[old_id]],
                    tree.token_ids[old_id],
                    is_sam=tree.is_sam[old_id],
                )
        return pruned

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: int,
        *,
        draft_step_fn: Optional[Callable[[list[int], int], int]] = None,
        hot_experts: Optional[set[int]] = None,
        expert_predictor_fn: Optional[Callable[[int, int], frozenset[int]]] = None,
    ) -> SelfDraftProposal:
        """Propose up to `k_steps` tokens using `top_k=1`/`shared_only` MoE drafting."""
        k = max(0, int(k_steps))
        if k == 0 or not prefix_tokens or draft_step_fn is None:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)
        cur = [int(t) for t in prefix_tokens]
        toks: list[int] = []
        for step in range(k):
            nxt = int(draft_step_fn(cur, step))
            toks.append(nxt)
            cur.append(nxt)
        tree = None
        if hot_experts is not None and toks:
            tree = self.build_and_coalesce_tree(
                prefix_tokens[-1],
                [toks],
                hot_experts,
                expert_predictor_fn=expert_predictor_fn,
                max_nodes=min(63, k + 1),
            )
        return SelfDraftProposal(
            tokens=toks,
            tree=tree,
            strategy=self.strategy_name,
            metadata={"draft_top_k": self.draft_top_k, "shared_only": self.shared_only},
        )


# ---------------------------------------------------------------------------
# 3. MTPNativeDrafter (sequential eh_proj / parallel Medusa / bottleneck MTP)
# ---------------------------------------------------------------------------
class MTPNativeDrafter(_BaseSelfDrafter):
    """Native multi-token prediction drafter fed with penultimate target `h_t^(L)`."""

    strategy_name = "mtp_native"

    def __init__(
        self,
        mode: str = "sequential",
        *,
        eh_proj_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        mtp_block_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        medusa_heads: Optional[Sequence[Callable[[np.ndarray], np.ndarray]]] = None,
        bottleneck_down: Optional[np.ndarray | Callable[[np.ndarray], np.ndarray]] = None,
        bottleneck_up: Optional[np.ndarray | Callable[[np.ndarray], np.ndarray]] = None,
        embed_fn: Optional[Callable[[int], np.ndarray]] = None,
        lm_head_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        norm_eps: float = 1e-6,
    ) -> None:
        m = str(mode or "sequential").strip().lower()
        if m not in ("sequential", "medusa", "bottleneck"):
            raise ValueError(f"Unsupported MTPNativeDrafter mode {mode!r}")
        self.mode = m
        self.eh_proj_fn = eh_proj_fn
        self.mtp_block_fn = mtp_block_fn
        self.medusa_heads = list(medusa_heads or ())
        self.bottleneck_down = bottleneck_down
        self.bottleneck_up = bottleneck_up
        self.embed_fn = embed_fn
        self.lm_head_fn = lm_head_fn
        self.norm_eps = float(norm_eps)
        self._last_hidden: Optional[np.ndarray] = None

    @staticmethod
    def _apply_linear_or_fn(obj: Any, x: np.ndarray) -> np.ndarray:
        if callable(obj):
            return np.asarray(obj(x), dtype=np.float32)
        w = np.asarray(obj, dtype=np.float32)
        return np.asarray(x @ w.T, dtype=np.float32)

    def _draft_sequential(
        self,
        last_tok: int,
        h_penult: np.ndarray,
        k_steps: int,
        *,
        temperature: float,
        top_s: int,
        rng: Optional[np.random.Generator],
    ) -> SelfDraftProposal:
        if self.lm_head_fn is None:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)
        cur_h = np.asarray(h_penult, dtype=np.float32).ravel()
        cur_tok = int(last_tok)
        out: list[int] = []
        top_ids_list: list[Optional[np.ndarray]] = [None]
        top_probs_list: list[Optional[np.ndarray]] = [None]
        sparse_flags: list[bool] = [False]
        use_sparse = top_s > 0 and temperature > 0.0
        gen_rng = rng if (rng is not None or temperature <= 0.0) else np.random.default_rng()

        for _ in range(k_steps):
            if self.embed_fn is not None and self.eh_proj_fn is not None:
                e_norm = _rms_norm_f32(self.embed_fn(cur_tok), eps=self.norm_eps)
                h_norm = _rms_norm_f32(cur_h, eps=self.norm_eps)
                fused = np.concatenate([e_norm, h_norm], axis=-1)
                cur_h = np.asarray(self.eh_proj_fn(fused), dtype=np.float32).ravel()
            if self.mtp_block_fn is not None:
                cur_h = np.asarray(self.mtp_block_fn(cur_h), dtype=np.float32).ravel()
            logits = np.asarray(self.lm_head_fn(cur_h), dtype=np.float32).ravel()
            if temperature <= 0.0:
                nxt = int(np.argmax(logits))
            else:
                probs = _softmax_f32(logits, temperature=temperature)
                if use_sparse:
                    s_eff = min(int(top_s), int(probs.size), 64)
                    idx = np.argpartition(probs, -s_eff)[-s_eff:]
                    idx = idx[np.argsort(-probs[idx])]
                    sp_p = probs[idx].astype(np.float32)
                    sp_p /= max(float(np.sum(sp_p)), 1e-30)
                    assert gen_rng is not None
                    nxt = int(idx[int(gen_rng.choice(s_eff, p=sp_p))])
                    sparse_flags[-1] = True
                    top_ids_list[-1] = idx.astype(np.int32)
                    top_probs_list[-1] = sp_p
                else:
                    assert gen_rng is not None
                    nxt = int(gen_rng.choice(int(probs.size), p=probs))
            out.append(nxt)
            cur_tok = nxt
            top_ids_list.append(None)
            top_probs_list.append(None)
            sparse_flags.append(False)

        return SelfDraftProposal(
            tokens=out,
            is_sparse_dist=sparse_flags if use_sparse else None,
            draft_top_ids=top_ids_list if use_sparse else None,
            draft_top_probs=top_probs_list if use_sparse else None,
            strategy=self.strategy_name,
            metadata={"mtp_mode": "sequential"},
        )

    def _draft_medusa(self, h_penult: np.ndarray, k_steps: int) -> SelfDraftProposal:
        h = np.asarray(h_penult, dtype=np.float32).ravel()
        out: list[int] = []
        for head in self.medusa_heads[:k_steps]:
            logits = np.asarray(head(h), dtype=np.float32).ravel()
            out.append(int(np.argmax(logits)))
        return SelfDraftProposal(
            tokens=out,
            strategy=self.strategy_name,
            metadata={"mtp_mode": "medusa"},
        )

    def _draft_bottleneck(self, h_penult: np.ndarray, k_steps: int) -> SelfDraftProposal:
        if self.bottleneck_down is None or self.bottleneck_up is None or self.lm_head_fn is None:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)
        cur_h = np.asarray(h_penult, dtype=np.float32).ravel()
        out: list[int] = []
        for _ in range(k_steps):
            z = self._apply_linear_or_fn(self.bottleneck_down, cur_h)
            z = _silu_f32(z)
            delta = self._apply_linear_or_fn(self.bottleneck_up, z)
            cur_h = cur_h + delta
            logits = np.asarray(self.lm_head_fn(cur_h), dtype=np.float32).ravel()
            out.append(int(np.argmax(logits)))
        return SelfDraftProposal(
            tokens=out,
            strategy=self.strategy_name,
            metadata={"mtp_mode": "bottleneck"},
        )

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: int,
        *,
        h_penultimate: Optional[np.ndarray] = None,
        temperature: float = 0.0,
        top_s: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> SelfDraftProposal:
        """Draft `k_steps` tokens from true penultimate hidden state `h_t^(L)`."""
        k = max(0, int(k_steps))
        h = h_penultimate if h_penultimate is not None else self._last_hidden
        if k == 0 or not prefix_tokens or h is None:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)
        if self.mode == "medusa":
            return self._draft_medusa(h, k)
        if self.mode == "bottleneck":
            return self._draft_bottleneck(h, k)
        return self._draft_sequential(
            int(prefix_tokens[-1]),
            h,
            k,
            temperature=temperature,
            top_s=top_s,
            rng=rng,
        )


# ---------------------------------------------------------------------------
# 4. PrecisionTierSelfDrafter (BF16-X4/X8 core-only view or sparse FFN)
# ---------------------------------------------------------------------------
class PrecisionTierSelfDrafter(_BaseSelfDrafter):
    """Zero-extra-RAM precision-tier draft proposer (BF16-X4/X8 core or sparse FFN)."""

    strategy_name = "precision_tier"

    def __init__(
        self,
        *,
        draft_mode: int = _ffi.NEXUS_DRAFT_VIEW_X8_CORE,
        block_keep_frac: float = 0.5,
        tau_gate: float = 0.0,
        accumulate: bool = False,
    ) -> None:
        self.draft_mode = int(draft_mode)
        self.block_keep_frac = float(block_keep_frac)
        self.tau_gate = float(tau_gate)
        self.accumulate = bool(accumulate)
        self._last_hidden: Optional[np.ndarray] = None

    def linear_draft(self, mat: Any, x_f32: np.ndarray) -> np.ndarray:
        """Evaluate zero-extra-RAM draft view on a `NexusMatrix` or generic linear."""
        x = np.asarray(x_f32, dtype=np.float32)
        fn = getattr(mat, "gemm_draft_view", None)
        if callable(fn):
            return np.asarray(
                fn(x, draft_mode=self.draft_mode, block_keep_frac=self.block_keep_frac),
                dtype=np.float32,
            )
        fn_core = getattr(mat, "gemm_core", None)
        if callable(fn_core):
            return np.asarray(fn_core(x), dtype=np.float32)
        return np.asarray(mat(x), dtype=np.float32)

    def ffn_draft(
        self,
        w_gate: Any,
        w_up: Any,
        w_down: Any,
        x_f32: np.ndarray,
    ) -> np.ndarray:
        """Execute BF16-X8/sparse SwiGLU draft view (0 B extra RAM) with exact fallback."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        hg = int(getattr(w_gate, "_handle", 0) or 0)
        hu = int(getattr(w_up, "_handle", 0) or 0)
        hd = int(getattr(w_down, "_handle", 0) or 0)
        if hg and hu and hd and getattr(w_gate, "is_native", False):
            nat = _ffi.swiglu_draft_view_f32(
                hg,
                hu,
                hd,
                x,
                draft_mode=self.draft_mode,
                block_keep_frac=self.block_keep_frac,
                tau_gate=self.tau_gate,
                accumulate=self.accumulate,
            )
            if nat is not None:
                return nat
        g = self.linear_draft(w_gate, x)
        u = self.linear_draft(w_up, x)
        act = _silu_f32(g) * u
        if self.tau_gate > 0.0:
            act = np.where(np.abs(act) >= np.float32(self.tau_gate), act, np.float32(0.0))
        return self.linear_draft(w_down, act)

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: int,
        *,
        draft_step_fn: Optional[Callable[[list[int], int], int]] = None,
    ) -> SelfDraftProposal:
        k = max(0, int(k_steps))
        if k == 0 or not prefix_tokens or draft_step_fn is None:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)
        cur = [int(t) for t in prefix_tokens]
        toks: list[int] = []
        for step in range(k):
            nxt = int(draft_step_fn(cur, step))
            toks.append(nxt)
            cur.append(nxt)
        return SelfDraftProposal(
            tokens=toks,
            strategy=self.strategy_name,
            metadata={
                "draft_mode": self.draft_mode,
                "block_keep_frac": self.block_keep_frac,
                "tau_gate": self.tau_gate,
                "extra_ram_bytes": 0,
            },
        )


__all__ = [
    "LayerSkipSelfDrafter",
    "MTPNativeDrafter",
    "MoESparseSelfDrafter",
    "PrecisionTierSelfDrafter",
    "SelfDraftProposal",
    "fit_ridge_diag_bridge",
]
