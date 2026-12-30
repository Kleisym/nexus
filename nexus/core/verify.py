"""NEXUS-VERIFY: Mathematically Exact (KL == 0) Speculative Linear & Tree Verifier.

Implements:
  1. Exact Linear Rejection Sampling (greedy + stochastic, KL(p_nexus || p_exact) == 0).
  2. Exact Multi-Branch Speculative Tree Verification:
     - Topological node representation with uint64 causal ancestor bitmasks (`B <= 63`).
     - Hybrid Deterministic-SAM + Without-Replacement Rejection Sampling (`KL == 0`).
     - O(a) in-place zero-copy KV compaction index schedule.
  3. Certified Exact T > 0 Gumbel-Max Branch-and-Bound sampler proving strict KL == 0
     while evaluating exact rows only on surviving candidates.
  4. Adaptive Draft Horizon K* / Tree Budget B* controllers (Dense & MoE aware).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .. import native_ffi as _ffi


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64)
    if temperature > 0.0 and temperature != 1.0:
        z = z / temperature
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# 1. Exact Linear Rejection Sampling (KL == 0)
# ---------------------------------------------------------------------------
def verify_linear_exact(
    draft_tokens: Sequence[int],
    draft_probs_list: Sequence[np.ndarray] | None,
    target_logits: np.ndarray,
    *,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], int]:
    """Verify K drafted tokens against exact target logits [K+1, V].

    Returns:
      (emitted_tokens, num_draft_accepted)
      Guaranteed to emit between 1 and K+1 exact tokens from p_target (KL == 0).
    """
    k_len = len(draft_tokens)
    if target_logits.shape[0] != k_len + 1:
        raise ValueError(f"Expected target_logits shape[0]=={k_len + 1}, got {target_logits.shape[0]}")

    if temperature <= 0.0:
        preds = np.argmax(target_logits, axis=-1)
        if k_len == 0:
            return [int(preds[0])], 0
        draft_arr = np.asarray(draft_tokens, dtype=np.int64)
        mismatches = np.flatnonzero(preds[:k_len] != draft_arr)
        if mismatches.size == 0:
            return preds.tolist(), k_len
        first_bad = int(mismatches[0])
        return preds[: first_bad + 1].tolist(), first_bad

    if rng is None:
        rng = np.random.default_rng()
    if draft_probs_list is None or len(draft_probs_list) != k_len:
        raise ValueError("draft_probs_list of length len(draft_tokens) required when temperature > 0")

    emitted = []
    accepted = 0
    for i in range(k_len):
        p = _softmax(target_logits[i], temperature)
        q = np.asarray(draft_probs_list[i], dtype=np.float64)
        x = int(draft_tokens[i])
        qx = float(q[x])
        px = float(p[x])
        acc_prob = 1.0 if qx <= 0.0 else min(1.0, px / qx)
        if float(rng.random()) < acc_prob:
            emitted.append(x)
            accepted += 1
        else:
            diff = np.maximum(0.0, p - q)
            s = float(np.sum(diff))
            if s <= 1e-15:
                next_tok = int(rng.choice(len(p), p=p))
            else:
                next_tok = int(rng.choice(len(p), p=diff / s))
            emitted.append(next_tok)
            return emitted, accepted

    p_bonus = _softmax(target_logits[k_len], temperature)
    emitted.append(int(rng.choice(len(p_bonus), p=p_bonus)))
    return emitted, accepted


# ---------------------------------------------------------------------------
# 2. Multi-Branch Speculative Tree Structure & Exact Verification (KL == 0)
# ---------------------------------------------------------------------------
@dataclass
class SpecTree:
    """Topological speculative verification tree (root index 0 = last verified token)."""

    token_ids: list[int] = field(default_factory=list)
    parents: list[int] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    anc_masks: list[int] = field(default_factory=list)
    is_sam: list[bool] = field(default_factory=list)
    children: list[list[int]] = field(default_factory=list)
    parent_draft_probs: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    @classmethod
    def create(cls, root_token_id: int) -> SpecTree:
        return cls(
            token_ids=[int(root_token_id)],
            parents=[-1],
            depths=[0],
            anc_masks=[1],
            is_sam=[False],
            children=[[]],
        )

    def add_child(self, parent_idx: int, token_id: int, *, is_sam: bool = False) -> int:
        idx = len(self.token_ids)
        if idx >= 64:
            raise ValueError("Tree bitmask supports up to 64 nodes per wave")
        if not (0 <= parent_idx < idx):
            raise ValueError("Tree must stay in topological order (parent < child)")
        self.token_ids.append(int(token_id))
        self.parents.append(parent_idx)
        self.depths.append(self.depths[parent_idx] + 1)
        self.anc_masks.append(self.anc_masks[parent_idx] | (1 << idx))
        self.is_sam.append(is_sam)
        self.children.append([])
        self.children[parent_idx].append(idx)
        return idx

    def causal_attention_mask(self, prefix_len: int) -> np.ndarray:
        """Build exact [N, prefix_len + N] boolean causal attention mask (True = attend)."""
        n = self.num_nodes
        mask = np.zeros((n, prefix_len + n), dtype=bool)
        mask[:, :prefix_len] = True
        for i in range(n):
            am = self.anc_masks[i]
            for j in range(i + 1):
                if (am >> j) & 1:
                    mask[i, prefix_len + j] = True
        return mask

    def position_ids(self, prefix_len: int) -> np.ndarray:
        """Exact RoPE position IDs for each tree node."""
        return np.asarray([prefix_len + d for d in self.depths], dtype=np.int64)


def spec_tree_to_c_buf(tree: SpecTree) -> Any | None:
    """Convert a `SpecTree` (`<= 64` nodes) into `NexusSpecTreeBufC` for native verification."""
    cls = getattr(_ffi, "NexusSpecTreeBufC", None)
    if cls is None or tree.num_nodes <= 0 or tree.num_nodes > 64:
        return None
    buf = cls()
    n = tree.num_nodes
    for i in range(n):
        buf.token_ids[i] = int(tree.token_ids[i])
        buf.parents[i] = int(tree.parents[i])
        buf.depths[i] = int(tree.depths[i])
        buf.is_sam[i] = 1 if tree.is_sam[i] else 0
        buf.anc_masks[i] = int(tree.anc_masks[i])
        buf.node_probs[i] = 1.0 if i == 0 else 0.5
    buf.num_nodes = int(n)
    return buf


def spec_tree_from_c_buf(buf: Any) -> SpecTree:
    """Materialize a Python `SpecTree` from a native `NexusSpecTreeBufC`."""
    n = int(buf.num_nodes)
    token_ids = [int(buf.token_ids[i]) for i in range(n)]
    parents = [int(buf.parents[i]) for i in range(n)]
    depths = [int(buf.depths[i]) for i in range(n)]
    anc_masks = [int(buf.anc_masks[i]) for i in range(n)]
    is_sam = [bool(buf.is_sam[i]) for i in range(n)]
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        p = parents[i]
        if 0 <= p < i:
            children[p].append(i)
    return SpecTree(
        token_ids=token_ids,
        parents=parents,
        depths=depths,
        anc_masks=anc_masks,
        is_sam=is_sam,
        children=children,
    )


def verify_tree_exact(
    tree: SpecTree,
    target_logits: np.ndarray,
    *,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """Verify a multi-branch SpecTree against exact target_logits [N, V].

    Returns:
      (emitted_tokens, accepted_node_indices)
      Guaranteed strict KL(p_nexus || p_target) == 0 for both T == 0 and T > 0.
    """
    if target_logits.shape[0] != tree.num_nodes:
        raise ValueError(f"Expected target_logits shape[0]=={tree.num_nodes}, got {target_logits.shape[0]}")
    logits_f32 = (
        target_logits
        if target_logits.dtype == np.float32
        else np.asarray(target_logits, dtype=np.float32)
    )
    if (
        0 < tree.num_nodes <= 64
        and not tree.parent_draft_probs
        and all(tree.is_sam[1:])
        and _is_native_ready()
    ):
        fn_exact = getattr(_ffi, "spec_verify_tree_exact_f32", None)
        if callable(fn_exact):
            cbuf = spec_tree_to_c_buf(tree)
            if cbuf is not None:
                seed_u64 = (
                    int(rng.integers(1, (1 << 63) - 1, dtype=np.int64))
                    if (temperature > 0.0 and rng is not None)
                    else (
                        int(np.random.default_rng().integers(1, (1 << 63) - 1, dtype=np.int64))
                        if temperature > 0.0
                        else 0
                    )
                )
                nat_ex = fn_exact(cbuf, logits_f32, temperature=float(temperature), rng_seed=seed_u64)
                if nat_ex is not None:
                    return nat_ex
    if temperature <= 0.0 and tree.num_nodes > 0:
        fn_verify = getattr(_ffi, "spec_verify_tree_greedy_f32", None)
        if callable(fn_verify) and _is_native_ready():
            nat_res = fn_verify(tree.parents, tree.token_ids, logits_f32)
            if nat_res is not None:
                return nat_res
    if rng is None and temperature > 0.0:
        rng = np.random.default_rng()

    accepted_nodes: list[int] = [0]
    emitted: list[int] = []
    cur = 0

    while True:
        kids = tree.children[cur]
        if temperature <= 0.0:
            t_star = int(np.argmax(target_logits[cur]))
            matched_child = -1
            for ch in kids:
                if tree.token_ids[ch] == t_star:
                    matched_child = ch
                    break
            emitted.append(t_star)
            if matched_child >= 0:
                accepted_nodes.append(matched_child)
                cur = matched_child
                continue
            return emitted, accepted_nodes

        assert rng is not None
        q_res = _softmax(target_logits[cur], temperature)
        if not kids:
            bonus = int(rng.choice(len(q_res), p=q_res))
            emitted.append(bonus)
            return emitted, accepted_nodes

        base_p_draft = tree.parent_draft_probs.get(cur)
        rejected_set: set[int] = set()
        accepted_child = -1

        for ch in kids:
            x = tree.token_ids[ch]
            if x in rejected_set:
                continue
            qx = float(q_res[x])

            if tree.is_sam[ch] or base_p_draft is None:
                if float(rng.random()) < qx:
                    accepted_child = ch
                    emitted.append(x)
                    break
                rejected_set.add(x)
                q_res = q_res.copy()
                q_res[x] = 0.0
                rem = float(np.sum(q_res))
                if rem <= 1e-15:
                    break
                q_res /= rem
            else:
                p_cond = base_p_draft.astype(np.float64, copy=True)
                for r_tok in rejected_set:
                    p_cond[r_tok] = 0.0
                p_sum = float(np.sum(p_cond))
                if p_sum <= 1e-15:
                    if float(rng.random()) < qx:
                        accepted_child = ch
                        emitted.append(x)
                        break
                    rejected_set.add(x)
                    q_res = q_res.copy()
                    q_res[x] = 0.0
                    rem = float(np.sum(q_res))
                    if rem <= 1e-15:
                        break
                    q_res /= rem
                    continue
                p_cond /= p_sum
                px = float(p_cond[x])
                acc_prob = 1.0 if px <= 0.0 else min(1.0, qx / px)
                if float(rng.random()) < acc_prob:
                    accepted_child = ch
                    emitted.append(x)
                    break
                rejected_set.add(x)
                diff = np.maximum(0.0, q_res - p_cond)
                rem = float(np.sum(diff))
                if rem <= 1e-15:
                    break
                q_res = diff / rem

        if accepted_child >= 0:
            accepted_nodes.append(accepted_child)
            cur = accepted_child
            continue

        bonus = int(rng.choice(len(q_res), p=q_res))
        emitted.append(bonus)
        return emitted, accepted_nodes


def _is_native_ready() -> bool:
    fn_load = getattr(_ffi, "load_core_lib", None)
    if callable(fn_load):
        fn_load()
    return bool(getattr(_ffi, "native_available", False))


def _apply_sampling_filters(
    logits: np.ndarray,
    temperature: float,
    *,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Compute exact float64 probability vector after temperature, top_k, min_p, and top_p."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    if z.size == 0:
        raise ValueError("Empty logits vector")
    inv_t = 1.0 / max(float(temperature), 1e-6)
    z = z * inv_t
    z = z - np.max(z)
    p = np.exp(np.clip(z, -80.0, 0.0))
    s = float(np.sum(p))
    if not np.isfinite(s) or s <= 0.0:
        out = np.zeros_like(p)
        out[int(np.argmax(logits))] = 1.0
        return out
    p /= s

    tk = int(top_k)
    if 0 < tk < p.size:
        idx = np.argpartition(p, -tk)[-tk:]
        mask = np.zeros(p.size, dtype=bool)
        mask[idx] = True
        p = np.where(mask, p, 0.0)

    mp = float(min_p)
    if mp > 0.0:
        pmax = float(np.max(p))
        if pmax > 0.0:
            p = np.where(p >= mp * pmax, p, 0.0)

    tp = float(top_p)
    if 0.0 < tp < 1.0:
        tot = float(np.sum(p))
        if tot > 0.0:
            cutoff = tp * tot
            order = np.argsort(-p, kind="stable")
            csum = np.cumsum(p[order])
            prev_csum = csum - p[order]
            keep = prev_csum < cutoff
            keep[0] = True
            mask = np.zeros(p.size, dtype=bool)
            mask[order[keep]] = True
            p = np.where(mask, p, 0.0)

    rem = float(np.sum(p))
    if rem <= 1e-30:
        out = np.zeros_like(p)
        out[int(np.argmax(logits))] = 1.0
        return out
    return p / rem


def spec_tree_v2_to_c_buf(
    tree: SpecTree,
    *,
    is_sparse_dist: Sequence[bool] | None = None,
    draft_top_ids: Sequence[Sequence[int] | np.ndarray | None] | None = None,
    draft_top_probs: Sequence[Sequence[float] | np.ndarray | None] | None = None,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> Any | None:
    """Convert a `SpecTree` (`<= 64` nodes) + optional sparse top-S distributions to `NexusSpecTreeV2BufC`."""
    cls = getattr(_ffi, "NexusSpecTreeV2BufC", None)
    if cls is None or tree.num_nodes <= 0 or tree.num_nodes > 64:
        return None
    buf = cls()
    n = tree.num_nodes
    base = buf.base
    for i in range(n):
        base.token_ids[i] = int(tree.token_ids[i])
        base.parents[i] = int(tree.parents[i])
        base.depths[i] = int(tree.depths[i])
        base.is_sam[i] = 1 if tree.is_sam[i] else 0
        base.anc_masks[i] = int(tree.anc_masks[i])
        base.node_probs[i] = 1.0 if i == 0 else 0.5
        if is_sparse_dist is not None and i < len(is_sparse_dist) and is_sparse_dist[i]:
            if (
                draft_top_ids is not None
                and draft_top_probs is not None
                and i < len(draft_top_ids)
                and i < len(draft_top_probs)
                and draft_top_ids[i] is not None
                and draft_top_probs[i] is not None
            ):
                tids = np.asarray(draft_top_ids[i], dtype=np.int32).ravel()
                tprs = np.asarray(draft_top_probs[i], dtype=np.float32).ravel()
                s_cnt = min(64, int(tids.size), int(tprs.size))
                if s_cnt > 0:
                    buf.is_sparse_dist[i] = 1
                    buf.top_s[i] = int(s_cnt)
                    row_off = i * 64
                    for j in range(s_cnt):
                        buf.draft_top_ids[row_off + j] = int(tids[j])
                        buf.draft_top_probs[row_off + j] = float(tprs[j])
    base.num_nodes = int(n)
    buf.top_k = max(0, int(top_k))
    buf.top_p = float(top_p)
    buf.min_p = float(min_p)
    buf.reserved_v2 = 0
    return buf


def verify_tree_exact_v2(
    tree: SpecTree,
    target_logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    is_sparse_dist: Sequence[bool] | None = None,
    draft_top_ids: Sequence[Sequence[int] | np.ndarray | None] | None = None,
    draft_top_probs: Sequence[Sequence[float] | np.ndarray | None] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """Exact KL == 0 multi-branch tree verifier v2 (Type-1 point-mass + Type-2 sparse top-S).

    Supports exact argmax parity for `temperature <= 0` and exact `top_k`/`top_p`/`min_p`
    filtered categorical sampling for `temperature > 0`, calling native
    `nexus_spec_verify_tree_exact_v2_f32` when available with an exact O(S) sparse
    residual Python fallback.
    """
    if target_logits.shape[0] != tree.num_nodes:
        raise ValueError(f"Expected target_logits shape[0]=={tree.num_nodes}, got {target_logits.shape[0]}")
    logits_f32 = (
        target_logits
        if target_logits.dtype == np.float32
        else np.asarray(target_logits, dtype=np.float32)
    )
    if rng is None and temperature > 0.0:
        rng = np.random.default_rng()

    # Try native v2 verifier when tree fits 64-node bitmask and no dense dict overrides are attached.
    if (
        0 < tree.num_nodes <= 64
        and not tree.parent_draft_probs
        and _is_native_ready()
    ):
        fn_v2 = getattr(_ffi, "spec_verify_tree_exact_v2_f32", None)
        if callable(fn_v2):
            cbuf = spec_tree_v2_to_c_buf(
                tree,
                is_sparse_dist=is_sparse_dist,
                draft_top_ids=draft_top_ids,
                draft_top_probs=draft_top_probs,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
            )
            if cbuf is not None:
                seed_u64 = (
                    int(rng.integers(1, (1 << 63) - 1, dtype=np.int64))
                    if (temperature > 0.0 and rng is not None)
                    else 0
                )
                nat_res = fn_v2(cbuf, logits_f32, temperature=float(temperature), rng_seed=seed_u64)
                if nat_res is not None:
                    return nat_res

    # Exact Python O(S) sparse residual fallback.
    accepted_nodes: list[int] = [0]
    emitted: list[int] = []
    cur = 0
    while True:
        kids = tree.children[cur]
        if temperature <= 0.0:
            t_star = int(np.argmax(logits_f32[cur]))
            matched_child = -1
            for ch in kids:
                if tree.token_ids[ch] == t_star:
                    matched_child = ch
                    break
            emitted.append(t_star)
            if matched_child >= 0:
                accepted_nodes.append(matched_child)
                cur = matched_child
                continue
            return emitted, accepted_nodes

        assert rng is not None
        p_orig = _apply_sampling_filters(
            logits_f32[cur],
            temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
        )
        if not kids:
            emitted.append(int(rng.choice(len(p_orig), p=p_orig)))
            return emitted, accepted_nodes

        p_rem = p_orig.copy()
        mass_rem = 1.0
        rejected_set: set[int] = set()
        accepted_child = -1

        node_is_sparse = (
            is_sparse_dist is not None
            and cur < len(is_sparse_dist)
            and bool(is_sparse_dist[cur])
            and draft_top_ids is not None
            and draft_top_probs is not None
            and cur < len(draft_top_ids)
            and cur < len(draft_top_probs)
            and draft_top_ids[cur] is not None
            and draft_top_probs[cur] is not None
        )
        sparse_pairs: list[tuple[int, float]] = []
        if node_is_sparse:
            tids_raw = np.asarray(draft_top_ids[cur], dtype=np.int64).ravel()  # type: ignore[index]
            tprs_raw = np.asarray(draft_top_probs[cur], dtype=np.float64).ravel()  # type: ignore[index]
            lim = min(int(tids_raw.size), int(tprs_raw.size))
            vocab_sz = int(p_orig.size)
            for j in range(lim):
                tid = int(tids_raw[j])
                pr = float(tprs_raw[j])
                if 0 <= tid < vocab_sz and pr > 0.0:
                    sparse_pairs.append((tid, pr))

        dense_draft = tree.parent_draft_probs.get(cur)

        for ch in kids:
            x = int(tree.token_ids[ch])
            if x in rejected_set or mass_rem <= 1e-15:
                continue
            qx = float(p_rem[x]) / mass_rem

            if sparse_pairs and not tree.is_sam[ch]:
                active = [(tid, pr) for tid, pr in sparse_pairs if tid not in rejected_set]
                p_sum = sum(pr for _, pr in active)
                px_raw = 0.0
                for tid, pr in active:
                    if tid == x:
                        px_raw += pr
                if p_sum <= 1e-15 or px_raw <= 0.0:
                    # Type-1 exact point-mass fallback when draft mass at x is zero.
                    if float(rng.random()) < qx:
                        accepted_child = ch
                        emitted.append(x)
                        break
                    rejected_set.add(x)
                    mass_rem -= float(p_rem[x])
                    p_rem[x] = 0.0
                    continue
                px = px_raw / p_sum
                acc_prob = min(1.0, qx / px)
                if float(rng.random()) < acc_prob:
                    accepted_child = ch
                    emitted.append(x)
                    break
                rejected_set.add(x)
                # O(S) sparse residual update: touches only active top-S entries.
                scale_q = mass_rem / p_sum
                for tid, pr in active:
                    old_v = float(p_rem[tid])
                    new_v = max(0.0, old_v - scale_q * pr)
                    p_rem[tid] = new_v
                    mass_rem -= (old_v - new_v)
            elif dense_draft is not None and not tree.is_sam[ch]:
                p_cond = dense_draft.astype(np.float64, copy=True)
                for r_tok in rejected_set:
                    p_cond[r_tok] = 0.0
                p_sum = float(np.sum(p_cond))
                if p_sum <= 1e-15 or float(p_cond[x]) <= 0.0:
                    if float(rng.random()) < qx:
                        accepted_child = ch
                        emitted.append(x)
                        break
                    rejected_set.add(x)
                    mass_rem -= float(p_rem[x])
                    p_rem[x] = 0.0
                    continue
                p_cond /= p_sum
                acc_prob = min(1.0, qx / float(p_cond[x]))
                if float(rng.random()) < acc_prob:
                    accepted_child = ch
                    emitted.append(x)
                    break
                rejected_set.add(x)
                new_rem = np.maximum(0.0, p_rem - mass_rem * p_cond)
                p_rem = new_rem
                mass_rem = float(np.sum(p_rem))
            else:
                # Type-1 point-mass (deterministic / SAM child).
                if float(rng.random()) < qx:
                    accepted_child = ch
                    emitted.append(x)
                    break
                rejected_set.add(x)
                mass_rem -= float(p_rem[x])
                p_rem[x] = 0.0

        if accepted_child >= 0:
            accepted_nodes.append(accepted_child)
            cur = accepted_child
            continue

        if mass_rem <= 1e-15:
            bonus = int(rng.choice(len(p_orig), p=p_orig))
        else:
            probs_bon = p_rem / mass_rem
            probs_bon /= max(float(np.sum(probs_bon)), 1e-30)
            bonus = int(rng.choice(len(probs_bon), p=probs_bon))
        emitted.append(bonus)
        return emitted, accepted_nodes


def compact_kv_indices(prefix_len: int, accepted_nodes: Sequence[int]) -> list[tuple[int, int]]:
    """Return exact O(a) in-place (src_slot, dst_slot) KV copies with zero overwrite hazards."""
    copies: list[tuple[int, int]] = []
    for k, node_idx in enumerate(accepted_nodes):
        if node_idx < k:
            raise ValueError("Topological invariant violated: accepted_nodes[k] must be >= k")
        src = prefix_len + node_idx
        dst = prefix_len + k
        if src != dst:
            copies.append((src, dst))
    return copies


# ---------------------------------------------------------------------------
# 3. Certified Exact Gumbel-Max Branch-and-Bound Sampler (T > 0, KL == 0)
# ---------------------------------------------------------------------------
def certified_gumbel_sample_exact(
    y_core: np.ndarray,
    err_ub: np.ndarray,
    exact_eval_fn: Callable[[np.ndarray], np.ndarray],
    *,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[int, int]:
    """Provably exact T > 0 categorical sampling from Softmax(y_exact / T) with KL == 0."""
    if rng is None:
        rng = np.random.default_rng()
    vocab_size = y_core.shape[0]
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=vocab_size)
    gumbel = -np.log(-np.log(u))
    inv_t = 1.0 / max(temperature, 1e-6)

    lo = y_core * inv_t - err_ub * inv_t + gumbel
    hi = y_core * inv_t + err_ub * inv_t + gumbel

    seed_k = min(4, vocab_size)
    seed_idx = np.argpartition(hi, -seed_k)[-seed_k:]
    seed_exact = exact_eval_fn(seed_idx) * inv_t + gumbel[seed_idx]
    best_lo = max(float(np.max(lo)), float(np.max(seed_exact)))

    surv_idx = np.flatnonzero(hi >= (best_lo - 1e-6))
    surv_exact = exact_eval_fn(surv_idx) * inv_t + gumbel[surv_idx]
    winner = int(surv_idx[int(np.argmax(surv_exact))])
    return winner, int(surv_idx.size)


# ---------------------------------------------------------------------------
# 4. Adaptive Speculative Budget Controllers
# ---------------------------------------------------------------------------
def optimal_draft_horizon_dense(alpha: float, gamma: float, k_max: int = 16) -> int:
    """Discrete exact maximization of S(K) = (1 - alpha^(K+1)) / ((1 - alpha) * (1 + gamma*K))."""
    if alpha <= 0.05:
        return 0
    best_k = 0
    best_s = 1.0
    for k in range(1, k_max + 1):
        e_tok = (1.0 - (alpha ** (k + 1))) / max(1.0 - alpha, 1e-9)
        s = e_tok / (1.0 + gamma * k)
        if s > best_s:
            best_s = s
            best_k = k
    return best_k


def optimal_moe_tree_budget(
    *,
    alpha1: float,
    alpha2: float,
    n_experts: int,
    top_k: int,
    cold_miss_frac: float,
    expert_bytes: float,
    shared_bytes: float,
    io_bw_bytes_s: float,
    t_draft_per_node_s: float,
    intra_wave_overlap: float = 0.45,
    b_max: int = 32,
) -> tuple[int, float]:
    """Solve live wave-cost optimizer B* balancing tree acceptance vs MoE I/O wall."""
    best_b = 0
    best_tps = 0.0
    for b in range(0, b_max + 1):
        m = b + 1
        if b == 0:
            tau = 1.0
        else:
            eff_a = min(0.99, alpha1 + 0.35 * max(0.0, alpha2 - alpha1))
            eff_depth = max(1.0, b * 0.65)
            tau = (1.0 - (eff_a ** (eff_depth + 1.0))) / max(1.0 - eff_a, 1e-6)
            tau = min(tau, 1.0 + b)

        m_eff = 1.0 + (m - 1.0) * (1.0 - intra_wave_overlap)
        u_total = n_experts * (1.0 - ((1.0 - top_k / max(1, n_experts)) ** m_eff))
        u_cold = u_total * cold_miss_frac
        t_io = (shared_bytes + u_cold * expert_bytes) / max(io_bw_bytes_s, 1.0)
        t_wave = b * t_draft_per_node_s + t_io
        tps = tau / max(t_wave, 1e-9)
        if tps > best_tps:
            best_tps = tps
            best_b = b
    return best_b, best_tps


__all__ = [
    "SpecTree",
    "certified_gumbel_sample_exact",
    "compact_kv_indices",
    "optimal_draft_horizon_dense",
    "optimal_moe_tree_budget",
    "spec_tree_from_c_buf",
    "spec_tree_to_c_buf",
    "spec_tree_v2_to_c_buf",
    "verify_linear_exact",
    "verify_tree_exact",
    "verify_tree_exact_v2",
]
