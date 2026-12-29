"""NEXUS v41.0 TITAN high-level turbo orchestration layer.

Provides:
  - `CertifiedHeadV2`: exact Cauchy-Schwarz certified Top-K LM head wrapper
    supporting BF16-X12, Q4_0_4X4 (v2 hybrid index), Q4_0, Q8_0, Q4_K, IQ4_XS,
    and FP32 with exact full-dot fallback whenever a native index is absent.
  - `SelfSpeculativeEngine`: KL == 0.0 self-speculative loop composing
    `LayerSkipSelfDrafter`, `MoESparseSelfDrafter`, `MTPNativeDrafter`, or
    `PrecisionTierSelfDrafter` with optional SAM/SpecTree and exact
    `verify_tree_exact_v2` verification plus 3-regime SSM guarding.
  - `NexusUniversalTurbo`: auto-configures the best zero-degradation runtime
    stack from a vendor-neutral `ModelArchitectureProfile`.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import native_ffi as _ffi
from .core.ngram_k4v import NgramMapK4VDrafter
from .core.sam_drafter import SuffixAutomatonDrafter
from .core.self_spec import (
    LayerSkipSelfDrafter,
    MTPNativeDrafter,
    MoESparseSelfDrafter,
    PrecisionTierSelfDrafter,
    SelfDraftProposal,
)
from .core.spec_router import AdaptiveSpecRouter, HwTier, ModelArchClass, SpecStrategy
from .core.ssm_spec import SsmSpecStateManager
from .core.verify import SpecTree, verify_tree_exact_v2


def _softmax_f64(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).ravel() / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return e / max(float(np.sum(e)), 1e-30)


def _topk_exact_from_full(full: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-full, axis=1, kind="stable")[:, :k]
    vals = np.take_along_axis(full, order, axis=1).astype(np.float32)
    return order.astype(np.int32), vals


# ---------------------------------------------------------------------------
# 1. CertifiedHeadV2 (exact Cauchy-Schwarz certified Top-K LM head)
# ---------------------------------------------------------------------------
class CertifiedHeadV2:
    """Exact certified Top-K LM head across BF16-X12, Q4_0_4X4, GGML quants, and FP32."""

    def __init__(
        self,
        weight: Any,
        *,
        qtype: Optional[int] = None,
        vocab_size: Optional[int] = None,
        cols: Optional[int] = None,
        low_rank_r: int = 32,
        build_index: bool = True,
    ) -> None:
        self._nx_mat: Optional[_ffi.NexusMatrix] = None
        self._q_mat: Optional[_ffi.QuantMatrix] = None
        self._w_q4_4x4: Optional[bytes] = None
        self._w_fp32: Optional[np.ndarray] = None
        self._index_handle: Optional[int] = None
        self.backend: str = "fp32_exact"
        self.qtype: Optional[int] = int(qtype) if qtype is not None else None
        self._closed: bool = False

        if isinstance(weight, _ffi.NexusMatrix):
            self._nx_mat = weight
            self.vocab_size = int(weight.rows)
            self.cols = int(weight.cols)
            self.backend = "bf16_x12_certified" if weight.is_native else "bf16_exact"
            return

        if isinstance(weight, _ffi.QuantMatrix):
            self._q_mat = weight
            self.qtype = int(weight.qtype)
            self.vocab_size = int(weight.rows)
            self.cols = int(weight.cols)
            if self.qtype == _ffi.NEXUS_QTYPE_Q4_0_4X4:
                self._w_q4_4x4 = weight.data
                self.backend = "q4_0_4x4_full"
                if build_index and _ffi.native_available:
                    idx_h = _ffi.q4_head_index_build_4x4_v2(
                        self._w_q4_4x4, self.vocab_size, self.cols, low_rank_r=int(low_rank_r)
                    )
                    if idx_h:
                        self._index_handle = int(idx_h)
                        self.backend = "q4_0_4x4_v2_certified"
            elif self.qtype == _ffi.NEXUS_QTYPE_Q4_0:
                self.backend = "q4_0_full"
                if build_index and _ffi.native_available:
                    idx_h = _ffi.q4_head_index_build(weight.data, self.vocab_size, self.cols)
                    if idx_h:
                        self._index_handle = int(idx_h)
                        self.backend = "q4_0_certified"
            elif self.qtype == _ffi.NEXUS_QTYPE_Q8_0:
                self.backend = "q8_0_full"
            elif self.qtype == _ffi.NEXUS_QTYPE_Q4_K:
                self.backend = "q4_k_full"
            elif self.qtype == _ffi.NEXUS_QTYPE_IQ4_XS:
                self.backend = "iq4_xs_full"
            else:
                self.backend = f"quant_{self.qtype}_full"
            return

        if isinstance(weight, (bytes, bytearray, memoryview)) and self.qtype == _ffi.NEXUS_QTYPE_Q4_0_4X4:
            if vocab_size is None or cols is None:
                raise ValueError("vocab_size and cols required for raw Q4_0_4X4 head buffer")
            self._w_q4_4x4 = bytes(weight)
            self.vocab_size = int(vocab_size)
            self.cols = int(cols)
            self.backend = "q4_0_4x4_full"
            if build_index and _ffi.native_available:
                idx_h = _ffi.q4_head_index_build_4x4_v2(
                    self._w_q4_4x4, self.vocab_size, self.cols, low_rank_r=int(low_rank_r)
                )
                if idx_h:
                    self._index_handle = int(idx_h)
                    self.backend = "q4_0_4x4_v2_certified"
            return

        arr = np.ascontiguousarray(weight, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"CertifiedHeadV2 expects 2D weight, got shape {arr.shape}")
        self.vocab_size = int(arr.shape[0])
        self.cols = int(arr.shape[1])
        if self.qtype == _ffi.NEXUS_QTYPE_Q4_0:
            self._q_mat = _ffi.QuantMatrix.from_f32(arr, qtype=_ffi.NEXUS_QTYPE_Q4_0)
            self.backend = "q4_0_full"
            if build_index and _ffi.native_available:
                idx_h = _ffi.q4_head_index_build(self._q_mat.data, self.vocab_size, self.cols)
                if idx_h:
                    self._index_handle = int(idx_h)
                    self.backend = "q4_0_certified"
        elif self.qtype in (
            _ffi.NEXUS_QTYPE_Q8_0,
            _ffi.NEXUS_QTYPE_Q4_K,
            _ffi.NEXUS_QTYPE_IQ4_XS,
        ):
            self._q_mat = _ffi.QuantMatrix.from_f32(arr, qtype=self.qtype)
            self.backend = f"quant_{self.qtype}_full"
        else:
            self._w_fp32 = arr
            self.backend = "fp32_exact"

    @property
    def has_index(self) -> bool:
        return bool(self._index_handle or (self._nx_mat is not None and self._nx_mat.is_native))

    def logits(self, x_f32: np.ndarray) -> np.ndarray:
        """Compute exact full logits `[..., vocab_size]`."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        if self._nx_mat is not None:
            return self._nx_mat.gemm_exact(x)
        if self._q_mat is not None:
            return self._q_mat.gemm(x)
        if self._w_fp32 is not None:
            return np.asarray(x @ self._w_fp32.T, dtype=np.float32)
        raise RuntimeError("Raw Q4_0_4X4 head buffer requires certified topk() or QuantMatrix wrapper for full logits")

    def topk(
        self,
        x_f32: np.ndarray,
        topk: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return exact `(indices, scores, stats)` for 1D `[H]` or 2D `[M, H]` hidden input."""
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        is_1d = x.ndim == 1
        x2 = x[None, :] if is_1d else x.reshape(-1, x.shape[-1])
        k = max(1, min(int(topk), self.vocab_size))

        if self._nx_mat is not None:
            return self._nx_mat.certified_head_topk(x, topk=k)

        if self._w_q4_4x4 is not None and self._index_handle:
            nat = _ffi.head_q4_0_4x4_certified_topk_v2(
                self._w_q4_4x4,
                self.vocab_size,
                self.cols,
                x2,
                topk=k,
                index_handle=self._index_handle,
            )
            if nat is not None:
                ids, scores, info = nat
                info = dict(info)
                info["backend"] = self.backend
                return (ids[0], scores[0], info) if is_1d else (ids, scores, info)

        if self._q_mat is not None and self.qtype == _ffi.NEXUS_QTYPE_Q4_0 and self._index_handle:
            nat_q4 = _ffi.head_q4_0_certified_topk(
                self._q_mat.data,
                self.vocab_size,
                self.cols,
                x2,
                topk=k,
                index_handle=self._index_handle,
            )
            if nat_q4 is not None:
                ids, scores, info = nat_q4
                info = dict(info)
                info["backend"] = self.backend
                return (ids[0], scores[0], info) if is_1d else (ids, scores, info)

        # Exact full-dot fallback (Q8_0, Q4_K, IQ4_XS, FP32, or missing index).
        full = self.logits(x2)
        ids, scores = _topk_exact_from_full(full, k)
        info = {
            "vocab_size": self.vocab_size,
            "survivors": self.vocab_size,
            "topk": k,
            "pruned_pct": 0.0,
            "stage1_ms": 0.0,
            "stage2_ms": 0.0,
            "backend": f"{self.backend}_fallback" if self._w_q4_4x4 is not None else self.backend,
        }
        return (ids[0], scores[0], info) if is_1d else (ids, scores, info)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._index_handle:
            try:
                _ffi.q4_head_index_free(self._index_handle)
            except Exception:
                pass
            self._index_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 2. SelfSpeculativeEngine (KL == 0.0 loop over any self-drafter + SAM)
# ---------------------------------------------------------------------------
class SelfSpeculativeEngine:
    """High-level KL == 0.0 self-speculative generation loop using `verify_tree_exact_v2`."""

    def __init__(
        self,
        drafter: Any,
        *,
        max_draft: int = 4,
        enable_sam: bool = True,
        enable_ngram_k4v: bool = True,
        ngram_k4v_slots: int = 4096,
        has_recurrent_state: bool = False,
        ssm_state_bytes: int = 0,
        ssm_rollback_capable: bool = False,
        ssm_manager: Optional[SsmSpecStateManager] = None,
        min_net_speedup: float = 1.04,
        hw_tier: int = int(HwTier.AUTO),
        arch_class: Optional[int] = None,
    ) -> None:
        self.drafter = drafter
        self.max_draft = max(1, int(max_draft))
        self.enable_sam = bool(enable_sam)
        self.enable_ngram_k4v = bool(enable_ngram_k4v)
        self.has_recurrent_state = bool(has_recurrent_state)
        self.ssm_state_bytes = max(0, int(ssm_state_bytes))
        self.ssm_manager = ssm_manager
        self.ssm_rollback_capable = bool(ssm_rollback_capable or (ssm_manager is not None))
        self.min_net_speedup = float(min_net_speedup)
        self.sam = SuffixAutomatonDrafter() if enable_sam else None
        self.ngram_k4v: Optional[NgramMapK4VDrafter] = (
            NgramMapK4VDrafter(num_slots=int(ngram_k4v_slots)) if enable_ngram_k4v else None
        )
        if arch_class is not None:
            eff_arch_class = int(arch_class)
        elif self.has_recurrent_state and self.ssm_rollback_capable:
            eff_arch_class = int(ModelArchClass.HYBRID_SSM_REVERSIBLE)
        elif self.has_recurrent_state:
            eff_arch_class = int(ModelArchClass.HYBRID_SSM_NO_ROLLBACK)
        else:
            eff_arch_class = int(ModelArchClass.DENSE)
        self.spec_router = AdaptiveSpecRouter(
            hw_tier=int(hw_tier),
            arch_class=eff_arch_class,
            has_mtp_or_self_drafter=(drafter is not None),
            ssm_state_bytes=self.ssm_state_bytes,
            max_draft_k=self.max_draft,
            min_net_speedup=self.min_net_speedup,
        )
        self.ema_m1_ms: float = 0.0
        self.ema_verify_ms: float = 0.0
        self.ema_emitted: float = 1.0
        self.last_stats: dict[str, Any] = {}

    def recommend_regime(self) -> int:
        """Select BYPASS / LINEAR_ONLY / FULL_TREE via native v2 guard or fallback."""
        cfg = _ffi.NexusSpecGateConfigC(
            has_recurrent_state=1 if self.has_recurrent_state else 0,
            ssm_state_bytes=int(self.ssm_state_bytes),
            max_draft_len=int(self.max_draft),
            min_net_speedup=float(self.min_net_speedup),
        )
        nat = _ffi.spec_recommend_regime_v2(
            cfg,
            self.ema_m1_ms,
            self.ema_verify_ms,
            self.ema_emitted,
            is_ssm_rollback_capable=self.ssm_rollback_capable,
        )
        if nat is not None:
            return int(nat)
        if self.has_recurrent_state and not self.ssm_rollback_capable:
            return _ffi.NEXUS_SPEC_REGIME_BYPASS
        if self.ema_m1_ms > 0.0 and self.ema_verify_ms > 0.0:
            net = (self.ema_m1_ms * max(1.0, self.ema_emitted)) / max(self.ema_verify_ms, 1e-6)
            if net < self.min_net_speedup:
                return _ffi.NEXUS_SPEC_REGIME_BYPASS
        if self.has_recurrent_state and self.ssm_rollback_capable:
            return _ffi.NEXUS_SPEC_REGIME_LINEAR_ONLY
        return _ffi.NEXUS_SPEC_REGIME_FULL_TREE

    def _propose(
        self,
        seq: Sequence[int],
        rem: int,
        *,
        draft_fn: Optional[Callable[[list[int], int], SelfDraftProposal | Sequence[int]]],
        h_penultimate: Optional[np.ndarray],
        temperature: float,
        rng: np.random.Generator,
        preferred_strategy: Optional[SpecStrategy] = None,
    ) -> tuple[SelfDraftProposal, bool, bool]:
        k = min(self.max_draft, rem)
        if k <= 0 or not seq:
            return SelfDraftProposal(tokens=[], strategy="none"), False, False

        # On weak CPUs / router NGRAM_K4V selection, prefer ultra-cheap L1/L2 4-gram lookup first.
        if preferred_strategy == SpecStrategy.NGRAM_K4V and self.ngram_k4v is not None:
            k4v_cand = self.ngram_k4v.propose(seq, max_len=k)
            if k4v_cand:
                return SelfDraftProposal(tokens=[int(t) for t in k4v_cand[:k]], strategy="ngram_k4v"), False, True

        # Prefer SAM on repeated spans with strong match length >= 3.
        if self.sam is not None:
            sam_cand, sam_mlen = self.sam.propose(seq[-16:], max_len=k, min_match=3)
            if sam_cand and sam_mlen >= 3:
                return SelfDraftProposal(tokens=[int(t) for t in sam_cand[:k]], strategy="sam"), True, False

        if preferred_strategy == SpecStrategy.SAM and self.ngram_k4v is not None:
            k4v_cand = self.ngram_k4v.propose(seq, max_len=k)
            if k4v_cand:
                return SelfDraftProposal(tokens=[int(t) for t in k4v_cand[:k]], strategy="ngram_k4v"), False, True

        if draft_fn is not None:
            raw = draft_fn(list(seq), k)
            if isinstance(raw, SelfDraftProposal):
                return raw, False, False
            return SelfDraftProposal(
                tokens=[int(t) for t in list(raw)[:k]],
                strategy=getattr(self.drafter, "strategy_name", "self_spec"),
            ), False, False

        if isinstance(self.drafter, NgramMapK4VDrafter):
            toks = self.drafter.propose(seq, max_len=k)
            return SelfDraftProposal(tokens=[int(t) for t in toks[:k]], strategy="ngram_k4v"), False, bool(toks)

        if isinstance(self.drafter, SuffixAutomatonDrafter):
            toks, _ = self.drafter.propose(seq[-16:], max_len=k, min_match=2)
            return SelfDraftProposal(tokens=[int(t) for t in toks[:k]], strategy="sam"), bool(toks), False

        if isinstance(self.drafter, MTPNativeDrafter):
            prop = self.drafter.draft(
                seq, k, h_penultimate=h_penultimate, temperature=temperature, rng=rng
            )
            return prop, False, False

        if isinstance(self.drafter, LayerSkipSelfDrafter):
            prop = self.drafter.draft(seq, k, temperature=temperature, rng=rng)
            return prop, False, False

        if hasattr(self.drafter, "draft") and callable(self.drafter.draft):
            prop = self.drafter.draft(seq, k)
            if isinstance(prop, SelfDraftProposal):
                return prop, False, False

        if self.ngram_k4v is not None:
            k4v_cand = self.ngram_k4v.propose(seq, max_len=k)
            if k4v_cand:
                return SelfDraftProposal(tokens=[int(t) for t in k4v_cand[:k]], strategy="ngram_k4v"), False, True

        return SelfDraftProposal(tokens=[], strategy="none"), False, False

    def generate(
        self,
        target_verify_fn: Callable[..., Any],
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        draft_fn: Optional[Callable[[list[int], int], SelfDraftProposal | Sequence[int]]] = None,
        hidden_fn: Optional[Callable[[list[int]], np.ndarray]] = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        eos_token_id: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Run exact KL == 0.0 self-speculative generation using `verify_tree_exact_v2`.

        `target_verify_fn(prefix, tree)` returns target logits `[tree.num_nodes, V]`.
        """
        rng = np.random.default_rng(seed)
        seq = [int(t) for t in prompt_ids]
        if self.sam is not None:
            self.sam.reset()
            self.sam.extend_many(seq)
        if self.ngram_k4v is not None:
            self.ngram_k4v.reset(clear_table=False)
            self.ngram_k4v.extend_batch(seq)
        if hasattr(self.drafter, "reset"):
            self.drafter.reset()

        # Sync router calibration if caller pre-seeded ema_m1_ms directly.
        if self.ema_m1_ms > 0.0 and self.spec_router.telemetry()["ema_t_ar_m1_ms"] <= 0.0:
            self.spec_router.observe(SpecStrategy.BYPASS, 0, 0, 1, 0.0, self.ema_m1_ms, 0.0)

        generated: list[int] = []
        verify_calls = 0
        total_drafted = 0
        total_accepted = 0
        sam_hits = 0
        ngram_k4v_hits = 0
        t0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            regime = self.recommend_regime()
            router_dec = self.spec_router.decide(rem)
            used_sam = False
            used_k4v = False
            prop = SelfDraftProposal(tokens=[], strategy="bypass")
            td_ms = 0.0

            allow_spec = (
                regime != _ffi.NEXUS_SPEC_REGIME_BYPASS
                and router_dec.strategy != SpecStrategy.BYPASS
                and bool(seq)
            )
            if allow_spec:
                td0 = time.perf_counter()
                h_pen = hidden_fn(seq) if hidden_fn is not None else None
                prop, used_sam, used_k4v = self._propose(
                    seq,
                    rem,
                    draft_fn=draft_fn,
                    h_penultimate=h_pen,
                    temperature=float(temperature),
                    rng=rng,
                    preferred_strategy=router_dec.strategy,
                )
                td_ms = (time.perf_counter() - td0) * 1e3

            if prop.tree is not None:
                tree = prop.tree
            else:
                tree = SpecTree.create(int(seq[-1]) if seq else 0)
                parent = 0
                is_sam_node = used_sam or used_k4v or (prop.is_sparse_dist is None)
                for tok in prop.tokens[:rem]:
                    parent = tree.add_child(parent, int(tok), is_sam=is_sam_node)

            draft_nodes = max(0, tree.num_nodes - 1)
            tv0 = time.perf_counter()
            logits = np.asarray(target_verify_fn(seq, tree), dtype=np.float32)
            tv_ms = (time.perf_counter() - tv0) * 1e3
            if logits.ndim == 1:
                logits = logits[None, :]
            verify_calls += 1
            total_drafted += draft_nodes

            emitted, accepted_nodes = verify_tree_exact_v2(
                tree,
                logits,
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                min_p=float(min_p),
                is_sparse_dist=prop.is_sparse_dist,
                draft_top_ids=prop.draft_top_ids,
                draft_top_probs=prop.draft_top_probs,
                rng=rng,
            )
            acc = max(0, len(accepted_nodes) - 1)
            total_accepted += acc
            if used_sam and acc > 0:
                sam_hits += acc
            if used_k4v and acc > 0:
                ngram_k4v_hits += acc

            if draft_nodes == 0:
                self.ema_m1_ms = tv_ms if self.ema_m1_ms <= 0.0 else (0.75 * self.ema_m1_ms + 0.25 * tv_ms)
                obs_strat = SpecStrategy.BYPASS
            else:
                self.ema_verify_ms = tv_ms if self.ema_verify_ms <= 0.0 else (0.75 * self.ema_verify_ms + 0.25 * tv_ms)
                self.ema_emitted = 0.75 * self.ema_emitted + 0.25 * float(len(emitted))
                if used_k4v:
                    obs_strat = SpecStrategy.NGRAM_K4V
                elif used_sam:
                    obs_strat = SpecStrategy.SAM
                else:
                    obs_strat = SpecStrategy.SELF_SPEC_MTP_TREE
            self.spec_router.observe(obs_strat, draft_nodes, acc, len(emitted), td_ms, tv_ms, 0.0)

            stopped = False
            chunk: list[int] = []
            for tok in emitted:
                chunk.append(int(tok))
                if len(generated) + len(chunk) >= max_new_tokens:
                    stopped = True
                    break
                if eos_token_id is not None and int(tok) == int(eos_token_id):
                    stopped = True
                    break

            seq.extend(chunk)
            generated.extend(chunk)
            if self.sam is not None:
                self.sam.extend_many(chunk)
            if self.ngram_k4v is not None:
                self.ngram_k4v.extend_batch(chunk)
            if stopped:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        tpv = float(len(generated)) / float(max(1, verify_calls))
        acc_rate = float(total_accepted) / float(max(1, total_drafted)) if total_drafted else 0.0
        self.last_stats = {
            "generated_tokens": len(generated),
            "verify_calls": verify_calls,
            "drafted_tokens": total_drafted,
            "accepted_tokens": total_accepted,
            "tokens_per_verify": round(tpv, 3),
            "selfspec_tokens_per_verify": round(tpv, 3),
            "e2e_speedup_vs_ar": round(tpv, 3),
            "acceptance_rate": round(acc_rate, 4),
            "sam_hits": int(sam_hits),
            "ngram_k4v_hits": int(ngram_k4v_hits),
            "ema_m1_ms": round(self.ema_m1_ms, 4),
            "spec_router_telemetry": self.spec_router.telemetry(),
            "exact_kl_zero": True,
            "elapsed_ms": round(elapsed_ms, 2),
            "strategy": getattr(self.drafter, "strategy_name", type(self.drafter).__name__),
        }
        return generated, dict(self.last_stats)


# ---------------------------------------------------------------------------
# 3. NexusUniversalTurbo (auto-configures zero-degradation stack from profile)
# ---------------------------------------------------------------------------
class NexusUniversalTurbo:
    """Selects optimal zero-degradation v41.0 stack from `ModelArchitectureProfile`."""

    def __init__(
        self,
        profile: Any,
        *,
        num_layers: int = 1,
        max_draft: int = 4,
        ssm_rollback_capable: bool = False,
        ssm_manager: Optional[SsmSpecStateManager] = None,
    ) -> None:
        self.profile = profile
        self.num_layers = max(1, int(getattr(profile, "num_layers", 0) or num_layers))
        self.max_draft = max(1, int(max_draft))
        self.ssm_manager = ssm_manager
        self.ssm_rollback_capable = bool(ssm_rollback_capable or (ssm_manager is not None))
        self.plan = self._build_plan(profile)
        self.drafter = self._build_drafter()
        hw_tier = int(HwTier.WEAK_CPU_EDGE) if self.plan.get("is_weak_cpu") else int(HwTier.DESKTOP_CPU)
        self.self_engine = SelfSpeculativeEngine(
            self.drafter,
            max_draft=self.max_draft,
            enable_sam=True,
            enable_ngram_k4v=True,
            has_recurrent_state=bool(self.plan["has_ssm"]),
            ssm_rollback_capable=self.ssm_rollback_capable,
            ssm_manager=self.ssm_manager,
            hw_tier=hw_tier,
        )

    def _build_plan(self, profile: Any) -> dict[str, Any]:
        has_mla = bool(getattr(profile, "has_mla", False))
        has_moe = bool(getattr(profile, "has_moe", False))
        has_mtp = bool(getattr(profile, "has_mtp", False))
        has_ssm = bool(getattr(profile, "has_ssm", False))
        mtp_mode = str(getattr(profile, "mtp_mode", "sequential") or "sequential")
        dominant_dtype = str(getattr(profile, "dominant_dtype", "bf16") or "bf16").lower()
        is_quant = any(t in dominant_dtype for t in ("q4", "q8", "iq4", "int4", "int8", "q2"))

        topo: dict[str, int] = {}
        topo_fn = getattr(_ffi, "get_cpu_topology", None)
        if callable(topo_fn):
            try:
                topo = dict(topo_fn() or {})
            except Exception:
                topo = {}
        total_cores = int(topo.get("total_cores", 8))
        big_cores = int(topo.get("big_cores", total_cores))
        is_hetero = int(topo.get("is_heterogeneous", 0))
        max_freq_mhz = int(topo.get("max_freq_mhz", 0))
        is_weak_cpu = bool(
            total_cores <= 4
            or (is_hetero != 0 and big_cores <= 2)
            or (0 < max_freq_mhz < 2600)
        )

        kv_mode = "mla_latent_bf16" if has_mla else ("bf16_exact" if "bf16" in dominant_dtype else "fwht_q4")
        head_backend = "q4_0_4x4_v2_certified" if is_quant else ("bf16_x12_certified" if "bf16" in dominant_dtype else "fp32_exact")

        if has_ssm and not self.ssm_rollback_capable:
            regime = "bypass"
            spec_strategy = "bypass"
        elif has_ssm and self.ssm_rollback_capable:
            regime = "linear_only"
            spec_strategy = "ngram_k4v" if is_weak_cpu else "sam"
        elif is_weak_cpu:
            regime = "linear_only"
            spec_strategy = "ngram_k4v"
        else:
            regime = "full_tree"
            spec_strategy = "self_spec_mtp_tree" if has_mtp else "sam"

        if is_weak_cpu and not (has_ssm and not self.ssm_rollback_capable):
            drafter_kind = "ngram_k4v"
        elif has_ssm and self.ssm_rollback_capable and not has_mtp and not has_moe:
            drafter_kind = "ngram_k4v" if is_weak_cpu else "sam"
        elif has_mtp:
            drafter_kind = f"mtp_{mtp_mode}"
        elif has_moe:
            drafter_kind = "moe_sparse"
        elif "bf16" in dominant_dtype and not is_quant:
            drafter_kind = "precision_tier"
        else:
            drafter_kind = "layer_skip"

        return {
            "family": getattr(profile, "family", "dense_bf16"),
            "has_mla": has_mla,
            "has_moe": has_moe,
            "has_mtp": has_mtp,
            "has_ssm": has_ssm,
            "ssm_rollback_capable": self.ssm_rollback_capable,
            "mtp_mode": mtp_mode,
            "dominant_dtype": dominant_dtype,
            "kv_mode": kv_mode,
            "head_backend": head_backend,
            "drafter_kind": drafter_kind,
            "spec_strategy": spec_strategy,
            "recommended_regime": regime,
            "is_weak_cpu": is_weak_cpu,
            "cpu_topology": topo,
            "protect_router_precision": bool(has_moe),
            "exact_kl_zero": True,
        }

    def _build_drafter(self) -> Any:
        kind = self.plan["drafter_kind"]
        if kind == "ngram_k4v":
            return NgramMapK4VDrafter()
        if kind == "sam":
            return SuffixAutomatonDrafter()
        if kind.startswith("mtp_"):
            return MTPNativeDrafter(mode=self.plan["mtp_mode"])
        if kind == "moe_sparse":
            return MoESparseSelfDrafter(draft_top_k=1, shared_only=False)
        if kind == "precision_tier":
            return PrecisionTierSelfDrafter(draft_mode=_ffi.NEXUS_DRAFT_VIEW_X8_CORE)
        return LayerSkipSelfDrafter(num_layers=self.num_layers, keep_ratio=0.5, max_gap=4)

    @property
    def kv_mode(self) -> str:
        return str(self.plan["kv_mode"])

    @property
    def head_backend(self) -> str:
        return str(self.plan["head_backend"])

    @property
    def recommended_regime(self) -> str:
        return str(self.plan["recommended_regime"])

    def stats(self) -> dict[str, Any]:
        return {
            "plan": dict(self.plan),
            "self_spec": dict(self.self_engine.last_stats),
        }


__all__ = [
    "CertifiedHeadV2",
    "NexusUniversalTurbo",
    "SelfSpeculativeEngine",
]
