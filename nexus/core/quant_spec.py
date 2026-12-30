"""NEXUS v45.0 HYPERNOVA — Lossless Quantized Shadow-Drafting (KL == 0.0).

Uses a compact NXQ2-H / NXQ4-H (+ sparse CSR outliers) shadow graph that reuses
target embeddings, norms, hyper-connection weights, and PLE tables with zero
copy, and drives isolated private KV/SSM/conv/indexer caches. Every emitted
token is verified against the exact target distribution via
`verify_linear_exact` (greedy or dense rejection sampling) or
`verify_tree_exact_v2` (sparse top-S rejection sampling), guaranteeing strict
mathematical equivalence: `KL(p_nexus || p_target) == 0.0` and
`exact_match == 1.0` for greedy decoding.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..kv_turbo import NexusKvTurbo
from ..native_ffi import (
    NEXUS_QTYPE_NXQ2_H,
    NEXUS_QTYPE_NXQ4_H,
    NxqMatrix,
    QuantMatrix,
    TmacQ2Matrix,
)
from ..universal_adapter import NexusLinear
from .self_spec import SelfDraftProposal, _BaseSelfDrafter
from .verify import SpecTree, verify_linear_exact, verify_tree_exact_v2

_VALID_DRAFT_PRECISIONS = ("nxq2_h", "nxq4_h")


def _softmax_f64(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).ravel() / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return e / max(float(np.sum(e)), 1e-30)


def _extract_f32_2d(obj: Any) -> np.ndarray:
    """Extract FP32 2D weight matrix from `NexusLinear`, `QuantMatrix`, `NxqMatrix`, `TmacQ2Matrix`, or ndarray."""
    if isinstance(obj, NexusLinear):
        return obj.to_f32_weight()
    if isinstance(obj, (NxqMatrix, QuantMatrix, TmacQ2Matrix)):
        return obj.dequant_f32(strip_pad=True)
    return np.ascontiguousarray(obj, dtype=np.float32)


def _quantize_proj_to_nexus_linear(
    obj: Any,
    *,
    precision: str,
    outlier_pct: float,
    k_sigma: float,
    val_dtype: str,
    layer_name: str = "",
) -> NexusLinear:
    """Quantize a 2D projection into an NXQ2-H / NXQ4-H `NexusLinear` (or reuse if identical)."""
    if (
        isinstance(obj, NexusLinear)
        and obj.precision == precision
        and getattr(obj, "_nxqh_mat", None) is not None
        and abs(float(getattr(obj, "outlier_pct", 0.0)) - float(outlier_pct)) <= 1e-12
    ):
        return obj
    w_f32 = _extract_f32_2d(obj)
    bias = getattr(obj, "_bias_np", None) if isinstance(obj, NexusLinear) else None
    qtype = NEXUS_QTYPE_NXQ4_H if precision == "nxq4_h" else NEXUS_QTYPE_NXQ2_H
    mat = NxqMatrix.from_f32(
        w_f32,
        qtype=qtype,
        outlier_pct=outlier_pct,
        k_sigma=k_sigma,
        val_dtype=val_dtype,
    )
    # Build NexusLinear directly around pre-configured NxqMatrix (preserves k_sigma / val_dtype).
    lin = NexusLinear.__new__(NexusLinear)
    try:
        import torch.nn as _nn

        if isinstance(lin, _nn.Module):
            _nn.Module.__init__(lin)
    except Exception:
        pass
    lin.out_features = int(w_f32.shape[0])
    lin.in_features = int(w_f32.shape[1])
    lin.padded_in_features = int(mat.cols)
    lin.layer_name = str(layer_name or getattr(obj, "layer_name", ""))
    lin.source_dtype = str(getattr(obj, "source_dtype", "float32"))
    lin.precision = precision
    lin.outlier_pct = float(max(0.0, outlier_pct))
    lin.original_bytes = int(w_f32.nbytes)
    lin.compressed_bytes = int(mat.nbytes)
    lin._cloud = None
    lin._cloud_tid = None
    lin._cloud_qtype = None
    lin._cloud_has_bias = False
    lin._nx_mat = None
    lin._q_mat = None
    lin._q2_mat = None
    lin._nxqh_mat = mat
    lin._w_fp16 = None
    lin._w_fp32 = None
    lin._loras = []
    lin._bias_np = bias.copy() if bias is not None else None
    lin.backend = f"{'native' if mat.is_native else 'numpy'}_{precision}"
    return lin


def _quantize_proj_to_nxq(
    obj: Any,
    *,
    precision: str,
    outlier_pct: float,
    k_sigma: float,
    val_dtype: str,
) -> NxqMatrix:
    if (
        isinstance(obj, NxqMatrix)
        and obj.qtype == (NEXUS_QTYPE_NXQ4_H if precision == "nxq4_h" else NEXUS_QTYPE_NXQ2_H)
    ):
        return obj
    w_f32 = _extract_f32_2d(obj)
    qtype = NEXUS_QTYPE_NXQ4_H if precision == "nxq4_h" else NEXUS_QTYPE_NXQ2_H
    return NxqMatrix.from_f32(
        w_f32,
        qtype=qtype,
        outlier_pct=outlier_pct,
        k_sigma=k_sigma,
        val_dtype=val_dtype,
    )


def _takes_kv_kwargs(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "kv_caches" in params


@dataclass
class QuantDraftConfig:
    """Configuration for lossless NXQ shadow drafting."""

    precision: str = "nxq2_h"
    outlier_pct: float = 0.0025
    k_sigma: float = 4.0
    val_dtype: str = "f16"
    kv_mode: str = "fwht_q4"
    draft_k: int = 4
    top_s: int = 0
    quantize_lm_head: bool = True

    def __post_init__(self) -> None:
        p = str(self.precision or "nxq2_h").strip().lower()
        if p not in _VALID_DRAFT_PRECISIONS:
            raise ValueError(
                f"Unsupported QuantDraftConfig precision {self.precision!r}; choose from {_VALID_DRAFT_PRECISIONS}"
            )
        self.precision = p
        self.outlier_pct = max(0.0, float(self.outlier_pct))
        self.k_sigma = max(0.0, float(self.k_sigma))
        vd = str(self.val_dtype or "f16").strip().lower()
        if vd not in ("f16", "f32"):
            raise ValueError(f"Unsupported val_dtype {self.val_dtype!r}; choose 'f16' or 'f32'")
        self.val_dtype = vd
        self.draft_k = max(1, int(self.draft_k))
        self.top_s = max(0, int(self.top_s))


class QuantShadowGraph:
    """Compact NXQ2-H / NXQ4-H shadow graph reusing target non-projection tensors with zero copy."""

    def __init__(
        self,
        *,
        config: QuantDraftConfig,
        shadow_engine: Any,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        vocab_size: int,
        has_deltanet: bool = False,
        source_bytes: int = 0,
        compressed_bytes: int = 0,
        num_quantized_layers: int = 0,
    ) -> None:
        self.config = config
        self._shadow_engine = shadow_engine
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.vocab_size = int(vocab_size)
        self.has_deltanet = bool(has_deltanet)
        self.source_bytes = int(source_bytes)
        self.compressed_bytes = int(compressed_bytes)
        self.num_quantized_layers = int(num_quantized_layers)
        self._closed = False

    @property
    def memory_bytes(self) -> int:
        return self.compressed_bytes

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes <= 0:
            return 1.0
        return float(self.source_bytes) / float(self.compressed_bytes)

    @classmethod
    def from_engine(cls, engine: Any, config: Optional[QuantDraftConfig] = None) -> QuantShadowGraph:
        """Build a shadow graph from a `NexusEngine`, zero-copying embeds, norms, HC, and PLE."""
        from ..engine import (
            NexusEngine,
            _DeltaNetWeights,
            _LayerGraph,
            _MoEWeights,
            _SparseIndexerWeights,
        )

        cfg = config or QuantDraftConfig()
        src_bytes = 0
        cmp_bytes = 0
        n_quant = 0

        def _q_lin(lin: NexusLinear, name: str) -> NexusLinear:
            nonlocal src_bytes, cmp_bytes, n_quant
            orig_b = int(getattr(lin, "original_bytes", lin.out_features * lin.in_features * 4))
            q = _quantize_proj_to_nexus_linear(
                lin,
                precision=cfg.precision,
                outlier_pct=cfg.outlier_pct,
                k_sigma=cfg.k_sigma,
                val_dtype=cfg.val_dtype,
                layer_name=name,
            )
            src_bytes += orig_b
            cmp_bytes += int(q.compressed_bytes)
            n_quant += 1
            return q

        def _q_mat(w: Any) -> NxqMatrix:
            nonlocal src_bytes, cmp_bytes, n_quant
            if isinstance(w, NexusLinear):
                src_bytes += int(w.original_bytes)
            elif isinstance(w, (QuantMatrix, TmacQ2Matrix, NxqMatrix)):
                src_bytes += int(w.nbytes)
            else:
                src_bytes += int(np.asarray(w).nbytes)
            qm = _quantize_proj_to_nxq(
                w,
                precision=cfg.precision,
                outlier_pct=cfg.outlier_pct,
                k_sigma=cfg.k_sigma,
                val_dtype=cfg.val_dtype,
            )
            cmp_bytes += int(qm.nbytes)
            n_quant += 1
            return qm

        shadow_layers: list[_LayerGraph] = []
        has_dn = False
        for li, ly in enumerate(engine._layers):
            s_dn: Optional[_DeltaNetWeights] = None
            if ly.deltanet is not None:
                has_dn = True
                dn = ly.deltanet
                s_dn = _DeltaNetWeights(
                    w_q=_q_mat(dn.w_q),  # type: ignore[arg-type]
                    w_k=_q_mat(dn.w_k),  # type: ignore[arg-type]
                    w_v=_q_mat(dn.w_v),  # type: ignore[arg-type]
                    conv_weight=dn.conv_weight,  # zero-copy reuse
                    w_alpha=dn.w_alpha,  # tiny [n_heads, H] kept FP32 zero-copy
                    w_beta=dn.w_beta,    # tiny [n_heads, H] kept FP32 zero-copy
                    w_gate=_q_mat(dn.w_gate),  # type: ignore[arg-type]
                    norm=dn.norm,        # zero-copy reuse
                    w_out=_q_mat(dn.w_out),  # type: ignore[arg-type]
                    num_heads=dn.num_heads,
                    d_k=dn.d_k,
                    d_v=dn.d_v,
                    conv_width=dn.conv_width,
                )

            s_idx: Optional[_SparseIndexerWeights] = None
            if ly.indexer is not None:
                ix = ly.indexer
                s_idx = _SparseIndexerWeights(
                    w_q_idx=ix.w_q_idx,  # zero-copy (tiny low-rank indexer)
                    w_k_idx=ix.w_k_idx,
                    w_idx=ix.w_idx,
                    n_idx_heads=ix.n_idx_heads,
                    idx_dim=ix.idx_dim,
                    budget_k=ix.budget_k,
                    sink_tokens=ix.sink_tokens,
                    local_window=ix.local_window,
                )

            s_moe: Optional[_MoEWeights] = None
            if ly.moe is not None:
                m = ly.moe
                # CRITICAL: MoE router is NEVER quantized — keep exact FP32 reference (zero copy)!
                s_moe = _MoEWeights(
                    router=m.router,
                    experts_gate=[_q_mat(e) for e in m.experts_gate],
                    experts_up=[_q_mat(e) for e in m.experts_up],
                    experts_down=[_q_mat(e) for e in m.experts_down],
                    top_k=m.top_k,
                    norm_topk_prob=m.norm_topk_prob,
                    shared_gate=_q_mat(m.shared_gate) if m.shared_gate is not None else None,  # type: ignore[arg-type]
                    shared_up=_q_mat(m.shared_up) if m.shared_up is not None else None,  # type: ignore[arg-type]
                    shared_down=_q_mat(m.shared_down) if m.shared_down is not None else None,  # type: ignore[arg-type]
                )

            # For DeltaNet layers, w_q/w_k/w_v/w_o aren't executed; reuse refs to save RAM/time.
            if ly.layer_kind == "linear_deltanet" and s_dn is not None:
                wq_l, wk_l, wv_l, wo_l = ly.w_q, ly.w_k, ly.w_v, ly.w_o
            else:
                wq_l = _q_lin(ly.w_q, f"shadow.blk.{li}.attn_q")
                wk_l = _q_lin(ly.w_k, f"shadow.blk.{li}.attn_k")
                wv_l = _q_lin(ly.w_v, f"shadow.blk.{li}.attn_v")
                wo_l = _q_lin(ly.w_o, f"shadow.blk.{li}.attn_output")

            if s_moe is not None:
                wg_l, wu_l, wd_l = ly.w_gate, ly.w_up, ly.w_down
            else:
                wg_l = _q_lin(ly.w_gate, f"shadow.blk.{li}.ffn_gate")
                wu_l = _q_lin(ly.w_up, f"shadow.blk.{li}.ffn_up")
                wd_l = _q_lin(ly.w_down, f"shadow.blk.{li}.ffn_down")

            shadow_layers.append(
                _LayerGraph(
                    attn_norm=ly.attn_norm,  # zero-copy reuse
                    ffn_norm=ly.ffn_norm,    # zero-copy reuse
                    w_q=wq_l,
                    w_k=wk_l,
                    w_v=wv_l,
                    w_o=wo_l,
                    w_gate=wg_l,
                    w_up=wu_l,
                    w_down=wd_l,
                    layer_kind=ly.layer_kind,
                    hc_attn=ly.hc_attn,  # zero-copy reuse
                    hc_ffn=ly.hc_ffn,    # zero-copy reuse
                    indexer=s_idx,
                    deltanet=s_dn,
                    moe=s_moe,
                    ple=ly.ple,          # zero-copy reuse
                )
            )

        s_lm_head: Optional[NexusLinear] = None
        if engine._lm_head is not None:
            if cfg.quantize_lm_head:
                s_lm_head = _q_lin(engine._lm_head, "shadow.lm_head")
            else:
                s_lm_head = engine._lm_head

        shadow_engine = NexusEngine(
            model_name=f"{engine.model_name}:shadow_{cfg.precision}",
            vocab_size=engine.vocab_size,
            hidden_dim=engine.hidden_dim,
            num_layers=engine.num_layers,
            num_heads=engine.num_heads,
            num_kv_heads=engine.num_kv_heads,
            rope_theta=engine.rope_theta,
            rms_eps=engine.rms_eps,
            precision=cfg.precision,
            sparse_tau=0.0,
            kv_mode=cfg.kv_mode,
            kv_eps_mass=0.0,
            quality="auto",
            source_dtype=engine.source_dtype,
            page_size=engine.page_size,
            embed_weight=engine._embed_weight,  # zero-copy reuse
            final_norm=engine._final_norm,      # zero-copy reuse
            layers=shadow_layers,
            lm_head=s_lm_head,
            lm_head_x12=None,
            tokenizer=engine.tokenizer,
            hc_streams=engine.hc_streams,
            ple_store=engine.ple_store,         # zero-copy reuse (NOT closed by shadow)
            bit_flips=0,
        )
        return cls(
            config=cfg,
            shadow_engine=shadow_engine,
            num_layers=engine.num_layers,
            num_kv_heads=engine.num_kv_heads,
            head_dim=engine.head_dim,
            page_size=engine.page_size,
            vocab_size=engine.vocab_size,
            has_deltanet=has_dn,
            source_bytes=src_bytes,
            compressed_bytes=cmp_bytes,
            num_quantized_layers=n_quant,
        )

    @classmethod
    def from_weights(
        cls,
        *,
        embed_weight: np.ndarray,
        layers: Sequence[Any],
        lm_head: Any,
        final_norm: Optional[np.ndarray] = None,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-6,
        page_size: int = 64,
        config: Optional[QuantDraftConfig] = None,
    ) -> QuantShadowGraph:
        """Build a `QuantShadowGraph` directly from raw layer objects / dicts."""
        from ..engine import NexusEngine, _LayerGraph

        cfg = config or QuantDraftConfig()
        emb = np.asarray(embed_weight, dtype=np.float32)
        vocab_size, hidden_dim = int(emb.shape[0]), int(emb.shape[1])
        head_dim = max(1, hidden_dim // max(1, int(num_heads)))
        norm_layers: list[_LayerGraph] = []
        for li, ly in enumerate(layers):
            if isinstance(ly, _LayerGraph):
                norm_layers.append(ly)
            elif isinstance(ly, dict):
                norm_layers.append(
                    _LayerGraph(
                        attn_norm=np.asarray(ly.get("attn_norm", np.ones(hidden_dim, dtype=np.float32)), dtype=np.float32),
                        ffn_norm=np.asarray(ly.get("ffn_norm", np.ones(hidden_dim, dtype=np.float32)), dtype=np.float32),
                        w_q=ly["w_q"] if isinstance(ly["w_q"], NexusLinear) else NexusLinear.from_weight(ly["w_q"], precision="fp32"),
                        w_k=ly["w_k"] if isinstance(ly["w_k"], NexusLinear) else NexusLinear.from_weight(ly["w_k"], precision="fp32"),
                        w_v=ly["w_v"] if isinstance(ly["w_v"], NexusLinear) else NexusLinear.from_weight(ly["w_v"], precision="fp32"),
                        w_o=ly["w_o"] if isinstance(ly["w_o"], NexusLinear) else NexusLinear.from_weight(ly["w_o"], precision="fp32"),
                        w_gate=ly["w_gate"] if isinstance(ly["w_gate"], NexusLinear) else NexusLinear.from_weight(ly["w_gate"], precision="fp32"),
                        w_up=ly["w_up"] if isinstance(ly["w_up"], NexusLinear) else NexusLinear.from_weight(ly["w_up"], precision="fp32"),
                        w_down=ly["w_down"] if isinstance(ly["w_down"], NexusLinear) else NexusLinear.from_weight(ly["w_down"], precision="fp32"),
                        layer_kind=str(ly.get("layer_kind", "full_attention")),
                    )
                )
            else:
                raise TypeError(f"Unsupported layer entry at index {li}: {type(ly).__name__}")
        head_lin = lm_head if isinstance(lm_head, NexusLinear) else NexusLinear.from_weight(lm_head, precision="fp32")
        tmp_eng = NexusEngine(
            model_name="nexus-quant-shadow-src",
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=len(norm_layers),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            rms_eps=rms_eps,
            precision="fp32",
            page_size=page_size,
            embed_weight=emb,
            final_norm=final_norm,
            layers=norm_layers,
            lm_head=head_lin,
            bit_flips=0,
        )
        return cls.from_engine(tmp_eng, config=cfg)

    def forward_logits(
        self,
        token_ids: Sequence[int],
        *,
        kv_caches: Optional[list[NexusKvTurbo]] = None,
        pos_offset: int = 0,
        ssm_states: Optional[dict[int, np.ndarray]] = None,
        conv_states: Optional[dict[int, np.ndarray]] = None,
        indexer_k_caches: Optional[dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        return self._shadow_engine.forward_logits(
            token_ids,
            kv_caches=kv_caches,
            pos_offset=pos_offset,
            ssm_states=ssm_states if self.has_deltanet else None,
            conv_states=conv_states if self.has_deltanet else None,
            indexer_k_caches=indexer_k_caches,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "precision": self.config.precision,
            "outlier_pct": self.config.outlier_pct,
            "kv_mode": self.config.kv_mode,
            "num_layers": self.num_layers,
            "num_quantized_layers": self.num_quantized_layers,
            "source_bytes": self.source_bytes,
            "compressed_bytes": self.compressed_bytes,
            "compression_ratio": round(self.compression_ratio, 3),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._shadow_engine is not None:
            # Never close target's shared ple_store or loader.
            self._shadow_engine.ple_store = None
            self._shadow_engine._loader = None
            self._shadow_engine.close()


class NexusLosslessQuantDrafter(_BaseSelfDrafter):
    """Mathematically lossless (KL == 0.0) quantized shadow-model speculative drafter."""

    strategy_name = "quant_draft"

    def __init__(
        self,
        *,
        shadow_graph: Optional[QuantShadowGraph] = None,
        draft_logits_fn: Optional[Callable[..., Any]] = None,
        config: Optional[QuantDraftConfig] = None,
        owns_shadow_graph: bool = True,
    ) -> None:
        if shadow_graph is None and draft_logits_fn is None:
            raise ValueError("Provide either shadow_graph or draft_logits_fn")
        self.config = config or (shadow_graph.config if shadow_graph is not None else QuantDraftConfig())
        self.shadow_graph = shadow_graph
        self._draft_logits_fn = draft_logits_fn
        self._draft_fn_accepts_kv = _takes_kv_kwargs(draft_logits_fn) if draft_logits_fn is not None else False
        self._owns_shadow_graph = bool(owns_shadow_graph)
        self._last_hidden: Optional[np.ndarray] = None
        self._closed = False

        # Strictly isolated private draft caches (NEVER alias target session caches!).
        if shadow_graph is not None:
            n_layers = max(1, shadow_graph.num_layers)
            self.draft_kv_caches: list[NexusKvTurbo] = [
                NexusKvTurbo(
                    num_kv_heads=shadow_graph.num_kv_heads,
                    head_dim=shadow_graph.head_dim,
                    page_size=shadow_graph.page_size,
                    mode=self.config.kv_mode,
                )
                for _ in range(n_layers)
            ]
        else:
            self.draft_kv_caches = []
        self.draft_ssm_states: dict[int, np.ndarray] = {}
        self.draft_conv_states: dict[int, np.ndarray] = {}
        self.draft_indexer_k_caches: dict[int, np.ndarray] = {}
        self._draft_cached_ids: list[int] = []

        # Telemetry
        self.draft_calls: int = 0
        self.drafted_tokens: int = 0
        self.accepted_tokens: int = 0
        self.total_draft_ms: float = 0.0
        self.lcp_truncations: int = 0

    @classmethod
    def from_engine(
        cls,
        engine: Any,
        config: Optional[QuantDraftConfig] = None,
        *,
        shadow_graph: Optional[QuantShadowGraph] = None,
        **cfg_kwargs: Any,
    ) -> NexusLosslessQuantDrafter:
        """Create an isolated drafter backed by a compact NXQ shadow graph of `engine`."""
        cfg = config if config is not None else QuantDraftConfig(**cfg_kwargs)
        owns = shadow_graph is None
        sg = shadow_graph if shadow_graph is not None else QuantShadowGraph.from_engine(engine, config=cfg)
        return cls(shadow_graph=sg, config=cfg, owns_shadow_graph=owns)

    @classmethod
    def from_weights_fn(
        cls,
        draft_logits_fn: Optional[Callable[..., Any]] = None,
        *,
        config: Optional[QuantDraftConfig] = None,
        embed_weight: Optional[np.ndarray] = None,
        layers: Optional[Sequence[Any]] = None,
        lm_head: Any = None,
        final_norm: Optional[np.ndarray] = None,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-6,
        page_size: int = 64,
        **cfg_kwargs: Any,
    ) -> NexusLosslessQuantDrafter:
        """Build a drafter from either a callable `draft_logits_fn` or raw layer weights."""
        cfg = config if config is not None else QuantDraftConfig(**cfg_kwargs)
        if draft_logits_fn is not None:
            return cls(draft_logits_fn=draft_logits_fn, config=cfg, owns_shadow_graph=False)
        if embed_weight is None or layers is None or lm_head is None:
            raise ValueError("from_weights_fn requires draft_logits_fn OR (embed_weight, layers, lm_head)")
        sg = QuantShadowGraph.from_weights(
            embed_weight=embed_weight,
            layers=layers,
            lm_head=lm_head,
            final_norm=final_norm,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            rms_eps=rms_eps,
            page_size=page_size,
            config=cfg,
        )
        return cls(shadow_graph=sg, config=cfg, owns_shadow_graph=True)

    def reset(self) -> None:
        self._last_hidden = None
        for kv in self.draft_kv_caches:
            kv.clear()
        self.draft_ssm_states.clear()
        self.draft_conv_states.clear()
        self.draft_indexer_k_caches.clear()
        self._draft_cached_ids.clear()

    def sync_prefix(self, prefix_ids: Sequence[int]) -> int:
        """Lazy LCP KV sync: truncate only stale tail slots (`truncate_to(lcp)`)."""
        pref = [int(t) for t in prefix_ids]
        lcp = 0
        lim = min(len(self._draft_cached_ids), len(pref))
        while lcp < lim and self._draft_cached_ids[lcp] == pref[lcp]:
            lcp += 1
        if lcp < len(self._draft_cached_ids):
            self.lcp_truncations += 1
            has_dn = bool(self.shadow_graph is not None and self.shadow_graph.has_deltanet)
            if has_dn or self.draft_ssm_states:
                # Reset private draft SSM/KV only (never touches target session!).
                self.draft_ssm_states.clear()
                self.draft_conv_states.clear()
                self.draft_indexer_k_caches.clear()
                for kv in self.draft_kv_caches:
                    kv.clear()
                self._draft_cached_ids.clear()
                return 0
            for kv in self.draft_kv_caches:
                kv.truncate_to(lcp)
            for li in list(self.draft_indexer_k_caches.keys()):
                kc = self.draft_indexer_k_caches[li]
                if kc.shape[0] > lcp:
                    self.draft_indexer_k_caches[li] = kc[:lcp]
            del self._draft_cached_ids[lcp:]
        return lcp

    def _run_draft_step(self, full_ids: list[int], start_idx: int) -> np.ndarray:
        if self.shadow_graph is not None:
            feed = full_ids[start_idx:]
            logits = self.shadow_graph.forward_logits(
                feed,
                kv_caches=self.draft_kv_caches,
                pos_offset=start_idx,
                ssm_states=self.draft_ssm_states if self.shadow_graph.has_deltanet else None,
                conv_states=self.draft_conv_states if self.shadow_graph.has_deltanet else None,
                indexer_k_caches=self.draft_indexer_k_caches,
            )
            self._draft_cached_ids.extend(feed)
            return np.asarray(logits[-1], dtype=np.float32)

        assert self._draft_logits_fn is not None
        if self._draft_fn_accepts_kv:
            feed = full_ids[start_idx:]
            raw = self._draft_logits_fn(
                feed,
                kv_caches=self.draft_kv_caches,
                pos_offset=start_idx,
            )
            self._draft_cached_ids.extend(feed)
        else:
            raw = self._draft_logits_fn(full_ids)
            self._draft_cached_ids = list(full_ids)
        arr = np.asarray(raw, dtype=np.float32)
        return arr[-1] if arr.ndim >= 2 else arr

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: Optional[int] = None,
        *,
        temperature: float = 0.0,
        top_s: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> SelfDraftProposal:
        """Propose up to `k_steps` tokens with exact proposal distribution (`q_i` or sparse top-S)."""
        t0 = time.perf_counter()
        k = max(0, int(self.config.draft_k if k_steps is None else k_steps))
        if k == 0 or not prefix_tokens:
            return SelfDraftProposal(tokens=[], strategy=self.strategy_name)

        cur_seq = [int(t) for t in prefix_tokens]
        eff_temp = float(temperature)
        eff_top_s = int(self.config.top_s if top_s is None else top_s)
        use_sparse = eff_temp > 0.0 and eff_top_s > 0
        gen_rng = rng if (rng is not None or eff_temp <= 0.0) else np.random.default_rng()

        lcp = self.sync_prefix(cur_seq)
        if lcp >= len(cur_seq):
            lcp = len(cur_seq) - 1
            if lcp < len(self._draft_cached_ids):
                has_dn = bool(self.shadow_graph is not None and self.shadow_graph.has_deltanet)
                if has_dn or self.draft_ssm_states:
                    self.draft_ssm_states.clear()
                    self.draft_conv_states.clear()
                    self.draft_indexer_k_caches.clear()
                    for kv in self.draft_kv_caches:
                        kv.clear()
                    self._draft_cached_ids.clear()
                    lcp = 0
                else:
                    for kv in self.draft_kv_caches:
                        kv.truncate_to(lcp)
                    for li in list(self.draft_indexer_k_caches.keys()):
                        kc = self.draft_indexer_k_caches[li]
                        if kc.shape[0] > lcp:
                            self.draft_indexer_k_caches[li] = kc[:lcp]
                    del self._draft_cached_ids[lcp:]
        out_tokens: list[int] = []
        dense_probs_list: list[np.ndarray] = []
        tree: Optional[SpecTree] = SpecTree.create(cur_seq[-1]) if use_sparse else None
        sparse_flags: list[bool] = [False]
        top_ids_list: list[Optional[np.ndarray]] = [None]
        top_probs_list: list[Optional[np.ndarray]] = [None]
        parent_nid = 0

        for step in range(k):
            start_idx = lcp if step == 0 else len(self._draft_cached_ids)
            logits = self._run_draft_step(cur_seq, start_idx)
            if eff_temp <= 0.0:
                nxt = int(np.argmax(logits))
            else:
                probs = _softmax_f64(logits, temperature=eff_temp)
                assert gen_rng is not None
                if use_sparse:
                    s_eff = min(eff_top_s, int(probs.size), 64)
                    idx = np.argpartition(probs, -s_eff)[-s_eff:]
                    idx = idx[np.argsort(-probs[idx])]
                    sp_p = probs[idx].astype(np.float64)
                    sp_sum = float(np.sum(sp_p))
                    if sp_sum <= 1e-30:
                        sp_p = np.full(s_eff, 1.0 / float(s_eff), dtype=np.float64)
                    else:
                        sp_p /= sp_sum
                    # Sample directly from the normalized sparse distribution so q_draft matches verifier!
                    pick = int(gen_rng.choice(s_eff, p=sp_p))
                    nxt = int(idx[pick])
                    sparse_flags[-1] = True
                    top_ids_list[-1] = idx.astype(np.int32)
                    top_probs_list[-1] = sp_p.astype(np.float32)
                    assert tree is not None
                    parent_nid = tree.add_child(parent_nid, nxt, is_sam=False)
                    sparse_flags.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                else:
                    nxt = int(gen_rng.choice(int(probs.size), p=probs))
                    dense_probs_list.append(probs)
            out_tokens.append(nxt)
            cur_seq.append(nxt)

        dt_ms = (time.perf_counter() - t0) * 1e3
        self.draft_calls += 1
        self.drafted_tokens += len(out_tokens)
        self.total_draft_ms += dt_ms

        meta: dict[str, Any] = {
            "precision": self.config.precision,
            "draft_ms": dt_ms,
        }
        if eff_temp > 0.0 and not use_sparse:
            meta["draft_probs_list"] = dense_probs_list

        return SelfDraftProposal(
            tokens=out_tokens,
            tree=tree,
            is_sparse_dist=sparse_flags if use_sparse else None,
            draft_top_ids=top_ids_list if use_sparse else None,
            draft_top_probs=top_probs_list if use_sparse else None,
            strategy=self.strategy_name,
            metadata=meta,
        )

    def verify_and_emit(
        self,
        proposal: SelfDraftProposal,
        target_logits: np.ndarray,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[list[int], int]:
        """Verify `proposal` against exact target logits `[K+1, V]` with strict `KL == 0.0`."""
        eff_temp = float(temperature)
        if eff_temp <= 0.0:
            emitted, accepted = verify_linear_exact(
                proposal.tokens, None, target_logits, temperature=0.0, rng=rng
            )
        elif (
            proposal.is_sparse_dist is not None
            and proposal.tree is not None
            and any(proposal.is_sparse_dist)
        ):
            emitted, acc_nodes = verify_tree_exact_v2(
                proposal.tree,
                target_logits,
                temperature=eff_temp,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                is_sparse_dist=proposal.is_sparse_dist,
                draft_top_ids=proposal.draft_top_ids,
                draft_top_probs=proposal.draft_top_probs,
                rng=rng,
            )
            accepted = max(0, len(acc_nodes) - 1)
        else:
            draft_probs_list = proposal.metadata.get("draft_probs_list")
            if not proposal.tokens and draft_probs_list is None:
                draft_probs_list = []
            emitted, accepted = verify_linear_exact(
                proposal.tokens,
                draft_probs_list,
                target_logits,
                temperature=eff_temp,
                rng=rng,
            )
        self.accepted_tokens += int(accepted)
        return emitted, int(accepted)

    def generate_exact(
        self,
        target_step_fn: Callable[..., Any],
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        draft_k: Optional[int] = None,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        seed: Optional[int] = None,
        return_stats: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """Run exact lossless draft-verify decode loop (`KL == 0.0`, `exact_match == 1.0`)."""
        rng = np.random.default_rng(seed)
        try:
            sig = inspect.signature(target_step_fn)
            pos_p = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            two_arg = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()) or len(pos_p) >= 2
        except (TypeError, ValueError):
            two_arg = False

        seq = [int(t) for t in prompt_ids]
        generated: list[int] = []
        verify_calls = 0
        total_drafted = 0
        total_accepted = 0
        total_verify_ms = 0.0
        k_lim = max(1, int(self.config.draft_k if draft_k is None else draft_k))
        t0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k = min(k_lim, rem - 1) if rem > 1 else 0
            if k > 0:
                prop = self.draft(seq, k, temperature=float(temperature), rng=rng)
                draft_toks = prop.tokens
            else:
                prop = SelfDraftProposal(tokens=[], strategy=self.strategy_name)
                draft_toks = []

            tv0 = time.perf_counter()
            if two_arg:
                logits = np.asarray(target_step_fn(seq, draft_toks), dtype=np.float32)
            else:
                raw = np.asarray(target_step_fn(seq + draft_toks), dtype=np.float32)
                logits = raw[None, :] if raw.ndim == 1 else raw[-(len(draft_toks) + 1) :]
            total_verify_ms += (time.perf_counter() - tv0) * 1e3
            verify_calls += 1
            total_drafted += len(draft_toks)

            emitted, accepted = self.verify_and_emit(
                prop, logits, temperature=float(temperature), rng=rng
            )
            total_accepted += accepted

            stopped = False
            for tok in emitted:
                generated.append(int(tok))
                seq.append(int(tok))
                if len(generated) >= max_new_tokens:
                    stopped = True
                    break
                if eos_token_id is not None and int(tok) == int(eos_token_id):
                    stopped = True
                    break
            if stopped:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        st = {
            "generated_tokens": len(generated),
            "verify_calls": verify_calls,
            "drafted_tokens": total_drafted,
            "accepted_draft_tokens": total_accepted,
            "tokens_per_verify": round(float(len(generated)) / float(max(1, verify_calls)), 3),
            "acceptance_rate": round(float(total_accepted) / float(max(1, total_drafted)), 4) if total_drafted else 0.0,
            "draft_ms": round(self.total_draft_ms, 3),
            "verify_ms": round(total_verify_ms, 3),
            "elapsed_ms": round(elapsed_ms, 3),
            "kl_mode": "exact_kl_zero",
            "strategy": self.strategy_name,
        }
        return (generated, st) if return_stats else generated

    def stats(self) -> dict[str, Any]:
        acc_rate = float(self.accepted_tokens) / float(max(1, self.drafted_tokens)) if self.drafted_tokens else 0.0
        return {
            "strategy": self.strategy_name,
            "precision": self.config.precision,
            "outlier_pct": self.config.outlier_pct,
            "kv_mode": self.config.kv_mode,
            "draft_k": self.config.draft_k,
            "top_s": self.config.top_s,
            "draft_calls": self.draft_calls,
            "drafted_tokens": self.drafted_tokens,
            "accepted_tokens": self.accepted_tokens,
            "acceptance_rate": round(acc_rate, 4),
            "total_draft_ms": round(self.total_draft_ms, 3),
            "lcp_truncations": self.lcp_truncations,
            "cached_len": len(self._draft_cached_ids),
            "shadow_graph": self.shadow_graph.stats() if self.shadow_graph is not None else None,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.reset()
        if self._owns_shadow_graph and self.shadow_graph is not None:
            self.shadow_graph.close()


__all__ = [
    "NexusLosslessQuantDrafter",
    "QuantDraftConfig",
    "QuantShadowGraph",
]
