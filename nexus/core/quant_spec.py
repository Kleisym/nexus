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
from .. import native_ffi as _ffi
from ..native_ffi import (
    NEXUS_QTYPE_NXQ2_E8,
    NEXUS_QTYPE_NXQ2_H,
    NEXUS_QTYPE_NXQ4_H,
    NEXUS_QTYPE_NXQ_MIX,
    NexusNxqShadowLayerDescC,
    NxqMatrix,
    NxqMixMatrix,
    NxqShadowRunner,
    QuantMatrix,
    TmacQ2Matrix,
    fwht32_f32,
    nxq_shadow_forward_f32,
    rmsnorm_f32,
    swiglu_act_f32,
)
from ..universal_adapter import NexusLinear
from .self_spec import SelfDraftProposal, _BaseSelfDrafter
from .verify import SpecTree, verify_linear_exact, verify_tree_exact_v2

_VALID_DRAFT_PRECISIONS = ("nxq2_h", "nxq4_h", "nxq2_e8", "nxq_mix")
_PREC_TO_QTYPE = {
    "nxq4_h": NEXUS_QTYPE_NXQ4_H,
    "nxq2_h": NEXUS_QTYPE_NXQ2_H,
    "nxq2_e8": NEXUS_QTYPE_NXQ2_E8,
    "nxq_mix": NEXUS_QTYPE_NXQ_MIX,
}


def _softmax_f64(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).ravel() / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -80.0, 0.0))
    return e / max(float(np.sum(e)), 1e-30)


def _extract_f32_2d(obj: Any) -> np.ndarray:
    """Extract FP32 2D weight matrix from `NexusLinear`, `QuantMatrix`, `NxqMatrix`, `NxqMixMatrix`, `TmacQ2Matrix`, or ndarray."""
    if isinstance(obj, NexusLinear):
        return obj.to_f32_weight()
    if isinstance(obj, (NxqMatrix, NxqMixMatrix, QuantMatrix, TmacQ2Matrix)):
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
    """Quantize a 2D projection into an NXQ2-H / NXQ4-H / NXQ2-E8 / NXQ_MIX `NexusLinear`."""
    if (
        isinstance(obj, NexusLinear)
        and obj.precision == precision
        and (
            getattr(obj, "_nxqh_mat", None) is not None
            or getattr(obj, "_nxq_mix_mat", None) is not None
        )
        and abs(float(getattr(obj, "outlier_pct", 0.0)) - float(outlier_pct)) <= 1e-12
    ):
        return obj
    w_f32 = _extract_f32_2d(obj)
    bias = getattr(obj, "_bias_np", None) if isinstance(obj, NexusLinear) else None
    nxqh_mat: Optional[NxqMatrix] = None
    nxq_mix_mat: Optional[NxqMixMatrix] = None
    if precision == "nxq_mix":
        nxq_mix_mat = NxqMixMatrix.from_f32(
            w_f32,
            extract_outliers=(float(outlier_pct) > 0.0),
            outlier_sigma=max(0.0, float(k_sigma)),
            max_outlier_frac=max(0.0, float(outlier_pct)),
            val_dtype=val_dtype,
        )
        mat_cols = int(nxq_mix_mat.cols)
        mat_bytes = int(nxq_mix_mat.nbytes)
        mat_native = bool(nxq_mix_mat.is_native)
    else:
        qtype = _PREC_TO_QTYPE[precision]
        nxqh_mat = NxqMatrix.from_f32(
            w_f32,
            qtype=qtype,
            outlier_pct=outlier_pct,
            k_sigma=k_sigma,
            val_dtype=val_dtype,
        )
        mat_cols = int(nxqh_mat.cols)
        mat_bytes = int(nxqh_mat.nbytes)
        mat_native = bool(nxqh_mat.is_native)
    lin = NexusLinear.__new__(NexusLinear)
    try:
        import torch.nn as _nn

        if isinstance(lin, _nn.Module):
            _nn.Module.__init__(lin)
    except Exception:
        pass
    lin.out_features = int(w_f32.shape[0])
    lin.in_features = int(w_f32.shape[1])
    lin.padded_in_features = mat_cols
    lin.layer_name = str(layer_name or getattr(obj, "layer_name", ""))
    lin.source_dtype = str(getattr(obj, "source_dtype", "float32"))
    lin.precision = precision
    lin.outlier_pct = float(max(0.0, outlier_pct))
    lin.original_bytes = int(w_f32.nbytes)
    lin.compressed_bytes = mat_bytes
    lin._cloud = None
    lin._cloud_tid = None
    lin._cloud_qtype = None
    lin._cloud_has_bias = False
    lin._nx_mat = None
    lin._q_mat = None
    lin._q2_mat = None
    lin._nxqh_mat = nxqh_mat
    lin._nxq_mix_mat = nxq_mix_mat
    lin._w_fp16 = None
    lin._w_fp32 = None
    lin._loras = []
    lin._bias_np = bias.copy() if bias is not None else None
    lin.backend = f"{'native' if mat_native else 'numpy'}_{precision}"
    return lin


def _quantize_proj_to_nxq(
    obj: Any,
    *,
    precision: str,
    outlier_pct: float,
    k_sigma: float,
    val_dtype: str,
) -> Any:
    if precision == "nxq_mix":
        if isinstance(obj, NxqMixMatrix):
            return obj
        w_f32 = _extract_f32_2d(obj)
        return NxqMixMatrix.from_f32(
            w_f32,
            extract_outliers=(float(outlier_pct) > 0.0),
            outlier_sigma=max(0.0, float(k_sigma)),
            max_outlier_frac=max(0.0, float(outlier_pct)),
            val_dtype=val_dtype,
        )
    qtype = _PREC_TO_QTYPE[precision]
    if isinstance(obj, NxqMatrix) and obj.qtype == qtype:
        return obj
    w_f32 = _extract_f32_2d(obj)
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
    kv_mode: str = "flat_f32"
    draft_k: int = 4
    top_s: int = 0
    quantize_lm_head: bool = False
    draft_layer_stride: int = 1
    tree_branching: int = 2
    tree_depth_primary: int = 4
    tree_depth_secondary: int = 3
    enable_breakeven_gate: bool = True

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
        self.kv_mode = str(self.kv_mode or "flat_f32").strip().lower()
        self.draft_k = max(1, int(self.draft_k))
        self.top_s = max(0, int(self.top_s))
        self.draft_layer_stride = max(1, int(self.draft_layer_stride))
        self.tree_branching = max(1, int(self.tree_branching))
        self.tree_depth_primary = max(1, int(self.tree_depth_primary))
        self.tree_depth_secondary = max(0, int(self.tree_depth_secondary))


def _select_strided_layer_indices(num_layers: int, stride: int) -> list[int]:
    """Select `{0, L-1}` plus strided interior layers when `stride >= 2`."""
    n = int(num_layers)
    st = max(1, int(stride))
    if st <= 1 or n <= 2:
        return list(range(n))
    sel = {0, n - 1}
    for i in range(st, n - 1, st):
        sel.add(i)
    return sorted(sel)


class _FastShadowRunner:
    """Zero-thrashing shadow runner with flat FP32 KV, O(1) rollback & shared FWHT32.

    Shares one `fwht32_f32` rotation across `(wq, wk, wv)` (`3x -> 1x`) and one
    across `(wg, wu)` (`2x -> 1x`), forwarding `(x_is_rotated=True, x_unrot=h)`
    to `NxqMatrix.gemm()` / `NxqMixMatrix.gemm()` and supporting batched masked
    `forward(tokens, attn_mask=..., pos_ids=...)` for `M=2` tree branch waves.
    """

    def __init__(self, shadow_engine: Any, *, stride: int = 1, init_max_seq: int = 256) -> None:
        self._eng = shadow_engine
        layers = list(shadow_engine._layers)
        self.active_indices: list[int] = _select_strided_layer_indices(len(layers), stride)
        self.active_layers: list[Any] = [layers[i] for i in self.active_indices]
        self.num_active_layers = len(self.active_layers)
        self.num_heads = int(shadow_engine.num_heads)
        self.num_kv_heads = int(shadow_engine.num_kv_heads)
        self.head_dim = int(shadow_engine.head_dim)
        self.hidden_dim = int(shadow_engine.hidden_dim)
        self.rms_eps = float(shadow_engine.rms_eps)
        self.rope_theta = float(shadow_engine.rope_theta)
        self.can_fast_run: bool = self._check_fast_eligible()

        self._max_seq = max(64, int(init_max_seq))
        self.seq_len: int = 0
        self.k_buf = np.zeros(
            (self.num_active_layers, self.num_kv_heads, self._max_seq, self.head_dim),
            dtype=np.float32,
        )
        self.v_buf = np.zeros_like(self.k_buf)
        # Pre-allocated activation scratch buffers (auto-grown on demand).
        self._scratch_m = 0
        self._h_pad: Optional[np.ndarray] = None
        self._h_rot: Optional[np.ndarray] = None
        self._hf_pad: Optional[np.ndarray] = None
        self._hf_rot: Optional[np.ndarray] = None
        self._y_q: Optional[np.ndarray] = None
        self._y_k: Optional[np.ndarray] = None
        self._y_v: Optional[np.ndarray] = None
        self._y_o: Optional[np.ndarray] = None
        self._y_g: Optional[np.ndarray] = None
        self._y_u: Optional[np.ndarray] = None
        self._y_d: Optional[np.ndarray] = None
        self._ensure_scratch(8)

        # v47.0 APOTHEOSIS: pre-cached native C++20 single-call shadow runner descriptors
        self.native_shadow_used: bool = False
        self._native_shadow_ready: bool = False
        self._native_layers_arr: Any = None
        self._native_keepalive: list[Any] = []
        self._native_final_norm: Optional[np.ndarray] = None
        self._native_lm_head_f32: Optional[np.ndarray] = None
        self._native_lm_head_q: Any = None
        self._native_lm_head_qtype: int = 0
        self._native_lm_head_outliers: Any = None
        self._native_lm_head_mode: str = "py"
        self._native_inter_dim: int = 0
        self._native_shadow_fn: Any = None
        self._native_shadow_gen: int = -1
        self._native_runner: Optional[NxqShadowRunner] = None
        self._native_embed_f32: Optional[np.ndarray] = None
        self._init_native_shadow_cache()

    def _init_native_shadow_cache(self) -> None:
        if not self.can_fast_run or not self.active_layers:
            return
        if _ffi._get_core_lib() is None:
            return
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        h_dim = self.hidden_dim
        if (h_dim % 32) != 0 or (q_dim % 32) != 0 or self.head_dim <= 0:
            return
        inter_dim = int(self.active_layers[0].w_gate.out_features)
        if inter_dim <= 0 or (inter_dim % 32) != 0:
            return
        valid_precs = ("nxq4_h", "nxq2_h", "nxq2_e8")
        valid_qtypes = (NEXUS_QTYPE_NXQ4_H, NEXUS_QTYPE_NXQ2_H, NEXUS_QTYPE_NXQ2_E8)
        keepalive: list[Any] = []
        descs: list[NexusNxqShadowLayerDescC] = []

        for ly in self.active_layers:
            projs = (
                (ly.w_q, q_dim, h_dim),
                (ly.w_k, kv_dim, h_dim),
                (ly.w_v, kv_dim, h_dim),
                (ly.w_o, h_dim, q_dim),
                (ly.w_gate, inter_dim, h_dim),
                (ly.w_up, inter_dim, h_dim),
                (ly.w_down, h_dim, inter_dim),
            )
            layer_qt: Optional[int] = None
            mats: list[NxqMatrix] = []
            for lin, exp_out, exp_in in projs:
                if (
                    getattr(lin, "precision", "") not in valid_precs
                    or getattr(lin, "_bias_np", None) is not None
                    or bool(getattr(lin, "_loras", None))
                ):
                    return
                mat = getattr(lin, "_nxqh_mat", None)
                if not isinstance(mat, NxqMatrix):
                    return
                if (
                    mat.qtype not in valid_qtypes
                    or mat.rows != exp_out
                    or mat.cols != exp_in
                    or mat.orig_cols != exp_in
                ):
                    return
                if layer_qt is None:
                    layer_qt = int(mat.qtype)
                elif int(mat.qtype) != layer_qt:
                    return
                mat._refresh_native_cache()
                mats.append(mat)
                keepalive.extend((mat, mat._buf, mat.row_ptr, mat.col_idx, mat.vals, mat._outliers_c))

            attn_norm = np.ascontiguousarray(ly.attn_norm, dtype=np.float32)
            ffn_norm = np.ascontiguousarray(ly.ffn_norm, dtype=np.float32)
            keepalive.extend((attn_norm, ffn_norm))

            mq, mk, mv, mo, mg, mu, md = mats
            import ctypes as _ct

            def _csr_p(m: NxqMatrix) -> Any:
                return _ct.pointer(m._outliers_c) if m._outliers_c is not None else None

            descs.append(
                NexusNxqShadowLayerDescC(
                    attn_norm_f32=attn_norm.ctypes.data,
                    ffn_norm_f32=ffn_norm.ctypes.data,
                    wq_q=mq._buf.ctypes.data,
                    wk_q=mk._buf.ctypes.data,
                    wv_q=mv._buf.ctypes.data,
                    wo_q=mo._buf.ctypes.data,
                    wgate_q=mg._buf.ctypes.data,
                    wup_q=mu._buf.ctypes.data,
                    wdown_q=md._buf.ctypes.data,
                    oq=_csr_p(mq),
                    ok=_csr_p(mk),
                    ov=_csr_p(mv),
                    oo=_csr_p(mo),
                    ogate=_csr_p(mg),
                    oup=_csr_p(mu),
                    odown=_csr_p(md),
                    qtype=int(layer_qt if layer_qt is not None else NEXUS_QTYPE_NXQ2_H),
                    reserved=0,
                )
            )

        final_norm = (
            np.ascontiguousarray(self._eng._final_norm, dtype=np.float32)
            if self._eng._final_norm is not None
            else None
        )
        if final_norm is not None:
            keepalive.append(final_norm)

        lm_mode = "py"
        lm_f32: Optional[np.ndarray] = None
        lm_q: Any = None
        lm_qtype = 0
        lm_outliers: Any = None
        lm_head = self._eng._lm_head
        if (
            lm_head is not None
            and getattr(lm_head, "_bias_np", None) is None
            and not bool(getattr(lm_head, "_loras", None))
            and int(lm_head.out_features) == int(self._eng.vocab_size)
            and int(lm_head.in_features) == h_dim
        ):
            lm_mat = getattr(lm_head, "_nxqh_mat", None)
            if (
                isinstance(lm_mat, NxqMatrix)
                and lm_mat.qtype in valid_qtypes
                and lm_mat.cols == h_dim
                and lm_mat.orig_cols == h_dim
            ):
                lm_mat._refresh_native_cache()
                lm_q = lm_mat._buf
                lm_qtype = int(lm_mat.qtype)
                lm_outliers = lm_mat._outliers_c
                lm_mode = "q"
                keepalive.extend((lm_mat, lm_mat._buf, lm_mat.row_ptr, lm_mat.col_idx, lm_mat.vals, lm_mat._outliers_c))
            elif getattr(lm_head, "precision", "") in ("fp32", "fp16", "bf16"):
                lm_f32 = np.ascontiguousarray(lm_head.to_f32_weight(), dtype=np.float32)
                lm_mode = "f32"
                keepalive.append(lm_f32)

        self._native_layers_arr = (NexusNxqShadowLayerDescC * len(descs))(*descs)
        self._native_keepalive = keepalive
        self._native_final_norm = final_norm
        self._native_lm_head_f32 = lm_f32
        self._native_lm_head_q = lm_q
        self._native_lm_head_qtype = lm_qtype
        self._native_lm_head_outliers = lm_outliers
        self._native_lm_head_mode = lm_mode
        self._native_inter_dim = inter_dim
        self._native_shadow_ready = True
        self._refresh_native_shadow_fn()
        self._init_persistent_runner()

    def _init_persistent_runner(self) -> None:
        if not self._native_shadow_ready or self._native_lm_head_mode not in ("f32", "q"):
            return
        if self._eng._embed_weight is None:
            return
        try:
            embed_f32 = np.ascontiguousarray(self._eng._embed_weight, dtype=np.float32)
            runner = NxqShadowRunner(
                self._native_layers_arr,
                self.num_active_layers,
                embed_f32,
                self._native_final_norm,
                self._native_lm_head_f32,
                self._native_lm_head_q,
                self._native_lm_head_qtype,
                self._native_lm_head_outliers,
                int(self._eng.vocab_size),
                self.hidden_dim,
                self._native_inter_dim,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rms_eps,
                self.rope_theta,
                self._max_seq,
                keepalive=self._native_keepalive + [embed_f32],
            )
            if runner.valid:
                self._native_embed_f32 = embed_f32
                self._native_runner = runner
            else:
                runner.close()
        except Exception:
            self._native_runner = None

    def close_native(self) -> None:
        r = self._native_runner
        self._native_runner = None
        if r is not None:
            try:
                r.close()
            except Exception:
                pass

    def draft_tree_native(
        self,
        root_token: int,
        prefix_len: int,
        d1_len: int,
        d2_len: int,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._native_runner is None or not self._native_runner.valid:
            return None
        needed = int(prefix_len) + 1 + int(d1_len) + max(0, int(d2_len))
        if needed > self._max_seq:
            self._ensure_kv_cap(needed)
        if needed > self._native_runner.max_seq:
            self.close_native()
            self._init_persistent_runner()
            if self._native_runner is None or not self._native_runner.valid or needed > self._native_runner.max_seq:
                return None
        res = self._native_runner.draft_tree_f32(
            int(root_token),
            int(prefix_len),
            int(d1_len),
            max(0, int(d2_len)),
            self.k_buf,
            self.v_buf,
        )
        if res is not None:
            self.native_shadow_used = True
        return res

    def _refresh_native_shadow_fn(self) -> Any:
        cur_gen = _ffi._CORE_LIB_GEN
        if self._native_shadow_gen != cur_gen:
            lib = _ffi._get_core_lib()
            self._native_shadow_fn = getattr(lib, "nexus_nxq_shadow_forward_f32", None) if lib is not None else None
            self._native_shadow_gen = _ffi._CORE_LIB_GEN
        return self._native_shadow_fn

    def _check_fast_eligible(self) -> bool:
        if self._eng._embed_weight is None or not self.active_layers:
            return False
        if self._eng.hc_streams > 1:
            return False
        for ly in self.active_layers:
            if (
                ly.layer_kind != "full_attention"
                or ly.deltanet is not None
                or ly.moe is not None
                or ly.indexer is not None
                or ly.ple is not None
            ):
                return False
        return True

    def _ensure_kv_cap(self, needed: int) -> None:
        if needed <= self._max_seq:
            return
        new_cap = self._max_seq * 2
        while new_cap < needed:
            new_cap *= 2
        kb = np.zeros((self.num_active_layers, self.num_kv_heads, new_cap, self.head_dim), dtype=np.float32)
        vb = np.zeros_like(kb)
        if self.seq_len > 0:
            kb[:, :, : self.seq_len, :] = self.k_buf[:, :, : self.seq_len, :]
            vb[:, :, : self.seq_len, :] = self.v_buf[:, :, : self.seq_len, :]
        self.k_buf = kb
        self.v_buf = vb
        self._max_seq = new_cap

    def _ensure_scratch(self, m: int) -> None:
        if m <= self._scratch_m or not self.active_layers:
            return
        cap = max(8, int(m), self._scratch_m * 2 if self._scratch_m > 0 else 8)
        ly0 = self.active_layers[0]
        h_cols = max(int(ly0.w_q.padded_in_features), int(ly0.w_q.in_features))
        f_cols = max(int(ly0.w_gate.padded_in_features), int(ly0.w_gate.in_features))
        q_out = int(ly0.w_q.out_features)
        k_out = int(ly0.w_k.out_features)
        v_out = int(ly0.w_v.out_features)
        o_out = int(ly0.w_o.out_features)
        g_out = int(ly0.w_gate.out_features)
        u_out = int(ly0.w_up.out_features)
        d_out = int(ly0.w_down.out_features)
        self._h_pad = np.zeros((cap, h_cols), dtype=np.float32)
        self._h_rot = np.zeros((cap, h_cols), dtype=np.float32)
        self._hf_pad = np.zeros((cap, f_cols), dtype=np.float32)
        self._hf_rot = np.zeros((cap, f_cols), dtype=np.float32)
        self._y_q = np.empty((cap, q_out), dtype=np.float32)
        self._y_k = np.empty((cap, k_out), dtype=np.float32)
        self._y_v = np.empty((cap, v_out), dtype=np.float32)
        self._y_o = np.empty((cap, o_out), dtype=np.float32)
        self._y_g = np.empty((cap, g_out), dtype=np.float32)
        self._y_u = np.empty((cap, u_out), dtype=np.float32)
        self._y_d = np.empty((cap, d_out), dtype=np.float32)
        self._scratch_m = cap

    def reset(self) -> None:
        self.seq_len = 0

    def rollback(self, new_len: int) -> int:
        self.seq_len = max(0, min(int(new_len), self.seq_len))
        return self.seq_len

    @staticmethod
    def _nxq_backing(lin: NexusLinear) -> Any:
        mat = getattr(lin, "_nxqh_mat", None)
        if mat is not None:
            return mat
        return getattr(lin, "_nxq_mix_mat", None)

    @staticmethod
    def _apply_shared_proj(
        lin: NexusLinear,
        mat: Any,
        x_rot: np.ndarray,
        x_unrot: np.ndarray,
        out_buf: np.ndarray,
    ) -> np.ndarray:
        M = int(x_rot.shape[0])
        if mat is not None and out_buf.shape[0] >= M and out_buf.shape[1] == lin.out_features:
            y = mat.gemm(x_rot, x_is_rotated=True, x_unrot=x_unrot, out=out_buf[:M])
            if lin._bias_np is not None:
                y = y + lin._bias_np
            return y
        return np.asarray(lin(x_unrot[:, : lin.in_features]), dtype=np.float32)

    def _apply_rope_pos(self, x_h: np.ndarray, pos_ids: np.ndarray) -> np.ndarray:
        cos_tbl, sin_tbl = self._eng._get_rope_tables(int(np.max(pos_ids)) + 1)
        half = self.head_dim // 2
        if half == 0:
            return x_h
        cos = cos_tbl[pos_ids][None, :, :]
        sin = sin_tbl[pos_ids][None, :, :]
        x1 = x_h[:, :, :half]
        x2 = x_h[:, :, half : half * 2]
        out = x_h.copy()
        out[:, :, :half] = x1 * cos - x2 * sin
        out[:, :, half : half * 2] = x1 * sin + x2 * cos
        return out

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        attn_mask: Optional[np.ndarray] = None,
        pos_ids: Optional[np.ndarray] = None,
        commit_kv: bool = True,
        kv_base: Optional[int] = None,
    ) -> np.ndarray:
        """Run fast batched forward pass with O(1) flat KV, shared FWHT32, and optional mask."""
        ids = np.clip(
            np.asarray([int(t) for t in token_ids], dtype=np.int64),
            0,
            self._eng._embed_weight.shape[0] - 1,
        )
        M = int(ids.size)
        if M == 0:
            return np.zeros((0, self._eng.vocab_size), dtype=np.float32)
        base = self.seq_len if kv_base is None else max(0, int(kv_base))
        total_len = base + M
        self._ensure_kv_cap(total_len)
        self._ensure_scratch(M)
        assert (
            self._h_pad is not None
            and self._h_rot is not None
            and self._hf_pad is not None
            and self._hf_rot is not None
            and self._y_q is not None
            and self._y_k is not None
            and self._y_v is not None
            and self._y_o is not None
            and self._y_g is not None
            and self._y_u is not None
            and self._y_d is not None
        )

        x = self._eng._embed_weight[ids].astype(np.float32, copy=True)
        p_ids = (
            np.arange(base, base + M, dtype=np.int64)
            if pos_ids is None
            else np.asarray(pos_ids, dtype=np.int64).ravel()
        )
        scale = np.float32(1.0 / np.sqrt(float(max(1, self.head_dim))))
        can_gqa = self.num_kv_heads > 0 and (self.num_heads % self.num_kv_heads) == 0
        g_rep = (self.num_heads // self.num_kv_heads) if can_gqa else 1

        if attn_mask is not None:
            mask_bool = np.asarray(attn_mask, dtype=bool)
            total_kv = int(mask_bool.shape[1])
            self._ensure_kv_cap(total_kv)
        else:
            mask_bool = None
            total_kv = total_len

        # Single-call native C++20 shadow forward fast path (v48 persistent handle first, then v47).
        if self._native_shadow_ready and (mask_bool is None or (mask_bool.shape == (M, total_len))):
            pos_i32 = None if pos_ids is None else np.ascontiguousarray(p_ids, dtype=np.int32)
            mask_f32 = None if mask_bool is None else np.ascontiguousarray(mask_bool, dtype=np.float32)
            if self._native_runner is not None and self._native_runner.valid:
                if total_len > self._native_runner.max_seq:
                    self.close_native()
                    self._init_persistent_runner()
                if self._native_runner is not None and self._native_runner.valid and total_len <= self._native_runner.max_seq:
                    out_l_p = np.empty((M, self._eng.vocab_size), dtype=np.float32)
                    ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
                    rc_p = self._native_runner.forward_handle_f32(
                        ids_i32,
                        None,
                        M,
                        pos_i32,
                        mask_f32,
                        base,
                        self.k_buf,
                        self.v_buf,
                        False,
                        None,
                        out_l_p,
                    )
                    if rc_p == 0:
                        self.native_shadow_used = True
                        if commit_kv:
                            self.seq_len = max(self.seq_len, total_len)
                        return out_l_p
            nfn = self._refresh_native_shadow_fn()
            if nfn is not None:
                out_h: Optional[np.ndarray] = None
                out_l: Optional[np.ndarray] = None
                if self._native_lm_head_mode in ("f32", "q"):
                    out_l = np.empty((M, self._eng.vocab_size), dtype=np.float32)
                else:
                    out_h = np.empty((M, self.hidden_dim), dtype=np.float32)
                rc = nxq_shadow_forward_f32(
                    self._native_layers_arr,
                    self.num_active_layers,
                    self._native_final_norm,
                    self._native_lm_head_f32,
                    self._native_lm_head_q,
                    self._native_lm_head_qtype,
                    self._native_lm_head_outliers,
                    self._eng.vocab_size,
                    self.hidden_dim,
                    self._native_inter_dim,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rms_eps,
                    self.rope_theta,
                    x,
                    M,
                    pos_i32,
                    mask_f32,
                    base,
                    self._max_seq,
                    self.k_buf,
                    self.v_buf,
                    out_h,
                    out_l,
                    _fn=nfn,
                )
                if rc == 0:
                    self.native_shadow_used = True
                    if commit_kv:
                        self.seq_len = max(self.seq_len, total_len)
                    if out_l is not None:
                        return out_l
                    assert out_h is not None
                    return self._eng._project_logits(out_h)

        for ai, ly in enumerate(self.active_layers):
            h = rmsnorm_f32(x, ly.attn_norm, eps=self.rms_eps)
            mq = self._nxq_backing(ly.w_q)
            mk = self._nxq_backing(ly.w_k)
            mv = self._nxq_backing(ly.w_v)
            if (
                mq is not None
                and mk is not None
                and mv is not None
                and ly.w_q.padded_in_features == ly.w_k.padded_in_features == ly.w_v.padded_in_features
                and ly.w_q.padded_in_features == self._h_pad.shape[1]
            ):
                pcols = int(ly.w_q.padded_in_features)
                hp = self._h_pad[:M, :pcols]
                hp[:, : self.hidden_dim] = h
                if pcols > self.hidden_dim:
                    hp[:, self.hidden_dim :] = np.float32(0.0)
                # 1 shared FWHT32 for wq, wk, wv (3x -> 1x!)
                hr = fwht32_f32(hp)
                self._h_rot[:M, :pcols] = hr
                q_raw = self._apply_shared_proj(ly.w_q, mq, hr, hp, self._y_q)
                k_raw = self._apply_shared_proj(ly.w_k, mk, hr, hp, self._y_k)
                v_raw = self._apply_shared_proj(ly.w_v, mv, hr, hp, self._y_v)
            else:
                q_raw = np.asarray(ly.w_q(h), dtype=np.float32)
                k_raw = np.asarray(ly.w_k(h), dtype=np.float32)
                v_raw = np.asarray(ly.w_v(h), dtype=np.float32)

            q_h = np.transpose(q_raw.reshape(M, self.num_heads, self.head_dim), (1, 0, 2))
            k_h = np.transpose(k_raw.reshape(M, self.num_kv_heads, self.head_dim), (1, 0, 2))
            v_h = np.transpose(v_raw.reshape(M, self.num_kv_heads, self.head_dim), (1, 0, 2))
            q_h = self._apply_rope_pos(q_h, p_ids)
            k_h = self._apply_rope_pos(k_h, p_ids)

            self.k_buf[ai, :, base:total_len, :] = k_h
            self.v_buf[ai, :, base:total_len, :] = v_h

            k_all = self.k_buf[ai, :, :total_kv, :]
            v_all = self.v_buf[ai, :, :total_kv, :]
            if can_gqa:
                q_g = q_h.reshape(self.num_kv_heads, g_rep, M, self.head_dim)
                scores = np.matmul(q_g, np.swapaxes(k_all[:, None, :, :], -1, -2)) * scale
                if mask_bool is not None:
                    scores = np.where(mask_bool[None, None, :, :], scores, np.float32(-1e9))
                elif M > 1:
                    c_mask = np.arange(total_kv)[None, :] > (base + np.arange(M))[:, None]
                    scores = np.where(c_mask[None, None, :, :], np.float32(-1e9), scores)
                scores -= np.max(scores, axis=-1, keepdims=True)
                w_att = np.exp(np.clip(scores, -80.0, 0.0))
                w_att /= np.maximum(np.sum(w_att, axis=-1, keepdims=True), np.float32(1e-30))
                attn_out = np.matmul(w_att, v_all[:, None, :, :]).reshape(self.num_heads, M, self.head_dim)
            else:
                attn_out = np.zeros_like(q_h)
                for hh in range(self.num_heads):
                    kvh = (hh * self.num_kv_heads) // max(1, self.num_heads)
                    sc = (q_h[hh] @ k_all[kvh].T) * scale
                    if mask_bool is not None:
                        sc = np.where(mask_bool, sc, np.float32(-1e9))
                    elif M > 1:
                        c_mask = np.arange(total_kv)[None, :] > (base + np.arange(M))[:, None]
                        sc = np.where(c_mask, np.float32(-1e9), sc)
                    sc -= np.max(sc, axis=-1, keepdims=True)
                    w_att = np.exp(np.clip(sc, -80.0, 0.0))
                    w_att /= np.maximum(np.sum(w_att, axis=-1, keepdims=True), np.float32(1e-30))
                    attn_out[hh] = w_att @ v_all[kvh]

            attn_flat = np.ascontiguousarray(np.transpose(attn_out, (1, 0, 2)).reshape(M, -1), dtype=np.float32)
            mo = self._nxq_backing(ly.w_o)
            if mo is not None and ly.w_o.in_features == attn_flat.shape[1] and ly.w_o.out_features == self._y_o.shape[1]:
                attn_sub = mo.gemm(attn_flat, x_is_rotated=False, out=self._y_o[:M])
                if ly.w_o._bias_np is not None:
                    attn_sub = attn_sub + ly.w_o._bias_np
            else:
                attn_sub = np.asarray(ly.w_o(attn_flat), dtype=np.float32)
            x = x + attn_sub

            hf = rmsnorm_f32(x, ly.ffn_norm, eps=self.rms_eps)
            mg = self._nxq_backing(ly.w_gate)
            mu = self._nxq_backing(ly.w_up)
            if (
                mg is not None
                and mu is not None
                and ly.w_gate.padded_in_features == ly.w_up.padded_in_features
                and ly.w_gate.padded_in_features == self._hf_pad.shape[1]
            ):
                fcols = int(ly.w_gate.padded_in_features)
                hfp = self._hf_pad[:M, :fcols]
                hfp[:, : self.hidden_dim] = hf
                if fcols > self.hidden_dim:
                    hfp[:, self.hidden_dim :] = np.float32(0.0)
                # 1 shared FWHT32 for wg, wu (2x -> 1x!)
                hfr = fwht32_f32(hfp)
                self._hf_rot[:M, :fcols] = hfr
                g_out = self._apply_shared_proj(ly.w_gate, mg, hfr, hfp, self._y_g)
                u_out = self._apply_shared_proj(ly.w_up, mu, hfr, hfp, self._y_u)
            else:
                g_out = np.asarray(ly.w_gate(hf), dtype=np.float32)
                u_out = np.asarray(ly.w_up(hf), dtype=np.float32)

            ff_act = swiglu_act_f32(g_out, u_out)
            md = self._nxq_backing(ly.w_down)
            if md is not None and ly.w_down.in_features == ff_act.shape[1] and ly.w_down.out_features == self._y_d.shape[1]:
                ff_out = md.gemm(ff_act, x_is_rotated=False, out=self._y_d[:M])
                if ly.w_down._bias_np is not None:
                    ff_out = ff_out + ly.w_down._bias_np
            else:
                ff_out = np.asarray(ly.w_down(ff_act), dtype=np.float32)
            x = x + ff_out

        if commit_kv:
            self.seq_len = max(self.seq_len, total_len)

        if self._eng._final_norm is not None:
            x = rmsnorm_f32(x, self._eng._final_norm, eps=self.rms_eps)
        return self._eng._project_logits(x)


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
        self._fast_runner: Optional[_FastShadowRunner] = None
        if config.kv_mode == "flat_f32" or config.draft_layer_stride > 1:
            runner = _FastShadowRunner(shadow_engine, stride=config.draft_layer_stride)
            if runner.can_fast_run:
                self._fast_runner = runner

    def create_fast_runner(self) -> Optional[_FastShadowRunner]:
        """Create a fresh session-isolated `_FastShadowRunner` sharing immutable weights."""
        if self._shadow_engine is None:
            return None
        runner = _FastShadowRunner(self._shadow_engine, stride=self.config.draft_layer_stride)
        return runner if runner.can_fast_run else None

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
            kv_mode="fp32_exact" if cfg.kv_mode == "flat_f32" else cfg.kv_mode,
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
        attn_mask: Optional[np.ndarray] = None,
        position_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return self._shadow_engine.forward_logits(
            token_ids,
            kv_caches=kv_caches,
            pos_offset=pos_offset,
            ssm_states=ssm_states if self.has_deltanet else None,
            conv_states=conv_states if self.has_deltanet else None,
            indexer_k_caches=indexer_k_caches,
            attn_mask=attn_mask,
            position_ids=position_ids,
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
        self._fast_runner: Optional[_FastShadowRunner] = None
        if shadow_graph is not None:
            if self.config.kv_mode == "flat_f32" or self.config.draft_layer_stride > 1:
                self._fast_runner = shadow_graph.create_fast_runner()
            if self._fast_runner is None:
                n_layers = max(1, shadow_graph.num_layers)
                eff_kv_mode = "fp32_exact" if self.config.kv_mode == "flat_f32" else self.config.kv_mode
                self.draft_kv_caches: list[NexusKvTurbo] = [
                    NexusKvTurbo(
                        num_kv_heads=shadow_graph.num_kv_heads,
                        head_dim=shadow_graph.head_dim,
                        page_size=shadow_graph.page_size,
                        mode=eff_kv_mode,
                    )
                    for _ in range(n_layers)
                ]
            else:
                self.draft_kv_caches = []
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
        self._draft_ssm_manager: Any = None
        # v48 Two-Phase Break-Even Auto-Bypass state
        self.enable_breakeven_gate: bool = bool(getattr(self.config, "enable_breakeven_gate", True))
        self._be_ema_ar_ms: float = 0.0
        self._be_calibrated: bool = False
        self._be_probe_unlocked: bool = False
        self._be_zero_accept_probes: int = 0
        self._be_bypassed: bool = False
        self._be_cooldown_left: int = 0
        self._be_backoff_idx: int = 0
        self._be_canary_schedule: tuple[int, ...] = (16, 64, 256)
        self.breakeven_bypasses: int = 0
        self.breakeven_probes: int = 0

    def attach_ssm_manager(self, ssm_manager: Any) -> None:
        """Attach an optional `SsmSpecStateManager` for O(1) ring-slot draft rollback."""
        self._draft_ssm_manager = ssm_manager

    @property
    def breakeven_bypassed(self) -> bool:
        return bool(self._be_bypassed)

    def _be_reset(self) -> None:
        self._be_ema_ar_ms = 0.0
        self._be_calibrated = False
        self._be_probe_unlocked = False
        self._be_zero_accept_probes = 0
        self._be_bypassed = False
        self._be_cooldown_left = 0
        self._be_backoff_idx = 0

    def _be_next_k(self, k_lim: int) -> tuple[int, bool]:
        """Return `(effective_k, is_probe)` under Two-Phase Break-Even Auto-Bypass."""
        if not self.enable_breakeven_gate or k_lim <= 0:
            return k_lim, False
        if not self._be_calibrated:
            return 0, True
        if self._be_bypassed:
            if self._be_cooldown_left > 0:
                self._be_cooldown_left -= 1
                return 0, False
            self.breakeven_probes += 1
            return 1, True
        if not self._be_probe_unlocked:
            self.breakeven_probes += 1
            return 1, True
        return k_lim, False

    def record_step_timing(
        self,
        draft_k: int,
        accepted_k: int,
        draft_ms: float,
        verify_ms: float,
    ) -> None:
        """Update Two-Phase Break-Even gate with measured step timings."""
        if not self.enable_breakeven_gate:
            return
        dk = max(0, int(draft_k))
        ak = max(0, int(accepted_k))
        dm = max(0.0, float(draft_ms))
        vm = max(0.0, float(verify_ms))
        if dk == 0:
            if not self._be_calibrated or self._be_ema_ar_ms <= 0.0:
                self._be_ema_ar_ms = vm
            else:
                self._be_ema_ar_ms = 0.75 * self._be_ema_ar_ms + 0.25 * vm
            self._be_calibrated = True
            return
        if self._be_ema_ar_ms <= 1e-6:
            return
        emitted = float(ak + 1)
        cost_ratio = (dm + vm) / (self._be_ema_ar_ms * emitted)
        if ak == 0:
            self._be_zero_accept_probes += 1
        else:
            self._be_zero_accept_probes = 0
        instant_bypass = (
            cost_ratio >= 1.35
            or (not self._be_probe_unlocked and self._be_zero_accept_probes >= 2)
            or (self._be_bypassed and (ak == 0 or cost_ratio >= 1.35))
        )
        if instant_bypass:
            if not self._be_bypassed:
                self._be_bypassed = True
                self.breakeven_bypasses += 1
                self._be_backoff_idx = 0
            else:
                self._be_backoff_idx = min(self._be_backoff_idx + 1, len(self._be_canary_schedule) - 1)
            self._be_cooldown_left = self._be_canary_schedule[self._be_backoff_idx]
            self._be_probe_unlocked = False
        elif ak > 0 and cost_ratio < 1.0:
            self._be_probe_unlocked = True
            self._be_bypassed = False
            self._be_backoff_idx = 0
            self._be_cooldown_left = 0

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
        if self._fast_runner is not None:
            self._fast_runner.reset()
        for kv in self.draft_kv_caches:
            kv.clear()
        self.draft_ssm_states.clear()
        self.draft_conv_states.clear()
        self.draft_indexer_k_caches.clear()
        self._draft_cached_ids.clear()

    def sync_prefix(self, prefix_ids: Sequence[int]) -> int:
        """Lazy LCP KV sync: O(1) rollback on `_FastShadowRunner` or `truncate_to(lcp)`."""
        pref = [int(t) for t in prefix_ids]
        lcp = 0
        lim = min(len(self._draft_cached_ids), len(pref))
        while lcp < lim and self._draft_cached_ids[lcp] == pref[lcp]:
            lcp += 1
        if lcp < len(self._draft_cached_ids):
            self.lcp_truncations += 1
            if self._fast_runner is not None:
                self._fast_runner.rollback(lcp)
                del self._draft_cached_ids[lcp:]
                return lcp
            has_dn = bool(self.shadow_graph is not None and self.shadow_graph.has_deltanet)
            if has_dn or self.draft_ssm_states:
                mgr = self._draft_ssm_manager
                if mgr is not None and getattr(mgr, "ring_slots_active", False):
                    try:
                        if int(mgr.commit_slot(-1)) == 0:
                            for kv in self.draft_kv_caches:
                                kv.truncate_to(lcp)
                            for li in list(self.draft_indexer_k_caches.keys()):
                                kc = self.draft_indexer_k_caches[li]
                                if kc.shape[0] > lcp:
                                    self.draft_indexer_k_caches[li] = kc[:lcp]
                            del self._draft_cached_ids[lcp:]
                            return lcp
                    except Exception:
                        pass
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
            if self._fast_runner is not None:
                logits = self._fast_runner.forward(feed, kv_base=start_idx, commit_kv=True)
                self._draft_cached_ids.extend(feed)
                return np.asarray(logits[-1], dtype=np.float32)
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
                if self._fast_runner is not None:
                    self._fast_runner.rollback(lcp)
                    del self._draft_cached_ids[lcp:]
                else:
                    has_dn = bool(self.shadow_graph is not None and self.shadow_graph.has_deltanet)
                    if has_dn or self.draft_ssm_states:
                        mgr = self._draft_ssm_manager
                        rewound = False
                        if mgr is not None and getattr(mgr, "ring_slots_active", False):
                            try:
                                if int(mgr.commit_slot(-1)) == 0:
                                    for kv in self.draft_kv_caches:
                                        kv.truncate_to(lcp)
                                    for li in list(self.draft_indexer_k_caches.keys()):
                                        kc = self.draft_indexer_k_caches[li]
                                        if kc.shape[0] > lcp:
                                            self.draft_indexer_k_caches[li] = kc[:lcp]
                                    del self._draft_cached_ids[lcp:]
                                    rewound = True
                            except Exception:
                                rewound = False
                        if not rewound:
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
            raw_k = min(k_lim, rem - 1) if rem > 1 else 0
            k, _is_probe = self._be_next_k(raw_k) if raw_k > 0 else (0, False)
            td_step_ms = 0.0
            if k > 0:
                td0 = time.perf_counter()
                prop = self.draft(seq, k, temperature=float(temperature), rng=rng)
                td_step_ms = (time.perf_counter() - td0) * 1e3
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
            tv_step_ms = (time.perf_counter() - tv0) * 1e3
            total_verify_ms += tv_step_ms
            verify_calls += 1
            total_drafted += len(draft_toks)

            emitted, accepted = self.verify_and_emit(
                prop, logits, temperature=float(temperature), rng=rng
            )
            self.record_step_timing(len(draft_toks), accepted, td_step_ms, tv_step_ms)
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
        if self._fast_runner is not None:
            self._fast_runner.close_native()
        if self._owns_shadow_graph and self.shadow_graph is not None:
            self.shadow_graph.close()


class NxqTreeSpecDrafter(NexusLosslessQuantDrafter):
    """Exact `KL == 0.0` `B=2` tree speculative drafter (`0+3+3` or `0+4+3` shapes).

    Uses `_FastShadowRunner` (flat FP32 KV with O(1) rollback + shared FWHT32 +
    batched `M=2` masked forward per depth). At `T == 0`, every child is tagged
    `is_sam=True` (exact greedy). At `T > 0`, root branches are sampled without
    replacement from a parent-indexed normalized top-S distribution
    (`is_sparse_dist[cur] = True`) and verified via `verify_tree_exact_v2`.
    """

    strategy_name = "nxq_tree_spec"

    def __init__(
        self,
        *,
        shadow_graph: Optional[QuantShadowGraph] = None,
        draft_logits_fn: Optional[Callable[..., Any]] = None,
        config: Optional[QuantDraftConfig] = None,
        owns_shadow_graph: bool = True,
    ) -> None:
        super().__init__(
            shadow_graph=shadow_graph,
            draft_logits_fn=draft_logits_fn,
            config=config,
            owns_shadow_graph=owns_shadow_graph,
        )
        self.tree_calls: int = 0
        self.tree_nodes_drafted: int = 0

    def _sample_branch_tokens(
        self,
        logits: np.ndarray,
        *,
        n_branches: int,
        temperature: float,
        top_s: int,
        rng: Optional[np.random.Generator],
    ) -> tuple[list[int], Optional[np.ndarray], Optional[np.ndarray]]:
        z = np.asarray(logits, dtype=np.float32).ravel()
        vocab = int(z.size)
        b = max(1, min(int(n_branches), vocab))
        if temperature <= 0.0:
            if b == 1:
                return [int(np.argmax(z))], None, None
            part = np.argpartition(z, -b)[-b:]
            top_ids = part[np.argsort(-z[part])]
            return [int(t) for t in top_ids.tolist()], None, None

        assert rng is not None
        probs = _softmax_f64(z, temperature=temperature)
        s_eff = min(max(b, int(top_s) if int(top_s) > 0 else 16), vocab, 64)
        idx = np.argpartition(probs, -s_eff)[-s_eff:]
        idx = idx[np.argsort(-probs[idx])]
        sp_p = probs[idx].astype(np.float64)
        sp_sum = float(np.sum(sp_p))
        if sp_sum <= 1e-30:
            sp_p = np.full(s_eff, 1.0 / float(s_eff), dtype=np.float64)
        else:
            sp_p /= sp_sum

        chosen: list[int] = []
        avail_p = sp_p.copy()
        for _ in range(b):
            rem = float(np.sum(avail_p))
            if rem <= 1e-30:
                break
            p_draw = avail_p / rem
            pick = int(rng.choice(s_eff, p=p_draw))
            chosen.append(int(idx[pick]))
            avail_p[pick] = 0.0
        return chosen, idx.astype(np.int32), sp_p.astype(np.float32)

    def draft_tree(
        self,
        prefix_tokens: Sequence[int],
        *,
        depth_primary: Optional[int] = None,
        depth_secondary: Optional[int] = None,
        temperature: float = 0.0,
        top_s: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> SelfDraftProposal:
        """Draft a `B=2` speculative tree (`0 + depth_primary + depth_secondary`)."""
        t0 = time.perf_counter()
        cur_seq = [int(t) for t in prefix_tokens]
        if not cur_seq:
            return SelfDraftProposal(tokens=[], tree=SpecTree.create(0), strategy=self.strategy_name)

        d1 = max(1, int(self.config.tree_depth_primary if depth_primary is None else depth_primary))
        d2 = max(0, int(self.config.tree_depth_secondary if depth_secondary is None else depth_secondary))
        use_two_branch = (self.config.tree_branching >= 2) and (d2 > 0)
        n_root_branches = 2 if use_two_branch else 1
        eff_temp = float(temperature)
        eff_top_s = int(self.config.top_s if top_s is None else top_s)
        gen_rng = rng if (rng is not None or eff_temp <= 0.0) else np.random.default_rng()

        tree = SpecTree.create(cur_seq[-1])
        is_sparse: list[bool] = [False]
        top_ids_list: list[Optional[np.ndarray]] = [None]
        top_probs_list: list[Optional[np.ndarray]] = [None]

        # Sync prefix [0 .. len(cur_seq)-1) so root token cur_seq[-1] sits at index base_len-1.
        base_len = len(cur_seq)
        use_fast = self._fast_runner is not None
        if (
            use_fast
            and eff_temp <= 0.0
            and self._fast_runner is not None
            and self._fast_runner._native_runner is not None
            and self._fast_runner._native_runner.valid
        ):
            pref_only = cur_seq[:-1]
            lcp = self.sync_prefix(pref_only)
            if lcp < len(pref_only):
                self._fast_runner.forward(pref_only[lcp:], kv_base=lcp, commit_kv=True)
                self._draft_cached_ids.extend(pref_only[lcp:])
            nat_tree = self._fast_runner.draft_tree_native(
                cur_seq[-1],
                len(pref_only),
                d1,
                d2 if use_two_branch else 0,
            )
            if nat_tree is not None:
                ntoks, npars, _ndeps = nat_tree
                if int(ntoks.size) >= 2:
                    for ni in range(1, int(ntoks.size)):
                        tree.add_child(int(npars[ni]), int(ntoks[ni]), is_sam=True)
                    self._draft_cached_ids.append(cur_seq[-1])
                    self._fast_runner.rollback(base_len)
                    p_chain: list[int] = [int(ntoks[1])]
                    for ni in range(2, int(ntoks.size)):
                        if int(npars[ni]) == 1:
                            p_chain.append(int(ntoks[ni]))
                            break
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    self.tree_calls += 1
                    self.tree_nodes_drafted += max(0, tree.num_nodes - 1)
                    self.draft_calls += 1
                    self.drafted_tokens += max(0, tree.num_nodes - 1)
                    self.total_draft_ms += dt_ms
                    return SelfDraftProposal(
                        tokens=p_chain,
                        tree=tree,
                        strategy=self.strategy_name,
                        metadata={
                            "precision": self.config.precision,
                            "draft_ms": dt_ms,
                            "tree_nodes": tree.num_nodes,
                            "primary_depth": d1,
                            "secondary_depth": d2 if use_two_branch else 0,
                            "native_draft_tree": True,
                        },
                    )

        if use_fast:
            assert self._fast_runner is not None
            lcp = self.sync_prefix(cur_seq)
            if lcp >= base_len:
                lcp = base_len - 1
                self._fast_runner.rollback(lcp)
                del self._draft_cached_ids[lcp:]
            root_logits = self._fast_runner.forward(cur_seq[lcp:], kv_base=lcp, commit_kv=True)[-1]
            self._draft_cached_ids.extend(cur_seq[lcp:])
        else:
            lcp = self.sync_prefix(cur_seq)
            if lcp >= base_len:
                lcp = base_len - 1
                self.sync_prefix(cur_seq[:lcp])
            root_logits = self._run_draft_step(cur_seq, lcp)

        root_toks, r_ids, r_probs = self._sample_branch_tokens(
            root_logits,
            n_branches=n_root_branches,
            temperature=eff_temp,
            top_s=eff_top_s,
            rng=gen_rng,
        )
        if eff_temp > 0.0 and r_ids is not None and r_probs is not None:
            is_sparse[0] = True
            top_ids_list[0] = r_ids
            top_probs_list[0] = r_probs

        # Create depth-1 branch children (is_sam=True at T==0, False at T>0).
        is_det = eff_temp <= 0.0
        p_node = tree.add_child(0, root_toks[0], is_sam=is_det)
        is_sparse.append(False)
        top_ids_list.append(None)
        top_probs_list.append(None)
        p_hist: list[int] = [root_toks[0]]

        s_node: int = -1
        s_hist: list[int] = []
        if use_two_branch and len(root_toks) >= 2:
            s_node = tree.add_child(0, root_toks[1], is_sam=is_det)
            is_sparse.append(False)
            top_ids_list.append(None)
            top_probs_list.append(None)
            s_hist.append(root_toks[1])

        max_d = max(d1, d2 if s_node >= 0 else 0)
        if use_fast and max_d > 1:
            assert self._fast_runner is not None
            kv_cursor = base_len
            p_slots: list[int] = []
            s_slots: list[int] = []
            for depth in range(1, max_d):
                want_p = depth < d1
                want_s = (s_node >= 0) and (depth < d2)
                if want_p and want_s:
                    toks_step = [p_hist[-1], s_hist[-1]]
                    p_slot = kv_cursor
                    s_slot = kv_cursor + 1
                    kv_end = kv_cursor + 2
                    mask = np.zeros((2, kv_end), dtype=bool)
                    mask[:, :base_len] = True
                    for sl in p_slots:
                        mask[0, sl] = True
                    mask[0, p_slot] = True
                    for sl in s_slots:
                        mask[1, sl] = True
                    mask[1, s_slot] = True
                    pos_ids = np.array([base_len + depth - 1, base_len + depth - 1], dtype=np.int64)
                    step_logits = self._fast_runner.forward(
                        toks_step,
                        attn_mask=mask,
                        pos_ids=pos_ids,
                        commit_kv=False,
                        kv_base=kv_cursor,
                    )
                    p_slots.append(p_slot)
                    s_slots.append(s_slot)
                    kv_cursor = kv_end

                    pt_l, p_ids, p_pr = self._sample_branch_tokens(
                        step_logits[0], n_branches=1, temperature=eff_temp, top_s=eff_top_s, rng=gen_rng
                    )
                    if eff_temp > 0.0 and p_ids is not None and p_pr is not None:
                        is_sparse[p_node] = True
                        top_ids_list[p_node] = p_ids
                        top_probs_list[p_node] = p_pr
                    p_node = tree.add_child(p_node, pt_l[0], is_sam=is_det)
                    is_sparse.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                    p_hist.append(pt_l[0])

                    st_l, s_ids, s_pr = self._sample_branch_tokens(
                        step_logits[1], n_branches=1, temperature=eff_temp, top_s=eff_top_s, rng=gen_rng
                    )
                    if eff_temp > 0.0 and s_ids is not None and s_pr is not None:
                        is_sparse[s_node] = True
                        top_ids_list[s_node] = s_ids
                        top_probs_list[s_node] = s_pr
                    s_node = tree.add_child(s_node, st_l[0], is_sam=is_det)
                    is_sparse.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                    s_hist.append(st_l[0])
                elif want_p:
                    p_slot = kv_cursor
                    kv_end = kv_cursor + 1
                    mask = np.zeros((1, kv_end), dtype=bool)
                    mask[0, :base_len] = True
                    for sl in p_slots:
                        mask[0, sl] = True
                    mask[0, p_slot] = True
                    pos_ids = np.array([base_len + depth - 1], dtype=np.int64)
                    step_logits = self._fast_runner.forward(
                        [p_hist[-1]],
                        attn_mask=mask,
                        pos_ids=pos_ids,
                        commit_kv=False,
                        kv_base=kv_cursor,
                    )
                    p_slots.append(p_slot)
                    kv_cursor = kv_end
                    pt_l, p_ids, p_pr = self._sample_branch_tokens(
                        step_logits[0], n_branches=1, temperature=eff_temp, top_s=eff_top_s, rng=gen_rng
                    )
                    if eff_temp > 0.0 and p_ids is not None and p_pr is not None:
                        is_sparse[p_node] = True
                        top_ids_list[p_node] = p_ids
                        top_probs_list[p_node] = p_pr
                    p_node = tree.add_child(p_node, pt_l[0], is_sam=is_det)
                    is_sparse.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                    p_hist.append(pt_l[0])
            # Restore runner KV cleanly to exact verified prefix length (O(1)).
            self._fast_runner.rollback(base_len)
        elif max_d > 1:
            # Generic fallback for callable draft_logits_fn / non-fast shadow graphs.
            for depth in range(1, max_d):
                if depth < d1:
                    if self.shadow_graph is not None:
                        lg_p = self.shadow_graph.forward_logits(cur_seq + p_hist)[-1]
                    else:
                        assert self._draft_logits_fn is not None
                        raw_p = np.asarray(self._draft_logits_fn(cur_seq + p_hist), dtype=np.float32)
                        lg_p = raw_p[-1] if raw_p.ndim >= 2 else raw_p
                    pt_l, p_ids, p_pr = self._sample_branch_tokens(
                        lg_p, n_branches=1, temperature=eff_temp, top_s=eff_top_s, rng=gen_rng
                    )
                    if eff_temp > 0.0 and p_ids is not None and p_pr is not None:
                        is_sparse[p_node] = True
                        top_ids_list[p_node] = p_ids
                        top_probs_list[p_node] = p_pr
                    p_node = tree.add_child(p_node, pt_l[0], is_sam=is_det)
                    is_sparse.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                    p_hist.append(pt_l[0])
                if s_node >= 0 and depth < d2:
                    if self.shadow_graph is not None:
                        lg_s = self.shadow_graph.forward_logits(cur_seq + s_hist)[-1]
                    else:
                        assert self._draft_logits_fn is not None
                        raw_s = np.asarray(self._draft_logits_fn(cur_seq + s_hist), dtype=np.float32)
                        lg_s = raw_s[-1] if raw_s.ndim >= 2 else raw_s
                    st_l, s_ids, s_pr = self._sample_branch_tokens(
                        lg_s, n_branches=1, temperature=eff_temp, top_s=eff_top_s, rng=gen_rng
                    )
                    if eff_temp > 0.0 and s_ids is not None and s_pr is not None:
                        is_sparse[s_node] = True
                        top_ids_list[s_node] = s_ids
                        top_probs_list[s_node] = s_pr
                    s_node = tree.add_child(s_node, st_l[0], is_sam=is_det)
                    is_sparse.append(False)
                    top_ids_list.append(None)
                    top_probs_list.append(None)
                    s_hist.append(st_l[0])

        dt_ms = (time.perf_counter() - t0) * 1e3
        self.tree_calls += 1
        self.tree_nodes_drafted += max(0, tree.num_nodes - 1)
        self.draft_calls += 1
        self.drafted_tokens += max(0, tree.num_nodes - 1)
        self.total_draft_ms += dt_ms

        return SelfDraftProposal(
            tokens=list(p_hist),
            tree=tree,
            is_sparse_dist=is_sparse if eff_temp > 0.0 else None,
            draft_top_ids=top_ids_list if eff_temp > 0.0 else None,
            draft_top_probs=top_probs_list if eff_temp > 0.0 else None,
            strategy=self.strategy_name,
            metadata={
                "precision": self.config.precision,
                "draft_ms": dt_ms,
                "tree_nodes": tree.num_nodes,
                "primary_depth": d1,
                "secondary_depth": d2 if s_node >= 0 else 0,
            },
        )

    def draft(
        self,
        prefix_tokens: Sequence[int],
        k_steps: Optional[int] = None,
        *,
        temperature: float = 0.0,
        top_s: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> SelfDraftProposal:
        d1 = self.config.tree_depth_primary if k_steps is None else max(1, min(int(k_steps), self.config.tree_depth_primary))
        d2 = self.config.tree_depth_secondary if k_steps is None else max(0, min(int(k_steps), self.config.tree_depth_secondary))
        return self.draft_tree(
            prefix_tokens,
            depth_primary=d1,
            depth_secondary=d2,
            temperature=temperature,
            top_s=top_s,
            rng=rng,
        )

    def verify_tree(
        self,
        proposal: SelfDraftProposal,
        target_logits: np.ndarray,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[list[int], list[int]]:
        """Verify tree proposal via `verify_tree_exact_v2` (strict `KL == 0.0`)."""
        assert proposal.tree is not None
        emitted, acc_nodes = verify_tree_exact_v2(
            proposal.tree,
            target_logits,
            temperature=float(temperature),
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            is_sparse_dist=proposal.is_sparse_dist,
            draft_top_ids=proposal.draft_top_ids,
            draft_top_probs=proposal.draft_top_probs,
            rng=rng,
        )
        self.accepted_tokens += max(0, len(acc_nodes) - 1)
        return emitted, acc_nodes

    def stats(self) -> dict[str, Any]:
        st = super().stats()
        st["tree_calls"] = self.tree_calls
        st["tree_nodes_drafted"] = self.tree_nodes_drafted
        st["fast_runner_active"] = self._fast_runner is not None
        st["draft_layer_stride"] = self.config.draft_layer_stride
        return st


__all__ = [
    "NexusLosslessQuantDrafter",
    "NxqTreeSpecDrafter",
    "QuantDraftConfig",
    "QuantShadowGraph",
]
