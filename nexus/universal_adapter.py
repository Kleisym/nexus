"""Model-agnostic Universal Adapter for PyTorch, GGUF, Safetensors, and ONNX.

Removes rigid dimension and precision constraints:
  - Transparently pads `cols % align != 0` (`align=32` for BF16-X12/Q4_0/Q8_0,
    `align=256` for Q4_K/IQ4_XS) while preserving exact `in_features`/`out_features`.
  - Precision-agnostic: supports `"auto"`, `"lossless_bf16"`, `"q8_0"`, `"q4_0"`,
    `"q4_k"`, `"iq4_xs"`, `"fp16"`, and `"fp32"` without inflating quantized
    weights into BF16.
  - Safe zero-OOM file inspection for `.gguf`, `.safetensors`, `.onnx`, `.pt`/`.pth`.
"""
from __future__ import annotations

import json
import os
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from . import native_ffi as _nffi
from .gguf_loader import GGUFReader
from .native_ffi import (
    NEXUS_MODE_X12,
    NEXUS_QTYPE_IQ1_S,
    NEXUS_QTYPE_IQ2_XS,
    NEXUS_QTYPE_IQ2_XXS,
    NEXUS_QTYPE_IQ3_S,
    NEXUS_QTYPE_IQ4_NL,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_NXQ2_E8,
    NEXUS_QTYPE_NXQ2_H,
    NEXUS_QTYPE_NXQ4_H,
    NEXUS_QTYPE_NXQ_MIX,
    NEXUS_QTYPE_Q2_0,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_0_4X4,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q5_K,
    NEXUS_QTYPE_Q6_K,
    NEXUS_QTYPE_Q8_0,
    NEXUS_QTYPE_IQ2_S,
    NexusCloudHandle,
    NexusMatrix,
    NxqMatrix,
    NxqMixMatrix,
    QuantMatrix,
    TmacQ2Matrix,
    bf16_u16_to_f32,
    cloud_available,
    f32_to_bf16_u16,
    gemm_f32,
    lora_add_f32,
    native_available,
)

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

VALID_PRECISIONS = (
    "auto",
    "lossless_bf16",
    "q8_0",
    "q6_k",
    "q4_0",
    "q4_0_4x4",
    "q4_k",
    "q5_k",
    "iq4_xs",
    "iq4_nl",
    "iq3_s",
    "iq2_s",
    "iq2_xxs",
    "iq2_xs",
    "iq1_s",
    "nxq4_h",
    "nxq2_h",
    "nxq2_e8",
    "nxq_mix",
    "q2_0",
    "fp16",
    "fp32",
)

_QUANT_MAP: dict[str, int] = {
    "nxq4_h": NEXUS_QTYPE_NXQ4_H,
    "nxq2_h": NEXUS_QTYPE_NXQ2_H,
    "nxq2_e8": NEXUS_QTYPE_NXQ2_E8,
    "nxq_mix": NEXUS_QTYPE_NXQ_MIX,
    "q2_0": NEXUS_QTYPE_Q2_0,
    "q4_0": NEXUS_QTYPE_Q4_0,
    "q4_0_4x4": NEXUS_QTYPE_Q4_0_4X4,
    "q8_0": NEXUS_QTYPE_Q8_0,
    "q4_k": NEXUS_QTYPE_Q4_K,
    "q5_k": NEXUS_QTYPE_Q5_K,
    "q6_k": NEXUS_QTYPE_Q6_K,
    "iq4_xs": NEXUS_QTYPE_IQ4_XS,
    "iq4_nl": NEXUS_QTYPE_IQ4_NL,
    "iq3_s": NEXUS_QTYPE_IQ3_S,
    "iq2_s": NEXUS_QTYPE_IQ2_S,
    "iq2_xxs": NEXUS_QTYPE_IQ2_XXS,
    "iq2_xs": NEXUS_QTYPE_IQ2_XS,
    "iq1_s": NEXUS_QTYPE_IQ1_S,
}

_ALIGN_MAP: dict[str, int] = {
    "lossless_bf16": 32,
    "nxq4_h": 32,
    "nxq2_h": 32,
    "nxq2_e8": 32,
    "nxq_mix": 32,
    "q2_0": 64,
    "q4_0": 32,
    "q4_0_4x4": 32,
    "q8_0": 32,
    "q4_k": 256,
    "q5_k": 256,
    "q6_k": 256,
    "iq4_xs": 256,
    "iq4_nl": 32,
    "iq3_s": 256,
    "iq2_s": 256,
    "iq2_xxs": 256,
    "iq2_xs": 256,
    "iq1_s": 256,
    "fp16": 1,
    "fp32": 1,
}


def align_for_precision(precision: str) -> int:
    return _ALIGN_MAP.get(precision, 1)


@dataclass
class ModelArchitectureProfile:
    """Purely structural, vendor-neutral model architecture descriptor."""

    family: str = "dense_bf16"
    has_mla: bool = False
    has_moe: bool = False
    has_mtp: bool = False
    has_ssm: bool = False
    mtp_mode: str = "sequential"
    num_layers: int = 0
    num_experts: int = 0
    has_shared_experts: bool = False
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    dominant_dtype: str = "bf16"
    protected_router_keys: list[str] = field(default_factory=list)
    detected_signals: list[str] = field(default_factory=list)
    has_hyper_connections: bool = False
    hc_streams: int = 1
    has_sparse_indexer: bool = False
    has_lazy_ple: bool = False
    has_mmproj: bool = False
    has_lora: bool = False
    shard_count: int = 1
    has_lowrank_hc: bool = False
    has_quant_3d_moe: bool = False
    has_ngram_ple: bool = False
    has_vl_spatial_merger: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "has_mla": bool(self.has_mla),
            "has_moe": bool(self.has_moe),
            "has_mtp": bool(self.has_mtp),
            "has_ssm": bool(self.has_ssm),
            "mtp_mode": self.mtp_mode,
            "num_layers": int(self.num_layers),
            "num_experts": int(self.num_experts),
            "has_shared_experts": bool(self.has_shared_experts),
            "kv_lora_rank": int(self.kv_lora_rank),
            "q_lora_rank": int(self.q_lora_rank),
            "dominant_dtype": self.dominant_dtype,
            "protected_router_keys": list(self.protected_router_keys),
            "detected_signals": list(self.detected_signals),
            "has_hyper_connections": bool(self.has_hyper_connections),
            "hc_streams": int(self.hc_streams),
            "has_sparse_indexer": bool(self.has_sparse_indexer),
            "has_lazy_ple": bool(self.has_lazy_ple),
            "has_mmproj": bool(self.has_mmproj),
            "has_lora": bool(self.has_lora),
            "shard_count": int(self.shard_count),
            "has_lowrank_hc": bool(self.has_lowrank_hc),
            "has_quant_3d_moe": bool(self.has_quant_3d_moe),
            "has_ngram_ple": bool(self.has_ngram_ple),
            "has_vl_spatial_merger": bool(self.has_vl_spatial_merger),
        }


def _is_router_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    if low in ("router", "gate_inp", "moe_router", "gate_router"):
        return True
    return any(
        tok in low
        for tok in (".router.", "moe_router", "gate_router", "ffn_gate_inp", ".gate_inp")
    ) or low.endswith((".router", "router.weight", "gate_inp.weight"))


def _infer_dominant_dtype(
    dtype_breakdown: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    if isinstance(dtype_breakdown, dict) and dtype_breakdown:
        best_k = ""
        best_v = -1
        for k, v in dtype_breakdown.items():
            cnt = int(v.get("bytes", v.get("tensors", 0))) if isinstance(v, dict) else int(v)
            if cnt > best_v:
                best_v = cnt
                best_k = str(k).lower()
        if best_k:
            if "bf16" in best_k or "bfloat16" in best_k:
                return "bf16"
            if "f16" in best_k or "float16" in best_k:
                return "fp16"
            if "f32" in best_k or "float32" in best_k:
                return "fp32"
            return best_k
    if isinstance(metadata, dict):
        ft = str(metadata.get("general.file_type", "")).lower()
        if ft:
            return ft
    return "bf16"


def detect_checkpoint_architecture(
    tensor_names: Iterable[str],
    metadata: Optional[dict[str, Any]] = None,
    *,
    dtype_breakdown: Optional[dict[str, Any]] = None,
    quant_breakdown: Optional[dict[str, Any]] = None,
) -> ModelArchitectureProfile:
    """Detect MLA, MoE, MTP, and SSM structure purely from tensor/metadata keys."""
    names = [str(n) for n in tensor_names]
    low_names = [n.lower() for n in names]
    meta = metadata if isinstance(metadata, dict) else {}
    low_meta_keys = {str(k).lower(): v for k, v in meta.items()}

    signals: list[str] = []
    router_keys: list[str] = []
    has_mla = False
    has_moe = False
    has_shared = False
    has_mtp = False
    has_ssm = False
    has_hc = False
    hc_streams = 1
    has_indexer = False
    has_ple = False
    has_mmproj = False
    has_lora = False
    has_lowrank_hc = False
    has_quant_3d_moe = False
    has_ngram_ple = False
    has_vl_spatial_merger = False
    shard_count = 1
    mtp_mode = "sequential"
    kv_lora_rank = 0
    q_lora_rank = 0
    num_layers = 0
    num_experts = 0

    for k, v in low_meta_keys.items():
        if "split.count" in k:
            try:
                shard_count = max(shard_count, int(v))
            except (TypeError, ValueError):
                pass
        if "hc_streams" in k or "hyper_connection" in k:
            try:
                hc_streams = max(hc_streams, int(v))
                if hc_streams > 1:
                    has_hc = True
                    signals.append("meta:hc_streams")
            except (TypeError, ValueError):
                pass
        if "indexer_budget" in k or "indexer.top_k" in k:
            has_indexer = True
            signals.append("meta:sparse_indexer")
        if "kv_lora_rank" in k or "attention.kv_lora_rank" in k:
            try:
                kv_lora_rank = max(kv_lora_rank, int(v))
                if kv_lora_rank > 0:
                    has_mla = True
                    signals.append("meta:kv_lora_rank")
            except (TypeError, ValueError):
                pass
        if "q_lora_rank" in k or "attention.q_lora_rank" in k:
            try:
                q_lora_rank = max(q_lora_rank, int(v))
            except (TypeError, ValueError):
                pass
        if k.endswith(".block_count") or k in ("num_hidden_layers", "n_layer", "num_layers"):
            try:
                num_layers = max(num_layers, int(v))
            except (TypeError, ValueError):
                pass
        if "expert_count" in k or k in ("num_local_experts", "num_experts", "n_routed_experts"):
            try:
                num_experts = max(num_experts, int(v))
                if num_experts > 1:
                    has_moe = True
                    signals.append("meta:expert_count")
            except (TypeError, ValueError):
                pass

    layer_ids: set[int] = set()
    for raw_n, ln in zip(names, low_names):
        if any(tag in ln for tag in ("kv_a_proj", "kv_b_proj", "kv_lora_rank", "kv_a_layernorm")):
            has_mla = True
            signals.append("tensor:mla")
        if any(tag in ln for tag in ("experts", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "shared_experts")):
            has_moe = True
            signals.append("tensor:moe")
            if "shared_experts" in ln or "shexp" in ln:
                has_shared = True
        if _is_router_key(ln):
            has_moe = True
            router_keys.append(raw_n)
            signals.append("tensor:router")
        if any(tag in ln for tag in ("medusa_head", "mtp", "nextn")):
            has_mtp = True
            signals.append("tensor:mtp")
            if "medusa_head" in ln:
                mtp_mode = "medusa"
            elif "eh_proj" in ln:
                mtp_mode = "sequential"
            elif "bottleneck" in ln and mtp_mode != "medusa":
                mtp_mode = "bottleneck"
        if any(tag in ln for tag in ("ssm_a", "a_log", "delta_net", "rwkv")):
            has_ssm = True
            signals.append("tensor:ssm")
        if any(tag in ln for tag in ("hc_attn", "hc_ffn", "hyper_conn")):
            has_hc = True
            signals.append("tensor:hyper_connections")
        if ("hc_" in ln and "_down.weight" in ln) or ("hc_" in ln and "_up_alpha.weight" in ln):
            has_hc = True
            has_lowrank_hc = True
            signals.append("tensor:lowrank_hc")
        if "ffn_gate_exps.weight" in ln or "ffn_gate_up_exps.weight" in ln:
            has_moe = True
            has_quant_3d_moe = True
            signals.append("tensor:quant_3d_moe")
        if any(tag in ln for tag in ("indexer", "attn_idx")):
            has_indexer = True
            signals.append("tensor:sparse_indexer")
        if any(tag in ln for tag in ("per_layer_embd", "per_layer_token_embd", ".ple.", "ple_table", "ple_embd.weight", "ngram_ple.weight")):
            has_ple = True
            signals.append("tensor:lazy_ple")
        if any(tag in ln for tag in ("per_layer_token_embd.weight", "ple_embd.weight", "ngram_ple.weight")):
            has_ple = True
            has_ngram_ple = True
            signals.append("tensor:ngram_ple")
        if any(tag in ln for tag in ("v.patch_embd", "mm.0.", "mmproj")):
            has_mmproj = True
            signals.append("tensor:mmproj")
        if any(tag in ln for tag in ("v.merger.", "mm.merger.", "mm.0.weight")):
            has_vl_spatial_merger = True
            signals.append("tensor:vl_spatial_merger")
        if ".lora_a" in ln or ".lora_b" in ln:
            has_lora = True
            signals.append("tensor:lora")

        parts = ln.split(".")
        for i, tok in enumerate(parts[:-1]):
            if tok in ("layers", "blk", "blocks", "h") and parts[i + 1].isdigit():
                layer_ids.add(int(parts[i + 1]))

    if num_layers == 0 and layer_ids:
        num_layers = max(layer_ids) + 1

    dom = _infer_dominant_dtype(quant_breakdown or dtype_breakdown, meta)
    is_quant = any(t in dom for t in ("q4", "q8", "iq4", "q2", "int4", "int8"))
    if has_ssm:
        family = "hybrid_ssm"
    elif has_moe and has_mla:
        family = "sparse_moe_mla"
    elif has_moe:
        family = "sparse_moe"
    elif has_mla:
        family = "dense_mla"
    elif is_quant:
        family = "dense_quant"
    elif "bf16" in dom:
        family = "dense_bf16"
    else:
        family = f"dense_{dom}"

    return ModelArchitectureProfile(
        family=family,
        has_mla=has_mla,
        has_moe=has_moe,
        has_mtp=has_mtp,
        has_ssm=has_ssm,
        mtp_mode=mtp_mode,
        num_layers=num_layers,
        num_experts=num_experts,
        has_shared_experts=has_shared,
        kv_lora_rank=kv_lora_rank,
        q_lora_rank=q_lora_rank,
        dominant_dtype=dom,
        protected_router_keys=sorted(set(router_keys)),
        detected_signals=sorted(set(signals)),
        has_hyper_connections=has_hc,
        hc_streams=hc_streams,
        has_sparse_indexer=has_indexer,
        has_lazy_ple=has_ple,
        has_mmproj=has_mmproj,
        has_lora=has_lora,
        shard_count=shard_count,
        has_lowrank_hc=has_lowrank_hc,
        has_quant_3d_moe=has_quant_3d_moe,
        has_ngram_ple=has_ngram_ple,
        has_vl_spatial_merger=has_vl_spatial_merger,
    )


def detect_module_architecture(module: Any) -> ModelArchitectureProfile:
    """Detect MLA, MoE, MTP, and SSM structure on an in-memory Python / `nn.Module`."""
    tensor_names: list[str] = []
    meta: dict[str, Any] = {}
    dtypes: dict[str, int] = {}

    cfg = getattr(module, "config", None)
    if cfg is not None:
        for attr in ("kv_lora_rank", "q_lora_rank", "num_hidden_layers", "n_layer", "num_layers", "num_local_experts", "n_routed_experts", "num_experts"):
            val = getattr(cfg, attr, None)
            if isinstance(val, (int, float)):
                meta[attr] = int(val)

    if nn is not None and isinstance(module, nn.Module):
        for pname, param in module.named_parameters():
            tensor_names.append(pname)
            dt = str(param.dtype).replace("torch.", "").lower()
            dtypes[dt] = dtypes.get(dt, 0) + int(param.numel())
        for mname, _mod in module.named_modules():
            if mname:
                tensor_names.append(mname)
    elif hasattr(module, "named_parameters") and callable(module.named_parameters):
        for pname, _ in module.named_parameters():
            tensor_names.append(str(pname))
    return detect_checkpoint_architecture(tensor_names, meta, dtype_breakdown=dtypes)


_HOT_FORMAT_MAP: dict[str, str] = {
    "bf16_x12": "lossless_bf16",
    "raw_bf16": "lossless_bf16",
    "lossless_bf16": "lossless_bf16",
    "bf16": "lossless_bf16",
    "q8_0": "q8_0",
    "q4_0": "q4_0",
    "q4_k": "q4_k",
    "iq4_xs": "iq4_xs",
    "tmac_q2": "q2_0",
    "q2_0": "q2_0",
    "nxq4_h": "nxq4_h",
    "nxq2_h": "nxq2_h",
    "nxq2_e8": "nxq2_e8",
    "nxq_mix": "nxq_mix",
    "fp16": "fp16",
    "fp32": "fp32",
}


def _infer_tensor_role(layer_name: str) -> str:
    low = str(layer_name or "").strip().lower()
    if not low:
        return "linear"
    if any(tag in low for tag in ("rmsnorm", "layernorm", "input_norm", "post_attention_norm", "attn_norm", "ffn_norm", ".norm")):
        return "norm"
    if any(tag in low for tag in ("moe_router", "gate_router", "router")):
        return "router"
    if "lm_head" in low or low.endswith("output.weight") or low.endswith(".head"):
        return "lm_head"
    if any(tag in low for tag in ("embed_tokens", "token_embd", "embedding", "wte", "embed")):
        return "embed"
    if low.endswith(".bias") or low == "bias":
        return "bias"
    return "linear"


def _select_precision_from_entropy_gate(
    w_raw: np.ndarray,
    *,
    quality_budget: Any,
    layer_name: str,
) -> Optional[str]:
    """Lazily consult `EntropyGate.evaluate_tensor(...)` when a `quality_budget` is supplied."""
    if quality_budget is None:
        return None
    try:
        from .nexter import entropy_gate as eg_mod  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        gate_cls = getattr(eg_mod, "EntropyGate", None)
        budget_cls = getattr(eg_mod, "QualityBudget", None)
        if gate_cls is None:
            return None
        budget_obj = quality_budget
        if isinstance(quality_budget, str) and budget_cls is not None:
            qb_name = quality_budget.strip().lower()
            factory = {
                "lossless": getattr(budget_cls, "lossless", None),
                "high_fidelity": getattr(budget_cls, "high_fidelity", None),
                "certified": getattr(budget_cls, "lossless", None),
                "balanced": getattr(budget_cls, "balanced", None),
                "compact": getattr(budget_cls, "compact", None),
                "fast": getattr(budget_cls, "compact", None),
            }.get(qb_name)
            if callable(factory):
                budget_obj = factory()
        gate = gate_cls()
        inferred_role = _infer_tensor_role(layer_name)
        decision = gate.evaluate_tensor(w_raw, budget=budget_obj, role=inferred_role)
        hot_fmt = str(getattr(decision, "hot_format", "") or "").strip().lower()
        mapped = _HOT_FORMAT_MAP.get(hot_fmt)
        if mapped and mapped in VALID_PRECISIONS and mapped != "auto":
            return mapped
    except Exception:
        return None
    return None


def resolve_precision(precision: str, weight_dtype: Optional[str] = None) -> str:
    """Resolve `"auto"` cleanly without inflating pre-quantized formats."""
    p = str(precision or "auto").strip().lower()
    if p not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}; choose from {VALID_PRECISIONS}")
    if p != "auto":
        return p
    dt = (weight_dtype or "").lower()
    if any(tag in dt for tag in ("q2", "int2")):
        return "q2_0"
    if any(tag in dt for tag in ("int4", "q4", "nf4", "fp4")):
        return "q4_0"
    if any(tag in dt for tag in ("int8", "q8", "uint8")):
        return "q8_0"
    if "bfloat16" in dt or "bf16" in dt:
        return "lossless_bf16"
    if "float16" in dt or "fp16" in dt:
        return "fp16"
    if native_available or cloud_available:
        return "lossless_bf16"
    return "q8_0"


def pad_cols_2d(arr: np.ndarray, align: int) -> tuple[np.ndarray, int, int]:
    """Pad 2D array columns with zeros up to a multiple of `align`."""
    cols = int(arr.shape[1])
    if align <= 1 or (cols % align) == 0:
        return np.ascontiguousarray(arr), cols, cols
    padded = ((cols + align - 1) // align) * align
    out = np.pad(arr, ((0, 0), (0, padded - cols)), mode="constant")
    return np.ascontiguousarray(out), cols, padded


def _to_numpy_weight_and_dtype(weight: Any) -> tuple[np.ndarray, str, bool]:
    """Return `(weight_2d_np, dtype_str, is_bf16_u16)` safely from torch/numpy."""
    if torch is not None and isinstance(weight, torch.Tensor):
        dt = str(weight.dtype)
        t = weight.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy(), dt, True
        return t.to(torch.float32).numpy(), dt, False
    arr = np.asarray(weight)
    dt = str(arr.dtype)
    return np.ascontiguousarray(arr, dtype=np.float32), dt, False


_BaseModule = nn.Module if nn is not None else object


class NexusLinear(_BaseModule):  # type: ignore[misc,valid-type]
    """Drop-in `nn.Linear` replacement supporting BF16-X12, GGML quants, FP16, and FP32."""

    def __init__(
        self,
        weight: Any,
        bias: Any = None,
        *,
        precision: str = "auto",
        cloud_handle: Optional[NexusCloudHandle] = None,
        mode: int = NEXUS_MODE_X12,
        quality_budget: Any = None,
        layer_name: str = "",
        outlier_pct: Optional[float] = None,
    ) -> None:
        if nn is not None:
            super().__init__()
        w_raw, dt_str, is_bf16_u16 = _to_numpy_weight_and_dtype(weight)
        if w_raw.ndim != 2:
            raise ValueError(f"NexusLinear expects 2D weight matrix, got shape {w_raw.shape}")

        self.out_features = int(w_raw.shape[0])
        self.in_features = int(w_raw.shape[1])
        self.layer_name = str(layer_name)
        self.source_dtype = dt_str
        gated_prec: Optional[str] = None
        if str(precision or "auto").strip().lower() == "auto" and quality_budget is not None:
            w_probe = bf16_u16_to_f32(w_raw) if is_bf16_u16 else w_raw
            gated_prec = _select_precision_from_entropy_gate(
                w_probe, quality_budget=quality_budget, layer_name=self.layer_name
            )
        self.precision = gated_prec or resolve_precision(precision, dt_str)
        if self.precision in ("nxq4_h", "nxq2_h", "nxq2_e8", "nxq_mix"):
            self.outlier_pct = 0.0025 if outlier_pct is None else max(0.0, float(outlier_pct))
        else:
            self.outlier_pct = 0.0
        align = align_for_precision(self.precision)
        w_pad, _, padded_in = pad_cols_2d(w_raw, align)
        self.padded_in_features = int(padded_in)
        self.original_bytes = int(
            self.out_features
            * self.in_features
            * (2 if ("16" in dt_str or is_bf16_u16) else (1 if "8" in dt_str else 4))
        )

        self._cloud: Optional[NexusCloudHandle] = None
        self._cloud_tid: Optional[int] = None
        self._cloud_qtype: Optional[int] = None
        self._cloud_has_bias: bool = False
        self._nx_mat: Optional[NexusMatrix] = None
        self._q_mat: Optional[QuantMatrix] = None
        self._q2_mat: Optional[TmacQ2Matrix] = None
        self._nxqh_mat: Optional[NxqMatrix] = None
        self._nxq_mix_mat: Optional[NxqMixMatrix] = None
        self._w_fp16: Optional[np.ndarray] = None
        self._w_fp32: Optional[np.ndarray] = None
        self._loras: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        self.backend: str = "numpy"

        # Bias storage
        self._bias_np: Optional[np.ndarray] = None
        if bias is not None:
            if torch is not None and isinstance(bias, torch.Tensor):
                self._bias_np = bias.detach().to(torch.float32).cpu().contiguous().numpy().copy()
            else:
                self._bias_np = np.ascontiguousarray(bias, dtype=np.float32).copy()

        # Encode weight into target representation
        if self.precision == "lossless_bf16":
            w_u16 = w_pad if is_bf16_u16 else f32_to_bf16_u16(w_pad)
            if cloud_handle is not None:
                try:
                    tid = cloud_handle.put_tensor_bf16(w_u16)
                    bias_ok = False
                    if self._bias_np is not None:
                        bias_ok = bool(cloud_handle.set_bias_f32(tid, self._bias_np))
                    self._cloud = cloud_handle
                    self._cloud_tid = tid
                    self._cloud_has_bias = bias_ok
                    self.compressed_bytes = int(round(self.out_features * self.padded_in_features * 1.502))
                    self.backend = "cloud_bf16_x12"
                except Exception:
                    self._cloud = None
                    self._cloud_has_bias = False
            if self._cloud is None:
                self._nx_mat = NexusMatrix.from_bf16_u16(w_u16, mode=mode)
                self.compressed_bytes = int(self._nx_mat.stats().total_exact_bytes)
                self.backend = "native_bf16_x12" if self._nx_mat.is_native else "numpy_bf16"
        elif self.precision in ("nxq4_h", "nxq2_h", "nxq2_e8"):
            qtype = _QUANT_MAP[self.precision]
            w_f32 = bf16_u16_to_f32(w_pad) if is_bf16_u16 else np.ascontiguousarray(w_pad, dtype=np.float32)
            self._nxqh_mat = NxqMatrix.from_f32(w_f32, qtype=qtype, outlier_pct=self.outlier_pct)
            self.compressed_bytes = int(self._nxqh_mat.nbytes)
            self.backend = f"{'native' if self._nxqh_mat.is_native else 'numpy'}_{self.precision}"
        elif self.precision == "nxq_mix":
            w_f32 = bf16_u16_to_f32(w_pad) if is_bf16_u16 else np.ascontiguousarray(w_pad, dtype=np.float32)
            self._nxq_mix_mat = NxqMixMatrix.from_f32(
                w_f32,
                extract_outliers=(self.outlier_pct > 0.0),
                max_outlier_frac=self.outlier_pct,
            )
            self.compressed_bytes = int(self._nxq_mix_mat.nbytes)
            self.backend = f"{'native' if self._nxq_mix_mat.is_native else 'numpy'}_nxq_mix"
        elif self.precision == "q2_0":
            w_f32 = bf16_u16_to_f32(w_pad) if is_bf16_u16 else np.ascontiguousarray(w_pad, dtype=np.float32)
            self._q2_mat = TmacQ2Matrix.from_f32(w_f32)
            self.compressed_bytes = int(self._q2_mat.nbytes)
            self.backend = "native_q2_0" if self._q2_mat.is_native else "numpy_q2_0"
        elif self.precision in _QUANT_MAP:
            qtype = _QUANT_MAP[self.precision]
            w_f32 = bf16_u16_to_f32(w_pad) if is_bf16_u16 else np.ascontiguousarray(w_pad, dtype=np.float32)
            qm = QuantMatrix.from_f32(w_f32, qtype=qtype)
            if cloud_handle is not None and cloud_handle.supports_quant and qtype in (NEXUS_QTYPE_Q4_0, NEXUS_QTYPE_Q8_0):
                try:
                    tid = cloud_handle.put_tensor_quant(qtype, qm.data, qm.rows, qm.cols)
                    bias_ok = False
                    if self._bias_np is not None:
                        bias_ok = bool(cloud_handle.set_bias_f32(tid, self._bias_np))
                    self._cloud = cloud_handle
                    self._cloud_tid = tid
                    self._cloud_qtype = qtype
                    self._cloud_has_bias = bias_ok
                    self.compressed_bytes = int(qm.nbytes)
                    self.backend = f"cloud_{self.precision}"
                except Exception:
                    self._cloud = None
                    self._cloud_has_bias = False
            if self._cloud is None:
                self._q_mat = qm
                self.compressed_bytes = int(qm.nbytes)
                self.backend = f"{'native' if native_available else 'numpy'}_{self.precision}"
        elif self.precision == "fp16":
            w_f32 = bf16_u16_to_f32(w_raw) if is_bf16_u16 else w_raw
            self._w_fp16 = np.ascontiguousarray(w_f32, dtype=np.float16)
            self.compressed_bytes = int(self._w_fp16.nbytes)
            self.backend = "numpy_fp16"
        else:
            w_f32 = bf16_u16_to_f32(w_raw) if is_bf16_u16 else np.ascontiguousarray(w_raw, dtype=np.float32)
            self._w_fp32 = w_f32
            self.compressed_bytes = int(self._w_fp32.nbytes)
            self.backend = "numpy_fp32"

    @property
    def is_quantized(self) -> bool:
        return bool(
            self._q_mat is not None
            or self._q2_mat is not None
            or self._nxqh_mat is not None
            or getattr(self, "_nxq_mix_mat", None) is not None
            or self._cloud_qtype is not None
        )

    def to_f32_weight(self) -> np.ndarray:
        """Return dequantized FP32 `[out_features, in_features]` weight array."""
        if self._w_fp32 is not None:
            return np.ascontiguousarray(self._w_fp32[: self.out_features, : self.in_features], dtype=np.float32)
        if self._w_fp16 is not None:
            return self._w_fp16[: self.out_features, : self.in_features].astype(np.float32)
        if self._nxqh_mat is not None:
            return self._nxqh_mat.dequant_f32(strip_pad=True)[:, : self.in_features]
        if getattr(self, "_nxq_mix_mat", None) is not None:
            return self._nxq_mix_mat.dequant_f32(strip_pad=True)[:, : self.in_features]
        if self._q_mat is not None:
            return self._q_mat.dequant_f32(strip_pad=True)[:, : self.in_features]
        if self._q2_mat is not None:
            return self._q2_mat.dequant_f32(strip_pad=True)[:, : self.in_features]
        if self._nx_mat is not None:
            return bf16_u16_to_f32(self._nx_mat.decode_exact_bf16())[:, : self.in_features]
        raise RuntimeError(f"NexusLinear {self.layer_name!r} has no host-accessible weight buffer")

    @classmethod
    def from_linear(
        cls,
        module: Any,
        *,
        precision: str = "auto",
        cloud_handle: Optional[NexusCloudHandle] = None,
        mode: int = NEXUS_MODE_X12,
        quality_budget: Any = None,
        layer_name: str = "",
        outlier_pct: Optional[float] = None,
    ) -> NexusLinear:
        return cls(
            module.weight,
            getattr(module, "bias", None),
            precision=precision,
            cloud_handle=cloud_handle,
            mode=mode,
            quality_budget=quality_budget,
            layer_name=layer_name,
            outlier_pct=outlier_pct,
        )

    @classmethod
    def from_weight(
        cls,
        weight: Any,
        bias: Any = None,
        *,
        precision: str = "auto",
        cloud_handle: Optional[NexusCloudHandle] = None,
        mode: int = NEXUS_MODE_X12,
        quality_budget: Any = None,
        layer_name: str = "",
        outlier_pct: Optional[float] = None,
    ) -> NexusLinear:
        return cls(
            weight,
            bias=bias,
            precision=precision,
            cloud_handle=cloud_handle,
            mode=mode,
            quality_budget=quality_budget,
            layer_name=layer_name,
            outlier_pct=outlier_pct,
        )

    @classmethod
    def from_f32(
        cls,
        weight: Any,
        bias: Any = None,
        *,
        precision: str = "auto",
        cloud_handle: Optional[NexusCloudHandle] = None,
        mode: int = NEXUS_MODE_X12,
        quality_budget: Any = None,
        layer_name: str = "",
        outlier_pct: Optional[float] = None,
    ) -> NexusLinear:
        return cls(
            weight,
            bias=bias,
            precision=precision,
            cloud_handle=cloud_handle,
            mode=mode,
            quality_budget=quality_budget,
            layer_name=layer_name,
            outlier_pct=outlier_pct,
        )

    def _forward_np(self, x_np: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_np, dtype=np.float32)
        orig_shape = x.shape
        if int(orig_shape[-1]) != self.in_features:
            raise ValueError(f"Input last dim {orig_shape[-1]} != in_features {self.in_features}")
        x2 = x.reshape(-1, self.in_features)
        if self.padded_in_features != self.in_features and (
            self._nx_mat is not None
            or self._q_mat is not None
            or self._q2_mat is not None
            or self._nxqh_mat is not None
            or getattr(self, "_nxq_mix_mat", None) is not None
            or self._cloud is not None
        ):
            x2 = np.ascontiguousarray(
                np.pad(x2, ((0, 0), (0, self.padded_in_features - self.in_features)), mode="constant")
            )

        cloud_applied_bias = False
        if self._cloud is not None and self._cloud_tid is not None:
            if self._cloud_qtype is not None:
                y = self._cloud.linear_quant_f32(
                    self._cloud_tid, self._cloud_qtype, x2, self.out_features, self.padded_in_features
                )
            else:
                y = self._cloud.linear_f32(self._cloud_tid, x2, self.out_features, self.padded_in_features)
            cloud_applied_bias = bool(self._cloud_has_bias)
        elif self._nx_mat is not None:
            y = self._nx_mat.gemm_exact(x2)
        elif self._nxqh_mat is not None:
            y = self._nxqh_mat.gemm(x2)
        elif getattr(self, "_nxq_mix_mat", None) is not None:
            y = self._nxq_mix_mat.gemm(x2)
        elif self._q2_mat is not None:
            y = self._q2_mat.gemm(x2)
        elif self._q_mat is not None:
            y = self._q_mat.gemm(x2)
        elif self._w_fp16 is not None:
            y = x2 @ self._w_fp16.astype(np.float32).T
        else:
            assert self._w_fp32 is not None
            if x2.shape[0] >= 2 and bool(getattr(_nffi, "native_available", False)):
                y = gemm_f32(self._w_fp32, x2)
            else:
                y = x2 @ self._w_fp32.T

        if self._bias_np is not None and not cloud_applied_bias:
            y = y + self._bias_np
        loras = getattr(self, "_loras", None)
        if loras:
            x_lora = x2[:, : self.in_features] if x2.shape[1] != self.in_features else x2
            y = np.ascontiguousarray(y, dtype=np.float32)
            for _aid, la, lb, sc in loras:
                y = lora_add_f32(x_lora, la, lb, y, scale=sc)
        return y.reshape(*orig_shape[:-1], self.out_features)

    def attach_lora(self, adapter_id: str, lora_a: np.ndarray, lora_b: np.ndarray, scale: float = 1.0) -> None:
        """Attach a non-destructive hot-swappable LoRA delta without mutating base weights."""
        if not hasattr(self, "_loras") or self._loras is None:
            self._loras = []
        a = np.ascontiguousarray(lora_a, dtype=np.float32)
        b = np.ascontiguousarray(lora_b, dtype=np.float32)
        self.detach_lora(adapter_id)
        self._loras.append((str(adapter_id), a, b, float(scale)))

    def detach_lora(self, adapter_id: str) -> bool:
        if not hasattr(self, "_loras") or not self._loras:
            return False
        before = len(self._loras)
        self._loras = [item for item in self._loras if item[0] != str(adapter_id)]
        return len(self._loras) < before

    def clear_loras(self) -> None:
        if hasattr(self, "_loras") and self._loras is not None:
            self._loras.clear()

    def forward(self, x: Any) -> Any:
        if torch is not None and isinstance(x, torch.Tensor):
            dev = x.device
            dt = x.dtype
            x_np = x.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            y_np = self._forward_np(x_np)
            return torch.from_numpy(y_np).to(device=dev, dtype=dt)
        return self._forward_np(np.asarray(x, dtype=np.float32))

    def __call__(self, x: Any) -> Any:
        return self.forward(x)

    def extra_repr(self) -> str:
        base = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"padded_in={self.padded_in_features}, precision={self.precision!r}, backend={self.backend!r}"
        )
        if getattr(self, "outlier_pct", 0.0) > 0.0:
            return f"{base}, outlier_pct={self.outlier_pct}"
        return base


class NexusSparseMoELayer(_BaseModule):  # type: ignore[misc,valid-type]
    """Generic top-k sparse Mixture-of-Experts dispatch layer (model-agnostic)."""

    def __init__(
        self,
        router: Callable[[Any], Any],
        experts: Sequence[Callable[[Any], Any]],
        *,
        top_k: int = 2,
        shared_expert: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        if nn is not None:
            super().__init__()
            if isinstance(router, nn.Module):
                self.router = router
            else:
                self._router_fn = router
            self.experts = nn.ModuleList(experts) if all(isinstance(e, nn.Module) for e in experts) else list(experts)
            self.shared_expert = shared_expert if isinstance(shared_expert, nn.Module) else None
            self._shared_fn = None if isinstance(shared_expert, nn.Module) else shared_expert
        else:
            self.router = router
            self.experts = list(experts)
            self.shared_expert = shared_expert
            self._shared_fn = shared_expert
        self.top_k = max(1, min(int(top_k), len(experts)))
        self.last_expert_counts: list[int] = [0] * len(experts)

    def _call_router(self, x: Any) -> Any:
        fn = getattr(self, "router", None) or getattr(self, "_router_fn")
        return fn(x)

    def _call_shared(self, x: Any) -> Any:
        fn = self.shared_expert if self.shared_expert is not None else getattr(self, "_shared_fn", None)
        return fn(x) if fn is not None else None

    def forward(self, x: Any) -> Any:
        if torch is not None and isinstance(x, torch.Tensor):
            orig_shape = x.shape
            flat = x.reshape(-1, orig_shape[-1])
            logits = self._call_router(flat)
            probs = torch.softmax(logits, dim=-1)
            top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            out = torch.zeros_like(flat)
            counts = [0] * len(self.experts)
            for e_id, expert in enumerate(self.experts):
                mask = top_idx == e_id
                if not mask.any():
                    continue
                tok_pos, slot_pos = torch.where(mask)
                counts[e_id] = int(tok_pos.numel())
                e_out = expert(flat[tok_pos])
                out.index_add_(0, tok_pos, e_out * top_w[tok_pos, slot_pos].unsqueeze(-1))
            shared = self._call_shared(flat)
            if shared is not None:
                out = out + shared
            self.last_expert_counts = counts
            return out.reshape(orig_shape)

        arr = np.asarray(x, dtype=np.float32)
        orig_shape = arr.shape
        flat = arr.reshape(-1, orig_shape[-1])
        logits = np.asarray(self._call_router(flat), dtype=np.float32)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        e = np.exp(np.clip(logits, -60.0, 0.0))
        probs = e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-30)
        n_exp = len(self.experts)
        if n_exp > 2 * self.top_k:
            part = np.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
            part_w = np.take_along_axis(probs, part, axis=-1)
            ord_k = np.argsort(-part_w, axis=-1)
            top_idx = np.take_along_axis(part, ord_k, axis=-1)
            top_w = np.take_along_axis(part_w, ord_k, axis=-1)
        else:
            top_idx = np.argsort(-probs, axis=-1)[:, : self.top_k]
            top_w = np.take_along_axis(probs, top_idx, axis=-1)
        top_w = top_w / np.maximum(np.sum(top_w, axis=-1, keepdims=True), 1e-9)
        out = np.zeros_like(flat)
        counts = [0] * n_exp
        for eid_val in np.unique(top_idx).tolist():
            e_id = int(eid_val)
            tok_pos, slot_pos = np.nonzero(top_idx == e_id)
            counts[e_id] = int(tok_pos.size)
            e_out = np.asarray(self.experts[e_id](flat[tok_pos]), dtype=np.float32)
            out[tok_pos] += e_out * top_w[tok_pos, slot_pos, None]
        shared = self._call_shared(flat)
        if shared is not None:
            out = out + np.asarray(shared, dtype=np.float32)
        self.last_expert_counts = counts
        return out.reshape(orig_shape)

    def __call__(self, x: Any) -> Any:
        return self.forward(x)


class NexusModelAdapter:
    """Recursively wraps eligible linear modules inside any model."""

    def __init__(
        self,
        *,
        precision: str = "auto",
        min_params: int = 1024,
        cloud_handle: Optional[NexusCloudHandle] = None,
        skip_names: Optional[Sequence[str]] = None,
        quality_budget: Any = None,
        outlier_pct: Optional[float] = None,
    ) -> None:
        self.precision = str(precision)
        self.min_params = int(min_params)
        self.cloud_handle = cloud_handle
        self.skip_names = set(skip_names or ())
        self.quality_budget = quality_budget
        self.outlier_pct = outlier_pct
        self.replaced_layers = 0
        self.skipped_layers = 0
        self.padded_layers = 0
        self.original_bytes = 0
        self.compressed_bytes = 0
        self.layer_details: list[dict[str, Any]] = []

    def report(self) -> dict[str, Any]:
        ratio = (
            float(self.original_bytes) / float(self.compressed_bytes)
            if self.compressed_bytes > 0
            else 1.0
        )
        return {
            "precision": self.precision,
            "replaced_layers": self.replaced_layers,
            "skipped_layers": self.skipped_layers,
            "padded_layers": self.padded_layers,
            "original_bytes": self.original_bytes,
            "compressed_bytes": self.compressed_bytes,
            "compression_ratio": round(ratio, 3),
        }

    def _is_linear(self, mod: Any) -> bool:
        if isinstance(mod, NexusLinear):
            return False
        if nn is not None and isinstance(mod, nn.Linear):
            return True
        return False

    def _wrap_recursive(self, module: Any, prefix: str) -> None:
        if nn is None or not isinstance(module, nn.Module):
            return
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if full in self.skip_names or name in self.skip_names:
                self.skipped_layers += 1
                continue
            if self._is_linear(child):
                n_params = int(child.out_features) * int(child.in_features)
                if n_params < self.min_params:
                    self.skipped_layers += 1
                    continue
                layer_prec = self.precision
                if _is_router_key(full) and str(layer_prec).lower() in ("auto", *_QUANT_MAP.keys()):
                    w_dt = str(getattr(child.weight, "dtype", "")).lower()
                    layer_prec = "lossless_bf16" if ("bfloat16" in w_dt or "bf16" in w_dt) else "fp32"
                wrapped = NexusLinear.from_linear(
                    child,
                    precision=layer_prec,
                    cloud_handle=self.cloud_handle,
                    quality_budget=self.quality_budget,
                    layer_name=full,
                    outlier_pct=self.outlier_pct,
                )
                setattr(module, name, wrapped)
                self.replaced_layers += 1
                if wrapped.padded_in_features != wrapped.in_features:
                    self.padded_layers += 1
                self.original_bytes += wrapped.original_bytes
                self.compressed_bytes += wrapped.compressed_bytes
                self.layer_details.append(
                    {
                        "name": full,
                        "shape": [wrapped.out_features, wrapped.in_features],
                        "padded_in": wrapped.padded_in_features,
                        "precision": wrapped.precision,
                        "backend": wrapped.backend,
                    }
                )
            else:
                self._wrap_recursive(child, full)

    @classmethod
    def wrap_with_report(
        cls,
        model: Any,
        *,
        precision: str = "auto",
        min_params: int = 1024,
        cloud_handle: Optional[NexusCloudHandle] = None,
        skip_names: Optional[Sequence[str]] = None,
        quality_budget: Any = None,
        outlier_pct: Optional[float] = None,
    ) -> tuple[Any, dict[str, Any]]:
        adapter = cls(
            precision=precision,
            min_params=min_params,
            cloud_handle=cloud_handle,
            skip_names=skip_names,
            quality_budget=quality_budget,
            outlier_pct=outlier_pct,
        )
        adapter._wrap_recursive(model, prefix="")
        rep = adapter.report()
        try:
            setattr(model, "_nexus_adapter_stats", rep)
        except Exception:
            pass
        return model, rep

    @classmethod
    def wrap(
        cls,
        model: Any,
        precision: str = "auto",
        min_params: int = 1024,
        cloud_handle: Optional[NexusCloudHandle] = None,
        skip_names: Optional[Sequence[str]] = None,
        quality_budget: Any = None,
        outlier_pct: Optional[float] = None,
    ) -> Any:
        """Recursively replace eligible `nn.Linear` layers with `NexusLinear`."""
        wrapped, _ = cls.wrap_with_report(
            model,
            precision=precision,
            min_params=min_params,
            cloud_handle=cloud_handle,
            skip_names=skip_names,
            quality_budget=quality_budget,
            outlier_pct=outlier_pct,
        )
        return wrapped


# ---------------------------------------------------------------------------
# Safe zero-RAM-bloat model file inspector
# ---------------------------------------------------------------------------
def _inspect_safetensors(path: Path) -> dict[str, Any]:
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Safetensors header unreasonably large ({hdr_len} bytes): {path}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    dtypes: dict[str, int] = {}
    tensor_names: list[str] = []
    tensor_count = 0
    total_bytes = 0
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        tensor_names.append(k)
        tensor_count += 1
        dt = str(meta.get("dtype", "UNKNOWN"))
        dtypes[dt] = dtypes.get(dt, 0) + 1
        offs = meta.get("data_offsets", [0, 0])
        if len(offs) == 2:
            total_bytes += max(0, int(offs[1]) - int(offs[0]))
    file_meta = header.get("__metadata__", {})
    profile = detect_checkpoint_architecture(tensor_names, file_meta, dtype_breakdown=dtypes)
    return {
        "path": str(path),
        "format": "safetensors",
        "file_size_bytes": file_size,
        "tensor_count": tensor_count,
        "total_param_bytes": total_bytes,
        "dtype_breakdown": dtypes,
        "metadata": file_meta,
        "architecture_profile": profile.to_dict(),
    }


def _inspect_onnx(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "format": "onnx",
        "file_size_bytes": path.stat().st_size,
    }
    try:
        import onnx  # type: ignore[import-not-found]

        m = onnx.load(str(path), load_external_data=False)
        info["ir_version"] = int(m.ir_version)
        info["opset_imports"] = [
            {"domain": imp.domain or "ai.onnx", "version": int(imp.version)} for imp in m.opset_import
        ]
        info["node_count"] = len(m.graph.node)
        info["initializer_count"] = len(m.graph.initializer)
        info["inputs"] = [inp.name for inp in m.graph.input]
        info["outputs"] = [out.name for out in m.graph.output]
    except Exception:
        info["metadata_note"] = "Install optional `onnx` package for graph-level details"
    return info


def _inspect_pt(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "format": "pytorch_checkpoint",
        "file_size_bytes": path.stat().st_size,
    }
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            data_entries = [zi for zi in zf.infolist() if "/data/" in zi.filename]
            info["storage_entries"] = len(data_entries)
            info["total_param_bytes"] = sum(zi.file_size for zi in data_entries)
            info["archive_entries"] = len(names)
    else:
        info["metadata_note"] = "Legacy non-zip checkpoint (header inspection only)"
    return info


def inspect_model_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect `.gguf`, `.safetensors`, `.onnx`, or `.pt`/`.pth` safely without RAM bloat."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".gguf":
        with GGUFReader.open_auto(p) as r:
            rep = r.summary()
            rep["file_size_bytes"] = p.stat().st_size
            return rep
    if ext == ".safetensors":
        return _inspect_safetensors(p)
    if ext == ".onnx":
        return _inspect_onnx(p)
    if ext in (".pt", ".pth", ".bin"):
        return _inspect_pt(p)
    return {
        "path": str(p),
        "format": ext.lstrip(".") or "unknown",
        "file_size_bytes": p.stat().st_size,
    }


NexusUniversalCloud = NexusCloudHandle
