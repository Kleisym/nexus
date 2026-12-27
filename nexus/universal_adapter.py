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
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from .gguf_loader import GGUFReader
from .native_ffi import (
    NEXUS_MODE_X12,
    NEXUS_QTYPE_IQ4_XS,
    NEXUS_QTYPE_Q2_0,
    NEXUS_QTYPE_Q4_0,
    NEXUS_QTYPE_Q4_K,
    NEXUS_QTYPE_Q8_0,
    NexusCloudHandle,
    NexusMatrix,
    QuantMatrix,
    TmacQ2Matrix,
    bf16_u16_to_f32,
    cloud_available,
    f32_to_bf16_u16,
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
    "q4_0",
    "q4_k",
    "iq4_xs",
    "q2_0",
    "fp16",
    "fp32",
)

_QUANT_MAP: dict[str, int] = {
    "q2_0": NEXUS_QTYPE_Q2_0,
    "q4_0": NEXUS_QTYPE_Q4_0,
    "q8_0": NEXUS_QTYPE_Q8_0,
    "q4_k": NEXUS_QTYPE_Q4_K,
    "iq4_xs": NEXUS_QTYPE_IQ4_XS,
}

_ALIGN_MAP: dict[str, int] = {
    "lossless_bf16": 32,
    "q2_0": 64,
    "q4_0": 32,
    "q8_0": 32,
    "q4_k": 256,
    "iq4_xs": 256,
    "fp16": 1,
    "fp32": 1,
}


def align_for_precision(precision: str) -> int:
    return _ALIGN_MAP.get(precision, 1)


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
        self._w_fp16: Optional[np.ndarray] = None
        self._w_fp32: Optional[np.ndarray] = None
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
    ) -> NexusLinear:
        return cls(
            module.weight,
            getattr(module, "bias", None),
            precision=precision,
            cloud_handle=cloud_handle,
            mode=mode,
            quality_budget=quality_budget,
            layer_name=layer_name,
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
    ) -> NexusLinear:
        return cls(
            weight,
            bias=bias,
            precision=precision,
            cloud_handle=cloud_handle,
            mode=mode,
            quality_budget=quality_budget,
            layer_name=layer_name,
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
        elif self._q2_mat is not None:
            y = self._q2_mat.gemm(x2)
        elif self._q_mat is not None:
            y = self._q_mat.gemm(x2)
        elif self._w_fp16 is not None:
            y = x2 @ self._w_fp16.astype(np.float32).T
        else:
            assert self._w_fp32 is not None
            y = x2 @ self._w_fp32.T

        if self._bias_np is not None and not cloud_applied_bias:
            y = y + self._bias_np
        return y.reshape(*orig_shape[:-1], self.out_features)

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
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"padded_in={self.padded_in_features}, precision={self.precision!r}, backend={self.backend!r}"
        )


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
        top_idx = np.argsort(-probs, axis=-1)[:, : self.top_k]
        top_w = np.take_along_axis(probs, top_idx, axis=-1)
        top_w = top_w / np.maximum(np.sum(top_w, axis=-1, keepdims=True), 1e-9)
        out = np.zeros_like(flat)
        counts = [0] * len(self.experts)
        for t in range(flat.shape[0]):
            for slot in range(self.top_k):
                e_id = int(top_idx[t, slot])
                counts[e_id] += 1
                out[t] += top_w[t, slot] * np.asarray(self.experts[e_id](flat[t : t + 1]), dtype=np.float32).reshape(-1)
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
    ) -> None:
        self.precision = str(precision)
        self.min_params = int(min_params)
        self.cloud_handle = cloud_handle
        self.skip_names = set(skip_names or ())
        self.quality_budget = quality_budget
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
                wrapped = NexusLinear.from_linear(
                    child,
                    precision=self.precision,
                    cloud_handle=self.cloud_handle,
                    quality_budget=self.quality_budget,
                    layer_name=full,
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
    ) -> tuple[Any, dict[str, Any]]:
        adapter = cls(
            precision=precision,
            min_params=min_params,
            cloud_handle=cloud_handle,
            skip_names=skip_names,
            quality_budget=quality_budget,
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
    ) -> Any:
        """Recursively replace eligible `nn.Linear` layers with `NexusLinear`."""
        wrapped, _ = cls.wrap_with_report(
            model,
            precision=precision,
            min_params=min_params,
            cloud_handle=cloud_handle,
            skip_names=skip_names,
            quality_budget=quality_budget,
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
    tensor_count = 0
    total_bytes = 0
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        tensor_count += 1
        dt = str(meta.get("dtype", "UNKNOWN"))
        dtypes[dt] = dtypes.get(dt, 0) + 1
        offs = meta.get("data_offsets", [0, 0])
        if len(offs) == 2:
            total_bytes += max(0, int(offs[1]) - int(offs[0]))
    return {
        "path": str(path),
        "format": "safetensors",
        "file_size_bytes": file_size,
        "tensor_count": tensor_count,
        "total_param_bytes": total_bytes,
        "dtype_breakdown": dtypes,
        "metadata": header.get("__metadata__", {}),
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
        with GGUFReader(p) as r:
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
