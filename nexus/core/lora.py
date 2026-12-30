"""NEXUS v44.0 SINGULARITY — Non-Destructive Hot-Swappable LoRA Adapter Support.

Applies low-rank adapter deltas `y += scale * (x @ A^T) @ B^T` at runtime via
`NexusLinear` + `native_ffi.lora_add_f32` WITHOUT mutating packed quantized
base weights. Supports GGUF LoRA files (`<base>.lora_a` / `<base>.lora_b`),
Safetensors LoRA files (`*.lora_A.weight` / `*.lora_B.weight`), and in-memory
dictionaries.
"""
from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..gguf_loader import GGMLType, GGUFReader
from ..native_ffi import bf16_u16_to_f32


@dataclass
class LoraTargetWeight:
    """Single low-rank adapter weight pair matching one base projection."""

    name: str
    lora_a: np.ndarray  # [rank, in_dim]
    lora_b: np.ndarray  # [out_dim, rank]
    scale: float = 1.0

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[0])

    @property
    def num_params(self) -> int:
        return int(self.lora_a.size + self.lora_b.size)


def _normalize_target_key(name: str) -> str:
    """Normalize GGUF / HF projection names into a canonical layer key."""
    s = str(name or "").strip().lower()
    for suf in (".weight", ".lora_a", ".lora_b"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    # Map GGUF names -> canonical HF-like stem
    m = re.match(r"^(?:blk|model\.layers|layers)\.(\d+)\.(.+)$", s)
    if m:
        li, rest = m.group(1), m.group(2)
        alias = {
            "attn_q": "q_proj",
            "self_attn.q_proj": "q_proj",
            "attn_k": "k_proj",
            "self_attn.k_proj": "k_proj",
            "attn_v": "v_proj",
            "self_attn.v_proj": "v_proj",
            "attn_output": "o_proj",
            "self_attn.o_proj": "o_proj",
            "ffn_gate": "gate_proj",
            "mlp.gate_proj": "gate_proj",
            "ffn_up": "up_proj",
            "mlp.up_proj": "up_proj",
            "ffn_down": "down_proj",
            "mlp.down_proj": "down_proj",
        }
        canon = alias.get(rest, rest)
        return f"layer.{li}.{canon}"
    if s in ("output", "lm_head"):
        return "lm_head"
    return s


def _decode_gguf_f32(reader: GGUFReader, name: str) -> np.ndarray:
    info = reader.read_tensor_info(name)
    gt = int(info.ggml_type)
    shape_rm = tuple(reversed(info.dims)) if len(info.dims) > 1 else info.dims
    raw = reader.read_tensor_bytes(name)
    if gt == int(GGMLType.F32):
        return np.frombuffer(raw, dtype="<f4").copy().reshape(shape_rm)
    if gt == int(GGMLType.F16):
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape_rm)
    if gt == int(GGMLType.BF16):
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").copy()).reshape(shape_rm)
    raise ValueError(f"Unsupported LoRA tensor dtype {info.type_name} for {name!r}")


class LoraAdapter:
    """Loaded low-rank adapter ready to attach non-destructively to `NexusEngine`."""

    def __init__(
        self,
        adapter_id: str,
        targets: Sequence[LoraTargetWeight],
        *,
        alpha: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.adapter_id = str(adapter_id)
        self.targets: dict[str, LoraTargetWeight] = {t.name: t for t in targets}
        self.alpha = float(alpha) if alpha is not None else None
        self.metadata: dict[str, Any] = dict(metadata or {})

    @property
    def num_params(self) -> int:
        return sum(t.num_params for t in self.targets.values())

    @classmethod
    def from_dict(
        cls,
        weights: Mapping[str, tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, float]],
        *,
        scale: float = 1.0,
        adapter_id: str = "inline",
        alpha: Optional[float] = None,
    ) -> LoraAdapter:
        targets: list[LoraTargetWeight] = []
        for name, spec in weights.items():
            a = np.ascontiguousarray(spec[0], dtype=np.float32)
            b = np.ascontiguousarray(spec[1], dtype=np.float32)
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"LoRA matrices for {name!r} must be 2D, got {a.shape} and {b.shape}")
            if a.shape[0] != b.shape[1]:
                raise ValueError(f"LoRA rank mismatch for {name!r}: A={a.shape}, B={b.shape}")
            pair_scale = float(spec[2]) if len(spec) >= 3 else float(scale)
            targets.append(LoraTargetWeight(name=str(name), lora_a=a, lora_b=b, scale=pair_scale))
        return cls(adapter_id=adapter_id, targets=targets, alpha=alpha)

    @classmethod
    def from_gguf(
        cls,
        path: str | os.PathLike[str],
        *,
        scale: float = 1.0,
        adapter_id: Optional[str] = None,
    ) -> LoraAdapter:
        p = Path(path)
        with GGUFReader(p, use_mmap=False) as reader:
            meta = dict(reader.metadata)
            alpha_val = meta.get("adapter.lora.alpha")
            alpha_f = float(alpha_val) if alpha_val is not None else None
            pairs: dict[str, dict[str, str]] = {}
            for tname in reader.tensors:
                low = tname.lower()
                if low.endswith(".lora_a"):
                    base = tname[: -len(".lora_a")]
                    pairs.setdefault(base, {})["a"] = tname
                elif low.endswith(".lora_b"):
                    base = tname[: -len(".lora_b")]
                    pairs.setdefault(base, {})["b"] = tname
            targets: list[LoraTargetWeight] = []
            for base, slots in sorted(pairs.items()):
                if "a" not in slots or "b" not in slots:
                    continue
                la = _decode_gguf_f32(reader, slots["a"])
                lb = _decode_gguf_f32(reader, slots["b"])
                if la.ndim != 2 or lb.ndim != 2 or la.shape[0] != lb.shape[1]:
                    continue
                rank = max(1, int(la.shape[0]))
                eff_scale = float(scale) * (alpha_f / float(rank) if alpha_f is not None else 1.0)
                targets.append(LoraTargetWeight(name=base, lora_a=la, lora_b=lb, scale=eff_scale))
        return cls(
            adapter_id=adapter_id or p.stem,
            targets=targets,
            alpha=alpha_f,
            metadata=meta,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | os.PathLike[str],
        *,
        scale: float = 1.0,
        adapter_id: Optional[str] = None,
    ) -> LoraAdapter:
        p = Path(path)
        cfg_path = p.parent / "adapter_config.json"
        alpha_f: Optional[float] = None
        meta: dict[str, Any] = {}
        if cfg_path.is_file():
            try:
                meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                if "lora_alpha" in meta:
                    alpha_f = float(meta["lora_alpha"])
            except Exception:
                pass
        dt_map = {
            "F32": np.dtype("<f4"),
            "F16": np.dtype("<f2"),
            "BF16": np.dtype("<u2"),
        }
        with open(p, "rb") as f:
            (hdr_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_off = 8 + hdr_len
            pairs: dict[str, dict[str, str]] = {}
            for k in header:
                if k == "__metadata__":
                    continue
                low = k.lower()
                if low.endswith(".lora_a.weight") or low.endswith(".lora_a"):
                    suf = ".lora_a.weight" if low.endswith(".lora_a.weight") else ".lora_a"
                    pairs.setdefault(k[: -len(suf)], {})["a"] = k
                elif low.endswith(".lora_b.weight") or low.endswith(".lora_b"):
                    suf = ".lora_b.weight" if low.endswith(".lora_b.weight") else ".lora_b"
                    pairs.setdefault(k[: -len(suf)], {})["b"] = k

            def _read_t(k: str) -> np.ndarray:
                info = header[k]
                dt_name = str(info["dtype"])
                if dt_name not in dt_map:
                    raise ValueError(f"Unsupported safetensors LoRA dtype {dt_name!r} for {k!r}")
                o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                shape = tuple(int(d) for d in info["shape"])
                f.seek(data_off + o0)
                raw = f.read(o1 - o0)
                arr = np.frombuffer(raw, dtype=dt_map[dt_name]).copy().reshape(shape)
                if dt_name == "BF16":
                    return bf16_u16_to_f32(arr)
                return arr.astype(np.float32, copy=False)

            targets: list[LoraTargetWeight] = []
            for base, slots in sorted(pairs.items()):
                if "a" not in slots or "b" not in slots:
                    continue
                la = _read_t(slots["a"])
                lb = _read_t(slots["b"])
                if la.ndim != 2 or lb.ndim != 2 or la.shape[0] != lb.shape[1]:
                    continue
                rank = max(1, int(la.shape[0]))
                eff_scale = float(scale) * (alpha_f / float(rank) if alpha_f is not None else 1.0)
                targets.append(LoraTargetWeight(name=base, lora_a=la, lora_b=lb, scale=eff_scale))
        return cls(
            adapter_id=adapter_id or p.stem,
            targets=targets,
            alpha=alpha_f,
            metadata=meta,
        )


def _iter_engine_linears(engine: Any) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    layers = getattr(engine, "_layers", None) or []
    attr_map = (
        ("w_q", "q_proj"),
        ("w_k", "k_proj"),
        ("w_v", "v_proj"),
        ("w_o", "o_proj"),
        ("w_gate", "gate_proj"),
        ("w_up", "up_proj"),
        ("w_down", "down_proj"),
    )
    for li, layer in enumerate(layers):
        for attr, canon in attr_map:
            lin = getattr(layer, attr, None)
            if lin is not None and hasattr(lin, "attach_lora"):
                found.append((f"layer.{li}.{canon}", lin))
                ln = str(getattr(lin, "layer_name", "") or "")
                if ln:
                    found.append((_normalize_target_key(ln), lin))
    head = getattr(engine, "_lm_head", None)
    if head is not None and hasattr(head, "attach_lora"):
        found.append(("lm_head", head))
    return found


class LoraAdapterRegistry:
    """Manages one or more non-destructive LoRA adapters attached to a `NexusEngine`."""

    def __init__(self) -> None:
        self._adapters: dict[str, tuple[LoraAdapter, list[Any]]] = {}

    def attach(self, engine: Any, adapter: LoraAdapter, *, scale_override: Optional[float] = None) -> int:
        if adapter.adapter_id in self._adapters:
            self.detach(adapter.adapter_id)
        lin_map: dict[str, Any] = {}
        for key, lin in _iter_engine_linears(engine):
            lin_map.setdefault(key, lin)
        attached_mods: list[Any] = []
        matched = 0
        for t in adapter.targets.values():
            norm_k = _normalize_target_key(t.name)
            lin = lin_map.get(norm_k) or lin_map.get(t.name.lower())
            if lin is None:
                continue
            if int(lin.in_features) != int(t.lora_a.shape[1]) or int(lin.out_features) != int(t.lora_b.shape[0]):
                continue
            eff_scale = float(t.scale if scale_override is None else scale_override)
            lin.attach_lora(adapter.adapter_id, t.lora_a, t.lora_b, scale=eff_scale)
            attached_mods.append(lin)
            matched += 1
        self._adapters[adapter.adapter_id] = (adapter, attached_mods)
        return matched

    def detach(self, adapter_id: str) -> bool:
        item = self._adapters.pop(str(adapter_id), None)
        if item is None:
            return False
        _adapter, mods = item
        for lin in mods:
            if hasattr(lin, "detach_lora"):
                lin.detach_lora(adapter_id)
        return True

    def clear(self) -> None:
        for aid in list(self._adapters.keys()):
            self.detach(aid)

    def list_adapters(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for aid, (ad, mods) in self._adapters.items():
            out.append(
                {
                    "adapter_id": aid,
                    "targets_loaded": len(ad.targets),
                    "targets_attached": len(mods),
                    "num_params": ad.num_params,
                    "alpha": ad.alpha,
                }
            )
        return out


__all__ = ["LoraAdapter", "LoraAdapterRegistry", "LoraTargetWeight"]
