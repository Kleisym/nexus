"""Zero-OOM multi-format model inspector & bounded-RAM lazy streaming reader.

Supports:
  - `.gguf` (single or multi-shard `*-00001-of-0000N.gguf`)
  - `.safetensors`, `.safetensors.index.json`, and HuggingFace-layout model dirs
  - `.onnx` (pure-Python streaming protobuf scanner + external `.onnx.data`)
  - `.pt` / `.pth` / `.bin` (safe ZIP member inspection; no pickle execution)
  - `.nxls` / `.nxar` (native slab/archive header inspection)

All metadata inspection runs strictly on headers without loading payloads into RAM.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
import zipfile
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping, Optional, Sequence

import numpy as np

from .. import native_ffi as _ffi
from ..gguf_loader import GGMLType, GGUFReader, ShardedGGUFReader, discover_gguf_shards

_NXLS_MAGIC = b"NXLS4300"
_NXLS_HDR_STRUCT = struct.Struct("<8sIIQQQQIIII")  # 64 B exact
_NXLS_DESC_STRUCT = struct.Struct("<QIIIIQQQIIQ")  # 64 B exact

_NXLS_DTYPE_NAMES: dict[int, str] = {
    0: "FP32",
    1: "BF16",
    2: "BF16_X12",
    3: "Q4_0",
    4: "Q4_0_4X4",
    5: "Q8_0",
    6: "Q6_K",
    7: "IQ3_S",
    8: "IQ2_XXS",
    9: "IQ2_XS",
    10: "IQ1_S",
    11: "RAW_BYTES",
    12: "Q4_K",
    13: "Q5_K",
    20: "IQ4_NL",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "Q2_K",
    25: "Q3_K",
    40: "NXQ4_H",
    41: "NXQ2_H",
    43: "NXQ2_E8",
    44: "NXQ_MIX",
}

_ST_DTYPE_MAP: dict[str, tuple[np.dtype[Any], int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "F64": (np.dtype("<f8"), 8),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I16": (np.dtype("<i2"), 2),
    "U16": (np.dtype("<u2"), 2),
    "I32": (np.dtype("<i4"), 4),
    "U32": (np.dtype("<u4"), 4),
    "I64": (np.dtype("<i8"), 8),
    "U64": (np.dtype("<u8"), 8),
    "BOOL": (np.dtype("<u1"), 1),
    "F8_E4M3": (np.dtype("<u1"), 1),
    "F8_E5M2": (np.dtype("<u1"), 1),
}

# ONNX TensorProto.DataType enum -> (name, bytes_per_elem, optional_numpy_dtype)
_ONNX_DTYPE_MAP: dict[int, tuple[str, int, Optional[np.dtype[Any]]]] = {
    1: ("F32", 4, np.dtype("<f4")),
    2: ("U8", 1, np.dtype("<u1")),
    3: ("I8", 1, np.dtype("<i1")),
    4: ("U16", 2, np.dtype("<u2")),
    5: ("I16", 2, np.dtype("<i2")),
    6: ("I32", 4, np.dtype("<i4")),
    7: ("I64", 8, np.dtype("<i8")),
    8: ("STRING", 0, None),
    9: ("BOOL", 1, np.dtype("<u1")),
    10: ("F16", 2, np.dtype("<f2")),
    11: ("F64", 8, np.dtype("<f8")),
    12: ("U32", 4, np.dtype("<u4")),
    13: ("U64", 8, np.dtype("<u8")),
    14: ("C64", 8, np.dtype("<c8")),
    15: ("C128", 16, np.dtype("<c16")),
    16: ("BF16", 2, np.dtype("<u2")),
    17: ("F8_E4M3FN", 1, np.dtype("<u1")),
    18: ("F8_E4M3FNUZ", 1, np.dtype("<u1")),
    19: ("F8_E5M2", 1, np.dtype("<u1")),
    20: ("F8_E5M2FNUZ", 1, np.dtype("<u1")),
    21: ("UINT4", 1, None),
    22: ("INT4", 1, None),
}

_GGML_QUANT_ID_TO_QTYPE: dict[int, int] = {
    int(GGMLType.Q2_0): _ffi.NEXUS_QTYPE_Q2_0,
    int(GGMLType.Q4_0): _ffi.NEXUS_QTYPE_Q4_0,
    int(GGMLType.Q8_0): _ffi.NEXUS_QTYPE_Q8_0,
    int(GGMLType.Q2_K): _ffi.NEXUS_QTYPE_Q2_K,
    int(GGMLType.Q3_K): _ffi.NEXUS_QTYPE_Q3_K,
    int(GGMLType.Q4_K): _ffi.NEXUS_QTYPE_Q4_K,
    int(GGMLType.Q5_K): _ffi.NEXUS_QTYPE_Q5_K,
    int(GGMLType.Q6_K): _ffi.NEXUS_QTYPE_Q6_K,
    int(GGMLType.IQ4_XS): _ffi.NEXUS_QTYPE_IQ4_XS,
    int(GGMLType.IQ4_NL): _ffi.NEXUS_QTYPE_IQ4_NL,
    int(GGMLType.IQ3_S): _ffi.NEXUS_QTYPE_IQ3_S,
    int(GGMLType.IQ2_S): _ffi.NEXUS_QTYPE_IQ2_S,
    int(GGMLType.IQ2_XXS): _ffi.NEXUS_QTYPE_IQ2_XXS,
    int(GGMLType.IQ2_XS): _ffi.NEXUS_QTYPE_IQ2_XS,
    int(GGMLType.IQ1_S): _ffi.NEXUS_QTYPE_IQ1_S,
    int(GGMLType.NXQ4_H): _ffi.NEXUS_QTYPE_NXQ4_H,
    int(GGMLType.NXQ2_H): _ffi.NEXUS_QTYPE_NXQ2_H,
    int(GGMLType.NXQ2_E8): _ffi.NEXUS_QTYPE_NXQ2_E8,
}

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|block|blocks|blk)\.(\d+)(?:\.|$)")
_EXPERT_IDX_RE = re.compile(r"(?:experts|exps)\.(\d+)(?:\.|$)")

# ---------------------------------------------------------------------------
# Universal Structural Model Family Taxonomy & Native F16/BF16 Routing
# ---------------------------------------------------------------------------
MODEL_FAMILIES: tuple[str, ...] = (
    "causal_hybrid_llm",
    "vision_language",
    "embedding_reranker",
    "diffusion_image_video",
    "audio_speech",
    "generic_tensor_graph",
)

_NEXUS_QTYPE_F32 = int(GGMLType.F32)  # 0
_NEXUS_QTYPE_F16 = int(_ffi.NEXUS_GGML_TYPE_F16)  # 1
_NEXUS_QTYPE_BF16 = int(_ffi.NEXUS_GGML_BF16)  # 30
_NEXUS_QTYPE_MXFP4 = 39  # OCP MXFP4 (E2M1 + UE8M0 block-32 scale, 17 B/block)
_NEXUS_QTYPE_I2_S = 45  # Ternary I2_S (128 elems / 36 B: 32 B packed 2-bit + 4 B FP32 scale)
_NEXUS_QTYPE_NVFP4 = 46  # NVFP4 (16 elems / 9 B: 8 B packed E2M1 + 1 B FP8 E4M3 scale)

_DIRECT_NATIVE_DTYPE_ALIASES: dict[str, tuple[str, int]] = {
    "F32": ("F32", _NEXUS_QTYPE_F32),
    "FP32": ("F32", _NEXUS_QTYPE_F32),
    "FLOAT32": ("F32", _NEXUS_QTYPE_F32),
    "TORCH.FLOAT32": ("F32", _NEXUS_QTYPE_F32),
    "NP.FLOAT32": ("F32", _NEXUS_QTYPE_F32),
    "FLOAT": ("F32", _NEXUS_QTYPE_F32),
    "F16": ("F16", _NEXUS_QTYPE_F16),
    "FP16": ("F16", _NEXUS_QTYPE_F16),
    "FLOAT16": ("F16", _NEXUS_QTYPE_F16),
    "TORCH.FLOAT16": ("F16", _NEXUS_QTYPE_F16),
    "NP.FLOAT16": ("F16", _NEXUS_QTYPE_F16),
    "HALF": ("F16", _NEXUS_QTYPE_F16),
    "BF16": ("BF16", _NEXUS_QTYPE_BF16),
    "BFLOAT16": ("BF16", _NEXUS_QTYPE_BF16),
    "TORCH.BFLOAT16": ("BF16", _NEXUS_QTYPE_BF16),
    "NP.BFLOAT16": ("BF16", _NEXUS_QTYPE_BF16),
    "MXFP4": ("MXFP4", _NEXUS_QTYPE_MXFP4),
    "OCP_MXFP4": ("MXFP4", _NEXUS_QTYPE_MXFP4),
    "E2M1": ("MXFP4", _NEXUS_QTYPE_MXFP4),
    "I2_S": ("I2_S", _NEXUS_QTYPE_I2_S),
    "TERNARY_I2_S": ("I2_S", _NEXUS_QTYPE_I2_S),
    "NVFP4": ("NVFP4", _NEXUS_QTYPE_NVFP4),
    "FP4_NV": ("NVFP4", _NEXUS_QTYPE_NVFP4),
    "E2M1_E4M3": ("NVFP4", _NEXUS_QTYPE_NVFP4),
}

_EXTENDED_QUANT_DTYPE_ALIASES: dict[str, str] = {
    "F8_E4M3": "F8_E4M3",
    "F8_E4M3FN": "F8_E4M3",
    "FLOAT8_E4M3FN": "F8_E4M3",
    "TORCH.FLOAT8_E4M3FN": "F8_E4M3",
    "F8_E5M2": "F8_E5M2",
    "FLOAT8_E5M2": "F8_E5M2",
    "TORCH.FLOAT8_E5M2": "F8_E5M2",
    "TQ2_0": "I2_S",
    "TQ1_0": "I2_S",
}

_GGML_ID_TO_NAME: dict[int, str] = {int(m.value): m.name for m in GGMLType}
_NAME_TO_GGML_ID: dict[str, int] = {m.name.upper(): int(m.value) for m in GGMLType}
_DIRECT_NATIVE_QTYPES: frozenset[int] = frozenset({_NEXUS_QTYPE_F16, _NEXUS_QTYPE_BF16})
_SAFETENSORS_NATIVE_QTYPES: frozenset[int] = frozenset(
    {_NEXUS_QTYPE_F32, _NEXUS_QTYPE_F16, _NEXUS_QTYPE_BF16}
)

# Purely structural, brand-free regexes for tensor/metadata classification.
_RE_TOK_EMBED = re.compile(
    r"(?:embed_tokens|tok_embeddings|token_embd|word_embeddings|(?:^|\.)wte(?:\.|$)|(?:^|\.)shared\.weight$)"
)
_RE_LM_HEAD = re.compile(r"(?:^|\.)(?:lm_head|output)(?:\.|$)")
_RE_ATTN_PROJ = re.compile(
    r"(?:q_proj|k_proj|v_proj|qkv_proj|attn_q|attn_k|attn_v|self_attn\.|attention\.self\.|"
    r"\.wq\.|\.wk\.|\.wv\.|\.wqkv\.|attn\.qkv|to_q\.|to_k\.|to_v\.)"
)
_RE_DENSE_FFN = re.compile(
    r"(?:gate_proj|up_proj|down_proj|ffn_gate|ffn_up|ffn_down|mlp\.w1|mlp\.w2|mlp\.w3|"
    r"feed_forward\.w1|mlp\.gate_up_proj|fc1\.|fc2\.)"
)
_RE_MOE = re.compile(
    r"(?:(?:^|\.)(?:experts|exps)(?:\.|$)|block_sparse_moe|ffn_gate_inp|"
    r"(?:^|\.)router(?:\.|$)|shared_experts?|moe_layer|mlp\.gate\.weight$)"
)
_RE_DELTANET_SSM = re.compile(
    r"(?:linear_attn|deltanet|in_proj_qkv|in_proj_a|in_proj_b|in_proj_z|"
    r"(?:^|\.)a_log(?:\.|$)|dt_bias|ssm_a|ssm_conv1d|ssm_dt|ssm_out|ssm_norm|"
    r"gated_delta|short_conv|recurrent_state)"
)
_RE_MLA = re.compile(
    r"(?:kv_a_proj|kv_b_proj|q_a_proj|q_b_proj|kv_a_layernorm|attn_kv_a|attn_kv_b|"
    r"kv_lora|q_lora|(?:^|\.)mla(?:\.|$))"
)
_RE_PLE = re.compile(
    r"(?:per_layer_model_proj|per_layer_input|per_layer_token_embd|per_layer_projection|"
    r"ple_proj|ple_embed|ple_gate|inp_gate)"
)
_RE_SWA = re.compile(
    r"(?:^|\.|_)(?:swa|sliding_window|sliding_attn|sliding_attention|local_attn)(?:\.|_|$)"
)
_RE_HC = re.compile(
    r"(?:^|\.|_)(?:hc_weight|hc_alpha|hc_beta|hc_pre|hc_post|hc_res|hc_norm|"
    r"attn_hc|ffn_hc|hyper_conn|hyper_connection|mhc)(?:\.|_|$)"
)
_RE_VISION_ENC = re.compile(
    r"(?:patch_embed|vision_tower|vision_model|vision_encoder|visual_encoder|"
    r"image_encoder|vision_blocks|image_embed|(?:^|\.)(?:visual|vit)(?:\.|$))"
)
_RE_VISION_PROJ = re.compile(
    r"(?:mm_projector|multi_modal_projector|multimodal_projector|patch_merger|"
    r"vision_projector|image_projector|visual_projection|modality_projection|"
    r"vision_aligner|(?:^|\.)(?:merger|connector)(?:\.|$))"
)
_RE_EMBED_HEAD = re.compile(
    r"(?:^|\.)(?:score|classifier|pre_classifier|pooler|cls_head|rerank_head|"
    r"reranker_head|seq_relationship|pooling_proj|embedding_head)(?:\.|$)"
)
_RE_DIFFUSION_UNET = re.compile(r"(?:down_blocks|up_blocks|mid_block)")
_RE_DIFFUSION_DIT = re.compile(r"(?:t_embedder|y_embedder|x_embedder|adaln|ada_ln|ada_norm)")
_RE_DIFFUSION_MMDIT = re.compile(
    r"(?:double_blocks|single_blocks|joint_blocks|img_in\.|txt_in\.|guidance_in\.)"
)
_RE_DIFFUSION_TIME = re.compile(
    r"(?:time_embed|time_embedding|timestep_embed|timestep_embedding|time_in\.|temb_proj|"
    r"noise_pred|patchify|unpatchify|temporal_transformer|video_embed|frame_embed)"
)
_RE_VAE = re.compile(r"(?:^|\.)vae\.(?:encoder|decoder)(?:\.|$)")
_RE_AUDIO_STRONG = re.compile(
    r"(?:(?:^|\.|_)(?:mel|fbank|spectrogram|log_mel|acoustic|speech|audio|vocoder|"
    r"waveform|stft|ctc_head|mel_proj)(?:\.|_|$)|conv_pos|pos_conv_embed|"
    r"feature_extractor|feature_projection|conv_subsampling|subsampling\.conv|"
    r"audio_tower|audio_encoder|speech_encoder|acoustic_model)"
)
_RE_ENCODER_LAYER = re.compile(r"(?:^|\.)encoder\.(?:layer|layers|block|blocks)\.")
_RE_DECODER_LAYER = re.compile(r"(?:^|\.)decoder\.(?:layer|layers|block|blocks)\.")
_RE_CONV_NAME = re.compile(r"(?:^|\.|_)(?:conv|conv1d|conv2d|conv3d|conv_in|conv_out)(?:\d*|_|\.)")
_RE_LINEAR_MLP = re.compile(r"(?:^|\.|_)(?:fc|linear|dense|mlp|net)(?:\d*|_|\.)")


def normalize_native_dtype(dtype_or_qtype: Any) -> tuple[str, Optional[int]]:
    """Normalize a dtype string, numpy dtype, torch dtype, or GGML qtype int.

    Returns `(canonical_name, qtype_id_or_none)`. Preserves `F16` (`qtype=1`) and
    `BF16` (`qtype=30`) without any FP32 upcast.
    """
    if isinstance(dtype_or_qtype, bool):
        return "UNKNOWN", None
    if isinstance(dtype_or_qtype, int):
        if dtype_or_qtype == _NEXUS_QTYPE_F16:
            return "F16", _NEXUS_QTYPE_F16
        if dtype_or_qtype == _NEXUS_QTYPE_BF16:
            return "BF16", _NEXUS_QTYPE_BF16
        if dtype_or_qtype == _NEXUS_QTYPE_F32:
            return "F32", _NEXUS_QTYPE_F32
        if dtype_or_qtype == _NEXUS_QTYPE_MXFP4:
            return "MXFP4", _NEXUS_QTYPE_MXFP4
        if dtype_or_qtype == _NEXUS_QTYPE_I2_S:
            return "I2_S", _NEXUS_QTYPE_I2_S
        if dtype_or_qtype == _NEXUS_QTYPE_NVFP4:
            return "NVFP4", _NEXUS_QTYPE_NVFP4
        nm = _GGML_ID_TO_NAME.get(dtype_or_qtype)
        if nm is not None:
            return nm.upper(), int(dtype_or_qtype)
        return f"QTYPE_{dtype_or_qtype}", int(dtype_or_qtype)

    if isinstance(dtype_or_qtype, np.dtype):
        raw = str(dtype_or_qtype.name).strip().upper()
    else:
        raw = str(dtype_or_qtype).strip().upper()

    if raw in _DIRECT_NATIVE_DTYPE_ALIASES:
        return _DIRECT_NATIVE_DTYPE_ALIASES[raw]
    if raw in _EXTENDED_QUANT_DTYPE_ALIASES:
        return _EXTENDED_QUANT_DTYPE_ALIASES[raw], None
    if raw.startswith("<") or raw.startswith(">") or raw.startswith("="):
        stripped = raw[1:]
        np_aliases = {"F2": ("F16", _NEXUS_QTYPE_F16), "F4": ("F32", _NEXUS_QTYPE_F32)}
        if stripped in np_aliases:
            return np_aliases[stripped]
    if raw in _NAME_TO_GGML_ID:
        return raw, _NAME_TO_GGML_ID[raw]
    return raw or "UNKNOWN", None


def resolve_native_qtype(dtype_or_qtype: Any) -> Optional[int]:
    """Return the native runtime qtype id (`1` for F16, `30` for BF16, `0` for F32, ...)."""
    _name, qt = normalize_native_dtype(dtype_or_qtype)
    return qt


def is_direct_native_dtype(dtype_or_qtype: Any) -> bool:
    """True when `F16` (`qtype=1`) or `BF16` (`qtype=30`) routes directly with no FP32 upcast."""
    qt = resolve_native_qtype(dtype_or_qtype)
    return qt in _DIRECT_NATIVE_QTYPES


def _extract_dtype_counts(obj: Any) -> tuple[dict[str, int], dict[str, int]]:
    counts: Counter[str] = Counter()
    byte_map: Counter[str] = Counter()

    def _add(dt_val: Any, nbytes: int = 0) -> None:
        canon, _qt = normalize_native_dtype(dt_val)
        if canon and canon != "UNKNOWN":
            counts[canon] += 1
            if nbytes > 0:
                byte_map[canon] += int(nbytes)

    if isinstance(obj, ModelManifest):
        for k, v in (obj.quant_summary or {}).items():
            canon, _qt = normalize_native_dtype(k)
            if isinstance(v, Mapping):
                counts[canon] += int(v.get("tensors", 0))
                byte_map[canon] += int(v.get("bytes", 0))
            elif isinstance(v, int):
                counts[canon] += int(v)
        return dict(counts), dict(byte_map)

    if isinstance(obj, UniversalLazyReader):
        for tm in obj._tensors.values():
            _add(tm.dtype, tm.nbytes)
        return dict(counts), dict(byte_map)

    if isinstance(obj, Mapping):
        if "quant_summary" in obj and isinstance(obj["quant_summary"], Mapping):
            for k, v in obj["quant_summary"].items():
                canon, _qt = normalize_native_dtype(k)
                if isinstance(v, Mapping):
                    counts[canon] += int(v.get("tensors", 0))
                    byte_map[canon] += int(v.get("bytes", 0))
                elif isinstance(v, int):
                    counts[canon] += int(v)
        if "dtype" in obj and not isinstance(obj["dtype"], Mapping):
            _add(obj["dtype"])
        if "dtypes" in obj and isinstance(obj["dtypes"], (list, tuple, set)):
            for d in obj["dtypes"]:
                _add(d)
        if "tensors" in obj and isinstance(obj["tensors"], Mapping):
            c2, b2 = _extract_dtype_counts(obj["tensors"])
            for k, v in c2.items():
                counts[k] += v
            for k, v in b2.items():
                byte_map[k] += v
        for k, v in obj.items():
            if k in ("quant_summary", "metadata", "config", "tensors", "dtypes"):
                continue
            if isinstance(v, TensorMeta):
                _add(v.dtype, v.nbytes)
            elif isinstance(v, Mapping) and "dtype" in v:
                nb = 0
                if "nbytes" in v:
                    nb = int(v["nbytes"] or 0)
                elif isinstance(v.get("data_offsets"), (list, tuple)) and len(v["data_offsets"]) == 2:
                    nb = max(0, int(v["data_offsets"][1]) - int(v["data_offsets"][0]))
                _add(v["dtype"], nb)
            elif isinstance(v, tuple) and len(v) >= 2 and isinstance(v[0], str):
                canon, qt = normalize_native_dtype(v[0])
                if qt is not None or canon in _ST_DTYPE_MAP:
                    nb = len(v[2]) if len(v) >= 3 and isinstance(v[2], (bytes, bytearray)) else 0
                    _add(v[0], nb)
            elif hasattr(v, "dtype") and hasattr(v, "shape"):
                nb = int(getattr(v, "nbytes", 0) or 0)
                _add(v.dtype, nb)
    return dict(counts), dict(byte_map)


def assess_safetensors_direct_stream(source: Any) -> dict[str, Any]:
    """Evaluate zero-upcast direct native routing eligibility for `.safetensors` tensors.

    `F16` (`qtype=1`) routes natively to CPU (`MR=8` AVX2) and GPU (`Part46`
    `vload_half4`); `BF16` (`qtype=30`) routes natively with zero FP32 upcast.
    """
    fmt = ""
    if isinstance(source, ModelManifest):
        fmt = str(source.format).lower()
    elif isinstance(source, UniversalLazyReader):
        fmt = str(source.format).lower()
    elif isinstance(source, Mapping):
        fmt = str(source.get("format", "")).lower()

    counts, byte_map = _extract_dtype_counts(source)
    qtypes_set: set[int] = set()
    unsupported: list[str] = []
    for dt_name in counts:
        canon, qt = normalize_native_dtype(dt_name)
        if qt in _SAFETENSORS_NATIVE_QTYPES:
            qtypes_set.add(int(qt))
        elif canon not in ("ZIP_STORAGE", "STORAGE", "UNKNOWN"):
            unsupported.append(canon)

    has_f16 = _NEXUS_QTYPE_F16 in qtypes_set
    has_bf16 = _NEXUS_QTYPE_BF16 in qtypes_set
    has_f32 = _NEXUS_QTYPE_F32 in qtypes_set
    fmt_ok = fmt in ("", "safetensors", "safetensors_sharded", "hf_dir")
    eligible = bool(fmt_ok and qtypes_set and not unsupported)

    if not eligible:
        route = "ineligible"
        cpu_hint = "none"
        gpu_hint = "none"
    elif has_f16 and has_bf16:
        route = "native_mixed_f16_bf16_direct"
        cpu_hint = "mr8_avx2_f16_and_bf16"
        gpu_hint = "part46_vload_half4_and_bf16"
    elif has_f16:
        route = "native_f16_direct"
        cpu_hint = "mr8_avx2_f16"
        gpu_hint = "part46_vload_half4"
    elif has_bf16:
        route = "native_bf16_direct"
        cpu_hint = "avx2_bf16"
        gpu_hint = "bf16_native"
    else:
        route = "native_f32_direct"
        cpu_hint = "avx2_f32"
        gpu_hint = "f32_native"

    return {
        "eligible": eligible,
        "native_route": route,
        "upcast_fp32": False,
        "qtypes": sorted(qtypes_set),
        "has_f16": has_f16,
        "has_bf16": has_bf16,
        "has_f32": has_f32,
        "cpu_kernel_hint": cpu_hint,
        "gpu_kernel_hint": gpu_hint,
        "dtype_bytes": {k: int(byte_map.get(k, 0)) for k in sorted(counts)},
        "unsupported_dtypes": sorted(set(unsupported)),
    }


def _collect_classification_inputs(
    metadata_or_tensors: Any,
) -> tuple[dict[str, Any], list[str], dict[str, tuple[int, ...]], str, dict[str, int]]:
    meta: dict[str, Any] = {}
    tensor_names: list[str] = []
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    fmt = ""
    dtype_counts, _byte_map = _extract_dtype_counts(metadata_or_tensors)

    def _merge_meta(src: Mapping[str, Any]) -> None:
        for k, v in src.items():
            kl = str(k).lower()
            if kl in ("metadata", "config", "text_config") and isinstance(v, Mapping):
                _merge_meta(v)
            elif kl in ("vision_config", "visual_config", "audio_config") and isinstance(v, Mapping):
                meta[kl] = True
                for sk, sv in v.items():
                    meta.setdefault(f"{kl}.{str(sk).lower()}", sv)
            else:
                meta[kl] = v

    def _record_tensor(name: str, val: Any) -> None:
        nl = str(name).lower()
        tensor_names.append(nl)
        if isinstance(val, TensorMeta):
            tensor_shapes[nl] = tuple(int(x) for x in val.shape)
        elif isinstance(val, Mapping):
            shp = val.get("shape") or val.get("dims")
            if isinstance(shp, (list, tuple)) and all(isinstance(x, (int, np.integer)) for x in shp):
                tensor_shapes[nl] = tuple(int(x) for x in shp)
        elif isinstance(val, (list, tuple)):
            if val and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in val):
                tensor_shapes[nl] = tuple(int(x) for x in val)
            elif len(val) >= 2 and isinstance(val[0], str) and isinstance(val[1], (list, tuple)):
                if all(isinstance(x, (int, np.integer)) for x in val[1]):
                    tensor_shapes[nl] = tuple(int(x) for x in val[1])
        elif hasattr(val, "shape"):
            try:
                tensor_shapes[nl] = tuple(int(x) for x in val.shape)
            except Exception:
                pass

    if isinstance(metadata_or_tensors, ModelManifest):
        fmt = str(metadata_or_tensors.format).lower()
        _merge_meta(metadata_or_tensors.metadata or {})
        meta.setdefault("architecture", metadata_or_tensors.architecture)
        meta.setdefault("num_layers", metadata_or_tensors.num_layers)
        meta.setdefault("hidden_dim", metadata_or_tensors.hidden_dim)
        meta.setdefault("inter_dim", metadata_or_tensors.inter_dim)
        meta.setdefault("vocab_size", metadata_or_tensors.vocab_size)
        meta.setdefault("num_heads", metadata_or_tensors.num_heads)
        meta.setdefault("num_kv_heads", metadata_or_tensors.num_kv_heads)
        meta.setdefault("head_dim", metadata_or_tensors.head_dim)
        meta.setdefault("num_experts", metadata_or_tensors.num_experts)
        meta.setdefault("top_k_experts", metadata_or_tensors.top_k_experts)
        return meta, tensor_names, tensor_shapes, fmt, dtype_counts

    if isinstance(metadata_or_tensors, UniversalLazyReader):
        m = metadata_or_tensors.manifest
        fmt = str(m.format).lower()
        _merge_meta(m.metadata or {})
        meta.setdefault("architecture", m.architecture)
        meta.setdefault("num_layers", m.num_layers)
        meta.setdefault("hidden_dim", m.hidden_dim)
        meta.setdefault("num_heads", m.num_heads)
        meta.setdefault("num_kv_heads", m.num_kv_heads)
        meta.setdefault("head_dim", m.head_dim)
        meta.setdefault("num_experts", m.num_experts)
        meta.setdefault("top_k_experts", m.top_k_experts)
        for nm, tm in metadata_or_tensors._tensors.items():
            _record_tensor(nm, tm)
        return meta, tensor_names, tensor_shapes, fmt, dtype_counts

    if isinstance(metadata_or_tensors, Mapping):
        if isinstance(metadata_or_tensors.get("manifest"), ModelManifest):
            mm = metadata_or_tensors["manifest"]
            fmt = str(mm.format).lower()
            _merge_meta(mm.metadata or {})
            meta.setdefault("architecture", mm.architecture)
            meta.setdefault("num_layers", mm.num_layers)
            meta.setdefault("hidden_dim", mm.hidden_dim)
            meta.setdefault("num_heads", mm.num_heads)
            meta.setdefault("num_kv_heads", mm.num_kv_heads)
            meta.setdefault("head_dim", mm.head_dim)
            meta.setdefault("num_experts", mm.num_experts)
            meta.setdefault("top_k_experts", mm.top_k_experts)

        if "format" in metadata_or_tensors and isinstance(metadata_or_tensors["format"], str):
            fmt = metadata_or_tensors["format"].lower()

        # Check explicit nested containers first.
        for meta_key in ("metadata", "config"):
            sub = metadata_or_tensors.get(meta_key)
            if isinstance(sub, Mapping):
                _merge_meta(sub)
        for t_key in ("tensors", "state_dict", "weight_map", "initializers"):
            sub = metadata_or_tensors.get(t_key)
            if isinstance(sub, Mapping):
                for nm, val in sub.items():
                    _record_tensor(str(nm), val)
            elif isinstance(sub, (list, tuple, set)):
                for item in sub:
                    if isinstance(item, str):
                        _record_tensor(item, None)
        tn_list = metadata_or_tensors.get("tensor_names")
        if isinstance(tn_list, (list, tuple, set)):
            for item in tn_list:
                if isinstance(item, str):
                    _record_tensor(item, None)

        reserved = {
            "manifest", "metadata", "config", "tensors", "tensor_names",
            "state_dict", "weight_map", "initializers", "quant_summary", "dtypes",
        }
        known_meta_prefixes = (
            "general.", "tokenizer.", "split.", "vision_config", "visual_config",
            "audio_config", "text_config", "num_", "n_", "hidden_", "intermediate_",
            "head_dim", "vocab_size", "tie_word_", "sliding_", "rope_", "rms_",
            "pooling", "is_embedding", "normalize_embeddings", "sentence_embedding",
            "problem_type", "id2label", "label2id", "classifier_", "sampling_rate",
            "sample_rate", "hop_length", "mel_bins", "acoustic_", "in_channels",
            "out_channels", "block_out_channels", "down_block_types", "up_block_types",
            "cross_attention_dim", "guidance_embeds", "guidance_scale", "axes_dims_rope", "pooled_projection_dim",
            "joint_attention_dim", "temporal_compression", "patch_size", "spatial_merge",
            "image_token", "mm_vision", "mm_projector", "kv_lora", "q_lora", "qk_rope",
            "qk_nope", "v_head_dim", "hc_rate", "hc_streams", "mhc_rate", "hyper_conn", "expansion_rate",
            "linear_attention", "linear_conv", "state_size", "ssm_cfg", "deltanet",
            "layer_types", "architectures", "architecture", "model_type", "task",
            "pipeline_tag", "format", "ir_version", "producer_", "opsets", "node_count",
            "inputs", "outputs", "is_zip", "has_data_pkl", "max_source_positions",
            "max_position_embeddings", "encoder_layers", "decoder_layers", "d_model",
            "ple_dim", "swa_layers", "ffn_dim", "top_k", "scheduler", "diffusion_steps",
        )
        for k, v in metadata_or_tensors.items():
            kl = str(k).lower()
            if kl in reserved:
                continue
            looks_like_tensor = (
                isinstance(v, TensorMeta)
                or (isinstance(v, Mapping) and ("shape" in v or "dtype" in v or "data_offsets" in v))
                or (hasattr(v, "shape") and hasattr(v, "dtype"))
                or (
                    isinstance(v, tuple)
                    and (
                        (len(v) >= 2 and isinstance(v[0], str) and isinstance(v[1], (list, tuple)))
                        or (
                            "." in kl
                            and (
                                kl.endswith((".weight", ".bias", ".scale"))
                                or not any(kl.startswith(p) for p in known_meta_prefixes)
                            )
                            and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in v)
                        )
                    )
                )
            )
            if looks_like_tensor:
                _record_tensor(str(k), v)
            elif any(kl.startswith(p) for p in known_meta_prefixes):
                if kl in ("vision_config", "visual_config", "audio_config") and isinstance(v, Mapping):
                    meta[kl] = True
                    for sk, sv in v.items():
                        meta.setdefault(f"{kl}.{str(sk).lower()}", sv)
                elif kl == "text_config" and isinstance(v, Mapping):
                    _merge_meta(v)
                else:
                    meta[kl] = v
            elif isinstance(v, (list, tuple)) and v and all(
                isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in v
            ):
                _record_tensor(str(k), v)
            else:
                meta[kl] = v
        return meta, tensor_names, tensor_shapes, fmt, dtype_counts

    if isinstance(metadata_or_tensors, (list, tuple, set)):
        for item in metadata_or_tensors:
            if isinstance(item, str):
                _record_tensor(item, None)
        return meta, tensor_names, tensor_shapes, fmt, dtype_counts

    raise TypeError(
        f"classify_model_family expects mapping, sequence of tensor names, ModelManifest, "
        f"or UniversalLazyReader; got {type(metadata_or_tensors).__name__}"
    )


def _meta_int(meta: Mapping[str, Any], *keys: str) -> int:
    for k in keys:
        if k in meta:
            v = meta[k]
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                return int(v)
    return 0


def _meta_bool(meta: Mapping[str, Any], key: str) -> Optional[bool]:
    if key in meta and isinstance(meta[key], bool):
        return meta[key]
    return None


def classify_model_family(metadata_or_tensors: Any) -> dict[str, Any]:
    """Classify a checkpoint into one of 6 brand-free universal structural families.

    Accepts a `ModelManifest`, `UniversalLazyReader`, metadata/config mapping,
    tensor-name->shape/metadata mapping, combined `{"metadata": ..., "tensors": ...}`,
    or sequence of tensor names. Returns:
    `{"family", "subfeatures", "recommended_route", "confidence", "evidence", "dtype_summary"}`.
    """
    meta, tensor_names, tensor_shapes, fmt, dtype_counts = _collect_classification_inputs(
        metadata_or_tensors
    )
    has_tensors = len(tensor_names) > 0

    # Collect lower-cased structural architecture/task hints (zero brand matching).
    arch_parts: list[str] = []
    for k in ("architecture", "model_type", "general.architecture", "task", "pipeline_tag"):
        v = meta.get(k)
        if isinstance(v, str) and v:
            arch_parts.append(v.lower())
    archs_list = meta.get("architectures")
    if isinstance(archs_list, (list, tuple)):
        arch_parts.extend(str(x).lower() for x in archs_list if isinstance(x, str))
    arch_text = " ".join(arch_parts)

    # Check dtype summary (native F16 qtype=1 and BF16 qtype=30 direct routing).
    norm_dtypes: set[str] = set()
    for dk in dtype_counts:
        canon, _qt = normalize_native_dtype(dk)
        if canon and canon != "UNKNOWN":
            norm_dtypes.add(canon)
    has_f16 = "F16" in norm_dtypes
    has_bf16 = "BF16" in norm_dtypes
    has_quant = any(
        d.startswith("Q") or d.startswith("IQ") or d.startswith("NXQ") or d.startswith("F8")
        for d in norm_dtypes
    )
    direct_native_dtypes = [d for d in ("F16", "BF16") if d in norm_dtypes]

    # Pre-scan tensor names once.
    tok_embed_hits = [n for n in tensor_names if _RE_TOK_EMBED.search(n)]
    lm_head_hits = [n for n in tensor_names if _RE_LM_HEAD.search(n)]
    attn_hits = [n for n in tensor_names if _RE_ATTN_PROJ.search(n)]
    ffn_hits = [n for n in tensor_names if _RE_DENSE_FFN.search(n)]
    moe_hits = [n for n in tensor_names if _RE_MOE.search(n)]
    ssm_hits = [n for n in tensor_names if _RE_DELTANET_SSM.search(n)]
    mla_hits = [n for n in tensor_names if _RE_MLA.search(n)]
    ple_hits = [n for n in tensor_names if _RE_PLE.search(n)]
    swa_hits = [n for n in tensor_names if _RE_SWA.search(n)]
    hc_hits = [n for n in tensor_names if _RE_HC.search(n)]
    vis_enc_hits = [n for n in tensor_names if _RE_VISION_ENC.search(n)]
    vis_proj_hits = [n for n in tensor_names if _RE_VISION_PROJ.search(n)]
    embed_head_hits = [n for n in tensor_names if _RE_EMBED_HEAD.search(n)]
    diff_unet_hits = [n for n in tensor_names if _RE_DIFFUSION_UNET.search(n)]
    diff_dit_hits = [n for n in tensor_names if _RE_DIFFUSION_DIT.search(n)]
    diff_mmdit_hits = [n for n in tensor_names if _RE_DIFFUSION_MMDIT.search(n)]
    diff_time_hits = [n for n in tensor_names if _RE_DIFFUSION_TIME.search(n)]
    vae_hits = [n for n in tensor_names if _RE_VAE.search(n)]
    audio_hits = [n for n in tensor_names if _RE_AUDIO_STRONG.search(n)]
    enc_layer_hits = [n for n in tensor_names if _RE_ENCODER_LAYER.search(n)]
    dec_layer_hits = [n for n in tensor_names if _RE_DECODER_LAYER.search(n)]
    non_ssm_conv_hits = [
        n
        for n in tensor_names
        if _RE_CONV_NAME.search(n)
        and not _RE_DELTANET_SSM.search(n)
        and not _RE_VISION_ENC.search(n)
        and not _RE_DIFFUSION_UNET.search(n)
        and not _RE_VAE.search(n)
    ]
    any_conv_hits = [n for n in tensor_names if _RE_CONV_NAME.search(n)]
    conv1d_shape_hits = [
        n
        for n in non_ssm_conv_hits
        if len(tensor_shapes.get(n, ())) == 3
    ]
    conv_spatial_hits = [
        n
        for n in any_conv_hits
        if len(tensor_shapes.get(n, ())) in (4, 5)
    ]
    linear_mlp_hits = [n for n in tensor_names if _RE_LINEAR_MLP.search(n)]

    # Extract geometry/metadata cues.
    num_heads = _meta_int(meta, "num_attention_heads", "n_head", "num_heads")
    num_kv_heads = _meta_int(meta, "num_key_value_heads", "num_kv_heads")
    if num_heads == 0 or num_kv_heads == 0:
        for k, v in meta.items():
            if k.endswith(".attention.head_count") and isinstance(v, int):
                num_heads = num_heads or v
            elif k.endswith(".attention.head_count_kv") and isinstance(v, int):
                num_kv_heads = num_kv_heads or v
    head_dim = _meta_int(meta, "head_dim")
    num_layers = _meta_int(meta, "num_hidden_layers", "n_layer", "num_layers")
    if num_layers == 0:
        for k, v in meta.items():
            if k.endswith(".block_count") and isinstance(v, int):
                num_layers = v
                break
    num_experts = _meta_int(meta, "num_local_experts", "num_experts", "n_routed_experts")
    if num_experts == 0:
        for k, v in meta.items():
            if k.endswith(".expert_count") and isinstance(v, int):
                num_experts = v
                break
    top_k_experts = _meta_int(meta, "num_experts_per_tok", "top_k", "num_selected_experts", "top_k_experts")
    vocab_size = _meta_int(meta, "vocab_size")
    hidden_dim = _meta_int(meta, "hidden_size", "n_embd", "d_model", "hidden_dim")
    tie_emb = _meta_bool(meta, "tie_word_embeddings")

    # Infer attention grouping from tensor shapes when metadata is absent.
    q_rows = 0
    k_rows = 0
    for nm, shp in tensor_shapes.items():
        if len(shp) == 2:
            if q_rows == 0 and any(t in nm for t in ("q_proj", "attn_q", ".wq.")):
                q_rows = int(shp[0])
            elif k_rows == 0 and any(t in nm for t in ("k_proj", "attn_k", ".wk.")):
                k_rows = int(shp[0])

    # Layer-type metadata flags (SWA / DeltaNet-SSM).
    layer_types = meta.get("layer_types")
    lt_set = {str(x).lower() for x in layer_types} if isinstance(layer_types, (list, tuple)) else set()

    has_meta_swa = bool(
        meta.get("sliding_window")
        or meta.get("attention_sliding_window")
        or meta.get("swa_layers")
        or any("sliding" in lt for lt in lt_set)
    )
    has_meta_ple = bool(
        meta.get("hidden_size_per_layer_input")
        or meta.get("per_layer_input")
        or meta.get("ple_dim")
    )
    has_meta_ssm = bool(
        meta.get("linear_attention")
        or meta.get("ssm_cfg")
        or meta.get("deltanet")
        or meta.get("state_size")
        or meta.get("linear_conv_kernel_dim")
        or any(("linear" in lt or "ssm" in lt) for lt in lt_set)
        or any(t in arch_text for t in ("deltanet", "ssm", "linear_attn"))
    )
    has_meta_mla = bool(
        meta.get("kv_lora_rank")
        or meta.get("q_lora_rank")
        or meta.get("qk_rope_head_dim")
        or meta.get("qk_nope_head_dim")
        or meta.get("v_head_dim")
        or "mla" in arch_text
    )
    has_meta_hc = bool(
        meta.get("hc_rate")
        or meta.get("num_hc_streams")
        or meta.get("hyper_connections")
        or meta.get("mhc")
        or meta.get("expansion_rate")
    )
    has_meta_moe = bool(
        num_experts > 1
        or top_k_experts > 0
        or "moe" in arch_text
        or "mixture_of_experts" in arch_text
    )

    llm_subfeatures: set[str] = set()
    if num_heads > 0 and num_kv_heads > 0:
        if num_kv_heads == 1 and num_heads > 1:
            llm_subfeatures.add("mqa")
        elif num_heads > num_kv_heads:
            llm_subfeatures.add("gqa")
        else:
            llm_subfeatures.add("mha")
    elif q_rows > 0 and k_rows > 0:
        if q_rows == k_rows:
            llm_subfeatures.add("mha")
        elif head_dim > 0 and k_rows == head_dim:
            llm_subfeatures.add("mqa")
        else:
            llm_subfeatures.add("gqa")
    if swa_hits or has_meta_swa:
        llm_subfeatures.add("swa")
    if ple_hits or has_meta_ple:
        llm_subfeatures.add("ple")
    if ssm_hits or has_meta_ssm:
        llm_subfeatures.add("deltanet_ssm")
    if moe_hits or has_meta_moe:
        llm_subfeatures.add("moe")
    if mla_hits or has_meta_mla:
        llm_subfeatures.add("mla")
    if hc_hits or has_meta_hc:
        llm_subfeatures.add("hc")
    if ffn_hits and "moe" not in llm_subfeatures:
        llm_subfeatures.add("dense_ffn")
    if tie_emb is True:
        llm_subfeatures.add("tied_embeddings")

    has_hybrid_llm_feature = bool(
        {"swa", "ple", "deltanet_ssm", "moe", "mla", "hc"} & llm_subfeatures
    )

    # Family-specific metadata markers.
    has_meta_vision = bool(
        meta.get("vision_config")
        or meta.get("visual_config")
        or meta.get("image_token_id") is not None
        or meta.get("image_token_index") is not None
        or meta.get("vision_start_token_id") is not None
        or meta.get("spatial_merge_size")
        or meta.get("mm_vision_tower")
        or meta.get("mm_projector_type")
        or any(t in arch_text for t in ("vision_language", "multimodal", "vlm", "conditionalgeneration"))
    )
    has_meta_diff = bool(
        meta.get("num_train_timesteps")
        or meta.get("sample_size")
        or meta.get("guidance_embeds") is not None
        or meta.get("axes_dims_rope")
        or meta.get("num_single_layers")
        or meta.get("num_double_layers")
        or meta.get("pooled_projection_dim")
        or meta.get("joint_attention_dim")
        or meta.get("temporal_compression_ratio")
        or (
            meta.get("in_channels") is not None
            and meta.get("out_channels") is not None
            and (
                meta.get("block_out_channels")
                or meta.get("down_block_types")
                or meta.get("up_block_types")
                or meta.get("cross_attention_dim")
            )
        )
        or any(t in arch_text for t in ("diffusion", "unet", "mmdit", "flow_matching"))
        or re.search(r"(?:^|[^a-z])dit(?:$|[^a-z])", arch_text) is not None
    )
    has_meta_audio = bool(
        meta.get("audio_config")
        or meta.get("num_mel_bins")
        or meta.get("n_mels")
        or meta.get("mel_bins")
        or meta.get("fbank_dim")
        or meta.get("acoustic_dim")
        or meta.get("sampling_rate")
        or meta.get("sample_rate")
        or meta.get("hop_length")
        or meta.get("n_fft")
        or meta.get("num_speech_tokens")
        or (meta.get("max_source_positions") and meta.get("encoder_layers") and meta.get("decoder_layers"))
        or any(t in arch_text for t in ("audio", "speech", "acoustic", "asr", "tts", "vocoder", "spectrogram"))
    )
    has_meta_embed = bool(
        meta.get("pooling")
        or meta.get("pooling_mode")
        or meta.get("pooling_type")
        or meta.get("pooling_head")
        or meta.get("is_embedding") is True
        or meta.get("sentence_embedding") is True
        or meta.get("normalize_embeddings") is True
        or meta.get("classifier_dropout") is not None
        or meta.get("problem_type")
        or meta.get("bi_encoder") is True
        or meta.get("cross_encoder") is True
        or meta.get("reranker") is True
        or (meta.get("num_labels") and not lm_head_hits)
        or any(
            t in arch_text
            for t in (
                "embedding", "reranker", "rerank", "sequenceclassification",
                "forclassification", "biencoder", "crossencoder", "bi_encoder",
                "cross_encoder", "maskedlm", "encoderonly", "retrieval",
                "sentencetransformer", "feature-extraction", "text-classification",
            )
        )
    )
    has_explicit_causal_arch = any(
        t in arch_text
        for t in ("causallm", "for_causal_lm", "causal_lm", "causal_hybrid_llm", "causal")
    )

    evidence: list[str] = []
    subfeatures: set[str] = set()
    family = "generic_tensor_graph"
    confidence = 0.55

    # 1. Diffusion (UNet / DiT / MMDiT) — checked before VLM/LLM because DiT has patch_embed & attention.
    diff_signal = bool(
        diff_unet_hits or diff_dit_hits or diff_mmdit_hits or diff_time_hits or vae_hits or has_meta_diff
    )
    if diff_signal and not (vis_proj_hits and not (diff_unet_hits or diff_mmdit_hits or diff_time_hits or has_meta_diff)):
        family = "diffusion_image_video"
        if diff_unet_hits or "unet" in arch_text or meta.get("block_out_channels") or meta.get("down_block_types"):
            subfeatures.add("unet")
            evidence.append("unet_blocks")
        if diff_mmdit_hits or meta.get("num_double_layers") or meta.get("num_single_layers") or "mmdit" in arch_text:
            subfeatures.add("mmdit")
            evidence.append("mmdit_joint_blocks")
        if diff_dit_hits or re.search(r"(?:^|[^a-z])dit(?:$|[^a-z])", arch_text):
            subfeatures.add("dit")
            evidence.append("dit_adaln_embedder")
        if any("adaln" in n or "ada_ln" in n or "ada_norm" in n for n in diff_dit_hits):
            subfeatures.add("adaln")
        if diff_time_hits or meta.get("num_train_timesteps") or any("t_embedder" in n for n in diff_dit_hits):
            subfeatures.add("time_conditioning")
            evidence.append("time_conditioning")
        if any("guidance" in n for n in tensor_names) or meta.get("guidance_embeds") is not None:
            subfeatures.add("guidance_embed")
        if any(("temporal" in n or "video_embed" in n or "frame_embed" in n) for n in tensor_names) or meta.get("temporal_compression_ratio"):
            subfeatures.add("video_temporal")
            evidence.append("temporal_video_layers")
        if vae_hits:
            subfeatures.add("vae_autoencoder")
            evidence.append("vae_encoder_decoder")
        if conv_spatial_hits:
            subfeatures.add("conv2d_3d")
        if attn_hits or meta.get("cross_attention_dim"):
            subfeatures.add("cross_attention")
        confidence = min(0.97, 0.76 + 0.06 * len(evidence))

    # 2. Vision-Language (VLM): vision encoder + spatial/linear projector (or multimodal config).
    elif (
        (vis_enc_hits and vis_proj_hits)
        or (vis_enc_hits and (lm_head_hits or tok_embed_hits or has_meta_vision))
        or (vis_proj_hits and (lm_head_hits or attn_hits or has_meta_vision))
        or has_meta_vision
    ):
        family = "vision_language"
        if vis_enc_hits or meta.get("vision_config") or meta.get("visual_config"):
            subfeatures.add("vision_encoder")
            evidence.append("vision_encoder")
        if any("patch_embed" in n for n in vis_enc_hits) or meta.get("patch_size"):
            subfeatures.add("patch_embed")
            evidence.append("patch_embed")
        if any("merger" in n for n in vis_proj_hits) or meta.get("spatial_merge_size"):
            subfeatures.add("spatial_merger")
            evidence.append("spatial_merger")
        if any(("mm_projector" in n or "multi_modal_projector" in n or "multimodal_projector" in n or "vision_projector" in n) for n in vis_proj_hits) or meta.get("mm_projector_type"):
            subfeatures.add("mm_projector")
            evidence.append("mm_projector")
        elif vis_proj_hits:
            subfeatures.add("vision_projector")
            evidence.append("vision_projector")
        if lm_head_hits or tok_embed_hits or attn_hits or meta.get("num_hidden_layers"):
            subfeatures.add("multimodal_backbone")
            subfeatures.update(llm_subfeatures)
        confidence = min(0.97, 0.78 + 0.05 * len(evidence))

    # 3. Audio / Speech: Conv1d + Encoder-Decoder ASR/TTS or acoustic/mel/speech cues (excluding SSM conv1d).
    elif (
        audio_hits
        or has_meta_audio
        or (enc_layer_hits and dec_layer_hits and (non_ssm_conv_hits or conv1d_shape_hits))
    ):
        family = "audio_speech"
        if audio_hits:
            evidence.append("audio_acoustic_tensors")
        if has_meta_audio:
            evidence.append("audio_metadata")
        if non_ssm_conv_hits or conv1d_shape_hits:
            subfeatures.add("conv1d_frontend")
            evidence.append("conv1d_frontend")
        if any(("mel" in n or "fbank" in n or "spectrogram" in n) for n in audio_hits) or meta.get("num_mel_bins") or meta.get("n_mels") or meta.get("mel_bins"):
            subfeatures.add("mel_spectrogram")
        if any("conv_pos" in n or "pos_conv_embed" in n for n in audio_hits):
            subfeatures.add("conv_pos_embed")
        if any("feature_extractor" in n or "feature_projection" in n for n in audio_hits):
            subfeatures.add("feature_extractor")
        if enc_layer_hits and dec_layer_hits:
            subfeatures.add("encoder_decoder")
            evidence.append("encoder_decoder")
        elif enc_layer_hits and meta.get("decoder_layers"):
            subfeatures.add("encoder_decoder")
        if any("encoder_attn" in n or "cross_attn" in n for n in tensor_names):
            subfeatures.add("cross_attention")
        if any("ctc_head" in n for n in audio_hits) or "asr" in arch_text:
            subfeatures.add("asr_ctc")
        if any("vocoder" in n for n in audio_hits) or "tts" in arch_text:
            subfeatures.add("tts_vocoder")
        confidence = min(0.96, 0.78 + 0.05 * len(evidence))

    # 4. Embedding / Reranker: bi-encoder, cross-encoder, pooling/classifier/score head, or causal embedding (no lm_head).
    elif (
        embed_head_hits
        or has_meta_embed
        or (enc_layer_hits and not dec_layer_hits and not lm_head_hits)
        or (
            has_tensors
            and tok_embed_hits
            and (attn_hits or ffn_hits)
            and not lm_head_hits
            and tie_emb is not True
            and not has_explicit_causal_arch
            and not has_hybrid_llm_feature
        )
    ):
        family = "embedding_reranker"
        if embed_head_hits:
            evidence.append("scoring_or_pooling_head")
            if any(("classifier" in n or "rerank" in n or "seq_relationship" in n) for n in embed_head_hits):
                subfeatures.add("classifier_head")
            if any("score" in n for n in embed_head_hits):
                subfeatures.add("scoring_head")
            if any("pooler" in n or "pooling" in n for n in embed_head_hits):
                subfeatures.add("pooling_head")
        if has_meta_embed:
            evidence.append("embedding_or_pooling_metadata")
            if meta.get("bi_encoder") or "biencoder" in arch_text or "bi_encoder" in arch_text:
                subfeatures.add("bi_encoder")
            if meta.get("cross_encoder") or "crossencoder" in arch_text or "cross_encoder" in arch_text or meta.get("reranker") or "rerank" in arch_text:
                subfeatures.add("cross_encoder")
            if meta.get("pooling") or meta.get("pooling_mode") or meta.get("pooling_type"):
                subfeatures.add("pooling_head")
        if enc_layer_hits and not dec_layer_hits:
            evidence.append("encoder_only_stack")
            if "cross_encoder" not in subfeatures and not any("classifier" in n for n in embed_head_hits):
                subfeatures.add("bi_encoder")
            else:
                subfeatures.add("cross_encoder")
        elif tok_embed_hits and not lm_head_hits:
            subfeatures.add("causal_embedding")
            evidence.append("causal_backbone_without_lm_head")
        confidence = min(0.96, 0.72 + 0.08 * len(evidence))

    # 5. Causal Hybrid LLM: Dense GQA/MHA/MQA, SWA+PLE, DeltaNet-SSM, MoE, MLA, HC.
    elif (
        has_hybrid_llm_feature
        or lm_head_hits
        or has_explicit_causal_arch
        or (tok_embed_hits and (attn_hits or ffn_hits))
        or (not has_tensors and (num_layers > 0 and (num_heads > 0 or hidden_dim > 0) and (vocab_size > 0 or num_kv_heads > 0 or "general.architecture" in meta)))
    ):
        family = "causal_hybrid_llm"
        subfeatures.update(llm_subfeatures)
        if lm_head_hits:
            evidence.append("lm_head")
        if tok_embed_hits:
            evidence.append("token_embeddings")
        if attn_hits or num_heads > 0:
            evidence.append("causal_attention")
        for sf in ("deltanet_ssm", "swa", "ple", "moe", "mla", "hc"):
            if sf in llm_subfeatures:
                evidence.append(sf)
        if not evidence and num_layers > 0:
            evidence.append("transformer_layer_metadata")
        confidence = min(0.97, 0.76 + 0.05 * len(evidence))

    # 6. Generic Tensor Graph fallback (PyTorch, ONNX, NPZ, Safetensors arbitrary MLP/CNN/Transformer).
    else:
        family = "generic_tensor_graph"
        if fmt == "onnx":
            subfeatures.add("onnx_graph")
            evidence.append("onnx_format")
        elif fmt == "pytorch":
            subfeatures.add("pytorch_checkpoint")
            evidence.append("pytorch_format")
        elif fmt == "npz":
            subfeatures.add("npz_archive")
            evidence.append("npz_format")
        elif fmt in ("safetensors", "safetensors_sharded", "hf_dir"):
            subfeatures.add("safetensors_graph")
            evidence.append("safetensors_format")
        if any_conv_hits or conv_spatial_hits:
            subfeatures.add("cnn_conv")
            evidence.append("conv_layers")
        if attn_hits:
            subfeatures.add("generic_attention")
            evidence.append("attention_layers")
        if linear_mlp_hits or (has_tensors and any(len(s) == 2 for s in tensor_shapes.values())):
            subfeatures.add("mlp")
            evidence.append("dense_linear_layers")
        if not evidence:
            evidence.append("generic_fallback")
        confidence = 0.65 if (subfeatures - {"onnx_graph", "pytorch_checkpoint", "npz_archive", "safetensors_graph"}) else 0.5

    # Choose brand-free recommended native execution route.
    is_st_fmt = fmt in ("safetensors", "safetensors_sharded", "hf_dir")
    if family == "causal_hybrid_llm":
        if is_st_fmt and has_f16:
            route = "native_safetensors_f16_direct"
        elif is_st_fmt and has_bf16:
            route = "native_safetensors_bf16_direct"
        elif has_f16 and not has_quant:
            route = "native_causal_stream_f16"
        elif has_bf16 and not has_quant:
            route = "native_causal_stream_bf16"
        elif has_quant:
            route = "native_causal_stream_quantized"
        else:
            route = "native_causal_stream"
    elif family == "vision_language":
        route = "multimodal_vision_bridge"
    elif family == "embedding_reranker":
        route = "embedding_pool_direct"
    elif family == "diffusion_image_video":
        route = "diffusion_graph_stream"
    elif family == "audio_speech":
        route = "audio_enc_dec_stream"
    else:
        route = "generic_tensor_bridge"

    return {
        "family": family,
        "subfeatures": sorted(subfeatures),
        "recommended_route": route,
        "confidence": round(float(confidence), 3),
        "evidence": evidence,
        "dtype_summary": {
            "native_f16": has_f16,
            "native_bf16": has_bf16,
            "direct_native_dtypes": direct_native_dtypes,
            "dtypes_seen": sorted(norm_dtypes),
        },
    }


@dataclass(frozen=True)
class TensorMeta:
    """Lightweight metadata descriptor for a single tensor inside any model format."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    shard_path: Optional[str] = None
    offset: int = 0
    external_location: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 0


@dataclass
class ModelManifest:
    """Normalized header-only manifest returned by `inspect_model_any_format`."""

    format: str
    path: str
    shards: list[str]
    total_bytes: int
    num_layers: int
    hidden_dim: int
    inter_dim: int
    vocab_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int
    top_k_experts: int
    quant_summary: dict[str, Any]
    has_tokenizer: bool
    architecture: str
    tensors_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def classify_family(self) -> dict[str, Any]:
        """Classify this manifest into one of the 6 universal structural model families."""
        return classify_model_family(self)

    def direct_stream_info(self) -> dict[str, Any]:
        """Evaluate direct zero-upcast F16/BF16 native streaming eligibility."""
        return assess_safetensors_direct_stream(self)


def _find_safetensors_in_dir(d: Path) -> tuple[Optional[Path], list[Path]]:
    idx_files = sorted(d.glob("*.safetensors.index.json"))
    st_files = sorted(d.glob("*.safetensors"))
    return (idx_files[0] if idx_files else None), st_files


def detect_model_format(path: str | os.PathLike[str]) -> str:
    """Detect checkpoint format from directory layout, extension, or magic bytes."""
    p = Path(path)
    if p.is_dir():
        idx_file, st_files = _find_safetensors_in_dir(p)
        if idx_file is not None or st_files:
            return "hf_dir"
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return "gguf_sharded" if len(ggufs) > 1 else "gguf"
        if any(p.glob("*.onnx")):
            return "onnx"
        if any(p.glob("*.nxls")):
            return "nxls"
        if any(p.glob("*.nxar")):
            return "nxar"
        if any(p.glob("*.pt")) or any(p.glob("*.pth")) or any(p.glob("*.bin")):
            return "pytorch"
        return "unknown"

    low_name = p.name.lower()
    if low_name.endswith(".safetensors.index.json"):
        return "safetensors_sharded"
    ext = p.suffix.lower()
    if ext == ".gguf":
        shards = discover_gguf_shards(p)
        return "gguf_sharded" if len(shards) > 1 else "gguf"
    if ext == ".safetensors":
        return "safetensors"
    if ext == ".onnx":
        return "onnx"
    if ext in (".pt", ".pth", ".bin"):
        return "pytorch"
    if ext == ".nxls":
        return "nxls"
    if ext == ".nxar":
        return "nxar"

    if p.is_file():
        try:
            with open(p, "rb") as f:
                magic = f.read(8)
            if magic[:4] == b"GGUF":
                return "gguf"
            if magic == _NXLS_MAGIC:
                return "nxls"
            if magic[:4] == b"NXAR":
                return "nxar"
            if magic[:4] == b"PK\x03\x04":
                return "pytorch"
        except OSError:
            pass
    return "unknown"


# ---------------------------------------------------------------------------
# Pure-Python Streaming Protobuf Wire-Format Scanner (for .onnx)
# ---------------------------------------------------------------------------
def _read_varint_stream(f: BinaryIO, end_pos: int) -> Optional[int]:
    if f.tell() >= end_pos:
        return None
    val = 0
    shift = 0
    while f.tell() < end_pos:
        b = f.read(1)
        if not b:
            return None
        byte = b[0]
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val
        shift += 7
        if shift > 70:
            raise ValueError("Corrupt protobuf varint (>70 bits)")
    return None


def _decode_varint_bytes(buf: bytes, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Corrupt packed protobuf varint")
    raise EOFError("Truncated protobuf varint")


def _skip_proto_field(f: BinaryIO, wire_type: int, end_pos: int) -> None:
    if wire_type == 0:
        _read_varint_stream(f, end_pos)
    elif wire_type == 1:
        f.seek(min(end_pos, f.tell() + 8))
    elif wire_type == 2:
        ln = _read_varint_stream(f, end_pos)
        if ln is None:
            f.seek(end_pos)
        else:
            f.seek(min(end_pos, f.tell() + ln))
    elif wire_type == 5:
        f.seek(min(end_pos, f.tell() + 4))
    else:
        raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _read_len_delim_small(f: BinaryIO, end_pos: int, limit: int = 8 * 1024 * 1024) -> bytes:
    ln = _read_varint_stream(f, end_pos)
    if ln is None:
        return b""
    avail = max(0, end_pos - f.tell())
    to_read = min(ln, avail)
    if to_read > limit:
        f.seek(f.tell() + to_read)
        return b""
    return f.read(to_read)


def _parse_onnx_string_pair(blob: bytes) -> tuple[str, str]:
    key = ""
    val = ""
    pos, end = 0, len(blob)
    while pos < end:
        tag, pos = _decode_varint_bytes(blob, pos, end)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 2:
            ln, pos = _decode_varint_bytes(blob, pos, end)
            chunk = blob[pos : pos + ln]
            pos += ln
            if fnum == 1:
                key = chunk.decode("utf-8", errors="replace")
            elif fnum == 2:
                val = chunk.decode("utf-8", errors="replace")
        elif wtype == 0:
            _, pos = _decode_varint_bytes(blob, pos, end)
        elif wtype == 1:
            pos += 8
        elif wtype == 5:
            pos += 4
        else:
            break
    return key, val


def _parse_onnx_value_info_name(f: BinaryIO, end_pos: int) -> str:
    name = ""
    while f.tell() < end_pos:
        tag = _read_varint_stream(f, end_pos)
        if tag is None:
            break
        fnum, wtype = tag >> 3, tag & 7
        if fnum == 1 and wtype == 2:
            name = _read_len_delim_small(f, end_pos, limit=4096).decode("utf-8", errors="replace")
        else:
            _skip_proto_field(f, wtype, end_pos)
    f.seek(end_pos)
    return name


def _parse_onnx_tensor_proto(f: BinaryIO, end_pos: int, onnx_path: str) -> TensorMeta:
    dims: list[int] = []
    dtype_id = 0
    name = ""
    raw_offset = 0
    raw_len = 0
    data_location = 0
    ext_kv: dict[str, str] = {}

    while f.tell() < end_pos:
        tag = _read_varint_stream(f, end_pos)
        if tag is None:
            break
        fnum, wtype = tag >> 3, tag & 7
        if fnum == 1:
            if wtype == 0:
                d = _read_varint_stream(f, end_pos)
                if d is not None:
                    dims.append(int(d))
            elif wtype == 2:
                packed = _read_len_delim_small(f, end_pos, limit=65536)
                p_i, p_e = 0, len(packed)
                while p_i < p_e:
                    d, p_i = _decode_varint_bytes(packed, p_i, p_e)
                    dims.append(int(d))
            else:
                _skip_proto_field(f, wtype, end_pos)
        elif fnum == 2 and wtype == 0:
            dv = _read_varint_stream(f, end_pos)
            dtype_id = int(dv or 0)
        elif fnum == 8 and wtype == 2:
            name = _read_len_delim_small(f, end_pos, limit=8192).decode("utf-8", errors="replace")
        elif fnum == 9 and wtype == 2:
            ln = _read_varint_stream(f, end_pos)
            if ln is not None:
                raw_offset = f.tell()
                raw_len = int(ln)
                f.seek(min(end_pos, raw_offset + raw_len))
        elif fnum == 13 and wtype == 2:
            blob = _read_len_delim_small(f, end_pos, limit=16384)
            ek, ev = _parse_onnx_string_pair(blob)
            if ek:
                ext_kv[ek] = ev
        elif fnum == 14 and wtype == 0:
            lv = _read_varint_stream(f, end_pos)
            data_location = int(lv or 0)
        elif fnum in (4, 5, 7, 10, 11) and wtype == 2:
            # Inline float_data / int32_data / int64_data / double_data / uint64_data
            ln = _read_varint_stream(f, end_pos)
            if ln is not None:
                if raw_len == 0:
                    raw_offset = f.tell()
                    raw_len = int(ln)
                f.seek(min(end_pos, f.tell() + ln))
        else:
            _skip_proto_field(f, wtype, end_pos)

    f.seek(end_pos)
    dt_name, bpe, _np_dt = _ONNX_DTYPE_MAP.get(dtype_id, (f"ONNX_{dtype_id}", 0, None))
    numel = int(math.prod(dims)) if dims else 0
    ext_loc: Optional[str] = None
    eff_offset = raw_offset
    eff_shard = onnx_path
    eff_nbytes = raw_len

    if data_location == 1 or "location" in ext_kv:
        ext_loc = ext_kv.get("location")
        if ext_loc:
            eff_shard = str((Path(onnx_path).parent / ext_loc).resolve())
        if "offset" in ext_kv:
            try:
                eff_offset = int(ext_kv["offset"])
            except ValueError:
                eff_offset = 0
        if "length" in ext_kv:
            try:
                eff_nbytes = int(ext_kv["length"])
            except ValueError:
                eff_nbytes = 0
    if eff_nbytes == 0 and bpe > 0 and numel > 0:
        if dtype_id in (21, 22):
            eff_nbytes = (numel + 1) // 2
        else:
            eff_nbytes = numel * bpe

    return TensorMeta(
        name=name,
        dtype=dt_name,
        shape=tuple(dims),
        nbytes=int(eff_nbytes),
        shard_path=eff_shard,
        offset=int(eff_offset),
        external_location=ext_loc,
        extra={"onnx_dtype_id": dtype_id, "data_location": data_location, "external_kv": ext_kv},
    )


def _parse_onnx_opset(f: BinaryIO, end_pos: int) -> tuple[str, int]:
    domain = ""
    version = 0
    while f.tell() < end_pos:
        tag = _read_varint_stream(f, end_pos)
        if tag is None:
            break
        fnum, wtype = tag >> 3, tag & 7
        if fnum == 1 and wtype == 2:
            domain = _read_len_delim_small(f, end_pos, limit=1024).decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 0:
            v = _read_varint_stream(f, end_pos)
            version = int(v or 0)
        else:
            _skip_proto_field(f, wtype, end_pos)
    f.seek(end_pos)
    return domain, version


def _parse_onnx_graph(
    f: BinaryIO,
    end_pos: int,
    onnx_path: str,
) -> tuple[str, int, list[str], list[str], dict[str, TensorMeta]]:
    graph_name = ""
    node_count = 0
    inputs: list[str] = []
    outputs: list[str] = []
    initializers: dict[str, TensorMeta] = {}

    while f.tell() < end_pos:
        tag = _read_varint_stream(f, end_pos)
        if tag is None:
            break
        fnum, wtype = tag >> 3, tag & 7
        if fnum == 1 and wtype == 2:
            node_count += 1
            _skip_proto_field(f, wtype, end_pos)
        elif fnum == 2 and wtype == 2:
            graph_name = _read_len_delim_small(f, end_pos, limit=4096).decode("utf-8", errors="replace")
        elif fnum == 5 and wtype == 2:
            ln = _read_varint_stream(f, end_pos)
            if ln is None:
                break
            sub_end = min(end_pos, f.tell() + ln)
            tm = _parse_onnx_tensor_proto(f, sub_end, onnx_path)
            if tm.name:
                initializers[tm.name] = tm
        elif fnum == 11 and wtype == 2:
            ln = _read_varint_stream(f, end_pos)
            if ln is None:
                break
            sub_end = min(end_pos, f.tell() + ln)
            nm = _parse_onnx_value_info_name(f, sub_end)
            if nm:
                inputs.append(nm)
        elif fnum == 12 and wtype == 2:
            ln = _read_varint_stream(f, end_pos)
            if ln is None:
                break
            sub_end = min(end_pos, f.tell() + ln)
            nm = _parse_onnx_value_info_name(f, sub_end)
            if nm:
                outputs.append(nm)
        else:
            _skip_proto_field(f, wtype, end_pos)
    f.seek(end_pos)
    return graph_name, node_count, inputs, outputs, initializers


def _scan_onnx_file(path: Path) -> tuple[ModelManifest, dict[str, TensorMeta]]:
    fsize = path.stat().st_size
    ir_version = 0
    producer_name = ""
    producer_version = ""
    opsets: dict[str, int] = {}
    graph_name = ""
    node_count = 0
    inputs: list[str] = []
    outputs: list[str] = []
    tensors: dict[str, TensorMeta] = {}

    with open(path, "rb") as f:
        while f.tell() < fsize:
            tag = _read_varint_stream(f, fsize)
            if tag is None:
                break
            fnum, wtype = tag >> 3, tag & 7
            if fnum == 1 and wtype == 0:
                ir_version = int(_read_varint_stream(f, fsize) or 0)
            elif fnum == 2 and wtype == 2:
                producer_name = _read_len_delim_small(f, fsize, limit=4096).decode("utf-8", errors="replace")
            elif fnum == 3 and wtype == 2:
                producer_version = _read_len_delim_small(f, fsize, limit=4096).decode("utf-8", errors="replace")
            elif fnum == 7 and wtype == 2:
                ln = _read_varint_stream(f, fsize)
                if ln is None:
                    break
                sub_end = min(fsize, f.tell() + ln)
                graph_name, node_count, inputs, outputs, tensors = _parse_onnx_graph(f, sub_end, str(path))
            elif fnum == 8 and wtype == 2:
                ln = _read_varint_stream(f, fsize)
                if ln is None:
                    break
                sub_end = min(fsize, f.tell() + ln)
                dom, ver = _parse_onnx_opset(f, sub_end)
                opsets[dom or "ai.onnx"] = ver
            else:
                _skip_proto_field(f, wtype, fsize)

    shards = [str(path)]
    total_bytes = fsize
    ext_seen: set[str] = set()
    quant_counts: Counter[str] = Counter()
    quant_bytes: Counter[str] = Counter()
    for tm in tensors.values():
        quant_counts[tm.dtype] += 1
        quant_bytes[tm.dtype] += tm.nbytes
        if tm.external_location:
            ext_p = (path.parent / tm.external_location).resolve()
            ext_s = str(ext_p)
            if ext_s not in ext_seen:
                ext_seen.add(ext_s)
                if ext_p.is_file():
                    shards.append(ext_s)
                    total_bytes += ext_p.stat().st_size

    # Detect standard companion `<model>.onnx.data` even if initializer omitted it.
    companion = Path(f"{path}.data")
    if companion.is_file() and str(companion.resolve()) not in ext_seen:
        shards.append(str(companion.resolve()))
        total_bytes += companion.stat().st_size

    geom = _infer_geom_from_tensors(tensors)
    manifest = ModelManifest(
        format="onnx",
        path=str(path),
        shards=shards,
        total_bytes=int(total_bytes),
        num_layers=geom["num_layers"],
        hidden_dim=geom["hidden_dim"],
        inter_dim=geom["inter_dim"],
        vocab_size=geom["vocab_size"],
        num_heads=geom["num_heads"],
        num_kv_heads=geom["num_kv_heads"],
        head_dim=geom["head_dim"],
        num_experts=geom["num_experts"],
        top_k_experts=geom["top_k_experts"],
        quant_summary={
            k: {"tensors": int(quant_counts[k]), "bytes": int(quant_bytes[k])}
            for k in sorted(quant_counts)
        },
        has_tokenizer=(path.parent / "tokenizer.json").is_file(),
        architecture=graph_name or "onnx_graph",
        tensors_count=len(tensors),
        metadata={
            "ir_version": ir_version,
            "producer_name": producer_name,
            "producer_version": producer_version,
            "opsets": opsets,
            "node_count": node_count,
            "inputs": inputs,
            "outputs": outputs,
            "external_data_files": sorted(ext_seen),
        },
    )
    return manifest, tensors


# ---------------------------------------------------------------------------
# Geometry Inference Helper (for safetensors / onnx without config.json)
# ---------------------------------------------------------------------------
def _infer_geom_from_tensors(tensors: Mapping[str, TensorMeta]) -> dict[str, int]:
    layer_ids: set[int] = set()
    expert_ids: set[int] = set()
    hidden_dim = 0
    inter_dim = 0
    vocab_size = 0
    q_rows = 0
    kv_rows = 0

    for name, tm in tensors.items():
        low = name.lower()
        m_l = _LAYER_IDX_RE.search(low)
        if m_l:
            layer_ids.add(int(m_l.group(1)))
        m_e = _EXPERT_IDX_RE.search(low)
        if m_e:
            expert_ids.add(int(m_e.group(1)))

        if len(tm.shape) == 2:
            r, c = int(tm.shape[0]), int(tm.shape[1])
            if vocab_size == 0 and any(k in low for k in ("embed_tokens", "tok_embeddings", "token_embd", "wte")):
                vocab_size, hidden_dim = r, (hidden_dim or c)
            elif vocab_size == 0 and "lm_head" in low:
                vocab_size, hidden_dim = r, (hidden_dim or c)
            elif inter_dim == 0 and any(k in low for k in ("gate_proj", "ffn_gate", "mlp.w1")):
                inter_dim = r
                hidden_dim = hidden_dim or c
            elif inter_dim == 0 and any(k in low for k in ("down_proj", "ffn_down", "mlp.w2")):
                hidden_dim = hidden_dim or r
                inter_dim = c
            elif q_rows == 0 and any(k in low for k in ("q_proj", "attn_q", "self_attn.q")):
                q_rows = r
                hidden_dim = hidden_dim or c
            elif kv_rows == 0 and any(k in low for k in ("k_proj", "attn_k", "self_attn.k")):
                kv_rows = r
        elif len(tm.shape) == 1 and hidden_dim == 0:
            if any(k in low for k in ("input_layernorm", "attn_norm", "output_norm", "model.norm")):
                hidden_dim = int(tm.shape[0])

    num_layers = (max(layer_ids) + 1) if layer_ids else 0
    num_experts = (max(expert_ids) + 1) if expert_ids else 0
    head_dim = 0
    num_heads = 0
    num_kv_heads = 0
    if q_rows > 0 and kv_rows > 0 and q_rows >= kv_rows:
        g = math.gcd(q_rows, kv_rows)
        for cand_hd in (128, 96, 80, 64, 48, 32, 16):
            if q_rows % cand_hd == 0 and kv_rows % cand_hd == 0:
                head_dim = cand_hd
                num_heads = q_rows // cand_hd
                num_kv_heads = kv_rows // cand_hd
                break
        if head_dim == 0 and g > 0:
            head_dim = g
            num_heads = q_rows // g
            num_kv_heads = kv_rows // g

    return {
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "inter_dim": inter_dim,
        "vocab_size": vocab_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "top_k_experts": 0,
    }


# ---------------------------------------------------------------------------
# Safetensors & HF Directory Inspector (pure stdlib JSON header scan)
# ---------------------------------------------------------------------------
def _read_st_header_only(shard_path: Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    with open(shard_path, "rb") as f:
        hdr_len_b = f.read(8)
        if len(hdr_len_b) != 8:
            raise ValueError(f"Invalid safetensors header in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_b)
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Safetensors header too large ({hdr_len} bytes): {shard_path}")
        raw = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = dict(raw.get("__metadata__", {}))
    tensors = {k: v for k, v in raw.items() if k != "__metadata__"}
    return meta, tensors, 8 + int(hdr_len)


def _scan_safetensors_source(path: Path) -> tuple[ModelManifest, dict[str, TensorMeta]]:
    fmt = "safetensors"
    hf_dir: Optional[Path] = None
    shard_paths: list[Path] = []
    idx_meta: dict[str, Any] = {}

    if path.is_dir():
        fmt = "hf_dir"
        hf_dir = path
        idx_file, st_files = _find_safetensors_in_dir(path)
        if idx_file is not None:
            idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
            idx_meta = dict(idx_obj.get("metadata", {}))
            seen: set[str] = set()
            for rel in idx_obj.get("weight_map", {}).values():
                sp = (idx_file.parent / rel).resolve()
                s = str(sp)
                if s not in seen and sp.is_file():
                    seen.add(s)
                    shard_paths.append(sp)
        else:
            shard_paths = st_files
    elif path.name.lower().endswith(".safetensors.index.json"):
        fmt = "safetensors_sharded"
        hf_dir = path.parent
        idx_obj = json.loads(path.read_text(encoding="utf-8"))
        idx_meta = dict(idx_obj.get("metadata", {}))
        seen = set()
        for rel in idx_obj.get("weight_map", {}).values():
            sp = (path.parent / rel).resolve()
            s = str(sp)
            if s not in seen and sp.is_file():
                seen.add(s)
                shard_paths.append(sp)
    else:
        hf_dir = path.parent
        shard_paths = [path]

    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors shards found at {path}")

    tensors: dict[str, TensorMeta] = {}
    st_meta: dict[str, Any] = {}
    quant_counts: Counter[str] = Counter()
    quant_bytes: Counter[str] = Counter()
    total_bytes = 0
    for sp in shard_paths:
        total_bytes += sp.stat().st_size
        s_meta, s_hdr, data_off = _read_st_header_only(sp)
        if not st_meta:
            st_meta.update(s_meta)
        for name, entry in s_hdr.items():
            dt_name = str(entry.get("dtype", "UNKNOWN")).upper()
            shape = tuple(int(x) for x in entry.get("shape", ()))
            off0, off1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            nbytes = max(0, off1 - off0)
            tensors[name] = TensorMeta(
                name=name,
                dtype=dt_name,
                shape=shape,
                nbytes=nbytes,
                shard_path=str(sp),
                offset=data_off + off0,
                extra={"rel_offset": off0},
            )
            quant_counts[dt_name] += 1
            quant_bytes[dt_name] += nbytes

    cfg: dict[str, Any] = {}
    if hf_dir is not None:
        cfg_p = hf_dir / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cfg = {}

    has_tokenizer = bool(
        hf_dir is not None
        and any(
            (hf_dir / fn).is_file()
            for fn in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        )
    )

    inferred = _infer_geom_from_tensors(tensors)
    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or inferred["num_layers"])
    hidden_dim = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or inferred["hidden_dim"])
    inter_dim = int(cfg.get("intermediate_size") or cfg.get("n_inner") or cfg.get("ffn_dim") or inferred["inter_dim"])
    vocab_size = int(cfg.get("vocab_size") or inferred["vocab_size"])
    num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or inferred["num_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_heads or inferred["num_kv_heads"])
    head_dim = int(cfg.get("head_dim") or ((hidden_dim // num_heads) if (hidden_dim > 0 and num_heads > 0) else inferred["head_dim"]))
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or inferred["num_experts"]
    )
    top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or cfg.get("num_selected_experts") or inferred["top_k_experts"])
    arch = str(
        cfg.get("model_type")
        or (cfg.get("architectures")[0] if isinstance(cfg.get("architectures"), list) and cfg["architectures"] else "")
        or st_meta.get("format")
        or "transformer"
    )

    combined_meta = {**idx_meta, **st_meta}
    if cfg:
        combined_meta["config"] = cfg
    if hf_dir is not None and (hf_dir / "tokenizer.json").is_file():
        combined_meta["tokenizer_json"] = str(hf_dir / "tokenizer.json")

    manifest = ModelManifest(
        format=fmt,
        path=str(path),
        shards=[str(p) for p in shard_paths],
        total_bytes=int(total_bytes),
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        vocab_size=vocab_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        top_k_experts=top_k,
        quant_summary={
            k: {"tensors": int(quant_counts[k]), "bytes": int(quant_bytes[k])}
            for k in sorted(quant_counts)
        },
        has_tokenizer=has_tokenizer,
        architecture=arch,
        tensors_count=len(tensors),
        metadata=combined_meta,
    )
    return manifest, tensors


# ---------------------------------------------------------------------------
# GGUF Inspector (reuses GGUFReader.open_auto, use_mmap=False)
# ---------------------------------------------------------------------------
def _scan_gguf_file(path: Path) -> ModelManifest:
    if path.is_dir():
        ggufs = sorted(path.glob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"No .gguf files found in {path}")
        path = ggufs[0]
    shards = discover_gguf_shards(path)
    total_bytes = sum(sp.stat().st_size for sp in shards if sp.is_file())
    fmt = "gguf_sharded" if len(shards) > 1 else "gguf"
    with GGUFReader.open_auto(path, use_mmap=False) as reader:
        meta = dict(reader.metadata)
        arch = str(meta.get("general.architecture", "generic"))
        num_layers = int(meta.get(f"{arch}.block_count", 0))
        hidden_dim = int(meta.get(f"{arch}.embedding_length", meta.get(f"{arch}.hidden_dim", 0)))
        inter_dim = int(meta.get(f"{arch}.feed_forward_length", 0))
        num_heads = int(meta.get(f"{arch}.attention.head_count", 0))
        num_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", num_heads))
        head_dim = int(meta.get(f"{arch}.attention.key_length", 0)) or (
            hidden_dim // num_heads if (hidden_dim > 0 and num_heads > 0) else 0
        )
        num_experts = int(meta.get(f"{arch}.expert_count", 0))
        top_k = int(meta.get(f"{arch}.expert_used_count", 0))
        tok_list = meta.get("tokenizer.ggml.tokens")
        vocab_size = len(tok_list) if isinstance(tok_list, list) and tok_list else int(
            meta.get(f"{arch}.vocab_size", 0)
        )
        if vocab_size == 0 and "token_embd.weight" in reader.tensors:
            te = reader.tensors["token_embd.weight"]
            if len(te.dims) >= 2:
                hidden_dim = hidden_dim or int(te.dims[0])
                vocab_size = int(te.dims[1])
        quant_counts: Counter[str] = Counter()
        quant_bytes: Counter[str] = Counter()
        for info in reader.tensors.values():
            tn = info.type_name
            quant_counts[tn] += 1
            quant_bytes[tn] += int(info.nbytes)
        tensors_count = len(reader.tensors)
        has_tok = isinstance(tok_list, list) and len(tok_list) > 0
        # Keep summary metadata compact (omit multi-MB tokenizer token lists).
        compact_meta = {
            k: v
            for k, v in meta.items()
            if not (isinstance(v, list) and len(v) > 256)
        }
        compact_meta["split.count"] = len(shards)

    return ModelManifest(
        format=fmt,
        path=str(path),
        shards=[str(p) for p in shards],
        total_bytes=int(total_bytes),
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        vocab_size=vocab_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        top_k_experts=top_k,
        quant_summary={
            k: {"tensors": int(quant_counts[k]), "bytes": int(quant_bytes[k])}
            for k in sorted(quant_counts)
        },
        has_tokenizer=has_tok,
        architecture=arch,
        tensors_count=tensors_count,
        metadata=compact_meta,
    )


# ---------------------------------------------------------------------------
# Safe PyTorch .pt / .pth / .bin Inspector (zero arbitrary pickle execution)
# ---------------------------------------------------------------------------
def _scan_pytorch_file(path: Path) -> tuple[ModelManifest, dict[str, TensorMeta]]:
    fsize = path.stat().st_size
    tensors: dict[str, TensorMeta] = {}
    is_zip = False
    has_data_pkl = False
    storage_bytes = 0
    zip_members = 0

    try:
        if zipfile.is_zipfile(path):
            is_zip = True
            with zipfile.ZipFile(path, "r") as zf:
                for zi in zf.infolist():
                    zip_members += 1
                    nm = zi.filename
                    if nm.endswith("data.pkl"):
                        has_data_pkl = True
                    elif "/data/" in nm or nm.startswith("data/"):
                        storage_bytes += int(zi.file_size)
                        tensors[nm] = TensorMeta(
                            name=nm,
                            dtype="STORAGE",
                            shape=(int(zi.file_size),),
                            nbytes=int(zi.file_size),
                            shard_path=str(path),
                            offset=int(zi.header_offset),
                        )
    except (OSError, zipfile.BadZipFile):
        is_zip = False

    has_tok = (path.parent / "tokenizer.json").is_file()
    quant_summary = (
        {"ZIP_STORAGE": {"tensors": len(tensors), "bytes": storage_bytes}}
        if is_zip
        else {"PICKLE_LEGACY": {"tensors": 0, "bytes": int(fsize)}}
    )
    return (
        ModelManifest(
            format="pytorch",
            path=str(path),
            shards=[str(path)],
            total_bytes=int(fsize),
            num_layers=0,
            hidden_dim=0,
            inter_dim=0,
            vocab_size=0,
            num_heads=0,
            num_kv_heads=0,
            head_dim=0,
            num_experts=0,
            top_k_experts=0,
            quant_summary=quant_summary,
            has_tokenizer=has_tok,
            architecture="pytorch_zip" if is_zip else "pytorch_legacy",
            tensors_count=len(tensors),
            metadata={
                "is_zip": is_zip,
                "has_data_pkl": has_data_pkl,
                "zip_members": zip_members,
                "storage_bytes": storage_bytes,
            },
        ),
        tensors,
    )


# ---------------------------------------------------------------------------
# NEXUS Native Slab/Archive (.nxls / .nxar) Inspector
# ---------------------------------------------------------------------------
def _scan_nxls_file(path: Path) -> tuple[ModelManifest, dict[str, TensorMeta]]:
    fsize = path.stat().st_size
    tensors: dict[str, TensorMeta] = {}
    quant_counts: Counter[str] = Counter()
    quant_bytes: Counter[str] = Counter()
    meta: dict[str, Any] = {}
    version = 0
    num_records = 0

    with open(path, "rb") as f:
        hdr_b = f.read(_NXLS_HDR_STRUCT.size)
        if len(hdr_b) == _NXLS_HDR_STRUCT.size:
            magic, ver, flags, n_rec, idx_off, data_off, raw_tot, _r0, _r1, _r2, _r3 = _NXLS_HDR_STRUCT.unpack(hdr_b)
            if magic != _NXLS_MAGIC:
                raise ValueError(f"Invalid NXLS magic {magic!r} in {path}")
            version = int(ver)
            num_records = int(n_rec)
            meta.update(
                {
                    "version": version,
                    "flags": int(flags),
                    "index_offset": int(idx_off),
                    "data_offset": int(data_off),
                    "total_raw_bytes": int(raw_tot),
                }
            )
            f.seek(int(idx_off))
            for _ in range(num_records):
                rec_b = f.read(_NXLS_DESC_STRUCT.size)
                if len(rec_b) != _NXLS_DESC_STRUCT.size:
                    break
                rid, codec, dtag, rows, cols, foff, disk_b, raw_b, crc, rflags, _res = _NXLS_DESC_STRUCT.unpack(rec_b)
                dt_name = _NXLS_DTYPE_NAMES.get(int(dtag), f"DTYPE_{dtag}")
                shape = (int(rows), int(cols)) if (rows > 0 and cols > 0) else ((int(raw_b),) if raw_b > 0 else ())
                tname = f"record_{rid}"
                tensors[tname] = TensorMeta(
                    name=tname,
                    dtype=dt_name,
                    shape=shape,
                    nbytes=int(raw_b),
                    shard_path=str(path),
                    offset=int(foff),
                    extra={
                        "record_id": int(rid),
                        "codec": int(codec),
                        "dtype_tag": int(dtag),
                        "disk_bytes": int(disk_b),
                        "crc32": int(crc),
                        "flags": int(rflags),
                    },
                )
                quant_counts[dt_name] += 1
                quant_bytes[dt_name] += int(disk_b)

    sidecar_spec: dict[str, Any] = {}
    sidecar_p = Path(f"{path}.meta.json")
    if sidecar_p.is_file():
        try:
            sc = json.loads(sidecar_p.read_text(encoding="utf-8"))
            sidecar_spec = dict(sc.get("spec") or {})
        except (OSError, json.JSONDecodeError):
            sidecar_spec = {}

    return (
        ModelManifest(
            format="nxls",
            path=str(path),
            shards=[str(path)],
            total_bytes=int(fsize),
            num_layers=int(sidecar_spec.get("num_layers", 0)),
            hidden_dim=int(sidecar_spec.get("hidden_dim", 0)),
            inter_dim=int(sidecar_spec.get("inter_dim", 0)),
            vocab_size=int(sidecar_spec.get("vocab_size", 0)),
            num_heads=int(sidecar_spec.get("num_q_heads", 0)),
            num_kv_heads=int(sidecar_spec.get("num_kv_heads", 0)),
            head_dim=int(sidecar_spec.get("head_dim", 0)),
            num_experts=int(sidecar_spec.get("num_experts", 0)),
            top_k_experts=int(sidecar_spec.get("top_k_experts", 0)),
            quant_summary={
                k: {"tensors": int(quant_counts[k]), "bytes": int(quant_bytes[k])}
                for k in sorted(quant_counts)
            },
            has_tokenizer=False,
            architecture="nxls_slab",
            tensors_count=len(tensors),
            metadata=meta,
        ),
        tensors,
    )


def _scan_nxar_file(path: Path) -> ModelManifest:
    fsize = path.stat().st_size
    magic = b""
    with open(path, "rb") as f:
        magic = f.read(16)
    return ModelManifest(
        format="nxar",
        path=str(path),
        shards=[str(path)],
        total_bytes=int(fsize),
        num_layers=0,
        hidden_dim=0,
        inter_dim=0,
        vocab_size=0,
        num_heads=0,
        num_kv_heads=0,
        head_dim=0,
        num_experts=0,
        top_k_experts=0,
        quant_summary={"NXAR": {"tensors": 0, "bytes": int(fsize)}},
        has_tokenizer=False,
        architecture="nxar_archive",
        tensors_count=0,
        metadata={"magic_hex": magic.hex()},
    )


def inspect_model_any_format(path: str | os.PathLike[str]) -> ModelManifest:
    """Fast header-only inspection of any supported model checkpoint or HF directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model path not found: {p}")
    fmt = detect_model_format(p)
    if fmt in ("gguf", "gguf_sharded"):
        return _scan_gguf_file(p)
    if fmt in ("safetensors", "safetensors_sharded", "hf_dir"):
        manifest, _tensors = _scan_safetensors_source(p)
        return manifest
    if fmt == "onnx":
        target = sorted(p.glob("*.onnx"))[0] if p.is_dir() else p
        manifest, _tensors = _scan_onnx_file(target)
        return manifest
    if fmt == "pytorch":
        target = (sorted(p.glob("*.pt")) + sorted(p.glob("*.pth")) + sorted(p.glob("*.bin")))[0] if p.is_dir() else p
        manifest, _tensors = _scan_pytorch_file(target)
        return manifest
    if fmt == "nxls":
        target = sorted(p.glob("*.nxls"))[0] if p.is_dir() else p
        manifest, _tensors = _scan_nxls_file(target)
        return manifest
    if fmt == "nxar":
        target = sorted(p.glob("*.nxar"))[0] if p.is_dir() else p
        return _scan_nxar_file(target)
    raise ValueError(f"Unsupported or unrecognized model format at {p}")


# ---------------------------------------------------------------------------
# Universal Lazy Bounded-RAM Reader
# ---------------------------------------------------------------------------
class UniversalLazyReader:
    """Zero-OOM lazy reader exposing positional byte slices & FP32 decode across formats."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Model path not found: {self.path}")
        self.format = detect_model_format(self.path)
        self._lock = threading.Lock()
        self._files: dict[str, BinaryIO] = {}
        self._gguf: Optional[GGUFReader | ShardedGGUFReader] = None
        self._tensors: dict[str, TensorMeta] = {}
        self._torch_state: Optional[dict[str, Any]] = None
        self._closed = False

        if self.format in ("gguf", "gguf_sharded"):
            target = sorted(self.path.glob("*.gguf"))[0] if self.path.is_dir() else self.path
            self.manifest = _scan_gguf_file(target)
            self._gguf = GGUFReader.open_auto(target, use_mmap=False)
            for name, info in self._gguf.tensors.items():
                shard_p, abs_off, _ = self._gguf.tensor_file_location(name)
                shape_rm = tuple(reversed(info.dims)) if len(info.dims) > 1 else info.dims
                self._tensors[name] = TensorMeta(
                    name=name,
                    dtype=info.type_name,
                    shape=shape_rm,
                    nbytes=int(info.nbytes),
                    shard_path=str(shard_p),
                    offset=int(abs_off),
                    extra={"ggml_type": int(info.ggml_type), "dims_gguf": info.dims},
                )
        elif self.format in ("safetensors", "safetensors_sharded", "hf_dir"):
            self.manifest, self._tensors = _scan_safetensors_source(self.path)
        elif self.format == "onnx":
            target = sorted(self.path.glob("*.onnx"))[0] if self.path.is_dir() else self.path
            self.manifest, self._tensors = _scan_onnx_file(target)
        elif self.format == "pytorch":
            target = (
                sorted(self.path.glob("*.pt"))
                + sorted(self.path.glob("*.pth"))
                + sorted(self.path.glob("*.bin"))
            )[0] if self.path.is_dir() else self.path
            self.manifest, self._tensors = _scan_pytorch_file(target)
        elif self.format == "nxls":
            target = sorted(self.path.glob("*.nxls"))[0] if self.path.is_dir() else self.path
            self.manifest, self._tensors = _scan_nxls_file(target)
        elif self.format == "nxar":
            target = sorted(self.path.glob("*.nxar"))[0] if self.path.is_dir() else self.path
            self.manifest = _scan_nxar_file(target)
        else:
            raise ValueError(f"Unsupported model format {self.format!r} for {self.path}")

    def _get_file(self, shard_path: str) -> BinaryIO:
        fh = self._files.get(shard_path)
        if fh is None or fh.closed:
            fh = open(shard_path, "rb")
            self._files[shard_path] = fh
        return fh

    def tensor_names(self) -> list[str]:
        return list(self._tensors.keys())

    def get_meta(self, name: str) -> TensorMeta:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in {self.path}")
        return self._tensors[name]

    def read_tensor_slice_bytes(self, name: str, off: int = 0, nbytes: Optional[int] = None) -> bytes:
        """Read a bounded positional byte slice without mapping or loading the full file."""
        if self._closed:
            raise RuntimeError("UniversalLazyReader is closed")
        tm = self.get_meta(name)
        rel_off = max(0, int(off))
        req_len = (tm.nbytes - rel_off) if nbytes is None else int(nbytes)
        if req_len < 0 or rel_off + req_len > tm.nbytes:
            raise ValueError(f"Slice [{rel_off}, {rel_off + req_len}) out of bounds for {name!r} ({tm.nbytes} B)")
        if req_len == 0:
            return b""
        if self._gguf is not None:
            return self._gguf.read_tensor_slice(name, rel_off, req_len)
        if tm.shard_path is None:
            raise ValueError(f"Tensor {name!r} has no backing file path")
        with self._lock:
            fh = self._get_file(tm.shard_path)
            fh.seek(tm.offset + rel_off)
            data = fh.read(req_len)
        if len(data) != req_len:
            raise EOFError(f"Short read on {name!r}: expected {req_len}, got {len(data)}")
        return data

    def _ensure_torch_state(self) -> dict[str, Any]:
        if self._torch_state is not None:
            return self._torch_state
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Reading PyTorch tensor values requires `torch` to be installed") from exc
        target = Path(self.manifest.path)
        obj = torch.load(target, map_location="cpu", weights_only=True)
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected state_dict mapping in {target}, got {type(obj).__name__}")
        self._torch_state = dict(obj)
        return self._torch_state

    def read_tensor_native(self, name: str) -> tuple[np.ndarray, int, str]:
        """Read a single tensor in its native dtype with ZERO FP32 upcast for F16/BF16.

        Returns `(array, qtype_id, dtype_name)`:
          - `F16` (`qtype=1`): `<f2` (`np.float16`), no upcast
          - `BF16` (`qtype=30`): `<u2` (raw BF16 bits), no upcast
          - `F32` (`qtype=0`): `<f4` (`np.float32`)
          - Quantized GGML types: raw `<u1` bytes with exact GGML qtype id
        """
        if self._closed:
            raise RuntimeError("UniversalLazyReader is closed")
        if self.format == "pytorch":
            import torch

            st = self._ensure_torch_state()
            if name not in st:
                raise KeyError(f"Tensor {name!r} not found in PyTorch state_dict")
            t = st[name].detach().cpu().contiguous()
            if t.dtype == torch.float16:
                return t.numpy().astype("<f2", copy=False).copy(), _NEXUS_QTYPE_F16, "F16"
            if t.dtype == torch.bfloat16:
                raw_u16 = (
                    t.view(torch.uint16).numpy().astype("<u2", copy=False).copy()
                    if hasattr(torch, "uint16")
                    else t.view(torch.int16).numpy().astype("<u2", copy=False).copy()
                )
                return raw_u16, _NEXUS_QTYPE_BF16, "BF16"
            if t.dtype == torch.float32:
                return t.numpy().astype("<f4", copy=False).copy(), _NEXUS_QTYPE_F32, "F32"
            return t.numpy().copy(), -1, normalize_native_dtype(t.dtype)[0]

        tm = self.get_meta(name)
        raw = self.read_tensor_slice_bytes(name, 0, tm.nbytes)

        if self._gguf is not None:
            gtype = int(tm.extra["ggml_type"])
            if gtype == int(GGMLType.F16):
                return np.frombuffer(raw, dtype="<f2").copy().reshape(tm.shape), _NEXUS_QTYPE_F16, "F16"
            if gtype == int(GGMLType.BF16):
                return np.frombuffer(raw, dtype="<u2").copy().reshape(tm.shape), _NEXUS_QTYPE_BF16, "BF16"
            if gtype == int(GGMLType.F32):
                return np.frombuffer(raw, dtype="<f4").copy().reshape(tm.shape), _NEXUS_QTYPE_F32, "F32"
            qt = _GGML_QUANT_ID_TO_QTYPE.get(gtype, gtype)
            return np.frombuffer(raw, dtype=np.uint8).copy(), int(qt), tm.dtype

        if self.format in ("safetensors", "safetensors_sharded", "hf_dir"):
            canon, qt = normalize_native_dtype(tm.dtype)
            if canon not in _ST_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {tm.dtype!r} for {name!r}")
            np_dt, _ = _ST_DTYPE_MAP[canon]
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(tm.shape)
            return arr, (-1 if qt is None else int(qt)), canon

        if self.format == "onnx":
            dt_id = int(tm.extra.get("onnx_dtype_id", 0))
            _nm, _bpe, np_dt = _ONNX_DTYPE_MAP.get(dt_id, ("", 0, None))
            canon, qt = normalize_native_dtype(tm.dtype)
            if np_dt is None:
                return np.frombuffer(raw, dtype=np.uint8).copy(), (-1 if qt is None else int(qt)), canon
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(tm.shape)
            return arr, (-1 if qt is None else int(qt)), canon

        if self.format == "nxls":
            dtag = int(tm.extra.get("dtype_tag", 11))
            if int(tm.extra.get("codec", 0)) != 0:
                raise ValueError("Compressed NXLS records require NativeLayerStreamer")
            if dtag == 0:
                return np.frombuffer(raw, dtype="<f4").copy().reshape(tm.shape), _NEXUS_QTYPE_F32, "F32"
            if dtag == 1:
                return np.frombuffer(raw, dtype="<u2").copy().reshape(tm.shape), _NEXUS_QTYPE_BF16, "BF16"
            return np.frombuffer(raw, dtype=np.uint8).copy(), -1, tm.dtype

        raise ValueError(f"Native tensor read not supported for format {self.format!r}")

    def read_tensor_f32(self, name: str) -> np.ndarray:
        """Decode a single tensor lazily to contiguous float32."""
        if self._closed:
            raise RuntimeError("UniversalLazyReader is closed")
        if self.format == "pytorch":
            import torch

            st = self._ensure_torch_state()
            if name not in st:
                raise KeyError(f"Tensor {name!r} not found in PyTorch state_dict")
            t = st[name].detach().cpu().contiguous()
            if t.dtype == torch.bfloat16:
                return _ffi.bf16_u16_to_f32(t.view(torch.uint16).numpy().copy())
            return t.to(torch.float32).numpy().copy()

        tm = self.get_meta(name)
        raw = self.read_tensor_slice_bytes(name, 0, tm.nbytes)

        if self._gguf is not None:
            gtype = int(tm.extra["ggml_type"])
            if gtype == int(GGMLType.F32):
                return np.frombuffer(raw, dtype="<f4").copy().reshape(tm.shape)
            if gtype == int(GGMLType.F16):
                return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tm.shape)
            if gtype == int(GGMLType.BF16):
                return _ffi.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").copy()).reshape(tm.shape)
            if gtype in _GGML_QUANT_ID_TO_QTYPE:
                dims = tm.extra["dims_gguf"]
                cols = int(dims[0])
                rows = int(math.prod(int(d) for d in dims[1:])) if len(dims) > 1 else 1
                qm = _ffi.QuantMatrix(raw, rows=rows, cols=cols, qtype=_GGML_QUANT_ID_TO_QTYPE[gtype])
                return qm.dequant_f32().reshape(tm.shape)
            raise ValueError(f"Unsupported GGML dtype {tm.dtype} for {name!r}")

        if self.format in ("safetensors", "safetensors_sharded", "hf_dir"):
            if tm.dtype not in _ST_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {tm.dtype!r} for {name!r}")
            np_dt, _ = _ST_DTYPE_MAP[tm.dtype]
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(tm.shape)
            if tm.dtype == "BF16":
                return _ffi.bf16_u16_to_f32(arr)
            return arr.astype(np.float32, copy=False)

        if self.format == "onnx":
            dt_id = int(tm.extra.get("onnx_dtype_id", 0))
            _nm, _bpe, np_dt = _ONNX_DTYPE_MAP.get(dt_id, ("", 0, None))
            if np_dt is None:
                raise ValueError(f"Cannot decode ONNX dtype {tm.dtype!r} to float32")
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(tm.shape)
            if dt_id == 16:  # BF16
                return _ffi.bf16_u16_to_f32(arr)
            return arr.astype(np.float32, copy=False)

        if self.format == "nxls":
            dtag = int(tm.extra.get("dtype_tag", 11))
            if int(tm.extra.get("codec", 0)) != 0:
                raise ValueError("Compressed NXLS records require NativeLayerStreamer")
            if dtag == 0:
                return np.frombuffer(raw, dtype="<f4").copy().reshape(tm.shape)
            if dtag == 1:
                return _ffi.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").copy()).reshape(tm.shape)
            return np.frombuffer(raw, dtype=np.uint8).copy().astype(np.float32)

        raise ValueError(f"Tensor decode not supported for format {self.format!r}")

    def stream_layers(self, layer_regex: Optional[str] = None) -> Iterator[tuple[int, dict[str, TensorMeta]]]:
        """Yield `(layer_idx, {tensor_name: TensorMeta})` ordered by layer without loading payloads."""
        pat = re.compile(layer_regex) if layer_regex else _LAYER_IDX_RE
        grouped: dict[int, dict[str, TensorMeta]] = {}
        for name, tm in self._tensors.items():
            m = pat.search(name.lower())
            if m:
                li = int(m.group(1))
                grouped.setdefault(li, {})[name] = tm
        for li in sorted(grouped):
            yield li, grouped[li]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._gguf is not None:
            try:
                self._gguf.close()
            except Exception:
                pass
            self._gguf = None
        for fh in list(self._files.values()):
            try:
                if not fh.closed:
                    fh.close()
            except Exception:
                pass
        self._files.clear()
        self._torch_state = None

    def __enter__(self) -> "UniversalLazyReader":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Bounded-RAM Direct Safetensors / HF Directory Streaming Runner
# ---------------------------------------------------------------------------
class SafetensorsStreamingRunner:
    """Streams decoder layers directly from `.safetensors` or HF dirs within strict RAM cap.

    Avoids converting checkpoints to GGUF: reads tensors via positional `seek`/`read`
    with LRU eviction and automatic row-tiling whenever a single matrix (e.g. `lm_head`
    or wide FFN projection) would exceed the remaining RAM budget.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        ram_budget_bytes: int = 256 * 1024 * 1024,
        head_tile_rows: int = 0,
        rms_eps: Optional[float] = None,
        rope_theta: Optional[float] = None,
        prefer_native: bool = True,
        gpu_backend: Optional[Any] = None,
        vram_budget_bytes: int = 0,
        stream_vram_cap_bytes: int = 256 * 1024 * 1024,
        max_seq_len: int = 4096,
        ring_slots: int = 2,
        kv_mode: int = _ffi.NEXUS_RT_KV_DISK_PAGED,
        kv_codec_mode: int = 0,
        kv_ram_cache_bytes: int = 0,
        kv_disk_dir: Optional[str | os.PathLike[str]] = None,
        pinned_hot_layers: int = 0,
        enable_ngram_draft: bool = True,
    ) -> None:
        self.reader = UniversalLazyReader(path)
        if self.reader.format not in ("safetensors", "safetensors_sharded", "hf_dir"):
            self.reader.close()
            raise ValueError(
                f"SafetensorsStreamingRunner expects .safetensors or HF dir, got {self.reader.format!r}"
            )
        self.manifest = self.reader.manifest
        self.direct_stream_info = assess_safetensors_direct_stream(self.reader)
        self.native_qtypes: tuple[int, ...] = tuple(self.direct_stream_info["qtypes"])
        self.upcast_fp32: bool = bool(self.direct_stream_info["upcast_fp32"])
        self.model_family: dict[str, Any] = classify_model_family(self.reader)
        self.ram_budget_bytes = max(4096, int(ram_budget_bytes))
        self.head_tile_rows = max(0, int(head_tile_rows))
        cfg = self.manifest.metadata.get("config") or {}
        self.rms_eps = float(rms_eps if rms_eps is not None else cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(rope_theta if rope_theta is not None else cfg.get("rope_theta", 10000.0))

        self._names = set(self.reader.tensor_names())
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lru_bytes = 0
        self._ram_current = 0
        self._ram_peak = 0
        self._disk_bytes_read = 0
        self._disk_reads = 0
        self._lru_hits = 0
        self._lru_misses = 0
        self._lm_head_tiled = 0
        self._closed = False

        self._layer_prefixes: list[str] = self._detect_layer_prefixes()
        self.num_layers = self.manifest.num_layers or len(self._layer_prefixes)
        self.hidden_dim = self.manifest.hidden_dim
        self.vocab_size = self.manifest.vocab_size
        self.num_heads = max(1, self.manifest.num_heads or 1)
        self.num_kv_heads = max(1, self.manifest.num_kv_heads or self.num_heads)
        self.head_dim = self.manifest.head_dim or (
            self.hidden_dim // self.num_heads if self.hidden_dim > 0 else 1
        )
        self._embed_name = self._find_first(
            "model.embed_tokens.weight",
            "tok_embeddings.weight",
            "transformer.wte.weight",
            "embeddings.word_embeddings.weight",
        )
        self._final_norm_name = self._find_first(
            "model.norm.weight",
            "norm.weight",
            "transformer.ln_f.weight",
        )
        self._lm_head_name = self._find_first("lm_head.weight", "output.weight")
        if self._lm_head_name is None:
            self._lm_head_name = self._embed_name

        self._native_rt: Optional[_ffi.NativeStreamingRuntime] = None
        self._owned_cloud: Any = None
        self._attached_cloud: Any = None
        self._native_pos: int = -1
        self._native_kv_id: Optional[int] = None
        self.backend_mode: str = "python_numpy_fallback"

        if prefer_native:
            self._try_init_native(
                path,
                gpu_backend=gpu_backend,
                vram_budget_bytes=vram_budget_bytes,
                stream_vram_cap_bytes=stream_vram_cap_bytes,
                max_seq_len=max_seq_len,
                ring_slots=ring_slots,
                kv_mode=kv_mode,
                kv_codec_mode=kv_codec_mode,
                kv_ram_cache_bytes=kv_ram_cache_bytes,
                kv_disk_dir=kv_disk_dir,
                pinned_hot_layers=pinned_hot_layers,
                enable_ngram_draft=enable_ngram_draft,
            )

    def _try_init_native(
        self,
        path: str | os.PathLike[str],
        *,
        gpu_backend: Optional[Any],
        vram_budget_bytes: int,
        stream_vram_cap_bytes: int,
        max_seq_len: int,
        ring_slots: int,
        kv_mode: int,
        kv_codec_mode: int,
        kv_ram_cache_bytes: int,
        kv_disk_dir: Optional[str | os.PathLike[str]],
        pinned_hot_layers: int,
        enable_ngram_draft: bool,
    ) -> None:
        try:
            rt = _ffi.NativeStreamingRuntime.open_safetensors(
                path,
                max_seq_len=max_seq_len,
                ring_slots=ring_slots,
                kv_mode=kv_mode,
                kv_codec_mode=kv_codec_mode,
                ram_budget_bytes=self.ram_budget_bytes,
                kv_ram_cache_bytes=kv_ram_cache_bytes,
                kv_disk_dir=kv_disk_dir,
                pinned_hot_layers=pinned_hot_layers,
                head_tile_rows=self.head_tile_rows,
                enable_ngram_draft=enable_ngram_draft,
            )
        except Exception:
            return
        self._native_rt = rt
        self.backend_mode = "native_cpp_cpu"
        self._native_pos = 0
        self._native_kv_id = None

        if gpu_backend is None or gpu_backend is False:
            return
        if isinstance(gpu_backend, str) and gpu_backend.strip().lower() in ("", "cpu", "none"):
            return

        owned_cloud: Any = None
        cloud_owner: Any = None
        hooks: Optional[_ffi.NexusStreamGpuHooksC] = None
        try:
            if isinstance(gpu_backend, _ffi.NexusStreamGpuHooksC):
                hooks = gpu_backend
                cloud_owner = getattr(gpu_backend, "_owner", None)
            elif hasattr(gpu_backend, "fill_stream_gpu_hooks"):
                cloud_owner = gpu_backend
                hooks = gpu_backend.fill_stream_gpu_hooks(
                    max(0, int(vram_budget_bytes)),
                    max(0, int(stream_vram_cap_bytes)),
                )
            else:
                if gpu_backend is True or (
                    isinstance(gpu_backend, str) and gpu_backend.strip().lower() in ("auto", "gpu")
                ):
                    endpoint = "gpu://opencl:0"
                else:
                    endpoint = str(gpu_backend).strip()
                owned_cloud = _ffi.NexusCloudHandle(endpoint)
                cloud_owner = owned_cloud
                hooks = owned_cloud.fill_stream_gpu_hooks(
                    max(0, int(vram_budget_bytes)),
                    max(0, int(stream_vram_cap_bytes)),
                )
            if hooks is not None:
                rt.attach_gpu(hooks, cloud_owner=cloud_owner)
                self._owned_cloud = owned_cloud
                self._attached_cloud = cloud_owner
                self.backend_mode = "native_cpp_gpu"
                owned_cloud = None
        except Exception:
            self.backend_mode = "native_cpp_cpu"
        finally:
            if owned_cloud is not None:
                try:
                    owned_cloud.close()
                except Exception:
                    pass

    def _find_first(self, *candidates: str) -> Optional[str]:
        for c in candidates:
            if c in self._names:
                return c
        return None

    def _detect_layer_prefixes(self) -> list[str]:
        found: dict[int, str] = {}
        for name in self._names:
            for base in ("model.layers.", "layers.", "transformer.h."):
                if name.startswith(base):
                    rest = name[len(base) :]
                    idx_str = rest.split(".", 1)[0]
                    if idx_str.isdigit():
                        found[int(idx_str)] = f"{base}{idx_str}."
        return [found[i] for i in sorted(found)]

    def _track_bytes(self, delta: int) -> None:
        self._ram_current = max(0, self._ram_current + int(delta))
        if self._ram_current > self._ram_peak:
            self._ram_peak = self._ram_current

    def _evict_for(self, needed_bytes: int) -> None:
        target = max(0, self.ram_budget_bytes - max(0, needed_bytes))
        while self._lru and self._ram_current > target:
            _k, old_arr = self._lru.popitem(last=False)
            nb = int(old_arr.nbytes)
            self._lru_bytes -= nb
            self._track_bytes(-nb)

    def _read_rows_f32(self, name: str, row_start: int, row_count: int) -> np.ndarray:
        tm = self.reader.get_meta(name)
        if tm.dtype not in _ST_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {tm.dtype!r} for {name!r}")
        np_dt, bpe = _ST_DTYPE_MAP[tm.dtype]
        cols = int(tm.shape[1]) if len(tm.shape) >= 2 else 1
        row_raw_bytes = cols * bpe
        byte_off = int(row_start) * row_raw_bytes
        byte_len = int(row_count) * row_raw_bytes
        raw = self.reader.read_tensor_slice_bytes(name, byte_off, byte_len)
        self._disk_bytes_read += len(raw)
        self._disk_reads += 1
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape((row_count, cols) if len(tm.shape) >= 2 else (row_count,))
        if tm.dtype == "BF16":
            return _ffi.bf16_u16_to_f32(arr)
        return arr.astype(np.float32, copy=False)

    def _fetch_tensor_f32(self, name: str, *, pin_in_lru: bool = True) -> tuple[np.ndarray, bool]:
        if name in self._lru:
            self._lru_hits += 1
            arr = self._lru[name]
            self._lru.move_to_end(name)
            return arr, True
        self._lru_misses += 1
        tm = self.reader.get_meta(name)
        est_f32 = tm.numel * 4
        self._evict_for(est_f32)
        raw = self.reader.read_tensor_slice_bytes(name, 0, tm.nbytes)
        self._disk_bytes_read += len(raw)
        self._disk_reads += 1
        np_dt, _ = _ST_DTYPE_MAP[tm.dtype]
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(tm.shape)
        if tm.dtype == "BF16":
            arr = _ffi.bf16_u16_to_f32(arr)
        elif arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        nb = int(arr.nbytes)
        if pin_in_lru and nb <= self.ram_budget_bytes:
            self._evict_for(nb)
            self._lru[name] = arr
            self._lru_bytes += nb
            self._track_bytes(nb)
            return arr, True
        self._track_bytes(nb)
        return arr, False

    def _release_transient(self, arr: np.ndarray, cached: bool) -> None:
        if not cached:
            self._track_bytes(-int(arr.nbytes))

    def _linear_streamed(self, name: str, x2: np.ndarray, *, max_tile_rows: int = 0) -> np.ndarray:
        tm = self.reader.get_meta(name)
        rows, cols = int(tm.shape[0]), int(tm.shape[1])
        est_f32 = rows * cols * 4
        if name in self._lru:
            w, cached = self._fetch_tensor_f32(name)
            return np.asarray(x2 @ w.T, dtype=np.float32)
        # Allow direct cached read when it fits comfortably inside budget.
        avail = max(0, self.ram_budget_bytes - self._ram_current)
        if est_f32 <= max(avail, self.ram_budget_bytes // 2) and est_f32 <= self.ram_budget_bytes and max_tile_rows <= 0:
            w, cached = self._fetch_tensor_f32(name, pin_in_lru=(est_f32 <= self.ram_budget_bytes // 2))
            try:
                return np.asarray(x2 @ w.T, dtype=np.float32)
            finally:
                self._release_transient(w, cached)

        # Row-tiled positional streaming (never exceeds ram_budget_bytes for weight tile).
        self._evict_for(self.ram_budget_bytes)
        row_f32_b = max(4, cols * 4)
        budget_tile = max(1, (self.ram_budget_bytes // 2) // row_f32_b)
        tile_r = min(rows, max_tile_rows) if max_tile_rows > 0 else min(rows, budget_tile)
        tile_r = max(1, min(tile_r, budget_tile))
        out = np.empty((int(x2.shape[0]), rows), dtype=np.float32)
        for r0 in range(0, rows, tile_r):
            rc = min(tile_r, rows - r0)
            w_tile = self._read_rows_f32(name, r0, rc)
            self._track_bytes(int(w_tile.nbytes))
            try:
                out[:, r0 : r0 + rc] = x2 @ w_tile.T
            finally:
                self._track_bytes(-int(w_tile.nbytes))
        return out

    def _embed_lookup(self, token_ids: Sequence[int]) -> np.ndarray:
        if self._embed_name is None:
            raise ValueError("Missing embedding tensor in safetensors checkpoint")
        tm = self.reader.get_meta(self._embed_name)
        est_f32 = tm.numel * 4
        ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
        if self._embed_name in self._lru or est_f32 <= (self.ram_budget_bytes // 4):
            w_emb, cached = self._fetch_tensor_f32(self._embed_name, pin_in_lru=True)
            try:
                return w_emb[ids].astype(np.float32, copy=True)
            finally:
                self._release_transient(w_emb, cached)
        # Positional per-token embedding lookup (zero full table load!).
        rows_out = np.empty((int(ids.size), int(tm.shape[1])), dtype=np.float32)
        row_cache: dict[int, np.ndarray] = {}
        for i, tid in enumerate(ids.tolist()):
            if tid not in row_cache:
                row_cache[tid] = self._read_rows_f32(self._embed_name, tid, 1)[0]
            rows_out[i] = row_cache[tid]
        return rows_out

    def _causal_attn(
        self,
        q_h: np.ndarray,
        k_all: np.ndarray,
        v_all: np.ndarray,
        pos_offset: int,
    ) -> np.ndarray:
        try:
            attn_h, _bt, _bk = _ffi.kv_prefill_flash_causal_f32(
                q_h, k_all, v_all, pos_offset=pos_offset, causal=True
            )
            return attn_h
        except Exception:
            pass
        qh = int(q_h.shape[0])
        m_len = int(q_h.shape[1])
        hd = int(q_h.shape[2])
        kvh = int(k_all.shape[0])
        k_len = int(k_all.shape[1])
        rep = max(1, qh // kvh)
        scale = np.float32(1.0 / math.sqrt(float(hd)))
        out = np.empty_like(q_h)
        q_pos = np.arange(pos_offset, pos_offset + m_len, dtype=np.int64)[:, None]
        k_pos = np.arange(k_len, dtype=np.int64)[None, :]
        mask = k_pos > q_pos
        for h in range(qh):
            kvh_i = h // rep
            scores = (q_h[h] @ k_all[kvh_i].T) * scale
            scores = np.where(mask, np.float32(-1e30), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(np.clip(scores, -80.0, 0.0))
            probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-30)
            out[h] = (probs @ v_all[kvh_i]).astype(np.float32, copy=False)
        return out

    def _layer_tensor(self, prefix: str, *suffixes: str) -> Optional[str]:
        for sfx in suffixes:
            cand = f"{prefix}{sfx}"
            if cand in self._names:
                return cand
        return None

    def forward_f32(
        self,
        token_ids: Sequence[int],
        *,
        pos_offset: int = 0,
        kv_cache: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        return_all_logits: bool = True,
    ) -> np.ndarray:
        """Run exact RMSNorm/RoPE/GQA/SwiGLU forward directly over safetensors files."""
        if self._closed:
            raise RuntimeError("SafetensorsStreamingRunner is closed")
        tids = [int(t) for t in token_ids]
        if not tids:
            raise ValueError("token_ids must be non-empty")
        if self._native_rt is not None:
            try:
                if kv_cache is None and pos_offset == 0:
                    self._native_rt.reset()
                    logits = self._native_rt.forward_f32(tids, update_kv=False)
                    self._native_pos = 0
                    self._native_kv_id = None
                    return logits if return_all_logits else logits[-1:]
                if kv_cache is not None:
                    kv_empty = all(int(kp.shape[1]) == 0 for kp, _ in kv_cache)
                    if pos_offset == 0 and kv_empty:
                        self._native_rt.reset()
                        logits = self._native_rt.forward_f32(tids, update_kv=True)
                        self._native_pos = len(tids)
                        self._native_kv_id = id(kv_cache)
                        return logits if return_all_logits else logits[-1:]
                    if id(kv_cache) == self._native_kv_id and pos_offset == self._native_pos:
                        logits = self._native_rt.forward_f32(tids, update_kv=True)
                        self._native_pos += len(tids)
                        return logits if return_all_logits else logits[-1:]
            except Exception:
                self._native_pos = -1
                self._native_kv_id = None
        cur = self._embed_lookup(tids)
        M = int(cur.shape[0])
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        for li, pfx in enumerate(self._layer_prefixes):
            ln1_name = self._layer_tensor(pfx, "input_layernorm.weight", "attention_norm.weight", "attn_norm.weight")
            if ln1_name is not None:
                ln1, c1 = self._fetch_tensor_f32(ln1_name, pin_in_lru=True)
                try:
                    h1 = _ffi.rmsnorm_f32(cur, ln1, eps=self.rms_eps)
                finally:
                    self._release_transient(ln1, c1)
            else:
                h1 = cur

            qkv_name = self._layer_tensor(pfx, "self_attn.qkv_proj.weight", "attention.wqkv.weight")
            if qkv_name is not None:
                qkv = self._linear_streamed(qkv_name, h1)
                q, k, v = qkv[:, :q_dim], qkv[:, q_dim : q_dim + kv_dim], qkv[:, q_dim + kv_dim :]
            else:
                qn = self._layer_tensor(pfx, "self_attn.q_proj.weight", "attention.wq.weight")
                kn = self._layer_tensor(pfx, "self_attn.k_proj.weight", "attention.wk.weight")
                vn = self._layer_tensor(pfx, "self_attn.v_proj.weight", "attention.wv.weight")
                if not (qn and kn and vn):
                    raise KeyError(f"Missing Q/K/V projection tensors under {pfx!r}")
                q = self._linear_streamed(qn, h1)
                k = self._linear_streamed(kn, h1)
                v = self._linear_streamed(vn, h1)
                bqn = self._layer_tensor(pfx, "self_attn.q_proj.bias", "attention.wq.bias")
                if bqn is not None:
                    bq, cbq = self._fetch_tensor_f32(bqn, pin_in_lru=True)
                    try:
                        q = q + bq
                    finally:
                        self._release_transient(bq, cbq)
                bkn = self._layer_tensor(pfx, "self_attn.k_proj.bias", "attention.wk.bias")
                if bkn is not None:
                    bk, cbk = self._fetch_tensor_f32(bkn, pin_in_lru=True)
                    try:
                        k = k + bk
                    finally:
                        self._release_transient(bk, cbk)
                bvn = self._layer_tensor(pfx, "self_attn.v_proj.bias", "attention.wv.bias")
                if bvn is not None:
                    bv, cbv = self._fetch_tensor_f32(bvn, pin_in_lru=True)
                    try:
                        v = v + bv
                    finally:
                        self._release_transient(bv, cbv)

            q_h = np.ascontiguousarray(q.reshape(M, self.num_heads, self.head_dim).transpose(1, 0, 2))
            k_h = np.ascontiguousarray(k.reshape(M, self.num_kv_heads, self.head_dim).transpose(1, 0, 2))
            v_h = np.ascontiguousarray(v.reshape(M, self.num_kv_heads, self.head_dim).transpose(1, 0, 2))
            _ffi.rope_inplace_f32(q_h, pos_offset=pos_offset, theta_base=self.rope_theta)
            _ffi.rope_inplace_f32(k_h, pos_offset=pos_offset, theta_base=self.rope_theta)

            if kv_cache is not None and li < len(kv_cache):
                kp, vp = kv_cache[li]
                k_all = np.concatenate([kp, k_h], axis=1) if kp.shape[1] > 0 else k_h
                v_all = np.concatenate([vp, v_h], axis=1) if vp.shape[1] > 0 else v_h
                kv_cache[li] = (k_all, v_all)
            else:
                k_all, v_all = k_h, v_h

            attn_h = self._causal_attn(q_h, k_all, v_all, pos_offset=pos_offset)
            attn_2d = np.ascontiguousarray(attn_h.transpose(1, 0, 2).reshape(M, q_dim))
            on = self._layer_tensor(pfx, "self_attn.o_proj.weight", "attention.wo.weight")
            if on is None:
                raise KeyError(f"Missing output projection tensor under {pfx!r}")
            o_proj = self._linear_streamed(on, attn_2d)
            bon = self._layer_tensor(pfx, "self_attn.o_proj.bias", "attention.wo.bias")
            if bon is not None:
                bo, cbo = self._fetch_tensor_f32(bon, pin_in_lru=True)
                try:
                    o_proj = o_proj + bo
                finally:
                    self._release_transient(bo, cbo)
            cur = cur + o_proj

            ln2_name = self._layer_tensor(pfx, "post_attention_layernorm.weight", "ffn_norm.weight")
            if ln2_name is not None:
                ln2, c2 = self._fetch_tensor_f32(ln2_name, pin_in_lru=True)
                try:
                    h2 = _ffi.rmsnorm_f32(cur, ln2, eps=self.rms_eps)
                finally:
                    self._release_transient(ln2, c2)
            else:
                h2 = cur

            gu_name = self._layer_tensor(pfx, "mlp.gate_up_proj.weight", "feed_forward.w13.weight")
            if gu_name is not None:
                gu = self._linear_streamed(gu_name, h2)
                half = gu.shape[1] // 2
                act = _ffi.swiglu_act_f32(gu[:, :half], gu[:, half:])
            else:
                gn = self._layer_tensor(pfx, "mlp.gate_proj.weight", "feed_forward.w1.weight")
                un = self._layer_tensor(pfx, "mlp.up_proj.weight", "feed_forward.w3.weight")
                if not (gn and un):
                    raise KeyError(f"Missing gate/up projection tensors under {pfx!r}")
                g = self._linear_streamed(gn, h2)
                u = self._linear_streamed(un, h2)
                act = _ffi.swiglu_act_f32(g, u)

            dn = self._layer_tensor(pfx, "mlp.down_proj.weight", "feed_forward.w2.weight")
            if dn is None:
                raise KeyError(f"Missing down projection tensor under {pfx!r}")
            cur = cur + self._linear_streamed(dn, act)

        if self._final_norm_name is not None:
            fn, cf = self._fetch_tensor_f32(self._final_norm_name, pin_in_lru=True)
            try:
                cur = _ffi.rmsnorm_f32(cur, fn, eps=self.rms_eps)
            finally:
                self._release_transient(fn, cf)

        x_head = cur if return_all_logits else cur[-1:]
        if self._lm_head_name is None:
            raise ValueError("Missing lm_head/embed_tokens tensor for logits projection")
        tm_head = self.reader.get_meta(self._lm_head_name)
        head_f32_bytes = tm_head.numel * 4
        if self.head_tile_rows > 0 or head_f32_bytes > (self.ram_budget_bytes // 2):
            self._lm_head_tiled += 1
        return self._linear_streamed(self._lm_head_name, x_head, max_tile_rows=self.head_tile_rows)

    forward = forward_f32

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 16,
        *,
        eos_token_id: int = -1,
    ) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        n_new = max(0, int(max_new_tokens))
        if n_new == 0:
            return []
        if self._native_rt is not None:
            try:
                self._native_rt.reset()
                toks, _st = self._native_rt.generate_wave(
                    prompt_ids,
                    max_new_tokens=n_new,
                    temperature=0.0,
                    eos_token_id=int(eos_token_id),
                    enable_guard=False,
                    enable_spec_ngram=True,
                )
                self._native_pos = -1
                self._native_kv_id = None
                return toks
            except Exception:
                self._native_pos = -1
                self._native_kv_id = None
        empty_k = np.empty((self.num_kv_heads, 0, self.head_dim), dtype=np.float32)
        kv = [(empty_k, empty_k) for _ in self._layer_prefixes]
        logits = self.forward_f32(prompt_ids, pos_offset=0, kv_cache=kv, return_all_logits=False)
        pos = len(prompt_ids)
        out: list[int] = []
        for _ in range(n_new):
            nxt = int(np.argmax(logits[-1]))
            out.append(nxt)
            if eos_token_id >= 0 and nxt == int(eos_token_id):
                break
            logits = self.forward_f32([nxt], pos_offset=pos, kv_cache=kv, return_all_logits=False)
            pos += 1
        return out

    def gpu_stats(self) -> dict[str, int]:
        """Return attached native GPU offload counters (zeros on CPU or fallback)."""
        if self._native_rt is not None and not self._closed:
            try:
                return self._native_rt.get_gpu_stats()
            except Exception:
                pass
        return {
            "vram_layers": 0,
            "vram_bytes_used": 0,
            "gpu_calls": 0,
            "cpu_calls": 0,
        }

    def stats(self) -> dict[str, Any]:
        gstats = self.gpu_stats()
        if self._native_rt is not None and not self._closed:
            try:
                nst = self._native_rt.get_stats()
                disk_reads = int(nst["disk_reads"])
                cache_hits = int(nst["cache_hits"])
                return {
                    "format": self.manifest.format,
                    "path": self.manifest.path,
                    "backend_mode": self.backend_mode,
                    "ram_budget_bytes": int(nst["ram_budget_bytes"]),
                    "ram_bytes_current": int(nst["ram_bytes_current"]),
                    "ram_bytes_peak": int(nst["ram_bytes_peak"]),
                    "lru_bytes": 0,
                    "lru_entries": int(nst["pinned_layers"]),
                    "disk_bytes_read": int(nst["disk_bytes_read"]),
                    "disk_reads": disk_reads,
                    "lru_hits": cache_hits,
                    "lru_misses": max(0, disk_reads - cache_hits),
                    "lm_head_tiled": int(self._lm_head_tiled),
                    "pinned_layers": int(nst["pinned_layers"]),
                    "streamed_layers": int(nst["streamed_layers"]),
                    "prefetch_hits": int(nst["prefetch_hits"]),
                    "cur_pos": int(nst["cur_pos"]),
                    "tokens_emitted": int(nst["tokens_emitted"]),
                    "verify_waves": int(nst["verify_waves"]),
                    "draft_proposed": int(nst["draft_proposed"]),
                    "draft_accepted": int(nst["draft_accepted"]),
                    "gpu": gstats,
                }
            except Exception:
                pass
        return {
            "format": self.manifest.format,
            "path": self.manifest.path,
            "backend_mode": self.backend_mode,
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "ram_bytes_current": int(self._ram_current),
            "ram_bytes_peak": int(self._ram_peak),
            "lru_bytes": int(self._lru_bytes),
            "lru_entries": len(self._lru),
            "disk_bytes_read": int(self._disk_bytes_read),
            "disk_reads": int(self._disk_reads),
            "lru_hits": int(self._lru_hits),
            "lru_misses": int(self._lru_misses),
            "lm_head_tiled": int(self._lm_head_tiled),
            "gpu": gstats,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        rt = self._native_rt
        self._native_rt = None
        if rt is not None:
            try:
                rt.close()
            except Exception:
                pass
        owned_cloud = self._owned_cloud
        self._owned_cloud = None
        self._attached_cloud = None
        if owned_cloud is not None:
            try:
                owned_cloud.close()
            except Exception:
                pass
        self._lru.clear()
        self._lru_bytes = 0
        self._ram_current = 0
        self.reader.close()

    def __enter__(self) -> "SafetensorsStreamingRunner":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def detect_quant_format_from_tensors(
    tensor_names: Sequence[str] | Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    dtypes: Optional[Mapping[str, Any] | Sequence[str]] = None,
) -> dict[str, Any]:
    """Brand-free structural detector for AWQ, GPTQ, FP8, BitNet-1.58b, and OCP MXFP4.

    Inspects tensor name suffixes, dtype tags, and optional config quantization
    metadata without referencing any model brand strings.
    """
    names: list[str] = (
        [str(k) for k in tensor_names.keys()]
        if isinstance(tensor_names, Mapping)
        else [str(x) for x in tensor_names]
    )
    low_names = [n.lower() for n in names]
    meta: Mapping[str, Any] = metadata if isinstance(metadata, Mapping) else {}
    qcfg_raw = meta.get("quantization_config")
    qcfg: Mapping[str, Any] = qcfg_raw if isinstance(qcfg_raw, Mapping) else {}
    qmethod = str(qcfg.get("quant_method") or meta.get("quant_method") or "").strip().lower()

    dtype_set: set[str] = set()
    if isinstance(dtypes, Mapping):
        for dv in dtypes.values():
            canon, _ = normalize_native_dtype(dv)
            if canon and canon != "UNKNOWN":
                dtype_set.add(canon)
    elif dtypes is not None:
        for dv in dtypes:
            canon, _ = normalize_native_dtype(dv)
            if canon and canon != "UNKNOWN":
                dtype_set.add(canon)
    if isinstance(tensor_names, Mapping):
        for val in tensor_names.values():
            if isinstance(val, Mapping) and "dtype" in val:
                canon, _ = normalize_native_dtype(val["dtype"])
                if canon and canon != "UNKNOWN":
                    dtype_set.add(canon)
            elif hasattr(val, "dtype"):
                canon, _ = normalize_native_dtype(getattr(val, "dtype"))
                if canon and canon != "UNKNOWN":
                    dtype_set.add(canon)

    def _has_suffix(suffixes: tuple[str, ...]) -> bool:
        return any(n.endswith(suffixes) or any(f".{s}" in n for s in suffixes) for n in low_names)

    has_qweight = _has_suffix(("qweight",))
    has_qzeros = _has_suffix(("qzeros",))
    has_g_idx = _has_suffix(("g_idx",))
    has_scales = _has_suffix(("scales",))
    has_zero_point = _has_suffix(("zero_point", "zero_points", ".zp"))
    has_fp8_scale = _has_suffix(("weight_scale_inv", "input_scale")) or (
        ("F8_E4M3" in dtype_set or "F8_E5M2" in dtype_set) and _has_suffix(("weight_scale",))
    )
    has_fp8_dtype = ("F8_E4M3" in dtype_set or "F8_E5M2" in dtype_set)
    has_mxfp4_name = _has_suffix(("weight_scale_e8m0", "ue8m0", "mxfp4", "e2m1", "blocks_e2m1", "weight_packed_fp4"))
    has_mxfp4_dtype = "MXFP4" in dtype_set
    has_nvfp4_name = _has_suffix(("nvfp4", "fp4_nv", "e2m1_e4m3"))
    has_nvfp4_dtype = "NVFP4" in dtype_set
    has_i2s_dtype = "I2_S" in dtype_set
    has_ternary_name = _has_suffix(("i2_s", "ternary_weight", "bit_weight", "weight_ternary"))

    evidence: list[str] = []
    detected = "standard"
    bits = 0
    group_size = int(qcfg.get("group_size") or 0)
    zero_point = bool(qcfg.get("zero_point", has_qzeros or has_zero_point))
    native_qtype: Optional[int] = None

    # 0. NVFP4 (E2M1 + FP8 E4M3 block-16, qtype=46)
    if qmethod == "nvfp4" or has_nvfp4_dtype or has_nvfp4_name:
        detected = "nvfp4"
        bits = 4
        group_size = group_size or 16
        zero_point = False
        native_qtype = _NEXUS_QTYPE_NVFP4
        if qmethod == "nvfp4":
            evidence.append("quant_method=nvfp4")
        if has_nvfp4_dtype:
            evidence.append("dtype=NVFP4")
        if has_nvfp4_name:
            evidence.append("tensor=nvfp4/e2m1_e4m3")
    # 1. OCP MXFP4 (E2M1 + UE8M0 block-32, qtype=39)
    elif qmethod == "mxfp4" or has_mxfp4_dtype or has_mxfp4_name:
        detected = "mxfp4"
        bits = 4
        group_size = group_size or 32
        zero_point = False
        native_qtype = _NEXUS_QTYPE_MXFP4
        if qmethod == "mxfp4":
            evidence.append("quant_method=mxfp4")
        if has_mxfp4_dtype:
            evidence.append("dtype=MXFP4")
        if has_mxfp4_name:
            evidence.append("tensor=e2m1/ue8m0/mxfp4")
    # 2. BitNet-1.58b (ternary I2_S / {-1, 0, 1}, qtype=45)
    elif qmethod in ("bitnet", "bitlinear", "i2_s", "ternary") or has_i2s_dtype or has_ternary_name or bool(meta.get("is_ternary")):
        detected = "bitnet_158b"
        bits = 2
        group_size = group_size or 128
        zero_point = False
        native_qtype = _NEXUS_QTYPE_I2_S
        if qmethod in ("bitnet", "bitlinear", "i2_s", "ternary"):
            evidence.append(f"quant_method={qmethod}")
        if has_i2s_dtype:
            evidence.append("dtype=I2_S")
        if has_ternary_name:
            evidence.append("tensor=i2_s/ternary")
        if bool(meta.get("is_ternary")):
            evidence.append("meta.is_ternary=true")
    # 3. FP8 Safetensors (F8_E4M3 / F8_E5M2 + weight_scale_inv)
    elif qmethod in ("fp8", "f8_e4m3", "f8_e4m3fn") or has_fp8_dtype or has_fp8_scale:
        detected = "fp8_safetensors"
        bits = 8
        zero_point = False
        if qmethod in ("fp8", "f8_e4m3", "f8_e4m3fn"):
            evidence.append(f"quant_method={qmethod}")
        if has_fp8_dtype:
            evidence.append("dtype=F8_E4M3/F8_E5M2")
        if has_fp8_scale:
            evidence.append("tensor=weight_scale_inv")
    # 4. GPTQ (g_idx + qweight + qzeros)
    elif qmethod == "gptq" or (has_qweight and has_g_idx):
        detected = "gptq"
        bits = int(qcfg.get("bits") or 4)
        group_size = group_size or 128
        zero_point = True
        if qmethod == "gptq":
            evidence.append("quant_method=gptq")
        if has_qweight:
            evidence.append("tensor=qweight")
        if has_qzeros:
            evidence.append("tensor=qzeros")
        if has_g_idx:
            evidence.append("tensor=g_idx")
    # 5. AWQ (qweight + qzeros + scales / zero-point without g_idx)
    elif qmethod == "awq" or (has_qweight and (has_qzeros or has_zero_point or has_scales)):
        detected = "awq"
        bits = int(qcfg.get("bits") or 4)
        group_size = group_size or 128
        zero_point = True
        if qmethod == "awq":
            evidence.append("quant_method=awq")
        if has_qweight:
            evidence.append("tensor=qweight")
        if has_qzeros or has_zero_point:
            evidence.append("tensor=qzeros/zero_point")
        if has_scales:
            evidence.append("tensor=scales")

    return {
        "quant_format": detected,
        "bits": bits,
        "group_size": group_size,
        "zero_point": zero_point,
        "native_qtype": native_qtype,
        "has_qweight": has_qweight,
        "has_qzeros": has_qzeros,
        "has_g_idx": has_g_idx,
        "has_weight_scale_inv": has_fp8_scale,
        "has_mxfp4_scales": has_mxfp4_name or has_mxfp4_dtype,
        "has_ternary_i2s": has_i2s_dtype or has_ternary_name,
        "dtypes_seen": sorted(dtype_set),
        "evidence": evidence,
    }


__all__ = [
    "MODEL_FAMILIES",
    "ModelManifest",
    "SafetensorsStreamingRunner",
    "TensorMeta",
    "UniversalLazyReader",
    "assess_safetensors_direct_stream",
    "classify_model_family",
    "detect_model_format",
    "detect_quant_format_from_tensors",
    "inspect_model_any_format",
    "is_direct_native_dtype",
    "normalize_native_dtype",
    "resolve_native_qtype",
]
