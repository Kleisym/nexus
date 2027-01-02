"""NEXUS v53.0 HYPERION — Universal Zero-GGUF Format Bridge.

Resolves and bridges `.gguf`, `.safetensors`, `.pt`/`.pth`/`.bin`, `.onnx`,
and `.npz` checkpoints into native C++20 runtime formats (`"gguf"` or
`"safetensors"`) with content-fingerprinted caching, lossless FP32/F16/BF16
`.safetensors` emission, a safe pure-Python PyTorch zip/pickle storage reader,
pure-Python ONNX protobuf initializer extraction, and `vocab.json` +
`merges.txt` -> HuggingFace `tokenizer.json` auto-synthesis.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import shutil
import struct
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Optional, Sequence

import numpy as np

from .universal_loader import (
    MODEL_FAMILIES,
    _ONNX_DTYPE_MAP,
    TensorMeta,
    _decode_varint_bytes,
    _find_safetensors_in_dir,
    _infer_geom_from_tensors,
    _parse_onnx_string_pair,
    _read_len_delim_small,
    _read_st_header_only,
    _read_varint_stream,
    _scan_gguf_file,
    _skip_proto_field,
    assess_safetensors_direct_stream,
    classify_model_family,
    detect_quant_format_from_tensors,
    is_direct_native_dtype,
    normalize_native_dtype,
    resolve_native_qtype,
)

_BRIDGE_FINGERPRINT_TAG = b"NEXUS_FMT_BRIDGE_V1\0"
_FP_SAMPLE_BYTES = 64 * 1024
_CACHE_ST_NAME = "model.safetensors"

_ST_ALLOWED_DTYPES: dict[str, tuple[int, np.dtype[Any]]] = {
    "F32": (4, np.dtype("<f4")),
    "F16": (2, np.dtype("<f2")),
    "BF16": (2, np.dtype("<u2")),
}

_COPY_SIDECAR_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)

_KNOWN_SPECIAL_TOKENS = frozenset({
    "<s>",
    "</s>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<pad>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|startoftext|>",
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
})

_DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "nexus" / "format_bridge"


@dataclass
class ResolvedModelSource:
    """Resolved native runtime source returned by `resolve_native_model_source`."""

    source_path: Path
    source_format: str
    native_path: Path
    native_format: str  # "gguf" or "safetensors"
    tokenizer_path: Path | None
    from_cache: bool
    tensor_count: int
    converted_bytes: int
    upcast_fp32: bool = False
    native_qtypes: tuple[int, ...] = ()
    direct_stream_eligible: bool = False
    model_family: str = ""


def route_dtype_native(dtype_or_qtype: Any) -> dict[str, Any]:
    """Describe direct native runtime routing for a dtype or qtype (no FP32 upcast).

    - `F16` (`qtype=1`, `"F16"`, `"float16"`, `"torch.float16"`): CPU `MR=8` AVX2 /
      GPU `Part46` `vload_half4`, 2 B/elem, `upcast_fp32=False`
    - `BF16` (`qtype=30`, `"BF16"`, `"bfloat16"`, `"torch.bfloat16"`): native BF16,
      2 B/elem, `upcast_fp32=False`
    - `F32` (`qtype=0`, `"F32"`, `"float32"`, `"torch.float32"`): native F32, 4 B/elem
    """
    canon, qt = normalize_native_dtype(dtype_or_qtype)
    if qt == 1:
        return {
            "dtype": "F16",
            "qtype": 1,
            "bytes_per_elem": 2,
            "direct_native": True,
            "upcast_fp32": False,
            "cpu_kernel": "mr8_avx2_f16",
            "gpu_kernel": "part46_vload_half4",
        }
    if qt == 30:
        return {
            "dtype": "BF16",
            "qtype": 30,
            "bytes_per_elem": 2,
            "direct_native": True,
            "upcast_fp32": False,
            "cpu_kernel": "avx2_bf16",
            "gpu_kernel": "bf16_native",
        }
    if qt == 0:
        return {
            "dtype": "F32",
            "qtype": 0,
            "bytes_per_elem": 4,
            "direct_native": True,
            "upcast_fp32": False,
            "cpu_kernel": "avx2_f32",
            "gpu_kernel": "f32_native",
        }
    return {
        "dtype": canon,
        "qtype": qt,
        "bytes_per_elem": 0,
        "direct_native": qt is not None,
        "upcast_fp32": False,
        "cpu_kernel": "native_quant" if qt is not None else "unsupported",
        "gpu_kernel": "native_quant" if qt is not None else "unsupported",
    }


def is_safetensors_direct_stream_eligible(source: Any) -> bool:
    """Return True when safetensors F16/BF16/F32 tensors stream natively without FP32 upcast."""
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if not p.exists():
            return False
        info = _inspect_safetensors_header_brief(p)
        return bool(info.get("direct_stream_eligible", False))
    return bool(assess_safetensors_direct_stream(source).get("eligible", False))


def _inspect_safetensors_header_brief(src: Path) -> dict[str, Any]:
    """Header-only inspection of safetensors source for native F16/BF16 routing & family."""
    shard_paths: list[Path] = []
    tensor_metas: dict[str, TensorMeta] = {}
    meta: dict[str, Any] = {}
    hf_dir: Optional[Path] = None

    try:
        if src.is_dir():
            hf_dir = src
            idx_file, st_files = _find_safetensors_in_dir(src)
            if idx_file is not None:
                idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
                wm = idx_obj.get("weight_map", {})
                if isinstance(wm, Mapping):
                    for k in wm:
                        tensor_metas[str(k)] = TensorMeta(name=str(k), dtype="UNKNOWN", shape=(), nbytes=0)
                    seen: set[str] = set()
                    for rel in wm.values():
                        sp = (idx_file.parent / str(rel)).resolve(strict=False)
                        s = str(sp)
                        if s not in seen and sp.is_file():
                            seen.add(s)
                            shard_paths.append(sp)
                            if len(shard_paths) >= 4:
                                break
            else:
                shard_paths = st_files[:4]
        elif src.name.lower().endswith(".safetensors.index.json"):
            hf_dir = src.parent
            idx_obj = json.loads(src.read_text(encoding="utf-8"))
            wm = idx_obj.get("weight_map", {})
            if isinstance(wm, Mapping):
                for k in wm:
                    tensor_metas[str(k)] = TensorMeta(name=str(k), dtype="UNKNOWN", shape=(), nbytes=0)
                seen = set()
                for rel in wm.values():
                    sp = (src.parent / str(rel)).resolve(strict=False)
                    s = str(sp)
                    if s not in seen and sp.is_file():
                        seen.add(s)
                        shard_paths.append(sp)
                        if len(shard_paths) >= 4:
                            break
        else:
            hf_dir = src.parent
            shard_paths = [src]

        if hf_dir is not None and (hf_dir / "config.json").is_file():
            try:
                cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
                if isinstance(cfg, Mapping):
                    meta["config"] = dict(cfg)
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        for sp in shard_paths:
            if not sp.is_file():
                continue
            s_meta, s_hdr, _off = _read_st_header_only(sp)
            if not meta.get("format") and isinstance(s_meta, Mapping):
                meta.update(s_meta)
            for name, entry in s_hdr.items():
                if not isinstance(entry, Mapping):
                    continue
                canon, _qt = normalize_native_dtype(entry.get("dtype", "UNKNOWN"))
                shp = tuple(int(x) for x in entry.get("shape", ()))
                offs = entry.get("data_offsets", [0, 0])
                nb = max(0, int(offs[1]) - int(offs[0])) if isinstance(offs, list) and len(offs) == 2 else 0
                tensor_metas[str(name)] = TensorMeta(name=str(name), dtype=canon, shape=shp, nbytes=nb)

        stream_info = assess_safetensors_direct_stream({"format": "safetensors", "tensors": tensor_metas})
        fam_info = classify_model_family({"format": "safetensors", "metadata": meta, "tensors": tensor_metas})
        return {
            "direct_stream_eligible": bool(stream_info["eligible"]),
            "native_qtypes": tuple(stream_info["qtypes"]),
            "upcast_fp32": bool(stream_info["upcast_fp32"]),
            "model_family": str(fam_info["family"]),
        }
    except Exception:
        return {
            "direct_stream_eligible": False,
            "native_qtypes": (),
            "upcast_fp32": False,
            "model_family": "",
        }


def _inspect_gguf_brief(src: Path) -> dict[str, Any]:
    """Header-only GGUF inspection for native qtypes & structural model family."""
    try:
        manifest = _scan_gguf_file(src)
        qtypes: set[int] = set()
        for dt_name in (manifest.quant_summary or {}):
            qt = resolve_native_qtype(dt_name)
            if qt is not None:
                qtypes.add(int(qt))
        fam_info = classify_model_family(manifest)
        return {
            "native_qtypes": tuple(sorted(qtypes)),
            "upcast_fp32": False,
            "direct_stream_eligible": False,
            "model_family": str(fam_info["family"]),
        }
    except Exception:
        return {
            "native_qtypes": (),
            "upcast_fp32": False,
            "direct_stream_eligible": False,
            "model_family": "",
        }


def _summarize_bridge_tensors_routing(
    src_fmt: str,
    tensor_metas: Mapping[str, TensorMeta],
) -> dict[str, Any]:
    stream_info = assess_safetensors_direct_stream({"format": "safetensors", "tensors": tensor_metas})
    fam_info = classify_model_family({"format": src_fmt, "tensors": tensor_metas})
    return {
        "direct_stream_eligible": bool(stream_info["eligible"]),
        "native_qtypes": tuple(stream_info["qtypes"]),
        "upcast_fp32": bool(stream_info["upcast_fp32"]),
        "model_family": str(fam_info["family"]),
    }


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(dest: Path, text: str) -> None:
    _atomic_write_bytes(dest, text.encode("utf-8"))


def _write_safetensors_atomic(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]]
    | Sequence[tuple[str, str, tuple[int, ...], bytes]],
) -> int:
    """Atomically write lossless F32/F16/BF16 tensors in `.safetensors` format.

    Each tensor tuple holds `(dtype, shape, raw_le_bytes)` (mapping value) or
    `(name, dtype, shape, raw_le_bytes)` (sequence entry). Returns total bytes
    written to `path`.
    """
    items: list[tuple[str, str, tuple[int, ...], bytes]] = []
    if isinstance(tensors, Mapping):
        for name in sorted(tensors.keys()):
            dt, shape, raw = tensors[name]
            items.append((str(name), str(dt).upper(), tuple(int(d) for d in shape), bytes(raw)))
    else:
        for name, dt, shape, raw in tensors:
            items.append((str(name), str(dt).upper(), tuple(int(d) for d in shape), bytes(raw)))
        items.sort(key=lambda row: row[0])

    if not items:
        raise ValueError("Cannot write empty safetensors file (zero convertible float tensors)")

    header: dict[str, Any] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for name, dt, shape, raw in items:
        canon_dt, _qt = normalize_native_dtype(dt)
        if canon_dt not in _ST_ALLOWED_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for tensor {name!r}")
        dt = canon_dt
        bpe, _np_dt = _ST_ALLOWED_DTYPES[dt]
        if any(d < 0 for d in shape):
            raise ValueError(f"Negative dimension in shape {shape} for tensor {name!r}")
        numel = int(math.prod(shape)) if shape else 1
        expected = numel * bpe
        if len(raw) != expected:
            raise ValueError(
                f"Tensor {name!r} byte length mismatch: got {len(raw)}, expected {expected} "
                f"for dtype={dt} shape={shape}"
            )
        end = offset + len(raw)
        header[name] = {
            "dtype": dt,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    total_written = 8 + len(hdr_bytes) + offset
    try:
        with tmp.open("wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for chunk in payload_parts:
                fh.write(chunk)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return total_written


def _validate_safetensors_cache(st_path: Path) -> tuple[bool, int]:
    if not st_path.is_file():
        return False, 0
    try:
        fsize = int(st_path.stat().st_size)
        if fsize < 10:
            return False, 0
        _meta, hdr, data_off = _read_st_header_only(st_path)
        if not hdr:
            return False, 0
        max_end = 0
        for entry in hdr.values():
            if not isinstance(entry, Mapping):
                return False, 0
            offs = entry.get("data_offsets")
            if not isinstance(offs, list) or len(offs) != 2:
                return False, 0
            end_off = int(offs[1])
            if end_off < int(offs[0]) or int(offs[0]) < 0:
                return False, 0
            if end_off > max_end:
                max_end = end_off
        if data_off + max_end > fsize:
            return False, 0
        return True, len(hdr)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False, 0


def _compute_fingerprint(source_root: Path, shard_paths: Sequence[Path]) -> str:
    h = hashlib.sha256(_BRIDGE_FINGERPRINT_TAG)
    root_res = source_root.resolve(strict=False)
    for sp in sorted(shard_paths, key=lambda p: p.as_posix()):
        sp_res = sp.resolve(strict=False)
        try:
            rel = sp_res.relative_to(root_res).as_posix()
        except ValueError:
            rel = sp.name
        st = sp.stat()
        fsize = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(struct.pack("<QQ", fsize, mtime_ns))
        with sp.open("rb") as fh:
            head = fh.read(_FP_SAMPLE_BYTES)
            h.update(head)
            if fsize > _FP_SAMPLE_BYTES:
                tail_pos = max(0, fsize - _FP_SAMPLE_BYTES)
                fh.seek(tail_pos)
                tail = fh.read(_FP_SAMPLE_BYTES)
                h.update(tail)
    return h.hexdigest()


def _copy_sidecar_files(model_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if model_dir.resolve(strict=False) == target_dir.resolve(strict=False):
        return
    for fname in _COPY_SIDECAR_FILES:
        src = model_dir / fname
        if src.is_file():
            dst = target_dir / fname
            if not dst.is_file() or int(src.stat().st_size) != int(dst.stat().st_size) or int(src.stat().st_mtime_ns) > int(dst.stat().st_mtime_ns):
                tmp = target_dir / f".{fname}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dst)
                except Exception:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise


def _extract_special_token_strings(model_dir: Path) -> set[str]:
    specials = set(_KNOWN_SPECIAL_TOKENS)
    cfg_path = model_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        return specials
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return specials
    if not isinstance(cfg, Mapping):
        return specials
    for key in ("bos_token", "eos_token", "unk_token", "pad_token"):
        val = cfg.get(key)
        if isinstance(val, str) and val:
            specials.add(val)
        elif isinstance(val, Mapping):
            content = val.get("content")
            if isinstance(content, str) and content:
                specials.add(content)
    at_dec = cfg.get("added_tokens_decoder")
    if isinstance(at_dec, Mapping):
        for entry in at_dec.values():
            if isinstance(entry, Mapping) and entry.get("special") and isinstance(entry.get("content"), str):
                specials.add(entry["content"])
    return specials


def _parse_merges_txt(merges_path: Path) -> list[list[str]]:
    if not merges_path.is_file():
        return []
    merges: list[list[str]] = []
    text = merges_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#version") or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) == 2:
            merges.append([parts[0], parts[1]])
    return merges


def resolve_or_build_tokenizer_json(model_path: Path, target_dir: Path) -> Path | None:
    """Return existing `tokenizer.json` or synthesize one from `vocab.json` (+ `merges.txt`)."""
    mp = Path(model_path)
    td = Path(target_dir)
    model_dir = mp if mp.is_dir() else mp.parent

    direct = model_dir / "tokenizer.json"
    if direct.is_file():
        return direct

    vocab_path = model_dir / "vocab.json"
    if not vocab_path.is_file():
        cached_tok = td / "tokenizer.json"
        return cached_tok if cached_tok.is_file() else None

    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(raw_vocab, Mapping) or not raw_vocab:
        return None
    vocab: dict[str, int] = {}
    for tok_str, tid in raw_vocab.items():
        if isinstance(tok_str, str):
            vocab[tok_str] = int(tid)
    if not vocab:
        return None

    merges_path = model_dir / "merges.txt"
    merges = _parse_merges_txt(merges_path)

    specials = _extract_special_token_strings(model_dir)
    added_tokens: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tok_str in specials and tid >= 0 and tid not in seen_ids:
            added_tokens.append({"id": int(tid), "content": tok_str, "special": True})
            seen_ids.add(int(tid))

    # Build minimal HF tokenizer.json accepted directly by nexus_tokenizer_load_hf_json.
    doc: dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "unk_token": "<unk>" if "<unk>" in vocab else None,
            "vocab": vocab,
            "merges": merges,
        },
    }
    out_path = td / "tokenizer.json"
    _atomic_write_text(out_path, json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    return out_path


def _write_inferred_config_if_missing(
    model_dir: Path,
    target_dir: Path,
    tensor_metas: Mapping[str, TensorMeta],
) -> None:
    if (model_dir / "config.json").is_file() or (target_dir / "config.json").is_file():
        return
    geom = _infer_geom_from_tensors(tensor_metas)
    if geom["num_layers"] <= 0 or geom["hidden_dim"] <= 0:
        return
    cfg: dict[str, Any] = {
        "model_type": "nexus_bridged",
        "num_hidden_layers": int(geom["num_layers"]),
        "hidden_size": int(geom["hidden_dim"]),
    }
    if geom["inter_dim"] > 0:
        cfg["intermediate_size"] = int(geom["inter_dim"])
    if geom["vocab_size"] > 0:
        cfg["vocab_size"] = int(geom["vocab_size"])
    if geom["num_heads"] > 0:
        cfg["num_attention_heads"] = int(geom["num_heads"])
    if geom["num_kv_heads"] > 0:
        cfg["num_key_value_heads"] = int(geom["num_kv_heads"])
    if geom["head_dim"] > 0:
        cfg["head_dim"] = int(geom["head_dim"])
    has_lm_head = any(
        k in tensor_metas
        for k in ("lm_head.weight", "language_model.lm_head.weight", "llm.lm_head.weight", "output.weight")
    )
    if not has_lm_head:
        cfg["tie_word_embeddings"] = True
    _atomic_write_text(target_dir / "config.json", json.dumps(cfg, indent=2))


# ---------------------------------------------------------------------------
# Pure-Python Safe PyTorch Zip / Pickle Storage Reader (no `torch` required)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _StorageType:
    dtype: str
    itemsize: int
    np_dtype: np.dtype[Any]


_PT_FLOAT_STORAGE = _StorageType("F32", 4, np.dtype("<f4"))
_PT_HALF_STORAGE = _StorageType("F16", 2, np.dtype("<f2"))
_PT_BFLOAT16_STORAGE = _StorageType("BF16", 2, np.dtype("<u2"))


@dataclass
class _RawStorage:
    storage_type: _StorageType
    data: bytes
    byteorder: str = "little"


@dataclass
class _BridgeTensor:
    storage: _RawStorage
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    def to_st_entry(self) -> tuple[str, tuple[int, ...], bytes]:
        st = self.storage.storage_type
        numel = int(math.prod(self.shape)) if self.shape else 1
        raw = self.storage.data
        itemsize = st.itemsize
        off_bytes = int(self.storage_offset) * itemsize
        if off_bytes < 0 or off_bytes > len(raw):
            raise ValueError("PyTorch tensor storage_offset out of bounds")

        # Determine contiguous C-order strides for zero-copy fast path.
        expected_stride: list[int] = [1] * len(self.shape)
        acc = 1
        for i in range(len(self.shape) - 1, -1, -1):
            expected_stride[i] = acc
            acc *= self.shape[i]
        is_contig = (len(self.stride) == len(self.shape)) and all(
            (d <= 1 or s == e) for d, s, e in zip(self.shape, self.stride, expected_stride)
        )
        need_bytes = numel * itemsize
        if is_contig and self.storage.byteorder == "little" and off_bytes + need_bytes <= len(raw):
            return st.dtype, self.shape, raw[off_bytes : off_bytes + need_bytes]

        src_dt = st.np_dtype.newbyteorder(">") if self.storage.byteorder == "big" else st.np_dtype
        byte_strides = tuple(int(s) * itemsize for s in self.stride)
        # Validate max reachable byte offset before constructing strided view.
        if numel > 0:
            max_rel = 0
            for d, bs in zip(self.shape, byte_strides):
                if bs < 0:
                    raise ValueError("Negative tensor stride unsupported in pure-Python PyTorch reader")
                max_rel += (d - 1) * bs
            if off_bytes + max_rel + itemsize > len(raw):
                raise ValueError("PyTorch strided tensor extends past storage payload")
        arr = np.ndarray(
            shape=self.shape,
            dtype=src_dt,
            buffer=raw,
            offset=off_bytes,
            strides=byte_strides if self.shape else (),
        )
        out = np.ascontiguousarray(arr, dtype=st.np_dtype)
        return st.dtype, self.shape, out.tobytes()


def _safe_rebuild_tensor(
    storage: _RawStorage,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
) -> _BridgeTensor:
    if not isinstance(storage, _RawStorage):
        raise pickle.UnpicklingError("Invalid storage object in _rebuild_tensor")
    return _BridgeTensor(
        storage=storage,
        storage_offset=int(storage_offset),
        shape=tuple(int(x) for x in size),
        stride=tuple(int(x) for x in stride),
    )


def _safe_rebuild_tensor_v2(
    storage: _RawStorage,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: Any = False,
    backward_hooks: Any = None,
    *_extra: Any,
) -> _BridgeTensor:
    del requires_grad, backward_hooks
    return _safe_rebuild_tensor(storage, storage_offset, size, stride)


def _safe_load_from_bytes(_raw: bytes) -> Any:
    raise pickle.UnpicklingError(
        "torch.storage._load_from_bytes is blocked in pure-Python safe mode"
    )


_SAFE_PT_GLOBALS: dict[tuple[str, str], Any] = {
    ("torch._utils", "_rebuild_tensor_v2"): _safe_rebuild_tensor_v2,
    ("torch._utils", "_rebuild_tensor"): _safe_rebuild_tensor,
    ("torch", "FloatStorage"): _PT_FLOAT_STORAGE,
    ("torch", "HalfStorage"): _PT_HALF_STORAGE,
    ("torch", "BFloat16Storage"): _PT_BFLOAT16_STORAGE,
    ("collections", "OrderedDict"): OrderedDict,
    ("builtins", "OrderedDict"): OrderedDict,
    ("torch.storage", "_load_from_bytes"): _safe_load_from_bytes,
}


class _SafePyTorchUnpickler(pickle.Unpickler):
    def __init__(self, file_obj: BinaryIO, zf: zipfile.ZipFile, data_prefix: str, byteorder: str) -> None:
        super().__init__(file_obj)
        self._zf = zf
        self._names = set(zf.namelist())
        self._data_prefix = data_prefix
        self._byteorder = byteorder

    def find_class(self, module: str, name: str) -> Any:
        # Handle alias module lookup ("OrderedDict" at top level) strictly via allowlist.
        if (module, name) in _SAFE_PT_GLOBALS:
            return _SAFE_PT_GLOBALS[(module, name)]
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")

    def persistent_load(self, pid: Any) -> _RawStorage:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_id: {pid!r}")
        st_type = pid[1]
        if not isinstance(st_type, _StorageType):
            raise pickle.UnpicklingError(f"Disallowed PyTorch storage type: {st_type!r}")
        key = str(pid[2])
        if not key or "/" in key or "\\" in key or ".." in key:
            raise pickle.UnpicklingError(f"Unsafe storage key in PyTorch archive: {key!r}")
        numel = int(pid[4])
        if numel < 0:
            raise pickle.UnpicklingError(f"Invalid negative storage size: {numel}")
        member = f"{self._data_prefix}{key}"
        if member not in self._names:
            raise pickle.UnpicklingError(f"Missing storage member {member!r} in PyTorch archive")
        raw = self._zf.read(member)
        need = numel * st_type.itemsize
        if len(raw) < need:
            raise pickle.UnpicklingError(
                f"Storage member {member!r} truncated: got {len(raw)} bytes, need {need}"
            )
        return _RawStorage(storage_type=st_type, data=raw[:need], byteorder=self._byteorder)


def _unwrap_state_dict(obj: Any) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected state dict mapping in PyTorch checkpoint, got {type(obj).__name__}")
    for wrap_key in ("state_dict", "model"):
        inner = obj.get(wrap_key)
        if isinstance(inner, Mapping) and inner:
            return inner
    return obj


def _load_pytorch_zip_pure_python(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Safely load F32/F16/BF16 tensors from a PyTorch zip checkpoint without `torch`."""
    if not zipfile.is_zipfile(path):
        raise ValueError(
            f"PyTorch file {path} is not a zip-serialized checkpoint; install PyTorch to convert legacy formats"
        )
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_members = sorted(n for n in names if n == "data.pkl" or n.endswith("/data.pkl"))
        if not pkl_members:
            raise ValueError(f"PyTorch zip archive {path} lacks data.pkl")
        pkl_name = pkl_members[0]
        prefix = pkl_name[: -len("data.pkl")]
        data_prefix = f"{prefix}data/"
        byteorder = "little"
        bo_name = f"{prefix}byteorder"
        if bo_name in names:
            bo_txt = zf.read(bo_name).decode("ascii", errors="ignore").strip().lower()
            if bo_txt in ("little", "big"):
                byteorder = bo_txt
        pkl_bytes = zf.read(pkl_name)
        unpickler = _SafePyTorchUnpickler(io.BytesIO(pkl_bytes), zf, data_prefix, byteorder)
        obj = unpickler.load()

    sd = _unwrap_state_dict(obj)
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for k, v in sd.items():
        if isinstance(v, _BridgeTensor):
            out[str(k)] = v.to_st_entry()
    return out


def _torch_tensor_to_st_entry(tensor: Any, torch_mod: Any) -> Optional[tuple[str, tuple[int, ...], bytes]]:
    if not isinstance(tensor, torch_mod.Tensor):
        return None
    t = tensor.detach().cpu().contiguous()
    shape = tuple(int(d) for d in t.shape)
    if t.dtype == torch_mod.float32:
        return "F32", shape, t.numpy().astype("<f4", copy=False).tobytes()
    if t.dtype == torch_mod.float16:
        return "F16", shape, t.numpy().astype("<f2", copy=False).tobytes()
    if t.dtype == torch_mod.bfloat16:
        if hasattr(torch_mod, "uint16"):
            raw = t.view(torch_mod.uint16).numpy().astype("<u2", copy=False).tobytes()
        else:
            raw = t.view(torch_mod.int16).numpy().astype("<i2", copy=False).tobytes()
        return "BF16", shape, raw
    return None


def _load_pytorch_shards(shard_paths: Sequence[Path]) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    torch_mod: Any = None
    try:
        import torch  # type: ignore[import-not-found]

        torch_mod = torch
    except Exception:
        torch_mod = None

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for sp in shard_paths:
        loaded_via_torch = False
        if torch_mod is not None:
            try:
                obj = torch_mod.load(str(sp), map_location="cpu", weights_only=True)
                sd = _unwrap_state_dict(obj)
                for k, v in sd.items():
                    entry = _torch_tensor_to_st_entry(v, torch_mod)
                    if entry is not None:
                        tensors[str(k)] = entry
                loaded_via_torch = True
            except Exception:
                loaded_via_torch = False
        if not loaded_via_torch:
            tensors.update(_load_pytorch_zip_pure_python(sp))
    return tensors


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Initializer Extractor (no `onnx` package required)
# ---------------------------------------------------------------------------
def _extract_onnx_tensor_proto(
    f: BinaryIO,
    end_pos: int,
    onnx_path: Path,
) -> Optional[tuple[str, str, tuple[int, ...], bytes]]:
    dims: list[int] = []
    dtype_id = 0
    name = ""
    raw_offset = 0
    raw_len = 0
    float_data_vals: list[bytes] = []
    int32_data_vals: list[int] = []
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
                pi, pe = 0, len(packed)
                while pi < pe:
                    d, pi = _decode_varint_bytes(packed, pi, pe)
                    dims.append(int(d))
            else:
                _skip_proto_field(f, wtype, end_pos)
        elif fnum == 2 and wtype == 0:
            dtype_id = int(_read_varint_stream(f, end_pos) or 0)
        elif fnum == 4:
            if wtype == 5:
                chunk = f.read(4)
                if len(chunk) == 4:
                    float_data_vals.append(chunk)
            elif wtype == 2:
                ln = _read_varint_stream(f, end_pos)
                if ln is not None and ln >= 0:
                    avail = max(0, end_pos - f.tell())
                    raw_f = f.read(min(int(ln), avail))
                    float_data_vals.append(raw_f)
            else:
                _skip_proto_field(f, wtype, end_pos)
        elif fnum == 5:
            if wtype == 0:
                iv = _read_varint_stream(f, end_pos)
                if iv is not None:
                    int32_data_vals.append(int(iv))
            elif wtype == 2:
                packed = _read_len_delim_small(f, end_pos, limit=128 * 1024 * 1024)
                pi, pe = 0, len(packed)
                while pi < pe:
                    iv, pi = _decode_varint_bytes(packed, pi, pe)
                    int32_data_vals.append(int(iv))
            else:
                _skip_proto_field(f, wtype, end_pos)
        elif fnum == 8 and wtype == 2:
            name = _read_len_delim_small(f, end_pos, limit=8192).decode("utf-8", errors="replace")
        elif fnum == 9 and wtype == 2:
            ln = _read_varint_stream(f, end_pos)
            if ln is not None and ln >= 0:
                raw_offset = f.tell()
                raw_len = int(ln)
                f.seek(min(end_pos, raw_offset + raw_len))
        elif fnum == 13 and wtype == 2:
            blob = _read_len_delim_small(f, end_pos, limit=16384)
            ek, ev = _parse_onnx_string_pair(blob)
            if ek:
                ext_kv[ek] = ev
        elif fnum == 14 and wtype == 0:
            data_location = int(_read_varint_stream(f, end_pos) or 0)
        else:
            _skip_proto_field(f, wtype, end_pos)

    f.seek(end_pos)
    if not name or dtype_id not in (1, 10, 16):
        return None
    dt_name, bpe, _np_dt = _ONNX_DTYPE_MAP[dtype_id]
    shape = tuple(dims)
    numel = int(math.prod(shape)) if shape else 1
    expected = numel * bpe

    raw_bytes: bytes
    if data_location == 1 or "location" in ext_kv:
        ext_loc = ext_kv.get("location", "")
        if not ext_loc:
            raise ValueError(f"ONNX external tensor {name!r} missing location")
        base_dir = onnx_path.parent.resolve(strict=False)
        ext_path = (base_dir / ext_loc).resolve(strict=False)
        try:
            ext_path.relative_to(base_dir)
        except ValueError as exc:
            raise ValueError(f"ONNX external tensor {name!r} escapes model directory: {ext_loc!r}") from exc
        if not ext_path.is_file():
            raise ValueError(f"ONNX external data file not found: {ext_path}")
        ext_off = int(ext_kv.get("offset", "0") or 0)
        ext_len = int(ext_kv.get("length", str(expected)) or expected)
        if ext_off < 0 or ext_len < 0:
            raise ValueError(f"ONNX external tensor {name!r} has negative offset/length")
        with ext_path.open("rb") as ef:
            ef.seek(ext_off)
            raw_bytes = ef.read(ext_len)
    elif raw_len > 0:
        cur = f.tell()
        f.seek(raw_offset)
        raw_bytes = f.read(raw_len)
        f.seek(cur)
    elif dtype_id == 1 and float_data_vals:
        raw_bytes = b"".join(float_data_vals)
    elif dtype_id in (10, 16) and int32_data_vals:
        raw_bytes = struct.pack(f"<{len(int32_data_vals)}H", *(v & 0xFFFF for v in int32_data_vals))
    else:
        return None

    if len(raw_bytes) != expected:
        raise ValueError(
            f"ONNX initializer {name!r} size mismatch: got {len(raw_bytes)}, expected {expected}"
        )
    return name, dt_name, shape, raw_bytes


def _load_onnx_initializers(onnx_path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    fsize = int(onnx_path.stat().st_size)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    with onnx_path.open("rb") as f:
        while f.tell() < fsize:
            tag = _read_varint_stream(f, fsize)
            if tag is None:
                break
            fnum, wtype = tag >> 3, tag & 7
            if fnum == 7 and wtype == 2:
                g_len = _read_varint_stream(f, fsize)
                if g_len is None:
                    break
                g_end = min(fsize, f.tell() + int(g_len))
                while f.tell() < g_end:
                    gtag = _read_varint_stream(f, g_end)
                    if gtag is None:
                        break
                    gfnum, gwtype = gtag >> 3, gtag & 7
                    if gfnum == 5 and gwtype == 2:
                        t_len = _read_varint_stream(f, g_end)
                        if t_len is None:
                            break
                        t_end = min(g_end, f.tell() + int(t_len))
                        extracted = _extract_onnx_tensor_proto(f, t_end, onnx_path)
                        if extracted is not None:
                            name, dt, shape, raw = extracted
                            tensors[name] = (dt, shape, raw)
                    else:
                        _skip_proto_field(f, gwtype, g_end)
                f.seek(g_end)
            else:
                _skip_proto_field(f, wtype, fsize)
    return tensors


# ---------------------------------------------------------------------------
# NumPy / MLX (.npz) Loader
# ---------------------------------------------------------------------------
def _load_npz_shards(shard_paths: Sequence[Path]) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for sp in shard_paths:
        with np.load(sp, allow_pickle=False) as archive:
            for key in archive.files:
                arr = archive[key]
                shape = tuple(int(d) for d in arr.shape)
                dt_name = str(arr.dtype.name).lower()
                if arr.dtype == np.float32:
                    tensors[key] = ("F32", shape, np.ascontiguousarray(arr, dtype="<f4").tobytes())
                elif arr.dtype == np.float16:
                    tensors[key] = ("F16", shape, np.ascontiguousarray(arr, dtype="<f2").tobytes())
                elif dt_name == "bfloat16":
                    tensors[key] = ("BF16", shape, np.ascontiguousarray(arr).view("<u2").tobytes())
                elif arr.dtype == np.uint16 and ("bf16" in key.lower() or "bfloat16" in key.lower()):
                    tensors[key] = ("BF16", shape, np.ascontiguousarray(arr, dtype="<u2").tobytes())
                # Non-float metadata arrays are skipped cleanly.
    return tensors


def _discover_pytorch_shards(p: Path) -> tuple[Path, list[Path]]:
    if p.is_file():
        if p.name.lower() == "pytorch_model.bin.index.json":
            idx = json.loads(p.read_text(encoding="utf-8"))
            seen: set[str] = set()
            shards: list[Path] = []
            for rel in idx.get("weight_map", {}).values():
                sp = (p.parent / str(rel)).resolve(strict=False)
                key = str(sp)
                if key not in seen and sp.is_file():
                    seen.add(key)
                    shards.append(sp)
            if not shards:
                raise ValueError(f"No PyTorch shards resolved from index {p}")
            return p.parent, shards
        return p.parent, [p]

    idx_file = p / "pytorch_model.bin.index.json"
    if idx_file.is_file():
        return _discover_pytorch_shards(idx_file)
    shards = sorted(
        s for s in (*p.glob("*.pt"), *p.glob("*.pth"), *p.glob("*.bin")) if s.is_file()
    )
    if not shards:
        raise ValueError(f"No PyTorch checkpoint shards found in {p}")
    return p, shards


def _discover_onnx_shards(p: Path) -> tuple[Path, Path, list[Path]]:
    onnx_file = p if p.is_file() else sorted(p.glob("*.onnx"))[0]
    model_dir = onnx_file.parent
    shards = [onnx_file]
    companion = Path(f"{onnx_file}.data")
    if companion.is_file():
        shards.append(companion)
    for ext_f in sorted(model_dir.glob("*.onnx.data")):
        if ext_f.resolve(strict=False) != companion.resolve(strict=False):
            shards.append(ext_f)
    return model_dir, onnx_file, shards


def _discover_npz_shards(p: Path) -> tuple[Path, list[Path]]:
    if p.is_file():
        return p.parent, [p]
    shards = sorted(s for s in p.glob("*.npz") if s.is_file())
    if not shards:
        raise ValueError(f"No .npz shards found in {p}")
    return p, shards


def _tensors_to_meta(
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
) -> dict[str, TensorMeta]:
    return {
        name: TensorMeta(name=name, dtype=dt, shape=shape, nbytes=len(raw))
        for name, (dt, shape, raw) in tensors.items()
    }


def _resolve_passthrough_tokenizer(model_path: Path, cache_root: Path) -> Path | None:
    model_dir = model_path if model_path.is_dir() else model_path.parent
    if (model_dir / "tokenizer.json").is_file():
        return model_dir / "tokenizer.json"
    if not (model_dir / "vocab.json").is_file():
        return None
    fp_inputs = [model_dir / "vocab.json"]
    if (model_dir / "merges.txt").is_file():
        fp_inputs.append(model_dir / "merges.txt")
    tok_fp = _compute_fingerprint(model_dir, fp_inputs)[:24]
    tok_dir = cache_root / f"tok_{tok_fp}"
    return resolve_or_build_tokenizer_json(model_path, tok_dir)


def resolve_native_model_source(
    model_path: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> ResolvedModelSource:
    """Resolve any supported model checkpoint to a native C++20 runtime source.

    - `.gguf` -> passthrough (`native_format="gguf"`, zero conversion)
    - `.safetensors`, `.safetensors.index.json`, or dir with `*.safetensors`
      -> passthrough (`native_format="safetensors"`, zero conversion)
    - `.pt` / `.pth` / `.bin` / `pytorch_model.bin.index.json` -> bridged via
      `torch.load(..., weights_only=True)` or pure-Python safe zip/pickle reader
    - `.onnx` -> bridged via pure-Python protobuf initializer extractor
    - `.npz` -> bridged via `np.load(..., allow_pickle=False)`
    """
    src = Path(model_path).expanduser().resolve(strict=False)
    if not src.exists():
        raise ValueError(f"Model path does not exist: {src}")

    cache_root = Path(cache_dir).expanduser().resolve(strict=False) if cache_dir is not None else _DEFAULT_CACHE_ROOT
    low_name = src.name.lower()

    # 1. Native GGUF passthrough
    if src.is_file() and src.suffix.lower() == ".gguf":
        brief = _inspect_gguf_brief(src)
        return ResolvedModelSource(
            source_path=src,
            source_format="gguf",
            native_path=src,
            native_format="gguf",
            tokenizer_path=None,
            from_cache=False,
            tensor_count=0,
            converted_bytes=0,
            upcast_fp32=bool(brief["upcast_fp32"]),
            native_qtypes=tuple(brief["native_qtypes"]),
            direct_stream_eligible=bool(brief["direct_stream_eligible"]),
            model_family=str(brief["model_family"]),
        )

    # 2. Native Safetensors / index passthrough
    if src.is_file() and (
        src.suffix.lower() == ".safetensors" or low_name.endswith(".safetensors.index.json")
    ):
        tok_p = _resolve_passthrough_tokenizer(src, cache_root)
        brief = _inspect_safetensors_header_brief(src)
        return ResolvedModelSource(
            source_path=src,
            source_format="safetensors",
            native_path=src,
            native_format="safetensors",
            tokenizer_path=tok_p,
            from_cache=False,
            tensor_count=0,
            converted_bytes=0,
            upcast_fp32=bool(brief["upcast_fp32"]),
            native_qtypes=tuple(brief["native_qtypes"]),
            direct_stream_eligible=bool(brief["direct_stream_eligible"]),
            model_family=str(brief["model_family"]),
        )

    # 3. Directory routing
    if src.is_dir():
        st_idx = sorted(src.glob("*.safetensors.index.json"))
        st_files = sorted(src.glob("*.safetensors"))
        if st_idx or st_files:
            tok_p = _resolve_passthrough_tokenizer(src, cache_root)
            brief = _inspect_safetensors_header_brief(src)
            return ResolvedModelSource(
                source_path=src,
                source_format="safetensors",
                native_path=src,
                native_format="safetensors",
                tokenizer_path=tok_p,
                from_cache=False,
                tensor_count=0,
                converted_bytes=0,
                upcast_fp32=bool(brief["upcast_fp32"]),
                native_qtypes=tuple(brief["native_qtypes"]),
                direct_stream_eligible=bool(brief["direct_stream_eligible"]),
                model_family=str(brief["model_family"]),
            )
        ggufs = sorted(src.glob("*.gguf"))
        if ggufs:
            brief = _inspect_gguf_brief(ggufs[0])
            return ResolvedModelSource(
                source_path=src,
                source_format="gguf",
                native_path=ggufs[0],
                native_format="gguf",
                tokenizer_path=None,
                from_cache=False,
                tensor_count=0,
                converted_bytes=0,
                upcast_fp32=bool(brief["upcast_fp32"]),
                native_qtypes=tuple(brief["native_qtypes"]),
                direct_stream_eligible=bool(brief["direct_stream_eligible"]),
                model_family=str(brief["model_family"]),
            )
        if (src / "pytorch_model.bin.index.json").is_file() or any(
            (*src.glob("*.pt"), *src.glob("*.pth"), *src.glob("*.bin"))
        ):
            src_fmt = "pytorch"
            model_dir, shards = _discover_pytorch_shards(src)
            loader = lambda: _load_pytorch_shards(shards)
        elif any(src.glob("*.onnx")):
            src_fmt = "onnx"
            model_dir, onnx_file, shards = _discover_onnx_shards(src)
            loader = lambda: _load_onnx_initializers(onnx_file)
        elif any(src.glob("*.npz")):
            src_fmt = "npz"
            model_dir, shards = _discover_npz_shards(src)
            loader = lambda: _load_npz_shards(shards)
        else:
            raise ValueError(f"Unsupported or empty model directory: {src}")
    elif src.is_file() and (
        src.suffix.lower() in (".pt", ".pth", ".bin")
        or low_name == "pytorch_model.bin.index.json"
    ):
        src_fmt = "pytorch"
        model_dir, shards = _discover_pytorch_shards(src)
        loader = lambda: _load_pytorch_shards(shards)
    elif src.is_file() and src.suffix.lower() == ".onnx":
        src_fmt = "onnx"
        model_dir, onnx_file, shards = _discover_onnx_shards(src)
        loader = lambda: _load_onnx_initializers(onnx_file)
    elif src.is_file() and src.suffix.lower() == ".npz":
        src_fmt = "npz"
        model_dir, shards = _discover_npz_shards(src)
        loader = lambda: _load_npz_shards(shards)
    else:
        raise ValueError(f"Unsupported model source format: {src}")

    fp = _compute_fingerprint(model_dir, shards)
    target_dir = cache_root / fp
    cached_st = target_dir / _CACHE_ST_NAME
    valid_hit, hit_count = _validate_safetensors_cache(cached_st)
    if valid_hit:
        _copy_sidecar_files(model_dir, target_dir)
        tok_p = resolve_or_build_tokenizer_json(model_dir, target_dir)
        brief = _inspect_safetensors_header_brief(target_dir)
        return ResolvedModelSource(
            source_path=src,
            source_format=src_fmt,
            native_path=cached_st,
            native_format="safetensors",
            tokenizer_path=tok_p,
            from_cache=True,
            tensor_count=hit_count,
            converted_bytes=int(cached_st.stat().st_size),
            upcast_fp32=bool(brief["upcast_fp32"]),
            native_qtypes=tuple(brief["native_qtypes"]),
            direct_stream_eligible=bool(brief["direct_stream_eligible"]),
            model_family=str(brief["model_family"]),
        )

    tensors = loader()
    if not tensors:
        raise ValueError(f"No convertible F32/F16/BF16 tensors found in {src_fmt} source: {src}")
    target_dir.mkdir(parents=True, exist_ok=True)
    written_bytes = _write_safetensors_atomic(cached_st, tensors)
    _copy_sidecar_files(model_dir, target_dir)
    t_metas = _tensors_to_meta(tensors)
    _write_inferred_config_if_missing(model_dir, target_dir, t_metas)
    tok_p = resolve_or_build_tokenizer_json(model_dir, target_dir)
    brief = _summarize_bridge_tensors_routing(src_fmt, t_metas)
    return ResolvedModelSource(
        source_path=src,
        source_format=src_fmt,
        native_path=cached_st,
        native_format="safetensors",
        tokenizer_path=tok_p,
        from_cache=False,
        tensor_count=len(tensors),
        converted_bytes=int(written_bytes),
        upcast_fp32=bool(brief["upcast_fp32"]),
        native_qtypes=tuple(brief["native_qtypes"]),
        direct_stream_eligible=bool(brief["direct_stream_eligible"]),
        model_family=str(brief["model_family"]),
    )


_BRIDGE_QUANT_ROUTING: dict[str, dict[str, Any]] = {
    "awq": {
        "scheme": "int4_zero_point",
        "layout": "qweight+qzeros+scales",
        "target_native_format": "q4_k_or_f16",
        "zero_point": True,
        "direct_native": False,
        "dequant_formula": "(unpack_u4(qweight) - unpack_u4(qzeros)) * scales",
    },
    "gptq": {
        "scheme": "int4_group_index",
        "layout": "qweight+qzeros+scales+g_idx",
        "target_native_format": "q4_k_or_f16",
        "zero_point": True,
        "direct_native": False,
        "dequant_formula": "(unpack_u4(qweight) - (unpack_u4(qzeros[g_idx]) + 1)) * scales[g_idx]",
    },
    "fp8_safetensors": {
        "scheme": "fp8_block_scaled",
        "layout": "F8_E4M3+weight_scale_inv",
        "target_native_format": "q8_0_or_bf16",
        "zero_point": False,
        "direct_native": False,
        "dequant_formula": "fp8_e4m3_to_f32(w) * weight_scale_inv[block]",
    },
    "bitnet_158b": {
        "scheme": "ternary_158b",
        "layout": "I2_S {-1,0,1} + scale",
        "target_native_format": "i2_s_ternary_tmac",
        "zero_point": False,
        "direct_native": True,
        "dequant_formula": "ternary_code_to_s8(w) * scale",
    },
    "mxfp4": {
        "scheme": "ocp_mxfp4_e2m1_ue8m0",
        "layout": "block32: e(u8 UE8M0) + qs[16](E2M1)",
        "target_native_format": "NEXUS_QTYPE_MXFP4(39)",
        "block_elems": 32,
        "block_bytes": 17,
        "native_qtype": 39,
        "zero_point": False,
        "direct_native": True,
        "dequant_formula": "0.0 if e == 255 else e2m1_lut(nibble) * ldexp(1.0, int(e) - 127)  # e==255 guarded to 0.0",
    },
}


def detect_quantized_checkpoint_format(source: Any) -> dict[str, Any]:
    """Structurally detect AWQ, GPTQ, FP8, BitNet-1.58b, or OCP MXFP4 checkpoints.

    Accepts a filesystem path (`.safetensors`, HF dir, `.gguf`), a dict with
    `tensors`/`metadata`, a mapping of tensor name -> metadata, or a sequence
    of tensor names. Zero model-brand hardcoding.
    """
    meta: dict[str, Any] = {}
    tensor_map: Any = ()
    dtypes: list[str] = []

    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if p.is_dir():
            cfg_p = p / "config.json"
            if cfg_p.is_file():
                try:
                    loaded_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if isinstance(loaded_cfg, Mapping):
                        meta.update(loaded_cfg)
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            idx_p, st_files = _find_safetensors_in_dir(p)
            t_dict: dict[str, dict[str, Any]] = {}
            scan_files = st_files[:4]
            if idx_p is not None:
                try:
                    idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
                    wm = idx_obj.get("weight_map", {})
                    if isinstance(wm, Mapping):
                        for k in wm:
                            t_dict[str(k)] = {}
                        seen: set[str] = set()
                        for rel in wm.values():
                            sp = (idx_p.parent / str(rel)).resolve(strict=False)
                            if str(sp) not in seen and sp.is_file():
                                seen.add(str(sp))
                                scan_files.append(sp)
                                if len(scan_files) >= 4:
                                    break
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            for sp in scan_files:
                if not sp.is_file():
                    continue
                try:
                    s_meta, s_hdr, _ = _read_st_header_only(sp)
                    if isinstance(s_meta, Mapping):
                        for mk, mv in s_meta.items():
                            meta.setdefault(str(mk), mv)
                    for tname, entry in s_hdr.items():
                        if isinstance(entry, Mapping):
                            dt_val = str(entry.get("dtype", ""))
                            t_dict[str(tname)] = {"dtype": dt_val}
                            if dt_val:
                                dtypes.append(dt_val)
                except Exception:
                    continue
            tensor_map = t_dict
        elif p.is_file() and p.suffix.lower() == ".safetensors":
            t_dict = {}
            try:
                s_meta, s_hdr, _ = _read_st_header_only(p)
                if isinstance(s_meta, Mapping):
                    meta.update(s_meta)
                for tname, entry in s_hdr.items():
                    if isinstance(entry, Mapping):
                        dt_val = str(entry.get("dtype", ""))
                        t_dict[str(tname)] = {"dtype": dt_val}
                        if dt_val:
                            dtypes.append(dt_val)
            except Exception:
                pass
            cfg_p = p.parent / "config.json"
            if cfg_p.is_file():
                try:
                    loaded_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if isinstance(loaded_cfg, Mapping):
                        for mk, mv in loaded_cfg.items():
                            meta.setdefault(str(mk), mv)
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            tensor_map = t_dict
        elif p.is_file() and p.suffix.lower() == ".gguf":
            try:
                manifest = _scan_gguf_file(p)
                meta.update(manifest.metadata or {})
                dtypes.extend(str(k) for k in (manifest.quant_summary or {}).keys())
            except Exception:
                pass
            tensor_map = {}
    elif isinstance(source, Mapping):
        if "tensors" in source and isinstance(source["tensors"], (Mapping, list, tuple)):
            tensor_map = source["tensors"]
            raw_m = source.get("metadata")
            if isinstance(raw_m, Mapping):
                meta.update(raw_m)
            for mk in ("quantization_config", "quant_method", "is_ternary"):
                if mk in source and mk not in meta:
                    meta[mk] = source[mk]
            raw_d = source.get("dtypes")
            if isinstance(raw_d, (list, tuple, set)):
                dtypes.extend(str(x) for x in raw_d)
        else:
            tensor_map = source
    else:
        tensor_map = list(source) if source is not None else []

    return detect_quant_format_from_tensors(tensor_map, metadata=meta, dtypes=dtypes)


def build_quant_format_bridge_meta(source: Any) -> dict[str, Any]:
    """Return structural bridge metadata & dequant contract for AWQ/GPTQ/FP8/BitNet/MXFP4."""
    det = detect_quantized_checkpoint_format(source)
    qfmt = str(det["quant_format"])
    route = dict(
        _BRIDGE_QUANT_ROUTING.get(
            qfmt,
            {
                "scheme": "standard_float_or_ggml",
                "layout": "passthrough",
                "target_native_format": "passthrough",
                "zero_point": False,
                "direct_native": True,
                "dequant_formula": "identity",
            },
        )
    )
    return {
        **det,
        "bridge": route,
    }


__all__ = [
    "MODEL_FAMILIES",
    "ResolvedModelSource",
    "assess_safetensors_direct_stream",
    "build_quant_format_bridge_meta",
    "classify_model_family",
    "detect_quantized_checkpoint_format",
    "is_direct_native_dtype",
    "is_safetensors_direct_stream_eligible",
    "normalize_native_dtype",
    "resolve_native_model_source",
    "resolve_native_qtype",
    "resolve_or_build_tokenizer_json",
    "route_dtype_native",
]
