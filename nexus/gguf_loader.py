"""Zero-dependency pure-Python GGUF v2/v3 reader and v3 writer.

Supports lazy memory-mapped / seek-based tensor reads without loading entire
model files into RAM, exact GGML block-size accounting across all common float
and quantized formats, and nested metadata arrays.
"""
from __future__ import annotations

import math
import mmap
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence, Union

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    NXQ4_H = 40
    NXQ2_H = 41
    Q2_0 = 42
    NXQ2_E8 = 43
    NXQ_MIX = 44


# Exact GGML quantization block table: (elements_per_block, bytes_per_block)
GGML_BLOCK_TABLE: dict[int, tuple[int, int]] = {
    int(GGMLType.F32): (1, 4),
    int(GGMLType.F16): (1, 2),
    int(GGMLType.Q4_0): (32, 18),
    int(GGMLType.Q4_1): (32, 20),
    int(GGMLType.Q5_0): (32, 22),
    int(GGMLType.Q5_1): (32, 24),
    int(GGMLType.Q8_0): (32, 34),
    int(GGMLType.Q8_1): (32, 36),
    int(GGMLType.Q2_K): (256, 84),
    int(GGMLType.Q3_K): (256, 110),
    int(GGMLType.Q4_K): (256, 144),
    int(GGMLType.Q5_K): (256, 176),
    int(GGMLType.Q6_K): (256, 210),
    int(GGMLType.Q8_K): (256, 292),
    int(GGMLType.IQ2_XXS): (256, 66),
    int(GGMLType.IQ2_XS): (256, 74),
    int(GGMLType.IQ3_XXS): (256, 98),
    int(GGMLType.IQ1_S): (256, 50),
    int(GGMLType.IQ4_NL): (32, 18),
    int(GGMLType.IQ3_S): (256, 110),
    int(GGMLType.IQ2_S): (256, 82),
    int(GGMLType.IQ4_XS): (256, 136),
    int(GGMLType.I8): (1, 1),
    int(GGMLType.I16): (1, 2),
    int(GGMLType.I32): (1, 4),
    int(GGMLType.I64): (1, 8),
    int(GGMLType.F64): (1, 8),
    int(GGMLType.IQ1_M): (256, 56),
    int(GGMLType.BF16): (1, 2),
    int(GGMLType.NXQ4_H): (32, 18),
    int(GGMLType.NXQ2_H): (32, 10),
    int(GGMLType.Q2_0): (64, 18),
    int(GGMLType.NXQ2_E8): (32, 10),
}

_SCALAR_STRUCTS: dict[int, struct.Struct] = {
    int(GGUFValueType.UINT8): struct.Struct("<B"),
    int(GGUFValueType.INT8): struct.Struct("<b"),
    int(GGUFValueType.UINT16): struct.Struct("<H"),
    int(GGUFValueType.INT16): struct.Struct("<h"),
    int(GGUFValueType.UINT32): struct.Struct("<I"),
    int(GGUFValueType.INT32): struct.Struct("<i"),
    int(GGUFValueType.FLOAT32): struct.Struct("<f"),
    int(GGUFValueType.BOOL): struct.Struct("<?"),
    int(GGUFValueType.UINT64): struct.Struct("<Q"),
    int(GGUFValueType.INT64): struct.Struct("<q"),
    int(GGUFValueType.FLOAT64): struct.Struct("<d"),
}


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    return ((offset + alignment - 1) // alignment) * alignment


def ggml_type_name(ggml_type: int) -> str:
    try:
        return GGMLType(int(ggml_type)).name
    except ValueError:
        return f"UNKNOWN_{int(ggml_type)}"


def tensor_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    """Compute exact byte size of a tensor from GGUF dimensions and GGML type."""
    tid = int(ggml_type)
    if tid not in GGML_BLOCK_TABLE:
        raise ValueError(f"Unsupported GGML tensor type: {tid}")
    blk_elems, blk_bytes = GGML_BLOCK_TABLE[tid]
    if not dims:
        return 0
    row_elems = int(dims[0])
    n_rows = int(math.prod(int(d) for d in dims[1:])) if len(dims) > 1 else 1
    if row_elems == 0 or n_rows == 0:
        return 0
    if row_elems % blk_elems != 0:
        raise ValueError(
            f"Innermost dimension {row_elems} is not divisible by block size {blk_elems} "
            f"for {ggml_type_name(tid)}"
        )
    return n_rows * (row_elems // blk_elems) * blk_bytes


@dataclass(frozen=True, slots=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: GGMLType | int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return ggml_type_name(int(self.ggml_type))

    @property
    def numel(self) -> int:
        return int(math.prod(self.dims)) if self.dims else 0


class GGUFReader:
    """Lazy zero-dependency GGUF v2/v3 reader backed by mmap (with seek fallback)."""

    def __init__(self, path: str | os.PathLike[str], *, use_mmap: bool = True) -> None:
        self.path = Path(path)
        self._file: BinaryIO = open(self.path, "rb")
        self._mmap: mmap.mmap | None = None
        self.file_size = os.fstat(self._file.fileno()).st_size

        self.version: int = 0
        self.tensor_count: int = 0
        self.kv_count: int = 0
        self.metadata: dict[str, Any] = {}
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self.tensors: dict[str, GGUFTensorInfo] = {}

        try:
            self._parse_header()
            if use_mmap and self.file_size > 0:
                try:
                    self._mmap = mmap.mmap(self._file.fileno(), length=0, access=mmap.ACCESS_READ)
                except (OSError, ValueError):
                    self._mmap = None
        except Exception:
            self.close()
            raise

    def _read_exact(self, n: int) -> bytes:
        data = self._file.read(n)
        if len(data) != n:
            raise EOFError(f"Unexpected EOF while reading GGUF {self.path}: wanted {n}, got {len(data)}")
        return data

    def _read_str(self) -> str:
        (length,) = struct.unpack("<Q", self._read_exact(8))
        raw = self._read_exact(length)
        return raw.decode("utf-8", errors="replace")

    def _read_value(self, vtype: int) -> Any:
        if vtype in _SCALAR_STRUCTS:
            return _SCALAR_STRUCTS[vtype].unpack(self._read_exact(_SCALAR_STRUCTS[vtype].size))[0]
        if vtype == int(GGUFValueType.STRING):
            return self._read_str()
        if vtype == int(GGUFValueType.ARRAY):
            (elem_type, count) = struct.unpack("<IQ", self._read_exact(12))
            if elem_type in _SCALAR_STRUCTS:
                st = _SCALAR_STRUCTS[elem_type]
                blob = self._read_exact(st.size * count)
                return [item[0] for item in st.iter_unpack(blob)]
            return [self._read_value(elem_type) for _ in range(count)]
        raise ValueError(f"Unknown GGUF metadata value type: {vtype}")

    def _parse_header(self) -> None:
        magic = self._read_exact(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {self.path}")
        self.version, self.tensor_count, self.kv_count = struct.unpack("<IQQ", self._read_exact(20))
        if self.version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {self.version} (expected 2 or 3)")

        for _ in range(self.kv_count):
            key = self._read_str()
            (vtype,) = struct.unpack("<I", self._read_exact(4))
            self.metadata[key] = self._read_value(vtype)

        align = self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        self.alignment = int(align) if int(align) > 0 else GGUF_DEFAULT_ALIGNMENT

        raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(self.tensor_count):
            name = self._read_str()
            (n_dims,) = struct.unpack("<I", self._read_exact(4))
            dims = struct.unpack(f"<{n_dims}Q", self._read_exact(8 * n_dims))
            (gtype, offset) = struct.unpack("<IQ", self._read_exact(12))
            raw_infos.append((name, tuple(int(d) for d in dims), int(gtype), int(offset)))

        self.data_offset = _align_up(self._file.tell(), self.alignment)
        for name, dims, gtype, offset in raw_infos:
            try:
                t_enum: GGMLType | int = GGMLType(gtype)
            except ValueError:
                t_enum = gtype
            nb = tensor_nbytes(dims, gtype)
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims=dims,
                ggml_type=t_enum,
                offset=offset,
                nbytes=nb,
            )

    def read_tensor_info(self, name: str) -> GGUFTensorInfo:
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not found in {self.path}")
        return self.tensors[name]

    def read_tensor_view(self, name: str) -> memoryview:
        """Return a zero-copy `memoryview` slice into mmap when mapped, else buffered bytes.

        Note: when mmap-backed, release the returned `memoryview` before calling `close()`.
        """
        info = self.read_tensor_info(name)
        start = self.data_offset + info.offset
        end = start + info.nbytes
        if end > self.file_size:
            raise ValueError(
                f"Tensor {name!r} range [{start}, {end}) exceeds file size {self.file_size}"
            )
        if self._mmap is not None:
            return memoryview(self._mmap)[start:end]
        self._file.seek(start)
        return memoryview(self._read_exact(info.nbytes))

    def read_tensor_bytes(self, name: str) -> bytes:
        info = self.read_tensor_info(name)
        start = self.data_offset + info.offset
        end = start + info.nbytes
        if end > self.file_size:
            raise ValueError(
                f"Tensor {name!r} range [{start}, {end}) exceeds file size {self.file_size}"
            )
        if self._mmap is not None:
            return bytes(self._mmap[start:end])
        self._file.seek(start)
        return self._read_exact(info.nbytes)

    def read_tensor_slice(self, name: str, byte_offset: int, byte_len: int) -> bytes:
        """Read an arbitrary sub-range of a tensor without loading the whole tensor."""
        info = self.read_tensor_info(name)
        off = int(byte_offset)
        ln = int(byte_len)
        if off < 0 or ln < 0 or off + ln > info.nbytes:
            raise ValueError(f"Slice [{off}, {off + ln}) out of bounds for {name!r} ({info.nbytes} B)")
        start = self.data_offset + info.offset + off
        end = start + ln
        if end > self.file_size:
            raise ValueError(f"Tensor slice {name!r} range [{start}, {end}) exceeds file size {self.file_size}")
        if self._mmap is not None:
            return bytes(self._mmap[start:end])
        self._file.seek(start)
        return self._read_exact(ln)

    def tensor_file_location(self, name: str) -> tuple[Path, int, GGUFTensorInfo]:
        """Return `(shard_path, absolute_byte_offset, tensor_info)` for positional Lazy PLE reads."""
        info = self.read_tensor_info(name)
        return self.path, int(self.data_offset) + int(info.offset), info

    @classmethod
    def open_auto(
        cls,
        path: str | os.PathLike[str],
        *,
        use_mmap: bool = True,
        lazy_mmap_threshold_bytes: int = 512 * 1024 * 1024,
    ) -> GGUFReader | ShardedGGUFReader:
        """Open a single `.gguf` or auto-discover multi-shard `*-00001-of-NNNNN.gguf` splits."""
        shards = discover_gguf_shards(path)
        if len(shards) > 1:
            return ShardedGGUFReader(
                shards,
                use_mmap=use_mmap,
                lazy_mmap_threshold_bytes=lazy_mmap_threshold_bytes,
            )
        p = shards[0]
        fsize = p.stat().st_size if p.is_file() else 0
        eff_mmap = bool(use_mmap) and (lazy_mmap_threshold_bytes <= 0 or fsize <= lazy_mmap_threshold_bytes)
        return cls(p, use_mmap=eff_mmap)

    def to_quant_matrix(self, name: str) -> Any:
        """Wrap a quantized GGUF tensor directly as a `native_ffi.QuantMatrix`."""
        from .native_ffi import QuantMatrix

        info = self.read_tensor_info(name)
        if not info.dims:
            raise ValueError(f"Tensor {name!r} has empty shape")
        cols = int(info.dims[0])
        rows = int(math.prod(int(d) for d in info.dims[1:])) if len(info.dims) > 1 else 1
        raw = self.read_tensor_bytes(name)
        return QuantMatrix(raw, rows=rows, cols=cols, qtype=int(info.ggml_type))

    def list_tensors(self) -> list[GGUFTensorInfo]:
        return list(self.tensors.values())

    def summary(self) -> dict[str, Any]:
        quant_counts: Counter[str] = Counter()
        quant_bytes: Counter[str] = Counter()
        total_bytes = 0
        total_elements = 0
        for info in self.tensors.values():
            tn = info.type_name
            quant_counts[tn] += 1
            quant_bytes[tn] += info.nbytes
            total_bytes += info.nbytes
            total_elements += info.numel

        arch = self.metadata.get("general.architecture", "unknown")
        model_name = self.metadata.get("general.name", self.path.stem)
        arch_profile_dict: Optional[dict[str, Any]] = None
        try:
            from .universal_adapter import detect_checkpoint_architecture

            arch_profile_dict = detect_checkpoint_architecture(
                list(self.tensors.keys()),
                self.metadata,
                quant_breakdown={k: {"tensors": quant_counts[k], "bytes": quant_bytes[k]} for k in quant_counts},
            ).to_dict()
        except Exception:
            arch_profile_dict = None
        return {
            "path": str(self.path),
            "format": "gguf",
            "version": self.version,
            "alignment": self.alignment,
            "architecture": arch,
            "name": model_name,
            "tensor_count": len(self.tensors),
            "kv_count": len(self.metadata),
            "total_param_bytes": total_bytes,
            "total_elements": total_elements,
            "quant_breakdown": {
                k: {"tensors": quant_counts[k], "bytes": quant_bytes[k]}
                for k in sorted(quant_counts)
            },
            "metadata_keys": sorted(self.metadata.keys()),
            "architecture_profile": arch_profile_dict,
        }

    def close(self) -> None:
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        if getattr(self, "_file", None) is not None and not self._file.closed:
            self._file.close()

    def __enter__(self) -> GGUFReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def discover_gguf_shards(path: str | os.PathLike[str]) -> list[Path]:
    """Return sorted sibling shard paths for `*-NNNNN-of-MMMMM.gguf`, else `[Path(path)]`."""
    p = Path(path)
    m = _SHARD_RE.match(p.name)
    if not m:
        return [p]
    stem, _idx_s, total_s = m.group(1), m.group(2), m.group(3)
    total = int(total_s)
    if total <= 1:
        return [p]
    parent = p.parent
    shards: list[Path] = []
    for i in range(1, total + 1):
        cand = parent / f"{stem}-{i:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            shards.append(cand)
    return shards if shards else [p]


class ShardedGGUFReader:
    """Unified zero-bloat reader across multi-shard GGUF v2/v3 checkpoints."""

    def __init__(
        self,
        paths: Sequence[str | os.PathLike[str]],
        *,
        use_mmap: bool = True,
        lazy_mmap_threshold_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if not paths:
            raise ValueError("ShardedGGUFReader requires at least one shard path")
        self.paths: list[Path] = [Path(x) for x in paths]
        self.path: Path = self.paths[0]
        self.readers: list[GGUFReader] = []
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.tensor_shards: dict[str, int] = {}
        self.metadata: dict[str, Any] = {}
        try:
            for si, sp in enumerate(self.paths):
                sz = sp.stat().st_size if sp.is_file() else 0
                eff_mmap = bool(use_mmap) and (lazy_mmap_threshold_bytes <= 0 or sz <= lazy_mmap_threshold_bytes)
                r = GGUFReader(sp, use_mmap=eff_mmap)
                self.readers.append(r)
                if si == 0:
                    self.metadata.update(r.metadata)
                else:
                    for k, v in r.metadata.items():
                        self.metadata.setdefault(k, v)
                for name, info in r.tensors.items():
                    if name not in self.tensors:
                        self.tensors[name] = info
                        self.tensor_shards[name] = si
            self.metadata["split.count"] = len(self.readers)
        except Exception:
            self.close()
            raise

    @property
    def shard_count(self) -> int:
        return len(self.readers)

    def _reader_for(self, name: str) -> GGUFReader:
        if name not in self.tensor_shards:
            raise KeyError(f"Tensor {name!r} not found across {len(self.readers)} GGUF shard(s)")
        return self.readers[self.tensor_shards[name]]

    def read_tensor_info(self, name: str) -> GGUFTensorInfo:
        return self._reader_for(name).read_tensor_info(name)

    def read_tensor_view(self, name: str) -> memoryview:
        return self._reader_for(name).read_tensor_view(name)

    def read_tensor_bytes(self, name: str) -> bytes:
        return self._reader_for(name).read_tensor_bytes(name)

    def read_tensor_slice(self, name: str, byte_offset: int, byte_len: int) -> bytes:
        return self._reader_for(name).read_tensor_slice(name, byte_offset, byte_len)

    def tensor_file_location(self, name: str) -> tuple[Path, int, GGUFTensorInfo]:
        return self._reader_for(name).tensor_file_location(name)

    def to_quant_matrix(self, name: str) -> Any:
        return self._reader_for(name).to_quant_matrix(name)

    def list_tensors(self) -> list[GGUFTensorInfo]:
        return list(self.tensors.values())

    def summary(self) -> dict[str, Any]:
        quant_counts: Counter[str] = Counter()
        quant_bytes: Counter[str] = Counter()
        total_bytes = 0
        total_elements = 0
        for info in self.tensors.values():
            tn = info.type_name
            quant_counts[tn] += 1
            quant_bytes[tn] += info.nbytes
            total_bytes += info.nbytes
            total_elements += info.numel
        arch = self.metadata.get("general.architecture", "unknown")
        model_name = self.metadata.get("general.name", self.path.stem)
        arch_profile_dict: dict[str, Any] | None = None
        try:
            from .universal_adapter import detect_checkpoint_architecture

            arch_profile_dict = detect_checkpoint_architecture(
                list(self.tensors.keys()),
                self.metadata,
                quant_breakdown={k: {"tensors": quant_counts[k], "bytes": quant_bytes[k]} for k in quant_counts},
            ).to_dict()
        except Exception:
            arch_profile_dict = None
        return {
            "path": str(self.path),
            "format": "gguf_sharded",
            "shard_count": len(self.readers),
            "shards": [str(p) for p in self.paths],
            "version": self.readers[0].version,
            "alignment": self.readers[0].alignment,
            "architecture": arch,
            "name": model_name,
            "tensor_count": len(self.tensors),
            "kv_count": len(self.metadata),
            "total_param_bytes": total_bytes,
            "total_elements": total_elements,
            "quant_breakdown": {
                k: {"tensors": quant_counts[k], "bytes": quant_bytes[k]}
                for k in sorted(quant_counts)
            },
            "metadata_keys": sorted(self.metadata.keys()),
            "architecture_profile": arch_profile_dict,
        }

    def close(self) -> None:
        for r in getattr(self, "readers", ()):
            try:
                r.close()
            except Exception:
                pass
        self.readers = []

    def __enter__(self) -> ShardedGGUFReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        if getattr(self, "_file", None) is not None and not self._file.closed:
            self._file.close()

    def __enter__(self) -> GGUFReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# GGUF v3 Writer Helper
# ---------------------------------------------------------------------------
def _encode_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer_value_type(val: Any) -> tuple[GGUFValueType, Any]:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], (GGUFValueType, int)):
        return GGUFValueType(int(val[0])), val[1]
    if isinstance(val, bool):
        return GGUFValueType.BOOL, val
    if isinstance(val, int):
        if 0 <= val <= 0xFFFFFFFF:
            return GGUFValueType.UINT32, val
        if -0x80000000 <= val < 0:
            return GGUFValueType.INT32, val
        if val >= 0:
            return GGUFValueType.UINT64, val
        return GGUFValueType.INT64, val
    if isinstance(val, float):
        return GGUFValueType.FLOAT32, val
    if isinstance(val, str):
        return GGUFValueType.STRING, val
    if isinstance(val, (list, tuple)):
        return GGUFValueType.ARRAY, list(val)
    raise TypeError(f"Unsupported GGUF metadata value type: {type(val)!r}")


def _encode_value(vtype: GGUFValueType, val: Any) -> bytes:
    iv = int(vtype)
    if iv in _SCALAR_STRUCTS:
        return _SCALAR_STRUCTS[iv].pack(val)
    if vtype == GGUFValueType.STRING:
        return _encode_str(str(val))
    if vtype == GGUFValueType.ARRAY:
        items = list(val)
        if not items:
            return struct.pack("<IQ", int(GGUFValueType.UINT8), 0)
        first_t, _ = _infer_value_type(items[0])
        buf = bytearray(struct.pack("<IQ", int(first_t), len(items)))
        for item in items:
            it_t, it_v = _infer_value_type(item)
            if it_t != first_t:
                raise TypeError(f"GGUF array must be homogeneous (got {first_t.name} and {it_t.name})")
            buf.extend(_encode_value(it_t, it_v))
        return bytes(buf)
    raise ValueError(f"Cannot encode GGUF value type: {vtype!r}")


TensorEntry = Union[
    tuple[str, Sequence[int], Union[GGMLType, int], bytes],
    tuple[Sequence[int], Union[GGMLType, int], bytes],
]


def write_gguf_v3(
    path: str | os.PathLike[str],
    metadata: Mapping[str, Any],
    tensors: Sequence[tuple[str, Sequence[int], int | GGMLType, bytes]]
    | Mapping[str, tuple[Sequence[int], int | GGMLType, bytes]],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a compliant aligned GGUF v3 binary file.

    Args:
        path: Output `.gguf` file path.
        metadata: Mapping of key -> value (or `(GGUFValueType, value)`).
        tensors: Either a list of `(name, shape, ggml_type, raw_bytes)` tuples or
            a dict `{name: (shape, ggml_type, raw_bytes)}`.
        alignment: Tensor payload alignment in bytes (default 32).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    align = max(1, int(alignment))

    meta = dict(metadata)
    if "general.alignment" not in meta:
        meta["general.alignment"] = align
    else:
        align = max(1, int(meta["general.alignment"][1] if isinstance(meta["general.alignment"], tuple) else meta["general.alignment"]))

    if isinstance(tensors, Mapping):
        norm_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
            (str(name), tuple(int(d) for d in spec[0]), int(spec[1]), bytes(spec[2]))
            for name, spec in tensors.items()
        ]
    else:
        norm_tensors = [
            (str(name), tuple(int(d) for d in shape), int(gtype), bytes(raw))
            for name, shape, gtype, raw in tensors
        ]

    # Compute relative aligned offsets for each tensor payload
    rel_offsets: list[int] = []
    cursor = 0
    for name, dims, gtype, raw in norm_tensors:
        expected = tensor_nbytes(dims, gtype)
        if len(raw) != expected:
            raise ValueError(
                f"Tensor {name!r} byte length {len(raw)} != expected {expected} "
                f"for shape={dims}, type={ggml_type_name(gtype)}"
            )
        aligned_off = _align_up(cursor, align)
        rel_offsets.append(aligned_off)
        cursor = aligned_off + len(raw)

    with open(out_path, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(norm_tensors), len(meta)))

        for key, val in meta.items():
            vtype, inner = _infer_value_type(val)
            f.write(_encode_str(str(key)))
            f.write(struct.pack("<I", int(vtype)))
            f.write(_encode_value(vtype, inner))

        for (name, dims, gtype, _), rel_off in zip(norm_tensors, rel_offsets):
            f.write(_encode_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", int(gtype), int(rel_off)))

        pad_hdr = _align_up(f.tell(), align) - f.tell()
        if pad_hdr > 0:
            f.write(b"\x00" * pad_hdr)

        data_start = f.tell()
        for (_, _, _, raw), rel_off in zip(norm_tensors, rel_offsets):
            target = data_start + rel_off
            gap = target - f.tell()
            if gap > 0:
                f.write(b"\x00" * gap)
            f.write(raw)

    return out_path
