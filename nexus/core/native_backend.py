"""NEXUS v62.0 SOVEREIGNTY — Direct C++20 Native Streaming Chat Backend.

Wraps `NativeStreamingRuntime` + `NativeTokenizer` + optional `NativeVisionMmproj`
+ optional GPU V8/V7/V6/V5/V4/V3/V2/V1 hooks (`NexusStreamGpuHooksV8C` .. `C`) behind
an async, thread-safe interface matching `nexus.api.server` (`generate_chat`,
`generate_stream`, `embed`, `rerank`, `stats`, `close`).

Key features:
  - Opens `.gguf`, `.safetensors`, `.safetensors.index.json`, or HF directories.
  - Auto-attaches GPU hooks via the `V8 -> V7 -> ... -> V1 -> CPU` ladder when available.
  - Direct hidden-state embeddings (`embed` skipping `lm_head`) and cosine `rerank`.
  - Structural JSON / `json_schema` FSM logit masking via native
    `nexus_grammar_fsm_mask_logits_f32` or fallback Python mask.
  - Optional companion `draft_model_path` wired through `SpeculativePairRunner`.
  - Live multi-turn KV/SSM prefix reuse with two-tier `PrefixRadixStateVault`
    (L1 RAM `NXSS0001` via `save_state_mem`/`load_state_mem`, Tier-0 O(1) KV
    rewind via `rewind_to_pos`, and L2 disk `.nxss` persistence) plus
    `HierarchicalDocumentMemory` compact BM25 document recall.
  - Chunked prefill (`prefill_chunk_size=512` by default, override via
    `NEXUS_PREFILL_CHUNK_SIZE`) passing NULL logits on non-final chunks to skip
    intermediate RMSNorm / LM head work, with lock-free atomic cancellation.
  - Finite-checked NumPy sampling (greedy, temperature, top_k, top_p, min_p,
    repetition penalty) paired with `DegenerationGuard` and
    `StreamingTokenSanitizer(16384)`.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Mapping, Optional, Sequence

import numpy as np

from ..guard import (
    DegenerationGuard,
    NaNLogitsError,
    StreamingTokenSanitizer,
)
from ..native_ffi import (
    NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR,
    NativeStreamingRuntime,
    NativeTokenizer,
    NativeVisionMmproj,
    NexusCancelledError,
    NexusCloudHandle,
    _resolve_embed_pooling_mode,
    _stream_gpu_stats_v2_to_dict,
    _stream_gpu_stats_v3_to_dict,
    _stream_gpu_stats_v4_to_dict,
    _stream_gpu_stats_v5_to_dict,
    _stream_gpu_stats_v6_to_dict,
    _stream_gpu_stats_v7_to_dict,
    _stream_gpu_stats_v8_to_dict,
    _stream_gpu_stats_v9_to_dict,
    _stream_gpu_stats_v10_to_dict,
    cloud_available,
    load_cloud_lib,
    load_core_lib,
    make_stream_gpu_hooks_v4,
    make_stream_gpu_hooks_v5,
    make_stream_gpu_hooks_v6,
    make_stream_gpu_hooks_v7,
    make_stream_gpu_hooks_v8,
    nexus_grammar_fsm_mask_logits_f32,
    streaming_runtime_extract_embedding_f32,
)
from .bus_probe import OmnipotenceAutoProfile, compute_omnipotence_launch_profile
from .grammar_compiler import (
    GbnfGrammarCompiler,
    GrammarCompilationError,
    IncrementalGrammarEngine,
    RecursiveJsonSchemaCompiler,
)
from .tool_parser import (
    StreamingToolCallState,
    parse_tool_calls_universal,
    split_thinking_blocks,
)
from .format_bridge import ResolvedModelSource, resolve_native_model_source
from .prefix_vault import (
    FirstReadDocumentIngestor,
    HierarchicalDocumentMemory,
    PrefixRadixStateVault,
    common_prefix_len,
)
from .spec_runner import SpeculativePairRunner


def _rt_has_callable(rt: Any, method_name: str, fn_attr: str | None = None) -> bool:
    if fn_attr is not None and hasattr(rt, fn_attr):
        return getattr(rt, fn_attr) is not None and callable(getattr(rt, method_name, None))
    return callable(getattr(rt, method_name, None))


def _rt_supports_prefill_chunk(rt: Any) -> bool:
    return _rt_has_callable(rt, "prefill_chunk_f32", "_fn_prefill_chunk")


def _rt_supports_forward_last(rt: Any) -> bool:
    return _rt_has_callable(rt, "forward_last_f32", "_fn_forward_last")


def _rt_supports_save_mem(rt: Any) -> bool:
    return _rt_has_callable(rt, "save_state_mem", "_fn_save_state_mem")


def _rt_supports_load_mem(rt: Any) -> bool:
    return _rt_has_callable(rt, "load_state_mem", "_fn_load_state_mem")


def _rt_supports_rewind(rt: Any) -> bool:
    return _rt_has_callable(rt, "rewind_to_pos", "_fn_rewind_to_pos")


def _rt_supports_save_file(rt: Any) -> bool:
    return _rt_has_callable(rt, "save_state_file", "_fn_save_state_file")


def _rt_supports_load_file(rt: Any) -> bool:
    return _rt_has_callable(rt, "load_state_file", "_fn_load_state_file")


_INSTRUCTION_ROLES = frozenset({"system", "developer", "tool"})
_MIN_CHECKPOINT_TOKENS = 16


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                txt = item.get("text")
                if txt is not None:
                    parts.append(str(txt))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _normalize_stop_list(stop: str | Sequence[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,) if stop else ()
    out = [str(s) for s in stop if s]
    return tuple(out)


def _resolve_model_kind(model_path: Path) -> tuple[str, Path]:
    """Return `("gguf" | "safetensors", resolved_path)` for a model path."""
    if model_path.is_dir():
        idx_files = sorted(model_path.glob("*.safetensors.index.json"))
        if idx_files:
            return "safetensors", model_path
        st_files = sorted(model_path.glob("*.safetensors"))
        if st_files:
            return "safetensors", model_path
        gguf_files = sorted(model_path.glob("*.gguf"))
        if gguf_files:
            return "gguf", gguf_files[0]
        return "safetensors", model_path
    if model_path.suffix.lower() == ".gguf":
        return "gguf", model_path
    return "safetensors", model_path


def _resolve_tokenizer_source(
    model_path: Path,
    model_kind: str,
    resolved_model: Path,
    tokenizer_path: str | os.PathLike[str] | None,
) -> tuple[str, Path]:
    if tokenizer_path is not None:
        tp = Path(tokenizer_path)
        if tp.suffix.lower() == ".gguf":
            return "gguf", tp
        return "hf_json", tp
    if model_kind == "gguf":
        return "gguf", resolved_model
    base_dir = model_path if model_path.is_dir() else model_path.parent
    tok_json = base_dir / "tokenizer.json"
    if tok_json.is_file():
        return "hf_json", tok_json
    return "hf_json", base_dir


def _load_jinja_template(model_dir: Path) -> Optional[str]:
    jinja_file = model_dir / "chat_template.jinja"
    if jinja_file.is_file():
        try:
            text = jinja_file.read_text(encoding="utf-8").strip()
            if text:
                return text
        except OSError:
            pass
    cfg_file = model_dir / "tokenizer_config.json"
    if cfg_file.is_file():
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        tmpl = raw.get("chat_template") if isinstance(raw, Mapping) else None
        if isinstance(tmpl, str) and tmpl.strip():
            return tmpl
        if isinstance(tmpl, list):
            for entry in tmpl:
                if isinstance(entry, Mapping) and entry.get("name") == "default":
                    cand = entry.get("template")
                    if isinstance(cand, str) and cand.strip():
                        return cand
            for entry in tmpl:
                if isinstance(entry, Mapping):
                    cand = entry.get("template")
                    if isinstance(cand, str) and cand.strip():
                        return cand
    return None


def _compile_chat_template(template: Optional[str]) -> Any:
    if not template:
        return None
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        return env.from_string(template)
    except Exception:
        return None


def _sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seen_tokens: Sequence[int] = (),
    rng: Optional[np.random.Generator] = None,
) -> int:
    arr = np.asarray(logits, dtype=np.float32).ravel()
    if arr.size == 0:
        raise NaNLogitsError("Logits vector is empty")
    if not bool(np.all(np.isfinite(arr))):
        bad = int(arr.size - int(np.count_nonzero(np.isfinite(arr))))
        raise NaNLogitsError(f"Detected {bad} non-finite logit value(s)")

    work = arr.astype(np.float64, copy=True)
    pen = float(repetition_penalty)
    if pen > 0.0 and pen != 1.0 and seen_tokens:
        uniq = np.unique(np.asarray(seen_tokens, dtype=np.int64))
        valid = uniq[(uniq >= 0) & (uniq < work.size)]
        if valid.size > 0:
            vals = work[valid]
            work[valid] = np.where(vals > 0.0, vals / pen, vals * pen)

    temp = float(temperature)
    if temp <= 0.0:
        return int(np.argmax(work))

    scaled = work / temp
    n = scaled.size
    k = int(top_k)
    if 0 < k < n:
        cand_idx = np.argpartition(scaled, n - k)[n - k :]
        cand_logits = scaled[cand_idx]
    else:
        cand_idx = np.arange(n, dtype=np.int64)
        cand_logits = scaled

    max_l = float(np.max(cand_logits))
    exp_l = np.exp(cand_logits - max_l)
    denom = float(np.sum(exp_l))
    if not np.isfinite(denom) or denom <= 0.0:
        return int(np.argmax(work))
    probs = exp_l / denom

    tp = float(top_p)
    mp = float(min_p)
    if (0.0 < tp < 1.0) or (0.0 < mp < 1.0):
        order = np.argsort(probs)[::-1]
        cand_idx = cand_idx[order]
        probs = probs[order]
        if 0.0 < mp < 1.0:
            thresh = mp * float(probs[0])
            keep = probs >= thresh
            if not bool(keep[0]):
                keep[0] = True
            cand_idx = cand_idx[keep]
            probs = probs[keep]
        if 0.0 < tp < 1.0:
            csum = np.cumsum(probs)
            cut = int(np.searchsorted(csum, tp, side="left")) + 1
            cut = max(1, min(cut, probs.size))
            cand_idx = cand_idx[:cut]
            probs = probs[:cut]
        psum = float(np.sum(probs))
        if not np.isfinite(psum) or psum <= 0.0:
            return int(cand_idx[0])
        probs = probs / psum

    gen = rng if rng is not None else np.random.default_rng()
    draw = int(gen.choice(cand_idx.size, p=probs))
    return int(cand_idx[draw])


def _parse_use_gpu(use_gpu: str | bool) -> tuple[bool, bool]:
    """Return `(attempt_gpu, required_gpu)`."""
    if isinstance(use_gpu, bool):
        return use_gpu, use_gpu
    norm = str(use_gpu).strip().lower()
    if norm in ("auto", ""):
        return True, False
    if norm in ("true", "1", "yes", "on", "gpu"):
        return True, True
    if norm in ("false", "0", "no", "off", "cpu", "none"):
        return False, False
    raise ValueError(f"Invalid use_gpu value: {use_gpu!r} (expected 'auto', True, or False)")


def _longest_suffix_prefix_len(text: str, stops: Sequence[str]) -> int:
    best = 0
    for s in stops:
        max_k = min(len(text), len(s) - 1)
        for k in range(max_k, best, -1):
            if text.endswith(s[:k]):
                best = k
                break
    return best


class _IncrementalTokenDecoder:
    """Buffers split multi-byte UTF-8 token sequences while keeping O(1) steady-state decode."""

    def __init__(self, tokenizer: NativeTokenizer) -> None:
        self._tok = tokenizer
        self._pending_ids: list[int] = []

    def push(self, token_id: int) -> str:
        self._pending_ids.append(int(token_id))
        piece = self._tok.decode(self._pending_ids, skip_special=False)
        if "\ufffd" in piece and len(self._pending_ids) < 6:
            return ""
        self._pending_ids.clear()
        return piece

    def flush(self) -> str:
        if not self._pending_ids:
            return ""
        piece = self._tok.decode(self._pending_ids, skip_special=False)
        self._pending_ids.clear()
        return piece


def _wants_json_object_mask(response_format: Any) -> bool:
    if not isinstance(response_format, Mapping):
        return False
    rf_type = str(response_format.get("type", "")).strip().lower()
    return rf_type in ("json_object", "json_schema", "gbnf")


class _IncrementalGrammarMaskAdapter:
    """Adapter exposing `apply`/`advance`/`reset` over `IncrementalGrammarEngine`."""

    def __init__(self, engine: IncrementalGrammarEngine) -> None:
        self.engine = engine

    @property
    def enabled(self) -> bool:
        return True

    def reset(self) -> None:
        self.engine.reset()

    def advance(self, token_id: int) -> bool:
        return bool(self.engine.accept_token(int(token_id)))

    def advance_text(self, piece: str) -> bool:
        return bool(self.engine.accept_text(piece))

    def apply(self, logits: np.ndarray) -> np.ndarray:
        return self.engine.mask_logits(logits, native_core=load_core_lib())


def compile_json_grammar_fsm(
    response_format: Any,
    *,
    tokenizer: Any = None,
    vocab_size: int = 0,
) -> dict[str, Any]:
    """Compile `json_object`, `json_schema`, or `gbnf` `response_format` via the recursive grammar engine."""
    rf_type = ""
    if isinstance(response_format, Mapping):
        rf_type = str(response_format.get("type", "")).strip().lower()
    if rf_type not in ("json_object", "json_schema", "gbnf"):
        return {
            "ok": False,
            "enabled": False,
            "mode": rf_type or "none",
            "error": "unsupported response_format type",
        }

    eff_rf: dict[str, Any] = dict(response_format)
    if rf_type == "json_schema":
        raw_js = eff_rf.get("json_schema")
        if isinstance(raw_js, Mapping) and "schema" not in raw_js:
            eff_rf["json_schema"] = {"schema": dict(raw_js)}

    try:
        if rf_type == "gbnf":
            gtext = eff_rf.get("gbnf") or eff_rf.get("grammar")
            if not isinstance(gtext, str) or not gtext.strip():
                raise GrammarCompilationError("response_format gbnf missing grammar string")
            root_rule = str(eff_rf.get("root_rule", "root"))
            compiled = GbnfGrammarCompiler().compile(gtext, root_rule=root_rule)
            engine_name = "gbnf_thompson_nfa"
            states = ["START", "RULE", "COMPLETE"]
        else:
            if rf_type == "json_object":
                schema_obj: Any = {"type": "object"}
            else:
                raw_js = eff_rf.get("json_schema")
                if isinstance(raw_js, Mapping) and "schema" in raw_js:
                    schema_obj = raw_js["schema"]
                elif isinstance(eff_rf.get("schema"), Mapping):
                    schema_obj = dict(eff_rf["schema"])
                else:
                    schema_obj = {"type": "object"}
            compiled = RecursiveJsonSchemaCompiler().compile(schema_obj)
            engine_name = "recursive_json_schema"
            states = ["START", "IN_OBJECT", "KEY", "VALUE", "COMPLETE"]
    except GrammarCompilationError as exc:
        return {
            "ok": False,
            "enabled": False,
            "mode": rf_type,
            "error": str(exc),
        }

    eff_vsz = max(0, int(vocab_size))
    leading_mask_words: list[int] = []
    if tokenizer is not None:
        try:
            gram_eng = IncrementalGrammarEngine(
                compiled,
                tokenizer=tokenizer,
                vocab_size=(eff_vsz if eff_vsz > 0 else None),
            )
            eff_vsz = int(gram_eng.vocab_size)
            mask_arr = gram_eng.allowed_token_mask(vocab_size=eff_vsz if eff_vsz > 0 else None)
            leading_mask_words = [int(w) for w in np.asarray(mask_arr, dtype=np.uint64).tolist()]
        except Exception:
            cache = _build_json_mask_vocab_cache(tokenizer)
            if cache is not None:
                eff_vsz = int(cache["vocab_size"])
                wps_fb = (eff_vsz + 63) // 64 if eff_vsz > 0 else 0
                if wps_fb > 0:
                    bm = np.zeros(wps_fb, dtype=np.uint64)
                    for tid in cache["leading_ids"]:
                        idx = int(tid)
                        if 0 <= idx < eff_vsz:
                            bm[idx >> 6] |= np.uint64(1) << np.uint64(idx & 63)
                    leading_mask_words = [int(w) for w in bm]

    words_per_state = (eff_vsz + 63) // 64 if eff_vsz > 0 else 0
    if not leading_mask_words and words_per_state > 0:
        leading_mask_words = [0] * words_per_state

    native_core = load_core_lib()
    native_ready = bool(
        native_core is not None
        and getattr(native_core, "nexus_grammar_fsm_mask_logits_f32", None) is not None
    )
    return {
        "ok": True,
        "enabled": True,
        "mode": rf_type,
        "schema_type": str(compiled.schema_type),
        "required_keys": list(compiled.required_keys),
        "properties": list(compiled.properties),
        "states": states,
        "num_states": len(states),
        "vocab_size": eff_vsz,
        "words_per_state": words_per_state,
        "leading_mask_words": leading_mask_words,
        "leading_bitmask_words_count": len(leading_mask_words),
        "recursive": True,
        "engine": engine_name,
        "schema_hash": str(compiled.schema_hash),
        "native_fsm_kernel": native_ready,
        "fallback_mode": "python_json_fsm" if not native_ready else "native_grammar_fsm_mask_logits_f32",
    }


def _build_json_mask_vocab_cache(tokenizer: Any) -> Optional[dict[str, Any]]:
    """Lazily scan tokenizer vocab into cached leading/whitespace token index arrays."""
    if tokenizer is None:
        return None
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None
    raw_vsz = getattr(tokenizer, "vocab_size", 0)
    try:
        vocab_size = int(raw_vsz() if callable(raw_vsz) else raw_vsz)
    except Exception:
        return None
    if vocab_size <= 0:
        return None
    token_texts: list[str] = []
    leading_ids: list[int] = []
    ws_ids: list[int] = []
    for tid in range(vocab_size):
        try:
            txt = str(decode_fn([tid], skip_special=False))
        except Exception:
            try:
                txt = str(decode_fn([tid]))
            except Exception:
                return None
        token_texts.append(txt)
        if not txt:
            continue
        if txt.isspace():
            ws_ids.append(tid)
            leading_ids.append(tid)
        elif txt.lstrip().startswith("{"):
            leading_ids.append(tid)
    return {
        "vocab_size": vocab_size,
        "token_texts": token_texts,
        "leading_ids": np.asarray(leading_ids, dtype=np.int64),
        "ws_ids": np.asarray(ws_ids, dtype=np.int64),
    }


_JSON_MASK_NEG_INF = np.float32(-1e30)


class _JsonObjectLogitMask:
    """Lightweight structural logit mask for `response_format={"type": "json_object"}`.

    Lazily caches decoded token strings from the tokenizer vocabulary and tracks
    JSON start (`{`/`[`), nesting depth, string-literal, and escape state.
    Degrades to a safe no-op if the tokenizer does not expose vocab decoding.
    """

    def __init__(
        self,
        tokenizer: Any,
        eos_token_ids: Sequence[int] | frozenset[int] = (),
        *,
        vocab_cache: Optional[dict[str, Any]] = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._eos_ids = np.asarray(
            sorted({int(x) for x in eos_token_ids if int(x) >= 0}),
            dtype=np.int64,
        )
        self._cache: Optional[dict[str, Any]] = vocab_cache
        self._cache_attempted: bool = vocab_cache is not None
        self.started: bool = False
        self.complete: bool = False
        self.depth: int = 0
        self.in_string: bool = False
        self.escape: bool = False

    def _ensure_cache(self) -> Optional[dict[str, Any]]:
        if not self._cache_attempted:
            self._cache_attempted = True
            self._cache = _build_json_mask_vocab_cache(self._tokenizer)
        return self._cache

    @property
    def enabled(self) -> bool:
        return self._ensure_cache() is not None

    def get_vocab_cache(self) -> Optional[dict[str, Any]]:
        return self._ensure_cache()

    def reset(self) -> None:
        self.started = False
        self.complete = False
        self.depth = 0
        self.in_string = False
        self.escape = False

    def advance_text(self, text: str) -> None:
        for ch in text:
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"':
                self.in_string = True
            elif ch == "{" or ch == "[":
                self.started = True
                self.depth += 1
            elif ch == "}" or ch == "]":
                if self.depth > 0:
                    self.depth -= 1
                    if self.started and self.depth == 0:
                        self.complete = True

    def advance(self, token_id: int) -> None:
        cache = self._ensure_cache()
        if cache is None:
            return
        texts: list[str] = cache["token_texts"]
        idx = int(token_id)
        if 0 <= idx < len(texts):
            self.advance_text(texts[idx])

    def apply(self, logits: np.ndarray) -> np.ndarray:
        cache = self._ensure_cache()
        if cache is None:
            return logits
        if self.started and not self.complete:
            return logits
        arr = np.asarray(logits, dtype=np.float32)
        flat_size = int(arr.size)
        if flat_size <= 0:
            return arr
        if not self.started:
            allowed = cache["leading_ids"]
            if allowed.size == 0:
                return arr
            valid = allowed[(allowed >= 0) & (allowed < flat_size)]
        else:
            ws = cache["ws_ids"]
            eos = self._eos_ids
            if eos.size > 0 and ws.size > 0:
                allowed = np.concatenate((ws, eos))
            elif eos.size > 0:
                allowed = eos
            else:
                allowed = ws
            if allowed.size == 0:
                return arr
            valid = allowed[(allowed >= 0) & (allowed < flat_size)]
        if valid.size == 0:
            return arr
        native_core = load_core_lib()
        if (
            native_core is not None
            and getattr(native_core, "nexus_grammar_fsm_mask_logits_f32", None) is not None
            and flat_size <= 262144
        ):
            try:
                words = (flat_size + 63) // 64
                bm = np.zeros((1, words), dtype=np.uint64)
                for tid in valid:
                    ti = int(tid)
                    bm[0, ti >> 6] |= np.uint64(1) << np.uint64(ti & 63)
                work = np.ascontiguousarray(arr.ravel(), dtype=np.float32).copy()
                rc = nexus_grammar_fsm_mask_logits_f32(work, flat_size, 1, 0, bm, words)
                if rc == 0:
                    return work.reshape(arr.shape)
            except Exception:
                pass
        masked = np.full(flat_size, _JSON_MASK_NEG_INF, dtype=np.float32)
        src_flat = arr.ravel()
        masked[valid] = src_flat[valid]
        return masked.reshape(arr.shape)


class NativeStreamingBackend:
    """Async, thread-safe C++20 native streaming chat backend (`native_streaming_cpp20`)."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        *,
        tokenizer_path: str | os.PathLike[str] | None = None,
        ram_budget_mb: int = 0,
        vram_budget_mb: int = 0,
        stream_vram_cap_mb: int = 256,
        use_gpu: str | bool = "auto",
        gpu_endpoint: str = "gpu://opencl:0",
        max_seq_len: int = 4096,
        ring_slots: int = 2,
        prefill_chunk_size: int | None = None,
        snapshot_dir: str | os.PathLike[str] | None = None,
        prefix_ram_mb: float = 256.0,
        max_disk_mb: float = 1024.0,
        doc_storage_dir: str | os.PathLike[str] | None = None,
        kv_mode: int = 0,
        kv_codec_mode: int = 0,
        kv_ram_cache_mb: int = 0,
        kv_disk_dir: str | os.PathLike[str] | None = None,
        pinned_hot_layers: int = 0,
        head_tile_rows: int = 0,
        enable_ngram_draft: bool = True,
        eos_token_ids: Sequence[int] | None = None,
        stop_strings: Sequence[str] | None = None,
        use_guard: bool = True,
        use_sanitizer: bool = True,
        sanitizer_max_buffer_chars: int = 16384,
        max_disk_snapshots: int = 32,
        format_cache_dir: str | os.PathLike[str] | None = None,
        first_read_max_tokens: int | None = None,
        draft_model_path: str | os.PathLike[str] | None = None,
        reasoning_loop_recovery: str | None = None,
        engram_path: str | os.PathLike[str] | None = None,
        mmproj_path: str | os.PathLike[str] | None = None,
        vision_mode: str = "cpu",
        expert_profile_path: str | os.PathLike[str] | None = None,
        mla_kv_mode: str = "auto",
        disk_slot_min: int | None = None,
    ) -> None:
        self._closed = False
        self._thread_lock = threading.Lock()
        self._async_lock: Optional[asyncio.Lock] = None
        self._async_lock_loop: Optional[asyncio.AbstractEventLoop] = None

        self.model_path = Path(model_path)
        self.ram_budget_mb = max(0, int(ram_budget_mb))
        self.vram_budget_mb = max(0, int(vram_budget_mb))
        self.stream_vram_cap_mb = max(0, int(stream_vram_cap_mb))
        self.max_seq_len = max(1, int(max_seq_len))
        if prefill_chunk_size is None:
            env_cs = os.environ.get("NEXUS_PREFILL_CHUNK_SIZE", "512").strip()
            try:
                raw_cs = int(env_cs) if env_cs else 512
            except ValueError:
                raw_cs = 512
        else:
            raw_cs = int(prefill_chunk_size)
        if first_read_max_tokens is None:
            env_fr = os.environ.get("NEXUS_FIRST_READ_MAX_TOKENS", "0").strip()
            try:
                self.first_read_max_tokens = max(0, int(env_fr) if env_fr else 0)
            except ValueError:
                self.first_read_max_tokens = 0
        else:
            self.first_read_max_tokens = max(0, int(first_read_max_tokens))
        self.prefill_chunk_size = max(1, min(self.max_seq_len, raw_cs))
        self.kv_mode = int(kv_mode)
        self.kv_disk_dir = str(kv_disk_dir) if kv_disk_dir is not None else None
        self.snapshot_dir: Optional[Path] = Path(snapshot_dir) if snapshot_dir is not None else None
        self._max_disk_snapshots = max(1, int(max_disk_snapshots))
        self._default_stops = _normalize_stop_list(stop_strings)
        self.use_guard = bool(use_guard)
        self.use_sanitizer = bool(use_sanitizer)
        self.sanitizer_max_buffer_chars = max(16, int(sanitizer_max_buffer_chars))

        env_dsm = os.environ.get("NEXUS_DISK_SLOT_MIN", "512").strip()
        try:
            default_dsm = int(env_dsm) if env_dsm else 512
        except ValueError:
            default_dsm = 512
        self.disk_slot_min: int = max(1, int(disk_slot_min if disk_slot_min is not None else default_dsm))
        self.mla_kv_mode: str = str(mla_kv_mode or os.environ.get("NEXUS_MLA_KV_MODE", "auto")).strip().lower()
        self.engram_path: Optional[str] = str(engram_path) if engram_path else (os.environ.get("NEXUS_ENGRAM_PATH", "").strip() or None)
        self.mmproj_path: Optional[str] = str(mmproj_path) if mmproj_path else (os.environ.get("NEXUS_MMPROJ_PATH", "").strip() or None)
        self.vision_mode: str = str(vision_mode or os.environ.get("NEXUS_VISION_MODE", "cpu")).strip().lower()
        self.expert_profile_path: Optional[str] = (
            str(expert_profile_path)
            if expert_profile_path
            else (os.environ.get("NEXUS_EXPERT_PROFILE", "").strip() or None)
        )
        eff_recovery = (
            str(reasoning_loop_recovery).strip().lower()
            if reasoning_loop_recovery is not None
            else str(os.environ.get("NEXUS_REASONING_LOOP_RECOVERY", "recover")).strip().lower()
        )
        self.reasoning_loop_recovery: str = eff_recovery if eff_recovery in ("stop", "recover", "raise") else "recover"

        self.has_degeneration_guard = self.use_guard
        self.degeneration_guard: Optional[DegenerationGuard] = (
            DegenerationGuard(recovery=self.reasoning_loop_recovery) if self.use_guard else None
        )

        # Telemetry and prefix cache state
        self._live_token_ids: list[int] = []
        self._last_logits: Optional[np.ndarray] = None
        self._live_hits: int = 0
        self._disk_hits: int = 0
        self._misses: int = 0
        self._tokens_generated_total: int = 0
        self._requests_total: int = 0
        self._prefill_cancellations_total: int = 0
        self._dsml_tool_calls_parsed_total: int = 0
        self._reasoning_loop_recoveries_total: int = 0
        self._last_cached_tokens: int = 0
        self._active_cancel_event: Optional[threading.Event] = None
        self._last_ttft_ms: float = 0.0
        self._last_tok_per_s: float = 0.0

        self._gpu_v8_attached: bool = False
        self._gpu_v7_attached: bool = False
        self._gpu_v6_attached: bool = False
        self._gpu_v5_attached: bool = False
        self._gpu_v4_attached: bool = False
        self._gpu_v3_attached: bool = False
        self._gpu_v2_attached: bool = False
        self._gpu_v1_attached: bool = False
        self._gpu_hook_tier: str = "cpu"
        self._lora_adapters: list[dict[str, Any]] = []
        self._quest_kv_config: dict[str, Any] = {
            "enabled": False,
            "page_size": 64,
            "budget_pages": 16,
        }
        self._eagle_head_attached: bool = False
        self._tree_spec_config: dict[str, Any] = {
            "enabled": False,
            "max_k": 6,
            "max_nodes": 32,
            "min_prob": 0.25,
        }
        self._uma_zero_copy: bool = False
        self._gpu_flags: int = 0
        self._min_gpu_m: int = 1
        self._cloud: Optional[NexusCloudHandle] = None
        self._rt: Optional[NativeStreamingRuntime] = None
        self._tok: Optional[NativeTokenizer] = None
        self._mmproj: Optional[NativeVisionMmproj] = None
        self.has_vision: bool = False
        self.modalities: list[str] = ["text"]
        self._json_vocab_cache: Optional[dict[str, Any]] = None
        self._json_vocab_cache_ready: bool = False
        self.draft_model_path: Optional[str] = (
            str(draft_model_path) if draft_model_path is not None else None
        )
        self._draft_backend: Optional["NativeStreamingBackend"] = None
        self._spec_runner: Optional[SpeculativePairRunner] = None

        # Ensure native core library is probed before opening.
        load_core_lib()

        attempt_gpu, required_gpu = _parse_use_gpu(use_gpu)
        draft_path_obj = Path(self.draft_model_path) if self.draft_model_path else None
        use_draft_pair = draft_path_obj is not None and draft_path_obj.exists()
        if use_draft_pair and self.vram_budget_mb > 0:
            draft_vram_mb = max(1, int(self.vram_budget_mb * 0.30))
            target_vram_mb = max(1, self.vram_budget_mb - draft_vram_mb)
        else:
            draft_vram_mb = 0
            target_vram_mb = self.vram_budget_mb
        if use_draft_pair and self.stream_vram_cap_mb > 0:
            draft_stream_cap_mb = max(1, int(self.stream_vram_cap_mb * 0.30))
            target_stream_cap_mb = max(1, self.stream_vram_cap_mb - draft_stream_cap_mb)
        else:
            draft_stream_cap_mb = 0
            target_stream_cap_mb = self.stream_vram_cap_mb
        resolved: ResolvedModelSource = resolve_native_model_source(
            self.model_path,
            cache_dir=format_cache_dir,
        )
        self._source_format: str = str(resolved.source_format)
        self._native_format: str = str(resolved.native_format)
        self._format_from_cache: bool = bool(resolved.from_cache)
        model_kind = resolved.native_format
        resolved_model = resolved.native_path
        if tokenizer_path is not None:
            tok_kind, tok_src = _resolve_tokenizer_source(
                self.model_path, model_kind, resolved_model, tokenizer_path
            )
        elif model_kind == "gguf":
            tok_kind, tok_src = "gguf", resolved_model
        elif resolved.tokenizer_path is not None:
            tok_kind, tok_src = "hf_json", resolved.tokenizer_path
        else:
            tok_kind, tok_src = _resolve_tokenizer_source(
                self.model_path, model_kind, resolved_model, None
            )
        model_dir = self.model_path if self.model_path.is_dir() else self.model_path.parent

        try:
            open_kwargs: dict[str, Any] = {
                "max_seq_len": self.max_seq_len,
                "ring_slots": max(1, int(ring_slots)),
                "kv_mode": self.kv_mode,
                "kv_codec_mode": int(kv_codec_mode),
                "ram_budget_bytes": self.ram_budget_mb * 1024 * 1024,
                "kv_ram_cache_bytes": max(0, int(kv_ram_cache_mb)) * 1024 * 1024,
                "kv_disk_dir": self.kv_disk_dir,
                "pinned_hot_layers": max(0, int(pinned_hot_layers)),
                "head_tile_rows": max(0, int(head_tile_rows)),
                "enable_ngram_draft": bool(enable_ngram_draft),
            }
            if model_kind == "gguf":
                self._rt = NativeStreamingRuntime.open_gguf(resolved_model, **open_kwargs)
            else:
                self._rt = NativeStreamingRuntime.open_safetensors(resolved_model, **open_kwargs)

            if tok_kind == "gguf":
                self._tok = NativeTokenizer.from_gguf(tok_src)
            else:
                self._tok = NativeTokenizer.load_hf_json(tok_src)

            # v59.0 FRONTIER optional direct-IO Engram, expert profile, and mmproj vision
            if self._rt is not None and self.engram_path:
                try:
                    self._rt.attach_engram_source(self.engram_path, direct_io=True)
                except Exception:
                    pass
            if self._rt is not None and self.expert_profile_path and Path(self.expert_profile_path).is_file():
                try:
                    self._rt.load_expert_profile(self.expert_profile_path)
                except Exception:
                    pass
            if self.mmproj_path:
                mm_p = Path(self.mmproj_path)
                if mm_p.is_file():
                    self.modalities = ["text", "image"]
                    try:
                        mm_vram_b = (
                            0
                            if self.vision_mode == "cpu"
                            else max(0, target_vram_mb * 1024 * 1024 // 4)
                        )
                        self._mmproj = NativeVisionMmproj.open(
                            mm_p,
                            vision_mode=self.vision_mode,
                            vram_budget_bytes=mm_vram_b,
                        )
                        self.has_vision = True
                    except Exception:
                        self._mmproj = None
                        self.has_vision = False

            if attempt_gpu:
                self._try_attach_gpu(
                    endpoint=gpu_endpoint,
                    vram_budget_bytes=target_vram_mb * 1024 * 1024,
                    stream_vram_cap_bytes=target_stream_cap_mb * 1024 * 1024,
                    required=required_gpu,
                )

            if use_draft_pair and draft_path_obj is not None:
                try:
                    self._draft_backend = NativeStreamingBackend(
                        draft_path_obj,
                        tokenizer_path=tokenizer_path,
                        ram_budget_mb=max(0, int(self.ram_budget_mb * 0.30)) if self.ram_budget_mb > 0 else 0,
                        vram_budget_mb=draft_vram_mb,
                        stream_vram_cap_mb=draft_stream_cap_mb,
                        use_gpu=use_gpu,
                        gpu_endpoint=gpu_endpoint,
                        max_seq_len=self.max_seq_len,
                        ring_slots=max(1, int(ring_slots)),
                        kv_mode=self.kv_mode,
                        kv_codec_mode=int(kv_codec_mode),
                        enable_ngram_draft=False,
                        use_guard=False,
                        use_sanitizer=False,
                        format_cache_dir=format_cache_dir,
                        draft_model_path=None,
                    )
                    if self._rt is not None and getattr(self._draft_backend, "_rt", None) is not None:
                        try:
                            self._rt.attach_companion_draft(self._draft_backend._rt)
                        except Exception:
                            pass
                    self._spec_runner = SpeculativePairRunner(
                        target_backend=self,
                        draft_backend=self._draft_backend,
                    )
                except Exception:
                    if self._draft_backend is not None:
                        try:
                            self._draft_backend.close()
                        except Exception:
                            pass
                    self._draft_backend = None
                    self._spec_runner = None
        except Exception:
            self.close()
            raise

        specials = self._tok.special_ids() if self._tok is not None else {}
        eos_set: set[int] = set()
        if eos_token_ids is not None:
            eos_set.update(int(x) for x in eos_token_ids if int(x) >= 0)
        elif int(specials.get("eos_id", -1)) >= 0:
            eos_set.add(int(specials["eos_id"]))
        for marker in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                ids = self._tok.encode(marker, add_bos=False, add_eos=False) if self._tok is not None else []
                if len(ids) == 1 and ids[0] >= 0:
                    eos_set.add(int(ids[0]))
            except Exception:
                pass
        self._eos_token_ids: frozenset[int] = frozenset(eos_set)
        self._bos_token_id: int = int(specials.get("bos_id", -1))

        self._jinja_tmpl = _compile_chat_template(_load_jinja_template(model_dir))
        self._has_chatml: bool = self._detect_chatml()

        self._prefix_vault = PrefixRadixStateVault(
            max_ram_mb=prefix_ram_mb,
            max_disk_mb=max_disk_mb,
            disk_dir=self.snapshot_dir,
            block_size=64,
        )
        self._doc_memory = HierarchicalDocumentMemory(storage_dir=doc_storage_dir)
        self._first_read = FirstReadDocumentIngestor(self._doc_memory)

    def _detect_chatml(self) -> bool:
        if self._tok is None:
            return False
        try:
            a = self._tok.encode("<|im_start|>", add_bos=False, add_eos=False)
            b = self._tok.encode("<|im_end|>", add_bos=False, add_eos=False)
            return len(a) == 1 and len(b) == 1 and a[0] != b[0]
        except Exception:
            return False

    def _try_attach_gpu(
        self,
        *,
        endpoint: str,
        vram_budget_bytes: int,
        stream_vram_cap_bytes: int,
        required: bool,
    ) -> None:
        if self._rt is None:
            return
        if not cloud_available and load_cloud_lib() is None:
            if required:
                raise RuntimeError("GPU offload requested but nexus_cloud library is unavailable")
            return
        cloud: Optional[NexusCloudHandle] = None
        try:
            cloud = NexusCloudHandle(endpoints=endpoint)
            if (
                hasattr(cloud, "fill_stream_gpu_hooks_v3")
                and getattr(self._rt, "_fn_attach_gpu_v8", None) is not None
                and getattr(cloud, "has_gpu_v8", False)
            ):
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    hooks_v4 = make_stream_gpu_hooks_v4(cloud)
                    hooks_v5 = make_stream_gpu_hooks_v5(cloud)
                    hooks_v6 = make_stream_gpu_hooks_v6(cloud)
                    hooks_v7 = make_stream_gpu_hooks_v7(cloud)
                    hooks_v8 = make_stream_gpu_hooks_v8(cloud)
                    if hooks_v3 is not None and hooks_v8 is not None:
                        self._rt.attach_gpu_v8(
                            hooks_v3.v2.base,
                            hooks_v3.v2,
                            hooks_v3,
                            hooks_v4,
                            hooks_v5,
                            hooks_v6,
                            hooks_v7,
                            hooks_v8,
                            cloud_owner=cloud,
                        )
                        self._cloud = cloud
                        self._gpu_v8_attached = True
                        self._gpu_v7_attached = False
                        self._gpu_v6_attached = False
                        self._gpu_v5_attached = False
                        self._gpu_v4_attached = False
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v8"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if (
                hasattr(cloud, "fill_stream_gpu_hooks_v3")
                and getattr(self._rt, "_fn_attach_gpu_v7", None) is not None
                and getattr(cloud, "has_gpu_v7", False)
            ):
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    hooks_v4 = make_stream_gpu_hooks_v4(cloud)
                    hooks_v5 = make_stream_gpu_hooks_v5(cloud)
                    hooks_v6 = make_stream_gpu_hooks_v6(cloud)
                    hooks_v7 = make_stream_gpu_hooks_v7(cloud)
                    if hooks_v3 is not None and hooks_v7 is not None:
                        self._rt.attach_gpu_v7(
                            hooks_v3.v2.base,
                            hooks_v3.v2,
                            hooks_v3,
                            hooks_v4,
                            hooks_v5,
                            hooks_v6,
                            hooks_v7,
                            cloud_owner=cloud,
                        )
                        self._cloud = cloud
                        self._gpu_v7_attached = True
                        self._gpu_v6_attached = False
                        self._gpu_v5_attached = False
                        self._gpu_v4_attached = False
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v7"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if (
                hasattr(cloud, "fill_stream_gpu_hooks_v3")
                and getattr(self._rt, "_fn_attach_gpu_v6", None) is not None
                and getattr(cloud, "has_gpu_v6", False)
            ):
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    hooks_v4 = make_stream_gpu_hooks_v4(cloud)
                    hooks_v5 = make_stream_gpu_hooks_v5(cloud)
                    hooks_v6 = make_stream_gpu_hooks_v6(cloud)
                    if hooks_v3 is not None and hooks_v6 is not None:
                        self._rt.attach_gpu_v6(
                            hooks_v3.v2.base,
                            hooks_v3.v2,
                            hooks_v3,
                            hooks_v4,
                            hooks_v5,
                            hooks_v6,
                            cloud_owner=cloud,
                        )
                        self._cloud = cloud
                        self._gpu_v6_attached = True
                        self._gpu_v5_attached = False
                        self._gpu_v4_attached = False
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v6"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if (
                hasattr(cloud, "fill_stream_gpu_hooks_v3")
                and getattr(self._rt, "_fn_attach_gpu_v5", None) is not None
                and getattr(cloud, "has_gpu_v5", False)
            ):
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    hooks_v4 = make_stream_gpu_hooks_v4(cloud)
                    hooks_v5 = make_stream_gpu_hooks_v5(cloud)
                    if hooks_v3 is not None and hooks_v5 is not None:
                        self._rt.attach_gpu_v5(
                            hooks_v3.v2.base,
                            hooks_v3.v2,
                            hooks_v3,
                            hooks_v4,
                            hooks_v5,
                            cloud_owner=cloud,
                        )
                        self._cloud = cloud
                        self._gpu_v5_attached = True
                        self._gpu_v4_attached = False
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v5"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if (
                hasattr(cloud, "fill_stream_gpu_hooks_v3")
                and getattr(self._rt, "_fn_attach_gpu_v4", None) is not None
                and getattr(cloud, "has_gpu_v4", False)
            ):
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    hooks_v4 = make_stream_gpu_hooks_v4(cloud)
                    if hooks_v3 is not None and hooks_v4 is not None:
                        self._rt.attach_gpu_v4(
                            hooks_v3.v2.base,
                            hooks_v3.v2,
                            hooks_v3,
                            hooks_v4,
                            cloud_owner=cloud,
                        )
                        self._cloud = cloud
                        self._gpu_v4_attached = True
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v4"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if hasattr(cloud, "fill_stream_gpu_hooks_v3") and getattr(self._rt, "_fn_attach_gpu_v3", None) is not None:
                try:
                    hooks_v3 = cloud.fill_stream_gpu_hooks_v3(vram_budget_bytes, stream_vram_cap_bytes)
                    if hooks_v3 is not None:
                        self._rt.attach_gpu_v3(hooks_v3, cloud_owner=cloud)
                        self._cloud = cloud
                        self._gpu_v5_attached = False
                        self._gpu_v4_attached = False
                        self._gpu_v3_attached = True
                        self._gpu_v2_attached = False
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v3"
                        self._gpu_flags = int(hooks_v3.v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v3.v2.min_gpu_m))
                        return
                except Exception:
                    pass
            if getattr(self._rt, "_fn_attach_gpu_v2", None) is not None:
                try:
                    hooks_v2 = cloud.fill_stream_gpu_hooks_v2(vram_budget_bytes, stream_vram_cap_bytes)
                    if hooks_v2 is not None:
                        self._rt.attach_gpu_v2(hooks_v2, cloud_owner=cloud)
                        self._cloud = cloud
                        self._gpu_v3_attached = False
                        self._gpu_v2_attached = True
                        self._gpu_v1_attached = False
                        self._gpu_hook_tier = "v2"
                        self._gpu_flags = int(hooks_v2.flags)
                        self._uma_zero_copy = bool(
                            self._gpu_flags & NEXUS_STREAM_GPU_FLAG_ZERO_COPY_HOST_PTR
                        )
                        self._min_gpu_m = max(1, int(hooks_v2.min_gpu_m))
                        return
                except Exception:
                    pass
            hooks_v1 = cloud.fill_stream_gpu_hooks(vram_budget_bytes, stream_vram_cap_bytes)
            if hooks_v1 is not None and getattr(self._rt, "_fn_attach_gpu", None) is not None:
                self._rt.attach_gpu(hooks_v1, cloud_owner=cloud)
                self._cloud = cloud
                self._gpu_v3_attached = False
                self._gpu_v2_attached = False
                self._gpu_v1_attached = True
                self._gpu_hook_tier = "v1"
                return
            cloud.close()
            if required:
                raise RuntimeError(f"GPU offload hooks unavailable for endpoint {endpoint!r}")
        except Exception:
            if cloud is not None:
                try:
                    cloud.close()
                except Exception:
                    pass
            if required:
                raise

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_lock is None or self._async_lock_loop is not loop:
            self._async_lock = asyncio.Lock()
            self._async_lock_loop = loop
        return self._async_lock

    def cancel_active(self) -> None:
        """Lock-free cancellation hook for aborting an in-flight prefill/decode."""
        ev = self._active_cancel_event
        if ev is not None:
            ev.set()
        rt = self._rt
        if rt is not None:
            try:
                rt.set_cancel(True)
            except Exception:
                pass

    def format_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        norm_msgs = [
            {"role": str(m.get("role", "user")), "content": _flatten_content(m.get("content", ""))}
            for m in messages
        ]
        eff_think = enable_thinking
        eff_r = str(reasoning_effort).strip().lower() if reasoning_effort is not None else None
        if eff_r in ("none", "off", "disabled"):
            eff_think = False
        elif eff_think is None and os.environ.get("NEXUS_DEFAULT_THINKING", "").strip().lower() in ("off", "false", "0", "none"):
            eff_think = False
        if self._jinja_tmpl is not None:
            render_kw: dict[str, Any] = {
                "messages": norm_msgs,
                "add_generation_prompt": bool(add_generation_prompt),
            }
            if tools is not None:
                render_kw["tools"] = list(tools)
            if eff_think is not None:
                render_kw["enable_thinking"] = bool(eff_think)
            if eff_r is not None:
                render_kw["reasoning_effort"] = eff_r
            try:
                return str(self._jinja_tmpl.render(**render_kw))
            except TypeError:
                try:
                    return str(
                        self._jinja_tmpl.render(
                            messages=norm_msgs,
                            add_generation_prompt=bool(add_generation_prompt),
                        )
                    )
                except Exception:
                    pass
            except Exception:
                pass
        if self._has_chatml:
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in norm_msgs]
            if add_generation_prompt:
                if eff_think is False:
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
                else:
                    parts.append("<|im_start|>assistant\n")
            return "".join(parts)
        parts = [f"{m['role']}: {m['content']}\n" for m in norm_msgs]
        if add_generation_prompt:
            parts.append("assistant: ")
        return "".join(parts)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if self._closed or self._tok is None:
            raise RuntimeError("NativeStreamingBackend is closed")
        return self._tok.encode(text, add_bos=add_bos, add_eos=add_eos)

    def _make_json_object_mask(self) -> Optional[_JsonObjectLogitMask]:
        if self._tok is None:
            return None
        if not self._json_vocab_cache_ready:
            self._json_vocab_cache_ready = True
            self._json_vocab_cache = _build_json_mask_vocab_cache(self._tok)
        if self._json_vocab_cache is None:
            return None
        return _JsonObjectLogitMask(
            self._tok,
            self._eos_token_ids,
            vocab_cache=self._json_vocab_cache,
        )

    def _make_grammar_mask(
        self,
        response_format: Mapping[str, Any] | None,
    ) -> Optional[_IncrementalGrammarMaskAdapter | _JsonObjectLogitMask]:
        if self._tok is None or not _wants_json_object_mask(response_format):
            return None
        assert response_format is not None
        rf_type = str(response_format.get("type", "")).strip().lower()
        try:
            eng = IncrementalGrammarEngine.from_response_format(
                response_format,
                tokenizer=self._tok,
                eos_token_ids=self._eos_token_ids,
            )
            return _IncrementalGrammarMaskAdapter(eng)
        except Exception:
            if rf_type == "gbnf":
                raise
            return self._make_json_object_mask()

    def embed(
        self,
        texts: str | Sequence[str],
        pooling: str | int = "mean",
        normalize: bool = True,
    ) -> list[list[float]]:
        """Extract hidden-state embeddings directly (skipping `lm_head` when supported)."""
        items = [texts] if isinstance(texts, str) else [str(t) for t in texts]
        if not items:
            return []
        pm = _resolve_embed_pooling_mode(pooling)
        with self._thread_lock:
            if self._closed or self._rt is None or self._tok is None:
                raise RuntimeError("NativeStreamingBackend is closed")
            rt = self._rt
            tok = self._tok
            has_direct = getattr(rt, "_fn_extract_embedding", None) is not None
            has_raw_embed = callable(getattr(rt, "embed_tokens_f32", None)) and (
                getattr(rt, "_fn_embed_tokens", None) is not None
            )
            if not has_direct and not has_raw_embed:
                raise RuntimeError(
                    "NativeStreamingRuntime does not expose extract_embedding_f32 or embed_tokens_f32"
                )
            hsz = int(getattr(rt, "_hidden_dim", 0) or 0)
            if hsz <= 0:
                try:
                    hsz = int(rt.get_stats().get("hidden_dim", 0))
                except Exception:
                    hsz = 0
            out: list[list[float]] = []
            try:
                for text in items:
                    ids = tok.encode(str(text), add_bos=self._bos_token_id >= 0, add_eos=False)
                    if not ids:
                        if hsz <= 0:
                            ids = [self._bos_token_id if self._bos_token_id >= 0 else 0]
                        else:
                            out.append([0.0] * hsz)
                            continue
                    if has_direct:
                        vec = streaming_runtime_extract_embedding_f32(
                            rt,
                            ids,
                            pooling_mode=pm,
                            l2_normalize=bool(normalize),
                        )
                        arr = np.asarray(vec, dtype=np.float32).ravel()
                    else:
                        tok_emb = np.asarray(rt.embed_tokens_f32(ids), dtype=np.float32)
                        if tok_emb.ndim != 2 or tok_emb.shape[0] == 0:
                            raise RuntimeError(f"Unexpected embed_tokens_f32 shape {tok_emb.shape}")
                        if pm == 1:
                            arr = tok_emb[-1].copy()
                        elif pm == 2:
                            arr = tok_emb[0].copy()
                        else:
                            arr = np.mean(tok_emb, axis=0, dtype=np.float32)
                        if normalize:
                            norm = float(np.linalg.norm(arr))
                            if np.isfinite(norm) and norm > 1e-12:
                                arr = arr / np.float32(norm)
                    if normalize and has_direct:
                        norm = float(np.linalg.norm(arr))
                        if np.isfinite(norm) and norm > 1e-12 and abs(norm - 1.0) > 1e-3:
                            arr = arr / np.float32(norm)
                    if hsz <= 0:
                        hsz = int(arr.size)
                    out.append([float(x) for x in arr.tolist()])
            finally:
                self._live_token_ids = []
                self._last_logits = None
            return out

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score and rank `documents` against `query` via cosine similarity of embeddings."""
        docs = [str(d) for d in documents]
        if not docs:
            return []
        if top_n is not None and int(top_n) <= 0:
            return []
        vecs = self.embed([str(query), *docs], pooling="mean", normalize=True)
        q = np.asarray(vecs[0], dtype=np.float32)
        scored: list[tuple[int, float, str]] = []
        for orig_idx, doc in enumerate(docs):
            d = np.asarray(vecs[orig_idx + 1], dtype=np.float32)
            score = float(np.dot(q, d)) if (q.size == d.size and q.size > 0) else 0.0
            scored.append((orig_idx, score, doc))
        scored.sort(key=lambda item: item[1], reverse=True)
        if top_n is not None:
            scored = scored[: int(top_n)]
        return [
            {
                "index": orig_idx,
                "relevance_score": float(score),
                "document": {"text": doc},
            }
            for orig_idx, score, doc in scored
        ]

    def _checkpoint_live_state_locked(self, *, label: str = "") -> bool:
        if self._closed or self._rt is None or not self._live_token_ids:
            return False
        if self._prefix_vault.has_exact(self._live_token_ids):
            return False
        rt = self._rt
        if _rt_supports_save_mem(rt):
            try:
                blob = rt.save_state_mem()
                if blob:
                    return self._prefix_vault.put_snapshot(self._live_token_ids, blob, label=label)
            except Exception:
                pass
        if self.snapshot_dir is not None and _rt_supports_save_file(rt):
            try:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                _toks, _bc, _bd, key = self._prefix_vault._entry_identity(self._live_token_ids)
                fpath = self.snapshot_dir / f"{key}.nxss"
                tmp_path = self.snapshot_dir / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    rt.save_state_file(tmp_path)
                    os.replace(tmp_path, fpath)
                except Exception:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return False
                return self._prefix_vault.put_disk_entry(self._live_token_ids, fpath, label=label)
            except Exception:
                return False
        return False

    def _restore_vault_entry_locked(
        self,
        vault_len: int,
        vault_tier: str,
        vault_payload: bytes | Path | None,
        prompt_ids: Sequence[int],
    ) -> bool:
        if self._rt is None or vault_len <= 0 or vault_payload is None:
            return False
        rt = self._rt
        t_restore = time.perf_counter()
        try:
            if vault_tier == "tier1_ram" and isinstance(vault_payload, (bytes, bytearray, memoryview)):
                if not _rt_supports_load_mem(rt):
                    return False
                rt.load_state_mem(vault_payload)
            elif vault_tier == "tier2_disk" and isinstance(vault_payload, Path):
                if _rt_supports_load_file(rt):
                    rt.load_state_file(str(vault_payload))
                elif _rt_supports_load_mem(rt):
                    rt.load_state_mem(vault_payload.read_bytes())
                else:
                    return False
                self._disk_hits += 1
            else:
                return False
        except Exception:
            return False
        elapsed_ms = (time.perf_counter() - t_restore) * 1000.0
        self._live_token_ids = list(prompt_ids[:vault_len])
        self._last_logits = None
        self._prefix_vault.record_restore(vault_tier, vault_len, elapsed_ms)
        return True

    def _forward_chunked_no_logits_locked(
        self,
        tokens: Sequence[int],
        pos_start: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        assert self._rt is not None
        rt = self._rt
        total = len(tokens)
        if total == 0:
            return
        if _rt_supports_prefill_chunk(rt):
            offset = 0
            while offset < total:
                if cancel_event is not None and cancel_event.is_set():
                    raise NexusCancelledError("prefill cancelled before chunk")
                end = min(total, offset + self.prefill_chunk_size)
                chunk = tokens[offset:end]
                rt.prefill_chunk_f32(
                    chunk,
                    pos_start=pos_start + offset,
                    update_kv=True,
                    return_logits=False,
                )
                self._live_token_ids.extend(int(t) for t in chunk)
                offset = end
            return
        if cancel_event is not None and cancel_event.is_set():
            raise NexusCancelledError("prefill cancelled before forward_last")
        if _rt_supports_forward_last(rt):
            rt.forward_last_f32(tokens, pos_start=pos_start)
            self._live_token_ids.extend(int(t) for t in tokens)
            return
        rt.forward_f32(tokens, update_kv=True)
        self._live_token_ids.extend(int(t) for t in tokens)

    def _forward_chunked_locked(
        self,
        tokens: Sequence[int],
        pos_start: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        assert self._rt is not None
        rt = self._rt
        total = len(tokens)
        if total == 0:
            raise ValueError("Cannot prefill empty token slice")
        if _rt_supports_prefill_chunk(rt):
            offset = 0
            last_logits: Optional[np.ndarray] = None
            while offset < total:
                if cancel_event is not None and cancel_event.is_set():
                    raise NexusCancelledError("prefill cancelled before chunk")
                end = min(total, offset + self.prefill_chunk_size)
                chunk = tokens[offset:end]
                is_final = end == total
                res = rt.prefill_chunk_f32(
                    chunk,
                    pos_start=pos_start + offset,
                    update_kv=True,
                    return_logits=is_final,
                )
                self._live_token_ids.extend(int(t) for t in chunk)
                if is_final:
                    last_logits = res
                offset = end
            assert last_logits is not None
            return last_logits
        if cancel_event is not None and cancel_event.is_set():
            raise NexusCancelledError("prefill cancelled before forward_last")
        if _rt_supports_forward_last(rt):
            last_logits = rt.forward_last_f32(tokens, pos_start=pos_start)
            self._live_token_ids.extend(int(t) for t in tokens)
            return last_logits
        logits_2d = rt.forward_f32(tokens, update_kv=True)
        self._live_token_ids.extend(int(t) for t in tokens)
        return np.ascontiguousarray(logits_2d[-1], dtype=np.float32)

    def _prefill_tail_with_checkpoints_locked(
        self,
        prompt_ids: Sequence[int],
        *,
        pos_start: int,
        instruction_prefix_len: int = 0,
        checkpoint_boundaries: Sequence[tuple[int, str]] = (),
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        total = len(prompt_ids)
        merged: dict[int, str] = {}
        if _MIN_CHECKPOINT_TOKENS <= instruction_prefix_len < total:
            merged[int(instruction_prefix_len)] = "instruction_prefix"
        for b_pos, b_label in checkpoint_boundaries:
            bp = int(b_pos)
            if _MIN_CHECKPOINT_TOKENS <= bp < total:
                merged[bp] = str(b_label)
        for b_pos in sorted(merged.keys()):
            if pos_start < b_pos < total:
                self._forward_chunked_no_logits_locked(
                    prompt_ids[pos_start:b_pos],
                    pos_start,
                    cancel_event=cancel_event,
                )
                if cancel_event is None or not cancel_event.is_set():
                    self._checkpoint_live_state_locked(label=merged[b_pos])
                pos_start = b_pos
        return self._forward_chunked_locked(
            prompt_ids[pos_start:],
            pos_start,
            cancel_event=cancel_event,
        )

    def _forward_one_locked(self, token_id: int, pos: int) -> np.ndarray:
        assert self._rt is not None
        rt = self._rt
        tok_list = [int(token_id)]
        if _rt_supports_forward_last(rt):
            logits = rt.forward_last_f32(tok_list, pos_start=pos)
        elif _rt_supports_prefill_chunk(rt):
            logits = rt.prefill_chunk_f32(tok_list, pos_start=pos, update_kv=True, return_logits=True)
            assert logits is not None
        else:
            logits = np.ascontiguousarray(rt.forward_f32(tok_list, update_kv=True)[-1], dtype=np.float32)
        self._live_token_ids.append(int(token_id))
        self._last_logits = logits
        return logits

    def _prefill_with_recall(
        self,
        prompt_ids: list[int],
        *,
        instruction_prefix_len: int = 0,
        checkpoint_boundaries: Sequence[tuple[int, str]] = (),
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        with self._thread_lock:
            if self._closed or self._rt is None:
                raise RuntimeError("NativeStreamingBackend is closed")
            if not prompt_ids:
                raise ValueError("Prompt tokenized to empty sequence")
            if len(prompt_ids) > self.max_seq_len:
                raise ValueError(
                    f"Prompt length {len(prompt_ids)} exceeds max_seq_len {self.max_seq_len}"
                )

            rt = self._rt
            if cancel_event is not None and cancel_event.is_set():
                self._prefill_cancellations_total += 1
                raise NexusCancelledError("prefill cancelled before start")
            rt.set_cancel(False)

            live = self._live_token_ids
            live_len = len(live)
            p_len = len(prompt_ids)
            has_near_pre_gen = any(
                lbl == "pre_generation" and 0 <= (p_len - int(bp)) <= 32
                for bp, lbl in checkpoint_boundaries
            )
            try:
                # 1. Tier 0 Live Extend (0.0 ms restore).
                if live_len > 0 and p_len >= live_len and prompt_ids[:live_len] == live:
                    if p_len == live_len and self._last_logits is not None:
                        self._live_hits += 1
                        self._prefix_vault.record_tier0_live(live_len)
                        return self._last_logits.copy()
                    if p_len > live_len:
                        self._live_hits += 1
                        self._prefix_vault.record_tier0_live(live_len)
                        logits = self._prefill_tail_with_checkpoints_locked(
                            prompt_ids,
                            pos_start=live_len,
                            instruction_prefix_len=instruction_prefix_len,
                            checkpoint_boundaries=checkpoint_boundaries,
                            cancel_event=cancel_event,
                        )
                        self._last_logits = logits
                        if p_len >= _MIN_CHECKPOINT_TOKENS and not has_near_pre_gen:
                            self._checkpoint_live_state_locked(label="prompt_end")
                        return logits.copy()
                    if p_len == live_len and p_len > 1 and _rt_supports_rewind(rt):
                        try:
                            rc_rw = int(rt.rewind_to_pos(p_len - 1))
                        except Exception:
                            rc_rw = 0
                        if rc_rw == 1:
                            self._live_token_ids = list(prompt_ids[: p_len - 1])
                            self._last_logits = None
                            self._live_hits += 1
                            self._prefix_vault.record_tier0_rewind(p_len - 1)
                            logits = self._forward_chunked_locked(
                                prompt_ids[p_len - 1 :],
                                p_len - 1,
                                cancel_event=cancel_event,
                            )
                            self._last_logits = logits
                            if p_len >= _MIN_CHECKPOINT_TOKENS and not has_near_pre_gen:
                                self._checkpoint_live_state_locked(label="prompt_end")
                            return logits.copy()

                # 2. Tier 1 / Tier 2 PrefixRadixStateVault lookup.
                vault_len, vault_tier, vault_payload = self._prefix_vault.lookup_longest_prefix(prompt_ids)
                restored = False

                # 3. Tier 0 O(1) Live KV Rewind when live LCP beats or matches vault hit.
                lcp = common_prefix_len(live, prompt_ids)
                rewind_pos = lcp if lcp < p_len else max(0, p_len - 1)
                can_rewind = (
                    rewind_pos > 0
                    and ((lcp == p_len and p_len >= 2) or lcp >= 16 or (lcp > vault_len and lcp >= 8))
                    and lcp >= vault_len
                    and _rt_supports_rewind(rt)
                )
                if can_rewind:
                    try:
                        rc_rw = int(rt.rewind_to_pos(rewind_pos))
                    except Exception:
                        rc_rw = 0
                    if rc_rw == 1:
                        self._live_token_ids = list(prompt_ids[:rewind_pos])
                        self._last_logits = None
                        self._live_hits += 1
                        self._prefix_vault.record_tier0_rewind(rewind_pos)
                        restored = True

                # 4. Tier 1 RAM / Tier 2 Disk snapshot restore.
                if not restored and vault_len > 0 and vault_payload is not None:
                    if vault_len < p_len:
                        restored = self._restore_vault_entry_locked(
                            vault_len, vault_tier, vault_payload, prompt_ids
                        )
                    elif p_len > 1:
                        if _rt_supports_rewind(rt):
                            t_restore = time.perf_counter()
                            try:
                                if vault_tier == "tier1_ram" and isinstance(vault_payload, (bytes, bytearray, memoryview)) and _rt_supports_load_mem(rt):
                                    rt.load_state_mem(vault_payload)
                                    loaded_ok = True
                                elif vault_tier == "tier2_disk" and isinstance(vault_payload, Path):
                                    if _rt_supports_load_file(rt):
                                        rt.load_state_file(str(vault_payload))
                                        loaded_ok = True
                                    elif _rt_supports_load_mem(rt):
                                        rt.load_state_mem(vault_payload.read_bytes())
                                        loaded_ok = True
                                    else:
                                        loaded_ok = False
                                else:
                                    loaded_ok = False
                                if loaded_ok and int(rt.rewind_to_pos(p_len - 1)) == 1:
                                    elapsed_ms = (time.perf_counter() - t_restore) * 1000.0
                                    self._live_token_ids = list(prompt_ids[: p_len - 1])
                                    self._last_logits = None
                                    if vault_tier == "tier2_disk":
                                        self._disk_hits += 1
                                    self._prefix_vault.record_restore(vault_tier, p_len - 1, elapsed_ms)
                                    restored = True
                            except Exception:
                                restored = False
                        if not restored:
                            s_len, s_tier, s_payload = self._prefix_vault.lookup_longest_prefix(
                                prompt_ids[:-1]
                            )
                            if 0 < s_len < p_len and s_payload is not None:
                                restored = self._restore_vault_entry_locked(
                                    s_len, s_tier, s_payload, prompt_ids
                                )

                # 5. Full prefill on miss.
                if not restored:
                    self._misses += 1
                    self._prefix_vault.record_miss()
                    rt.reset()
                    self._live_token_ids = []
                    self._last_logits = None

                pos_start = len(self._live_token_ids)
                logits = self._prefill_tail_with_checkpoints_locked(
                    prompt_ids,
                    pos_start=pos_start,
                    instruction_prefix_len=instruction_prefix_len,
                    checkpoint_boundaries=checkpoint_boundaries,
                    cancel_event=cancel_event,
                )
                self._last_logits = logits
                if p_len >= _MIN_CHECKPOINT_TOKENS and not has_near_pre_gen:
                    self._checkpoint_live_state_locked(label="prompt_end")
                return logits.copy()
            except NexusCancelledError:
                self._prefill_cancellations_total += 1
                self._live_token_ids = []
                self._last_logits = None
                try:
                    rt.set_cancel(False)
                    rt.reset()
                except Exception:
                    pass
                raise
            except Exception:
                self._live_token_ids = []
                self._last_logits = None
                try:
                    rt.set_cancel(False)
                    rt.reset()
                except Exception:
                    pass
                raise

    def _prefill_sync(self, prompt_ids: list[int], instruction_prefix_len: int = 0) -> np.ndarray:
        return self._prefill_with_recall(prompt_ids, instruction_prefix_len=instruction_prefix_len)

    def _step_decode_sync(self, token_id: int) -> np.ndarray:
        with self._thread_lock:
            if self._closed or self._rt is None:
                raise RuntimeError("NativeStreamingBackend is closed")
            pos = len(self._live_token_ids)
            try:
                return self._forward_one_locked(token_id, pos).copy()
            except Exception:
                self._live_token_ids = []
                self._last_logits = None
                try:
                    self._rt.reset()
                except Exception:
                    pass
                raise

    def _prepare_prompt_ids(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        prompt_text = self.format_messages(
            messages,
            add_generation_prompt=True,
            tools=tools,
            enable_thinking=enable_thinking,
        )
        add_bos = self._bos_token_id >= 0 and not prompt_text.startswith("<|")
        ids = self.encode(prompt_text, add_bos=add_bos, add_eos=False)
        if not ids and self._bos_token_id >= 0:
            ids = [self._bos_token_id]
        return ids

    def _detect_stable_boundaries(
        self,
        messages: Sequence[Mapping[str, Any]],
        prompt_ids: Sequence[int],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> list[tuple[int, str]]:
        """Detect stable checkpoint offsets immune to `<think>` / generation-prompt drift."""
        boundaries: list[tuple[int, str]] = []
        p_len = len(prompt_ids)
        last_pos = 0

        def _encode_prefix_lcp(sub_msgs: Sequence[Mapping[str, Any]]) -> int:
            txt = self.format_messages(
                sub_msgs,
                add_generation_prompt=False,
                tools=tools,
                enable_thinking=enable_thinking,
            )
            add_bos = self._bos_token_id >= 0 and not txt.startswith("<|")
            cand = self.encode(txt, add_bos=add_bos, add_eos=False)
            return common_prefix_len(cand, prompt_ids)

        lead: list[Mapping[str, Any]] = []
        for m in messages:
            role = str(m.get("role", "")).strip().lower()
            has_tools = bool(m.get("tools"))
            if role in _INSTRUCTION_ROLES or has_tools:
                lead.append(m)
            else:
                break
        if 0 < len(lead) < len(messages):
            n_sys = _encode_prefix_lcp(lead)
            if _MIN_CHECKPOINT_TOKENS <= n_sys < p_len:
                boundaries.append((n_sys, "system_tools"))
                last_pos = n_sys

        if len(messages) >= 3:
            n_hist = _encode_prefix_lcp(messages[:-1])
            if _MIN_CHECKPOINT_TOKENS <= n_hist < p_len and n_hist > last_pos:
                boundaries.append((n_hist, "history_prefix"))
                last_pos = n_hist

        n_pre = _encode_prefix_lcp(messages)
        if _MIN_CHECKPOINT_TOKENS <= n_pre < p_len and n_pre > last_pos:
            boundaries.append((n_pre, "pre_generation"))

        return boundaries

    def _detect_instruction_prefix_ids(
        self,
        messages: Sequence[Mapping[str, Any]],
        prompt_ids: Sequence[int],
    ) -> list[int]:
        lead: list[Mapping[str, Any]] = []
        for m in messages:
            role = str(m.get("role", "")).strip().lower()
            has_tools = bool(m.get("tools"))
            if role in _INSTRUCTION_ROLES or has_tools:
                lead.append(m)
            else:
                break
        if not lead or len(lead) >= len(messages):
            return []
        inst_text = self.format_messages(lead, add_generation_prompt=False)
        add_bos = self._bos_token_id >= 0 and not inst_text.startswith("<|")
        inst_ids = self.encode(inst_text, add_bos=add_bos, add_eos=False)
        n = len(inst_ids)
        if 0 < n < len(prompt_ids) and list(prompt_ids[:n]) == inst_ids:
            return inst_ids
        return []

    def _prepare_prompt_and_boundary(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> tuple[list[int], list[tuple[int, str]]]:
        eff_msgs: Sequence[Mapping[str, Any]] = messages
        if self.first_read_max_tokens > 0:
            eff_msgs, _fr = self._first_read.condense_messages(
                messages,
                threshold_tokens=max(self.first_read_max_tokens, int(self.first_read_max_tokens * 1.5)),
                target_tokens=self.first_read_max_tokens,
            )
        prompt_ids = self._prepare_prompt_ids(
            eff_msgs,
            tools=tools,
            enable_thinking=enable_thinking,
        )
        boundaries = self._detect_stable_boundaries(
            eff_msgs,
            prompt_ids,
            tools=tools,
            enable_thinking=enable_thinking,
        )
        return prompt_ids, boundaries

    def ingest_large_document(
        self,
        text: str,
        query: str = "",
        *,
        doc_id: str | None = None,
        target_tokens: int = 900,
    ) -> dict[str, Any]:
        """Losslessly index a large file and return a budget-bounded structural view."""
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")
        return self._first_read.ingest_and_condense(
            text,
            query=query,
            doc_id=doc_id,
            target_tokens=target_tokens,
        )

    def read_document_lines(
        self,
        doc_id: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        """Return exact lossless 1-indexed inclusive line span from an indexed document."""
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")
        return self._doc_memory.get_lines(doc_id, start_line=start_line, end_line=end_line)

    def _warm_prefix_sync(
        self,
        messages_or_text: str | Sequence[Mapping[str, Any]],
        label: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._thread_lock:
            if self._closed or self._rt is None:
                raise RuntimeError("NativeStreamingBackend is closed")
            if isinstance(messages_or_text, str):
                add_bos = self._bos_token_id >= 0 and not messages_or_text.startswith("<|")
                prompt_ids = self.encode(messages_or_text, add_bos=add_bos, add_eos=False)
            else:
                prompt_text = self.format_messages(messages_or_text, add_generation_prompt=False)
                add_bos = self._bos_token_id >= 0 and not prompt_text.startswith("<|")
                prompt_ids = self.encode(prompt_text, add_bos=add_bos, add_eos=False)
            if not prompt_ids:
                raise ValueError("warm_prefix input tokenized to empty sequence")
            if len(prompt_ids) > self.max_seq_len:
                raise ValueError(
                    f"warm_prefix length {len(prompt_ids)} exceeds max_seq_len {self.max_seq_len}"
                )

            rt = self._rt
            live = self._live_token_ids
            live_len = len(live)
            p_len = len(prompt_ids)
            cached_tokens = 0
            tier = "miss"

            try:
                if live_len > 0 and p_len >= live_len and prompt_ids[:live_len] == live:
                    cached_tokens = live_len
                    tier = "tier0_live"
                    self._live_hits += 1
                    self._prefix_vault.record_tier0_live(live_len)
                else:
                    vault_len, vault_tier, vault_payload = self._prefix_vault.lookup_longest_prefix(
                        prompt_ids
                    )
                    lcp = common_prefix_len(live, prompt_ids)
                    restored = False
                    if (
                        lcp > 0
                        and (lcp >= 16 or (lcp > vault_len and lcp >= 8))
                        and lcp >= vault_len
                        and _rt_supports_rewind(rt)
                    ):
                        try:
                            rc_rw = int(rt.rewind_to_pos(lcp))
                        except Exception:
                            rc_rw = 0
                        if rc_rw == 1:
                            self._live_token_ids = list(prompt_ids[:lcp])
                            self._last_logits = None
                            self._live_hits += 1
                            self._prefix_vault.record_tier0_rewind(lcp)
                            cached_tokens = lcp
                            tier = "tier0_rewind"
                            restored = True
                    if not restored and vault_len > 0 and vault_payload is not None:
                        if self._restore_vault_entry_locked(
                            vault_len, vault_tier, vault_payload, prompt_ids
                        ):
                            cached_tokens = vault_len
                            tier = vault_tier
                            restored = True
                    if not restored:
                        self._misses += 1
                        self._prefix_vault.record_miss()
                        rt.reset()
                        self._live_token_ids = []
                        self._last_logits = None

                pos_start = len(self._live_token_ids)
                if pos_start < p_len:
                    self._forward_chunked_no_logits_locked(prompt_ids[pos_start:], pos_start)
                    self._last_logits = None
                self._checkpoint_live_state_locked(label=label or "warm_prefix")
            except Exception:
                self._live_token_ids = []
                self._last_logits = None
                try:
                    rt.reset()
                except Exception:
                    pass
                raise

            vstats = self._prefix_vault.stats()
            return {
                "ok": True,
                "tokens": p_len,
                "cached_tokens": int(cached_tokens),
                "tier": tier,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "l1_bytes": int(vstats["l1_bytes"]),
            }

    async def warm_prefix(
        self,
        messages_or_text: str | Sequence[Mapping[str, Any]],
        *,
        label: str = "",
    ) -> dict[str, Any]:
        """Pre-warm a prompt or instruction prefix into live KV and `PrefixRadixStateVault`."""
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")
        async with self._get_async_lock():
            if self._closed:
                raise RuntimeError("NativeStreamingBackend is closed")
            return await asyncio.to_thread(self._warm_prefix_sync, messages_or_text, label)

    def index_document(
        self,
        doc_id: str,
        text: str,
        chunk_chars: int = 1200,
        overlap: int = 160,
    ) -> int:
        """Index a reference document in `HierarchicalDocumentMemory`."""
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")
        return self._doc_memory.index_document(
            doc_id,
            text,
            chunk_chars=chunk_chars,
            overlap=overlap,
        )

    def recall_documents(
        self,
        query: str,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Recall top-`top_k` relevant chunks from `HierarchicalDocumentMemory`."""
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")
        return self._doc_memory.recall(query, top_k=top_k)

    async def _generate_stream_impl(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        stop: str | Sequence[str] | None = None,
        cancel_event: Optional[threading.Event] = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        response_format: Mapping[str, Any] | None = None,
        meta_out: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        if self._closed:
            raise RuntimeError("NativeStreamingBackend is closed")

        eff_cancel = cancel_event if cancel_event is not None else threading.Event()
        async with self._get_async_lock():
            if self._closed or self._rt is None or self._tok is None:
                raise RuntimeError("NativeStreamingBackend is closed")

            self._active_cancel_event = eff_cancel
            t0 = time.perf_counter()
            self._requests_total += 1
            try:
                prompt_ids, checkpoint_boundaries = await asyncio.to_thread(
                    self._prepare_prompt_and_boundary,
                    messages,
                    tools=tools,
                    enable_thinking=enable_thinking,
                )
                eff_max_new = max(0, min(int(max_tokens), self.max_seq_len - len(prompt_ids)))
                generated_ids: list[int] = []
                finish_reason = "length" if eff_max_new <= 0 else "stop"
                if meta_out is not None:
                    meta_out["prompt_tokens"] = len(prompt_ids)
                    meta_out["token_ids"] = generated_ids
                    meta_out["finish_reason"] = finish_reason
                if eff_max_new <= 0:
                    return

                stops = _normalize_stop_list(stop) or self._default_stops
                rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF) if seed is not None else np.random.default_rng()
                decoder = _IncrementalTokenDecoder(self._tok)
                sanitizer = (
                    StreamingTokenSanitizer(self.sanitizer_max_buffer_chars)
                    if self.use_sanitizer
                    else None
                )
                guard = self.degeneration_guard
                if guard is not None:
                    guard.reset(reset_stats=False)
                json_mask = (
                    self._make_grammar_mask(response_format)
                    if _wants_json_object_mask(response_format)
                    else None
                )

                use_spec_pair = (
                    self._spec_runner is not None
                    and not tools
                    and json_mask is None
                    and int(top_k) <= 0
                    and float(min_p) <= 0.0
                    and (float(repetition_penalty) <= 0.0 or float(repetition_penalty) == 1.0)
                    and (float(top_p) <= 0.0 or float(top_p) >= 1.0)
                )

                pending_stop_buf = ""
                max_stop_len = max((len(s) for s in stops), default=0)
                stopped_early = False
                finish_reason = "length"

                if use_spec_pair and self._spec_runner is not None:
                    runner = self._spec_runner
                    tok_q: queue.Queue[tuple[Optional[int], Optional[BaseException]]] = queue.Queue()
                    spec_stop_reason = {"hit": ""}

                    def _spec_stop_fn(tok_id: int) -> bool:
                        if eff_cancel.is_set():
                            spec_stop_reason["hit"] = "cancelled"
                            return True
                        if tok_id in self._eos_token_ids:
                            spec_stop_reason["hit"] = "stop"
                            return True
                        return False

                    def _run_spec_worker() -> None:
                        try:
                            for tid in runner.generate_stream(
                                prompt_ids,
                                eff_max_new,
                                eos_token_id=None,
                                temperature=temperature,
                                stop_fn=_spec_stop_fn,
                            ):
                                tok_q.put((int(tid), None))
                                if eff_cancel.is_set():
                                    break
                        except BaseException as exc:
                            tok_q.put((None, exc))
                        finally:
                            tok_q.put((None, None))

                    worker = threading.Thread(
                        target=_run_spec_worker,
                        name="nexus-spec-pair",
                        daemon=True,
                    )
                    worker.start()
                    t_decode_start = 0.0
                    first_tok_seen = False
                    try:
                        while True:
                            try:
                                tid, err = await asyncio.to_thread(tok_q.get, True, 0.05)
                            except queue.Empty:
                                if eff_cancel.is_set():
                                    stopped_early = True
                                    finish_reason = "cancelled"
                                    break
                                continue
                            if err is not None:
                                raise err
                            if tid is None:
                                break
                            if not first_tok_seen:
                                first_tok_seen = True
                                self._last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                                t_decode_start = time.perf_counter()
                            if eff_cancel.is_set():
                                stopped_early = True
                                finish_reason = "cancelled"
                                break
                            generated_ids.append(tid)
                            self._tokens_generated_total += 1
                            raw_piece = decoder.push(tid)
                            clean_piece = (
                                sanitizer.feed(raw_piece)
                                if (sanitizer is not None and raw_piece)
                                else raw_piece
                            )
                            if guard is not None:
                                gv = guard.observe(tid, clean_piece)
                                if not gv.ok:
                                    eff_cancel.set()
                                    stopped_early = True
                                    finish_reason = "guard"
                                    break
                            if stops and clean_piece:
                                pending_stop_buf += clean_piece
                                stop_hit = -1
                                for s in stops:
                                    pos = pending_stop_buf.find(s)
                                    if pos >= 0 and (stop_hit < 0 or pos < stop_hit):
                                        stop_hit = pos
                                if stop_hit >= 0:
                                    emit = pending_stop_buf[:stop_hit]
                                    pending_stop_buf = ""
                                    eff_cancel.set()
                                    stopped_early = True
                                    finish_reason = "stop"
                                    if emit:
                                        yield emit
                                    break
                                hold = _longest_suffix_prefix_len(pending_stop_buf, stops)
                                if max_stop_len > 1 and hold > 0:
                                    emit = pending_stop_buf[:-hold]
                                    pending_stop_buf = pending_stop_buf[-hold:]
                                else:
                                    emit = pending_stop_buf
                                    pending_stop_buf = ""
                                if emit:
                                    yield emit
                            elif clean_piece:
                                yield clean_piece
                    except (asyncio.CancelledError, GeneratorExit):
                        eff_cancel.set()
                        raise
                    finally:
                        if not first_tok_seen:
                            self._last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                            t_decode_start = time.perf_counter()
                        worker.join(timeout=1.0)
                    if not stopped_early and spec_stop_reason["hit"]:
                        finish_reason = spec_stop_reason["hit"]
                    if not stopped_early:
                        tail_raw = decoder.flush()
                        tail_clean = (
                            sanitizer.feed(tail_raw)
                            if (sanitizer is not None and tail_raw)
                            else tail_raw
                        )
                        if sanitizer is not None:
                            tail_clean += sanitizer.flush()
                        if stops:
                            pending_stop_buf += tail_clean
                            stop_hit = -1
                            for s in stops:
                                pos = pending_stop_buf.find(s)
                                if pos >= 0 and (stop_hit < 0 or pos < stop_hit):
                                    stop_hit = pos
                            final_emit = (
                                pending_stop_buf[:stop_hit] if stop_hit >= 0 else pending_stop_buf
                            )
                            if stop_hit >= 0:
                                finish_reason = "stop"
                        else:
                            final_emit = tail_clean
                        if final_emit:
                            yield final_emit
                    decode_s = max(1e-9, time.perf_counter() - t_decode_start)
                    if generated_ids:
                        self._last_tok_per_s = len(generated_ids) / decode_s
                    if meta_out is not None:
                        meta_out["finish_reason"] = finish_reason
                        meta_out["tokens_generated"] = len(generated_ids)
                    return

                try:
                    last_logits = await asyncio.to_thread(
                        self._prefill_with_recall,
                        prompt_ids,
                        checkpoint_boundaries=checkpoint_boundaries,
                        cancel_event=eff_cancel,
                    )
                except (asyncio.CancelledError, GeneratorExit):
                    eff_cancel.set()
                    if self._rt is not None:
                        try:
                            self._rt.set_cancel(True)
                        except Exception:
                            pass
                    raise
                except NexusCancelledError:
                    if meta_out is not None:
                        meta_out["finish_reason"] = "cancelled"
                    return
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                self._last_ttft_ms = ttft_ms
                t_decode_start = time.perf_counter()

                for step in range(eff_max_new):
                    if eff_cancel.is_set():
                        stopped_early = True
                        finish_reason = "cancelled"
                        break
                    if guard is not None:
                        gv = guard.check_logits(last_logits)
                        if not gv.ok:
                            stopped_early = True
                            finish_reason = "guard"
                            break
                    sample_logits = json_mask.apply(last_logits) if json_mask is not None else last_logits
                    next_tok = _sample_next_token(
                        sample_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        seen_tokens=generated_ids,
                        rng=rng,
                    )
                    if next_tok in self._eos_token_ids:
                        finish_reason = "stop"
                        break

                    if json_mask is not None:
                        json_mask.advance(next_tok)

                    generated_ids.append(next_tok)
                    self._tokens_generated_total += 1

                    raw_piece = decoder.push(next_tok)
                    clean_piece = sanitizer.feed(raw_piece) if (sanitizer is not None and raw_piece) else raw_piece

                    if guard is not None:
                        gv = guard.observe(next_tok, clean_piece)
                        if not gv.ok:
                            stopped_early = True
                            finish_reason = "guard"
                            break
                        if getattr(gv, "recovered", False):
                            self._reasoning_loop_recoveries_total += 1
                            inject = str(getattr(gv, "inject_text", "") or "\n</think>\n")
                            if inject:
                                yield inject
                            if step + 1 >= eff_max_new:
                                finish_reason = "length"
                                break
                            if len(prompt_ids) + len(generated_ids) >= self.max_seq_len:
                                finish_reason = "length"
                                break
                            try:
                                last_logits = await asyncio.to_thread(self._step_decode_sync, next_tok)
                            except (asyncio.CancelledError, GeneratorExit):
                                eff_cancel.set()
                                if self._rt is not None:
                                    try:
                                        self._rt.set_cancel(True)
                                    except Exception:
                                        pass
                                raise
                            continue

                    if stops and clean_piece:
                        pending_stop_buf += clean_piece
                        stop_hit = -1
                        for s in stops:
                            pos = pending_stop_buf.find(s)
                            if pos >= 0 and (stop_hit < 0 or pos < stop_hit):
                                stop_hit = pos
                        if stop_hit >= 0:
                            emit = pending_stop_buf[:stop_hit]
                            pending_stop_buf = ""
                            stopped_early = True
                            finish_reason = "stop"
                            if emit:
                                yield emit
                            break
                        hold = _longest_suffix_prefix_len(pending_stop_buf, stops)
                        if max_stop_len > 1 and hold > 0:
                            emit = pending_stop_buf[:-hold]
                            pending_stop_buf = pending_stop_buf[-hold:]
                        else:
                            emit = pending_stop_buf
                            pending_stop_buf = ""
                        if emit:
                            yield emit
                    elif clean_piece:
                        yield clean_piece

                    if step + 1 >= eff_max_new:
                        finish_reason = "length"
                        break
                    if len(prompt_ids) + len(generated_ids) >= self.max_seq_len:
                        finish_reason = "length"
                        break
                    try:
                        last_logits = await asyncio.to_thread(self._step_decode_sync, next_tok)
                    except (asyncio.CancelledError, GeneratorExit):
                        eff_cancel.set()
                        if self._rt is not None:
                            try:
                                self._rt.set_cancel(True)
                            except Exception:
                                pass
                        raise

                if not stopped_early:
                    tail_raw = decoder.flush()
                    tail_clean = sanitizer.feed(tail_raw) if (sanitizer is not None and tail_raw) else tail_raw
                    if sanitizer is not None:
                        tail_clean += sanitizer.flush()
                    if stops:
                        pending_stop_buf += tail_clean
                        stop_hit = -1
                        for s in stops:
                            pos = pending_stop_buf.find(s)
                            if pos >= 0 and (stop_hit < 0 or pos < stop_hit):
                                stop_hit = pos
                        final_emit = pending_stop_buf[:stop_hit] if stop_hit >= 0 else pending_stop_buf
                        if stop_hit >= 0:
                            finish_reason = "stop"
                    else:
                        final_emit = tail_clean
                    if final_emit:
                        yield final_emit

                decode_s = max(1e-9, time.perf_counter() - t_decode_start)
                if generated_ids:
                    self._last_tok_per_s = len(generated_ids) / decode_s
                if meta_out is not None:
                    meta_out["finish_reason"] = finish_reason
                    meta_out["tokens_generated"] = len(generated_ids)
            finally:
                if self._active_cancel_event is eff_cancel:
                    self._active_cancel_event = None

    async def generate_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        stop: str | Sequence[str] | None = None,
        cancel_event: Optional[threading.Event] = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        response_format: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Yield sanitized token deltas incrementally without blocking the event loop."""
        del kwargs
        async for delta in self._generate_stream_impl(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            stop=stop,
            cancel_event=cancel_event,
            tools=tools,
            enable_thinking=enable_thinking,
            response_format=response_format,
        ):
            yield delta

    async def generate_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        stop: str | Sequence[str] | None = None,
        cancel_event: Optional[threading.Event] = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        thinking: Mapping[str, Any] | None = None,
        reasoning_loop_recovery: str | None = None,
        response_format: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a complete chat response with universal DSML/XML tool parsing & thinking split."""
        del kwargs
        eff_think = enable_thinking
        think_budget: int | None = None
        if isinstance(thinking, Mapping):
            t_type = str(thinking.get("type", "")).strip().lower()
            if t_type == "enabled":
                eff_think = True
                if thinking.get("budget_tokens") is not None:
                    try:
                        think_budget = max(1, int(thinking["budget_tokens"]))
                    except (TypeError, ValueError):
                        think_budget = None
            elif t_type == "disabled":
                eff_think = False
        eff_r = str(reasoning_effort).strip().lower() if reasoning_effort is not None else None
        if eff_r in ("none", "off", "disabled"):
            eff_think = False
        elif eff_think is None and os.environ.get("NEXUS_DEFAULT_THINKING", "").strip().lower() in ("off", "false", "0", "none"):
            eff_think = False

        # Reserve answer room when thinking budget is active so reasoning never starves output.
        eff_max_tokens = max(1, int(max_tokens))
        if think_budget is not None and eff_max_tokens > 32:
            answer_room = min(max(16, eff_max_tokens // 4), 256)
            think_budget = min(think_budget, max(16, eff_max_tokens - answer_room))

        prev_recovery = None
        if reasoning_loop_recovery is not None and self.degeneration_guard is not None:
            cand_rec = str(reasoning_loop_recovery).strip().lower()
            if cand_rec in ("stop", "recover", "raise"):
                prev_recovery = self.degeneration_guard.recovery
                self.degeneration_guard.recovery = cand_rec

        parts: list[str] = []
        meta: dict[str, Any] = {}
        try:
            async for delta in self._generate_stream_impl(
                messages,
                max_tokens=eff_max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                stop=stop,
                cancel_event=cancel_event,
                tools=tools,
                enable_thinking=eff_think,
                response_format=response_format,
                meta_out=meta,
            ):
                parts.append(delta)
        finally:
            if prev_recovery is not None and self.degeneration_guard is not None:
                self.degeneration_guard.recovery = prev_recovery

        raw_text = "".join(parts)
        visible_text, reasoning_text = split_thinking_blocks(raw_text)
        if eff_think is False:
            reasoning_text = ""
        reasoning_toks = len(reasoning_text.split()) if reasoning_text else 0
        tool_calls: list[dict[str, Any]] = []
        if tools or "DSML" in visible_text or "<tool_call>" in visible_text:
            visible_text, tool_calls = parse_tool_calls_universal(visible_text, strip_thinking=True)
            if tool_calls:
                self._dsml_tool_calls_parsed_total += len(tool_calls)

        tok_ids = list(meta.get("token_ids", ()))
        finish_reason = str(meta.get("finish_reason", "stop"))
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"
        return {
            "text": visible_text,
            "reasoning_content": reasoning_text,
            "reasoning_tokens": int(reasoning_toks),
            "cached_tokens": int(meta.get("cached_tokens", self._last_cached_tokens)),
            "token_ids": tok_ids,
            "tokens_generated": int(meta.get("tokens_generated", len(tok_ids))),
            "prompt_tokens": int(meta.get("prompt_tokens", 0)),
            "finish_reason": finish_reason,
            "tool_calls": tool_calls,
            "stats": self.stats(),
        }

    def reset_prefix_cache(self, *, clear_disk: bool = False) -> None:
        with self._thread_lock:
            self._live_token_ids = []
            self._last_logits = None
            if self._rt is not None:
                self._rt.reset()
            if clear_disk:
                self._prefix_vault.clear(clear_disk=True)

    def gpu_stats_v5(self) -> dict[str, Any]:
        """Read v56.0 GPU V5 telemetry with graceful fallback to V4 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v5_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v5", None)):
                try:
                    return self._rt.get_gpu_stats_v5()
                except Exception:
                    pass
            v4_base: dict[str, int] = _stream_gpu_stats_v4_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v4", None)):
                try:
                    v4_base = self._rt.get_gpu_stats_v4()
                except Exception:
                    v4_base = _stream_gpu_stats_v4_to_dict(None)
            return _stream_gpu_stats_v5_to_dict(None, v4_base=v4_base)

    def gpu_stats_v6(self) -> dict[str, Any]:
        """Read v57.0 GPU V6 telemetry with graceful fallback to V5 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v6_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v6", None)):
                try:
                    return self._rt.get_gpu_stats_v6()
                except Exception:
                    pass
            v5_base: dict[str, Any] = _stream_gpu_stats_v5_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v5", None)):
                try:
                    v5_base = self._rt.get_gpu_stats_v5()
                except Exception:
                    v5_base = _stream_gpu_stats_v5_to_dict(None)
            return _stream_gpu_stats_v6_to_dict(None, v5_base=v5_base)

    def gpu_stats_v7(self) -> dict[str, Any]:
        """Read v58.0 GPU V7 telemetry with graceful fallback to V6 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v7_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v7", None)):
                try:
                    return self._rt.get_gpu_stats_v7()
                except Exception:
                    pass
            v6_base: dict[str, Any] = _stream_gpu_stats_v6_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v6", None)):
                try:
                    v6_base = self._rt.get_gpu_stats_v6()
                except Exception:
                    v6_base = _stream_gpu_stats_v6_to_dict(None)
            return _stream_gpu_stats_v7_to_dict(None, v6_base=v6_base)

    def gpu_stats_v8(self) -> dict[str, Any]:
        """Read v59.0 GPU V8 telemetry with graceful fallback to V7 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v8_to_dict(None)
            if callable(getattr(self._rt, "gpu_stats_v8", None)):
                try:
                    return self._rt.gpu_stats_v8()
                except Exception:
                    pass
            v7_base: dict[str, Any] = _stream_gpu_stats_v7_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v7", None)):
                try:
                    v7_base = self._rt.get_gpu_stats_v7()
                except Exception:
                    v7_base = _stream_gpu_stats_v7_to_dict(None)
            return _stream_gpu_stats_v8_to_dict(None, v7_base=v7_base)

    def gpu_stats_v9(self) -> dict[str, Any]:
        """Read v60.0 ABSOLUTE GPU V9 telemetry with graceful fallback to V8 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v9_to_dict(None)
            if callable(getattr(self._rt, "gpu_stats_v9", None)):
                try:
                    return self._rt.gpu_stats_v9()
                except Exception:
                    pass
            v8_base: dict[str, Any] = _stream_gpu_stats_v8_to_dict(None)
            if callable(getattr(self._rt, "get_gpu_stats_v8", None)):
                try:
                    v8_base = self._rt.get_gpu_stats_v8()
                except Exception:
                    v8_base = _stream_gpu_stats_v8_to_dict(None)
            return _stream_gpu_stats_v9_to_dict(None, v8_base=v8_base)

    def gpu_stats_v10(self) -> dict[str, Any]:
        """Read v61.0 OMNIPOTENCE GPU V10 telemetry with graceful fallback to V9 counters."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return _stream_gpu_stats_v10_to_dict(None)
            if callable(getattr(self._rt, "gpu_stats_v10", None)):
                try:
                    return self._rt.gpu_stats_v10()
                except Exception:
                    pass
            return _stream_gpu_stats_v10_to_dict(None, v9_base=self.gpu_stats_v9())

    def step_batch(
        self,
        slot_ids: Sequence[int] | np.ndarray,
        token_ids: Sequence[int] | np.ndarray,
        out_logits_bv: np.ndarray,
    ) -> Optional[int]:
        """Dispatch native multi-sequence `step_batch` (`B=1..32`) if supported."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "step_batch", None)):
                return None
            return self._rt.step_batch(slot_ids, token_ids, out_logits_bv)

    def reset_slot(self, slot_id: int) -> bool:
        """Reset KV/SSM state for continuous-batch slot `0..31`."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "reset_slot", None)):
                return False
            return bool(self._rt.reset_slot(slot_id))

    def get_batch_caps(self) -> dict[str, Any]:
        """Query hybrid continuous-batch capabilities (`max_slots`, `feature_mask`, feature flags)."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return {
                    "available": False,
                    "max_slots": 0,
                    "feature_mask": 0,
                    "supports_dense": False,
                    "supports_ple": False,
                    "supports_shared_kv": False,
                    "supports_ssm": False,
                    "supports_mla": False,
                }
            if callable(getattr(self._rt, "get_batch_caps", None)):
                return dict(self._rt.get_batch_caps())
            has_sb = getattr(self._rt, "_fn_step_batch", None) is not None
            return {
                "available": False,
                "max_slots": 16 if has_sb else 0,
                "feature_mask": 1 if has_sb else 0,
                "supports_dense": has_sb,
                "supports_ple": False,
                "supports_shared_kv": False,
                "supports_ssm": False,
                "supports_mla": False,
            }

    def set_quest_kv_config(self, enabled: bool, page_size: int = 64, budget_pages: int = 16) -> bool:
        """Configure Quest min/max page-bound sparse KV selection."""
        with self._thread_lock:
            self._quest_kv_config = {
                "enabled": bool(enabled),
                "page_size": max(1, int(page_size)),
                "budget_pages": max(0, int(budget_pages)),
            }
            if self._closed or self._rt is None or not callable(getattr(self._rt, "set_quest_kv_config", None)):
                return False
            return bool(self._rt.set_quest_kv_config(enabled, page_size, budget_pages))

    def set_grammar_mask(
        self,
        enabled: bool,
        allow_bitmask: Optional[Sequence[int] | np.ndarray] = None,
    ) -> bool:
        """Configure native grammar FSM logit mask bitvector."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "set_grammar_mask", None)):
                return False
            return bool(self._rt.set_grammar_mask(enabled, allow_bitmask))

    def attach_eagle_head(
        self,
        w_fuse_f32: Optional[Any],
        w_head_f32: Optional[Any],
        hidden_dim: int,
        vocab_size: int,
    ) -> bool:
        """Attach or detach native EAGLE feature-conditioned micro-drafter head."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "attach_eagle_head", None)):
                return False
            ok = bool(self._rt.attach_eagle_head(w_fuse_f32, w_head_f32, hidden_dim, vocab_size))
            self._eagle_head_attached = bool(ok and w_fuse_f32 is not None and w_head_f32 is not None)
            return ok

    def attach_lora(
        self,
        layer_idx: int,
        rank: int,
        scale: float,
        a_f32: Any,
        b_f32: Any,
    ) -> dict[str, Any]:
        """Hot-attach a rank 1..64 LoRA adapter on `layer_idx`."""
        with self._thread_lock:
            if self._closed or self._rt is None:
                return {"ok": False, "native_attached": False, "reason": "backend_closed"}
            ok = False
            if callable(getattr(self._rt, "attach_lora", None)):
                try:
                    ok = bool(self._rt.attach_lora(layer_idx, rank, scale, a_f32, b_f32))
                except Exception as exc:
                    return {"ok": False, "native_attached": False, "error": str(exc)}
            rec = {
                "layer_idx": int(layer_idx),
                "rank": int(rank),
                "scale": float(scale),
                "native_attached": ok,
            }
            if ok:
                self._lora_adapters.append(rec)
            return {"ok": ok, **rec, "adapters_loaded": len(self._lora_adapters)}

    def detach_lora(self) -> dict[str, Any]:
        """Detach all active LoRA adapters."""
        with self._thread_lock:
            ok = False
            if not self._closed and self._rt is not None and callable(getattr(self._rt, "detach_lora", None)):
                try:
                    ok = bool(self._rt.detach_lora())
                except Exception:
                    ok = False
            removed = len(self._lora_adapters)
            self._lora_adapters.clear()
            return {"ok": True, "native_detached": ok, "adapters_removed": removed}

    def checkpoint_prefix(self, path: str | os.PathLike[str], token_count: int = 0) -> bool:
        """Persist an atomic NXSS0001 prefix checkpoint via the native V7 runtime export."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "checkpoint_prefix", None)):
                return False
            try:
                return bool(self._rt.checkpoint_prefix(path, token_count))
            except Exception:
                return False

    def resume_prefix(self, path: str | os.PathLike[str]) -> Optional[int]:
        """Resume an atomic NXSS0001 prefix checkpoint and return restored token count."""
        with self._thread_lock:
            if self._closed or self._rt is None or not callable(getattr(self._rt, "resume_prefix", None)):
                return None
            try:
                return self._rt.resume_prefix(path)
            except Exception:
                return None

    def set_tree_spec_config(
        self,
        enabled: bool,
        *,
        max_k: int = 6,
        max_nodes: int = 32,
        min_prob: float = 0.25,
    ) -> bool:
        """Configure adaptive tree-speculative verification (MTP K=2..6)."""
        with self._thread_lock:
            self._tree_spec_config = {
                "enabled": bool(enabled),
                "max_k": max(1, int(max_k)),
                "max_nodes": max(1, int(max_nodes)),
                "min_prob": float(min_prob),
            }
            if self._closed or self._rt is None or not callable(getattr(self._rt, "set_tree_spec_config", None)):
                return False
            try:
                return bool(
                    self._rt.set_tree_spec_config(
                        bool(enabled),
                        int(self._tree_spec_config["max_k"]),
                        int(self._tree_spec_config["max_nodes"]),
                        float(self._tree_spec_config["min_prob"]),
                    )
                )
            except Exception:
                return False

    def stats(self) -> dict[str, Any]:
        with self._thread_lock:
            rt_stats: dict[str, Any] = {}
            gpu_v2: dict[str, int] = _stream_gpu_stats_v2_to_dict(None)
            gpu_v3: dict[str, int] = _stream_gpu_stats_v3_to_dict(None)
            gpu_v4: dict[str, int] = _stream_gpu_stats_v4_to_dict(None, v3_base=gpu_v3)
            gpu_v5: dict[str, Any] = _stream_gpu_stats_v5_to_dict(None, v4_base=gpu_v4)
            gpu_v6: dict[str, Any] = _stream_gpu_stats_v6_to_dict(None, v5_base=gpu_v5)
            gpu_v7: dict[str, Any] = _stream_gpu_stats_v7_to_dict(None, v6_base=gpu_v6)
            gpu_v8: dict[str, Any] = _stream_gpu_stats_v8_to_dict(None, v7_base=gpu_v7)
            gpu_v9: dict[str, Any] = _stream_gpu_stats_v9_to_dict(None, v8_base=gpu_v8)
            gpu_v10: dict[str, Any] = _stream_gpu_stats_v10_to_dict(None, v9_base=gpu_v9)
            if not self._closed and self._rt is not None:
                try:
                    rt_stats = self._rt.get_stats()
                except Exception:
                    rt_stats = {}
                try:
                    gpu_v2 = self._rt.get_gpu_stats_v2()
                except Exception:
                    gpu_v2 = _stream_gpu_stats_v2_to_dict(None)
                if callable(getattr(self._rt, "get_gpu_stats_v3", None)):
                    try:
                        gpu_v3 = self._rt.get_gpu_stats_v3()
                    except Exception:
                        gpu_v3 = _stream_gpu_stats_v3_to_dict(None, v2_base=gpu_v2)
                else:
                    gpu_v3 = _stream_gpu_stats_v3_to_dict(None, v2_base=gpu_v2)
                if callable(getattr(self._rt, "get_gpu_stats_v4", None)):
                    try:
                        gpu_v4 = self._rt.get_gpu_stats_v4()
                    except Exception:
                        gpu_v4 = _stream_gpu_stats_v4_to_dict(None, v3_base=gpu_v3)
                else:
                    gpu_v4 = _stream_gpu_stats_v4_to_dict(None, v3_base=gpu_v3)
                if callable(getattr(self._rt, "get_gpu_stats_v5", None)):
                    try:
                        gpu_v5 = self._rt.get_gpu_stats_v5()
                    except Exception:
                        gpu_v5 = _stream_gpu_stats_v5_to_dict(None, v4_base=gpu_v4)
                else:
                    gpu_v5 = _stream_gpu_stats_v5_to_dict(None, v4_base=gpu_v4)
                if callable(getattr(self._rt, "get_gpu_stats_v6", None)):
                    try:
                        gpu_v6 = self._rt.get_gpu_stats_v6()
                    except Exception:
                        gpu_v6 = _stream_gpu_stats_v6_to_dict(None, v5_base=gpu_v5)
                else:
                    gpu_v6 = _stream_gpu_stats_v6_to_dict(None, v5_base=gpu_v5)
                if callable(getattr(self._rt, "get_gpu_stats_v7", None)):
                    try:
                        gpu_v7 = self._rt.get_gpu_stats_v7()
                    except Exception:
                        gpu_v7 = _stream_gpu_stats_v7_to_dict(None, v6_base=gpu_v6)
                else:
                    gpu_v7 = _stream_gpu_stats_v7_to_dict(None, v6_base=gpu_v6)
                if callable(getattr(self._rt, "gpu_stats_v8", None)):
                    try:
                        gpu_v8 = self._rt.gpu_stats_v8()
                    except Exception:
                        gpu_v8 = _stream_gpu_stats_v8_to_dict(None, v7_base=gpu_v7)
                else:
                    gpu_v8 = _stream_gpu_stats_v8_to_dict(None, v7_base=gpu_v7)
                if callable(getattr(self._rt, "gpu_stats_v9", None)):
                    try:
                        gpu_v9 = self._rt.gpu_stats_v9()
                    except Exception:
                        gpu_v9 = _stream_gpu_stats_v9_to_dict(None, v8_base=gpu_v8)
                else:
                    gpu_v9 = _stream_gpu_stats_v9_to_dict(None, v8_base=gpu_v8)
                if callable(getattr(self._rt, "gpu_stats_v10", None)):
                    try:
                        gpu_v10 = self._rt.gpu_stats_v10()
                    except Exception:
                        gpu_v10 = _stream_gpu_stats_v10_to_dict(None, v9_base=gpu_v9)
                else:
                    gpu_v10 = _stream_gpu_stats_v10_to_dict(None, v9_base=gpu_v9)
                if (
                    self._gpu_v3_attached
                    or self._gpu_v4_attached
                    or self._gpu_v5_attached
                    or self._gpu_v6_attached
                    or self._gpu_v7_attached
                    or self._gpu_v8_attached
                ):
                    gpu_v2 = {k: int(gpu_v3.get(k, 0)) for k in gpu_v2}

            dm_stats = self._doc_memory.stats()
            vault_stats = self._prefix_vault.stats(
                docs_indexed=dm_stats["docs_indexed"],
                chunks_indexed=dm_stats["chunks_indexed"],
            )
            prefix_hits_total = (
                int(vault_stats["tier0_live_hits"])
                + int(vault_stats["tier0_rewind_hits"])
                + int(vault_stats["tier1_ram_hits"])
                + int(vault_stats["tier2_disk_hits"])
            )

            resident_graph = {
                "enabled": self._gpu_hook_tier in ("v3", "v4", "v5", "v6", "v7", "v8"),
                "layers": int(gpu_v3.get("resident_graph_layers", 0)),
                "calls": int(gpu_v3.get("resident_graph_calls", 0)),
                "syncs_saved": int(gpu_v3.get("resident_syncs_saved", 0)),
                "mmap_sliding_unmaps": int(gpu_v3.get("mmap_sliding_unmaps", 0)),
            }
            vram_moe = {
                "hits": int(gpu_v3.get("vram_moe_hits", 0)),
                "misses": int(gpu_v3.get("vram_moe_misses", 0)),
                "evictions": int(gpu_v3.get("vram_moe_evictions", 0)),
                "slots_used": int(gpu_v3.get("vram_moe_slots_used", 0)),
            }
            engram = {
                "direct_io_bytes": int(gpu_v3.get("engram_direct_io_bytes", 0)),
                "ram_saved_bytes": int(gpu_v3.get("engram_ram_saved_bytes", 0)),
            }

            if self._spec_runner is not None:
                try:
                    spec_runner_stats = dict(self._spec_runner.stats())
                    spec_runner_stats["available"] = True
                    spec_runner_stats["enabled"] = True
                    spec_runner_stats["draft_model_path"] = self.draft_model_path
                except Exception:
                    spec_runner_stats = {
                        "available": True,
                        "enabled": False,
                        "mode": "disabled",
                        "kl_mode": "EXACT_ZERO",
                        "draft_model_path": self.draft_model_path,
                        "waves": 0,
                        "proposed": 0,
                        "accepted": 0,
                        "acceptance_rate": 0.0,
                        "effective_tokens_per_wave": 0.0,
                    }
            else:
                spec_runner_stats = {
                    "available": True,
                    "enabled": False,
                    "mode": "disabled",
                    "kl_mode": "EXACT_ZERO",
                    "waves": 0,
                    "proposed": 0,
                    "accepted": 0,
                    "acceptance_rate": 0.0,
                    "effective_tokens_per_wave": 0.0,
                }

            out: dict[str, Any] = {}
            out.update(rt_stats)
            out.update(gpu_v2)
            out.update(gpu_v3)
            out.update(
                {
                    "backend": "native_streaming_cpp20",
                    "source_format": self._source_format,
                    "native_format": self._native_format,
                    "format_from_cache": bool(self._format_from_cache),
                    "gpu_hook_tier": self._gpu_hook_tier,
                    "gpu_v8_attached": bool(self._gpu_v8_attached),
                    "gpu_v7_attached": bool(self._gpu_v7_attached),
                    "gpu_v6_attached": bool(self._gpu_v6_attached),
                    "gpu_v5_attached": bool(self._gpu_v5_attached),
                    "gpu_v4_attached": bool(self._gpu_v4_attached),
                    "gpu_v3_attached": bool(self._gpu_v3_attached),
                    "gpu_v2_attached": bool(self._gpu_v2_attached),
                    "gpu_v1_attached": bool(self._gpu_v1_attached),
                    "uma_zero_copy": bool(self._uma_zero_copy),
                    "gpu_flags": int(self._gpu_flags),
                    "min_gpu_m": int(self._min_gpu_m),
                    "resident_graph_layers": resident_graph["layers"],
                    "resident_graph_calls": resident_graph["calls"],
                    "resident_syncs_saved": resident_graph["syncs_saved"],
                    "mmap_sliding_unmaps": resident_graph["mmap_sliding_unmaps"],
                    "chunk_size": int(self.prefill_chunk_size),
                    "live_hits": int(self._live_hits),
                    "disk_hits": int(self._disk_hits),
                    "misses": int(self._misses),
                    "prefix_hits": prefix_hits_total,
                    "live_prefix_len": len(self._live_token_ids),
                    "disk_snapshots": int(vault_stats["l2_entries"]),
                    "tokens_generated_total": int(self._tokens_generated_total),
                    "requests_total": int(self._requests_total),
                    "prefill_cancellations_total": int(self._prefill_cancellations_total),
                    "last_ttft_ms": round(self._last_ttft_ms, 3),
                    "last_tok_per_s": round(self._last_tok_per_s, 3),
                    "gpu_stats_v2": dict(gpu_v2),
                    "gpu_stats_v3": dict(gpu_v3),
                    "gpu_stats_v4": dict(gpu_v4),
                    "gpu_stats_v5": dict(gpu_v5),
                    "gpu_stats_v6": dict(gpu_v6),
                    "gpu_stats_v7": dict(gpu_v7),
                    "gpu_stats_v8": dict(gpu_v8),
                    "gpu_stats_v9": dict(gpu_v9),
                    "gpu_stats_v10": dict(gpu_v10),
                    "batch_step_calls": int(gpu_v10.get("batch_step_calls", 0)),
                    "batch_step_tokens": int(gpu_v10.get("batch_step_tokens", 0)),
                    "batch_weight_reads_saved": int(gpu_v10.get("batch_weight_reads_saved", 0)),
                    "quest_pages_total": int(gpu_v10.get("quest_pages_total", 0)),
                    "quest_pages_selected": int(gpu_v10.get("quest_pages_selected", 0)),
                    "grammar_masked_steps": int(gpu_v10.get("grammar_masked_steps", 0)),
                    "grammar_masked_tokens_total": int(gpu_v10.get("grammar_masked_tokens_total", 0)),
                    "eagle_draft_proposed": int(gpu_v10.get("eagle_draft_proposed", 0)),
                    "eagle_draft_accepted": int(gpu_v10.get("eagle_draft_accepted", 0)),
                    "i2s_nvfp4_gemm_calls": int(gpu_v10.get("i2s_nvfp4_gemm_calls", 0)),
                    "fp8_block_gemm_calls": int(gpu_v10.get("fp8_block_gemm_calls", 0)),
                    "opencl_prefill_v3_calls": int(gpu_v10.get("opencl_prefill_v3_calls", 0)),
                    "quest_kv_config": dict(self._quest_kv_config),
                    "eagle_head_attached": bool(self._eagle_head_attached),
                    "q8k_prefill_calls": int(gpu_v9.get("q8k_prefill_calls", 0)),
                    "mxfp4_gemm_calls": int(gpu_v9.get("mxfp4_gemm_calls", 0)),
                    "deltanet_wy_calls": int(gpu_v9.get("deltanet_wy_calls", 0)),
                    "tree_spec_waves": int(gpu_v9.get("tree_spec_waves", 0)),
                    "tree_spec_accepted_tokens": int(gpu_v9.get("tree_spec_accepted_tokens", 0)),
                    "lora_adapters_loaded": max(
                        int(gpu_v9.get("lora_adapters_loaded", 0)),
                        len(self._lora_adapters),
                    ),
                    "lora_apply_calls": int(gpu_v9.get("lora_apply_calls", 0)),
                    "prefix_checkpoints_saved": int(gpu_v9.get("prefix_checkpoints_saved", 0)),
                    "prefix_checkpoints_resumed": int(gpu_v9.get("prefix_checkpoints_resumed", 0)),
                    "mtp_dynamic_k_avg_x100": int(gpu_v9.get("mtp_dynamic_k_avg_x100", 0)),
                    "opencl_prefill_v2_calls": int(gpu_v9.get("opencl_prefill_v2_calls", 0)),
                    "self_draft_pauses": int(gpu_v9.get("self_draft_pauses", 0)),
                    "tree_spec_config": dict(self._tree_spec_config),
                    "mla_kv_mode": int(gpu_v8.get("mla_kv_mode", 0)),
                    "mla_kv_bytes_allocated": int(gpu_v8.get("mla_kv_bytes_allocated", 0)),
                    "mla_kv_bytes_saved_vs_fp32": int(gpu_v8.get("mla_kv_bytes_saved_vs_fp32", 0)),
                    "mla_kv_pages_active": int(gpu_v8.get("mla_kv_pages_active", 0)),
                    "engram_direct_io_lookups": int(gpu_v8.get("engram_direct_io_lookups", 0)),
                    "engram_direct_io_bytes_v59": int(gpu_v8.get("engram_direct_io_bytes_v59", 0)),
                    "engram_ram_saved_bytes_v59": int(gpu_v8.get("engram_ram_saved_bytes_v59", 0)),
                    "expert_profile_prewarmed_slots": int(gpu_v8.get("expert_profile_prewarmed_slots", 0)),
                    "companion_draft_proposals": int(gpu_v8.get("companion_draft_proposals", 0)),
                    "companion_draft_accepted": int(gpu_v8.get("companion_draft_accepted", 0)),
                    "vision_mmproj_calls": int(gpu_v8.get("vision_mmproj_calls", 0)),
                    "vision_vram_bytes_used": int(gpu_v8.get("vision_vram_bytes_used", 0)),
                    "dsml_tool_calls_parsed_total": int(self._dsml_tool_calls_parsed_total),
                    "reasoning_loop_recoveries_total": int(self._reasoning_loop_recoveries_total),
                    "has_vision": bool(self.has_vision),
                    "modalities": list(self.modalities),
                    "disk_slot_min": int(self.disk_slot_min),
                    "reasoning_loop_recovery": str(self.reasoning_loop_recovery),
                    "multi_bus_cpu_stream_calls": int(gpu_v4.get("multi_bus_cpu_stream_calls", 0)),
                    "pcie_bytes_avoided": int(gpu_v4.get("pcie_bytes_avoided", 0)),
                    "mtp_layers_loaded": int(gpu_v4.get("mtp_layers_loaded", 0)),
                    "mtp_draft_proposed": int(gpu_v4.get("mtp_draft_proposed", 0)),
                    "mtp_draft_accepted": int(gpu_v4.get("mtp_draft_accepted", 0)),
                    "active_stream_gpu_min_m": int(gpu_v4.get("active_stream_gpu_min_m", 0)),
                    "dual_bus_split_calls": int(gpu_v5.get("dual_bus_split_calls", 0)),
                    "dual_bus_gpu_bytes": int(gpu_v5.get("dual_bus_gpu_bytes", 0)),
                    "dual_bus_cpu_bytes": int(gpu_v5.get("dual_bus_cpu_bytes", 0)),
                    "batched_gpu_argmax_waves": int(gpu_v5.get("batched_gpu_argmax_waves", 0)),
                    "pcie_logits_bytes_saved": int(gpu_v5.get("pcie_logits_bytes_saved", 0)),
                    "gpu_sparse_ffn_blocks_skipped": int(gpu_v5.get("gpu_sparse_ffn_blocks_skipped", 0)),
                    "gpu_sparse_ffn_blocks_total": int(gpu_v5.get("gpu_sparse_ffn_blocks_total", 0)),
                    "gpu_ro_vram_gbps_x100": int(gpu_v5.get("gpu_ro_vram_gbps_x100", 0)),
                    "gpu_ro_vram_gbps": float(gpu_v5.get("gpu_ro_vram_gbps", 0.0)),
                    "bus_partition_mode": int(gpu_v6.get("bus_partition_mode", 0)),
                    "pcie_pingpong_prevented": int(gpu_v6.get("pcie_pingpong_prevented", 0)),
                    "dual_bus_ffn_split_calls": int(gpu_v6.get("dual_bus_ffn_split_calls", 0)),
                    "dual_bus_argmax_pcie_saved_bytes": int(gpu_v6.get("dual_bus_argmax_pcie_saved_bytes", 0)),
                    "gpu_mtp_calls": int(gpu_v6.get("gpu_mtp_calls", 0)),
                    "ple_fused_resident_calls": int(gpu_v6.get("ple_fused_resident_calls", 0)),
                    "mt_ram_ro_bw_gbps_x100": int(gpu_v6.get("mt_ram_ro_bw_gbps_x100", 0)),
                    "mt_ram_ro_bw_gbps": float(gpu_v6.get("mt_ram_ro_bw_gbps", 0.0)),
                    "kquant_soa_tensors_uploaded": int(gpu_v6.get("kquant_soa_tensors_uploaded", 0)),
                    "mtp_full_block_loaded": int(gpu_v7.get("mtp_full_block_loaded", 0)),
                    "mtp_chain_proposals": int(gpu_v7.get("mtp_chain_proposals", 0)),
                    "mtp_chain_accepted": int(gpu_v7.get("mtp_chain_accepted", 0)),
                    "mtp_early_stops_conf": int(gpu_v7.get("mtp_early_stops_conf", 0)),
                    "kv_gpu_mode": int(gpu_v7.get("kv_gpu_mode", 0)),
                    "kv_vram_saved_bytes": int(gpu_v7.get("kv_vram_saved_bytes", 0)),
                    "kv_stream_prefetch_pages": int(gpu_v7.get("kv_stream_prefetch_pages", 0)),
                    "moe_dual_bus_parallel_calls": int(gpu_v7.get("moe_dual_bus_parallel_calls", 0)),
                    "moe_lookahead_prefetch_hits": int(gpu_v7.get("moe_lookahead_prefetch_hits", 0)),
                    "dual_bus_pool_dispatches": int(gpu_v7.get("dual_bus_pool_dispatches", 0)),
                    "effective_bus_multiplier_x100": int(gpu_v7.get("effective_bus_multiplier_x100", 0)),
                    "effective_bus_multiplier_x": round(float(gpu_v7.get("effective_bus_multiplier_x100", 0)) / 100.0, 2),
                    "resident_graph": resident_graph,
                    "vram_moe": vram_moe,
                    "engram": engram,
                    "spec_runner": spec_runner_stats,
                    "prefix_vault": vault_stats,
                    "first_read": self._first_read.stats(),
                }
            )
            if self.degeneration_guard is not None:
                dg = self.degeneration_guard.stats()
                dg["enabled"] = True
                dg["events_total"] = int(dg.get("degeneration_events", 0))
                dg["nan_inf_logits_total"] = int(dg.get("nan_inf_events", 0))
                out["degeneration_guard"] = dg
            return out

    def close(self) -> None:
        with self._thread_lock:
            if self._closed:
                return
            self._closed = True
            spec = self._spec_runner
            draft = self._draft_backend
            rt = self._rt
            cloud = self._cloud
            tok = self._tok
            mmproj = self._mmproj
            guard = self.degeneration_guard
            exp_prof = self.expert_profile_path
            self._spec_runner = None
            self._draft_backend = None
            self._rt = None
            self._cloud = None
            self._tok = None
            self._mmproj = None
            self.degeneration_guard = None
            self._live_token_ids.clear()
            self._last_logits = None
            self._gpu_v8_attached = False
            self._gpu_v7_attached = False
            self._gpu_v6_attached = False
            self._gpu_v5_attached = False
            self._gpu_v4_attached = False
            self._gpu_v3_attached = False
            self._gpu_v2_attached = False
            self._gpu_v1_attached = False
            self._gpu_hook_tier = "cpu"
            self._eagle_head_attached = False
            self.has_vision = False

        if rt is not None and exp_prof:
            try:
                rt.save_expert_profile(exp_prof)
            except Exception:
                pass
        if mmproj is not None:
            try:
                mmproj.close()
            except Exception:
                pass

        if spec is not None:
            try:
                spec.close()
            except Exception:
                pass
        if draft is not None:
            draft.close()
        # Destroy runtime BEFORE cloud handle so GPU hooks detach cleanly.
        if rt is not None:
            rt.close()
        if cloud is not None:
            cloud.close()
        if tok is not None:
            tok.close()
        if guard is not None:
            guard.close()

    def __enter__(self) -> "NativeStreamingBackend":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "GbnfGrammarCompiler",
    "IncrementalGrammarEngine",
    "NativeStreamingBackend",
    "OmnipotenceAutoProfile",
    "RecursiveJsonSchemaCompiler",
    "SovereigntyAutoProfile",
    "compile_json_grammar_fsm",
    "compute_omnipotence_launch_profile",
    "compute_sovereignty_launch_profile",
]


@dataclass
class SovereigntyAutoProfile:
    """NEXUS v62.0 SOVEREIGNTY launch profile spanning hybrid B=1..32 batching, recursive JSON/GBNF grammar, ShmRing PD, and OpenCL prefill v4."""

    version: str = "62.0.0"
    codename: str = "SOVEREIGNTY"
    format: str = "unknown"
    structural_kind: str = "dense"
    backend: str = "opencl"
    hook_tier_target: str = "v8"
    context_tokens: int = 300000
    ram_budget_bytes: int = 0
    vram_budget_bytes: int = 0
    step_batch_enabled: bool = True
    step_batch_size: int = 4
    max_batch_size: int = 32
    hybrid_batch_enabled: bool = True
    batch_caps_feature_mask: int = 31
    recursive_grammar_enabled: bool = True
    gbnf_grammar_enabled: bool = True
    opencl_prefill_v4_gate: bool = True
    shm_ring_pd_enabled: bool = True
    pd_max_concurrent_connections: int = 32
    rdma_available: bool = False
    vulkan_shader_count: int = 40
    metal_shader_count: int = 10
    honest_single_tok_ceiling_tok_s: float = 0.0
    physical_ceiling_disclosed: bool = True
    base_omnipotence_profile: dict[str, Any] = field(default_factory=dict)
    recommended_env: dict[str, str] = field(default_factory=dict)
    honest_note: str = (
        "Measured single-token decode is bounded by physical VRAM/RAM bandwidth; "
        "continuous batching (B=1..32) improves aggregate throughput by amortizing weight reads, "
        "not raw single-sequence DRAM/VRAM wire speed. RDMA remains unavailable without an external UCX/NIXL provider."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "codename": str(self.codename),
            "format": str(self.format),
            "structural_kind": str(self.structural_kind),
            "backend": str(self.backend),
            "hook_tier_target": str(self.hook_tier_target),
            "context_tokens": int(self.context_tokens),
            "ram_budget_bytes": int(self.ram_budget_bytes),
            "vram_budget_bytes": int(self.vram_budget_bytes),
            "step_batch_enabled": bool(self.step_batch_enabled),
            "step_batch_size": int(self.step_batch_size),
            "max_batch_size": int(self.max_batch_size),
            "hybrid_batch_enabled": bool(self.hybrid_batch_enabled),
            "batch_caps_feature_mask": int(self.batch_caps_feature_mask),
            "recursive_grammar_enabled": bool(self.recursive_grammar_enabled),
            "gbnf_grammar_enabled": bool(self.gbnf_grammar_enabled),
            "opencl_prefill_v4_gate": bool(self.opencl_prefill_v4_gate),
            "shm_ring_pd_enabled": bool(self.shm_ring_pd_enabled),
            "pd_max_concurrent_connections": int(self.pd_max_concurrent_connections),
            "rdma_available": bool(self.rdma_available),
            "vulkan_shader_count": int(self.vulkan_shader_count),
            "metal_shader_count": int(self.metal_shader_count),
            "honest_single_tok_ceiling_tok_s": round(float(self.honest_single_tok_ceiling_tok_s), 3),
            "physical_ceiling_disclosed": bool(self.physical_ceiling_disclosed),
            "base_omnipotence_profile": dict(self.base_omnipotence_profile),
            "recommended_env": dict(self.recommended_env),
            "honest_note": str(self.honest_note),
        }


def compute_sovereignty_launch_profile(
    model_path_or_manifest: Any,
    *,
    ram_budget_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    bus_profile: Any = None,
    context_tokens: int = 300000,
    preferred_backend: str = "auto",
    prefer_metal: bool = False,
    mla_kv_mode: str = "auto",
    quest_kv: bool | None = None,
    quest_page_size: int = 64,
    quest_budget_pages: int = 0,
    eagle_head: bool | None = None,
    step_batch_size: int = 0,
    max_batch_size: int = 32,
    grammar_fsm: bool = True,
    gbnf_enabled: bool = True,
    shm_ring_pd: bool = True,
    pd_max_concurrent_connections: int = 32,
    lora_path: str | os.PathLike[str] | None = None,
    prefill_checkpoint_interval: int = 4096,
    batch_caps_feature_mask: int = 31,
) -> SovereigntyAutoProfile:
    """Compute a NEXUS v62.0 SOVEREIGNTY launch profile from probed hardware & checkpoint."""
    eff_max_b = max(1, min(32, int(max_batch_size)))
    omp = compute_omnipotence_launch_profile(
        model_path_or_manifest,
        ram_budget_bytes=ram_budget_bytes,
        vram_budget_bytes=vram_budget_bytes,
        bus_profile=bus_profile,
        context_tokens=context_tokens,
        preferred_backend=preferred_backend,
        prefer_metal=prefer_metal,
        mla_kv_mode=mla_kv_mode,
        quest_kv=quest_kv,
        quest_page_size=quest_page_size,
        quest_budget_pages=quest_budget_pages,
        eagle_head=eagle_head,
        step_batch_size=min(16, max(0, int(step_batch_size))),
        max_batch_size=min(16, eff_max_b),
        grammar_fsm=grammar_fsm,
        lora_path=lora_path,
        prefill_checkpoint_interval=prefill_checkpoint_interval,
    )
    omp_d = omp.to_dict()
    eff_vram_b = int(omp.vram_budget_bytes)
    eff_ram_b = int(omp.ram_budget_bytes)
    gib = 1024 * 1024 * 1024
    if int(step_batch_size) > 0:
        eff_batch = max(1, min(eff_max_b, int(step_batch_size)))
    elif eff_vram_b >= 16 * gib:
        eff_batch = min(eff_max_b, 16)
    elif eff_vram_b >= 8 * gib:
        eff_batch = min(eff_max_b, 8)
    elif eff_vram_b >= 3 * gib:
        eff_batch = min(eff_max_b, 4)
    elif eff_ram_b >= 12 * gib:
        eff_batch = min(eff_max_b, 4)
    else:
        eff_batch = min(eff_max_b, 2)

    pd_cap = max(1, min(1024, int(pd_max_concurrent_connections)))
    rec_env = dict(omp.recommended_env)
    rec_env.update(
        {
            "NEXUS_STEP_BATCH_MAX_SLOTS": str(eff_max_b),
            "NEXUS_STEP_BATCH_SIZE": str(eff_batch),
            "NEXUS_HYBRID_BATCH": "1",
            "NEXUS_GRAMMAR_RECURSIVE": "1" if grammar_fsm else "0",
            "NEXUS_GRAMMAR_GBNF": "1" if gbnf_enabled else "0",
            "NEXUS_OPENCL_PREFILL_V4_GATE": "1" if omp.backend != "cpu" else "0",
            "NEXUS_PD_TRANSPORT": "shm_ring" if shm_ring_pd else "tcp",
            "NEXUS_PD_MAX_CONNS": str(pd_cap),
        }
    )

    return SovereigntyAutoProfile(
        version="62.0.0",
        codename="SOVEREIGNTY",
        format=str(omp.format),
        structural_kind=str(omp.structural_kind),
        backend=str(omp.backend),
        hook_tier_target=str(omp.hook_tier_target),
        context_tokens=int(omp.context_tokens),
        ram_budget_bytes=eff_ram_b,
        vram_budget_bytes=eff_vram_b,
        step_batch_enabled=True,
        step_batch_size=eff_batch,
        max_batch_size=eff_max_b,
        hybrid_batch_enabled=True,
        batch_caps_feature_mask=int(batch_caps_feature_mask),
        recursive_grammar_enabled=bool(grammar_fsm),
        gbnf_grammar_enabled=bool(gbnf_enabled),
        opencl_prefill_v4_gate=bool(omp.backend != "cpu"),
        shm_ring_pd_enabled=bool(shm_ring_pd),
        pd_max_concurrent_connections=pd_cap,
        rdma_available=False,
        vulkan_shader_count=40,
        metal_shader_count=10,
        honest_single_tok_ceiling_tok_s=float(omp.honest_single_tok_ceiling_tok_s),
        physical_ceiling_disclosed=True,
        base_omnipotence_profile=omp_d,
        recommended_env=rec_env,
    )
